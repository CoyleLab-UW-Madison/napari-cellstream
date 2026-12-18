"""
napari_cellstream._aggregate_widgets

Interactive single-cell aggregation, Carrier-Weighted Spatial Lock-In, closed-form
`2 x 2` Dual-Phase Multiplexing unmixing (fixed seat angles OR live 2nd-carrier
calibration such as `EBFP-MinE`), painted-mask overlays, and quick Matplotlib
summary dialogs for the **Masks & Aggregate** and **Spectral** tabs.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import pathlib
from typing import Any, Dict, List, Optional

from magicgui import magicgui
from napari import current_viewer
from napari.layers import Image, Labels
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.analysis import extract_roi_timeseries, extract_single_cell_data
from cellstream.cwt.utils import extract_cwt_cellstreams, extract_lock_in_cellstreams
from cellstream.fft import query_fft_features
from cellstream.spectral import unmix_dual_phase
from cellstream.viz import map_data_onto_mask, plot_trace_kymograph


def _labels_layer_choices(widget: Any = None) -> List[str]:
    """Dynamic magicgui choices listing available napari `Labels` layers."""
    opts = ["Auto (Active / Latest Labels)"]
    v = current_viewer()
    if v is not None:
        for lyr in v.layers:
            if isinstance(lyr, Labels):
                opts.append(str(lyr.name))
    return opts


def _resolve_labels_layer(viewer: Any, labels_layer_name: str) -> Labels:
    """Resolve the requested napari `Labels` mask layer (or default to the active/latest `Labels` layer)."""
    if viewer is None:
        raise RuntimeError("No active napari viewer found.")
    if labels_layer_name and labels_layer_name != "Auto (Active / Latest Labels)":
        for lyr in viewer.layers:
            if isinstance(lyr, Labels) and str(lyr.name) == str(labels_layer_name):
                return lyr
    active = viewer.layers.selection.active
    if isinstance(active, Labels):
        return active
    lbl_layers = [lyr for lyr in viewer.layers if isinstance(lyr, Labels)]
    if not lbl_layers:
        raise RuntimeError(
            "No Labels layer found in napari. Run `Masks & Aggregate -> FM Auto-Segment (2D)` "
            "or load a segmentation mask layer first."
        )
    return lbl_layers[-1]


def _normalize_mask_array(raw_mask: np.ndarray, erode_rim_px: int = 0) -> np.ndarray:
    """Normalize a 2D `(Y, X)`, 3D `(T, Y, X)`, or 4D `(T, 1, Y, X)` label mask."""
    arr = np.asarray(raw_mask)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    elif arr.ndim == 4:
        arr = arr[:, 0, :, :]
    if arr.ndim not in (2, 3):
        raise RuntimeError(f"Expected 2D (Y, X) or 3D (T, Y, X) Labels mask, got shape {arr.shape}.")
    arr = arr.astype(np.int64, copy=True)

    er = int(erode_rim_px)
    if er > 0:
        import scipy.ndimage as ndi

        def _erode_2d(m2d: np.ndarray) -> np.ndarray:
            out = np.zeros_like(m2d)
            slices = ndi.find_objects(m2d)
            for idx, slc in enumerate(slices):
                if slc is None:
                    continue
                cid = idx + 1
                cm = m2d[slc] == cid
                eroded = ndi.binary_erosion(cm, iterations=er)
                use = eroded if int(eroded.sum()) >= 4 else cm
                out[slc][use] = cid
            return out

        if arr.ndim == 2:
            arr = _erode_2d(arr)
        else:
            arr = np.stack([_erode_2d(arr[t]) for t in range(arr.shape[0])], axis=0)
    return arr


def _is_nested_timefreq_dict(obj: Any) -> bool:
    """Return True if `obj` is a per-channel nested time-frequency dictionary (`CWT_Result` or `STFT_Result`)."""
    if not isinstance(obj, dict):
        return False
    for k, v in obj.items():
        if k == "_attrs":
            continue
        if isinstance(v, dict) and any(isinstance(t, (torch.Tensor, np.ndarray)) for t in v.values()):
            return True
    return False


def _find_mean_movie_levels(viewer: Any, target_hw: tuple[int, int]) -> Optional[torch.Tensor]:
    """Return `(C, H, W)` temporal mean fluorescence from an active/matching raw Image layer (in-memory or LazyMovieStream)."""
    if viewer is None:
        return None
    cands = []
    if isinstance(viewer.layers.selection.active, Image):
        cands.append(viewer.layers.selection.active)
    for lyr in reversed(list(viewer.layers)):
        if isinstance(lyr, Image) and lyr not in cands:
            cands.append(lyr)

    skip_sources = ("cwt", "stft", "fft", "fm_auto_segment_2d", "fm_auto_segment_timeseries", "dual_phase_unmix", "extract_single_cell")

    def _fit_hw(ml_t: torch.Tensor) -> torch.Tensor:
        if ml_t.dim() == 2:
            ml_t = ml_t.unsqueeze(0)
        if tuple(int(s) for s in ml_t.shape[-2:]) != tuple(int(s) for s in target_hw):
            ml_t = torch.nn.functional.interpolate(
                ml_t.unsqueeze(0).float(),
                size=(int(target_hw[0]), int(target_hw[1])),
                mode="area",
            )[0]
        return ml_t.float()

    for lyr in cands:
        data = getattr(lyr, "data", None)
        if data is None:
            continue
        lmeta = getattr(lyr, "metadata", None) or {}
        if lmeta.get("source") in skip_sources:
            continue
        if getattr(data, "is_lazy", False) and hasattr(data, "extract_roi"):
            try:
                T_tot = max(1, int(data.shape[0]))
                t_stride = max(1, T_tot // 16)
                sub = data.extract_roi(t_stride=t_stride)
                sub_np = sub.detach().cpu().numpy() if isinstance(sub, torch.Tensor) else np.asarray(sub)
                if sub_np.ndim == 5:
                    sub_np = sub_np.max(axis=1)
                elif sub_np.ndim == 3:
                    sub_np = sub_np[:, None, :, :]
                if sub_np.ndim == 4:
                    ml_t = torch.from_numpy(np.mean(sub_np, axis=0, dtype=np.float64).astype(np.float32))
                    return _fit_hw(ml_t)
            except Exception:
                continue
        ndim = int(getattr(data, "ndim", 0))
        if ndim == 4 and int(data.shape[0]) >= 2:
            arr = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
            ml_t = torch.from_numpy(np.mean(arr, axis=0, dtype=np.float64).astype(np.float32))
            return _fit_hw(ml_t)
        if ndim == 3 and int(data.shape[0]) >= 16:
            arr = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
            ml_t = torch.from_numpy(np.mean(arr, axis=0, dtype=np.float64).astype(np.float32)).unsqueeze(0)
            return _fit_hw(ml_t)
    return None


def _build_static_summary_figure(
    df: pd.DataFrame,
    readout_ch: int,
    has_unmix: bool,
    seat_1_deg: float,
    seat_2_deg: float,
    title: str = "Single-Cell Spectral Summary",
) -> Any:
    """Build a two-panel Matplotlib figure showing single-cell frequency vs amplitude and the complex `(X, Y)` phasor plane."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.2, 3.6), dpi=110)
    fig.patch.set_facecolor("#1e1e24")
    ax1, ax2 = fig.subplots(1, 2)
    for ax in (ax1, ax2):
        ax.set_facecolor("#26262f")
        ax.tick_params(colors="#d0d4dc", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#555966")

    # Panel A: Frequency vs Amplitude / Lock-In scatter
    freq_col = next((c for c in (f"ch0_freq_mhz", f"ch{readout_ch}_freq_mhz", "freq_mhz") if c in df.columns), None)
    y_col = next(
        (
            c
            for c in (
                f"ch{readout_ch}_lock_in",
                f"ch{readout_ch}_amp",
                "ch0_lock_in",
                "ch0_amp",
            )
            if c in df.columns
        ),
        None,
    )
    if freq_col and y_col:
        xv = pd.to_numeric(df[freq_col], errors="coerce").to_numpy()
        yv = pd.to_numeric(df[y_col], errors="coerce").to_numpy()
        ok = np.isfinite(xv) & np.isfinite(yv)
        ax1.scatter(xv[ok], yv[ok], s=26, alpha=0.82, color="#4fc3f7", edgecolors="#10131a", linewidths=0.4)
        ax1.set_xlabel(f"{freq_col} (mHz)", color="#e0e4ec", fontsize=8.5)
        ax1.set_ylabel(y_col, color="#e0e4ec", fontsize=8.5)
        ax1.set_title(f"Cells (n={int(ok.sum())}): Frequency vs Signal", color="#ffffff", fontsize=9.5)
    elif freq_col:
        xv = pd.to_numeric(df[freq_col], errors="coerce").dropna().to_numpy()
        ax1.hist(xv, bins=min(20, max(5, len(xv) // 2)), color="#4fc3f7", alpha=0.85)
        ax1.set_xlabel(f"{freq_col} (mHz)", color="#e0e4ec", fontsize=8.5)
        ax1.set_ylabel("Cells", color="#e0e4ec", fontsize=8.5)
        ax1.set_title("Single-Cell Frequency Distribution", color="#ffffff", fontsize=9.5)
    else:
        ax1.text(0.5, 0.5, f"Extracted {len(df)} cells", ha="center", va="center", color="#d0d4dc")
        ax1.set_title("Single-Cell Summary", color="#ffffff", fontsize=9.5)

    # Panel B: Complex (X, Y) phasor plane (with Seat 1 and Seat 2 basis vectors when unmixed)
    x_col = f"ch{readout_ch}_lock_in_x"
    y_li_col = f"ch{readout_ch}_lock_in_y"
    if x_col in df.columns and y_li_col in df.columns:
        px = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        py = pd.to_numeric(df[y_li_col], errors="coerce").to_numpy()
        ok = np.isfinite(px) & np.isfinite(py)
        ax2.axhline(0.0, color="#555966", lw=0.8, ls="--")
        ax2.axvline(0.0, color="#555966", lw=0.8, ls="--")
        ax2.scatter(px[ok], py[ok], s=28, alpha=0.85, color="#ffb74d", edgecolors="#10131a", linewidths=0.4)
        rad = float(np.nanpercentile(np.hypot(px[ok], py[ok]), 95)) * 1.15 if np.any(ok) else 1.0
        rad = max(rad, 1e-4)
        if has_unmix:
            t1 = math.radians(seat_1_deg)
            t2 = math.radians(seat_2_deg)
            ax2.plot([0, rad * math.cos(t1)], [0, rad * math.sin(t1)], color="#ff6b9d", lw=1.8, label=f"Seat 1 ({seat_1_deg:.0f}°)")
            ax2.plot([0, rad * math.cos(t2)], [0, rad * math.sin(t2)], color="#4dd0e1", lw=1.8, label=f"Seat 2 ({seat_2_deg:.0f}°)")
            ax2.legend(frameon=False, fontsize=7.5, labelcolor="#e0e4ec", loc="upper right")
        ax2.set_xlabel(f"X (In-Phase, Ch {readout_ch})", color="#e0e4ec", fontsize=8.5)
        ax2.set_ylabel(f"Y (Quadrature, Ch {readout_ch})", color="#e0e4ec", fontsize=8.5)
        ax2.set_title("Cell Complex Phasor Plane (X, Y)", color="#ffffff", fontsize=9.5)
    elif has_unmix and "seat_1_amp" in df.columns and "seat_2_amp" in df.columns:
        s1 = pd.to_numeric(df["seat_1_amp"], errors="coerce").to_numpy()
        s2 = pd.to_numeric(df["seat_2_amp"], errors="coerce").to_numpy()
        ok = np.isfinite(s1) & np.isfinite(s2)
        ax2.scatter(s1[ok], s2[ok], s=28, color="#81c784", alpha=0.85)
        ax2.set_xlabel("Seat 1 (Front Seat)", color="#e0e4ec", fontsize=8.5)
        ax2.set_ylabel("Seat 2 (Back Seat)", color="#e0e4ec", fontsize=8.5)
        ax2.set_title("Unmixed Dual-Phase Amplitudes", color="#ffffff", fontsize=9.5)
    else:
        ax2.text(0.5, 0.5, "Enable Lock-In for\n(X, Y) Phasor Plot", ha="center", va="center", color="#9aa0ac")
        ax2.set_title("Phasor Plane", color="#ffffff", fontsize=9.5)

    fig.suptitle(title, color="#ffffff", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def _build_timeseries_summary_figure(
    df: pd.DataFrame,
    readout_ch: int,
    has_unmix: bool,
    title: str = "Single-Cell Trajectory Summary",
) -> Any:
    """Build a summary trajectory ribbon or cell-by-time kymograph figure for time-resolved single-cell tables."""
    from matplotlib.figure import Figure

    time_col = "time_s" if "time_s" in df.columns else "frame"
    if has_unmix and "seat_1_amp" in df.columns and "seat_2_amp" in df.columns:
        fig = Figure(figsize=(8.0, 3.8), dpi=110)
        fig.patch.set_facecolor("#1e1e24")
        ax = fig.subplots(1, 1)
        ax.set_facecolor("#26262f")
        ax.tick_params(colors="#d0d4dc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#555966")

        for col, label, color in (
            ("seat_1_amp", "Seat 1 (Front / MinD)", "#ff6b9d"),
            ("seat_2_amp", "Seat 2 (Back / MinE)", "#4dd0e1"),
        ):
            grp = df.groupby(time_col)[col]
            t_v = grp.median().index.to_numpy(dtype=float)
            med = grp.median().to_numpy(dtype=float)
            q25 = grp.quantile(0.25).to_numpy(dtype=float)
            q75 = grp.quantile(0.75).to_numpy(dtype=float)
            ax.plot(t_v, med, color=color, lw=2.0, label=label)
            ax.fill_between(t_v, q25, q75, color=color, alpha=0.22)
        ax.axhline(0.0, color="#666b78", lw=0.8, ls="--")
        ax.set_xlabel("Time (s)" if time_col == "time_s" else "Frame", color="#e0e4ec", fontsize=9)
        ax.set_ylabel("Unmixed Amplitude (median ± IQR)", color="#e0e4ec", fontsize=9)
        ax.set_title(title, color="#ffffff", fontsize=10, fontweight="bold")
        ax.legend(frameon=False, labelcolor="#e0e4ec", fontsize=8.5)
        fig.tight_layout()
        return fig

    val_col = next(
        (
            c
            for c in (
                f"ch{readout_ch}_lock_in",
                f"ch{readout_ch}_amp",
                "ch0_lock_in",
                "ch0_amp",
                "mean_intensity",
            )
            if c in df.columns
        ),
        None,
    )
    if val_col is None:
        fig = Figure(figsize=(6.4, 3.2), dpi=110)
        ax = fig.subplots(1, 1)
        ax.text(0.5, 0.5, f"Extracted {len(df)} rows", ha="center", va="center")
        return fig

    sub = df
    if "channel" in df.columns and val_col == "mean_intensity":
        chs = sorted(df["channel"].dropna().unique().tolist())
        pick_ch = readout_ch if readout_ch in chs else chs[0]
        sub = df[df["channel"] == pick_ch]

    fig, _ = plot_trace_kymograph(
        sub,
        value_col=val_col,
        time_col=time_col,
        cell_col="cell_id",
        title=f"{title} ({val_col})",
        figsize=(7.6, 4.6),
    )
    return fig


def _show_matplotlib_dialog(fig: Any, title: str = "CellStream Summary Plot") -> None:
    """Display a Matplotlib figure in a non-blocking Qt dialog (skipped in offscreen/CI mode)."""
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return
    try:
        from qtpy.QtWidgets import QDialog, QVBoxLayout
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

        dlg = QDialog()
        dlg.setWindowTitle(title)
        dlg.resize(840, 480)
        lay = QVBoxLayout(dlg)
        canvas = FigureCanvas(fig)
        lay.addWidget(NavigationToolbar(canvas, dlg))
        lay.addWidget(canvas)
        dlg.show()
        # Keep reference so Python GC doesn't close the dialog immediately
        if not hasattr(_show_matplotlib_dialog, "_open_dialogs"):
            _show_matplotlib_dialog._open_dialogs = []
        _show_matplotlib_dialog._open_dialogs.append(dlg)
        if len(_show_matplotlib_dialog._open_dialogs) > 8:
            _show_matplotlib_dialog._open_dialogs.pop(0)
    except Exception:
        pass


@magicgui(
    call_button="Extract Single-Cell Data",
    source_mode={
        "label": "data source",
        "choices": ["Selected Results History", "Active Movie (Raw ROI Traces)"],
        "tooltip": (
            "Choose what to aggregate across the selected Labels masks:\n"
            "• Selected Results History (default): Aggregates the currently highlighted FFT, Vocoder, CWT, or STFT feature dict "
            "(using Carrier-Weighted Spatial Lock-In automatically when lock-in phasors are present).\n"
            "• Active Movie (Raw ROI Traces): Extracts per-cell mean fluorescence traces directly from the active movie."
        ),
    },
    labels_layer_name={
        "label": "labels layer",
        "choices": _labels_layer_choices,
        "tooltip": (
            "Segmentation mask layer (`Labels`) defining individual cells (supports both 2D static masks and 3D `(T, Y, X)` tracked masks).\n"
            "Default: automatically picks the active or most recent Labels layer (e.g. `FM_Auto_Masks`, `FM_Tracked_Masks`, or Cellpose labels)."
        ),
    },
    spatial_weight={
        "label": "lock-in spatial weight",
        "choices": ["carrier", "uniform"],
        "tooltip": (
            "How pixels inside each cell mask are weighted during Spatial Lock-In pooling of (X, Y):\n"
            "• carrier (default): Weights pixels by carrier wave amplitude so oscillating cortex dominates over dark/nuclear pixels.\n"
            "• uniform: Equal weight across every pixel in the mask."
        ),
    },
    erode_rim_px={
        "label": "erode cell rim (px)",
        "min": 0,
        "max": 10,
        "tooltip": (
            "Shrink each cell mask inward by N pixels before aggregation to exclude cell-edge motion/jiggle halos.\n"
            "Default: 0 (keep full mask). Set to 1–2 px on high-resolution dense monolayers."
        ),
    },
    min_area_px={
        "label": "min cell area (px)",
        "min": 1,
        "max": 50000,
        "tooltip": (
            "Discard mask labels smaller than this pixel area from the output table.\n"
            "Default: 10 px. Raise (e.g. 100–250 px) on high-res FOVs to reject debris specks."
        ),
    },
    include_dual_phase_unmix={
        "label": "Dual-Phase Unmix (2×2)",
        "tooltip": (
            "Enable closed-form oblique 2×2 phase-division unmixing to separate two wave-coupled payloads sharing one fluorophore channel "
            "(e.g. Front-Seat on-MinD + Back-Seat on-MinE inside GFP).\n"
            "Default: False. Requires a Results History FFT, CWT, or STFT result generated with `return lock-in` enabled."
        ),
    },
    readout_channel={
        "label": "readout channel",
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index carrying the multiplexed biosensor fluorescence (typically 1 = GFP).\n"
            "Default: 1. Its cell-pooled Cartesian phasor (X, Y) is inverted onto Seat 1 and Seat 2."
        ),
        "visible": False,
    },
    seat_1_angle_deg={
        "label": "seat 1 angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Carrier-relative phase angle of Seat 1 (Front Seat) in degrees.\n"
            "Default: 0.0° (synchronous with MinD carpet)."
        ),
        "visible": False,
    },
    seat_2_source={
        "label": "seat 2 basis source",
        "choices": ["Fixed Angle", "Live 2nd Carrier Channel"],
        "tooltip": (
            "How Seat 2 (Back Seat / trailing MinE ring) basis angle θ₂ is determined:\n"
            "• Fixed Angle (default): Uses one canonical angle (e.g. −34°) for all cells — works on 2-channel `[MinD, GFP]` movies.\n"
            "• Live 2nd Carrier Channel: Measures each cell's own live phase from a 2nd carrier channel (e.g. Ch 2 = EBFP-MinE) to remove stoichiometry drift."
        ),
        "visible": False,
    },
    seat_2_angle_deg={
        "label": "seat 2 angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Canonical carrier-relative phase lag of Seat 2 when using Fixed Angle mode.\n"
            "Default: −34.0° (canonical trailing MinE back seat)."
        ),
        "visible": False,
    },
    seat_2_channel={
        "label": "2nd carrier channel",
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index of the live second wave carrier (e.g. 2 = EBFP-MinE) when using Live 2nd Carrier Channel mode.\n"
            "Default: 2. Each cell's live θ₂ is measured as atan2(Y_ch, X_ch) + offset."
        ),
        "visible": False,
    },
    seat_2_offset_deg={
        "label": "seat 2 cargo offset (deg)",
        "min": -90.0,
        "max": 90.0,
        "step": 1.0,
        "tooltip": (
            "Optional angular offset added to the live 2nd carrier's measured phase angle.\n"
            "Default: 0.0°. Set to −8.0° when passive cargo preferentially enriches on the trailing rear edge of total EBFP-MinE."
        ),
        "visible": False,
    },
    paint_property={
        "label": "paint property on mask",
        "choices": ["None", "lock_in", "freq_mhz", "amp", "z_score", "seat_1_amp", "seat_2_amp"],
        "tooltip": (
            "Optionally overlay a 2D napari map where each segmented cell is colored by a single-cell metric (`cs.map_data_onto_mask`).\n"
            "Default: 'None'. Choose `freq_mhz`, `lock_in`, `seat_1_amp`, or `seat_2_amp` for instant spatial readout."
        ),
    },
    show_summary_plot={
        "label": "show summary plot",
        "tooltip": (
            "Pop up a quick Matplotlib overview plot (Frequency vs Signal + (X, Y) Phasor Plane for static FFT; "
            "Kymograph / Dual-Seat Ribbon for time-resolved CWT/STFT/traces).\n"
            "Default: True. Uncheck for silent batch extraction."
        ),
    },
    open_in_cell_explorer={
        "label": "open in Single-Cell Explorer",
        "tooltip": (
            "Immediately open the extracted table in the interactive Single-Cell Explorer (`Explore Cells`) with bidirectional FOV cell linking, "
            "chained gating, and automatic `seat_1_amp` vs `seat_2_amp` axes for 2×2 unmixed results.\n"
            "Default: True for interactive exploration; uncheck for silent batch extraction."
        ),
    },
)
def extract_single_cell_widget(
    source_mode: str = "Selected Results History",
    labels_layer_name: str = "Auto (Active / Latest Labels)",
    spatial_weight: str = "carrier",
    erode_rim_px: int = 0,
    min_area_px: int = 10,
    include_dual_phase_unmix: bool = False,
    readout_channel: int = 1,
    seat_1_angle_deg: float = 0.0,
    seat_2_source: str = "Fixed Angle",
    seat_2_angle_deg: float = -34.0,
    seat_2_channel: int = 2,
    seat_2_offset_deg: float = 0.0,
    paint_property: str = "None",
    show_summary_plot: bool = True,
    open_in_cell_explorer: bool = True,
) -> Any:
    """Aggregate selected spectral features or raw movie over a napari Labels layer."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found.")

    lbl_layer = _resolve_labels_layer(viewer, labels_layer_name)
    masks_np = _normalize_mask_array(lbl_layer.data, erode_rim_px=int(erode_rim_px))
    mask_2d = masks_np[masks_np.shape[0] // 2] if masks_np.ndim == 3 else masks_np
    H_m, W_m = int(mask_2d.shape[-2]), int(mask_2d.shape[-1])

    # Precompute 2D geometry (area + centroid)
    uniq_ids = np.unique(mask_2d)
    uniq_ids = uniq_ids[uniq_ids > 0]
    if len(uniq_ids) == 0:
        raise RuntimeError(f"Labels layer '{lbl_layer.name}' contains no positive cell IDs (> 0).")

    extra_layers = []
    summary_fig = None
    out_label = "SingleCell_Data"

    if source_mode == "Active Movie (Raw ROI Traces)":
        img_layer = viewer.layers.selection.active
        if not isinstance(img_layer, Image):
            img_cands = [l for l in viewer.layers if isinstance(l, Image) and getattr(l.data, "ndim", 0) in (3, 4)]
            if not img_cands:
                raise RuntimeError("No 3D/4D Image movie layer found to extract ROI traces from.")
            img_layer = img_cands[-1]
        acq = (getattr(img_layer, "metadata", None) or {}).get("acquisition") or {}
        dt_s = float(acq.get("dt_s") or (1.0 / float(acq["fs_hz"]) if acq.get("fs_hz") else 1.0))
        df = extract_roi_timeseries(img_layer.data, masks_np, dt_s=dt_s)
        if "area_px" in df.columns:
            df = df[df["area_px"] >= int(min_area_px)].reset_index(drop=True)
        out_label = f"ROI_Traces ({lbl_layer.name})"
        if show_summary_plot and len(df) > 0:
            summary_fig = _build_timeseries_summary_figure(
                df, readout_ch=int(readout_channel), has_unmix=False, title=out_label
            )
    else:
        getter = getattr(extract_single_cell_widget, "_get_selected_result_cb", None)
        sel_name, sel_obj = getter() if callable(getter) else (None, None)
        if sel_obj is None or not isinstance(sel_obj, dict):
            raise RuntimeError(
                "Select an FFT, Vocoder, CWT, or STFT result in `Results History` first "
                "(or switch `data source` to 'Active Movie (Raw ROI Traces)')."
            )

        attrs = sel_obj.get("_attrs") if isinstance(sel_obj.get("_attrs"), dict) else {}
        acq = attrs.get("acquisition") if isinstance(attrs.get("acquisition"), dict) else {}
        dt_s = float(acq.get("dt_s") or (1.0 / float(acq["fs_hz"]) if acq.get("fs_hz") else 1.0))

        if _is_nested_timefreq_dict(sel_obj):
            # --- Time-resolved CWT / STFT nested dict ---
            car_ch = int(attrs.get("carrier_channel", 0))
            pm_eff = str(attrs.get("phase_mode", "dual_phase"))
            pdeg_eff = float(attrs.get("phase_offset_deg", 0.0))
            smooth_eff = int(attrs.get("lock_in_smooth_frames", 5 if attrs.get("job_type") == "cwt" else 3))

            ch_keys = [k for k in sel_obj.keys() if k != "_attrs" and isinstance(sel_obj[k], dict)]
            if not ch_keys:
                raise RuntimeError("Selected time-frequency result has no channel dictionaries.")

            # Resolve spatial & temporal dimensions from first feature tensor `(T, B, Y, X)`
            sample_ch = sel_obj[ch_keys[0]]
            sample_t = next(iter(sample_ch.values()))
            T_feat, B_feat, H_f, W_f = tuple(int(x) for x in sample_t.shape)

            # Align mask spatial/temporal shape
            m_use = masks_np
            if (int(m_use.shape[-2]), int(m_use.shape[-1])) != (H_f, W_f):
                m_t_tmp = torch.from_numpy(m_use.astype(np.float32))
                if m_t_tmp.dim() == 2:
                    m_t_tmp = torch.nn.functional.interpolate(
                        m_t_tmp[None, None], size=(H_f, W_f), mode="nearest"
                    )[0, 0]
                else:
                    m_t_tmp = torch.nn.functional.interpolate(
                        m_t_tmp[:, None], size=(H_f, W_f), mode="nearest"
                    )[:, 0]
                m_use = m_t_tmp.long().numpy()
            if m_use.ndim == 3 and int(m_use.shape[0]) != T_feat:
                idx_t = np.linspace(0, m_use.shape[0] - 1, T_feat).round().astype(np.int64)
                m_use = m_use[idx_t]
            mask_tensor = torch.from_numpy(m_use.astype(np.int64))

            car_amp = None
            if car_ch in sel_obj and isinstance(sel_obj[car_ch], dict) and "amp" in sel_obj[car_ch]:
                car_amp = sel_obj[car_ch]["amp"]

            per_ch_extracted: Dict[Any, Dict[str, Any]] = {}
            for ck in ch_keys:
                fdict = sel_obj[ck]
                ch_out: Dict[str, Any] = {}
                if "lock_in_x" in fdict and "lock_in_y" in fdict:
                    # Pool Cartesian `(lock_in_x, lock_in_y)` phasors across all pixels inside each cell mask first
                    # so out-of-phase cytosolic shot noise cancels before computing single-cell lock-in amplitude
                    li_res = extract_lock_in_cellstreams(
                        fdict["lock_in_x"],
                        fdict["lock_in_y"],
                        mask_tensor,
                        carrier_amp=car_amp,
                        phase_mode=pm_eff,
                        phase_offset_deg=pdeg_eff,
                        spatial_weight=str(spatial_weight),
                        lock_in_smooth_frames=smooth_eff,
                        nan_for_missing=(mask_tensor.dim() == 3),
                    )
                    for lk in ("lock_in", "lock_in_phase", "lock_in_x", "lock_in_y"):
                        ch_out[lk] = li_res[lk][0]
                for fk, ft in fdict.items():
                    if fk in ch_out or fk in ("lock_in_x", "lock_in_y"):
                        continue
                    is_circ = "phase" in str(fk).lower()
                    wrap_m = "2pi" if "difference" in str(fk).lower() else "signed"
                    m_val, _ = extract_cwt_cellstreams(
                        ft,
                        mask_tensor,
                        weights=(car_amp if (fk == "carrier_weighted_amp") else None),
                        circular=is_circ,
                        circular_wrap=wrap_m,
                        nan_for_missing=(mask_tensor.dim() == 3),
                    )
                    ch_out[fk] = m_val
                per_ch_extracted[ck] = ch_out

            # Build tidy per-cell-per-frame DataFrame (bank 0, label >= 1)
            first_mat = next(iter(per_ch_extracted[ch_keys[0]].values()))  # (num_labels, B, T)
            n_lbls = int(first_mat.shape[0])
            m2d_ref = m_use[m_use.shape[0] // 2] if m_use.ndim == 3 else m_use
            areas_all = np.bincount(m2d_ref.reshape(-1), minlength=n_lbls)
            valid_cids = [cid for cid in range(1, n_lbls) if areas_all[cid] >= int(min_area_px)]
            if not valid_cids:
                valid_cids = list(range(1, n_lbls))

            c_grid, t_grid = np.meshgrid(np.array(valid_cids, dtype=np.int64), np.arange(T_feat, dtype=np.int64), indexing="ij")
            df_cols = {
                "cell_id": c_grid.reshape(-1),
                "frame": t_grid.reshape(-1),
                "time_s": (t_grid.reshape(-1).astype(np.float64) * dt_s),
            }
            for ck in ch_keys:
                ch_tag = f"ch{ck}" if isinstance(ck, int) else str(ck)
                for fk, mat in per_ch_extracted[ck].items():
                    arr_ct = mat[valid_cids, 0, :].detach().cpu().numpy().astype(np.float32)
                    col_name = f"{ch_tag}_{fk}"
                    df_cols[col_name] = arr_ct.reshape(-1)
                    if fk == "lock_in_phase":
                        df_cols[f"{ch_tag}_lock_in_phase_deg"] = np.rad2deg(arr_ct).reshape(-1)

            has_unmix = False
            eff_theta2_summary = float(seat_2_angle_deg)
            if include_dual_phase_unmix:
                rc = int(readout_channel)
                if rc not in per_ch_extracted or "lock_in_x" not in per_ch_extracted[rc]:
                    raise RuntimeError(
                        f"Dual-Phase Unmix requires `lock_in_x` / `lock_in_y` on readout channel {rc}. "
                        "Re-run CWT/STFT with `return lock-in` checked."
                    )
                lx_ct = per_ch_extracted[rc]["lock_in_x"][valid_cids, 0, :]
                ly_ct = per_ch_extracted[rc]["lock_in_y"][valid_cids, 0, :]
                if seat_2_source == "Live 2nd Carrier Channel":
                    s2c = int(seat_2_channel)
                    if s2c not in per_ch_extracted or "lock_in_x" not in per_ch_extracted[s2c]:
                        raise RuntimeError(
                            f"Live 2nd Carrier channel {s2c} does not have lock-in phasors in this result."
                        )
                    # Pool each cell's time-averaged 2nd-carrier phasor for a low-noise per-cell theta_2
                    s2_x = torch.nanmean(per_ch_extracted[s2c]["lock_in_x"][valid_cids, 0, :], dim=-1, keepdim=True)
                    s2_y = torch.nanmean(per_ch_extracted[s2c]["lock_in_y"][valid_cids, 0, :], dim=-1, keepdim=True)
                    th2_cell = torch.rad2deg(torch.atan2(s2_y, s2_x)) + float(seat_2_offset_deg)
                    eff_theta2_summary = float(torch.nanmedian(th2_cell).item())
                else:
                    th2_cell = float(seat_2_angle_deg)

                unm = unmix_dual_phase(lx_ct, ly_ct, theta_1_deg=float(seat_1_angle_deg), theta_2_deg=th2_cell)
                df_cols["seat_1_amp"] = unm["seat_1"].detach().cpu().numpy().reshape(-1)
                df_cols["seat_2_amp"] = unm["seat_2"].detach().cpu().numpy().reshape(-1)
                vif_t = unm["vif"].expand_as(unm["seat_1"]) if unm["vif"].shape != unm["seat_1"].shape else unm["vif"]
                df_cols["vif"] = vif_t.detach().cpu().numpy().reshape(-1)
                th2_t = unm["theta_2_deg"].expand_as(unm["seat_1"]) if unm["theta_2_deg"].shape != unm["seat_1"].shape else unm["theta_2_deg"]
                df_cols["seat_2_theta_deg"] = th2_t.detach().cpu().numpy().reshape(-1)
                if car_ch in per_ch_extracted and "amp" in per_ch_extracted[car_ch]:
                    c_amp_v = per_ch_extracted[car_ch]["amp"][valid_cids, 0, :].detach().cpu().numpy().reshape(-1)
                    denom = np.maximum(c_amp_v, 1e-6)
                    df_cols["seat_1_load"] = df_cols["seat_1_amp"] / denom
                    df_cols["seat_2_load"] = df_cols["seat_2_amp"] / denom
                has_unmix = True

            df = pd.DataFrame(df_cols)
            out_label = f"SingleCell_TF ({sel_name})"
            if show_summary_plot and len(df) > 0:
                summary_fig = _build_timeseries_summary_figure(
                    df, readout_ch=int(readout_channel), has_unmix=has_unmix, title=out_label
                )
            # Optional painted 2D summary mask (median over time per cell)
            if paint_property != "None" and len(df) > 0:
                p_col = _pick_paint_column(df, paint_property, int(readout_channel))
                if p_col is not None:
                    per_cell_df = df.groupby("cell_id", as_index=False)[p_col].median()
                    per_cell_df[p_col] = pd.to_numeric(per_cell_df[p_col], errors="coerce").fillna(0.0).astype(np.float32)
                    painted = map_data_onto_mask(torch.from_numpy(m2d_ref), per_cell_df, p_col).numpy().astype(np.float32)
                    extra_layers.append(
                        {
                            "name": f"CellMap_{p_col}",
                            "data": painted,
                            "colormap": "turbo" if "freq" in p_col else "magma",
                            "metadata": {"source": "extract_single_cell", "property": p_col},
                        }
                    )
        else:
            # --- Static FFT / Vocoder feature dict ---
            car_idx = int(attrs.get("carrier_index", attrs.get("carrier_channel", 0)))
            f_tensors = {k: v for k, v in sel_obj.items() if k != "_attrs" and isinstance(v, (torch.Tensor, np.ndarray))}
            if not f_tensors:
                raise RuntimeError("Selected Results History dictionary contains no image tensors.")

            # Separate 3D queried maps from 4D raw FFT spectral stacks while keeping `mean_levels` separate for baseline intensity
            maps_3d = {
                k: (v if isinstance(v, torch.Tensor) else torch.as_tensor(v))
                for k, v in f_tensors.items()
                if k != "mean_levels" and getattr(v, "ndim", 0) == 3
            }
            if not maps_3d:
                # Automatically query carrier peaks when given a raw 4D FFT stack without pre-queried 2D maps
                q_auto = query_fft_features(
                    sel_obj,
                    cutoff_frequency_bin=int(attrs.get("min_bin", 2)),
                    carrier_index=car_idx,
                    return_lock_in=("phase" in sel_obj),
                    phase_mode=str(attrs.get("phase_mode", "dual_phase")),
                    phase_offset_deg=float(attrs.get("phase_offset_deg", 0.0)),
                    return_lock_in_phase=("phase" in sel_obj),
                )
                maps_3d = {k: v for k, v in q_auto.items() if k != "_attrs" and isinstance(v, torch.Tensor) and v.dim() == 3}
                if isinstance(q_auto.get("_attrs"), dict):
                    attrs = {**attrs, **q_auto["_attrs"]}
            maps_3d["_attrs"] = attrs

            first_3d = next(v for k, v in maps_3d.items() if k != "_attrs")
            C_f, H_f, W_f = tuple(int(x) for x in first_3d.shape)

            m2d_use = mask_2d
            if (H_m, W_m) != (H_f, W_f):
                m2d_use = (
                    torch.nn.functional.interpolate(
                        torch.from_numpy(mask_2d.astype(np.float32))[None, None],
                        size=(H_f, W_f),
                        mode="nearest",
                    )[0, 0]
                    .long()
                    .numpy()
                )
            mean_lvls = None
            if isinstance(sel_obj, dict) and "mean_levels" in sel_obj and sel_obj["mean_levels"] is not None:
                ml_raw = sel_obj["mean_levels"]
                ml_t = ml_raw if isinstance(ml_raw, torch.Tensor) else torch.as_tensor(ml_raw)
                ml_t = ml_t.float()
                if ml_t.dim() == 2:
                    ml_t = ml_t.unsqueeze(0)
                if ml_t.dim() == 3 and int(ml_t.shape[0]) == C_f:
                    if tuple(int(s) for s in ml_t.shape[-2:]) != (H_f, W_f):
                        ml_t = torch.nn.functional.interpolate(
                            ml_t.unsqueeze(0), size=(H_f, W_f), mode="area"
                        )[0]
                    mean_lvls = ml_t
            if mean_lvls is None:
                mean_lvls = _find_mean_movie_levels(viewer, (H_f, W_f))
            if mean_lvls is not None and int(mean_lvls.shape[0]) != C_f:
                mean_lvls = None

            full_fft_opt = None
            if (
                isinstance(sel_obj, dict)
                and "full_amplitude" in sel_obj
                and "phase" in sel_obj
                and getattr(sel_obj["full_amplitude"], "ndim", 0) == 4
                and getattr(sel_obj["phase"], "ndim", 0) == 4
            ):
                fa_t = (
                    sel_obj["full_amplitude"]
                    if isinstance(sel_obj["full_amplitude"], torch.Tensor)
                    else torch.as_tensor(sel_obj["full_amplitude"])
                )
                ph_t = (
                    sel_obj["phase"]
                    if isinstance(sel_obj["phase"], torch.Tensor)
                    else torch.as_tensor(sel_obj["phase"])
                )
                if tuple(int(s) for s in fa_t.shape[-2:]) == (H_f, W_f) and tuple(int(s) for s in ph_t.shape[-2:]) == (H_f, W_f):
                    full_fft_opt = {"full_amplitude": fa_t, "phase": ph_t}
            # Pool per-pixel maps and Cartesian `(X, Y)` phasors across each cell mask weighted by carrier wave amplitude
            agg = extract_single_cell_data(
                {"all": torch.from_numpy(m2d_use.astype(np.int64))},
                maps_3d,
                mean_levels_image=mean_lvls,
                spatial_weight=str(spatial_weight),
                carrier_index=car_idx,
                full_fft_features=full_fft_opt,
            )["all"]

            n_lbls = int(next(iter(agg.values())).shape[1])
            areas = np.bincount(m2d_use.reshape(-1), minlength=n_lbls)
            valid_cids = [cid for cid in range(1, n_lbls) if areas[cid] >= int(min_area_px)]
            if not valid_cids:
                valid_cids = [cid for cid in range(1, n_lbls) if areas[cid] > 0]

            yy_m, xx_m = np.indices((H_f, W_f))
            sum_y = np.bincount(m2d_use.reshape(-1), weights=yy_m.reshape(-1), minlength=n_lbls)
            sum_x = np.bincount(m2d_use.reshape(-1), weights=xx_m.reshape(-1), minlength=n_lbls)

            df_cols: dict[str, Any] = {
                "cell_id": np.array(valid_cids, dtype=np.int64),
                "area_px": areas[valid_cids].astype(np.int64),
                "centroid_y": (sum_y[valid_cids] / np.maximum(areas[valid_cids], 1)).astype(np.float32),
                "centroid_x": (sum_x[valid_cids] / np.maximum(areas[valid_cids], 1)).astype(np.float32),
            }

            key_alias = {
                "queried_amplitude": "amp",
                "amp_phys_locked": "amp",
                "amp_phys": "amp",
                "queried_z_score": "z_score",
                "z_score_locked": "z_score",
                "frequencies_mhz": "freq_mhz",
                "freq_mhz": "freq_mhz",
                "queried_phase_difference": "phase_diff_rad",
                "lock_in": "lock_in",
                "lock_in_x": "lock_in_x",
                "lock_in_y": "lock_in_y",
                "lock_in_phase": "lock_in_phase_rad",
                "levels": "mean_adu",
            }
            for raw_k, tensor in agg.items():
                if raw_k.endswith("_sd"):
                    continue
                short_k = key_alias.get(raw_k, raw_k)
                arr_cn = tensor[:, valid_cids].detach().cpu().numpy().astype(np.float32)
                for c in range(arr_cn.shape[0]):
                    col_k = f"ch{c}_{short_k}"
                    if col_k not in df_cols:
                        df_cols[col_k] = arr_cn[c]
                    if raw_k == "lock_in_phase":
                        df_cols[f"ch{c}_lock_in_phase_deg"] = np.rad2deg(arr_cn[c])

            # Convenience derived metrics: Carrier Load & % dF/F
            car_amp_col = f"ch{car_idx}_amp"
            if car_amp_col in df_cols:
                car_denom = np.maximum(df_cols[car_amp_col], 1e-6)
                for c in range(C_f):
                    if f"ch{c}_lock_in" in df_cols:
                        df_cols[f"ch{c}_load"] = df_cols[f"ch{c}_lock_in"] / car_denom
                    if f"ch{c}_mean_adu" in df_cols and f"ch{c}_lock_in" in df_cols:
                        df_cols[f"ch{c}_pct_dFF"] = 100.0 * df_cols[f"ch{c}_lock_in"] / np.maximum(df_cols[f"ch{c}_mean_adu"], 1e-3)

            has_unmix = False
            eff_theta2_summary = float(seat_2_angle_deg)
            if include_dual_phase_unmix:
                rc = int(readout_channel)
                if f"ch{rc}_lock_in_x" not in df_cols or f"ch{rc}_lock_in_y" not in df_cols:
                    raise RuntimeError(
                        f"Dual-Phase Unmix requires `lock_in_x` / `lock_in_y` on channel {rc}. "
                        "Re-run FFT with `return lock-in` enabled."
                    )
                lx_v = df_cols[f"ch{rc}_lock_in_x"]
                ly_v = df_cols[f"ch{rc}_lock_in_y"]
                if seat_2_source == "Live 2nd Carrier Channel":
                    s2c = int(seat_2_channel)
                    if f"ch{s2c}_lock_in_x" not in df_cols:
                        raise RuntimeError(f"Live 2nd Carrier channel {s2c} is not present in this FFT result.")
                    th2_v = np.rad2deg(np.arctan2(df_cols[f"ch{s2c}_lock_in_y"], df_cols[f"ch{s2c}_lock_in_x"])) + float(seat_2_offset_deg)
                    eff_theta2_summary = float(np.nanmedian(th2_v))
                else:
                    th2_v = float(seat_2_angle_deg)

                unm = unmix_dual_phase(lx_v, ly_v, theta_1_deg=float(seat_1_angle_deg), theta_2_deg=th2_v)
                df_cols["seat_1_amp"] = unm["seat_1"]
                df_cols["seat_2_amp"] = unm["seat_2"]
                df_cols["vif"] = np.broadcast_to(unm["vif"], unm["seat_1"].shape).astype(np.float32)
                df_cols["seat_2_theta_deg"] = np.broadcast_to(unm["theta_2_deg"], unm["seat_1"].shape).astype(np.float32)
                if car_amp_col in df_cols:
                    car_denom = np.maximum(df_cols[car_amp_col], 1e-6)
                    df_cols["seat_1_load"] = df_cols["seat_1_amp"] / car_denom
                    df_cols["seat_2_load"] = df_cols["seat_2_amp"] / car_denom
                if f"ch{rc}_mean_adu" in df_cols:
                    g_denom = np.maximum(df_cols[f"ch{rc}_mean_adu"], 1e-3)
                    df_cols["seat_1_pct_dFF"] = 100.0 * df_cols["seat_1_amp"] / g_denom
                    df_cols["seat_2_pct_dFF"] = 100.0 * df_cols["seat_2_amp"] / g_denom
                has_unmix = True

            df = pd.DataFrame(df_cols)
            out_label = f"SingleCell_FFT ({sel_name})"
            if show_summary_plot and len(df) > 0:
                summary_fig = _build_static_summary_figure(
                    df,
                    readout_ch=int(readout_channel),
                    has_unmix=has_unmix,
                    seat_1_deg=float(seat_1_angle_deg),
                    seat_2_deg=eff_theta2_summary,
                    title=out_label,
                )

            if paint_property != "None" and len(df) > 0:
                p_col = _pick_paint_column(df, paint_property, int(readout_channel))
                if p_col is not None:
                    paint_df = df[["cell_id", p_col]].copy()
                    paint_df[p_col] = pd.to_numeric(paint_df[p_col], errors="coerce").fillna(0.0).astype(np.float32)
                    painted = map_data_onto_mask(torch.from_numpy(m2d_use), paint_df, p_col).numpy().astype(np.float32)
                    extra_layers.append(
                        {
                            "name": f"CellMap_{p_col}",
                            "data": painted,
                            "colormap": "turbo" if "freq" in p_col else "magma",
                            "metadata": {"source": "extract_single_cell", "property": p_col},
                        }
                    )

    extract_single_cell_widget._last_summary_fig = summary_fig
    if summary_fig is not None and show_summary_plot:
        _show_matplotlib_dialog(summary_fig, title=out_label)

    lbl_src_path = getattr(getattr(lbl_layer, "source", None), "path", None)
    if not lbl_src_path:
        lbl_meta = getattr(lbl_layer, "metadata", None) or {}
        lbl_src_path = lbl_meta.get("source_path")

    dual_phase_step = None
    if bool(include_dual_phase_unmix):
        s2_cli = "carrier_channel" if str(seat_2_source) == "Live 2nd Carrier Channel" else "fixed"
        dp_src = "cwt" if (source_mode == "Selected Results History" and _is_nested_timefreq_dict(sel_obj)) else "fft"
        dp_params = {
            "source": dp_src,
            "readout_channel": int(readout_channel),
            "seat_1_angle_deg": float(seat_1_angle_deg),
            "seat_2_source": s2_cli,
        }
        if s2_cli == "carrier_channel":
            dp_params["seat_2_channel"] = int(seat_2_channel)
            dp_params["seat_2_offset_deg"] = float(seat_2_offset_deg)
        else:
            dp_params["seat_2_angle_deg"] = float(seat_2_angle_deg)
        dual_phase_step = {
            "type": "dual_phase_unmix",
            "name": "unmix_dual_phase",
            "kind": "stage",
            "params": dp_params,
        }

    return {
        "action": "add_single_cell_table",
        "name": out_label,
        "dataframe": df,
        "viewer_layers": extra_layers,
        "summary_fig": summary_fig,
        "open_in_cell_explorer": bool(open_in_cell_explorer),
        "labels_layer_name": str(lbl_layer.name),
        "labels_data": np.asarray(lbl_layer.data),
        "labels_source_path": str(lbl_src_path) if lbl_src_path else None,
        "spatial_weight": str(spatial_weight),
        "dual_phase_step": dual_phase_step,
    }


def _pick_paint_column(df: pd.DataFrame, paint_property: str, readout_ch: int) -> Optional[str]:
    """Select the single-cell DataFrame column matching the requested `paint_property` and readout channel."""
    if paint_property in ("seat_1_amp", "seat_2_amp"):
        return paint_property if paint_property in df.columns else None
    cands = [f"ch{readout_ch}_{paint_property}", f"ch0_{paint_property}", paint_property]
    for c in cands:
        if c in df.columns:
            return c
    return None


def _sync_extract_unmix_ui(*_: Any) -> None:
    """Toggle progressive disclosure of 2x2 Dual-Phase Unmixing controls inside `extract_single_cell_widget`."""
    w = extract_single_cell_widget
    show_u = bool(w.include_dual_phase_unmix.value)
    is_live = str(w.seat_2_source.value) == "Live 2nd Carrier Channel"
    for sub in (w.readout_channel, w.seat_1_angle_deg, w.seat_2_source):
        sub.visible = show_u
        sub.enabled = show_u
    w.seat_2_angle_deg.visible = show_u and (not is_live)
    w.seat_2_angle_deg.enabled = show_u and (not is_live)
    for sub in (w.seat_2_channel, w.seat_2_offset_deg):
        sub.visible = show_u and is_live
        sub.enabled = show_u and is_live


extract_single_cell_widget._get_selected_result_cb = None
extract_single_cell_widget._last_summary_fig = None
extract_single_cell_widget.sync_unmix_ui = _sync_extract_unmix_ui
extract_single_cell_widget.include_dual_phase_unmix.changed.connect(_sync_extract_unmix_ui)
extract_single_cell_widget.seat_2_source.changed.connect(_sync_extract_unmix_ui)
_sync_extract_unmix_ui()


@magicgui(
    call_button="Unmix Dual-Phase Maps",
    readout_channel={
        "label": "readout channel",
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index carrying the multiplexed fluorophore (e.g. 1 = GFP carrying on-MinD + on-MinE sensors).\n"
            "Default: 1. Uses the selected Results History FFT, CWT, or STFT lock-in phasors `(lock_in_x, lock_in_y)` with zero re-transform."
        ),
    },
    seat_1_angle_deg={
        "label": "seat 1 angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Carrier-relative phase angle of Seat 1 (Front Seat) in degrees.\n"
            "Default: 0.0° (synchronous with MinD carpet)."
        ),
    },
    seat_2_source={
        "label": "seat 2 basis source",
        "choices": ["Fixed Angle", "Live 2nd Carrier Channel"],
        "tooltip": (
            "How the Seat 2 (Back Seat) basis angle θ₂ is supplied:\n"
            "• Fixed Angle (default): Applies one canonical angle (e.g. −34°) across the field — works on 2-channel `[MinD, GFP]` movies.\n"
            "• Live 2nd Carrier Channel: Uses the measured phase of a live 2nd carrier channel (e.g. Ch 2 = EBFP-MinE) smoothed locally to suppress shot noise."
        ),
    },
    seat_2_angle_deg={
        "label": "seat 2 angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Canonical carrier-relative phase angle of Seat 2 (Back Seat) when using Fixed Angle mode.\n"
            "Default: −34.0° (trailing MinE ring)."
        ),
    },
    seat_2_channel={
        "label": "2nd carrier channel",
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index of the live second carrier (e.g. 2 = EBFP-MinE) when using Live 2nd Carrier Channel mode.\n"
            "Default: 2."
        ),
        "visible": False,
    },
    seat_2_offset_deg={
        "label": "seat 2 cargo offset (deg)",
        "min": -90.0,
        "max": 90.0,
        "step": 1.0,
        "tooltip": (
            "Optional angular offset added to the live 2nd carrier's phase angle.\n"
            "Default: 0.0° (use −8.0° for cargo preferentially enriched on the trailing rear edge of MinE)."
        ),
        "visible": False,
    },
    min_sep_deg={
        "label": "min angle separation (deg)",
        "min": 2.0,
        "max": 60.0,
        "step": 1.0,
        "tooltip": (
            "Minimum angular separation |θ₂ − θ₁| required to invert the 2×2 matrix; pixels narrower than this are masked to NaN.\n"
            "Default: 10.0° (guards against noise amplification when seats become collinear)."
        ),
    },
)
def dual_phase_unmix_pixels_widget(
    readout_channel: int = 1,
    seat_1_angle_deg: float = 0.0,
    seat_2_source: str = "Fixed Angle",
    seat_2_angle_deg: float = -34.0,
    seat_2_channel: int = 2,
    seat_2_offset_deg: float = 0.0,
    min_sep_deg: float = 10.0,
) -> Any:
    """Unmix pixelwise `Unmixed_Seat1` and `Unmixed_Seat2` maps/movies from a Results History lock-in dict."""
    getter = getattr(dual_phase_unmix_pixels_widget, "_get_selected_result_cb", None)
    sel_name, sel_obj = getter() if callable(getter) else (None, None)
    if sel_obj is None or not isinstance(sel_obj, dict):
        raise RuntimeError(
            "Select an FFT, CWT, or STFT result in `Results History` (generated with `return lock-in` checked) first."
        )

    attrs = sel_obj.get("_attrs") if isinstance(sel_obj.get("_attrs"), dict) else {}
    rc = int(readout_channel)
    s2c = int(seat_2_channel)

    if _is_nested_timefreq_dict(sel_obj):
        if rc not in sel_obj or "lock_in_x" not in sel_obj[rc] or "lock_in_y" not in sel_obj[rc]:
            raise RuntimeError(
                f"Channel {rc} lacks `lock_in_x` / `lock_in_y`. Re-run CWT or STFT with `return lock-in` enabled."
            )
        lx = sel_obj[rc]["lock_in_x"].float()  # (T, B, Y, X)
        ly = sel_obj[rc]["lock_in_y"].float()
        if lx.dim() == 4 and lx.shape[1] == 1:
            lx = lx[:, 0]
            ly = ly[:, 0]
        if seat_2_source == "Live 2nd Carrier Channel":
            if s2c not in sel_obj or "lock_in_x" not in sel_obj[s2c]:
                raise RuntimeError(f"Live 2nd Carrier channel {s2c} lacks lock-in phasors in this result.")
            x2 = sel_obj[s2c]["lock_in_x"].float()
            y2 = sel_obj[s2c]["lock_in_y"].float()
            if x2.dim() == 4 and x2.shape[1] == 1:
                x2 = x2[:, 0]
                y2 = y2[:, 0]
            # Smooth spatially by 3x3 average to stabilize per-pixel live phase estimate
            x2_s = torch.nn.functional.avg_pool2d(x2.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
            y2_s = torch.nn.functional.avg_pool2d(y2.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
            th2 = torch.rad2deg(torch.atan2(y2_s, x2_s)) + float(seat_2_offset_deg)
        else:
            th2 = float(seat_2_angle_deg)
        t_scale = float(attrs.get("hop_length") or attrs.get("temporal_stride") or 1.0)
        layer_scale = (t_scale, 1.0, 1.0)
    else:
        if "lock_in_x" not in sel_obj or "lock_in_y" not in sel_obj:
            raise RuntimeError(
                "Selected FFT result lacks `lock_in_x` / `lock_in_y`. Re-run FFT with `return lock-in` enabled."
            )
        # Prefer spatially smoothed Cartesian maps for pixel-level unmixing when enabled
        lx_all = torch.as_tensor(sel_obj.get("lock_in_x_smooth", sel_obj["lock_in_x"])).float()
        ly_all = torch.as_tensor(sel_obj.get("lock_in_y_smooth", sel_obj["lock_in_y"])).float()
        if rc >= int(lx_all.shape[0]):
            raise RuntimeError(f"Readout channel {rc} out of range for {lx_all.shape[0]}-channel result.")
        lx = lx_all[rc]
        ly = ly_all[rc]
        if seat_2_source == "Live 2nd Carrier Channel":
            if s2c >= int(lx_all.shape[0]):
                raise RuntimeError(f"2nd carrier channel {s2c} out of range for {lx_all.shape[0]}-channel result.")
            x2_s = torch.nn.functional.avg_pool2d(lx_all[s2c][None, None], kernel_size=3, stride=1, padding=1)[0, 0]
            y2_s = torch.nn.functional.avg_pool2d(ly_all[s2c][None, None], kernel_size=3, stride=1, padding=1)[0, 0]
            th2 = torch.rad2deg(torch.atan2(y2_s, x2_s)) + float(seat_2_offset_deg)
        else:
            th2 = float(seat_2_angle_deg)
        layer_scale = (1.0, 1.0)

    res = unmix_dual_phase(
        lx,
        ly,
        theta_1_deg=float(seat_1_angle_deg),
        theta_2_deg=th2,
        min_sep_deg=float(min_sep_deg),
    )
    s1_np = res["seat_1"].detach().cpu().numpy().astype(np.float32)
    s2_np = res["seat_2"].detach().cpu().numpy().astype(np.float32)
    vif_t = res["vif"].expand_as(res["seat_1"]) if res["vif"].shape != res["seat_1"].shape else res["vif"]
    vif_np = vif_t.detach().cpu().numpy().astype(np.float32)

    base_meta = {
        "source": "dual_phase_unmix",
        "parent_result": sel_name,
        "readout_channel": rc,
        "seat_1_angle_deg": float(seat_1_angle_deg),
        "seat_2_source": "carrier_channel" if str(seat_2_source) == "Live 2nd Carrier Channel" else "fixed",
        "seat_2_angle_deg": float(seat_2_angle_deg),
        "seat_2_channel": int(seat_2_channel),
        "seat_2_offset_deg": float(seat_2_offset_deg),
        "min_sep_deg": float(min_sep_deg),
        "unmix_source_kind": "cwt" if _is_nested_timefreq_dict(sel_obj) else "fft",
        "acquisition": attrs.get("acquisition") or {},
    }
    viewer_layers = [
        {
            "name": f"Unmixed_Seat1_ch{rc}",
            "data": s1_np,
            "scale": layer_scale,
            "colormap": "magma",
            "metadata": dict(base_meta, seat="seat_1"),
        },
        {
            "name": f"Unmixed_Seat2_ch{rc}",
            "data": s2_np,
            "scale": layer_scale,
            "colormap": "viridis",
            "metadata": dict(base_meta, seat="seat_2"),
        },
    ]
    return {
        "Unmixed_Seat1": s1_np,
        "Unmixed_Seat2": s2_np,
        "Unmixed_VIF": vif_np,
        "_attrs": {
            "job_type": "dual_phase_unmix",
            **base_meta,
            "_viewer_layers": viewer_layers,
        },
    }


def _sync_pixel_unmix_ui(*_: Any) -> None:
    """Toggle fixed-angle vs live 2nd-carrier controls inside `dual_phase_unmix_pixels_widget`."""
    w = dual_phase_unmix_pixels_widget
    is_live = str(w.seat_2_source.value) == "Live 2nd Carrier Channel"
    w.seat_2_angle_deg.visible = not is_live
    w.seat_2_angle_deg.enabled = not is_live
    for sub in (w.seat_2_channel, w.seat_2_offset_deg):
        sub.visible = is_live
        sub.enabled = is_live


dual_phase_unmix_pixels_widget._get_selected_result_cb = None
dual_phase_unmix_pixels_widget.sync_unmix_ui = _sync_pixel_unmix_ui
dual_phase_unmix_pixels_widget.seat_2_source.changed.connect(_sync_pixel_unmix_ui)
_sync_pixel_unmix_ui()


def load_mask_array_from_file(path: str | Path) -> np.ndarray:
    """
    Load an external 2D/3D integer segmentation mask (Cellpose `_masks.tif`/`_seg.npy`,
    PNG, TIFF, or NumPy `.npy`/`.npz`) into a clean `int32` label array.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mask file not found: {p}")

    suf = p.suffix.lower()
    arr = None
    if suf == ".npy":
        loaded = np.load(str(p), allow_pickle=True)
        if isinstance(loaded, np.ndarray) and loaded.ndim == 0 and isinstance(loaded.item(), dict):
            d = loaded.item()
            for key in ("masks", "labels", "mask", "label"):
                if key in d and d[key] is not None:
                    arr = np.asarray(d[key])
                    break
            if arr is None:
                raise ValueError(f"Cellpose/NumPy dict '{p.name}' has no 'masks' or 'labels' key.")
        else:
            arr = np.asarray(loaded)
    elif suf == ".npz":
        with np.load(str(p), allow_pickle=False) as z:
            for key in ("masks", "labels", "mask", "label"):
                if key in z:
                    arr = np.asarray(z[key])
                    break
            if arr is None and len(z.files) > 0:
                arr = np.asarray(z[z.files[0]])
    elif suf in (".tif", ".tiff"):
        import tifffile

        arr = np.asarray(tifffile.imread(str(p)))
    else:
        try:
            import imageio.v3 as iio

            arr = np.asarray(iio.imread(str(p)))
        except Exception:
            from PIL import Image as PILImage

            arr = np.asarray(PILImage.open(str(p)))

    if arr is None:
        raise ValueError(f"Could not decode segmentation mask array from '{p}'.")
    arr = np.squeeze(arr)
    if arr.ndim < 2 or arr.ndim > 3:
        raise ValueError(f"Expected a 2D (Y, X) or 3D (T/Z, Y, X) label mask, got shape {tuple(arr.shape)}.")
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(np.nan_to_num(arr, nan=0.0))
    return arr.astype(np.int32, copy=False)


@magicgui(
    call_button="Attach Masks to Workspace",
    mask_source={
        "label": "mask source",
        "choices": ["From File (TIFF / PNG / NPY)", "From Napari Labels Layer"],
        "tooltip": (
            "Choose where to load external segmentation masks from:\n"
            "• From File: Browse for a Cellpose `_masks.tif`, `_seg.npy`, `.png`, or `.npy` mask file on disk (automatically records `masks = ...` in the Workspace's `ingest` `.toml` stage).\n"
            "• From Napari Labels Layer: Bind an already-loaded napari Labels layer to the active Workspace."
        ),
    },
    mask_file={
        "label": "mask file",
        "widget_type": "FileEdit",
        "mode": "r",
        "filter": "Mask Files (*.tif *.tiff *.png *.npy *.npz);;All Files (*)",
        "tooltip": (
            "Path to an external Cellpose or custom integer mask file (`.tif`, `.tiff`, `.png`, `.npy`, Cellpose `_seg.npy`, or `.npz`).\n"
            "Its path is saved on the Workspace's `ingest` step so `Export .toml` automatically ingests your masks."
        ),
    },
    labels_layer_name={
        "label": "napari labels layer",
        "choices": _labels_layer_choices,
        "tooltip": (
            "Existing napari Labels layer to bind to the active Workspace (its source path is preserved for `.toml` export when loaded from disk)."
        ),
        "visible": False,
    },
    add_to_viewer={
        "label": "add as Labels layer",
        "tooltip": (
            "Also display the attached mask as a napari Labels layer overlaid on your movie.\n"
            "Default: True."
        ),
    },
)
def attach_masks_widget(
    mask_source: str = "From File (TIFF / PNG / NPY)",
    mask_file: pathlib.Path = pathlib.Path(""),
    labels_layer_name: str = "Auto (Active / Latest Labels)",
    add_to_viewer: bool = True,
) -> Any:
    """Attach external Cellpose / TIFF / NPY masks (or an existing Labels layer) to the active Workspace."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found.")

    if str(mask_source).startswith("From File"):
        raw_p = str(mask_file or "").strip()
        if not raw_p or raw_p == ".":
            raise ValueError("Choose a mask file (`.tif`, `.png`, `.npy`, or Cellpose `_seg.npy`) first.")
        p = Path(raw_p).expanduser().resolve()
        masks_arr = load_mask_array_from_file(p)
        mask_path = str(p)
        stem = p.stem
        if stem.lower().endswith("_seg"):
            stem = stem[:-4]
        layer_name = stem or "Attached_Masks"
        do_add_layer = bool(add_to_viewer)
    else:
        lbl_layer = _resolve_labels_layer(viewer, labels_layer_name)
        masks_arr = _normalize_mask_array(lbl_layer.data, erode_rim_px=0).astype(np.int32, copy=False)
        src_p = getattr(getattr(lbl_layer, "source", None), "path", None)
        if not src_p:
            src_p = (getattr(lbl_layer, "metadata", None) or {}).get("source_path")
        mask_path = os.path.abspath(str(src_p)) if src_p else None
        layer_name = str(lbl_layer.name)
        do_add_layer = False

    uniq = np.unique(masks_arr)
    n_cells = int(np.sum(uniq > 0))
    if n_cells == 0:
        raise ValueError(f"Mask '{layer_name}' contains no positive cell label IDs (> 0).")

    return {
        "action": "attach_workspace_masks",
        "masks": masks_arr,
        "mask_path": mask_path,
        "layer_name": layer_name,
        "add_to_viewer": do_add_layer,
        "n_cells": n_cells,
    }


def _sync_attach_masks_ui(*_: Any) -> None:
    """Show file picker vs Labels dropdown depending on `mask_source`."""
    w = attach_masks_widget
    from_file = str(w.mask_source.value).startswith("From File")
    w.mask_file.visible = from_file
    w.mask_file.enabled = from_file
    w.add_to_viewer.visible = from_file
    w.add_to_viewer.enabled = from_file
    w.labels_layer_name.visible = not from_file
    w.labels_layer_name.enabled = not from_file


attach_masks_widget.sync_ui = _sync_attach_masks_ui
attach_masks_widget.mask_source.changed.connect(_sync_attach_masks_ui)
_sync_attach_masks_ui()
