"""
napari_cellstream._cell_explorer_widget

Embedded Single-Cell Scatter, Bidirectional Full-FOV Cell Inspector, and
Chained Interactive Gating widget for `napari-cellstream`.

Brings `cellstream-explorer` scatter/polygon-gating capabilities directly into
the unified `cellstream` Zarr + Napari full-field workflow:
  1. Auto-discovers companion single-cell tables (`fft_cells_table`, `cells_table`,
     sibling `*_cells.parquet` / `.csv`, cropped `cells/cell_*` attrs, or live
     mask + feature synthesis) when loading Zarr stores into `Results History`.
  2. Interactive 2D scatter (`X`, `Y`, `Color By`, `Log X/Y`, colormap + auto/manual
     range, optional `*_sd` column hiding).
  3. Bidirectional Scatter <-> Full-FOV linking:
     - Click a point -> highlights cell contour on the FOV (`Shapes` callout +
       `Labels.selected_label`), optional camera zoom, and syncs `SpectralWidget`
       Pixel Inspector to the cell's interior carrier-peak pixel.
     - Click a cell on the FOV `Labels` layer -> highlights that cell on the scatter
       plot and displays its full metric summary.
  4. Chained polygon & box gating (`AND` history) with live `Gated Masks` FOV
     filtering, `cellstream-explorer`-compatible JSON scheme Save/Load, table
     export, and direct push back to `Results History`.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.widgets import PolygonSelector, RectangleSelector, SpanSelector
import numpy as np
import pandas as pd
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage as ndi
import torch

logger = logging.getLogger(__name__)


COLORMAPS: List[str] = [
    "turbo",
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "RdBu_r",
    "coolwarm",
    "cividis",
]

INSPECTOR_SYNC_MODES: Tuple[str, ...] = (
    "Peak Carrier px",
    "Phase-Aligned (Continuous)",
    "Pole A-B (Carrier-Aligned)",
    "Cell Mean",
)

MASK_KEY_CANDIDATES: Tuple[str, ...] = (
    "masks",
    "mask",
    "masks_3d",
    "whole_cell_masks",
    "window_masks",
    "gated_masks",
)


def is_mask_key_or_array(key: str, arr: Any) -> bool:
    """Return True if a Results History entry represents an integer segmentation mask."""
    k_low = str(key).strip().lower()
    if k_low in MASK_KEY_CANDIDATES:
        return True
    if "mask" in k_low and isinstance(arr, (np.ndarray, torch.Tensor)):
        dt = arr.dtype if isinstance(arr, np.ndarray) else arr.detach().cpu().numpy().dtype
        return bool(np.issubdtype(dt, np.integer) or dt == bool)
    return False


def _to_numpy(arr: Any) -> Optional[np.ndarray]:
    if arr is None or getattr(arr, "is_lazy", False):
        return None
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "shape") and hasattr(arr, "__getitem__"):
        try:
            return np.asarray(arr[...])
        except Exception:
            return None
    return None


def _is_raw_movie_layer(lyr: Any) -> bool:
    """Return True if a napari Image layer represents an input/preprocessed movie rather than a derived spectral map."""
    from napari.layers import Image

    if not isinstance(lyr, Image):
        return False
    data = getattr(lyr, "data", None)
    if data is None:
        return False
    lmeta = getattr(lyr, "metadata", None) or {}
    src = str(lmeta.get("source", "") or "").lower()
    if src in (
        "fft",
        "cwt",
        "stft",
        "dual_phase_unmix",
        "fm_auto_segment_2d",
        "fm_auto_segment_timeseries",
        "extract_single_cell",
        "false_color",
    ):
        return False
    if getattr(data, "is_lazy", False):
        return True
    ndim = int(getattr(data, "ndim", 0))
    if ndim >= 4 and int(data.shape[0]) >= 4:
        return True
    if ndim == 3 and int(data.shape[0]) >= 16:
        return True
    return False


def collapse_mask_to_2d(mask_arr: np.ndarray) -> np.ndarray:
    """Collapse a 2D/3D/4D integer mask array to a 2D `(Y, X)` label map for 2D FOV selection/contours."""
    m = np.asarray(mask_arr)
    while m.ndim > 2:
        # Take max projection along leading T/Z/singleton axes so integer cell IDs remain intact
        m = np.max(m, axis=0)
    return m.astype(np.int32, copy=False)


def _read_table_file(path: Path) -> Optional[pd.DataFrame]:
    """Read a Parquet or CSV single-cell table safely."""
    if not path.is_file():
        return None
    suf = path.suffix.lower()
    try:
        if suf == ".parquet":
            return pd.read_parquet(path)
        if suf in (".csv", ".tsv"):
            sep = "\t" if suf == ".tsv" else ","
            return pd.read_csv(path, sep=sep)
    except Exception as exc:
        logger.warning(f"Could not read table {path}: {exc}")
    return None


def _resolve_candidate_table_path(raw_path: str, zarr_dir: Path) -> Optional[Path]:
    """Resolve an attr table path directly or relative to a moved `.zarr` parent folder."""
    if not raw_path:
        return None
    p = Path(str(raw_path))
    candidates = [
        p,
        zarr_dir.parent / p.name,
        zarr_dir / p.name,
    ]
    # Also check `.csv` fallback if `.parquet` was written as `.csv`
    expanded: List[Path] = []
    for c in candidates:
        expanded.append(c)
        if c.suffix.lower() == ".parquet":
            expanded.append(c.with_suffix(".csv"))
    for c in expanded:
        if c.is_file():
            return c
    return None


def _extract_cropped_cells_df_from_zarr(zarr_root: Any) -> Optional[pd.DataFrame]:
    """Build a single-cell DataFrame from cropped `cells/cell_*` or `cell_*` Zarr groups (`cellstream-explorer` format)."""
    if not hasattr(zarr_root, "keys"):
        return None
    container = None
    if "cells" in zarr_root and hasattr(zarr_root["cells"], "keys"):
        c_grp = zarr_root["cells"]
        if any(str(k).startswith("cell_") for k in c_grp.keys()):
            container = c_grp
    if container is None and any(str(k).startswith("cell_") for k in zarr_root.keys()):
        container = zarr_root
    if container is None:
        return None

    rows: List[Dict[str, Any]] = []
    for key in sorted(container.keys()):
        k_str = str(key)
        if not k_str.startswith("cell_"):
            continue
        grp = container[key]
        attrs = dict(getattr(grp, "attrs", {}) or {})
        row: Dict[str, Any] = {"cell_key": k_str}
        suffix = k_str[len("cell_") :]
        if "cell_id" not in attrs and suffix.isdigit():
            row["cell_id"] = int(suffix)
        for ak, av in attrs.items():
            if isinstance(av, (int, float, str, bool)) or av is None:
                row[str(ak)] = av
        rows.append(row)
    if not rows:
        return None
    return pd.DataFrame(rows)


def synthesize_cell_dataframe_from_result_dict(
    result_dict: Dict[str, Any],
    source_name: str = "result",
) -> Optional[pd.DataFrame]:
    """Synthesize a single-cell summary DataFrame directly from `masks` + full-field maps in a result dict."""
    if not isinstance(result_dict, dict):
        return None

    mask_np: Optional[np.ndarray] = None
    for mk in MASK_KEY_CANDIDATES:
        if mk in result_dict:
            cand = _to_numpy(result_dict[mk])
            if cand is not None and cand.ndim >= 2:
                mask_np = cand
                break
    if mask_np is None:
        return None

    mask_2d = collapse_mask_to_2d(mask_np)
    H, W = mask_2d.shape
    cell_ids = [int(x) for x in np.unique(mask_2d) if int(x) > 0]
    if not cell_ids:
        return None

    attrs = result_dict.get("_attrs") if isinstance(result_dict.get("_attrs"), dict) else {}
    acq = attrs.get("acquisition") if isinstance((attrs or {}).get("acquisition"), dict) else {}
    ch_names: List[str] = list(acq.get("channel_names") or []) if isinstance(acq, dict) else []

    def _ch_label(c_idx: int) -> str:
        if 0 <= c_idx < len(ch_names) and str(ch_names[c_idx]).strip():
            clean = str(ch_names[c_idx]).strip().replace(" ", "_")
            return clean
        return f"ch{c_idx}"

    scalar_maps_2d: Dict[str, np.ndarray] = {}

    def _collect_2d_maps(prefix: str, d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if k == "_attrs" or str(k) in MASK_KEY_CANDIDATES:
                continue
            if isinstance(v, dict):
                sub_pfx = f"{prefix}{k}_" if prefix else f"{k}_"
                _collect_2d_maps(sub_pfx, v)
                continue
            arr = _to_numpy(v)
            if arr is None or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
                continue
            if arr.shape == (H, W):
                scalar_maps_2d[f"{prefix}{k}"] = arr.astype(np.float32, copy=False)
            elif arr.ndim == 3 and arr.shape[-2:] == (H, W) and arr.shape[0] <= 16:
                for ci in range(arr.shape[0]):
                    scalar_maps_2d[f"{_ch_label(ci)}_{prefix}{k}"] = arr[ci].astype(np.float32, copy=False)
            elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-2:] == (H, W) and arr.shape[1] <= 16:
                for ci in range(arr.shape[1]):
                    scalar_maps_2d[f"{_ch_label(ci)}_{prefix}{k}"] = arr[0, ci].astype(np.float32, copy=False)

    _collect_2d_maps("", result_dict)

    # Also compute mean intensity levels from `processed` or `raw_timeseries` if present
    for ts_key in ("raw_timeseries", "processed"):
        ts_arr = _to_numpy(result_dict.get(ts_key))
        if ts_arr is not None and ts_arr.ndim == 4 and ts_arr.shape[-2:] == (H, W) and ts_arr.shape[1] <= 16:
            mean_c = np.nanmean(ts_arr.astype(np.float32), axis=0)
            for ci in range(mean_c.shape[0]):
                col_nm = f"{_ch_label(ci)}_levels"
                if col_nm not in scalar_maps_2d:
                    scalar_maps_2d[col_nm] = mean_c[ci]
            break

    rows: List[Dict[str, Any]] = []
    for cid in cell_ids:
        m = mask_2d == cid
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        row: Dict[str, Any] = {
            "cell_id": int(cid),
            "area_px": int(len(ys)),
            "centroid_y": float(ys.mean()),
            "centroid_x": float(xs.mean()),
            "source": str(source_name),
        }
        for col_name, fmap in scalar_maps_2d.items():
            vals = fmap[m]
            finite = vals[np.isfinite(vals)]
            row[f"{col_name}_mean"] = float(np.mean(finite)) if len(finite) else float("nan")
        rows.append(row)

    return pd.DataFrame(rows) if rows else None


def write_dataframe_to_zarr_group(root_group: Any, table_name: str, df: pd.DataFrame) -> None:
    """
    Embed a single-cell `pd.DataFrame` directly inside `<zarr>/tables/<table_name>`
    using pure numeric/boolean 1D Zarr arrays + JSON string metadata (Zarr v2 & v3 compatible).
    """
    if df is None or len(df) == 0:
        return
    tables_grp = root_group.require_group("tables")
    if table_name in tables_grp:
        del tables_grp[table_name]
    tgrp = tables_grp.create_group(table_name)

    def _put_1d(grp: Any, key: str, arr: np.ndarray) -> None:
        if hasattr(grp, "create_array"):
            try:
                grp.create_array(key, data=arr, overwrite=True)
                return
            except TypeError:
                grp.create_array(name=key, data=arr, overwrite=True)
                return
        grp.array(key, arr, overwrite=True)

    col_order = [str(c) for c in df.columns]
    str_cols: Dict[str, List[Any]] = {}
    col_dtypes: Dict[str, str] = {}

    for col in df.columns:
        cname = str(col)
        s = df[col]
        col_dtypes[cname] = str(s.dtype)
        if pd.api.types.is_bool_dtype(s):
            _put_1d(tgrp, cname, s.to_numpy(dtype=np.bool_, copy=True))
        elif pd.api.types.is_integer_dtype(s) and not s.isna().any():
            _put_1d(tgrp, cname, s.to_numpy(dtype=np.int64, copy=True))
        elif pd.api.types.is_numeric_dtype(s):
            _put_1d(tgrp, cname, pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True))
        else:
            str_cols[cname] = [None if pd.isna(v) else str(v) for v in s.tolist()]

    tgrp.attrs["format"] = "cellstream_table_v1"
    tgrp.attrs["n_rows"] = int(len(df))
    tgrp.attrs["columns"] = col_order
    tgrp.attrs["dtypes"] = col_dtypes
    tgrp.attrs["string_columns"] = str_cols


def read_dataframe_from_zarr_group(table_group: Any) -> Optional[pd.DataFrame]:
    """Reconstruct a `pd.DataFrame` embedded inside `<zarr>/tables/<table_name>`."""
    attrs = dict(getattr(table_group, "attrs", {}) or {})
    if attrs.get("format") != "cellstream_table_v1":
        return None
    cols = list(attrs.get("columns") or [])
    str_cols = dict(attrs.get("string_columns") or {})
    data: Dict[str, Any] = {}
    for col in cols:
        if hasattr(table_group, "__contains__") and col in table_group:
            data[col] = np.asarray(table_group[col][...])
        elif col in str_cols:
            data[col] = str_cols[col]
    return pd.DataFrame(data) if data else None


def discover_zarr_cell_dataframes(
    zarr_dir: str | os.PathLike,
    zarr_root: Any,
    loaded_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Auto-discover single-cell measurement DataFrames associated with a unified `cellstream` Zarr store.

    Checks (in priority order):
      0. Self-contained `<zarr>/tables/*` embedded Zarr table groups (no external Parquet required)
      1. `zarr_root.attrs` (`fft_cells_table`, `cells_table`, `tracks_table`)
      2. Sibling `<stem>_fft_cells.parquet`/`.csv` and `<stem>_cells.parquet`/`.csv`
      3. Cropped `cells/cell_*` or `cell_*` Zarr group attributes (`cellstream-explorer` stores)
      4. On-the-fly synthesis from `masks` + full-field Zarr maps if no table exists
    """
    zpath = Path(os.path.abspath(str(zarr_dir)))
    stem = zpath.name[:-5] if zpath.name.lower().endswith(".zarr") else zpath.stem

    # 0. Check embedded `/tables/*` directly inside the Zarr store first
    embedded_items: List[Tuple[str, pd.DataFrame]] = []
    if hasattr(zarr_root, "__contains__") and "tables" in zarr_root:
        t_root = zarr_root["tables"]
        if hasattr(t_root, "keys"):
            name_map = {
                "fft_cells": "fft_cell_data",
                "fft_cell_data": "fft_cell_data",
                "cells": "cell_data",
                "cell_data": "cell_data",
                "tracks": "tracks_data",
                "tracks_data": "tracks_data",
            }
            for tname in sorted(t_root.keys()):
                df_emb = read_dataframe_from_zarr_group(t_root[tname])
                if df_emb is not None and len(df_emb) > 0:
                    lbl = name_map.get(str(tname), f"{tname}_data" if not str(tname).endswith("_data") else str(tname))
                    embedded_items.append((lbl, df_emb))

    found_by_file: Dict[Path, Tuple[str, pd.DataFrame]] = {}
    embedded_labels = {lbl for lbl, _ in embedded_items}
    attrs = dict(getattr(zarr_root, "attrs", {}) or {})

    attr_candidates = [
        ("fft_cell_data", attrs.get("fft_cells_table")),
        ("cell_data", attrs.get("cells_table")),
        ("tracks_data", attrs.get("tracks_table")),
    ]
    for k_attr, v_attr in attrs.items():
        if str(k_attr).endswith("_table") and k_attr not in ("fft_cells_table", "cells_table", "tracks_table"):
            label = str(k_attr)[: -len("_table")] + "_data"
            attr_candidates.append((label, v_attr))

    for key_label, raw_p in attr_candidates:
        if key_label in embedded_labels:
            continue
        if isinstance(raw_p, str) and raw_p.strip():
            resolved = _resolve_candidate_table_path(raw_p, zpath)
            if resolved is not None and resolved.resolve() not in found_by_file:
                df = _read_table_file(resolved)
                if df is not None and len(df) > 0:
                    found_by_file[resolved.resolve()] = (key_label, df)

    sibling_specs = [
        ("fft_cell_data", zpath.parent / f"{stem}_fft_cells.parquet"),
        ("fft_cell_data", zpath.parent / f"{stem}_fft_cells.csv"),
        ("cell_data", zpath.parent / f"{stem}_cells.parquet"),
        ("cell_data", zpath.parent / f"{stem}_cells.csv"),
    ]
    for key_label, cand_p in sibling_specs:
        if key_label in embedded_labels:
            continue
        if cand_p.is_file() and cand_p.resolve() not in found_by_file:
            df = _read_table_file(cand_p)
            if df is not None and len(df) > 0:
                found_by_file[cand_p.resolve()] = (key_label, df)

    out: Dict[str, pd.DataFrame] = {}
    items = embedded_items + list(found_by_file.values())
    if len(items) == 1:
        # Expose single table cleanly as `cell_data`
        out["cell_data"] = items[0][1]
    else:
        for key_label, df in items:
            final_k = key_label
            idx = 2
            while final_k in out:
                final_k = f"{key_label}_{idx}"
                idx += 1
            out[final_k] = df

    if not out:
        cropped_df = _extract_cropped_cells_df_from_zarr(zarr_root)
        if cropped_df is not None and len(cropped_df) > 0:
            out["cell_data"] = cropped_df

    if not out and isinstance(loaded_dict, dict):
        synth_df = synthesize_cell_dataframe_from_result_dict(loaded_dict, source_name=stem)
        if synth_df is not None and len(synth_df) > 0:
            out["cell_data"] = synth_df

    return out


def _choose_smart_default_columns(cols: Sequence[str]) -> Tuple[str, str, str]:
    """Pick informative initial `(x_col, y_col, color_col)` defaults for single-cell oscillation tables."""
    if not cols:
        return ("", "", "None")
    if len(cols) == 1:
        return (cols[0], cols[0], "None")

    def _find_first(predicates: Sequence[Callable[[str], bool]]) -> Optional[str]:
        for pred in predicates:
            for c in cols:
                cl = c.lower()
                if cl.endswith("_sd"):
                    continue
                if pred(cl):
                    return c
        return None

    # Dual-phase unmixed tables (`seat_1_amp` vs `seat_2_amp`) take top visual priority
    col_lower = {c.lower(): c for c in cols}
    if "seat_1_amp" in col_lower and "seat_2_amp" in col_lower:
        x_col = col_lower["seat_1_amp"]
        y_col = col_lower["seat_2_amp"]
        color_col = _find_first(
            [
                lambda s: ("frequencies_mhz_mean" in s or "freq_mhz" in s) and ("561" in s or "mind" in s or "ch0" in s or "freq_mhz_mean" in s),
                lambda s: "freq" in s and "mhz" in s,
                lambda s: "vif" == s,
                lambda s: "lock_in_z" in s,
            ]
        ) or "None"
        return (x_col, y_col, color_col)

    # Prefer expression / *_levels_mean / *_mean_adu or D_mean on X
    x_col = _find_first(
        [
            lambda s: "levels" in s and ("488" in s or "green" in s or "e_" in s),
            lambda s: "levels" in s,
            lambda s: s == "ch1_mean_adu",
            lambda s: s in ("ch0_mean_adu", "d_mean", "ch0_mean", "ch1_mean"),
            lambda s: s.endswith("_mean_adu"),
            lambda s: "queried_amplitude_mean" in s or "amp_phys_mean" in s or s == "ch0_amp",
            lambda s: s not in ("cell_id", "track_id", "centroid_x", "centroid_y", "area_px") and "argmax" not in s,
        ]
    ) or cols[0]

    # Prefer lock_in_z, z_score, lock_in, or E_mean on Y (distinct from x_col)
    y_col = _find_first(
        [
            lambda s: "lock_in_z_mean" in s and ("488" in s or "green" in s) and s != x_col.lower(),
            lambda s: "lock_in_z_mean" in s and s != x_col.lower(),
            lambda s: s == "ch1_lock_in_z" and s != x_col.lower(),
            lambda s: "lock_in_z" in s and s != x_col.lower(),
            lambda s: s == "ch1_lock_in" and s != x_col.lower(),
            lambda s: s in ("e_mean", "z_score_mean", "ch1_mean") and s != x_col.lower(),
            lambda s: ("queried_z_score_mean" in s or "z_score" in s) and s != x_col.lower(),
            lambda s: s != x_col.lower() and s not in ("cell_id", "track_id"),
        ]
    )
    if not y_col or y_col == x_col:
        y_col = next((c for c in cols if c != x_col), cols[0])

    # Prefer carrier frequency or phase/lock-in on Color
    color_col = _find_first(
        [
            lambda s: ("frequencies_mhz_mean" in s or "freq_mhz" in s) and ("561" in s or "mind" in s or "freq_mhz_mean" in s),
            lambda s: "freq" in s and "mhz" in s,
            lambda s: "lock_in_z" in s and s not in (x_col.lower(), y_col.lower()),
            lambda s: "z_score" in s and s not in (x_col.lower(), y_col.lower()),
        ]
    ) or "None"

    return (x_col, y_col, color_col)


def compute_cell_contour_polygons_yx(mask_2d: np.ndarray, cell_id: int, pad_px: float = 1.5) -> List[np.ndarray]:
    """
    Build crisp 2D boundary/callout polygon(s) in `(row_y, col_x)` pixel coordinates
    around `mask_2d == cell_id` for Napari `Shapes` overlay.
    """
    m = mask_2d == int(cell_id)
    if not np.any(m):
        return []

    slices = ndi.find_objects(m.astype(np.uint8))
    if not slices or slices[0] is None:
        return []
    sy, sx = slices[0]
    y0 = max(0.0, float(sy.start) - pad_px)
    y1 = min(float(mask_2d.shape[0]), float(sy.stop - 1) + pad_px)
    x0 = max(0.0, float(sx.start) - pad_px)
    x1 = min(float(mask_2d.shape[1]), float(sx.stop - 1) + pad_px)

    # Outer callout rectangle in Napari (row_y, col_x) coordinates
    rect = np.array(
        [
            [y0, x0],
            [y0, x1],
            [y1, x1],
            [y1, x0],
        ],
        dtype=np.float32,
    )
    return [rect]


def compute_cell_inspector_traces(
    movie_data: Any,
    mask_2d: np.ndarray,
    cell_id: int,
    mode: str = "Phase-Aligned (Continuous)",
    carrier_channel: int = 0,
    z_index: Optional[int] = None,
    dt_s: Optional[float] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Extract a multi-channel `(T, C)` single-cell time trace for the Pixel Inspector.

    Supported modes:
      - `"Phase-Aligned (Continuous)"`: carrier-derived complex spatial phase alignment
        via the analytic (Hilbert) signal with zero-sum common-mode rejection on waves.
      - `"Pole A-B (Carrier-Aligned)"`: carrier-defined bipolar `(Pole A - Pole B) / 2`
        trace using pure real spatial weights along the principal standing-wave axis.
      - `"Cell Mean"`: plain unweighted spatial average across all mask pixels.
    """
    from scipy.signal import hilbert

    m2d = np.asarray(mask_2d)
    mov_hw = tuple(int(s) for s in getattr(movie_data, "shape", ())[-2:])
    if len(mov_hw) == 2 and m2d.shape != mov_hw:
        m2d = (
            torch.nn.functional.interpolate(
                torch.from_numpy(m2d.astype(np.float32))[None, None],
                size=mov_hw,
                mode="nearest",
            )[0, 0]
            .long()
            .numpy()
        )

    ys, xs = np.nonzero(m2d == int(cell_id))
    if len(ys) == 0:
        return None

    is_lazy = bool(getattr(movie_data, "is_lazy", False))
    if is_lazy:
        if hasattr(movie_data, "extract_roi"):
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            roi_raw = movie_data.extract_roi(y0=y0, y1=y1, x0=x0, x1=x1)
            roi = (
                roi_raw.detach().cpu().numpy().astype(np.float64)
                if isinstance(roi_raw, torch.Tensor)
                else np.asarray(roi_raw, dtype=np.float64)
            )
            if roi.ndim == 3:
                roi = roi[:, None, :, :]
            elif roi.ndim == 5:
                zi = int(np.clip(z_index if z_index is not None else (roi.shape[1] // 2), 0, roi.shape[1] - 1))
                roi = roi[:, zi]
            pix = roi[:, :, ys - y0, xs - x0]
        else:
            return None
    else:
        ndim = int(getattr(movie_data, "ndim", np.ndim(movie_data)))
        if ndim == 5:
            Z = int(movie_data.shape[1])
            zi = int(np.clip(z_index if z_index is not None else (Z // 2), 0, Z - 1))
            pix = np.asarray(movie_data[:, zi, :, ys, xs], dtype=np.float64)
        elif ndim == 4:
            pix = np.asarray(movie_data[:, :, ys, xs], dtype=np.float64)
        elif ndim == 3:
            pix = np.asarray(movie_data[:, ys, xs], dtype=np.float64)[:, None, :]
        else:
            return None

    if pix.ndim != 3:
        return None
    T, C, N = pix.shape
    if T < 4 or C < 1 or N < 1:
        return None

    mode_low = str(mode).strip().lower()
    if mode_low.startswith("cell mean"):
        # Plain unweighted spatial average (note: traveling wave crests and troughs partially cancel across the cell)
        traces_tc = np.nanmean(pix, axis=-1)
        return {
            "traces_tc": traces_tc,
            "mode_short": "Cell Mean",
            "save_slug": "cell_mean",
            "n_pixels": int(N),
        }

    # Linearly detrend each pixel along time to remove slow photobleaching ramps before carrier phase estimation
    pix_clean = np.nan_to_num(pix, nan=0.0)
    pix_c = pix_clean - np.mean(pix_clean, axis=0, keepdims=True)
    t_lin = np.linspace(-1.0, 1.0, T, dtype=np.float64)
    denom_t = max(float(np.sum(t_lin ** 2)), 1e-12)
    slope = np.sum(pix_c * t_lin[:, None, None], axis=0, keepdims=True) / denom_t
    pix_det = pix_c - slope * t_lin[:, None, None]

    # Estimate the cell's dominant carrier frequency bin k0 and each pixel's carrier phase strictly from the carrier channel
    car_ch = int(np.clip(int(carrier_channel), 0, C - 1))
    win = np.hanning(T) if T >= 4 else np.ones(T, dtype=np.float64)
    f_car = np.fft.rfft(pix_det[:, car_ch, :] * win[:, None], axis=0)  # (n_f, N)
    n_f = int(f_car.shape[0])

    # Restrict the carrier peak search to the biological mHz oscillation band when camera frame interval dt_s is known
    k_lo, k_hi = min(2, max(1, n_f - 1)), max(1, n_f - 1)
    if dt_s is not None and float(dt_s) > 0:
        freqs_mhz = np.fft.rfftfreq(T, d=float(dt_s)) * 1000.0
        if min_freq_mhz is not None and float(min_freq_mhz) > 0:
            cand_lo = np.where(freqs_mhz >= float(min_freq_mhz))[0]
            if len(cand_lo) > 0:
                k_lo = max(1, int(cand_lo[0]))
        if max_freq_mhz is not None and float(max_freq_mhz) > 0:
            cand_hi = np.where(freqs_mhz <= float(max_freq_mhz))[0]
            if len(cand_hi) > 0:
                k_hi = max(1, int(cand_hi[-1]))
        if k_hi < k_lo:
            k_lo, k_hi = 1, max(1, n_f - 1)
    else:
        freqs_mhz = None

    pow_bins = np.sum(np.abs(f_car[k_lo : k_hi + 1, :]) ** 2, axis=1)
    k0 = k_lo + int(np.argmax(pow_bins))
    z_car = f_car[k0, :]  # (N,) complex128
    freq0_mhz = float(freqs_mhz[k0]) if freqs_mhz is not None else None

    amp_sum = float(np.sum(np.abs(z_car)))
    if amp_sum < 1e-12:
        traces_tc = np.mean(pix_det, axis=-1)
        return {
            "traces_tc": traces_tc,
            "mode_short": "Cell Mean",
            "save_slug": "cell_mean",
            "n_pixels": int(N),
            "carrier_freq_mhz": freq0_mhz,
        }

    # Complex conjugate u_i = conj(z_car_i) rotates each pixel back by -phi_car(i) and weights it by local carrier amplitude
    u = np.conj(z_car)
    coherence_r = float(np.abs(np.sum(u)) / amp_sum)

    if mode_low.startswith("pole"):
        # Partition the cell into opposite standing-wave poles (Pole A vs Pole B) along principal phase axis theta0
        # using pure real spatial weights so `(Pole A - Pole B) / 2` preserves sharp pole-to-pole wave waveforms
        z_pole = (z_car - np.mean(z_car)) if (coherence_r <= 0.85 and N >= 2) else z_car
        sq_sum = np.sum(z_pole ** 2)
        sq_scale = float(np.sum(np.abs(z_pole) ** 2))
        theta0 = (
            0.5 * float(np.angle(sq_sum))
            if abs(sq_sum) > 1e-6 * max(sq_scale, 1e-18)
            else float(np.angle(z_pole[int(np.argmax(np.abs(z_pole)))]))
        )
        proj = np.real(z_pole * np.exp(-1j * theta0))
        pos_m = proj > 0
        neg_m = proj < 0
        if np.any(pos_m) and np.any(neg_m):
            wa = proj[pos_m] / np.sum(proj[pos_m])
            wb = (-proj[neg_m]) / np.sum(-proj[neg_m])
            mean_a = np.tensordot(pix_det[:, :, pos_m], wa, axes=([-1], [0]))
            mean_b = np.tensordot(pix_det[:, :, neg_m], wb, axes=([-1], [0]))
            traces_tc = 0.5 * (mean_a - mean_b)
        else:
            w_abs = np.abs(z_car) / amp_sum
            traces_tc = np.tensordot(pix_det, w_abs, axes=([-1], [0]))
        return {
            "traces_tc": traces_tc,
            "mode_short": "Pole A-B",
            "save_slug": "pole_ab",
            "n_pixels": int(N),
            "carrier_freq_mhz": freq0_mhz,
        }

    # Continuous carrier-phase alignment: rotate every pixel's Hilbert analytic signal by its carrier phase offset
    # so traveling wave crests align constructively across the cell while zero-sum centering rejects global flicker
    if coherence_r <= 0.85 and N >= 2:
        w_cpx = u - np.mean(u)
    else:
        w_cpx = u
    w_norm = float(np.sum(np.abs(w_cpx)))
    if w_norm < 1e-12:
        w_cpx = u / amp_sum
    else:
        w_cpx = w_cpx / w_norm

    analytic = hilbert(pix_det, axis=0)  # (T, C, N) complex128
    traces_tc = np.real(np.tensordot(analytic, w_cpx, axes=([-1], [0])))
    return {
        "traces_tc": traces_tc,
        "mode_short": "Phase-Aligned",
        "save_slug": "phase_aligned",
        "n_pixels": int(N),
        "carrier_freq_mhz": freq0_mhz,
        "coherence_r": coherence_r,
    }


class CellExplorerWidget(QWidget):
    """
    Interactive Single-Cell Scatter, Bidirectional Full-FOV Cell Inspector,
    and Chained Gating window/dock widget for `napari-cellstream`.
    """

    cell_selected = Signal(int)
    gate_updated = Signal(object)

    def __init__(
        self,
        viewer: Any,
        spectral_widget: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.spectral_widget = spectral_widget

        self.setWindowTitle("CellStream • Single-Cell Explorer & Gating")
        self.setMinimumSize(320, 300)
        self.resize(960, 560)
        self.setStyleSheet(
            """
            QWidget { background-color: #1c2026; color: #e6edf3; font-size: 12px; }
            QGroupBox {
                border: 1px solid #30363d;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 8px;
                font-weight: 600;
                color: #c9d1d9;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton {
                background-color: #262c36;
                border: 1px solid #3b434f;
                border-radius: 4px;
                padding: 4px 9px;
                color: #e6edf3;
            }
            QPushButton:hover { border-color: #58a6ff; color: #ffffff; }
            QPushButton:checked { background-color: #1f6feb; border-color: #58a6ff; color: #ffffff; }
            QComboBox, QDoubleSpinBox, QSpinBox, QListWidget {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 3px 6px;
                color: #e6edf3;
            }
            """
        )

        # Data & linking state
        self.df: pd.DataFrame = pd.DataFrame()
        self.root_data: Optional[Dict[str, Any]] = None
        self.root_name: str = "Result"
        self.table_key: str = "cell_data"
        self.id_col: str = "cell_id"

        self.numeric_cols_all: List[str] = []
        self.numeric_cols_visible: List[str] = []
        self.inside_gate: np.ndarray = np.ones(0, dtype=bool)
        self.gating_history: List[Dict[str, Any]] = []
        self.selected_cell_id: Optional[int] = None

        self._masks_layer: Optional[Any] = None
        self._timeseries_layer: Optional[Any] = None
        self._highlight_layer_name: str = "Selected_Cell_Highlight"
        self._gated_layer_name: str = "Gated_Masks"
        self._pre_gate_mask_opacity: Optional[float] = None

        # Active ROI selector & 1D histogram range-gate state
        self._roi_selector: Optional[Any] = None
        self._pending_vertices: Optional[np.ndarray] = None
        self._updating_controls: bool = False
        self._colorbar: Optional[Any] = None
        self._plotted_indices: np.ndarray = np.empty(0, dtype=int)
        self._plotted_xy: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._hist_span: Optional[Any] = None
        self._hist_preview_range: Optional[Tuple[str, float, float]] = None
        self._hist_bar_patches: List[Any] = []
        self._hist_bin_centers: np.ndarray = np.empty(0, dtype=np.float64)
        self._hist_data_bounds: Tuple[float, float] = (0.0, 1.0)
        self._hist_dragging: bool = False
        self._fov_click_callback: Optional[Any] = None
        self._dock_widget_ref: Optional[Any] = None

        self._build_ui()
        self._attach_viewer_callbacks()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    @staticmethod
    def _make_shrinkable_combo(min_chars: int = 8) -> QComboBox:
        """Create a `QComboBox` whose long item strings never lock the window's minimum width."""
        cb = QComboBox()
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(min_chars)
        cb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        cb.currentTextChanged.connect(cb.setToolTip)
        return cb

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(4)

        # Horizontal splitter: Left = 1:1 Scatter Canvas + Readout | Right = Scrollable Controls & Gating
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setChildrenCollapsible(True)

        # ---------------- LEFT PANE: Top bar + [1D Histogram | 1:1 Scatter] + Selected Cell Readout ----------------
        plot_frame = QFrame()
        plot_frame.setMinimumSize(180, 180)
        plot_layout = QVBoxLayout(plot_frame)
        plot_layout.setContentsMargins(0, 0, 2, 0)
        plot_layout.setSpacing(3)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.source_label = QLabel("Source: (no table loaded)")
        self.source_label.setStyleSheet("font-weight: 600; color: #58a6ff;")
        self.source_label.setMinimumWidth(40)
        self.source_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top_bar.addWidget(self.source_label, 1)

        self.load_video_btn = QPushButton("Load Video")
        self.load_video_btn.setToolTip("Zero-copy stream the linked raw movie (.nd2 / .tif) onto the Napari canvas (or locate it if moved)")
        self.load_video_btn.setStyleSheet("QPushButton { color: #79c0ff; font-weight: 600; }")
        self.load_video_btn.clicked.connect(self._on_load_linked_video_clicked)
        self.load_video_btn.setVisible(False)
        top_bar.addWidget(self.load_video_btn, 0)

        self.dock_btn = QPushButton("Dock")
        self.dock_btn.setToolTip("Dock or float this explorer inside the Napari viewer window")
        self.dock_btn.clicked.connect(self.toggle_napari_dock)
        self.dock_btn.setVisible(bool(hasattr(self.viewer, "window") and hasattr(self.viewer.window, "add_dock_widget")))
        top_bar.addWidget(self.dock_btn, 0)
        plot_layout.addLayout(top_bar, 0)

        self.plot_splitter = QSplitter(Qt.Horizontal)
        self.plot_splitter.setChildrenCollapsible(True)

        # ---- 1D Feature Histogram + Interactive Range Gate ----
        self.hist_panel = QFrame()
        self.hist_panel.setMinimumSize(60, 100)
        self.hist_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        hist_layout = QVBoxLayout(self.hist_panel)
        hist_layout.setContentsMargins(0, 0, 2, 0)
        hist_layout.setSpacing(3)

        hist_hdr = QHBoxLayout()
        hist_hdr.setSpacing(4)
        hist_hdr.addWidget(QLabel("1D:"))
        self.hist_col_combo = self._make_shrinkable_combo(min_chars=4)
        self.hist_col_combo.setToolTip(
            "Feature shown in the 1D histogram & range gate ('= Scatter X' follows the scatter X axis, "
            "or choose a 3rd variable such as area_px or ch0_z_score to threshold while watching X vs Y respond live)"
        )
        self.hist_col_combo.currentIndexChanged.connect(self._on_hist_column_changed)
        hist_hdr.addWidget(self.hist_col_combo, 1)

        hist_hdr.addWidget(QLabel("Bins:"), 0)
        self.hist_bins_spin = QSpinBox()
        self.hist_bins_spin.setRange(5, 300)
        self.hist_bins_spin.setSingleStep(5)
        self.hist_bins_spin.setValue(50)
        self.hist_bins_spin.setMinimumWidth(36)
        self.hist_bins_spin.setMaximumWidth(58)
        self.hist_bins_spin.setToolTip("Number of bins for the 1D histogram (5–300; default 50)")
        self.hist_bins_spin.valueChanged.connect(self.update_histogram)
        hist_hdr.addWidget(self.hist_bins_spin, 0)

        self.hist_log_check = QCheckBox("Log")
        self.hist_log_check.setToolTip("Use logarithmic binning and log X scale for the 1D histogram")
        self.hist_log_check.toggled.connect(self._on_hist_log_toggled)
        hist_hdr.addWidget(self.hist_log_check, 0)
        hist_layout.addLayout(hist_hdr, 0)

        self.hist_fig = Figure(figsize=(3.0, 3.8), facecolor="#12161c")
        self.hist_ax = self.hist_fig.add_subplot(111)
        self.hist_canvas = FigureCanvas(self.hist_fig)
        self.hist_canvas.setMinimumSize(60, 90)
        self.hist_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.hist_canvas.setToolTip(
            "Click and drag horizontally across the histogram to sweep a live 1D range gate.\n"
            "Drag either green edge handle to tune bounds while watching scatter points grey out live, then click 'Apply 1D Gate'."
        )
        hist_layout.addWidget(self.hist_canvas, 1)

        hist_gate_grid = QGridLayout()
        hist_gate_grid.setContentsMargins(0, 0, 0, 0)
        hist_gate_grid.setHorizontalSpacing(4)
        hist_gate_grid.setVerticalSpacing(3)

        hist_gate_grid.addWidget(QLabel("Lo:"), 0, 0)
        self.hist_min_spin = QDoubleSpinBox()
        self.hist_min_spin.setRange(-1e12, 1e12)
        self.hist_min_spin.setDecimals(2)
        self.hist_min_spin.setMinimumWidth(34)
        self.hist_min_spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.hist_min_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.hist_min_spin.setToolTip("Lower threshold bound for the live 1D range gate")
        self.hist_min_spin.valueChanged.connect(self._on_hist_spin_edited)
        hist_gate_grid.addWidget(self.hist_min_spin, 0, 1)

        hist_gate_grid.addWidget(QLabel("Hi:"), 0, 2)
        self.hist_max_spin = QDoubleSpinBox()
        self.hist_max_spin.setRange(-1e12, 1e12)
        self.hist_max_spin.setDecimals(2)
        self.hist_max_spin.setMinimumWidth(34)
        self.hist_max_spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.hist_max_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.hist_max_spin.setToolTip("Upper threshold bound for the live 1D range gate")
        self.hist_max_spin.valueChanged.connect(self._on_hist_spin_edited)
        hist_gate_grid.addWidget(self.hist_max_spin, 0, 3)

        self.apply_1d_gate_btn = QPushButton("Apply 1D Gate")
        self.apply_1d_gate_btn.setEnabled(False)
        self.apply_1d_gate_btn.setMinimumWidth(40)
        self.apply_1d_gate_btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.apply_1d_gate_btn.setToolTip(
            "Commit the current [Lo, Hi] 1D range preview into Chained Gating and filter Napari Gated_Masks"
        )
        self.apply_1d_gate_btn.setStyleSheet(
            "QPushButton:enabled { background-color: #238636; border-color: #2ea043; color: #ffffff; font-weight: 600; }"
        )
        self.apply_1d_gate_btn.clicked.connect(self.apply_1d_preview_gate)
        hist_gate_grid.addWidget(self.apply_1d_gate_btn, 1, 0, 1, 3)

        self.reset_1d_btn = QPushButton("Reset")
        self.reset_1d_btn.setEnabled(False)
        self.reset_1d_btn.setMinimumWidth(36)
        self.reset_1d_btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.reset_1d_btn.setToolTip("Clear the unapplied 1D preview span (keeps committed chained gates)")
        self.reset_1d_btn.clicked.connect(self.clear_1d_preview)
        hist_gate_grid.addWidget(self.reset_1d_btn, 1, 3)
        hist_gate_grid.setColumnStretch(1, 1)
        hist_gate_grid.setColumnStretch(3, 1)
        hist_layout.addLayout(hist_gate_grid, 0)

        self.plot_splitter.addWidget(self.hist_panel)

        # ---- 2D Scatter Canvas + Toolbar ----
        scatter_panel = QFrame()
        scatter_panel.setMinimumSize(110, 110)
        scatter_layout = QVBoxLayout(scatter_panel)
        scatter_layout.setContentsMargins(2, 0, 0, 0)
        scatter_layout.setSpacing(2)

        self.fig = Figure(figsize=(4.2, 4.2), facecolor="#12161c")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(100, 100)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.toolbar = NavigationToolbar(self.canvas, scatter_panel)
        self.toolbar.setMinimumWidth(40)
        self.toolbar.setStyleSheet(
            "QToolBar { background-color: #2d333b; border: 1px solid #3b434f; border-radius: 4px; spacing: 2px; padding: 1px; }"
            "QToolButton { background-color: #373e47; border-radius: 3px; padding: 1px; }"
            "QToolButton:hover { background-color: #444c56; }"
        )
        self.canvas.mpl_connect("button_press_event", self._on_canvas_mouse_press)

        scatter_layout.addWidget(self.toolbar, 0)
        scatter_layout.addWidget(self.canvas, 1)
        self.plot_splitter.addWidget(scatter_panel)
        self.plot_splitter.setStretchFactor(0, 2)
        self.plot_splitter.setStretchFactor(1, 3)
        self.plot_splitter.setSizes([260, 440])

        plot_layout.addWidget(self.plot_splitter, 1)

        self.cell_readout_label = QLabel("Click any point (or click a cell on the Napari Masks layer) to inspect.")
        self.cell_readout_label.setWordWrap(False)
        self.cell_readout_label.setMinimumWidth(40)
        self.cell_readout_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cell_readout_label.setStyleSheet(
            "QLabel { background-color: #161b22; border: 1px solid #30363d; border-radius: 4px; "
            "padding: 4px 7px; color: #79c0ff; font-family: monospace; font-size: 11px; }"
        )
        plot_layout.addWidget(self.cell_readout_label, 0)
        main_splitter.addWidget(plot_frame)

        # ---------------- RIGHT PANE: Scrollable Sidebar (Axes, Colormap, Options, Gating) ----------------
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setMinimumSize(120, 140)

        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(2, 0, 2, 0)
        side_layout.setSpacing(6)

        # Masks layer binding row
        mask_row = QHBoxLayout()
        mask_row.setSpacing(4)
        mask_row.addWidget(QLabel("Masks:"))
        self.masks_layer_combo = self._make_shrinkable_combo(min_chars=6)
        self.masks_layer_combo.currentIndexChanged.connect(self._on_masks_layer_combo_changed)
        mask_row.addWidget(self.masks_layer_combo, 1)

        self.measure_layers_btn = QPushButton("Measure")
        self.measure_layers_btn.setToolTip(
            "Build/refresh a single-cell DataFrame from the selected Masks layer and visible Napari Image layers"
        )
        self.measure_layers_btn.clicked.connect(self.measure_from_viewer_layers)
        mask_row.addWidget(self.measure_layers_btn, 0)
        side_layout.addLayout(mask_row)

        # Scatter Axes & Colormap group (clean vertical stack so long column names read easily)
        ctrl_group = QGroupBox("Axes && Colormap")
        ctrl_grid = QGridLayout(ctrl_group)
        ctrl_grid.setContentsMargins(6, 8, 6, 6)
        ctrl_grid.setHorizontalSpacing(5)
        ctrl_grid.setVerticalSpacing(5)
        ctrl_grid.setColumnStretch(1, 1)

        ctrl_grid.addWidget(QLabel("X:"), 0, 0)
        self.x_combo = self._make_shrinkable_combo(min_chars=6)
        self.x_combo.currentIndexChanged.connect(self._on_axis_or_color_changed)
        ctrl_grid.addWidget(self.x_combo, 0, 1)
        self.log_x_check = QCheckBox("Log")
        self.log_x_check.toggled.connect(self.update_plot)
        ctrl_grid.addWidget(self.log_x_check, 0, 2)

        ctrl_grid.addWidget(QLabel("Y:"), 1, 0)
        self.y_combo = self._make_shrinkable_combo(min_chars=6)
        self.y_combo.currentIndexChanged.connect(self._on_axis_or_color_changed)
        ctrl_grid.addWidget(self.y_combo, 1, 1)
        self.log_y_check = QCheckBox("Log")
        self.log_y_check.toggled.connect(self.update_plot)
        ctrl_grid.addWidget(self.log_y_check, 1, 2)

        ctrl_grid.addWidget(QLabel("Color:"), 2, 0)
        self.color_combo = self._make_shrinkable_combo(min_chars=6)
        self.color_combo.currentIndexChanged.connect(self._on_color_column_changed)
        ctrl_grid.addWidget(self.color_combo, 2, 1, 1, 2)

        cmap_row = QHBoxLayout()
        cmap_row.setSpacing(4)
        self.cmap_combo = self._make_shrinkable_combo(min_chars=5)
        self.cmap_combo.addItems(COLORMAPS)
        self.cmap_combo.currentIndexChanged.connect(self.update_plot)
        cmap_row.addWidget(self.cmap_combo, 1)
        cmap_row.addWidget(QLabel("Pt:"))
        self.pt_size_spin = QSpinBox()
        self.pt_size_spin.setRange(6, 220)
        self.pt_size_spin.setValue(34)
        self.pt_size_spin.valueChanged.connect(self.update_plot)
        cmap_row.addWidget(self.pt_size_spin, 0)
        ctrl_grid.addWidget(QLabel("Cmap:"), 3, 0)
        ctrl_grid.addLayout(cmap_row, 3, 1, 1, 2)

        clim_row = QHBoxLayout()
        clim_row.setSpacing(4)
        self.auto_clim_check = QCheckBox("Auto")
        self.auto_clim_check.setChecked(True)
        self.auto_clim_check.setToolTip("Auto-scale colormap to 1st–99th percentile of gated cells")
        self.auto_clim_check.toggled.connect(self._on_auto_clim_toggled)
        clim_row.addWidget(self.auto_clim_check)

        self.cmin_spin = QDoubleSpinBox()
        self.cmin_spin.setRange(-1e12, 1e12)
        self.cmin_spin.setDecimals(2)
        self.cmin_spin.setMinimumWidth(42)
        self.cmin_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.cmin_spin.setEnabled(False)
        self.cmin_spin.valueChanged.connect(self._on_manual_clim_edited)
        clim_row.addWidget(self.cmin_spin, 1)

        self.cmax_spin = QDoubleSpinBox()
        self.cmax_spin.setRange(-1e12, 1e12)
        self.cmax_spin.setDecimals(2)
        self.cmax_spin.setValue(1.0)
        self.cmax_spin.setMinimumWidth(42)
        self.cmax_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.cmax_spin.setEnabled(False)
        self.cmax_spin.valueChanged.connect(self._on_manual_clim_edited)
        clim_row.addWidget(self.cmax_spin, 1)
        ctrl_grid.addLayout(clim_row, 4, 0, 1, 3)

        # 2x3 compact checkbox grid
        chk_grid = QGridLayout()
        chk_grid.setHorizontalSpacing(6)
        chk_grid.setVerticalSpacing(3)

        self.square_aspect_check = QCheckBox("Square 1:1")
        self.square_aspect_check.setChecked(True)
        self.square_aspect_check.setToolTip("Keep scatter plot axes in a 1:1 square aspect ratio")
        self.square_aspect_check.toggled.connect(self.update_plot)
        chk_grid.addWidget(self.square_aspect_check, 0, 0)

        self.hide_sd_check = QCheckBox("Hide *_sd")
        self.hide_sd_check.setChecked(True)
        self.hide_sd_check.setToolTip("Hide per-cell standard deviation (*_sd) columns from axis dropdowns")
        self.hide_sd_check.toggled.connect(self._rebuild_column_combos)
        chk_grid.addWidget(self.hide_sd_check, 0, 1)

        self.hide_rejected_check = QCheckBox("Hide gated")
        self.hide_rejected_check.setChecked(False)
        self.hide_rejected_check.setToolTip("Hide gated-out background points (instead of dimming to dark grey)")
        self.hide_rejected_check.toggled.connect(self._on_hide_rejected_toggled)
        chk_grid.addWidget(self.hide_rejected_check, 1, 0)

        self.zoom_to_cell_check = QCheckBox("Zoom FOV")
        self.zoom_to_cell_check.setChecked(False)
        self.zoom_to_cell_check.setToolTip("Center the Napari camera on the clicked cell")
        chk_grid.addWidget(self.zoom_to_cell_check, 1, 1)

        self.show_hist_check = QCheckBox("1D Hist")
        self.show_hist_check.setChecked(True)
        self.show_hist_check.setToolTip("Show or collapse the side-by-side 1D feature histogram & live range gate panel")
        self.show_hist_check.toggled.connect(self._on_show_hist_toggled)
        chk_grid.addWidget(self.show_hist_check, 2, 0)

        self.sync_inspector_check = QCheckBox("Inspector:")
        self.sync_inspector_check.setChecked(True)
        self.sync_inspector_check.setToolTip(
            "Sync the clicked cell into Spectral Analyzer's 3-row Time / mHz FFT / Spectrogram Inspector"
        )
        self.sync_inspector_check.toggled.connect(self._on_inspector_mode_changed)
        chk_grid.addWidget(self.sync_inspector_check, 3, 0)

        self.inspector_mode_combo = self._make_shrinkable_combo(min_chars=6)
        self.inspector_mode_combo.addItems(list(INSPECTOR_SYNC_MODES))
        self.inspector_mode_combo.setToolTip(
            "Peak Carrier px: single highest carrier-Z pixel inside the mask\n"
            "Phase-Aligned (Continuous): carrier-phase Hilbert alignment across all cell pixels\n"
            "Pole A-B (Carrier-Aligned): carrier-defined bipolar (Pole A - Pole B)/2 cell trace\n"
            "Cell Mean: unweighted spatial average across the cell mask"
        )
        self.inspector_mode_combo.currentIndexChanged.connect(self._on_inspector_mode_changed)
        chk_grid.addWidget(self.inspector_mode_combo, 3, 1)

        ctrl_grid.addLayout(chk_grid, 5, 0, 1, 3)
        side_layout.addWidget(ctrl_group)

        # Chained Gating & FOV Filtering group
        gate_group = QGroupBox("Chained Gating")
        gate_layout = QVBoxLayout(gate_group)
        gate_layout.setContentsMargins(6, 8, 6, 6)
        gate_layout.setSpacing(4)

        g_row1 = QHBoxLayout()
        g_row1.setSpacing(4)
        self.gate_shape_combo = self._make_shrinkable_combo(min_chars=5)
        self.gate_shape_combo.addItems(["Polygon", "Box"])
        g_row1.addWidget(self.gate_shape_combo, 1)

        self.draw_gate_btn = QPushButton("Draw")
        self.draw_gate_btn.setCheckable(True)
        self.draw_gate_btn.setToolTip(
            "Polygon: click vertices, double-click or close first vertex, then click Apply.\n"
            "Box: drag rectangle on scatter, then click Apply."
        )
        self.draw_gate_btn.toggled.connect(self._toggle_draw_gate)
        g_row1.addWidget(self.draw_gate_btn, 1)

        self.apply_gate_btn = QPushButton("Apply")
        self.apply_gate_btn.setEnabled(False)
        self.apply_gate_btn.setStyleSheet(
            "QPushButton:enabled { background-color: #238636; border-color: #2ea043; color: #ffffff; font-weight: 600; }"
        )
        self.apply_gate_btn.clicked.connect(self.apply_drawn_gate)
        g_row1.addWidget(self.apply_gate_btn, 1)
        gate_layout.addLayout(g_row1)

        g_row2 = QHBoxLayout()
        g_row2.setSpacing(4)
        self.undo_gate_btn = QPushButton("Undo")
        self.undo_gate_btn.setEnabled(False)
        self.undo_gate_btn.clicked.connect(self.undo_last_gate)
        g_row2.addWidget(self.undo_gate_btn, 1)

        self.clear_gates_btn = QPushButton("Clear")
        self.clear_gates_btn.setEnabled(False)
        self.clear_gates_btn.clicked.connect(self.clear_gates)
        g_row2.addWidget(self.clear_gates_btn, 1)

        self.sync_fov_gate_check = QCheckBox("Filter FOV")
        self.sync_fov_gate_check.setChecked(True)
        self.sync_fov_gate_check.setToolTip(
            "Maintain a 'Gated_Masks' Labels layer on the FOV showing only cells passing all active gates"
        )
        self.sync_fov_gate_check.toggled.connect(self._sync_gated_masks_layer)
        g_row2.addWidget(self.sync_fov_gate_check, 0)
        gate_layout.addLayout(g_row2)

        self.gate_list_widget = QListWidget()
        self.gate_list_widget.setMinimumSize(50, 34)
        self.gate_list_widget.setMaximumHeight(60)
        gate_layout.addWidget(self.gate_list_widget)

        io_grid = QGridLayout()
        io_grid.setSpacing(4)
        self.save_scheme_btn = QPushButton("Save .json")
        self.save_scheme_btn.setToolTip("Save active chained gating scheme to JSON")
        self.save_scheme_btn.clicked.connect(lambda: self.save_gating_scheme())
        io_grid.addWidget(self.save_scheme_btn, 0, 0)

        self.load_scheme_btn = QPushButton("Load .json")
        self.load_scheme_btn.setToolTip("Load and apply a saved JSON gating scheme")
        self.load_scheme_btn.clicked.connect(lambda: self.load_gating_scheme())
        io_grid.addWidget(self.load_scheme_btn, 0, 1)

        self.push_results_btn = QPushButton("Push -> Results")
        self.push_results_btn.setToolTip(
            "Add the gated DataFrame and gated FOV Masks back into Spectral Analyzer's Results History"
        )
        self.push_results_btn.clicked.connect(self.push_gated_to_results_history)
        io_grid.addWidget(self.push_results_btn, 1, 0)

        self.export_table_btn = QPushButton("Export Table")
        self.export_table_btn.setToolTip("Export gated single-cell table to Parquet or CSV")
        self.export_table_btn.clicked.connect(lambda: self.export_gated_table())
        io_grid.addWidget(self.export_table_btn, 1, 1)
        gate_layout.addLayout(io_grid)

        self.gate_status_label = QLabel("0 / 0 cells (0 gates)")
        self.gate_status_label.setMinimumWidth(40)
        self.gate_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.gate_status_label.setStyleSheet("color: #3fb950; font-weight: 600; font-size: 11px;")
        gate_layout.addWidget(self.gate_status_label)

        side_layout.addWidget(gate_group)
        side_layout.addStretch(1)

        sidebar_scroll.setWidget(side_panel)
        main_splitter.addWidget(sidebar_scroll)
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([700, 245])

        root_layout.addWidget(main_splitter, 1)

    # ------------------------------------------------------------------
    # Viewer Event Wiring
    # ------------------------------------------------------------------
    def _attach_viewer_callbacks(self) -> None:
        if self.viewer is None:
            return
        if self._fov_click_callback is None and hasattr(self.viewer, "mouse_drag_callbacks"):
            self._fov_click_callback = self._on_viewer_mouse_click
            self.viewer.mouse_drag_callbacks.append(self._fov_click_callback)
        if hasattr(self.viewer, "layers") and hasattr(self.viewer.layers, "events"):
            try:
                self.viewer.layers.events.inserted.connect(self._refresh_masks_layer_combo)
                self.viewer.layers.events.removed.connect(self._refresh_masks_layer_combo)
            except Exception:
                pass

    def _detach_viewer_callbacks(self) -> None:
        if self.viewer is None:
            return
        if self._fov_click_callback is not None and hasattr(self.viewer, "mouse_drag_callbacks"):
            try:
                self.viewer.mouse_drag_callbacks.remove(self._fov_click_callback)
            except (ValueError, RuntimeError):
                pass
            self._fov_click_callback = None
        if hasattr(self.viewer, "layers") and hasattr(self.viewer.layers, "events"):
            for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed):
                try:
                    ev.disconnect(self._refresh_masks_layer_combo)
                except Exception:
                    pass

    def toggle_napari_dock(self) -> None:
        """Dock this widget into Napari's main window or pop it back out as a floating Qt window."""
        if not (hasattr(self.viewer, "window") and hasattr(self.viewer.window, "add_dock_widget")):
            return
        if self._dock_widget_ref is None:
            self._dock_widget_ref = self.viewer.window.add_dock_widget(
                self,
                name="CellStream Single-Cell Explorer",
                area="right",
                tabify=True,
            )
            self.dock_btn.setText("Undock")
        else:
            try:
                self.viewer.window.remove_dock_widget(self._dock_widget_ref)
            except Exception:
                pass
            self._dock_widget_ref = None
            self.setParent(None)
            self.setWindowFlags(Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
            self.dock_btn.setText("Dock")
            self.show()
            self.raise_()

    # ------------------------------------------------------------------
    # Data Binding & Layer Resolution
    # ------------------------------------------------------------------
    def set_context(
        self,
        df: pd.DataFrame,
        root_data: Optional[Dict[str, Any]] = None,
        root_name: str = "Result",
        table_key: str = "cell_data",
        auto_populate_canvas: bool = True,
    ) -> None:
        """Load a single-cell DataFrame and link it to its companion FOV masks & movie layers."""
        self._deactivate_roi_selector()
        self.df = df.copy().reset_index(drop=True)
        self.root_data = root_data if isinstance(root_data, dict) else None
        self.root_name = str(root_name or "Result")
        self.table_key = str(table_key or "cell_data")

        if "cell_id" in self.df.columns:
            self.id_col = "cell_id"
        elif "track_id" in self.df.columns:
            self.id_col = "track_id"
        else:
            self.df["cell_id"] = np.arange(1, len(self.df) + 1, dtype=int)
            self.id_col = "cell_id"

        self.inside_gate = np.ones(len(self.df), dtype=bool)
        self.gating_history = []
        self._hist_preview_range = None
        self.selected_cell_id = None
        self.gate_list_widget.clear()
        self._update_gate_buttons()

        safe_base = self.root_name.split("(")[0].strip().replace(" ", "_")
        self._gated_layer_name = f"{safe_base}_Gated_Masks"
        self._highlight_layer_name = "Selected_Cell_Highlight"
        src_txt = f"{self.root_name}  ->  {self.table_key}  ({len(self.df)} cells)"
        self.source_label.setText(src_txt)
        self.source_label.setToolTip(src_txt)

        if auto_populate_canvas:
            # Clear stale references from any previously inspected Workspace/FOV so we bind
            # strictly to this dataset's companion movie and masks.
            self._timeseries_layer = None
            self._masks_layer = None
            self._ensure_companion_fov_layers()
        self._refresh_masks_layer_combo()

        # Identify numeric columns for plotting
        num_df = self.df.select_dtypes(include=[np.number])
        self.numeric_cols_all = [str(c) for c in num_df.columns]
        has_sd = any(c.lower().endswith("_sd") for c in self.numeric_cols_all)
        self.hide_sd_check.blockSignals(True)
        self.hide_sd_check.setChecked(bool(has_sd and len(self.numeric_cols_all) > 16))
        self.hide_sd_check.blockSignals(False)

        self._rebuild_column_combos(pick_smart_defaults=True)
        self._update_load_video_button()
        self._update_gate_status_label()
        self.update_plot()
        self.update_histogram()

    def _resolve_linked_video_path(self) -> Optional[str]:
        if not isinstance(self.root_data, dict):
            return None
        spec_a = self._resolve_workspace_spectral_attrs()
        raw_p = str(
            spec_a.get("source_path")
            or ((spec_a.get("acquisition") or {}).get("source_path") if isinstance(spec_a.get("acquisition"), dict) else "")
            or ""
        ).strip()
        if not raw_p or raw_p.lower().rstrip("/\\").endswith(".zarr"):
            return None
        return raw_p

    def _update_load_video_button(self) -> None:
        if not hasattr(self, "load_video_btn"):
            return
        if self.spectral_widget is None or not hasattr(self.spectral_widget, "load_linked_raw_video_for_workspace"):
            self.load_video_btn.setVisible(False)
            return
        src_p = self._resolve_linked_video_path()
        has_live_layer = self._match_workspace_timeseries_layer() is not None
        if src_p and not has_live_layer:
            fname = os.path.basename(src_p)
            exists_hint = "on disk" if os.path.isfile(src_p) else "not found at saved path — click to locate"
            self.load_video_btn.setVisible(True)
            self.load_video_btn.setToolTip(
                f"Stream linked raw video onto Napari canvas (zero-copy LazyStream):\n{src_p}\nStatus: {exists_hint}"
            )
            self.load_video_btn.setText("Load Video" if os.path.isfile(src_p) else "Locate Video")
        else:
            self.load_video_btn.setVisible(False)

    def _on_load_linked_video_clicked(self) -> None:
        if self.spectral_widget is None or not hasattr(self.spectral_widget, "load_linked_raw_video_for_workspace"):
            return
        lyr = self.spectral_widget.load_linked_raw_video_for_workspace(ws_dict=self.root_data, show_dialog=True)
        if lyr is not None:
            self._timeseries_layer = lyr
            self._update_load_video_button()
            if self.selected_cell_id is not None and self.sync_inspector_check.isChecked():
                self._on_inspector_mode_changed()

    def _match_workspace_timeseries_layer(self) -> Optional[Any]:
        """Match an existing Napari movie Image layer belonging specifically to `self.root_data`."""
        from napari.layers import Image

        if self.viewer is None:
            return None
        existing_images = [lyr for lyr in self.viewer.layers if isinstance(lyr, Image)]
        movie_cands = [lyr for lyr in existing_images if _is_raw_movie_layer(lyr)]
        if not movie_cands:
            return None
        if not isinstance(self.root_data, dict):
            return movie_cands[-1]

        root_attrs = self.root_data.get("_attrs") if isinstance(self.root_data.get("_attrs"), dict) else {}
        root_src_path = str(root_attrs.get("source_path") or "").strip()
        ws_stem = self.root_name.replace("Workspace:", "").strip()

        # Priority 1: Match by exact object identity (`processed` preferred over `raw_timeseries`)
        for img_key in ("processed", "raw_timeseries"):
            src_obj = self.root_data.get(img_key)
            if src_obj is None:
                continue
            for lyr in reversed(movie_cands):
                if lyr.data is src_obj:
                    return lyr

        # Priority 2: Match non-lazy `processed` / `raw_timeseries` by exact shape + first-frame content
        for img_key in ("processed", "raw_timeseries"):
            src_obj = self.root_data.get(img_key)
            if src_obj is None or getattr(src_obj, "is_lazy", False):
                continue
            src_arr = _to_numpy(src_obj)
            if src_arr is None or src_arr.ndim < 3:
                continue
            for lyr in reversed(movie_cands):
                if getattr(lyr.data, "is_lazy", False):
                    continue
                try:
                    if tuple(lyr.data.shape) == tuple(src_arr.shape) and np.array_equal(lyr.data[0], src_arr[0]):
                        return lyr
                except Exception:
                    continue

        # Priority 3: Match `LazyMovieStream` or ingested movie by `source_path`
        if root_src_path:
            for lyr in reversed(movie_cands):
                lmeta = getattr(lyr, "metadata", None) or {}
                lpath = str(
                    lmeta.get("source_path")
                    or getattr(lyr.data, "source_path", "")
                    or getattr(lyr.data, "_path", "")
                    or getattr(lyr.data, "path", "")
                    or ""
                ).strip()
                if lpath and lpath == root_src_path:
                    return lyr

        # Priority 4: Match by Workspace stem appearing in layer name
        if ws_stem and ws_stem.lower() not in ("result", "workspace"):
            for lyr in reversed(movie_cands):
                if ws_stem in str(getattr(lyr, "name", "")):
                    return lyr

        return None

    def _ensure_companion_fov_layers(self) -> None:
        """Ensure the companion `masks` Labels layer and matching movie layer for THIS dataset exist in Napari."""
        from napari.layers import Image, Labels

        if self.viewer is None or not isinstance(self.root_data, dict):
            return

        attrs = self.root_data.get("_attrs") if isinstance(self.root_data.get("_attrs"), dict) else {}
        acq = attrs.get("acquisition") if isinstance((attrs or {}).get("acquisition"), dict) else {}
        layer_meta = {"acquisition": acq} if acq else {}
        if attrs.get("source_path"):
            layer_meta["source_path"] = str(attrs["source_path"])

        # 1. Bind specifically to this Workspace's timeseries movie rather than another open Workspace
        matched_movie = self._match_workspace_timeseries_layer()
        if matched_movie is not None:
            self._timeseries_layer = matched_movie
        else:
            existing_images = [lyr for lyr in self.viewer.layers if isinstance(lyr, Image)]
            movie_cands = [lyr for lyr in existing_images if _is_raw_movie_layer(lyr)]
            added_movie = False
            for img_key in ("processed", "raw_timeseries"):
                if img_key in self.root_data and self.root_data[img_key] is not None:
                    raw_obj = self.root_data[img_key]
                    if getattr(raw_obj, "is_lazy", False):
                        kw = {"name": f"{self.root_name}_{img_key}", "metadata": dict(layer_meta)}
                        if self.spectral_widget is not None and hasattr(self.spectral_widget, "_resolve_napari_scale"):
                            sc = self.spectral_widget._resolve_napari_scale(raw_obj, acq)
                            if sc is not None:
                                kw["scale"] = sc
                        self._timeseries_layer = self.viewer.add_image(raw_obj, **kw)
                        added_movie = True
                        break
                    arr = _to_numpy(raw_obj)
                    if arr is not None and arr.ndim >= 3:
                        kw = {"name": f"{self.root_name}_{img_key}", "metadata": dict(layer_meta)}
                        if self.spectral_widget is not None and hasattr(self.spectral_widget, "_resolve_napari_scale"):
                            sc = self.spectral_widget._resolve_napari_scale(arr, acq)
                            if sc is not None:
                                kw["scale"] = sc
                        self._timeseries_layer = self.viewer.add_image(arr, **kw)
                        added_movie = True
                        break
            if not added_movie:
                if movie_cands:
                    self._timeseries_layer = movie_cands[-1]
                elif not existing_images:
                    bg_added = False
                    for img_key in ("structural", "z_score"):
                        if img_key in self.root_data:
                            arr = _to_numpy(self.root_data[img_key])
                            if arr is not None and arr.ndim >= 2:
                                kw = {"name": f"{self.root_name}_{img_key}", "metadata": dict(layer_meta)}
                                if self.spectral_widget is not None and hasattr(self.spectral_widget, "_resolve_napari_scale"):
                                    sc = self.spectral_widget._resolve_napari_scale(arr, acq)
                                    if sc is not None:
                                        kw["scale"] = sc
                                self._timeseries_layer = self.viewer.add_image(arr, **kw)
                                bg_added = True
                                break
                    if not bg_added and isinstance(self.root_data.get("fft"), dict):
                        fft_d = self.root_data["fft"]
                        ml_arr = None
                        for fk in ("processed", "raw_timeseries"):
                            if isinstance(fft_d.get(fk), dict) and "mean_levels" in fft_d[fk]:
                                ml_arr = _to_numpy(fft_d[fk]["mean_levels"])
                                break
                        if ml_arr is None and "mean_levels" in fft_d:
                            ml_arr = _to_numpy(fft_d["mean_levels"])
                        if ml_arr is not None and ml_arr.ndim >= 2:
                            if ml_arr.ndim == 4 and ml_arr.shape[0] == 1:
                                ml_arr = ml_arr[0]
                            kw = {"name": f"{self.root_name}_mean_levels", "metadata": dict(layer_meta)}
                            if self.spectral_widget is not None and hasattr(self.spectral_widget, "_resolve_napari_scale"):
                                sc = self.spectral_widget._resolve_napari_scale(ml_arr, acq)
                                if sc is not None:
                                    kw["scale"] = sc
                            self.viewer.add_image(ml_arr, **kw)

        # 2. Bind specifically to this Workspace's `masks` Labels layer by object identity or exact label content
        mask_raw = None
        mask_arr = None
        mask_key_found = None
        for mk in MASK_KEY_CANDIDATES:
            if mk in self.root_data:
                cand = _to_numpy(self.root_data[mk])
                if cand is not None and cand.ndim >= 2:
                    mask_raw = self.root_data[mk]
                    mask_arr = cand
                    mask_key_found = mk
                    break

        if mask_arr is not None:
            mask_int = mask_arr.astype(np.int32, copy=False)
            # Search newest -> oldest so exact identity / exact array content matches THIS Workspace's masks
            for lyr in reversed(list(self.viewer.layers)):
                if isinstance(lyr, Labels) and not lyr.name.endswith("_Gated_Masks"):
                    if lyr.data is mask_raw or lyr.data is mask_arr:
                        self._masks_layer = lyr
                        return
                    try:
                        if tuple(lyr.data.shape) == tuple(mask_int.shape) and np.array_equal(lyr.data, mask_int):
                            self._masks_layer = lyr
                            return
                    except Exception:
                        continue
            kw_lbl = {"name": f"{self.root_name}_{mask_key_found}", "metadata": dict(layer_meta)}
            if self.spectral_widget is not None and hasattr(self.spectral_widget, "_resolve_napari_scale"):
                sc = self.spectral_widget._resolve_napari_scale(mask_int, acq)
                if sc is not None:
                    kw_lbl["scale"] = sc
            self._masks_layer = self.viewer.add_labels(mask_int, **kw_lbl)

    def _refresh_masks_layer_combo(self, event: Any = None) -> None:
        from napari.layers import Labels

        if self.viewer is None:
            return
        label_layers = [
            lyr for lyr in self.viewer.layers if isinstance(lyr, Labels) and not lyr.name.endswith("_Gated_Masks")
        ]
        prev_name = self._masks_layer.name if self._masks_layer is not None else self.masks_layer_combo.currentText()
        self.masks_layer_combo.blockSignals(True)
        self.masks_layer_combo.clear()
        if not label_layers:
            self.masks_layer_combo.addItem("(none)")
            self._masks_layer = None
        else:
            names = [lyr.name for lyr in label_layers]
            self.masks_layer_combo.addItems(names)
            if prev_name in names:
                idx = names.index(prev_name)
                self.masks_layer_combo.setCurrentIndex(idx)
                self._masks_layer = label_layers[idx]
            else:
                self.masks_layer_combo.setCurrentIndex(len(label_layers) - 1)
                self._masks_layer = label_layers[-1]
        self.masks_layer_combo.blockSignals(False)

    def _on_masks_layer_combo_changed(self, idx: int) -> None:
        from napari.layers import Labels

        if self.viewer is None or idx < 0:
            return
        name = self.masks_layer_combo.currentText()
        if name in self.viewer.layers and isinstance(self.viewer.layers[name], Labels):
            self._masks_layer = self.viewer.layers[name]
            if self.selected_cell_id is not None and not self._updating_controls:
                self.select_cell_by_id(int(self.selected_cell_id), center_camera=False)

    def measure_from_viewer_layers(self) -> Optional[pd.DataFrame]:
        """Build a single-cell DataFrame directly from the active Napari Labels + Image layers."""
        from napari.layers import Image, Labels

        if self.viewer is None:
            return None
        self._refresh_masks_layer_combo()
        if self._masks_layer is None:
            lbls = [lyr for lyr in self.viewer.layers if isinstance(lyr, Labels)]
            if not lbls:
                logger.warning("No Labels mask layer found in Napari viewer to measure.")
                return None
            self._masks_layer = lbls[0]

        synthetic_dict: Dict[str, Any] = {"masks": np.asarray(self._masks_layer.data)}
        acq = {}
        for lyr in self.viewer.layers:
            if isinstance(lyr, Image):
                lmeta = getattr(lyr, "metadata", None) or {}
                if not acq and isinstance(lmeta.get("acquisition"), dict):
                    acq = dict(lmeta["acquisition"])
                if getattr(lyr.data, "is_lazy", False) and hasattr(lyr.data, "extract_roi"):
                    try:
                        t_tot = max(1, int(lyr.data.shape[0]))
                        stride = max(1, t_tot // 16)
                        sub = np.asarray(lyr.data.extract_roi(t_stride=stride), dtype=np.float32)
                        if sub.ndim == 5:
                            sub = sub.max(axis=1)
                        elif sub.ndim == 3:
                            sub = sub[:, None, :, :]
                        synthetic_dict.setdefault("processed", sub)
                    except Exception:
                        pass
                    continue
                arr = _to_numpy(lyr.data)
                if arr is not None:
                    safe_nm = str(lyr.name).strip().replace(" ", "_")
                    if arr.ndim == 4 and arr.shape[0] > 1 and _is_raw_movie_layer(lyr):
                        synthetic_dict.setdefault("processed", arr)
                    else:
                        synthetic_dict[safe_nm] = arr
        if acq:
            synthetic_dict["_attrs"] = {"acquisition": acq}

        df_live = synthesize_cell_dataframe_from_result_dict(synthetic_dict, source_name=self._masks_layer.name)
        if df_live is None or len(df_live) == 0:
            logger.warning("Mask layer contains no positive cell labels (> 0).")
            return None

        self.set_context(
            df=df_live,
            root_data=synthetic_dict,
            root_name=self._masks_layer.name,
            table_key="live_layer_measurements",
            auto_populate_canvas=False,
        )
        return df_live

    # ------------------------------------------------------------------
    # Column Management & Plotting
    # ------------------------------------------------------------------
    def _rebuild_column_combos(self, pick_smart_defaults: bool = False) -> None:
        if not self.numeric_cols_all:
            return
        prev_x = self.x_combo.currentText()
        prev_y = self.y_combo.currentText()
        prev_c = self.color_combo.currentText()
        prev_h = self.hist_col_combo.currentText()

        if self.hide_sd_check.isChecked():
            vis = [c for c in self.numeric_cols_all if not c.lower().endswith("_sd")]
            if len(vis) < 2:
                vis = list(self.numeric_cols_all)
        else:
            vis = list(self.numeric_cols_all)
        self.numeric_cols_visible = vis

        self._updating_controls = True
        try:
            self.x_combo.clear()
            self.x_combo.addItems(vis)
            self.y_combo.clear()
            self.y_combo.addItems(vis)
            self.color_combo.clear()
            self.color_combo.addItem("None")
            self.color_combo.addItems(vis)
            self.hist_col_combo.clear()
            self.hist_col_combo.addItem("= Scatter X")
            self.hist_col_combo.addItems(vis)

            if pick_smart_defaults or prev_x not in vis or prev_y not in vis:
                dx, dy, dc = _choose_smart_default_columns(vis)
                if not pick_smart_defaults and prev_x in vis:
                    dx = prev_x
                if not pick_smart_defaults and prev_y in vis:
                    dy = prev_y
                if not pick_smart_defaults and (prev_c == "None" or prev_c in vis):
                    dc = prev_c
                self.x_combo.setCurrentText(dx)
                self.y_combo.setCurrentText(dy)
                self.color_combo.setCurrentText(dc if (dc == "None" or dc in vis) else "None")
            else:
                self.x_combo.setCurrentText(prev_x)
                self.y_combo.setCurrentText(prev_y)
                self.color_combo.setCurrentText(prev_c if (prev_c == "None" or prev_c in vis) else "None")

            if pick_smart_defaults or (prev_h != "= Scatter X" and prev_h not in vis):
                default_h = "area_px" if "area_px" in vis else "= Scatter X"
                self.hist_col_combo.setCurrentText(default_h)
            else:
                self.hist_col_combo.setCurrentText(prev_h)
        finally:
            self._updating_controls = False

        self._sync_hist_spin_bounds()
        self._recompute_auto_clims()
        self.update_plot()
        self.update_histogram()

    def _on_axis_or_color_changed(self, *_: Any) -> None:
        if self._updating_controls:
            return
        if self.draw_gate_btn.isChecked():
            # Reset active gate drawing if user switched axes mid-draw
            self.draw_gate_btn.setChecked(False)
        if self.hist_col_combo.currentText() == "= Scatter X":
            self._hist_preview_range = None
            self._sync_hist_spin_bounds()
            self.update_histogram()
        self.update_plot()

    def _on_hide_rejected_toggled(self, *_: Any) -> None:
        if self._updating_controls:
            return
        self.update_plot()
        self.update_histogram()

    def _on_show_hist_toggled(self, checked: bool) -> None:
        self.hist_panel.setVisible(bool(checked))
        if not checked and self._hist_preview_range is not None:
            self.clear_1d_preview()
        elif checked:
            self.update_histogram()

    # ------------------------------------------------------------------
    # 1D Feature Histogram & Live Range-Gate Preview
    # ------------------------------------------------------------------
    def _resolve_hist_column(self) -> str:
        sel = self.hist_col_combo.currentText()
        if not sel or sel == "= Scatter X":
            return self.x_combo.currentText()
        return sel

    def _effective_display_mask(self) -> np.ndarray:
        """Return `inside_gate` intersected with any live unapplied 1D histogram preview range."""
        n_tot = len(self.df)
        if n_tot == 0:
            return np.ones(0, dtype=bool)
        base = self.inside_gate.copy() if len(self.inside_gate) == n_tot else np.ones(n_tot, dtype=bool)
        if self._hist_preview_range is None:
            return base
        col, lo, hi = self._hist_preview_range
        if col not in self.df.columns:
            return base
        vals = pd.to_numeric(self.df[col], errors="coerce").to_numpy(dtype=np.float64)
        lo_v, hi_v = (lo, hi) if lo <= hi else (hi, lo)
        return base & np.isfinite(vals) & (vals >= lo_v) & (vals <= hi_v)

    def _sync_hist_spin_bounds(self) -> Tuple[float, float]:
        col = self._resolve_hist_column()
        if self.df.empty or not col or col not in self.df.columns:
            self._hist_data_bounds = (0.0, 1.0)
            self._updating_controls = True
            self.hist_min_spin.setValue(0.0)
            self.hist_max_spin.setValue(1.0)
            self._updating_controls = False
            self.apply_1d_gate_btn.setEnabled(False)
            self.reset_1d_btn.setEnabled(False)
            return self._hist_data_bounds

        vals = pd.to_numeric(self.df[col], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(vals)
        if self.hist_log_check.isChecked():
            fin &= vals > 0
        if not np.any(fin):
            lo, hi = 0.0, 1.0
        else:
            lo = float(np.min(vals[fin]))
            hi = float(np.max(vals[fin]))
            if abs(hi - lo) < 1e-12:
                hi = lo + 1.0
        self._hist_data_bounds = (lo, hi)

        if self._hist_preview_range is not None and self._hist_preview_range[0] == col:
            cur_lo, cur_hi = self._hist_preview_range[1], self._hist_preview_range[2]
            has_prev = True
        else:
            cur_lo, cur_hi = lo, hi
            has_prev = False

        self._updating_controls = True
        self.hist_min_spin.setValue(float(cur_lo))
        self.hist_max_spin.setValue(float(cur_hi))
        self._updating_controls = False
        self.apply_1d_gate_btn.setEnabled(has_prev)
        self.reset_1d_btn.setEnabled(has_prev)
        return self._hist_data_bounds

    def _on_hist_column_changed(self, *_: Any) -> None:
        if self._updating_controls:
            return
        had_prev = self._hist_preview_range is not None
        self._hist_preview_range = None
        self._sync_hist_spin_bounds()
        self.update_histogram()
        if had_prev:
            self.update_plot()

    def _on_hist_log_toggled(self, *_: Any) -> None:
        if self._updating_controls:
            return
        self._sync_hist_spin_bounds()
        self.update_histogram()

    def _on_hist_spin_edited(self, *_: Any) -> None:
        if self._updating_controls or self.df.empty:
            return
        col = self._resolve_hist_column()
        if not col or col not in self.df.columns:
            return
        lo = float(self.hist_min_spin.value())
        hi = float(self.hist_max_spin.value())
        if lo > hi:
            lo, hi = hi, lo
        self.set_1d_preview_range(lo, hi, col=col, sync_span=True)

    def _recolor_hist_bars_for_preview(self, lo: Optional[float], hi: Optional[float]) -> None:
        """Dim excluded histogram bars in-place without clearing axes or disrupting active `SpanSelector` dragging."""
        if not self._hist_bar_patches or len(self._hist_bin_centers) != len(self._hist_bar_patches):
            return
        hide_rej = self.hide_rejected_check.isChecked()
        for patch, cx in zip(self._hist_bar_patches, self._hist_bin_centers):
            in_rng = True if (lo is None or hi is None) else (lo <= float(cx) <= hi)
            if in_rng:
                patch.set_facecolor("#58a6ff")
                patch.set_alpha(0.88)
            else:
                patch.set_facecolor("#484f58")
                patch.set_alpha(0.0 if hide_rej else 0.30)
        self.hist_canvas.draw_idle()

    def set_1d_preview_range(
        self,
        low: float,
        high: float,
        col: Optional[str] = None,
        *,
        sync_span: bool = True,
    ) -> None:
        """Set a live unapplied 1D range preview (dims excluded scatter points & histogram bars in real time)."""
        target_col = col or self._resolve_hist_column()
        if not target_col or target_col not in self.df.columns:
            return
        lo, hi = sorted([float(low), float(high)])
        self._hist_preview_range = (str(target_col), lo, hi)
        self._updating_controls = True
        self.hist_min_spin.setValue(lo)
        self.hist_max_spin.setValue(hi)
        self._updating_controls = False
        self.apply_1d_gate_btn.setEnabled(True)
        self.reset_1d_btn.setEnabled(True)

        if sync_span and self._hist_span is not None and not self._hist_dragging:
            try:
                self._hist_span.extents = (lo, hi)
                self._hist_span.set_visible(True)
            except Exception:
                pass

        self._recolor_hist_bars_for_preview(lo, hi)
        self.update_plot()

    def clear_1d_preview(self) -> None:
        """Clear any unapplied 1D histogram range preview (committed chained gates remain intact)."""
        self._hist_preview_range = None
        self._sync_hist_spin_bounds()
        if self._hist_span is not None:
            try:
                self._hist_span.set_visible(False)
            except Exception:
                pass
        self.update_plot()
        self.update_histogram()

    def _on_hist_span_move(self, vmin: float, vmax: float) -> None:
        if self._updating_controls or self.df.empty:
            return
        if abs(float(vmax) - float(vmin)) <= 1e-12:
            return
        self._hist_dragging = True
        try:
            self.set_1d_preview_range(vmin, vmax, sync_span=False)
        finally:
            self._hist_dragging = False

    def _on_hist_span_select(self, vmin: float, vmax: float) -> None:
        if self._updating_controls or self.df.empty:
            return
        if abs(float(vmax) - float(vmin)) <= 1e-12:
            self.clear_1d_preview()
            return
        self.set_1d_preview_range(vmin, vmax, sync_span=False)

    def apply_1d_preview_gate(self) -> bool:
        """Commit the current live 1D range preview `[Lo, Hi]` onto `Chained Gating`."""
        if self._hist_preview_range is None:
            return False
        col, lo, hi = self._hist_preview_range
        return self.apply_range_gate(col, lo, hi)

    def _deactivate_hist_span(self) -> None:
        if self._hist_span is not None:
            try:
                self._hist_span.set_active(False)
                self._hist_span.disconnect_events()
            except Exception:
                pass
            self._hist_span = None

    def update_histogram(self, *_: Any) -> None:
        """Render the 1D marginal histogram for the chosen feature with live interactive `SpanSelector` handles."""
        if self._updating_controls or self._hist_dragging:
            return
        if not hasattr(self, "hist_ax"):
            return

        self._deactivate_hist_span()
        self._hist_bar_patches = []
        self._hist_bin_centers = np.empty(0, dtype=np.float64)

        self.hist_ax.clear()
        self.hist_ax.set_facecolor("#161b22")
        for spine in self.hist_ax.spines.values():
            spine.set_color("#3b434f")
        self.hist_ax.tick_params(colors="#c9d1d9", labelsize=8)
        self.hist_ax.grid(True, axis="y", color="#262c36", linestyle="--", linewidth=0.5, alpha=0.8)

        col = self._resolve_hist_column()
        if self.df.empty or not col or col not in self.df.columns:
            self.hist_ax.set_title("1D Distribution", color="#8b949e", fontsize=9)
            self.hist_canvas.draw_idle()
            return

        vals = pd.to_numeric(self.df[col], errors="coerce").to_numpy(dtype=np.float64)
        use_log = self.hist_log_check.isChecked()
        valid = np.isfinite(vals) & (vals > 0 if use_log else True)
        if not np.any(valid):
            self.hist_ax.set_title(f"{col} (no valid data)", color="#8b949e", fontsize=9)
            self.hist_canvas.draw_idle()
            return

        v_all = vals[valid]
        vmin, vmax = float(np.min(v_all)), float(np.max(v_all))
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + (max(abs(vmin) * 0.1, 1.0))

        n_bins = int(self.hist_bins_spin.value()) if hasattr(self, "hist_bins_spin") else 50
        n_bins = max(5, min(300, n_bins))
        if use_log and vmin > 0 and vmax > vmin:
            edges = np.geomspace(vmin, vmax, n_bins + 1)
        else:
            edges = np.linspace(vmin, vmax, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)

        # Background bars: all finite cells (dim dark grey) unless 'Hide gated' is checked
        if not self.hide_rejected_check.isChecked():
            cnt_bg, _ = np.histogram(v_all, bins=edges)
            self.hist_ax.bar(
                edges[:-1],
                cnt_bg,
                width=widths,
                align="edge",
                color="#484f58",
                alpha=0.35,
                edgecolor="#21262d",
                linewidth=0.35,
                zorder=2,
            )

        # Foreground bars: cells passing committed gates (recolored live per bin during 1D preview drag)
        base_mask = valid & (self.inside_gate if len(self.inside_gate) == len(self.df) else True)
        cnt_fg, _ = np.histogram(vals[base_mask], bins=edges) if np.any(base_mask) else (np.zeros(n_bins), edges)
        bars = self.hist_ax.bar(
            edges[:-1],
            cnt_fg,
            width=widths,
            align="edge",
            color="#58a6ff",
            alpha=0.88,
            edgecolor="#0d1117",
            linewidth=0.35,
            zorder=3,
        )
        self._hist_bar_patches = list(bars)
        self._hist_bin_centers = centers

        # Apply live preview dimming to bars if a preview is already active
        if self._hist_preview_range is not None and self._hist_preview_range[0] == col:
            lo_p, hi_p = self._hist_preview_range[1], self._hist_preview_range[2]
            hide_rej = self.hide_rejected_check.isChecked()
            for patch, cx in zip(self._hist_bar_patches, self._hist_bin_centers):
                if not (lo_p <= float(cx) <= hi_p):
                    patch.set_facecolor("#484f58")
                    patch.set_alpha(0.0 if hide_rej else 0.30)

        # Overlay committed 1D range gates on this column as green dashed bounds
        for g in self.gating_history:
            if g.get("type") == "range_1d" and g.get("axis") == col:
                self.hist_ax.axvline(float(g["low"]), color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)
                self.hist_ax.axvline(float(g["high"]), color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)

        # Overlay selected cell marker (syncs when clicking any scatter dot or FOV cell)
        if self.selected_cell_id is not None:
            cids = self.df[self.id_col].astype(int).to_numpy()
            sel_idx = np.where((cids == int(self.selected_cell_id)) & valid)[0]
            if len(sel_idx) > 0:
                sx_val = float(vals[int(sel_idx[0])])
                self.hist_ax.axvline(sx_val, color="#00f5d4", linestyle="-", linewidth=1.8, zorder=5)
                ymax = float(self.hist_ax.get_ylim()[1])
                self.hist_ax.annotate(
                    f" id {int(self.selected_cell_id)}",
                    (sx_val, ymax * 0.94),
                    color="#00f5d4",
                    fontsize=8,
                    fontweight="bold",
                    va="top",
                    zorder=6,
                )

        if use_log and vmin > 0:
            self.hist_ax.set_xscale("log")
        self.hist_ax.set_xlabel(col, color="#e6edf3", fontsize=8.5)
        self.hist_ax.set_ylabel("Cells", color="#c9d1d9", fontsize=8)
        self.hist_ax.set_title("Drag to 1D Gate", color="#8b949e", fontsize=8.5)

        # Always-ready interactive horizontal SpanSelector for live boundary sliding
        self._hist_span = SpanSelector(
            self.hist_ax,
            self._on_hist_span_select,
            "horizontal",
            useblit=False,
            interactive=True,
            drag_from_anywhere=True,
            onmove_callback=self._on_hist_span_move,
            props=dict(facecolor="#3fb950", edgecolor="#3fb950", alpha=0.22),
            handle_props=dict(color="#3fb950", linewidth=2.0),
        )
        if self._hist_preview_range is not None and self._hist_preview_range[0] == col:
            try:
                self._hist_span.extents = (self._hist_preview_range[1], self._hist_preview_range[2])
                self._hist_span.set_visible(True)
            except Exception:
                pass

        self.hist_fig.tight_layout(pad=0.5)
        self.hist_canvas.draw_idle()

    def _on_color_column_changed(self, *_: Any) -> None:
        if self._updating_controls:
            return
        self._recompute_auto_clims()
        self.update_plot()

    def _on_auto_clim_toggled(self, checked: bool) -> None:
        self.cmin_spin.setEnabled(not checked)
        self.cmax_spin.setEnabled(not checked)
        if checked:
            self._recompute_auto_clims()
        self.update_plot()

    def _on_manual_clim_edited(self, *_: Any) -> None:
        if self._updating_controls or self.auto_clim_check.isChecked():
            return
        self.update_plot()

    def _recompute_auto_clims(self) -> Tuple[float, float]:
        c_col = self.color_combo.currentText()
        if self.df.empty or not c_col or c_col == "None" or c_col not in self.df.columns:
            return (0.0, 1.0)
        vals = pd.to_numeric(self.df[c_col], errors="coerce").to_numpy(dtype=np.float64)
        mask = self.inside_gate & np.isfinite(vals)
        if not np.any(mask):
            mask = np.isfinite(vals)
        if not np.any(mask):
            lo, hi = 0.0, 1.0
        else:
            v_fin = vals[mask]
            lo = float(np.percentile(v_fin, 1.0))
            hi = float(np.percentile(v_fin, 99.0))
            if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-9:
                lo = float(np.min(v_fin))
                hi = float(np.max(v_fin)) + 1.0
        if self.auto_clim_check.isChecked():
            self._updating_controls = True
            self.cmin_spin.setValue(lo)
            self.cmax_spin.setValue(hi)
            self._updating_controls = False
        return (float(self.cmin_spin.value()), float(self.cmax_spin.value()))

    def update_plot(self, *_: Any) -> None:
        """Render the 2D single-cell scatter plot with active gating, colorbar, and selected-cell ring."""
        if self._updating_controls:
            return

        if self._colorbar is not None:
            try:
                self._colorbar.remove()
            except Exception:
                pass
            self._colorbar = None

        self.ax.clear()
        self.ax.set_facecolor("#161b22")
        if hasattr(self, "square_aspect_check") and self.square_aspect_check.isChecked():
            self.ax.set_box_aspect(1.0)
        else:
            self.ax.set_box_aspect(None)
        for spine in self.ax.spines.values():
            spine.set_color("#3b434f")
        self.ax.tick_params(colors="#c9d1d9", labelsize=9)
        self.ax.grid(True, color="#262c36", linestyle="--", linewidth=0.6, alpha=0.8)

        if self.df.empty or not self.x_combo.currentText() or not self.y_combo.currentText():
            self.ax.set_title("Load a Zarr store or double-click a single-cell DataFrame", color="#8b949e", fontsize=10)
            self._plotted_indices = np.empty(0, dtype=int)
            self._plotted_xy = np.empty((0, 2), dtype=np.float64)
            self.canvas.draw_idle()
            return

        x_col = self.x_combo.currentText()
        y_col = self.y_combo.currentText()
        c_col = self.color_combo.currentText()
        if x_col not in self.df.columns or y_col not in self.df.columns:
            self.canvas.draw_idle()
            return

        x_all = pd.to_numeric(self.df[x_col], errors="coerce").to_numpy(dtype=np.float64)
        y_all = pd.to_numeric(self.df[y_col], errors="coerce").to_numpy(dtype=np.float64)

        valid = np.isfinite(x_all) & np.isfinite(y_all)
        if self.log_x_check.isChecked():
            valid &= x_all > 0
        if self.log_y_check.isChecked():
            valid &= y_all > 0

        disp_mask = self._effective_display_mask()
        in_mask = valid & disp_mask
        out_mask = valid & (~disp_mask)

        pt_size = int(self.pt_size_spin.value())

        # 1. Rejected (outside-gate) background population
        if np.any(out_mask) and not self.hide_rejected_check.isChecked():
            self.ax.scatter(
                x_all[out_mask],
                y_all[out_mask],
                s=max(10, int(pt_size * 0.65)),
                c="#484f58",
                alpha=0.28,
                edgecolors="none",
                zorder=2,
                label=f"Gated out ({int(out_mask.sum())})",
            )

        # 2. Active (inside-gate) population
        if np.any(in_mask):
            if c_col and c_col != "None" and c_col in self.df.columns:
                c_all = pd.to_numeric(self.df[c_col], errors="coerce").to_numpy(dtype=np.float64)
                if self.auto_clim_check.isChecked():
                    vmin, vmax = self._recompute_auto_clims()
                else:
                    vmin, vmax = float(self.cmin_spin.value()), float(self.cmax_spin.value())
                if vmax <= vmin:
                    vmax = vmin + 1e-6
                sc = self.ax.scatter(
                    x_all[in_mask],
                    y_all[in_mask],
                    c=c_all[in_mask],
                    cmap=self.cmap_combo.currentText(),
                    vmin=vmin,
                    vmax=vmax,
                    s=pt_size,
                    alpha=0.88,
                    edgecolors="#0d1117",
                    linewidths=0.4,
                    zorder=3,
                )
                self._colorbar = self.fig.colorbar(sc, ax=self.ax, pad=0.025, fraction=0.046, shrink=0.92)
                self._colorbar.set_label(c_col, color="#c9d1d9", fontsize=9)
                self._colorbar.ax.yaxis.set_tick_params(color="#c9d1d9", labelcolor="#c9d1d9", labelsize=8)
            else:
                self.ax.scatter(
                    x_all[in_mask],
                    y_all[in_mask],
                    c="#58a6ff",
                    s=pt_size,
                    alpha=0.85,
                    edgecolors="#0d1117",
                    linewidths=0.4,
                    zorder=3,
                )

        # 3. Overlay any active gates drawn on the CURRENT (x_col, y_col) pair (2D polygons + 1D range bounds)
        for g in self.gating_history:
            if g.get("type") == "range_1d" or ("axis" in g and "low" in g):
                g_ax = g.get("axis")
                lo_g, hi_g = float(g["low"]), float(g["high"])
                if g_ax == x_col:
                    self.ax.axvline(lo_g, color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)
                    self.ax.axvline(hi_g, color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)
                if g_ax == y_col:
                    self.ax.axhline(lo_g, color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)
                    self.ax.axhline(hi_g, color="#3fb950", linestyle="--", linewidth=1.4, zorder=4)
            elif g.get("x_axis") == x_col and g.get("y_axis") == y_col:
                poly = np.asarray(g["polygon"], dtype=np.float64)
                if poly.ndim == 2 and len(poly) >= 3:
                    closed = np.vstack([poly, poly[0]])
                    self.ax.plot(closed[:, 0], closed[:, 1], color="#3fb950", linestyle="--", linewidth=1.6, zorder=4)

        # Also overlay live unapplied 1D preview lines if matching scatter X or Y
        if self._hist_preview_range is not None:
            p_col, p_lo, p_hi = self._hist_preview_range
            if p_col == x_col:
                self.ax.axvline(p_lo, color="#3fb950", linestyle=":", linewidth=1.5, alpha=0.85, zorder=4)
                self.ax.axvline(p_hi, color="#3fb950", linestyle=":", linewidth=1.5, alpha=0.85, zorder=4)
            if p_col == y_col:
                self.ax.axhline(p_lo, color="#3fb950", linestyle=":", linewidth=1.5, alpha=0.85, zorder=4)
                self.ax.axhline(p_hi, color="#3fb950", linestyle=":", linewidth=1.5, alpha=0.85, zorder=4)

        # 4. Highlight selected cell
        if self.selected_cell_id is not None:
            cids = self.df[self.id_col].astype(int).to_numpy()
            sel_idx = np.where((cids == int(self.selected_cell_id)) & valid)[0]
            if len(sel_idx) > 0:
                si = int(sel_idx[0])
                sx_val, sy_val = float(x_all[si]), float(y_all[si])
                self.ax.scatter(
                    [sx_val],
                    [sy_val],
                    s=pt_size * 3.4,
                    facecolors="none",
                    edgecolors="#00f5d4",
                    linewidths=2.2,
                    zorder=6,
                )
                self.ax.annotate(
                    f" id {int(self.selected_cell_id)}",
                    (sx_val, sy_val),
                    xytext=(6, 6),
                    textcoords="offset points",
                    color="#00f5d4",
                    fontsize=9,
                    fontweight="bold",
                    zorder=7,
                )

        if self.log_x_check.isChecked():
            self.ax.set_xscale("log")
        if self.log_y_check.isChecked():
            self.ax.set_yscale("log")

        self.ax.set_xlabel(x_col, color="#e6edf3", fontsize=9.5)
        self.ax.set_ylabel(y_col, color="#e6edf3", fontsize=9.5)
        n_in = int(disp_mask.sum())
        n_tot = len(self.df)
        pct = (100.0 * n_in / n_tot) if n_tot > 0 else 0.0
        prev_tag = "  [1D preview]" if self._hist_preview_range is not None else ""
        self.ax.set_title(
            f"{n_in}/{n_tot} cells ({pct:.1f}%){prev_tag}",
            color="#e6edf3",
            fontsize=10,
            fontweight="bold",
        )

        if self.selected_cell_id is not None:
            self._refresh_selected_cell_readout()

        # Cache clickable points (clickable across visible points)
        click_mask = in_mask if self.hide_rejected_check.isChecked() else valid
        self._plotted_indices = np.where(click_mask)[0]
        self._plotted_xy = np.column_stack([x_all[click_mask], y_all[click_mask]]) if np.any(click_mask) else np.empty((0, 2))

        self.fig.tight_layout(pad=0.6)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Bidirectional Scatter <-> FOV Cell Inspection
    # ------------------------------------------------------------------
    def _on_canvas_mouse_press(self, event: Any) -> None:
        """Select the nearest scatter point when left-clicking outside gate-drawing & zoom/pan toolbar modes."""
        if event.button != 1 or event.inaxes != self.ax:
            return
        if self.draw_gate_btn.isChecked():
            return
        if self.toolbar is not None and getattr(self.toolbar, "mode", ""):
            return
        if len(self._plotted_indices) == 0:
            return

        # Compute distance in display (pixel) space so log axes & anisotropic units pick cleanly
        disp_pts = self.ax.transData.transform(self._plotted_xy)
        click_pt = np.array([float(event.x), float(event.y)], dtype=np.float64)
        dists = np.hypot(disp_pts[:, 0] - click_pt[0], disp_pts[:, 1] - click_pt[1])
        best_i = int(np.argmin(dists))
        if float(dists[best_i]) > 18.0:
            return
        df_idx = int(self._plotted_indices[best_i])
        cid = int(self.df.iloc[df_idx][self.id_col])
        self.select_cell(cid, from_fov=False)

    def _on_viewer_mouse_click(self, viewer: Any, event: Any) -> None:
        """Reverse FOV -> Scatter linking: clicking a cell on the Napari canvas highlights it in the scatter plot."""
        if event.button != 1 or "Shift" in getattr(event, "modifiers", ()):
            # Leave Shift+Click dedicated to SpectralWidget's arbitrary-pixel inspector
            return
        if self._masks_layer is None or self.df.empty:
            return
        try:
            pos_data = self._masks_layer.world_to_data(event.position)
            row_y, col_x = int(round(float(pos_data[-2]))), int(round(float(pos_data[-1])))
            mask_2d = collapse_mask_to_2d(np.asarray(self._masks_layer.data))
            H, W = mask_2d.shape
            if not (0 <= row_y < H and 0 <= col_x < W):
                return
            cid = int(mask_2d[row_y, col_x])
            if cid <= 0:
                return
            if cid in set(self.df[self.id_col].astype(int).tolist()):
                self.select_cell(cid, from_fov=True)
        except Exception as exc:
            logger.debug(f"FOV->Scatter click lookup skipped: {exc}")

    def _refresh_selected_cell_readout(self) -> None:
        """Keep the selected-cell banner synchronized with the currently chosen X/Y/Color columns."""
        if self.selected_cell_id is None or self.df.empty:
            return
        cids = self.df[self.id_col].astype(int).to_numpy()
        matches = np.where(cids == int(self.selected_cell_id))[0]
        if len(matches) == 0:
            return
        row_idx = int(matches[0])
        row = self.df.iloc[row_idx]
        x_col = self.x_combo.currentText()
        y_col = self.y_combo.currentText()
        c_col = self.color_combo.currentText()
        gate_tag = "IN GATE" if bool(self.inside_gate[row_idx]) else "GATED OUT"
        parts = [f"Cell {int(self.selected_cell_id)} [{gate_tag}]"]
        if "area_px" in row:
            parts.append(f"area={int(row['area_px'])} px")
        if "centroid_y" in row and "centroid_x" in row:
            parts.append(f"(y={float(row['centroid_y']):.1f}, x={float(row['centroid_x']):.1f})")
        for col_nm in dict.fromkeys([x_col, y_col, c_col]):
            if col_nm and col_nm != "None" and col_nm in row:
                val = row[col_nm]
                if isinstance(val, (int, float, np.floating, np.integer)) and np.isfinite(val):
                    parts.append(f"{col_nm}={float(val):.3g}")
        txt = "  |  ".join(parts)
        self.cell_readout_label.setText(txt)
        self.cell_readout_label.setToolTip(txt)

    def select_cell(self, cell_id: int, from_fov: bool = False) -> bool:
        """Select `cell_id` across the scatter plot, FOV `Labels` + `Shapes` highlight, camera, and Pixel Inspector."""
        if self.df.empty:
            return False
        cids = self.df[self.id_col].astype(int).to_numpy()
        matches = np.where(cids == int(cell_id))[0]
        if len(matches) == 0:
            return False

        row_idx = int(matches[0])
        row = self.df.iloc[row_idx]
        self.selected_cell_id = int(cell_id)
        self._refresh_selected_cell_readout()

        # 2. Highlight on FOV masks layer + Shapes callout overlay
        interior_yx: Optional[Tuple[int, int]] = None
        if self._masks_layer is not None and self.viewer is not None:
            try:
                self._masks_layer.selected_label = int(cell_id)
            except Exception:
                pass
            mask_2d = collapse_mask_to_2d(np.asarray(self._masks_layer.data))
            polys = compute_cell_contour_polygons_yx(mask_2d, int(cell_id), pad_px=2.0)
            if polys:
                self._update_fov_highlight_shapes(polys)
            interior_yx = self._pick_representative_cell_pixel_yx(mask_2d, int(cell_id))

            if not from_fov and self.zoom_to_cell_check.isChecked() and interior_yx is not None:
                self._center_camera_on_cell(mask_2d, int(cell_id), interior_yx)

        # 3. Sync SpectralWidget Inspector (Peak Carrier px / Phase-Aligned / Pole A-B / Cell Mean)
        if self.sync_inspector_check.isChecked() and self.spectral_widget is not None:
            self._sync_pixel_inspector_for_cell(
                int(cell_id),
                mask_2d=collapse_mask_to_2d(np.asarray(self._masks_layer.data)) if self._masks_layer is not None else None,
                interior_yx=interior_yx,
                row=row,
            )

        self.update_plot()
        self.update_histogram()
        self.cell_selected.emit(int(cell_id))
        return True

    def _on_inspector_mode_changed(self, *_: Any) -> None:
        if self._updating_controls:
            return
        if self.selected_cell_id is not None and self.sync_inspector_check.isChecked():
            row = None
            if len(self.df) > 0 and self.id_col in self.df.columns:
                matches = self.df.index[self.df[self.id_col].astype(int) == int(self.selected_cell_id)].tolist()
                if matches:
                    row = self.df.iloc[int(matches[0])]
            self._sync_pixel_inspector_for_cell(int(self.selected_cell_id), row=row)

    def _resolve_workspace_spectral_attrs(self) -> Dict[str, Any]:
        """Collect carrier_channel, frequency band, and acquisition metadata from Workspace or spectral root_data."""
        merged: Dict[str, Any] = {}
        if not isinstance(self.root_data, dict):
            return merged

        root_attrs = self.root_data.get("_attrs")
        if isinstance(root_attrs, dict):
            merged.update(root_attrs)

        # Workspace sessions store spectral params inside child dicts (`fft`, `stft`, `cwt`, `segment_domains`)
        for skey in ("segment_domains", "cwt", "stft", "fft"):
            sub = self.root_data.get(skey)
            if not isinstance(sub, dict):
                continue
            cand_dicts = []
            if isinstance(sub.get("_attrs"), dict):
                cand_dicts.append(sub["_attrs"])
            for v in sub.values():
                if isinstance(v, dict) and isinstance(v.get("_attrs"), dict):
                    cand_dicts.append(v["_attrs"])
            for cd in cand_dicts:
                for k in ("carrier_index", "carrier_channel", "min_freq_mhz", "max_freq_mhz"):
                    if cd.get(k) is not None:
                        merged[k] = cd[k]
                if not merged.get("acquisition") and isinstance(cd.get("acquisition"), dict):
                    merged["acquisition"] = dict(cd["acquisition"])

        # Fallback: inspect `_pipeline_log` entries (most recent spectral/segment step wins)
        plog = self.root_data.get("_pipeline_log")
        if isinstance(plog, list):
            for entry in reversed(plog):
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("type") or "").lower() not in ("fft", "cwt", "stft", "segment_domains"):
                    continue
                ep = entry.get("params") if isinstance(entry.get("params"), dict) else {}
                for k in ("carrier_channel", "carrier_index", "min_freq_mhz", "max_freq_mhz"):
                    if merged.get(k) is None and ep.get(k) is not None:
                        merged[k] = ep[k]
                if merged.get("carrier_channel") is not None or merged.get("carrier_index") is not None:
                    break
        return merged

    def _resolve_carrier_channel(self, n_channels: int) -> int:
        car_ch = 0
        attrs = self._resolve_workspace_spectral_attrs()
        raw_c = attrs.get("carrier_index", attrs.get("carrier_channel"))
        if raw_c is not None:
            try:
                car_ch = int(raw_c)
            except (TypeError, ValueError):
                car_ch = 0
        return int(np.clip(car_ch, 0, max(0, int(n_channels) - 1)))

    def _lookup_precomputed_cell_trace(self, cell_id: int, mode: str) -> Optional[Dict[str, Any]]:
        """Look up precomputed per-cell traces in O(1) from `root_data['cell_traces']` on compact `.zarr` stores."""
        if not isinstance(self.root_data, dict):
            return None
        ct = self.root_data.get("cell_traces")
        if not isinstance(ct, dict) or "cell_ids" not in ct:
            return None

        mode_low = str(mode).strip().lower()
        if mode_low.startswith("peak"):
            tkey, mode_short, slug = "peak_px", "Peak px", "peak_px"
        elif mode_low.startswith("pole"):
            tkey, mode_short, slug = "pole_ab", "Pole A-B", "pole_ab"
        elif mode_low.startswith("cell mean"):
            tkey, mode_short, slug = "cell_mean", "Cell Mean", "cell_mean"
        else:
            tkey, mode_short, slug = "phase_aligned", "Phase-Aligned", "phase_aligned"

        arr = ct.get(tkey)
        if arr is None:
            return None

        cache_key = id(ct)
        if getattr(self, "_cell_traces_cache_id", None) != cache_key:
            cids = np.asarray(ct["cell_ids"]).reshape(-1).astype(np.int64)
            self._cell_traces_id_map = {int(c): i for i, c in enumerate(cids.tolist())}
            self._cell_traces_cache_id = cache_key

        row_i = self._cell_traces_id_map.get(int(cell_id))
        if row_i is None:
            return None
        try:
            traces_tc = np.asarray(arr[row_i], dtype=np.float64)
        except Exception:
            return None
        if traces_tc.ndim == 1:
            traces_tc = traces_tc[:, None]
        if traces_tc.ndim != 2 or traces_tc.shape[0] < 2:
            return None
        return {
            "traces_tc": traces_tc,
            "mode_short": mode_short,
            "save_slug": slug,
            "ct_attrs": ct.get("_attrs") if isinstance(ct.get("_attrs"), dict) else {},
        }

    def _sync_pixel_inspector_for_cell(
        self,
        cell_id: int,
        mask_2d: Optional[np.ndarray] = None,
        interior_yx: Optional[Tuple[int, int]] = None,
        row: Optional[pd.Series] = None,
    ) -> None:
        """Populate `SpectralWidget`'s Inspector according to the active cell trace sync mode."""
        if self.spectral_widget is None:
            return
        mode = self.inspector_mode_combo.currentText() if hasattr(self, "inspector_mode_combo") else "Peak Carrier px"

        # Fast-path: immediate (<2 ms) rendering from precomputed `cell_traces` bank in compact `.zarr` stores
        # (supports Peak px, Phase-Aligned, Pole A-B, and Cell Mean modes without loading the raw movie)
        if hasattr(self.spectral_widget, "plot_timeseries_traces"):
            pre = self._lookup_precomputed_cell_trace(int(cell_id), mode)
            if pre is not None:
                spec_attrs = self._resolve_workspace_spectral_attrs()
                acq_meta = dict(spec_attrs.get("acquisition") or {}) if isinstance(spec_attrs.get("acquisition"), dict) else {}
                ct_attrs = pre.get("ct_attrs") or {}
                if not acq_meta.get("dt_s") and ct_attrs.get("dt_s"):
                    acq_meta["dt_s"] = float(ct_attrs["dt_s"])
                    acq_meta["fs_hz"] = 1.0 / float(ct_attrs["dt_s"])
                traces_tc = pre["traces_tc"]
                C_out = int(traces_tc.shape[1])
                ch_names = list(acq_meta.get("channel_names") or [])
                mode_short = str(pre["mode_short"])
                titles, clean_names = [], []
                for ci in range(C_out):
                    cn = str(ch_names[ci]).strip() if (ci < len(ch_names) and str(ch_names[ci]).strip()) else f"Ch {ci}"
                    clean_names.append(cn)
                    titles.append(f"{cn} • Cell {int(cell_id)} ({mode_short})")
                ts_layer_opt = self._resolve_timeseries_layer()
                self.spectral_widget.plot_timeseries_traces(
                    traces_tc,
                    acq_meta=acq_meta,
                    channel_titles=titles,
                    save_stem=f"cell_{int(cell_id)}_{pre['save_slug']}",
                    channel_names=clean_names,
                    layer=ts_layer_opt,
                    is_custom_trace=True,
                )
                return

        ts_layer = self._resolve_timeseries_layer()
        raw_d = getattr(ts_layer, "data", None) if ts_layer is not None else None
        if raw_d is None and isinstance(self.root_data, dict):
            for k in ("processed", "raw_timeseries"):
                if self.root_data.get(k) is not None:
                    raw_d = self.root_data[k]
                    break
        if raw_d is None and isinstance(self.root_data, dict):
            # Compact `.zarr` without embedded timeseries: lazily stream from original `source_path` on disk
            cached_lazy = self.root_data.get("_lazy_source_stream")
            if cached_lazy is not None:
                raw_d = cached_lazy
            else:
                spec_a = self._resolve_workspace_spectral_attrs()
                src_p = str(
                    spec_a.get("source_path")
                    or ((spec_a.get("acquisition") or {}).get("source_path") if isinstance(spec_a.get("acquisition"), dict) else "")
                    or ""
                ).strip()
                if src_p and os.path.isfile(src_p):
                    try:
                        from cellstream.io import LazyMovieStream

                        lazy_s = LazyMovieStream(src_p)
                        self.root_data["_lazy_source_stream"] = lazy_s
                        raw_d = lazy_s
                    except Exception as exc:
                        logger.debug(f"Could not open lazy source movie '{src_p}': {exc}")
        if raw_d is None:
            return

        if mask_2d is None and self._masks_layer is not None:
            mask_2d = collapse_mask_to_2d(np.asarray(self._masks_layer.data))
        if mask_2d is None and isinstance(self.root_data, dict):
            for mk in MASK_KEY_CANDIDATES:
                if mk in self.root_data:
                    cand = _to_numpy(self.root_data[mk])
                    if cand is not None and cand.ndim >= 2:
                        mask_2d = collapse_mask_to_2d(cand)
                        break

        use_cell_trace = (mode != "Peak Carrier px") and (mask_2d is not None) and hasattr(self.spectral_widget, "plot_timeseries_traces")

        if use_cell_trace:
            layer_meta = (getattr(ts_layer, "metadata", None) or {}) if ts_layer is not None else {}
            acq_meta = dict(layer_meta.get("acquisition") or {}) if isinstance(layer_meta, dict) else {}
            spec_attrs = self._resolve_workspace_spectral_attrs()
            if not acq_meta and isinstance(spec_attrs.get("acquisition"), dict):
                acq_meta = dict(spec_attrs["acquisition"])

            dt_s = acq_meta.get("dt_s")
            if dt_s is None and acq_meta.get("fs_hz"):
                try:
                    dt_s = 1.0 / float(acq_meta["fs_hz"])
                except (TypeError, ValueError, ZeroDivisionError):
                    dt_s = None
            min_f = spec_attrs.get("min_freq_mhz")
            max_f = spec_attrs.get("max_freq_mhz")

            n_ch = int(raw_d.shape[2]) if raw_d.ndim == 5 else (int(raw_d.shape[1]) if raw_d.ndim == 4 else 1)
            car_ch = self._resolve_carrier_channel(n_ch)
            z_idx = None
            if raw_d.ndim == 5 and self.viewer is not None and len(self.viewer.dims.current_step) > 1:
                z_idx = int(self.viewer.dims.current_step[1])

            try:
                res = compute_cell_inspector_traces(
                    raw_d,
                    mask_2d=mask_2d,
                    cell_id=int(cell_id),
                    mode=mode,
                    carrier_channel=car_ch,
                    z_index=z_idx,
                    dt_s=dt_s,
                    min_freq_mhz=min_f,
                    max_freq_mhz=max_f,
                )
                if res is not None:
                    traces_tc = res["traces_tc"]
                    C_out = int(traces_tc.shape[1])
                    ch_names = list(acq_meta.get("channel_names") or [])
                    mode_short = str(res["mode_short"])
                    titles = []
                    clean_names = []
                    for ci in range(C_out):
                        cn = str(ch_names[ci]).strip() if (ci < len(ch_names) and str(ch_names[ci]).strip()) else f"Ch {ci}"
                        clean_names.append(cn)
                        titles.append(f"{cn} • Cell {int(cell_id)} ({mode_short})")
                    self.spectral_widget.plot_timeseries_traces(
                        traces_tc,
                        acq_meta=acq_meta,
                        channel_titles=titles,
                        save_stem=f"cell_{int(cell_id)}_{res['save_slug']}",
                        channel_names=clean_names,
                        layer=ts_layer,
                        is_custom_trace=True,
                    )
                    return
                logger.warning(
                    f"Cell {cell_id} not found in active Masks layer for '{mode}' trace extraction; check the Masks dropdown."
                )
            except Exception as exc:
                logger.warning(f"Cell-level trace extraction failed for cell {cell_id} ({mode}); falling back to peak px: {exc}")

        if ts_layer is None:
            return

        # Single-pixel path (`Peak Carrier px` or fallback)
        if interior_yx is None and mask_2d is not None:
            interior_yx = self._pick_representative_cell_pixel_yx(mask_2d, int(cell_id))
        if interior_yx is None and row is not None and "centroid_y" in row and "centroid_x" in row:
            interior_yx = (int(round(float(row["centroid_y"]))), int(round(float(row["centroid_x"]))))
        if interior_yx is not None:
            ry, cx = interior_yx
            mov_hw = tuple(int(s) for s in getattr(ts_layer.data, "shape", ())[-2:])
            if mask_2d is not None and len(mov_hw) == 2 and mask_2d.shape != mov_hw:
                ry = int(np.clip(round(ry * mov_hw[0] / max(1, mask_2d.shape[0])), 0, mov_hw[0] - 1))
                cx = int(np.clip(round(cx * mov_hw[1] / max(1, mask_2d.shape[1])), 0, mov_hw[1] - 1))
            try:
                # Note: SpectralWidget.process_pixel(layer, x, y) indexes data[:, c, x, y] -> (row_y, col_x)
                self.spectral_widget.last_layer = ts_layer
                self.spectral_widget.last_x = int(ry)
                self.spectral_widget.last_y = int(cx)
                self.spectral_widget.process_pixel(ts_layer, int(ry), int(cx))
            except Exception as exc:
                logger.debug(f"Could not sync Pixel Inspector for cell {cell_id}: {exc}")

    def _pick_representative_cell_pixel_yx(self, mask_2d: np.ndarray, cell_id: int) -> Optional[Tuple[int, int]]:
        """Pick the highest-carrier-SNR (or closest-to-centroid) interior pixel `(row_y, col_x)` inside `cell_id`."""
        ys, xs = np.nonzero(mask_2d == int(cell_id))
        if len(ys) == 0:
            return None

        # Prefer peak carrier Z-score pixel inside the mask if available in `root_data` or viewer layers
        z_cand = None
        if isinstance(self.root_data, dict):
            if "z_score" in self.root_data:
                z_cand = _to_numpy(self.root_data["z_score"])
            elif isinstance(self.root_data.get("fft"), dict):
                fft_d = self.root_data["fft"]
                if "queried_z_score" in fft_d:
                    z_cand = _to_numpy(fft_d["queried_z_score"])
                else:
                    for sub in fft_d.values():
                        if isinstance(sub, dict) and "queried_z_score" in sub:
                            z_cand = _to_numpy(sub["queried_z_score"])
                            break
        if z_cand is None and self.viewer is not None:
            for lyr in reversed(list(self.viewer.layers)):
                if str(getattr(lyr, "name", "")).lower() in ("fft_queried_z_score", "fft_z_score"):
                    z_cand = _to_numpy(lyr.data)
                    if z_cand is not None:
                        break
        if z_cand is not None:
            if z_cand.ndim == 4 and z_cand.shape[0] == 1:
                z_cand = z_cand[0]
            if z_cand.ndim == 3:
                car_ch = self._resolve_carrier_channel(int(z_cand.shape[0]))
                z_cand = z_cand[car_ch]
            while z_cand.ndim > 2:
                z_cand = z_cand[0]
            if z_cand.shape != mask_2d.shape and z_cand.ndim == 2:
                z_cand = (
                    torch.nn.functional.interpolate(
                        torch.from_numpy(np.asarray(z_cand, dtype=np.float32))[None, None],
                        size=mask_2d.shape,
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    .numpy()
                )
            if z_cand.shape == mask_2d.shape:
                vals = z_cand[ys, xs]
                if np.any(np.isfinite(vals)):
                    best = int(np.nanargmax(vals))
                    return (int(ys[best]), int(xs[best]))

        cy, cx = float(ys.mean()), float(xs.mean())
        best = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        return (int(ys[best]), int(xs[best]))

    def _resolve_timeseries_layer(self) -> Optional[Any]:
        from napari.layers import Image

        if self.viewer is None:
            return None
        if self._timeseries_layer is not None and self._timeseries_layer in self.viewer.layers:
            if _is_raw_movie_layer(self._timeseries_layer):
                return self._timeseries_layer
        matched = self._match_workspace_timeseries_layer()
        if matched is not None:
            self._timeseries_layer = matched
            return matched
        # Prefer raw/processed 4D/5D/lazy movies and skip derived FFT/CWT/STFT spectral maps
        movie_lyrs = [lyr for lyr in self.viewer.layers if _is_raw_movie_layer(lyr)]
        if movie_lyrs:
            self._timeseries_layer = movie_lyrs[-1]
            return self._timeseries_layer
        for lyr in self.viewer.layers:
            if isinstance(lyr, Image) and getattr(lyr.data, "ndim", 0) >= 4:
                self._timeseries_layer = lyr
                return lyr
        return None

    def _update_fov_highlight_shapes(self, polygons_yx: List[np.ndarray]) -> None:
        """Create or update the `Selected_Cell_Highlight` Napari Shapes layer over the FOV."""
        from napari.layers import Shapes

        if self.viewer is None:
            return
        scale_2d = (1.0, 1.0)
        trans_2d = (0.0, 0.0)
        if self._masks_layer is not None:
            sc = getattr(self._masks_layer, "scale", None)
            tr = getattr(self._masks_layer, "translate", None)
            if sc is not None and len(sc) >= 2:
                scale_2d = (float(sc[-2]), float(sc[-1]))
            if tr is not None and len(tr) >= 2:
                trans_2d = (float(tr[-2]), float(tr[-1]))

        if self._highlight_layer_name in self.viewer.layers and isinstance(
            self.viewer.layers[self._highlight_layer_name], Shapes
        ):
            sh_lyr = self.viewer.layers[self._highlight_layer_name]
            sh_lyr.data = polygons_yx
            sh_lyr.shape_type = ["polygon"] * len(polygons_yx)
            sh_lyr.edge_color = "#00f5d4"
            sh_lyr.face_color = [0.0, 0.96, 0.83, 0.10]
            sh_lyr.edge_width = 2.0
            sh_lyr.scale = scale_2d
            sh_lyr.translate = trans_2d
            sh_lyr.visible = True
        else:
            prev_active = self.viewer.layers.selection.active
            self.viewer.add_shapes(
                polygons_yx,
                shape_type="polygon",
                name=self._highlight_layer_name,
                edge_color="#00f5d4",
                face_color=[0.0, 0.96, 0.83, 0.10],
                edge_width=2.0,
                scale=scale_2d,
                translate=trans_2d,
            )
            if prev_active is not None and prev_active in self.viewer.layers:
                self.viewer.layers.selection.active = prev_active

    def _center_camera_on_cell(self, mask_2d: np.ndarray, cell_id: int, interior_yx: Tuple[int, int]) -> None:
        if self.viewer is None or not hasattr(self.viewer, "camera"):
            return
        sy, sx = 1.0, 1.0
        ty, tx = 0.0, 0.0
        if self._masks_layer is not None:
            sc = getattr(self._masks_layer, "scale", None)
            tr = getattr(self._masks_layer, "translate", None)
            if sc is not None and len(sc) >= 2:
                sy, sx = float(sc[-2]), float(sc[-1])
            if tr is not None and len(tr) >= 2:
                ty, tx = float(tr[-2]), float(tr[-1])
        world_y = float(interior_yx[0]) * sy + ty
        world_x = float(interior_yx[1]) * sx + tx
        cur_center = list(self.viewer.camera.center)
        if len(cur_center) >= 2:
            cur_center[-2] = world_y
            cur_center[-1] = world_x
            self.viewer.camera.center = tuple(cur_center)

    # ------------------------------------------------------------------
    # Interactive Chained Gating & Scheme I/O
    # ------------------------------------------------------------------
    def _toggle_draw_gate(self, active: bool) -> None:
        self._deactivate_roi_selector()
        if not active:
            self.draw_gate_btn.setText("Draw Gate")
            self.apply_gate_btn.setEnabled(False)
            return

        self.draw_gate_btn.setText("Cancel Draw")
        mode = self.gate_shape_combo.currentText()
        if mode.startswith("Box"):
            self._roi_selector = RectangleSelector(
                self.ax,
                self._on_box_selected,
                useblit=False,
                button=[1],
                interactive=True,
                props=dict(facecolor="#3fb950", edgecolor="#3fb950", alpha=0.18, fill=True),
            )
        else:
            self._roi_selector = PolygonSelector(
                self.ax,
                self._on_polygon_selected,
                useblit=False,
                props=dict(color="#3fb950", linestyle="--", linewidth=1.8, alpha=0.9),
            )
        self.canvas.draw_idle()

    def _deactivate_roi_selector(self) -> None:
        if self._roi_selector is not None:
            try:
                self._roi_selector.set_active(False)
                self._roi_selector.disconnect_events()
            except Exception:
                pass
            self._roi_selector = None
        self._pending_vertices = None

    def _on_polygon_selected(self, verts: Sequence[Tuple[float, float]]) -> None:
        arr = np.asarray(verts, dtype=np.float64)
        if arr.ndim == 2 and len(arr) >= 3:
            self._pending_vertices = arr
            self.apply_gate_btn.setEnabled(True)

    def _on_box_selected(self, eclick: Any, erelease: Any) -> None:
        if eclick.xdata is None or erelease.xdata is None or eclick.ydata is None or erelease.ydata is None:
            return
        x0, x1 = sorted([float(eclick.xdata), float(erelease.xdata)])
        y0, y1 = sorted([float(eclick.ydata), float(erelease.ydata)])
        self._pending_vertices = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        self.apply_gate_btn.setEnabled(True)

    def apply_drawn_gate(self) -> bool:
        """Apply the currently drawn interactive Polygon or Box gate."""
        verts = self._pending_vertices
        if verts is None and self._roi_selector is not None and hasattr(self._roi_selector, "verts"):
            cand = np.asarray(self._roi_selector.verts, dtype=np.float64)
            if cand.ndim == 2 and len(cand) >= 3:
                verts = cand
        if verts is None or len(verts) < 3:
            return False
        ok = self.apply_polygon_gate(verts)
        self.draw_gate_btn.blockSignals(True)
        self.draw_gate_btn.setChecked(False)
        self.draw_gate_btn.setText("Draw Gate")
        self.draw_gate_btn.blockSignals(False)
        self._deactivate_roi_selector()
        self.apply_gate_btn.setEnabled(False)
        return ok

    def apply_polygon_gate(
        self,
        vertices: Sequence[Sequence[float]],
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        name: Optional[str] = None,
    ) -> bool:
        """Chain a 2D polygon gate (`AND` logic) onto `self.gating_history` and update FOV masks."""
        if self.df.empty:
            return False
        xc = x_col or self.x_combo.currentText()
        yc = y_col or self.y_combo.currentText()
        if xc not in self.df.columns or yc not in self.df.columns:
            logger.warning(f"Gate columns ({xc}, {yc}) not found in DataFrame.")
            return False

        poly = np.asarray(vertices, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            return False

        gate_name = name or f"Gate {len(self.gating_history) + 1}"
        self.gating_history.append(
            {
                "name": str(gate_name),
                "x_axis": str(xc),
                "y_axis": str(yc),
                "polygon": [[float(px), float(py)] for px, py in poly],
            }
        )
        self._recompute_gates()
        return True

    def apply_box_gate(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        name: Optional[str] = None,
    ) -> bool:
        """Convenience wrapper to chain an axis-aligned rectangular gate."""
        x0, x1 = sorted([float(xmin), float(xmax)])
        y0, y1 = sorted([float(ymin), float(ymax)])
        verts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return self.apply_polygon_gate(verts, x_col=x_col, y_col=y_col, name=name)

    def apply_range_gate(
        self,
        col: Optional[str],
        low: float,
        high: float,
        name: Optional[str] = None,
    ) -> bool:
        """Chain a 1D range threshold gate (`low <= col <= high`, AND logic) onto `self.gating_history`."""
        if self.df.empty:
            return False
        axis = str(col or self._resolve_hist_column())
        if not axis or axis not in self.df.columns:
            logger.warning(f"1D gate column '{axis}' not found in DataFrame.")
            return False
        lo, hi = sorted([float(low), float(high)])
        gate_name = name or f"Gate {len(self.gating_history) + 1}"
        self.gating_history.append(
            {
                "name": str(gate_name),
                "type": "range_1d",
                "axis": axis,
                "low": float(lo),
                "high": float(hi),
            }
        )
        self._hist_preview_range = None
        self._sync_hist_spin_bounds()
        self._recompute_gates()
        return True

    def undo_last_gate(self) -> None:
        if not self.gating_history:
            return
        self.gating_history.pop()
        self._hist_preview_range = None
        self._sync_hist_spin_bounds()
        self._recompute_gates()

    def clear_gates(self) -> None:
        self._deactivate_roi_selector()
        if self.draw_gate_btn.isChecked():
            self.draw_gate_btn.setChecked(False)
        self._hist_preview_range = None
        self.gating_history = []
        self._sync_hist_spin_bounds()
        self._recompute_gates()

    def _recompute_gates(self) -> None:
        """Re-evaluate the full chained `gating_history` (`AND` mask for 1D range + 2D polygon/box gates)."""
        n_tot = len(self.df)
        mask = np.ones(n_tot, dtype=bool)
        self.gate_list_widget.clear()

        for gi, gate in enumerate(self.gating_history, start=1):
            g_name = gate.get("name", f"Gate {gi}")
            if gate.get("type") == "range_1d" or ("axis" in gate and "low" in gate and "high" in gate):
                ax_col = str(gate["axis"])
                lo, hi = sorted([float(gate["low"]), float(gate["high"])])
                if ax_col not in self.df.columns:
                    self.gate_list_widget.addItem(f"{g_name}: [SKIPPED - missing {ax_col}]")
                    continue
                vals = pd.to_numeric(self.df[ax_col], errors="coerce").to_numpy(dtype=np.float64)
                step_in = np.isfinite(vals) & (vals >= lo) & (vals <= hi)
                mask &= step_in
                self.gate_list_widget.addItem(
                    f"{g_name}: {lo:.3g} ≤ {ax_col} ≤ {hi:.3g}  ->  {int(mask.sum())}/{n_tot} cells"
                )
                continue

            xc = gate["x_axis"]
            yc = gate["y_axis"]
            poly = np.asarray(gate["polygon"], dtype=np.float64)
            if xc not in self.df.columns or yc not in self.df.columns:
                self.gate_list_widget.addItem(f"{g_name}: [SKIPPED - missing {xc} or {yc}]")
                continue
            xv = pd.to_numeric(self.df[xc], errors="coerce").to_numpy(dtype=np.float64)
            yv = pd.to_numeric(self.df[yc], errors="coerce").to_numpy(dtype=np.float64)
            fin = np.isfinite(xv) & np.isfinite(yv)
            step_in = np.zeros(n_tot, dtype=bool)
            if np.any(fin):
                pts = np.column_stack([xv[fin], yv[fin]])
                # Small negative radius includes boundary points cleanly for box/polygon gates
                step_in[fin] = MplPath(poly).contains_points(pts, radius=-1e-9) | MplPath(poly).contains_points(
                    pts, radius=1e-9
                )
            mask &= step_in
            self.gate_list_widget.addItem(
                f"{g_name}: {xc} vs {yc}  ->  {int(mask.sum())}/{n_tot} cells"
            )

        self.inside_gate = mask
        self._update_gate_buttons()
        self._update_gate_status_label()
        self._sync_gated_masks_layer()
        self.update_plot()
        self.update_histogram()
        self.gate_updated.emit(self.get_gated_dataframe())

    def _update_gate_buttons(self) -> None:
        has_gates = len(self.gating_history) > 0
        self.undo_gate_btn.setEnabled(has_gates)
        self.clear_gates_btn.setEnabled(has_gates)

    def _update_gate_status_label(self) -> None:
        n_tot = len(self.df)
        n_in = int(self.inside_gate.sum()) if len(self.inside_gate) == n_tot else n_tot
        pct = (100.0 * n_in / n_tot) if n_tot > 0 else 0.0
        n_g = len(self.gating_history)
        self.gate_status_label.setText(
            f"Active Population: {n_in} / {n_tot} cells ({pct:.1f}%)  •  {n_g} active gate{'s' if n_g != 1 else ''}"
        )

    def get_gated_dataframe(self) -> pd.DataFrame:
        """Return a copy of `self.df` filtered to cells passing all active gates."""
        if self.df.empty:
            return self.df.copy()
        return self.df.loc[self.inside_gate].reset_index(drop=True)

    def get_gated_mask_array(self) -> Optional[np.ndarray]:
        """Return an integer mask array matching `self._masks_layer.data` with rejected cell IDs zeroed out."""
        if self._masks_layer is None or self.df.empty:
            return None
        raw_masks = np.asarray(self._masks_layer.data)
        passed_ids = self.df.loc[self.inside_gate, self.id_col].astype(int).to_numpy()
        keep = np.isin(raw_masks, passed_ids)
        return np.where(keep, raw_masks, 0).astype(np.int32, copy=False)

    def _sync_gated_masks_layer(self, *_: Any) -> None:
        """Live-update (or clean up) the `<root>_Gated_Masks` Labels layer on the Napari FOV."""
        from napari.layers import Labels

        if self.viewer is None or self._masks_layer is None:
            return

        has_gates = len(self.gating_history) > 0 and self.sync_fov_gate_check.isChecked()
        if not has_gates:
            if self._gated_layer_name in self.viewer.layers:
                self.viewer.layers.remove(self.viewer.layers[self._gated_layer_name])
            if self._pre_gate_mask_opacity is not None:
                try:
                    self._masks_layer.opacity = float(self._pre_gate_mask_opacity)
                except Exception:
                    pass
                self._pre_gate_mask_opacity = None
            return

        gated_arr = self.get_gated_mask_array()
        if gated_arr is None:
            return

        if self._pre_gate_mask_opacity is None:
            self._pre_gate_mask_opacity = float(getattr(self._masks_layer, "opacity", 0.7))
        try:
            self._masks_layer.opacity = min(0.18, self._pre_gate_mask_opacity)
        except Exception:
            pass

        if self._gated_layer_name in self.viewer.layers and isinstance(
            self.viewer.layers[self._gated_layer_name], Labels
        ):
            g_lyr = self.viewer.layers[self._gated_layer_name]
            g_lyr.data = gated_arr
            g_lyr.visible = True
        else:
            prev_active = self.viewer.layers.selection.active
            kw = {
                "name": self._gated_layer_name,
                "opacity": 0.85,
                "scale": tuple(float(v) for v in self._masks_layer.scale),
                "translate": tuple(float(v) for v in self._masks_layer.translate),
                "metadata": dict(getattr(self._masks_layer, "metadata", None) or {}),
            }
            self.viewer.add_labels(gated_arr, **kw)
            if prev_active is not None and prev_active in self.viewer.layers:
                self.viewer.layers.selection.active = prev_active

    def save_gating_scheme(
        self,
        file_path: Optional[str | os.PathLike] = None,
        scheme_name: Optional[str] = None,
    ) -> Optional[str]:
        """Save `gating_history` to a `cellstream-explorer`-compatible `.json` gating scheme."""
        if not self.gating_history:
            if file_path is None:
                QMessageBox.warning(self, "No Active Gates", "Draw and apply at least one gate before saving a scheme.")
            return None

        if file_path is None:
            name_in, ok = QInputDialog.getText(
                self, "Gating Scheme Name", "Enter a name for this gating scheme:", text=scheme_name or "GatingScheme"
            )
            if not ok:
                return None
            scheme_name = name_in.strip() or "GatingScheme"
            suggested = f"{scheme_name.replace(' ', '_')}.json"
            chosen, _ = QFileDialog.getSaveFileName(
                self, "Save Gating Scheme", suggested, "JSON Files (*.json);;All Files (*)"
            )
            if not chosen:
                return None
            file_path = chosen
        else:
            scheme_name = scheme_name or Path(file_path).stem

        out_path = str(file_path)
        if not out_path.lower().endswith(".json"):
            out_path += ".json"

        payload = {
            "version": "1.0",
            "scheme_name": str(scheme_name),
            "gates": self.gating_history,
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info(f"Saved gating scheme ({len(self.gating_history)} gates) to {out_path}")
        return out_path

    def load_gating_scheme(self, file_path: Optional[str | os.PathLike] = None) -> bool:
        """Load a `cellstream-explorer`-compatible `.json` gating scheme and apply all gates in sequence."""
        if file_path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self, "Load Gating Scheme", "", "JSON Files (*.json);;All Files (*)"
            )
            if not chosen:
                return False
            file_path = chosen

        with open(str(file_path), "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        gates = payload.get("gates")
        if not isinstance(gates, list):
            raise ValueError(f"Invalid gating scheme JSON in {file_path}: missing 'gates' list.")

        missing_cols: List[str] = []
        valid_gates: List[Dict[str, Any]] = []
        for g in gates:
            if g.get("type") == "range_1d" or ("axis" in g and "low" in g and "high" in g):
                ax_col = str(g.get("axis", ""))
                if ax_col not in self.df.columns:
                    missing_cols.append(ax_col)
                    continue
                lo, hi = sorted([float(g["low"]), float(g["high"])])
                valid_gates.append(
                    {
                        "name": str(g.get("name", f"Gate {len(valid_gates) + 1}")),
                        "type": "range_1d",
                        "axis": ax_col,
                        "low": lo,
                        "high": hi,
                    }
                )
                continue

            xc, yc = str(g.get("x_axis", "")), str(g.get("y_axis", ""))
            poly = g.get("polygon")
            if xc not in self.df.columns:
                missing_cols.append(xc)
                continue
            if yc not in self.df.columns:
                missing_cols.append(yc)
                continue
            if not isinstance(poly, list) or len(poly) < 3:
                continue
            valid_gates.append(
                {
                    "name": str(g.get("name", f"Gate {len(valid_gates) + 1}")),
                    "x_axis": xc,
                    "y_axis": yc,
                    "polygon": [[float(px), float(py)] for px, py in poly],
                }
            )

        self._hist_preview_range = None
        self.gating_history = valid_gates
        self._sync_hist_spin_bounds()
        self._recompute_gates()
        if valid_gates:
            last_2d = next((g for g in reversed(valid_gates) if "x_axis" in g and "y_axis" in g), None)
            if last_2d is not None and last_2d["x_axis"] in self.numeric_cols_visible and last_2d["y_axis"] in self.numeric_cols_visible:
                self._updating_controls = True
                self.x_combo.setCurrentText(last_2d["x_axis"])
                self.y_combo.setCurrentText(last_2d["y_axis"])
                self._updating_controls = False
                self.update_plot()
            last_1d = next((g for g in reversed(valid_gates) if g.get("type") == "range_1d"), None)
            if last_1d is not None and last_1d["axis"] in self.numeric_cols_visible:
                self._updating_controls = True
                self.hist_col_combo.setCurrentText(last_1d["axis"])
                self._updating_controls = False
                self._sync_hist_spin_bounds()
                self.update_histogram()

        if missing_cols:
            logger.warning(f"Skipped gates referencing missing columns: {sorted(set(missing_cols))}")
        return len(valid_gates) > 0

    def push_gated_to_results_history(self) -> Optional[Dict[str, Any]]:
        """Push the gated single-cell DataFrame and gated FOV mask array into `SpectralWidget`'s Results History."""
        if self.spectral_widget is None or self.df.empty:
            return None
        from qtpy.QtWidgets import QTreeWidgetItem

        gated_df = self.get_gated_dataframe()
        gated_masks = self.get_gated_mask_array()
        attrs: Dict[str, Any] = {
            "job_type": "gated_cells",
            "source_result": self.root_name,
            "source_table": self.table_key,
            "n_cells_gated": int(len(gated_df)),
            "n_cells_total": int(len(self.df)),
            "gating_scheme": {
                "version": "1.0",
                "scheme_name": f"{self.root_name}_gate",
                "gates": list(self.gating_history),
            },
        }
        if isinstance(self.root_data, dict) and isinstance(self.root_data.get("_attrs"), dict):
            if "acquisition" in self.root_data["_attrs"]:
                attrs["acquisition"] = self.root_data["_attrs"]["acquisition"]

        entry: Dict[str, Any] = {"gated_cell_data": gated_df, "_attrs": attrs}
        if gated_masks is not None:
            entry["gated_masks"] = gated_masks

        n_tag = f"Gated_{self.root_name.split('(')[0].strip()} ({len(gated_df)}/{len(self.df)} cells)"
        root_item = QTreeWidgetItem(self.spectral_widget.results_tree)
        root_item.setText(0, n_tag)
        root_item.setText(1, f"Dict ({len(entry) - 1} items)")
        self.spectral_widget.populate_tree(root_item, entry)
        self.spectral_widget.results_dict[id(root_item)] = entry
        root_item.setExpanded(True)
        self.spectral_widget.results_tree.setCurrentItem(root_item)
        return entry

    def export_gated_table(self, file_path: Optional[str | os.PathLike] = None) -> Optional[str]:
        """Export the gated single-cell DataFrame to `.parquet` or `.csv`."""
        if self.df.empty:
            return None
        gated_df = self.get_gated_dataframe()
        if file_path is None:
            safe = self.root_name.split("(")[0].strip().replace(" ", "_")
            suggested = f"{safe}_gated_cells.parquet"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Export Gated Single-Cell Table",
                suggested,
                "Parquet / CSV (*.parquet *.csv);;Parquet (*.parquet);;CSV (*.csv)",
            )
            if not chosen:
                return None
            file_path = chosen

        from cellstream.io import save_dataframe_safely

        saved = save_dataframe_safely(gated_df, str(file_path))
        logger.info(f"Exported gated table ({len(gated_df)} cells) to {saved}")
        return str(saved)

    def closeEvent(self, event: Any) -> None:
        self._deactivate_roi_selector()
        self._deactivate_hist_span()
        self._detach_viewer_callbacks()
        super().closeEvent(event)
