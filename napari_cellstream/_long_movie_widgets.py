"""
napari_cellstream._long_movie_widgets

Streaming tools for multi-hour recordings in the **Long Movie** tab:
  1. `wave_navigator_scout_widget`: Scans rolling temporal windows across a lazy
     stream to map when and where cells oscillate.
  2. `extract_stream_roi_widget`: Materializes a spatial/temporal ROI into RAM
     (with direct `Grab Bounds from Shapes / View`).
  3. `fm_ridge_tracker_widget`: Cleans STFT/CWT ridges via bimodal Otsu gating
     and classifies 5-state frequency-modulation trajectories.
"""

from typing import Any, Dict, List, Optional, Tuple

from magicgui import magicgui
from magicgui.widgets import PushButton
from napari import current_viewer
from napari.layers import Image, Shapes
from napari.qt.threading import thread_worker
import numpy as np
import pandas as pd
import torch

from ._image_tools_widgets import _add_cancel_button, _setup_progress


def _get_acq_from_layer(layer: Any) -> Tuple[Dict[str, Any], float]:
    """Extract acquisition metadata dictionary and frame interval `dt_s` (seconds) from a napari layer."""
    meta = dict((getattr(layer, "metadata", None) or {}).get("acquisition") or {})
    dt_s = meta.get("dt_s")
    if dt_s is None and meta.get("fs_hz"):
        dt_s = 1.0 / max(float(meta["fs_hz"]), 1e-12)
    dt_s = float(dt_s) if dt_s else 1.0
    return meta, dt_s


def _detrend_window_tensor(win: torch.Tensor, detrend_window: int) -> torch.Tensor:
    """Subtract a rolling local baseline along time axis ``dim=0``."""
    k = int(detrend_window)
    if k < 3 or win.shape[0] < 3:
        return win
    pad = min(k // 2, win.shape[0] - 1)
    if pad < 1:
        return win
    k_eff = 2 * pad + 1
    W, C, Y, X = win.shape
    flat = win.float().permute(1, 2, 3, 0).reshape(-1, 1, W)
    padded = torch.nn.functional.pad(flat, (pad, pad), mode="reflect")
    trend = torch.nn.functional.avg_pool1d(padded, kernel_size=k_eff, stride=1)
    return (flat - trend).reshape(C, Y, X, W).permute(3, 0, 1, 2)


@magicgui(
    call_button="Scout Active Wave Regions",
    window_s={"step": 30.0, "min": 30.0, "max": 7200.0},
    step_s={"step": 30.0, "min": 10.0, "max": 3600.0},
    channel={"min": 0, "max": 16},
    min_freq_mhz={"step": 1.0, "min": 0.5, "max": 250.0},
    max_freq_mhz={"step": 1.0, "min": 1.0, "max": 250.0},
    detrend_window={"min": 0, "max": 255, "tooltip": "Rolling-mean detrend width (frames) per window"},
    downsample_by={"step": 0.05, "min": 0.1, "max": 1.0},
)
def wave_navigator_scout_widget(
    window_s: float = 360.0,
    step_s: float = 180.0,
    channel: int = 0,
    min_freq_mhz: float = 10.0,
    max_freq_mhz: float = 70.0,
    detrend_window: int = 15,
    downsample_by: float = 0.5,
    use_gpu: bool = True,
) -> Any:
    """Scan sliding temporal windows across a streamed or in-memory timelapse to map active oscillatory epochs."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("Select a streamed or 4D Image layer first.")

    raw_data = layer.data
    if raw_data.ndim not in (3, 4):
        raise RuntimeError(f"Expected 3D or 4D timelapse layer, got shape {raw_data.shape}")

    acq_meta, dt_s = _get_acq_from_layer(layer)
    T_total = int(raw_data.shape[0])
    C_total = int(raw_data.shape[1]) if raw_data.ndim == 4 else 1
    orig_Y, orig_X = int(raw_data.shape[-2]), int(raw_data.shape[-1])
    ch = min(max(0, int(channel)), C_total - 1)

    win_frames = max(16, min(T_total, int(round(float(window_s) / max(dt_s, 1e-6)))))
    step_frames = max(1, min(win_frames, int(round(float(step_s) / max(dt_s, 1e-6)))))
    ds_arg = float(downsample_by) if float(downsample_by) < 0.999 else None

    wave_navigator_scout_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(wave_navigator_scout_widget, "Wave Navigator Scout...")

    @thread_worker
    def _scout_worker() -> Dict[str, Any]:
        from cellstream.metadata import freq_mhz_to_fft_bins
        from cellstream.utils import downsample as ds_fn, get_compute_device

        dev = get_compute_device(use_gpu=bool(use_gpu))
        fs_hz = 1.0 / max(dt_s, 1e-12)
        # Convert target physical frequency band (mHz) into discrete FFT bin indices for the scout window length
        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=fs_hz,
            n_frames=win_frames,
        )
        n_rfft = win_frames // 2 + 1
        lo_b = max(1, min(int(lo_bin), n_rfft - 2))
        hi_b = n_rfft if hi_bin is None else min(n_rfft, max(lo_b + 1, int(hi_bin)))
        bin_freqs_mhz = (np.fft.rfftfreq(win_frames, d=dt_s)[lo_b:hi_b] * 1000.0).astype(np.float32)
        bin_freqs_t = torch.from_numpy(bin_freqs_mhz).to(device=dev)
        hann = torch.hann_window(win_frames, dtype=torch.float32, device=dev).view(win_frames, 1, 1)

        is_lazy = bool(getattr(raw_data, "is_lazy", False))
        starts = list(range(0, max(1, T_total - win_frames + 1), step_frames))
        emitter.total_signal.emit(max(1, len(starts)))

        amp_list: List[np.ndarray] = []
        freq_list: List[np.ndarray] = []
        z_list: List[np.ndarray] = []
        centers: List[float] = []

        def _process_window(w_t: torch.Tensor, t0: int, t1: int) -> None:
            # Detrend slow drift, apply Hann taper, and find dominant in-band frequency and spectral Z-score per pixel
            if detrend_window >= 3:
                w_t = _detrend_window_tensor(w_t, int(detrend_window))
            w_ch = w_t[:, 0].to(device=dev, dtype=torch.float32)
            w_ch = w_ch - w_ch.mean(dim=0, keepdim=True)
            spec = torch.fft.rfft(w_ch * hann, dim=0).abs()
            sub = spec[lo_b:hi_b]
            peak_amp, peak_idx = sub.max(dim=0)
            peak_freq = bin_freqs_t[peak_idx]
            full_pos = spec[1:]
            mu = full_pos.mean(dim=0)
            sd = full_pos.std(dim=0).clamp_min(1e-6)
            z_map = (peak_amp - mu) / sd
            amp_list.append(peak_amp.detach().cpu().numpy().astype(np.float32))
            freq_list.append(peak_freq.detach().cpu().numpy().astype(np.float32))
            z_list.append(z_map.detach().cpu().numpy().astype(np.float32))
            centers.append(0.5 * (t0 + t1))

        if is_lazy:
            for w0, w1, w_ten in raw_data.stream.iter_temporal_windows(
                window_size=win_frames,
                step_size=step_frames,
                channels=[ch],
                downsample_by=ds_arg,
                z_policy=raw_data.z_policy,
                prefetch=2,
            ):
                if getattr(wave_navigator_scout_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                _process_window(w_ten, w0, w1)
                emitter.update_signal.emit(1)
        else:
            for s in starts:
                if getattr(wave_navigator_scout_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                e = min(T_total, s + win_frames)
                slc = raw_data[s:e, ch] if raw_data.ndim == 4 else raw_data[s:e]
                ten = slc.detach().float() if isinstance(slc, torch.Tensor) else torch.from_numpy(np.asarray(slc, dtype=np.float32))
                if ten.shape[0] < win_frames:
                    break
                ten_4d = ten.unsqueeze(1)
                if ds_arg is not None:
                    ten_4d = ds_fn(ten_4d, ds_arg)
                _process_window(ten_4d, s, e)
                emitter.update_signal.emit(1)

        if not amp_list:
            raise RuntimeError("Movie is shorter than one scout window; reduce window_s.")

        amp_arr = np.stack(amp_list, axis=0)[:, np.newaxis, :, :]
        freq_arr = np.stack(freq_list, axis=0)[:, np.newaxis, :, :]
        z_arr = np.stack(z_list, axis=0)[:, np.newaxis, :, :]
        heatmap = np.nanmax(z_arr[:, 0], axis=0).astype(np.float32)

        y_out, x_out = amp_arr.shape[-2], amp_arr.shape[-1]
        sy = float(orig_Y) / max(1, y_out)
        sx = float(orig_X) / max(1, x_out)
        nav_scale = (float(step_frames), 1.0, sy, sx)
        nav_translate = (float(win_frames) * 0.5, 0.0, 0.0, 0.0)

        win_acq = dict(acq_meta)
        eff_dt = float(dt_s) * float(step_frames)
        win_acq["dt_s"] = eff_dt
        win_acq["fs_hz"] = 1.0 / eff_dt

        extra_layers = [
            {
                "name": "Nav_Wave_Amp",
                "data": amp_arr,
                "scale": nav_scale,
                "translate": nav_translate,
                "colormap": "magma",
                "opacity": 0.85,
                "metadata": {"acquisition": win_acq, "center_frames": centers},
            },
            {
                "name": "Nav_FM_Freq_mHz",
                "data": np.where(z_arr >= 3.0, freq_arr, np.nan),
                "scale": nav_scale,
                "translate": nav_translate,
                "colormap": "turbo",
                "contrast_limits": (float(min_freq_mhz), float(max_freq_mhz)),
                "opacity": 0.78,
                "metadata": {"acquisition": win_acq, "center_frames": centers},
            },
            {
                "name": "Nav_Activity_Heatmap",
                "data": heatmap,
                "scale": (sy, sx),
                "colormap": "inferno",
                "opacity": 0.65,
                "metadata": {"acquisition": acq_meta},
            },
        ]

        return {
            "Nav_Wave_Amp": amp_arr,
            "Nav_FM_Freq_mHz": freq_arr,
            "Nav_Z_Score": z_arr,
            "Nav_Activity_Heatmap": heatmap,
            "_attrs": {
                "job_type": "windowed_vocoder",
                "carrier_channel": int(ch),
                "window_s": float(window_s),
                "step_s": float(step_s),
                "detrend_window": int(detrend_window),
                "min_freq_mhz": float(min_freq_mhz),
                "max_freq_mhz": float(max_freq_mhz),
                "downsample_by": float(downsample_by),
                "acquisition": win_acq,
                "_viewer_layers": extra_layers,
            },
        }

    worker = _scout_worker()
    _add_cancel_button(wave_navigator_scout_widget, worker, pbar)
    return worker


@magicgui(
    call_button="Extract Stream ROI",
    y_start={"min": 0, "max": 8192},
    y_end={"min": -1, "max": 8192, "tooltip": "-1 extracts to full image height"},
    x_start={"min": 0, "max": 8192},
    x_end={"min": -1, "max": 8192, "tooltip": "-1 extracts to full image width"},
    t_start={"min": 0, "max": 1000000},
    t_end={"min": -1, "max": 1000000, "tooltip": "-1 extracts to final frame"},
    t_stride={"min": 1, "max": 64},
    downsample_by={"step": 0.05, "min": 0.1, "max": 1.0},
)
def extract_stream_roi_widget(
    y_start: int = 0,
    y_end: int = -1,
    x_start: int = 0,
    x_end: int = -1,
    t_start: int = 0,
    t_end: int = -1,
    t_stride: int = 1,
    downsample_by: float = 1.0,
    name_suffix: str = "ROI",
) -> Any:
    """Materialize a spatial and temporal sub-volume from a lazy stream or timelapse layer into RAM."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("Select a streamed or 4D Image layer first.")

    raw_data = layer.data
    if raw_data.ndim not in (3, 4):
        raise RuntimeError(f"Expected 3D or 4D layer for ROI extraction, got shape {raw_data.shape}")

    acq_meta, dt_s = _get_acq_from_layer(layer)
    T_tot = int(raw_data.shape[0])
    Y_tot = int(raw_data.shape[-2])
    X_tot = int(raw_data.shape[-1])
    ry0 = max(0, min(Y_tot - 1, int(y_start)))
    ry1 = Y_tot if int(y_end) <= 0 else max(ry0 + 1, min(Y_tot, int(y_end)))
    rx0 = max(0, min(X_tot - 1, int(x_start)))
    rx1 = X_tot if int(x_end) <= 0 else max(rx0 + 1, min(X_tot, int(x_end)))
    ts0 = max(0, min(T_tot - 1, int(t_start)))
    ts1 = T_tot if int(t_end) <= 0 else max(ts0 + 1, min(T_tot, int(t_end)))
    stride = max(1, int(t_stride))
    ds_arg = float(downsample_by) if float(downsample_by) < 0.999 else None
    base_name = str(layer.name)
    clims = tuple(float(c) for c in layer.contrast_limits) if hasattr(layer, "contrast_limits") else None

    extract_stream_roi_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(extract_stream_roi_widget, "Extracting Stream ROI...")

    @thread_worker
    def _extract_worker() -> Dict[str, Any]:
        from cellstream.utils import downsample as ds_fn

        if getattr(raw_data, "is_lazy", False):
            state = {"init": False}

            def _prog(done: int, total: int) -> None:
                if getattr(extract_stream_roi_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                if not state["init"]:
                    emitter.total_signal.emit(max(1, int(total)))
                    state["init"] = True
                emitter.update_signal.emit(1)

            roi_t = raw_data.extract_roi(
                t_start=ts0,
                t_end=ts1,
                t_stride=stride,
                y0=ry0,
                y1=ry1,
                x0=rx0,
                x1=rx1,
                downsample_by=ds_arg,
                progress_cb=_prog,
            )
            roi_np = roi_t.cpu().numpy()
        else:
            emitter.total_signal.emit(1)
            slc = raw_data[ts0:ts1:stride, ..., ry0:ry1, rx0:rx1]
            ten = slc.detach().float() if isinstance(slc, torch.Tensor) else torch.from_numpy(np.asarray(slc, dtype=np.float32))
            if ten.ndim == 3:
                ten = ten.unsqueeze(1)
            if ds_arg is not None:
                ten = ds_fn(ten, ds_arg)
            roi_np = ten.cpu().numpy()
            emitter.update_signal.emit(1)

        roi_acq = dict(acq_meta)
        eff_dt = float(dt_s) * float(stride)
        roi_acq["dt_s"] = eff_dt
        roi_acq["fs_hz"] = 1.0 / eff_dt
        roi_acq["roi_bounds"] = {"t": [ts0, ts1, stride], "y": [ry0, ry1], "x": [rx0, rx1]}

        suf = str(name_suffix).strip() or "ROI"
        out_name = f"{base_name}_{suf}"
        if clims is None:
            p_lo, p_hi = np.percentile(roi_np[:: max(1, roi_np.shape[0] // 8)], [1.0, 99.5])
            clims_eff = (float(p_lo), float(max(p_hi, p_lo + 1.0)))
        else:
            clims_eff = clims

        return {
            "action": "add_image",
            "name": out_name,
            "data": roi_np,
            "contrast_limits": clims_eff,
            "metadata": {"acquisition": roi_acq},
        }

    worker = _extract_worker()
    _add_cancel_button(extract_stream_roi_widget, worker, pbar)
    return worker


def grab_roi_bounds(
    viewer: Optional[Any] = None,
    widget: Optional[Any] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Populate `extract_stream_roi_widget` Y/X bounds from active Shapes rectangle or zoomed viewport."""
    v = viewer if viewer is not None else current_viewer()
    w = widget if widget is not None else extract_stream_roi_widget
    if v is None:
        return None

    active = v.layers.selection.active
    img_lyr = active if isinstance(active, Image) else next((lyr for lyr in v.layers if isinstance(lyr, Image)), None)
    if img_lyr is None or getattr(img_lyr.data, "ndim", 0) < 2:
        return None
    Y_tot, X_tot = int(img_lyr.data.shape[-2]), int(img_lyr.data.shape[-1])

    bounds = None
    # 1. Prefer most recently added non-empty Shapes polygon/rectangle
    for lyr in reversed(list(v.layers)):
        is_shapes = isinstance(lyr, Shapes) or type(lyr).__name__ == "Shapes"
        if is_shapes and getattr(lyr, "data", None):
            pts = np.asarray(lyr.data[-1], dtype=np.float64)
            if pts.ndim >= 2 and pts.shape[0] >= 2 and pts.shape[-1] >= 2:
                yx = pts[..., -2:]
                y0 = int(np.floor(np.nanmin(yx[:, 0])))
                y1 = int(np.ceil(np.nanmax(yx[:, 0])))
                x0 = int(np.floor(np.nanmin(yx[:, 1])))
                x1 = int(np.ceil(np.nanmax(yx[:, 1])))
                bounds = (y0, y1, x0, x1)
                break

    # 2. Fall back to viewer crop bounds (set by proxy canvas or napari corner_pixels when zoomed)
    if bounds is None:
        vmeta = getattr(v, "metadata", None) or {}
        cb = vmeta.get("_cellstream_crop_bounds")
        if cb is not None and len(cb) == 4:
            y0, y1, x0, x1 = (int(round(float(val))) for val in cb)
            if (y1 - y0) < Y_tot - 2 or (x1 - x0) < X_tot - 2:
                bounds = (y0, y1, x0, x1)

    if bounds is None and hasattr(img_lyr, "corner_pixels") and img_lyr.corner_pixels is not None:
        cp = np.asarray(img_lyr.corner_pixels, dtype=np.float64)
        if cp.ndim == 2 and cp.shape[0] == 2 and cp.shape[1] >= 2:
            yx = cp[:, -2:]
            y0, x0 = int(np.floor(yx[0, 0])), int(np.floor(yx[0, 1]))
            y1, x1 = int(np.ceil(yx[1, 0])), int(np.ceil(yx[1, 1]))
            if (y1 - y0) < Y_tot - 2 or (x1 - x0) < X_tot - 2:
                bounds = (y0, y1, x0, x1)

    if bounds is None:
        bounds = (0, Y_tot, 0, X_tot)

    ry0 = max(0, min(Y_tot - 2, int(bounds[0])))
    ry1 = max(ry0 + 1, min(Y_tot, int(bounds[1])))
    rx0 = max(0, min(X_tot - 2, int(bounds[2])))
    rx1 = max(rx0 + 1, min(X_tot, int(bounds[3])))

    w.y_start.value = ry0
    w.y_end.value = ry1
    w.x_start.value = rx0
    w.x_end.value = rx1
    return (ry0, ry1, rx0, rx1)


grab_roi_button = PushButton(
    text="Grab Bounds from Shapes / View",
    tooltip="Read Y/X bounds from the active Shapes rectangle (or current zoomed viewport)",
)
grab_roi_button.changed.connect(lambda: grab_roi_bounds())
extract_stream_roi_widget.insert(0, grab_roi_button)


@magicgui(
    call_button="Track FM Ridges & Flashes",
    z_min={"step": 0.5, "min": 0.5, "max": 40.0},
    min_freq_mhz={"step": 1.0, "min": 1.0, "max": 250.0},
    max_freq_mhz={"step": 1.0, "min": 2.0, "max": 250.0},
    smooth_sigma={"step": 0.2, "min": 0.0, "max": 6.0},
    upscale={"min": 1, "max": 6},
    channel={"min": 0, "max": 16},
)
def fm_ridge_tracker_widget(
    z_min: float = 3.5,
    min_freq_mhz: float = 15.0,
    max_freq_mhz: float = 60.0,
    smooth_sigma: float = 1.0,
    upscale: int = 2,
    channel: int = 0,
) -> Any:
    """Clean STFT/CWT frequency ridges via bimodal Otsu gating and classify 5-state FM trajectories."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    # Locate STFT or CWT arrays either from spectral analyzer results_dict or viewer layers
    panel = None
    if hasattr(viewer, "window") and hasattr(viewer.window, "_dock_widgets"):
        for dw in viewer.window._dock_widgets.values():
            w = dw.widget() if hasattr(dw, "widget") else dw
            if hasattr(w, "results_dict") and hasattr(w, "results_tree"):
                panel = w
                break

    freq_arr = None
    amp_arr = None
    z_arr = None
    dt_s = 8.0

    def _to_tyx(val: Any) -> np.ndarray:
        a = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
        ch_i = min(max(0, int(channel)), a.shape[1] - 1) if a.ndim >= 4 else 0
        while a.ndim > 3:
            if a.ndim == 5:
                a = a[:, ch_i, 0]
            else:
                a = a[:, ch_i if a.shape[1] > 1 else 0]
        return a.astype(np.float32, copy=False)

    if panel is not None:
        # Prefer active/latest STFT_Result or CWT_Result in results_dict
        cand_items = []
        for idx_i in range(panel.results_tree.topLevelItemCount() - 1, -1, -1):
            it = panel.results_tree.topLevelItem(idx_i)
            txt = it.text(0)
            if txt.startswith(("STFT_Result", "CWT_Result")):
                cand_items.append((txt, panel.results_dict.get(id(it))))
        for _, d in cand_items:
            if not isinstance(d, dict):
                continue
            ch_key = int(channel) if int(channel) in d else (f"ch{channel}" if f"ch{channel}" in d else next((k for k in d if isinstance(d[k], dict) and "freq" in d[k]), None))
            if ch_key is not None and isinstance(d[ch_key], dict):
                chd = d[ch_key]
                if "freq" in chd and "amp" in chd:
                    freq_arr = _to_tyx(chd["freq"])
                    amp_arr = _to_tyx(chd["amp"])
                    z_arr = _to_tyx(chd["z_score"]) if "z_score" in chd else amp_arr
                    acq = (d.get("_attrs") or {}).get("acquisition") or {}
                    if acq.get("dt_s"):
                        dt_s = float(acq["dt_s"])
                    elif (d.get("_attrs") or {}).get("effective_dt_s"):
                        dt_s = float(d["_attrs"]["effective_dt_s"])
                    break

    if freq_arr is None:
        for lyr in viewer.layers:
            if "freq" in lyr.name.lower() and lyr.data.ndim in (3, 4, 5):
                freq_arr = _to_tyx(lyr.data)
                _, dt_s = _get_acq_from_layer(lyr)
            elif "z_score" in lyr.name.lower() and lyr.data.ndim in (3, 4, 5):
                z_arr = _to_tyx(lyr.data)
            elif "amp" in lyr.name.lower() and lyr.data.ndim in (3, 4, 5):
                amp_arr = _to_tyx(lyr.data)

    if freq_arr is None or amp_arr is None:
        raise RuntimeError("Run STFT or CWT first so freq, amp, and z_score features exist.")
    if z_arr is None:
        z_arr = amp_arr

    fm_ridge_tracker_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(fm_ridge_tracker_widget, "Tracking FM Ridges & Flashes...")

    @thread_worker
    def _tracker_worker() -> Dict[str, Any]:
        import matplotlib
        from cellstream.manifolds import classify_fm_states_and_slow_mod, clean_frequency_series_otsu

        emitter.total_signal.emit(3)
        T_out, H, W = freq_arr.shape

        # Normalize frequency units into millihertz (mHz) if upstream maps were stored in Hz (< 0.5)
        med_pos = float(np.nanmedian(freq_arr[freq_arr > 0])) if np.any(freq_arr > 0) else 0.0
        f_mhz = freq_arr * 1000.0 if (0.0 < med_pos < 0.5) else freq_arr

        # Gate genuinely oscillating pixels per frame (SNR >= z_min and frequency inside target biological band)
        gate = (z_arr >= float(z_min)) & (f_mhz >= float(min_freq_mhz)) & (f_mhz <= float(max_freq_mhz))
        act_cnt = gate.sum(axis=(1, 2))
        has_act = act_cnt > 0
        denom = np.maximum(act_cnt, 1).astype(np.float64)
        f_sum = np.where(gate & np.isfinite(f_mhz), f_mhz, 0.0).sum(axis=(1, 2), dtype=np.float64)
        f_mean_arr = np.where(has_act, f_sum / denom, np.nan)
        a_act = np.where(gate & np.isfinite(amp_arr), amp_arr, 0.0).sum(axis=(1, 2), dtype=np.float64) / denom
        a_all = np.nanmean(amp_arr, axis=(1, 2))
        a_mean_arr = np.where(has_act, a_act, a_all)
        z_act = np.where(gate & np.isfinite(z_arr), z_arr, 0.0).sum(axis=(1, 2), dtype=np.float64) / denom
        z_all = np.nanmean(z_arr, axis=(1, 2))
        z_mean_arr = np.where(has_act, z_act, z_all)

        t_arr = np.arange(T_out, dtype=np.float64) * float(dt_s)
        df = pd.DataFrame(
            {
                "frame": np.arange(T_out, dtype=np.int32),
                "time_s": t_arr,
                "time_h": t_arr / 3600.0,
                "raw_freq_mhz": f_mean_arr,
                "mean_amp": a_mean_arr,
                "mean_z_score": z_mean_arr,
                "active_area_px": act_cnt.astype(np.int32),
            }
        )
        emitter.update_signal.emit(1)

        clean_freq = clean_frequency_series_otsu(
            df["raw_freq_mhz"].to_numpy(dtype=np.float64),
            z_score=df["mean_z_score"].to_numpy(dtype=np.float64),
            z_min=float(z_min),
            mad_thresh=3.5,
        )
        cls_res = classify_fm_states_and_slow_mod(
            clean_freq,
            df["mean_amp"].to_numpy(dtype=np.float64),
            dt_min=max(float(dt_s) / 60.0, 0.1),
        )
        df["otsu_freq_mhz"] = clean_freq
        df["fm_state_id"] = cls_res["states"]
        labels = cls_res["state_labels"]
        df["fm_state"] = [labels[int(s)] if 0 <= int(s) < len(labels) else "Unknown" for s in cls_res["states"]]
        df["slow_period_min"] = float(cls_res["slow_period_min"])
        df["slow_peak_snr"] = float(cls_res["slow_peak_snr"])
        emitter.update_signal.emit(1)

        # Render high-contrast FM_Barcode_Movie_RGB (T_out, H*up, W*up, 3) fast via batched PyTorch ops
        cmap = matplotlib.colormaps["turbo"]
        f_span = max(float(max_freq_mhz - min_freq_mhz), 1e-6)
        amp_pos = amp_arr[amp_arr > 0]
        amp_scale = max(float(np.percentile(amp_pos, 98.5)) if amp_pos.size > 0 else 1.0, 1e-6)
        up = max(1, int(upscale))
        sig_val = float(smooth_sigma)
        from cellstream.utils import get_compute_device
        dev = get_compute_device(use_gpu=True)

        # Lookup table (256, 3) for instant RGB mapping
        lut_np = cmap(np.linspace(0.0, 1.0, 256))[..., :3].astype(np.float32)
        lut_t = torch.from_numpy(lut_np).to(dev)
        out_H, out_W = H * up, W * up
        rgb_u8 = np.empty((T_out, out_H, out_W, 3), dtype=np.uint8)

        batch_t = 256
        for s0 in range(0, T_out, batch_t):
            s1 = min(T_out, s0 + batch_t)
            ft_b = torch.from_numpy(np.ascontiguousarray(f_mhz[s0:s1])).to(dev)
            at_b = torch.from_numpy(np.ascontiguousarray(amp_arr[s0:s1])).to(dev)
            gm_b = torch.from_numpy(np.ascontiguousarray(gate[s0:s1])).to(dev)

            nf = torch.clamp((ft_b - float(min_freq_mhz)) / f_span, 0.0, 1.0)
            br = torch.clamp(at_b / amp_scale, 0.0, 1.0)
            wt = torch.where(gm_b, torch.clamp(0.35 + 0.65 * br, 0.0, 1.0), 0.08 * br)

            if sig_val > 0.05:
                nf_4 = torch.nn.functional.avg_pool2d(nf.unsqueeze(1), kernel_size=3, stride=1, padding=1)
                wt_4 = torch.nn.functional.avg_pool2d(wt.unsqueeze(1), kernel_size=3, stride=1, padding=1)
            else:
                nf_4 = nf.unsqueeze(1)
                wt_4 = wt.unsqueeze(1)

            if up > 1:
                nf_4 = torch.nn.functional.interpolate(nf_4, scale_factor=up, mode="bilinear", align_corners=False)
                wt_4 = torch.nn.functional.interpolate(wt_4, scale_factor=up, mode="bilinear", align_corners=False)

            idx_t = torch.clamp((nf_4[:, 0] * 255.0).round().long(), 0, 255)
            rgb_b = torch.clamp(lut_t[idx_t] * wt_4[:, 0].unsqueeze(-1), 0.0, 1.0)
            rgb_u8[s0:s1] = (rgb_b * 255.0).to(torch.uint8).cpu().numpy()

        emitter.update_signal.emit(1)

        acq_out = {"dt_s": float(dt_s), "fs_hz": 1.0 / max(float(dt_s), 1e-12)}
        return {
            "FM_Barcode_Movie_RGB": rgb_u8,
            "FM_Trace_Table": df,
            "_attrs": {
                "dt_s": float(dt_s),
                "min_freq_mhz": float(min_freq_mhz),
                "max_freq_mhz": float(max_freq_mhz),
                "z_min": float(z_min),
                "acquisition": acq_out,
                "_viewer_layers": [
                    {
                        "name": "FM_Barcode_Movie_RGB",
                        "data": rgb_u8,
                        "rgb": True,
                        "metadata": {"acquisition": acq_out},
                    }
                ],
            },
        }

    worker = _tracker_worker()
    _add_cancel_button(fm_ridge_tracker_widget, worker, pbar)
    return worker


ALL_LONG_MOVIE_TOOLS = [
    ("Wave Navigator Scout", wave_navigator_scout_widget, "Scout_Result"),
    ("Extract Stream ROI", extract_stream_roi_widget, "Extract_ROI"),
    ("FM Ridge & Flash Tracker", fm_ridge_tracker_widget, "FM_Tracker"),
]

from ._tooltips import LONG_MOVIE_TOOLTIPS, apply_module_tooltips

apply_module_tooltips(
    {
        "wave_navigator_scout_widget": wave_navigator_scout_widget,
        "extract_stream_roi_widget": extract_stream_roi_widget,
        "fm_ridge_tracker_widget": fm_ridge_tracker_widget,
    },
    LONG_MOVIE_TOOLTIPS,
)
