"""
napari_cellstream._stft_widget

Non-blocking `@magicgui` + `@thread_worker` Short-Time Fourier Transform (STFT) panel.
Slides a Hann window of `n_fft` frames every `hop_length` frames across each pixel
(optionally subtracting a rolling `detrend_window` baseline first) to track slow
frequency modulation across multi-hour recordings.
"""

from typing import Any, Dict, List, Optional

from magicgui import magicgui
from magicgui.widgets import PushButton
from napari import current_viewer
from napari.layers import Image
from napari.qt.threading import thread_worker
import numpy as np
import torch

from cellstream.metadata import freq_mhz_to_fft_bins
from cellstream.stft.utils import generate_stft_image_cellstreams


_STFT_LOCK_IN_MODE_TIP = (
    "Phase projection used to convert Cartesian lock-in phasors (X, Y) into `lock_in`:\n"
    "• dual_phase (default): Lag-invariant coupling amplitude R = sqrt(X² + Y²) across 0°–360° phase lags. Best when biological delay is unknown.\n"
    "• in_phase: Signed +X = A·cos(Δφ) projection. Peaks when the reporter rises synchronously with the carrier (0° front seat).\n"
    "• anti_phase: Signed −X = −A·cos(Δφ) projection. Peaks when the reporter is depleted where the carrier peaks (180° inverse).\n"
    "• custom_angle: Signed projection onto a custom carrier-relative seat angle (e.g. −34° for the trailing MinE back seat)."
)


@magicgui(
    call_button="Generate STFT Features",
    use_mhz_band={
        "label": "use frequency (mHz)",
        "tooltip": (
            "Toggle between physical frequency bounds in millihertz (mHz) and raw STFT bin indices.\n"
            "Default: True (synced automatically by `Sync Band -> Transforms`)."
        ),
    },
    min_freq_mhz={
        "step": 1.0,
        "min": 0.0,
        "max": 5000.0,
        "tooltip": (
            "Lowest frequency (mHz) searched in each sliding STFT window.\n"
            "Default: 8.0 mHz. Raise to suppress slow intensity drift; lower to capture slower oscillations."
        ),
    },
    max_freq_mhz={
        "step": 1.0,
        "min": 0.5,
        "max": 5000.0,
        "tooltip": (
            "Highest frequency (mHz) searched in each sliding STFT window.\n"
            "Default: 65.0 mHz. Raise for fast >100 mHz waves."
        ),
    },
    min_bin={
        "min": 0,
        "max": 2048,
        "tooltip": "Lower integer STFT frequency bin (editable when 'use frequency (mHz)' is unchecked). Default: 2.",
    },
    max_bin={
        "min": 1,
        "max": 2049,
        "tooltip": "Upper integer STFT frequency bin (editable when 'use frequency (mHz)' is unchecked). Default: 34.",
    },
    n_fft={
        "min": 16,
        "max": 2048,
        "step": 16,
        "tooltip": (
            "Sliding Hann window length in frames (trade-off between frequency precision and temporal sharpness).\n"
            "Default: 256 frames (great for multi-hour movies). Lower to 32–64 for short 100–250 frame movies."
        ),
    },
    hop_length={
        "min": 1,
        "max": 128,
        "tooltip": (
            "Frame step between consecutive STFT windows (output time axis is decimated by `hop_length`).\n"
            "Default: 4 frames. Larger hops run faster and use less RAM; smaller hops give smoother time curves."
        ),
    },
    detrend_window={
        "min": 0,
        "max": 511,
        "tooltip": (
            "Rolling-mean baseline subtraction width in frames before STFT (0 disables; >=3 removes slow drift/bleaching).\n"
            "Default: 15 frames. Set to ~2–3× your wave period for long multi-hour recordings."
        ),
    },
    carrier_channel={
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index of the primary MinDE wave carrier (usually 0 = MinD).\n"
            "Default: 0. All other channels are locked to this channel's sliding-window peak frequency and phase."
        ),
    },
    blocks={
        "tooltip": (
            "Number of spatial pixel chunks used to cap RAM/VRAM during STFT.\n"
            "Default: 'auto' (auto-sizes batches to available memory). Enter an integer to force manual batching."
        ),
    },
    use_gpu={
        "tooltip": (
            "Run sliding STFT on CUDA or Apple MPS GPU when available.\n"
            "Default: follows bottom hardware telemetry pill. Uncheck to force CPU."
        ),
    },
    downsample_by={
        "step": 0.05,
        "min": 0.05,
        "max": 1.0,
        "tooltip": (
            "Spatial XY scale factor before STFT (1.0 = full resolution, 0.5 = half XY = 4× faster & 4× less RAM).\n"
            "Default: 1.0. Lower to 0.5 for rapid multi-hour sweeps."
        ),
    },
    normalize_histogram={
        "tooltip": (
            "Standardize each frame & channel to zero mean / unit std before STFT.\n"
            "Default: False (preserves physical amplitude units). Enable if global illumination flickers strongly."
        ),
    },
    mean_center={
        "tooltip": (
            "Subtract each pixel's temporal mean before STFT.\n"
            "Default: True (removes DC offset so bin 0 does not leak into low frequencies)."
        ),
    },
    compensate_channel_delays={
        "label": "compensate camera delays",
        "tooltip": (
            "Subtract sequential exposure-midpoint time offsets (`channel_delays_s` from ND2/OME metadata) before computing phase lags & Lock-In.\n"
            "Default: True. Removes ~5–10° artificial lag caused by sequential camera channel exposures."
        ),
    },
    return_amplitude={
        "tooltip": "Output sliding-window carrier-locked amplitude movie (`stft_amp`). Default: True.",
    },
    return_freq_mhz={
        "tooltip": "Output sliding-window dominant carrier frequency movie in mHz (`stft_freq`, `turbo`). Default: True.",
    },
    return_phase={
        "tooltip": "Output sliding-window raw Fourier phase movie (`stft_phase`, `twilight`). Default: False.",
    },
    return_z_score={
        "tooltip": "Output sliding-window spectral SNR Z-score movie (`stft_z_score`). Default: True.",
    },
    return_lock_in={
        "label": "return lock-in",
        "tooltip": (
            "Carrier-locked phase-sensitive demodulation (rejects out-of-phase shot noise and retains internal Cartesian `lock_in_x, lock_in_y` "
            "for downstream Spatial Lock-In & 2×2 Dual-Phase Unmixing).\n"
            "Default: False. Enable for weak reporters or dual-seat multiplexing."
        ),
    },
    lock_in_phase_mode={
        "label": "lock-in mode",
        "choices": ["dual_phase", "in_phase", "anti_phase", "custom_angle"],
        "tooltip": _STFT_LOCK_IN_MODE_TIP,
        "visible": False,
    },
    lock_in_angle_deg={
        "label": "seat angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Target carrier-relative phase seat in degrees when `lock-in mode` is `custom_angle`.\n"
            "Default: −34.0° (canonical trailing MinE back seat behind 0° MinD front seat)."
        ),
        "visible": False,
    },
    lock_in_smooth_frames={
        "label": "lock-in smooth (frames)",
        "min": 1,
        "max": 65,
        "tooltip": (
            "Temporal smoothing window (in STFT hop frames) applied to Cartesian (X, Y) before lock-in projection.\n"
            "Default: 3 frames (reduces noise floor; set to 1 for unsmoothed per-window demodulation)."
        ),
        "visible": False,
    },
    lock_in_smooth_px={
        "label": "lock-in smooth (px)",
        "min": 0.0,
        "max": 12.0,
        "step": 0.5,
        "tooltip": (
            "Optional spatial Gaussian sigma (pixels) applied to signed Cartesian (X, Y) maps with carrier amplitude weighting "
            "before projecting pixel-level lock-in amplitude and phase.\n"
            "Default: 0.0 (unsmoothed). Try 2.0–3.0 px to suppress local pixel shot noise while keeping single-cell mask pooling unsmoothed."
        ),
        "visible": False,
    },
    return_lock_in_phase={
        "label": "return lock-in phase",
        "tooltip": (
            "Also output companion sliding-window phase lag movie `stft_lock_in_phase` in (−π, π] radians (`twilight`).\n"
            "Default: False. Enable to visualize phase shifts across time."
        ),
        "visible": False,
    },
)
def stft_gui_widget(
    use_mhz_band: bool = True,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    min_bin: int = 2,
    max_bin: int = 34,
    n_fft: int = 256,
    hop_length: int = 4,
    detrend_window: int = 15,
    carrier_channel: int = 0,
    blocks: str = "auto",
    use_gpu: bool = True,
    downsample_by: float = 1.0,
    normalize_histogram: bool = False,
    mean_center: bool = True,
    compensate_channel_delays: bool = True,
    return_amplitude: bool = True,
    return_freq_mhz: bool = True,
    return_phase: bool = False,
    return_z_score: bool = True,
    return_lock_in: bool = False,
    lock_in_phase_mode: str = "dual_phase",
    lock_in_angle_deg: float = -34.0,
    lock_in_smooth_frames: int = 3,
    lock_in_smooth_px: float = 0.0,
    return_lock_in_phase: bool = False,
) -> Any:
    """Launch a background `@thread_worker` running `generate_stft_image_cellstreams`."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    if raw_data.ndim == 5:
        raise RuntimeError(
            "Expected 4D (T, C, Y, X) or 3D (T, Y, X) layer for STFT; project or extract a 4D ROI first."
        )
    if raw_data.ndim not in (3, 4):
        raise RuntimeError(f"Expected 3D or 4D layer, got shape {raw_data.shape}")

    from ._image_tools_widgets import (
        _setup_progress,
        materialize_layer_source,
        resolve_ram_budget_or_prompt,
    )

    ds_check = float(downsample_by) if 0.0 < float(downsample_by) < 0.999 else None
    scale_sq = (ds_check * ds_check) if ds_check is not None else 1.0
    try:
        src_itemsize = int(np.dtype(getattr(raw_data, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    in_bytes = float(np.prod(raw_data.shape)) * (
        scale_sq * 4.0 if ds_check is not None else float(src_itemsize)
    )
    T = int(raw_data.shape[0])
    C = 1 if int(raw_data.ndim) == 3 else int(raw_data.shape[1])
    T_est = max(1, (T // max(1, int(hop_length))) + 1)
    n_out_maps = sum(
        1
        for k in (
            return_amplitude,
            return_freq_mhz,
            return_phase,
            return_z_score,
            return_lock_in,
            bool(return_lock_in and return_lock_in_phase),
        )
        if k
    )
    out_bytes = (
        float(T_est * C * int(raw_data.shape[-2]) * int(raw_data.shape[-1]))
        * scale_sq
        * 4.0
        * max(1, n_out_maps)
    )
    proceed, ds_eff = resolve_ram_budget_or_prompt(
        "STFT", in_bytes + out_bytes + 512 * 1024**2, ds_check
    )
    if not proceed:
        return None
    if ds_eff != ds_check and ds_eff is not None:
        stft_gui_widget.downsample_by.value = float(ds_eff)
        downsample_by = float(ds_eff)

    # Convert physical mHz bounds into discrete bin indices within each sliding `n_fft`-frame Hann window
    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)
    sampling = {"fs": float(fs_hz), "N": int(T)} if fs_hz else None

    max_nyq = int(n_fft) // 2 + 1
    if bool(use_mhz_band) and sampling is not None:
        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=int(n_fft),
        )
        min_bin_eff = int(lo_bin)
        max_bin_eff = max_nyq if hi_bin is None else min(max_nyq, max(min_bin_eff + 1, int(hi_bin)))
        stft_gui_widget._syncing_band = True
        try:
            stft_gui_widget.min_bin.value = min_bin_eff
            stft_gui_widget.max_bin.value = max_bin_eff
        finally:
            stft_gui_widget._syncing_band = False
    else:
        min_bin_eff = max(0, min(int(min_bin), max_nyq - 1))
        max_bin_eff = max(min_bin_eff + 1, min(int(max_bin), max_nyq))

    # Retain internal Cartesian `(lock_in_x, lock_in_y)` phasors when lock-in is active for downstream cell pooling
    car_ch = min(max(0, int(carrier_channel)), C - 1)
    channel_outputs: Dict[int, List[str]] = {}
    for c in range(C):
        ch_returns = []
        if return_amplitude:
            ch_returns.append("amp")
        if return_freq_mhz:
            ch_returns.append("freq")
        if return_phase:
            ch_returns.append("phase")
        if return_z_score:
            ch_returns.append("z_score")
        if return_lock_in:
            ch_returns.extend(["lock_in", "lock_in_x", "lock_in_y"])
            if c == car_ch and "amp" not in ch_returns:
                ch_returns.append("amp")
            if return_lock_in_phase:
                ch_returns.append("lock_in_phase")
        if not ch_returns:
            ch_returns = ["amp", "freq"]
        channel_outputs[c] = ch_returns

    delays_arg = (
        list(acq["channel_delays_s"])
        if (bool(compensate_channel_delays) and acq.get("channel_delays_s"))
        else None
    )

    blocks_val = (
        "auto"
        if str(blocks).strip(" '\"").lower() == "auto"
        else int(str(blocks).strip(" '\""))
    )
    det_arg = int(detrend_window) if int(detrend_window) >= 3 else None

    stft_gui_widget._abort_flag = False
    stft_label = "Computing GPU STFT blocks" if use_gpu else "Computing STFT blocks"
    pbar, emitter, MockTqdm = _setup_progress(stft_gui_widget, description=stft_label)

    @thread_worker
    def _stft_worker() -> Any:
        import cellstream.stft.utils as stft_utils

        original_tqdm = getattr(stft_utils, "tqdm", None)

        def _stft_tqdm(iterable: Any = None, total: Optional[int] = None, **kwargs: Any) -> Any:
            return MockTqdm(iterable=iterable, total=total, desc=stft_label)

        stft_utils.tqdm = _stft_tqdm
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done: int, total: int) -> None:
                if getattr(stft_gui_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.stage_signal.emit("Reading movie frames", max(1, int(total)))
                    read_state["init"] = True
                delta = max(0, int(done) - read_state["last"])
                read_state["last"] = int(done)
                if delta > 0:
                    emitter.update_signal.emit(delta)

            img_tensor = materialize_layer_source(
                raw_data,
                downsample_by=ds_eff,
                keep_compact=(ds_eff is None),
                progress_cb=_read_prog,
            )
            if isinstance(img_tensor, np.ndarray) and img_tensor.ndim == 3:
                img_tensor = np.expand_dims(img_tensor, axis=1)
            elif isinstance(img_tensor, torch.Tensor) and img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(1)
            emitter.desc_signal.emit(stft_label)
            res = generate_stft_image_cellstreams(
                img=img_tensor,
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                detrend_window=det_arg,
                freq_unit="mhz",
                min_bin=min_bin_eff,
                max_bin=max_bin_eff,
                blocks=blocks_val,
                use_gpu=bool(use_gpu),
                downsample_by=None,
                normalize_histogram=bool(normalize_histogram),
                mean_center=bool(mean_center),
                carrier_channel=car_ch,
                channel_outputs=channel_outputs,
                sampling=sampling,
                phase_mode=str(lock_in_phase_mode),
                phase_offset_deg=float(lock_in_angle_deg),
                lock_in_smooth_frames=int(lock_in_smooth_frames),
                lock_in_smooth_px=float(lock_in_smooth_px),
                channel_delays_s=delays_arg,
            )
            if isinstance(res, dict):
                attrs = dict(res.get("_attrs") or {})
                if acq:
                    stft_acq = dict(acq)
                    # Output STFT timepoints advance every `hop_length` raw frames (`effective_dt_s = hop_length * dt_s`)
                    eff_dt = attrs.get("effective_dt_s")
                    if eff_dt:
                        stft_acq["dt_s"] = float(eff_dt)
                        stft_acq["fs_hz"] = 1.0 / float(eff_dt)
                    attrs["acquisition"] = stft_acq
                attrs.update(
                    {
                        "job_type": "stft",
                        "use_mhz_band": bool(use_mhz_band),
                        "carrier_channel": int(car_ch),
                        "n_fft": int(n_fft),
                        "hop_length": int(hop_length),
                        "detrend_window": int(detrend_window),
                        "min_freq_mhz": float(min_freq_mhz),
                        "max_freq_mhz": float(max_freq_mhz),
                        "min_bin": int(min_bin_eff),
                        "max_bin": int(max_bin_eff),
                        "normalize_histogram": bool(normalize_histogram),
                        "mean_center": bool(mean_center),
                        "return_lock_in": bool(return_lock_in),
                        "phase_mode": str(lock_in_phase_mode),
                        "phase_offset_deg": float(lock_in_angle_deg),
                        "lock_in_smooth_frames": int(lock_in_smooth_frames),
                        "lock_in_smooth_px": float(lock_in_smooth_px),
                        "channel_delays_compensated": bool(delays_arg is not None),
                        "downsample_by": float(downsample_by),
                        "use_gpu": bool(use_gpu),
                    }
                )
                res["_attrs"] = attrs
            return res
        finally:
            if original_tqdm is not None:
                stft_utils.tqdm = original_tqdm
            if getattr(stft_gui_widget, "_abort_flag", False) and use_gpu:
                from cellstream.utils import empty_device_cache
                empty_device_cache()

    worker = _stft_worker()

    def do_cancel() -> None:
        stft_gui_widget._abort_flag = True
        cancel_stft_button.text = "Cancelling..."
        cancel_stft_button.enabled = False
        worker.quit()

    cancel_stft_button.text = "Cancel Job"
    cancel_stft_button.enabled = True
    cancel_stft_button.show()
    cancel_stft_button.changed.connect(do_cancel)

    def cleanup() -> None:
        pbar.close()
        cancel_stft_button.hide()
        try:
            cancel_stft_button.changed.disconnect(do_cancel)
        except Exception:
            pass

    worker.finished.connect(cleanup)
    return worker


cancel_stft_button = PushButton(text="Cancel Job")
cancel_stft_button.hide()
stft_gui_widget.append(cancel_stft_button)
stft_gui_widget._syncing_band = False


def _sync_stft_band_ui(source: str = "init") -> None:
    """Keep sliding-window physical `mHz` bounds and STFT bin indices synchronized with `n_fft` and movie timing."""
    w = stft_gui_widget
    if getattr(w, "_syncing_band", False):
        return
    from ._image_tools_widgets import get_active_layer_timing

    w._syncing_band = True
    try:
        use_mhz = bool(w.use_mhz_band.value)
        w.min_freq_mhz.enabled = use_mhz
        w.max_freq_mhz.enabled = use_mhz
        w.min_bin.enabled = not use_mhz
        w.max_bin.enabled = not use_mhz

        n_fft_val = max(16, int(w.n_fft.value))
        max_nyq = n_fft_val // 2 + 1
        if getattr(w.max_bin, "max", 0) < max_nyq:
            w.max_bin.max = max_nyq
        if getattr(w.min_bin, "max", 0) < max_nyq - 1:
            w.min_bin.max = max_nyq - 1

        _, fs_hz = get_active_layer_timing()
        if fs_hz is None or fs_hz <= 0:
            return

        nyq_mhz = 500.0 * float(fs_hz)
        if getattr(w.max_freq_mhz, "max", 0.0) < nyq_mhz:
            w.max_freq_mhz.max = round(nyq_mhz, 2)
        if getattr(w.min_freq_mhz, "max", 0.0) < nyq_mhz:
            w.min_freq_mhz.max = round(nyq_mhz, 2)

        if use_mhz:
            lo_b, hi_b = freq_mhz_to_fft_bins(
                min_freq_mhz=float(w.min_freq_mhz.value),
                max_freq_mhz=float(w.max_freq_mhz.value),
                fs_hz=fs_hz,
                n_frames=n_fft_val,
            )
            b0 = int(lo_b)
            b1 = max_nyq if hi_b is None else min(max_nyq, max(b0 + 1, int(hi_b)))
            w.min_bin.value = int(b0)
            w.max_bin.value = int(b1)
        else:
            b0 = max(0, min(int(w.min_bin.value), max_nyq - 1))
            b1 = max(b0 + 1, min(int(w.max_bin.value), max_nyq))
            f0 = round(b0 * fs_hz * 1000.0 / float(n_fft_val), 2)
            f1 = round(min(nyq_mhz, (b1 - 1) * fs_hz * 1000.0 / float(n_fft_val)), 2)
            w.min_freq_mhz.value = float(f0)
            w.max_freq_mhz.value = float(max(round(f0 + 0.5, 2), f1))
    finally:
        w._syncing_band = False


def _sync_stft_lock_in_ui(*_: Any) -> None:
    """Toggle visibility of STFT lock-in projection and smoothing controls based on `return_lock_in`."""
    w = stft_gui_widget
    show_li = bool(w.return_lock_in.value)
    for sub in (w.lock_in_phase_mode, w.lock_in_smooth_frames, w.lock_in_smooth_px, w.return_lock_in_phase):
        sub.visible = show_li
        sub.enabled = show_li
    show_ang = show_li and (str(w.lock_in_phase_mode.value) == "custom_angle")
    w.lock_in_angle_deg.visible = show_ang
    w.lock_in_angle_deg.enabled = show_ang


stft_gui_widget.sync_band_ui = _sync_stft_band_ui
stft_gui_widget.sync_lock_in_ui = _sync_stft_lock_in_ui
stft_gui_widget.use_mhz_band.changed.connect(lambda *_: _sync_stft_band_ui("toggle"))
stft_gui_widget.min_freq_mhz.changed.connect(lambda *_: _sync_stft_band_ui("freq"))
stft_gui_widget.max_freq_mhz.changed.connect(lambda *_: _sync_stft_band_ui("freq"))
stft_gui_widget.min_bin.changed.connect(lambda *_: _sync_stft_band_ui("bin"))
stft_gui_widget.max_bin.changed.connect(lambda *_: _sync_stft_band_ui("bin"))
stft_gui_widget.n_fft.changed.connect(lambda *_: _sync_stft_band_ui("n_fft"))
stft_gui_widget.return_lock_in.changed.connect(_sync_stft_lock_in_ui)
stft_gui_widget.lock_in_phase_mode.changed.connect(_sync_stft_lock_in_ui)
_sync_stft_band_ui("init")
_sync_stft_lock_in_ui()
