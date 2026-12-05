"""
napari_cellstream._cwt_widget

Non-blocking `@magicgui` + `@thread_worker` Continuous Wavelet Transform (CWT) panel.
Extracts carrier-locked time-frequency amplitude, instantaneous frequency/scale,
phase, phase difference, and Z-score movies across scales or physical `mHz` bounds.
Note that wavelet scale is inversely related to frequency: smaller scales probe
faster oscillations (higher `mHz`) and larger scales probe slower oscillations.
"""

from magicgui import magicgui
from magicgui.widgets import PushButton
from napari.layers import Image
from napari import current_viewer
from napari.qt.threading import thread_worker
import numpy as np
import torch

from cellstream.cwt import process_scales, scale_to_freq
from cellstream.cwt.utils import generate_cwt_image_cellstreams
from cellstream.metadata import freq_mhz_to_cwt_scales


@magicgui(
    call_button="Generate CWT Features",
    use_mhz_band={
        "label": "use frequency (mHz)",
        "tooltip": "Toggle between physical frequency range in mHz and manual wavelet scale indices",
    },
    min_freq_mhz={"step": 1.0, "min": 0.0, "max": 5000.0},
    max_freq_mhz={"step": 1.0, "min": 0.5, "max": 5000.0},
    min_scale={"min": 0, "max": 2048},
    max_scale={"min": 1, "max": 2048},
    blocks={"tooltip": "Enter 'auto' or a number of blocks"},
    temporal_stride={
        "min": 1,
        "max": 64,
        "tooltip": "Temporal decimation stride before CWT (1 = keep every frame; 2 = every 2nd frame)",
    },
    detrend_window={
        "min": 0,
        "max": 1023,
        "tooltip": "Rolling-mean baseline subtraction width in frames (0 disables; >=3 removes slow drift/bleaching)",
    },
    wavelet_choice={"visible": False},
    wavelet_parameters={"visible": False},
    nv={"visible": False},
    downsample_by={
        "step": 0.000001,
        "tooltip": "Spatial XY scale factor before CWT (1.0 = full resolution, 0.5 = half XY)",
    },
    return_lock_in={
        "label": "return lock-in",
        "tooltip": "Carrier-locked phase-sensitive demodulation (rejects out-of-phase shot noise for subtle reporters)",
    },
    lock_in_phase_mode={
        "label": "lock-in mode",
        "choices": ["dual_phase", "in_phase", "anti_phase"],
        "tooltip": "dual_phase (recommended): 0-180 deg lag-invariant R_tau; in_phase: +X synchronous; anti_phase: -X inverse",
        "visible": False,
    },
    lock_in_smooth_frames={
        "label": "lock-in smooth (frames)",
        "min": 1,
        "max": 65,
        "tooltip": "Temporal smoothing window (frames) applied to (X, Y) before lock-in magnitude (1 = instantaneous)",
        "visible": False,
    },
    return_lock_in_phase={
        "label": "return lock-in phase",
        "tooltip": "Also output companion lock-in phase lag movie theta_tau in (-pi, pi] radians",
        "visible": False,
    },
)
def generate_cwt_features_widget(
    use_mhz_band: bool = False,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 65.0,
    min_scale: int = 80,
    max_scale: int = 180,
    num_filter_banks: int = 1,
    carrier_channel: int = 0,
    blocks: str = "auto",
    normalize_amplitudes: bool = False,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    downsample_by: float = 1.0,
    temporal_stride: int = 1,
    detrend_window: int = 0,
    convert_to_mhz: bool = False,
    normalize_histogram: bool = True,
    mean_center: bool = False,
    return_amplitude: bool = True,
    return_scales: bool = True,
    return_phase: bool = False,
    return_z_score: bool = True,
    return_lock_in: bool = False,
    lock_in_phase_mode: str = "dual_phase",
    lock_in_smooth_frames: int = 5,
    return_lock_in_phase: bool = False,
    wavelet_choice: str = "gmw",
    wavelet_parameters=None,
    nv: int = 32,
):
    """Launch a background `@thread_worker` running `generate_cwt_image_cellstreams`."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    img = layer.data
    if img.ndim != 4:
        print("Expected image shape (T, C, X, Y)")
        return None
    T, C, X, Y = img.shape

    from ._image_tools_widgets import (
        _setup_progress,
        materialize_layer_source,
        resolve_ram_budget_or_prompt,
    )

    ds_scale = float(downsample_by) if 0.0 < float(downsample_by) < 0.999 else None
    scale_sq = (ds_scale * ds_scale) if ds_scale is not None else 1.0
    try:
        src_itemsize = int(np.dtype(getattr(img, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    t_st = max(1, int(temporal_stride))
    in_bytes = float(T * C * X * Y) * (scale_sq * 4.0 if ds_scale is not None else float(src_itemsize))
    n_out_maps = sum(
        1
        for k in (
            return_amplitude,
            return_scales,
            return_phase,
            return_z_score,
            return_lock_in,
            bool(return_lock_in and return_lock_in_phase),
        )
        if k
    )
    out_bytes = (
        float(max(1, (T + t_st - 1) // t_st) * C * max(1, int(num_filter_banks)) * X * Y)
        * scale_sq
        * 4.0
        * max(1, n_out_maps)
    )
    proceed, ds_eff = resolve_ram_budget_or_prompt(
        "CWT", in_bytes + out_bytes + 512 * 1024**2, ds_scale
    )
    if not proceed:
        return None
    if ds_eff != ds_scale and ds_eff is not None:
        generate_cwt_features_widget.downsample_by.value = float(ds_eff)
        downsample_by = float(ds_eff)
    ds_scale = ds_eff

    wavelet = wavelet_choice if wavelet_parameters is None else (wavelet_choice, wavelet_parameters)

    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)

    T_eff = max(2, (int(T) + t_st - 1) // t_st)
    fs_eff = float(fs_hz) / float(t_st) if fs_hz else None

    min_scale_eff = int(min_scale)
    max_scale_eff = int(max_scale)
    convert_mhz_eff = bool(convert_to_mhz)

    if use_mhz_band:
        if fs_eff is None:
            raise RuntimeError("Physical mHz band requires dt_s / fs_hz in the active layer metadata.")
        s0, s1 = freq_mhz_to_cwt_scales(
            min_freq_mhz=float(min_freq_mhz),
            max_freq_mhz=float(max_freq_mhz),
            fs_hz=fs_eff,
            n_frames=T_eff,
            wavelet=wavelet,
            nv=int(nv),
        )
        min_scale_eff, max_scale_eff = int(s0), int(s1)
        generate_cwt_features_widget._syncing_band = True
        try:
            generate_cwt_features_widget.min_scale.value = min_scale_eff
            generate_cwt_features_widget.max_scale.value = max_scale_eff
        finally:
            generate_cwt_features_widget._syncing_band = False
        convert_mhz_eff = True

    sampling = {"fs": float(fs_hz), "N": int(T)} if (convert_mhz_eff and fs_hz) else None
    generate_cwt_features_widget._abort_flag = False

    channel_outputs = {}
    for c in range(C):
        channel_returns = []
        if return_amplitude:
            channel_returns.append("amp")
        if return_scales:
            channel_returns.append("freq")
        if return_phase:
            channel_returns.append("phase")
        if return_z_score:
            channel_returns.append("z_score")
        if return_lock_in:
            channel_returns.append("lock_in")
            if return_lock_in_phase:
                channel_returns.append("lock_in_phase")
        if not channel_returns:
            channel_returns.append("amp")
        channel_outputs[c] = channel_returns

    blocks_val = (
        "auto"
        if str(blocks).strip(" '\"").lower() == "auto"
        else int(str(blocks).strip(" '\""))
    )

    pbar, emitter, MockTqdm = _setup_progress(
        generate_cwt_features_widget, description="Computing CWT blocks"
    )

    @thread_worker
    def _cwt_worker():
        import cellstream.cwt.utils as cwt_utils

        original_tqdm = getattr(cwt_utils, "tqdm", None)

        def _cwt_tqdm(iterable=None, total=None, **kwargs):
            return MockTqdm(iterable=iterable, total=total, desc="Computing CWT blocks")

        cwt_utils.tqdm = _cwt_tqdm
        print(f"Running CWT blockwise feature generation with {wavelet} and {nv}...")
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done, total):
                if getattr(generate_cwt_features_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.stage_signal.emit("Reading movie frames", max(1, int(total)))
                    read_state["init"] = True
                delta = max(0, int(done) - read_state["last"])
                read_state["last"] = int(done)
                if delta > 0:
                    emitter.update_signal.emit(delta)

            img_tensor = materialize_layer_source(
                img,
                downsample_by=ds_scale,
                keep_compact=(ds_scale is None),
                progress_cb=_read_prog,
            )
            emitter.desc_signal.emit("Computing CWT blocks")
            results = generate_cwt_image_cellstreams(
                img=img_tensor,
                min_scale=min_scale_eff,
                max_scale=max_scale_eff,
                num_filter_banks=num_filter_banks,
                normalize_amplitudes=normalize_amplitudes,
                blocks=blocks_val,
                use_gpu=use_gpu,
                bank_method=bank_method,
                downsample_by=None,
                temporal_stride=temporal_stride,
                detrend_window=detrend_window if int(detrend_window) >= 3 else None,
                freq_unit="mhz" if convert_mhz_eff else "hz",
                normalize_histogram=normalize_histogram,
                mean_center=mean_center,
                carrier_channel=carrier_channel,
                channel_outputs=channel_outputs,
                sampling=sampling,
                wavelet=wavelet,
                nv=nv,
                phase_mode=str(lock_in_phase_mode),
                lock_in_smooth_frames=int(lock_in_smooth_frames),
            )
            if isinstance(results, dict):
                attrs = dict(results.get("_attrs") or {})
                if acq:
                    cwt_acq = dict(acq)
                    if t_st > 1 and cwt_acq.get("dt_s"):
                        cwt_acq["dt_s"] = float(cwt_acq["dt_s"]) * t_st
                        cwt_acq["fs_hz"] = 1.0 / float(cwt_acq["dt_s"])
                    attrs["acquisition"] = cwt_acq
                attrs.update(
                    {
                        "job_type": "cwt",
                        "use_mhz_band": bool(use_mhz_band),
                        "min_freq_mhz": float(min_freq_mhz),
                        "max_freq_mhz": float(max_freq_mhz),
                        "min_scale": int(min_scale_eff),
                        "max_scale": int(max_scale_eff),
                        "num_filter_banks": int(num_filter_banks),
                        "carrier_channel": int(carrier_channel),
                        "temporal_stride": int(t_st),
                        "detrend_window": int(detrend_window),
                        "downsample_by": float(downsample_by),
                        "normalize_histogram": bool(normalize_histogram),
                        "mean_center": bool(mean_center),
                        "freq_unit": "mhz" if convert_mhz_eff else "hz",
                        "wavelet_choice": str(wavelet_choice),
                        "wavelet_parameters": wavelet_parameters,
                        "nv": int(nv),
                        "use_gpu": bool(use_gpu),
                    }
                )
                results["_attrs"] = attrs
            return results
        finally:
            if original_tqdm is not None:
                cwt_utils.tqdm = original_tqdm
            if getattr(generate_cwt_features_widget, "_abort_flag", False) and use_gpu:
                from cellstream.utils import empty_device_cache
                empty_device_cache()

    worker = _cwt_worker()

    def do_cancel():
        generate_cwt_features_widget._abort_flag = True
        cancel_cwt_button.text = "Cancelling..."
        cancel_cwt_button.enabled = False
        worker.quit()

    cancel_cwt_button.text = "Cancel Job"
    cancel_cwt_button.enabled = True
    cancel_cwt_button.show()
    cancel_cwt_button.changed.connect(do_cancel)

    def cleanup():
        pbar.close()
        cancel_cwt_button.hide()
        try:
            cancel_cwt_button.changed.disconnect(do_cancel)
        except Exception:
            pass

    worker.finished.connect(cleanup)
    return worker


cancel_cwt_button = PushButton(text="Cancel Job")
cancel_cwt_button.hide()
generate_cwt_features_widget.append(cancel_cwt_button)
generate_cwt_features_widget._syncing_band = False


def _sync_cwt_band_ui(source: str = "init") -> None:
    w = generate_cwt_features_widget
    if getattr(w, "_syncing_band", False):
        return
    from ._image_tools_widgets import get_active_layer_timing

    w._syncing_band = True
    try:
        use_mhz = bool(w.use_mhz_band.value)
        w.min_freq_mhz.enabled = use_mhz
        w.max_freq_mhz.enabled = use_mhz
        w.min_scale.enabled = not use_mhz
        w.max_scale.enabled = not use_mhz
        if source == "toggle" and use_mhz:
            w.convert_to_mhz.value = True

        T_len, fs_hz = get_active_layer_timing()
        if T_len is None or T_len < 2 or fs_hz is None or fs_hz <= 0:
            return

        t_st = max(1, int(w.temporal_stride.value))
        T_eff = max(2, (int(T_len) + t_st - 1) // t_st)
        fs_eff = float(fs_hz) / float(t_st)
        nyq_mhz = 500.0 * fs_eff
        if getattr(w.max_freq_mhz, "max", 0.0) < nyq_mhz:
            w.max_freq_mhz.max = round(nyq_mhz, 2)
        if getattr(w.min_freq_mhz, "max", 0.0) < nyq_mhz:
            w.min_freq_mhz.max = round(nyq_mhz, 2)

        wspec = (
            w.wavelet_choice.value
            if w.wavelet_parameters.value is None
            else (w.wavelet_choice.value, w.wavelet_parameters.value)
        )
        nv_val = max(1, int(w.nv.value))
        scales = process_scales("log-piecewise", N=T_eff, wavelet=wspec, nv=nv_val)
        n_sc = max(1, len(scales))
        if getattr(w.max_scale, "max", 0) < n_sc:
            w.max_scale.max = n_sc
        if getattr(w.min_scale, "max", 0) < max(1, n_sc - 1):
            w.min_scale.max = max(1, n_sc - 1)

        if use_mhz:
            lo_f = float(w.min_freq_mhz.value)
            hi_f = max(lo_f + 0.1, float(w.max_freq_mhz.value))
            s0, s1 = freq_mhz_to_cwt_scales(
                min_freq_mhz=lo_f,
                max_freq_mhz=hi_f,
                fs_hz=fs_eff,
                n_frames=T_eff,
                wavelet=wspec,
                nv=nv_val,
            )
            w.min_scale.value = int(s0)
            w.max_scale.value = int(s1)
        else:
            i0 = max(0, min(int(w.min_scale.value), n_sc - 1))
            i1 = max(i0, min(max(i0 + 1, int(w.max_scale.value)) - 1, n_sc - 1))
            f_pair = (
                scale_to_freq(
                    np.array([scales[i0], scales[i1]], dtype=np.float32),
                    wavelet=wspec,
                    N=T_eff,
                    fs=fs_eff,
                )
                * 1000.0
            )
            w.min_freq_mhz.value = round(float(min(f_pair[0], f_pair[1])), 2)
            w.max_freq_mhz.value = round(float(max(f_pair[0], f_pair[1])), 2)
    except Exception:
        pass
    finally:
        w._syncing_band = False


def _sync_cwt_lock_in_ui(*_) -> None:
    w = generate_cwt_features_widget
    show_li = bool(w.return_lock_in.value)
    for sub in (w.lock_in_phase_mode, w.lock_in_smooth_frames, w.return_lock_in_phase):
        sub.visible = show_li
        sub.enabled = show_li


generate_cwt_features_widget.sync_band_ui = _sync_cwt_band_ui
generate_cwt_features_widget.use_mhz_band.changed.connect(lambda *_: _sync_cwt_band_ui("toggle"))
generate_cwt_features_widget.min_freq_mhz.changed.connect(lambda *_: _sync_cwt_band_ui("freq"))
generate_cwt_features_widget.max_freq_mhz.changed.connect(lambda *_: _sync_cwt_band_ui("freq"))
generate_cwt_features_widget.min_scale.changed.connect(lambda *_: _sync_cwt_band_ui("scale"))
generate_cwt_features_widget.max_scale.changed.connect(lambda *_: _sync_cwt_band_ui("scale"))
generate_cwt_features_widget.temporal_stride.changed.connect(lambda *_: _sync_cwt_band_ui("stride"))
generate_cwt_features_widget.return_lock_in.changed.connect(_sync_cwt_lock_in_ui)
_sync_cwt_band_ui("init")
_sync_cwt_lock_in_ui()
