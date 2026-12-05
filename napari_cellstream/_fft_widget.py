"""
napari_cellstream._fft_widget

Non-blocking `@magicgui` + `@thread_worker` Fast Fourier Transform (FFT) panel.
Computes per-pixel amplitude, normalized amplitude, phase, and spectral Z-score
maps across the active `(T, C, Y, X)` movie layer, with bidirectional syncing
between raw FFT bin index (`max_bin`) and physical frequency (`max_freq_mhz`).
"""

from magicgui import magicgui
from magicgui.widgets import PushButton
import numpy as np
from napari.layers import Image
from napari import current_viewer
from napari.qt.threading import thread_worker
import torch

from cellstream.fft import generate_fft_features
from cellstream.metadata import freq_mhz_to_fft_bins


@magicgui(
    call_button="Generate FFT features",
    use_mhz_band={
        "label": "use frequency (mHz)",
        "tooltip": "Toggle between raw FFT bin cutoff and physical frequency cutoff in mHz",
    },
    max_bin={
        "min": 2,
        "max": 16384,
        "tooltip": "Upper FFT bin cutoff (editable when 'use frequency (mHz)' is unchecked)",
    },
    max_freq_mhz={
        "step": 1.0,
        "min": 0.0,
        "max": 5000.0,
        "tooltip": "Upper cutoff in mHz (editable when 'use frequency (mHz)' is checked)",
    },
    blocks={"tooltip": "Enter 'auto' or a number of blocks"},
    downsample_by={"step": 0.000001, "tooltip": "Spatial XY scale factor (1.0 = full resolution, 0.5 = half XY)"},
)
def fft_gui_widget(
    normalize_histogram: bool = True,
    use_mhz_band: bool = False,
    max_bin: int = 128,
    max_freq_mhz: float = 0.0,
    use_gpu: bool = False,
    blocks: str = "auto",
    downsample_by: float = 1.0,
    return_amplitude: bool = True,
    return_norm_amp: bool = False,
    return_phase: bool = False,
    return_z_score: bool = True,
):
    """Launch a background `@thread_worker` running `cellstream.fft.generate_fft_features`."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    fft_features_to_process = []
    if return_amplitude:
        fft_features_to_process.append("full_amplitude")
    if return_norm_amp:
        fft_features_to_process.append("normalized_amplitude")
    if return_phase:
        fft_features_to_process.append("phase")
    if return_z_score:
        fft_features_to_process.append("z_score")

    from cellstream.utils import empty_device_cache, get_compute_device

    device = get_compute_device(use_gpu=bool(use_gpu))
    if use_gpu and device.type == "cpu":
        print("No GPU (CUDA/MPS) detected; switching to CPU mode...")

    fft_gui_widget._abort_flag = False
    print(f"Performing blocked FFT processing using device: {device}")

    raw_data = layer.data
    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)

    T_len = int(raw_data.shape[0])
    nyq_bins = max(2, T_len // 2 + 1)
    if bool(use_mhz_band) and float(max_freq_mhz) > 0.0 and fs_hz:
        _, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=None,
            max_freq_mhz=float(max_freq_mhz),
            fs_hz=float(fs_hz),
            n_frames=T_len,
        )
        max_bin_eff = nyq_bins if hi_b is None else max(2, min(nyq_bins, int(hi_b)))
    else:
        max_bin_eff = max(2, min(nyq_bins, int(max_bin)))

    from ._image_tools_widgets import (
        _setup_progress,
        materialize_layer_source,
        resolve_ram_budget_or_prompt,
    )

    ds_scale = float(downsample_by) if float(downsample_by) < 0.999 else None
    scale_sq = (ds_scale * ds_scale) if ds_scale is not None else 1.0
    try:
        src_itemsize = int(np.dtype(getattr(raw_data, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    n_elems = float(np.prod(raw_data.shape))
    input_bytes = n_elems * (scale_sq * 4.0 if ds_scale is not None else float(src_itemsize))
    c_len = 1 if int(raw_data.ndim) == 3 else int(raw_data.shape[1])
    h_raw, w_raw = int(raw_data.shape[-2]), int(raw_data.shape[-1])
    output_bytes = (
        float(max_bin_eff)
        * float(c_len)
        * float(h_raw * w_raw)
        * scale_sq
        * 4.0
        * float(max(1, len(fft_features_to_process)))
    )
    proceed, ds_eff = resolve_ram_budget_or_prompt(
        "FFT", input_bytes + output_bytes + 512 * 1024**2, ds_scale
    )
    if not proceed:
        return None
    if ds_eff != ds_scale and ds_eff is not None:
        fft_gui_widget.downsample_by.value = float(ds_eff)
    ds_scale = ds_eff

    blocks_val = (
        "auto"
        if str(blocks).strip(" '\"").lower() == "auto"
        else int(str(blocks).strip(" '\""))
    )
    if blocks_val != "auto":
        h_eff = max(1, int(round(h_raw * (ds_scale or 1.0))))
        w_eff = max(1, int(round(w_raw * (ds_scale or 1.0))))
        num_pixels = h_eff * w_eff
        batch_size = max(1, int(num_pixels / blocks_val))
    else:
        batch_size = "auto"

    pbar, emitter, MockTqdm = _setup_progress(
        fft_gui_widget, description="Processing FFT batches"
    )

    @thread_worker
    def _fft_worker():
        import cellstream.fft.utils as fft_utils

        original_tqdm = getattr(fft_utils, "tqdm", None)

        def _fft_tqdm(iterable=None, total=None, **kwargs):
            return MockTqdm(iterable=iterable, total=total, desc="Processing FFT batches")

        fft_utils.tqdm = _fft_tqdm
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done, total):
                if getattr(fft_gui_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.stage_signal.emit("Reading movie frames", max(1, int(total)))
                    read_state["init"] = True
                delta = max(0, int(done) - read_state["last"])
                read_state["last"] = int(done)
                if delta > 0:
                    emitter.update_signal.emit(delta)

            if ds_scale is not None:
                print(f"Downsampling image by {ds_scale}...")
            image_data = materialize_layer_source(
                raw_data,
                downsample_by=ds_scale,
                keep_compact=(ds_scale is None),
                progress_cb=_read_prog,
            )
            emitter.desc_signal.emit("Processing FFT batches")
            feature_dict = generate_fft_features(
                image_data,
                normalize_histogram=normalize_histogram,
                max_bin=max_bin_eff,
                batch_size=batch_size,
                fft_features_to_process=fft_features_to_process,
                device=device,
            )
            if isinstance(feature_dict, dict):
                attrs = dict(feature_dict.get("_attrs") or {})
                attrs.update(
                    {
                        "job_type": "fft",
                        "use_mhz_band": bool(use_mhz_band),
                        "max_bin": int(max_bin_eff),
                        "max_freq_mhz": float(max_freq_mhz) if bool(use_mhz_band) else 0.0,
                        "normalize_histogram": bool(normalize_histogram),
                        "downsample_by": float(ds_scale if ds_scale is not None else downsample_by),
                        "fft_features_to_process": list(fft_features_to_process),
                        "use_gpu": bool(use_gpu),
                        "acquisition": dict(acq) if acq else {},
                    }
                )
                feature_dict["_attrs"] = attrs
            return feature_dict
        finally:
            if original_tqdm is not None:
                fft_utils.tqdm = original_tqdm
            if getattr(fft_gui_widget, "_abort_flag", False) and use_gpu:
                empty_device_cache(device)

    worker = _fft_worker()

    def do_cancel():
        fft_gui_widget._abort_flag = True
        cancel_fft_button.text = "Cancelling..."
        cancel_fft_button.enabled = False
        worker.quit()

    cancel_fft_button.text = "Cancel Job"
    cancel_fft_button.enabled = True
    cancel_fft_button.show()
    cancel_fft_button.changed.connect(do_cancel)

    def cleanup():
        pbar.close()
        cancel_fft_button.hide()
        try:
            cancel_fft_button.changed.disconnect(do_cancel)
        except Exception:
            pass

    worker.finished.connect(cleanup)
    return worker


cancel_fft_button = PushButton(text="Cancel Job")
cancel_fft_button.hide()
fft_gui_widget.append(cancel_fft_button)
fft_gui_widget._syncing_band = False


def _sync_fft_band_ui(source: str = "init") -> None:
    if getattr(fft_gui_widget, "_syncing_band", False):
        return
    from ._image_tools_widgets import get_active_layer_timing

    fft_gui_widget._syncing_band = True
    try:
        # Support programmatic assignments in scripts/tests (`max_freq_mhz.value = 60.0` or `0.0`)
        if source == "freq" and not bool(fft_gui_widget.use_mhz_band.value):
            fft_gui_widget.use_mhz_band.value = bool(float(fft_gui_widget.max_freq_mhz.value) > 0.0)
        elif source == "freq" and float(fft_gui_widget.max_freq_mhz.value) <= 0.0:
            fft_gui_widget.use_mhz_band.value = False
        elif source == "bin" and bool(fft_gui_widget.use_mhz_band.value):
            fft_gui_widget.use_mhz_band.value = False

        use_mhz = bool(fft_gui_widget.use_mhz_band.value)
        fft_gui_widget.max_freq_mhz.enabled = use_mhz
        fft_gui_widget.max_bin.enabled = not use_mhz

        T_len, fs_hz = get_active_layer_timing()
        if T_len is None or T_len < 2 or fs_hz is None or fs_hz <= 0:
            return

        nyq_bins = max(2, int(T_len) // 2 + 1)
        nyq_mhz = 500.0 * float(fs_hz)
        if getattr(fft_gui_widget.max_bin, "max", 0) < nyq_bins:
            fft_gui_widget.max_bin.max = nyq_bins
        if getattr(fft_gui_widget.max_freq_mhz, "max", 0.0) < nyq_mhz:
            fft_gui_widget.max_freq_mhz.max = round(nyq_mhz, 2)

        if use_mhz:
            cur_f = float(fft_gui_widget.max_freq_mhz.value)
            if cur_f <= 0.0:
                b_seed = max(2, min(nyq_bins, int(fft_gui_widget.max_bin.value)))
                cur_f = round(min(nyq_mhz, max(0.5, (b_seed - 1) * fs_hz * 1000.0 / float(T_len))), 2)
                fft_gui_widget.max_freq_mhz.value = cur_f
            _, hi_b = freq_mhz_to_fft_bins(None, cur_f, fs_hz=fs_hz, n_frames=T_len)
            b_eq = nyq_bins if hi_b is None else max(2, min(nyq_bins, int(hi_b)))
            fft_gui_widget.max_bin.value = int(b_eq)
        else:
            b_cur = max(2, min(nyq_bins, int(fft_gui_widget.max_bin.value)))
            f_eq = round(min(nyq_mhz, max(0.0, (b_cur - 1) * fs_hz * 1000.0 / float(T_len))), 2)
            fft_gui_widget.max_freq_mhz.value = float(f_eq)
    finally:
        fft_gui_widget._syncing_band = False


fft_gui_widget.sync_band_ui = _sync_fft_band_ui
fft_gui_widget.use_mhz_band.changed.connect(lambda *_: _sync_fft_band_ui("toggle"))
fft_gui_widget.max_freq_mhz.changed.connect(lambda *_: _sync_fft_band_ui("freq"))
fft_gui_widget.max_bin.changed.connect(lambda *_: _sync_fft_band_ui("bin"))
_sync_fft_band_ui("init")
