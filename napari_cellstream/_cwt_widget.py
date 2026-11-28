from magicgui import magicgui
from napari.types import ImageData
from napari.layers import Image
from napari import current_viewer
from qtpy.QtWidgets import QWidget
import torch
import numpy as np

from cellstream.cwt.utils import generate_cwt_image_cellstreams
from cellstream.metadata import freq_mhz_to_cwt_scales

from napari.qt.threading import thread_worker

@magicgui(
    call_button="Generate CWT Features",
    use_mhz_band={"tooltip": "Specify physical frequency range in mHz instead of manual wavelet scales"},
    min_freq_mhz={"step": 1.0, "min": 0.0, "max": 500.0},
    max_freq_mhz={"step": 1.0, "min": 0.5, "max": 500.0},
    blocks={"tooltip": "Enter 'auto' or a number of blocks"},
    temporal_stride={"min": 1, "max": 64, "tooltip": "Temporal decimation stride before CWT (1 = full rate)"},
    wavelet_choice={"visible": False},
    wavelet_parameters={"visible": False},
    nv={"visible": False},
    downsample_by={"step": 0.000001},
)
def generate_cwt_features_widget(
    use_mhz_band: bool = False,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 65.0,
    min_scale: int = 80,
    max_scale: int = 180,
    num_filter_banks: int = 1,
    carrier_channel: int = 0,
    blocks: str = 'auto',
    normalize_amplitudes: bool = False,
    use_gpu: bool = False,
    bank_method: str = 'max_pool',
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
    wavelet_choice: str = 'gmw',
    wavelet_parameters= None,
    nv: int = 32,
):
    
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    img = layer.data

    if img.ndim != 4:
        print("Expected image shape (T, C, X, Y)")
        return
    T, C, X, Y = img.shape

    from ._image_tools_widgets import materialize_layer_source, resolve_ram_budget_or_prompt

    ds_scale = float(downsample_by) if 0.0 < float(downsample_by) < 0.999 else None
    scale_sq = (ds_scale * ds_scale) if ds_scale is not None else 1.0
    try:
        src_itemsize = int(np.dtype(getattr(img, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    t_st = max(1, int(temporal_stride))
    in_bytes = float(T * C * X * Y) * (scale_sq * 4.0 if ds_scale is not None else float(src_itemsize))
    n_out_maps = sum(1 for k in (return_amplitude, return_scales, return_phase, return_z_score) if k)
    out_bytes = float(max(1, (T + t_st - 1) // t_st) * C * max(1, int(num_filter_banks)) * X * Y) * scale_sq * 4.0 * max(1, n_out_maps)
    proceed, ds_eff = resolve_ram_budget_or_prompt("CWT", in_bytes + out_bytes + 512 * 1024**2, ds_scale)
    if not proceed:
        return None
    if ds_eff != ds_scale and ds_eff is not None:
        generate_cwt_features_widget.downsample_by.value = float(ds_eff)
        downsample_by = float(ds_eff)
    ds_scale = ds_eff

    #prepare wavelet parameters BEFORE scale conversion
    if wavelet_parameters==None:
        wavelet=wavelet_choice #pure string
    else:
        wavelet=(wavelet_choice,wavelet_parameters) # tuple

    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)

    t_st = max(1, int(temporal_stride))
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
        generate_cwt_features_widget.min_scale.value = min_scale_eff
        generate_cwt_features_widget.max_scale.value = max_scale_eff
        convert_mhz_eff = True

    sampling = {"fs": float(fs_hz), "N": int(T)} if (convert_mhz_eff and fs_hz) else None

    generate_cwt_features_widget._abort_flag = False

    #prepare channel_outputs parameter
    channel_outputs=dict()
    for c in range(C):
        channel_returns=list()
        if return_amplitude==True:
            channel_returns.append('amp')
        if return_scales==True:
            channel_returns.append('freq')
        if return_phase==True:
            channel_returns.append('phase')
        if return_z_score==True:
            channel_returns.append('z_score')
        channel_outputs[c]=channel_returns
    
    blocks_val = 'auto' if str(blocks).strip(" '\"").lower() == 'auto' else int(str(blocks).strip(" '\""))

    from napari.utils import progress
    from qtpy.QtCore import QObject, Signal
    pbar = progress(total=0)

    class ProgressEmitter(QObject):
        total_signal = Signal(int)
        update_signal = Signal(int)
        desc_signal = Signal(str)
        
    emitter = ProgressEmitter()

    class MockTqdm:
        def __init__(self, iterable=None, total=None, **kwargs):
            if iterable is not None:
                try:
                    self.total = len(iterable)
                except TypeError:
                    self.total = 0
                self.iterable = iterable
            else:
                self.total = total or 0
                self.iterable = None
            
            self.n = 0
            emitter.desc_signal.emit("Processing blocks")
            emitter.total_signal.emit(self.total)
            
        def update(self, n=1):
            if getattr(generate_cwt_features_widget, '_abort_flag', False):
                raise RuntimeError("Job cancelled by user.")
            emitter.update_signal.emit(n)
            
        def __iter__(self):
            if self.iterable is not None:
                for x in self.iterable:
                    yield x
                    self.update(1)
        
        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    @thread_worker
    def _cwt_worker():
        import cellstream.cwt.utils as cwt_utils

        original_tqdm = getattr(cwt_utils, 'tqdm', None)
        cwt_utils.tqdm = MockTqdm
        print(f"Running CWT blockwise feature generation with {wavelet} and {nv}...")
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done, total):
                if getattr(generate_cwt_features_widget, '_abort_flag', False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.desc_signal.emit("Reading movie frames...")
                    emitter.total_signal.emit(max(1, int(total)))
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
                nv=nv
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
            if getattr(generate_cwt_features_widget, '_abort_flag', False):
                if use_gpu:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass

    worker = _cwt_worker()

    def set_total(val):
        pbar.total = val
        pbar.set_description("Processing blocks")

    def do_cancel():
        generate_cwt_features_widget._abort_flag = True
        cancel_cwt_button.text = "Cancelling..."
        cancel_cwt_button.enabled = False
        worker.quit()

    # Show and connect the cancel button
    cancel_cwt_button.text = "Cancel Job"
    cancel_cwt_button.enabled = True
    cancel_cwt_button.show()
    # connect the button (we use lambda to avoid unhashable issue if we need to disconnect later, or just store the connection)
    cancel_cwt_button.changed.connect(do_cancel)

    def cleanup():
        pbar.close()
        cancel_cwt_button.hide()
        try:
            cancel_cwt_button.changed.disconnect(do_cancel)
        except Exception:
            pass

    pbar.set_description("Pre-allocating arrays...")
    emitter.total_signal.connect(set_total)
    emitter.update_signal.connect(pbar.update)
    emitter.desc_signal.connect(pbar.set_description)
    worker.finished.connect(cleanup)
    return worker

from magicgui.widgets import PushButton
cancel_cwt_button = PushButton(text="Cancel Job")
cancel_cwt_button.hide()
generate_cwt_features_widget.append(cancel_cwt_button)