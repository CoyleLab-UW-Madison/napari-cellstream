from magicgui import magicgui
import numpy as np
from napari.layers import Image
from napari import current_viewer

from cellstream.fft import generate_fft_features
from cellstream.image import downsample
from cellstream.metadata import freq_mhz_to_fft_bins
import torch


from napari.qt.threading import thread_worker

@magicgui(
    call_button="Generate FFT features",
    max_freq_mhz={"step": 1.0, "min": 0.0, "max": 500.0, "tooltip": "Optional upper cutoff in mHz (0 uses max_bin)"},
    blocks={"tooltip": "Enter 'auto' or a number of blocks"},
    downsample_by={"step": 0.000001}
   )
def fft_gui_widget(
    normalize_histogram=True,
    max_bin=128,
    max_freq_mhz: float = 0.0,
    use_gpu: bool = False,
    blocks: str = 'auto',
    downsample_by: float=1,

    return_amplitude: bool = True,
    return_norm_amp: bool = False,
    return_phase: bool = False,
    return_z_score: bool = True
):
    
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    fft_features_to_process=[]
    if return_amplitude==True:
        fft_features_to_process.append('full_amplitude')
    if return_norm_amp==True:
        fft_features_to_process.append('normalized_amplitude')
    if return_phase==True:
        fft_features_to_process.append('phase')
    if return_z_score==True:
        fft_features_to_process.append('z_score')
        
        
    if use_gpu==True:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")  # For Macs with M1/M2 GPUs
        else:
            device = torch.device("cpu")
            print("No GPU detected; switching to CPU mode...")
    else:
        device = torch.device("cpu")
        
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
    if float(max_freq_mhz) > 0.0 and fs_hz:
        _, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=None,
            max_freq_mhz=float(max_freq_mhz),
            fs_hz=float(fs_hz),
            n_frames=T_len,
        )
        max_bin_eff = nyq_bins if hi_b is None else max(2, min(nyq_bins, int(hi_b)))
    else:
        max_bin_eff = max(2, min(nyq_bins, int(max_bin)))

    from ._image_tools_widgets import materialize_layer_source, resolve_ram_budget_or_prompt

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
    proceed, ds_eff = resolve_ram_budget_or_prompt("FFT", input_bytes + output_bytes + 512 * 1024**2, ds_scale)
    if not proceed:
        return None
    if ds_eff != ds_scale and ds_eff is not None:
        fft_gui_widget.downsample_by.value = float(ds_eff)
    ds_scale = ds_eff

    blocks_val = 'auto' if str(blocks).strip(" '\"").lower() == 'auto' else int(str(blocks).strip(" '\""))

    if blocks_val != 'auto':
        h_eff = max(1, int(round(h_raw * (ds_scale or 1.0))))
        w_eff = max(1, int(round(w_raw * (ds_scale or 1.0))))
        num_pixels = h_eff * w_eff
        batch_size = max(1, int(num_pixels / blocks_val))
    else:
        batch_size = 'auto'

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
            emitter.desc_signal.emit("Processing batches")
            emitter.total_signal.emit(self.total)
            
        def update(self, n=1):
            if getattr(fft_gui_widget, '_abort_flag', False):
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
    def _fft_worker():
        import cellstream.fft.utils as fft_utils

        original_tqdm = getattr(fft_utils, 'tqdm', None)
        fft_utils.tqdm = MockTqdm
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done, total):
                if getattr(fft_gui_widget, '_abort_flag', False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.desc_signal.emit("Reading movie frames...")
                    emitter.total_signal.emit(max(1, int(total)))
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
            feature_dict = generate_fft_features(
                image_data,
                normalize_histogram=normalize_histogram,
                max_bin=max_bin_eff,
                batch_size=batch_size,
                fft_features_to_process=fft_features_to_process,
                device=device
            )
            if isinstance(feature_dict, dict):
                attrs = dict(feature_dict.get("_attrs") or {})
                attrs.update(
                    {
                        "job_type": "fft",
                        "max_bin": int(max_bin_eff),
                        "max_freq_mhz": float(max_freq_mhz),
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
            if getattr(fft_gui_widget, '_abort_flag', False):
                if use_gpu:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass

    worker = _fft_worker()

    def set_total(val):
        pbar.total = val
        pbar.set_description("Processing batches")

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

    pbar.set_description("Pre-allocating arrays...")
    emitter.total_signal.connect(set_total)
    emitter.update_signal.connect(pbar.update)
    emitter.desc_signal.connect(pbar.set_description)
    worker.finished.connect(cleanup)
    return worker

from magicgui.widgets import PushButton
cancel_fft_button = PushButton(text="Cancel Job")
cancel_fft_button.hide()
fft_gui_widget.append(cancel_fft_button)
