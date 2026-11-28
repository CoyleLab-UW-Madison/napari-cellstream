from magicgui import magicgui
from magicgui.widgets import PushButton
from napari.layers import Image
from napari import current_viewer
from napari.qt.threading import thread_worker
from napari.utils import progress
from qtpy.QtCore import QObject, Signal
import numpy as np
import torch

from cellstream.metadata import freq_mhz_to_fft_bins
from cellstream.stft.utils import generate_stft_image_cellstreams


@magicgui(
    call_button="Generate STFT Features",
    min_freq_mhz={"step": 1.0, "min": 0.0, "max": 250.0},
    max_freq_mhz={"step": 1.0, "min": 1.0, "max": 250.0},
    n_fft={"min": 16, "max": 2048, "step": 16},
    hop_length={"min": 1, "max": 128},
    detrend_window={"min": 0, "max": 511, "tooltip": "Rolling-mean detrend width (frames); 0 disables"},
    blocks={"tooltip": "Enter 'auto' or a number of blocks"},
    downsample_by={"step": 0.1, "min": 0.05, "max": 1.0},
)
def stft_gui_widget(
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    n_fft: int = 256,
    hop_length: int = 4,
    detrend_window: int = 15,
    carrier_channel: int = 0,
    blocks: str = "auto",
    use_gpu: bool = True,
    downsample_by: float = 1.0,
    normalize_histogram: bool = False,
    mean_center: bool = True,
    return_amplitude: bool = True,
    return_freq_mhz: bool = True,
    return_phase: bool = False,
    return_z_score: bool = True,
):
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    if raw_data.ndim == 5:
        raise RuntimeError("Expected 4D (T, C, Y, X) or 3D (T, Y, X) layer for STFT; project or extract a 4D ROI first.")
    if raw_data.ndim not in (3, 4):
        raise RuntimeError(f"Expected 3D or 4D layer, got shape {raw_data.shape}")

    from ._image_tools_widgets import materialize_layer_source, resolve_ram_budget_or_prompt

    ds_check = float(downsample_by) if 0.0 < float(downsample_by) < 0.999 else None
    scale_sq = (ds_check * ds_check) if ds_check is not None else 1.0
    try:
        src_itemsize = int(np.dtype(getattr(raw_data, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    in_bytes = float(np.prod(raw_data.shape)) * (scale_sq * 4.0 if ds_check is not None else float(src_itemsize))
    T = int(raw_data.shape[0])
    C = 1 if int(raw_data.ndim) == 3 else int(raw_data.shape[1])
    T_est = max(1, (T // max(1, int(hop_length))) + 1)
    n_out_maps = sum(1 for k in (return_amplitude, return_freq_mhz, return_phase, return_z_score) if k)
    out_bytes = float(T_est * C * int(raw_data.shape[-2]) * int(raw_data.shape[-1])) * scale_sq * 4.0 * max(1, n_out_maps)
    proceed, ds_eff = resolve_ram_budget_or_prompt("STFT", in_bytes + out_bytes + 512 * 1024**2, ds_check)
    if not proceed:
        return None
    if ds_eff != ds_check and ds_eff is not None:
        stft_gui_widget.downsample_by.value = float(ds_eff)
        downsample_by = float(ds_eff)

    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)
    sampling = {"fs": float(fs_hz), "N": int(T)} if fs_hz else None

    if sampling is not None:
        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=int(n_fft),
        )
        max_nyq = int(n_fft) // 2 + 1
        min_bin = int(lo_bin)
        max_bin = max_nyq if hi_bin is None else min(max_nyq, max(min_bin + 1, int(hi_bin)))
    else:
        min_bin, max_bin = 0, min(int(n_fft) // 2 + 1, 100)

    car_ch = min(max(0, int(carrier_channel)), C - 1)
    ch_returns = []
    if return_amplitude:
        ch_returns.append("amp")
    if return_freq_mhz:
        ch_returns.append("freq")
    if return_phase:
        ch_returns.append("phase")
    if return_z_score:
        ch_returns.append("z_score")
    if not ch_returns:
        ch_returns = ["amp", "freq"]
    channel_outputs = {c: list(ch_returns) for c in range(C)}

    blocks_val = "auto" if str(blocks).strip(" '\"").lower() == "auto" else int(str(blocks).strip(" '\""))
    ds_arg = float(downsample_by) if float(downsample_by) < 0.999 else None
    det_arg = int(detrend_window) if int(detrend_window) >= 3 else None

    stft_gui_widget._abort_flag = False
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
            emitter.desc_signal.emit("Computing GPU STFT blocks")
            emitter.total_signal.emit(self.total)

        def update(self, n=1):
            if getattr(stft_gui_widget, "_abort_flag", False):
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
    def _stft_worker():
        import cellstream.stft.utils as stft_utils

        original_tqdm = getattr(stft_utils, "tqdm", None)
        stft_utils.tqdm = MockTqdm
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done, total):
                if getattr(stft_gui_widget, "_abort_flag", False):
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
                raw_data,
                downsample_by=ds_eff,
                keep_compact=(ds_eff is None),
                progress_cb=_read_prog,
            )
            if isinstance(img_tensor, np.ndarray) and img_tensor.ndim == 3:
                img_tensor = np.expand_dims(img_tensor, axis=1)
            elif isinstance(img_tensor, torch.Tensor) and img_tensor.ndim == 3:
                img_tensor = img_tensor.unsqueeze(1)
            res = generate_stft_image_cellstreams(
                img=img_tensor,
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                detrend_window=det_arg,
                freq_unit="mhz",
                min_bin=min_bin,
                max_bin=max_bin,
                blocks=blocks_val,
                use_gpu=bool(use_gpu),
                downsample_by=None,
                normalize_histogram=bool(normalize_histogram),
                mean_center=bool(mean_center),
                carrier_channel=car_ch,
                channel_outputs=channel_outputs,
                sampling=sampling,
            )
            if isinstance(res, dict):
                attrs = dict(res.get("_attrs") or {})
                if acq:
                    stft_acq = dict(acq)
                    eff_dt = attrs.get("effective_dt_s")
                    if eff_dt:
                        stft_acq["dt_s"] = float(eff_dt)
                        stft_acq["fs_hz"] = 1.0 / float(eff_dt)
                    attrs["acquisition"] = stft_acq
                attrs.update(
                    {
                        "job_type": "stft",
                        "carrier_channel": int(car_ch),
                        "n_fft": int(n_fft),
                        "hop_length": int(hop_length),
                        "detrend_window": int(detrend_window),
                        "min_freq_mhz": float(min_freq_mhz),
                        "max_freq_mhz": float(max_freq_mhz),
                        "normalize_histogram": bool(normalize_histogram),
                        "mean_center": bool(mean_center),
                        "downsample_by": float(downsample_by),
                        "use_gpu": bool(use_gpu),
                    }
                )
                res["_attrs"] = attrs
            return res
        finally:
            if original_tqdm is not None:
                stft_utils.tqdm = original_tqdm
            if getattr(stft_gui_widget, "_abort_flag", False) and use_gpu and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _stft_worker()

    def set_total(val):
        pbar.total = max(1, int(val))
        pbar.set_description("Computing GPU STFT blocks")

    def do_cancel():
        stft_gui_widget._abort_flag = True
        cancel_stft_button.text = "Cancelling..."
        cancel_stft_button.enabled = False
        worker.quit()

    cancel_stft_button.text = "Cancel Job"
    cancel_stft_button.enabled = True
    cancel_stft_button.show()
    cancel_stft_button.changed.connect(do_cancel)

    def cleanup():
        pbar.close()
        cancel_stft_button.hide()
        try:
            cancel_stft_button.changed.disconnect(do_cancel)
        except Exception:
            pass

    pbar.set_description("Preparing STFT transform...")
    emitter.total_signal.connect(set_total)
    emitter.update_signal.connect(pbar.update)
    emitter.desc_signal.connect(pbar.set_description)
    worker.finished.connect(cleanup)
    return worker


cancel_stft_button = PushButton(text="Cancel Job")
cancel_stft_button.hide()
stft_gui_widget.append(cancel_stft_button)
