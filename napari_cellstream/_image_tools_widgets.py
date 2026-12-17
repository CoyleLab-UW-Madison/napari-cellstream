"""
napari_cellstream._image_tools_widgets

Shared background-worker progress/ETA infrastructure and `@magicgui` tools for
the **Image Toolbox** tab (downsampling, false-color spectral projections,
Hilbert analytic phase, windowed-sinc FIR filters, wave-safe registration,
unsegmented pixel profiling, stoichiometry landscapes, Hann tapering, temporal
convolution, and phase-field velocity / defect / FTLE analysis).
"""

import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from magicgui import magicgui
from magicgui.widgets import PushButton
from napari import current_viewer
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from napari.utils import progress
import numpy as np
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QMessageBox, QWidget
import torch

from cellstream.filters import apply_fir_filter, create_bandpass_filter, create_ir_filter
from cellstream.hilbert import hilbert_transform
from cellstream.image import downsample
from cellstream.utils import empty_device_cache, get_compute_device
from cellstream.viz import color_by_axis

_logger = logging.getLogger(__name__)


def resolve_ram_budget_or_prompt(
    op_name: str,
    est_bytes: float,
    ds_scale: Optional[float] = None,
) -> Tuple[bool, Optional[float]]:
    """Check estimated working-set RAM against available system memory and prompt if tight."""
    try:
        import psutil
        avail_bytes = int(psutil.virtual_memory().available)
    except Exception:
        avail_bytes = 8 * (1024**3)

    if est_bytes <= 0.85 * avail_bytes:
        return True, ds_scale

    est_gb = est_bytes / (1024**3)
    avail_gb = avail_bytes / (1024**3)
    is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
    if is_offscreen:
        _logger.warning(
            f"{op_name} estimated working set ({est_gb:.2f} GiB) exceeds 85% of available RAM ({avail_gb:.2f} GiB)."
        )
        if est_bytes > 2.0 * avail_bytes:
            return False, ds_scale
        return True, ds_scale

    msg = QMessageBox()
    msg.setWindowTitle(f"Large {op_name} Working Set")
    msg.setIcon(QMessageBox.Warning)
    msg.setText(
        f"{op_name} needs roughly {est_gb:.1f} GiB of RAM, and {avail_gb:.1f} GiB is currently free.\n\n"
        "You can downsample 0.5x on the fly (4x less RAM), proceed at full resolution anyway, "
        "or cancel and use Long Movie -> Extract Stream ROI."
    )
    btn_ds = msg.addButton("Downsample 0.5x", QMessageBox.AcceptRole)
    btn_full = msg.addButton("Run Full-Res Anyway", QMessageBox.DestructiveRole)
    btn_cancel = msg.addButton("Cancel", QMessageBox.RejectRole)
    msg.setDefaultButton(btn_ds)
    msg.exec_()
    clicked = msg.clickedButton()
    if clicked is btn_cancel or clicked is None:
        return False, ds_scale
    if clicked is btn_ds:
        next_ds = 0.5 if ds_scale is None else float(ds_scale) * 0.5
        return True, next_ds
    return True, ds_scale


def layer_data_to_float_tensor(
    data: Any,
    downsample_by: Optional[float] = None,
    max_lazy_elems: int = 0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Materialize a napari layer's array/LazyMovieStream/Tensor into a contiguous float32 Tensor."""
    ds = float(downsample_by) if (downsample_by is not None and 0.0 < float(downsample_by) < 0.999) else None
    if getattr(data, "is_lazy", False) and hasattr(data, "extract_roi"):
        scale_sq = (ds * ds) if ds is not None else 1.0
        est_elems = float(np.prod(data.shape)) * scale_sq
        if max_lazy_elems and est_elems > float(max_lazy_elems):
            raise RuntimeError(
                "Lazy movie exceeds configured limit; use downsample_by < 1.0 or Long Movie -> Extract Stream ROI."
            )
        return data.extract_roi(downsample_by=ds, progress_cb=progress_cb)

    if isinstance(data, torch.Tensor):
        ten = data.detach().float()
    else:
        arr = np.asarray(data, dtype=np.float32)
        ten = torch.from_numpy(np.ascontiguousarray(arr))

    if ds is not None:
        ten = downsample(tensor=ten, scale=ds)
    return ten


def materialize_layer_source(
    data: Any,
    downsample_by: Optional[float] = None,
    keep_compact: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Any:
    """Materialize layer data, keeping compact native dtype (e.g. uint16) when downstream supports it."""
    ds = float(downsample_by) if (downsample_by is not None and 0.0 < float(downsample_by) < 0.999) else None
    if keep_compact and ds is None:
        if getattr(data, "is_lazy", False) and hasattr(data, "extract_roi"):
            return data.extract_roi(keep_dtype=True, progress_cb=progress_cb)
        return data
    return layer_data_to_float_tensor(data, downsample_by=ds, max_lazy_elems=0, progress_cb=progress_cb)


def _format_eta_seconds(rem_s: float) -> str:
    """Format remaining wall-clock seconds into a concise human-readable ETA badge."""
    if not np.isfinite(rem_s) or rem_s < 0.0:
        return "estimating..."
    sec = int(round(rem_s))
    if sec < 1:
        return "<1s left"
    if sec < 60:
        return f"~{sec}s left"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"~{mins}m {s:02d}s left"
    hrs, m = divmod(mins, 60)
    return f"~{hrs}h {m:02d}m left"


def get_active_layer_timing(viewer: Optional[Any] = None) -> Tuple[Optional[int], Optional[float]]:
    """Return `(n_frames, fs_hz)` for the active Image layer if available."""
    v = viewer if viewer is not None else current_viewer()
    if v is None:
        return None, None
    layer = v.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        return None, None
    data = getattr(layer, "data", None)
    if data is None or getattr(data, "ndim", 0) < 3:
        return None, None
    n_frames = int(data.shape[0])
    lmeta = getattr(layer, "metadata", None) or {}
    acq = lmeta.get("acquisition") or {}
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        try:
            dt_f = float(acq["dt_s"])
            if dt_f > 0:
                fs_hz = 1.0 / dt_f
        except (TypeError, ValueError):
            fs_hz = None
    try:
        fs_val = float(fs_hz) if fs_hz is not None and float(fs_hz) > 0 else None
    except (TypeError, ValueError):
        fs_val = None
    return n_frames, fs_val


class ProgressEmitter(QObject):
    """Qt signal bridge forwarding background worker progress updates safely onto the GUI thread."""

    stage_signal = Signal(str, int)
    total_signal = Signal(int)
    update_signal = Signal(int)
    desc_signal = Signal(str)


def _setup_progress(
    widget_obj: Any,
    description: str = "Processing...",
    nest_under: Optional[Any] = None,
    cancel_cb: Optional[Callable[[], Any]] = None,
) -> Tuple[Any, ProgressEmitter, Any]:
    """Create a thread-safe napari progress bar, Qt signal emitter, and drop-in `MockTqdm` adapter."""
    pbar: Any = None
    if cancel_cb is not None:
        try:
            from napari.utils.progress import cancelable_progress

            class _CallbackCancelProgress(cancelable_progress):
                def cancel(self) -> None:
                    super().cancel()
                    try:
                        cancel_cb()
                    except Exception:
                        pass

            pbar = _CallbackCancelProgress(total=1, desc=description, nest_under=nest_under)
        except Exception:
            pbar = None
    if pbar is None:
        try:
            pbar = progress(total=1, desc=description, nest_under=nest_under)
        except TypeError:
            pbar = progress(total=1)
    emitter = ProgressEmitter()
    state: Dict[str, Any] = {"desc": description, "total": 1, "done": 0, "t0": time.perf_counter()}

    def _apply_stage(desc: str, total_val: int) -> None:
        raw_tot = int(total_val)
        state["desc"] = str(desc)
        state["done"] = 0
        state["t0"] = time.perf_counter()
        pbar.n = 0
        if raw_tot <= 0:
            # Indeterminate pulsing mode (QProgressBar.setRange(0, 0))
            state["total"] = 0
            pbar._total = 0
            pbar.events.description(value=state["desc"])
            pbar.events.total(value=0)
            pbar.events.value(value=0)
            pbar.events.eta(value="working...")
            return
        tot = max(1, raw_tot)
        state["total"] = tot
        pbar._total = tot
        pbar.events.description(value=state["desc"])
        pbar.events.total(value=tot)
        pbar.events.value(value=0)
        pbar.events.eta(value=f"0/{tot} ({tot} left, 0%) • starting...")

    def set_total(val: int) -> None:
        _apply_stage(state["desc"], val)

    def set_desc(desc: str) -> None:
        state["desc"] = str(desc)
        pbar.events.description(value=state["desc"])

    def advance(delta: int) -> None:
        tot = state["total"]
        if tot <= 0:
            return
        done = min(tot, state["done"] + max(0, int(delta)))
        state["done"] = done
        left = max(0, tot - done)
        pct = int(round(100.0 * float(done) / float(tot)))
        elapsed = max(1e-6, time.perf_counter() - state["t0"])
        eta_str = "done" if left == 0 else (_format_eta_seconds((elapsed / done) * left) if done > 0 else "estimating...")
        pbar.n = done
        pbar.events.value(value=done)
        pbar.events.eta(value=f"{done}/{tot} ({left} left, {pct}%) • {eta_str}")

    pbar.events.description(value=description)
    pbar.events.eta(value="preparing...")

    emitter.stage_signal.connect(_apply_stage)
    emitter.total_signal.connect(set_total)
    emitter.desc_signal.connect(set_desc)
    emitter.update_signal.connect(advance)

    class MockTqdm:
        """Drop-in `tqdm` replacement routing worker loop ticks to napari's Activity Dock with user-cancel checks."""

        def __init__(
            self,
            iterable: Any = None,
            total: Optional[int] = None,
            desc: Optional[str] = None,
            **kwargs: Any,
        ) -> None:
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
            stage_desc = str(desc) if desc else state["desc"]
            emitter.stage_signal.emit(stage_desc, max(0, int(self.total)))

        def update(self, n: int = 1) -> None:
            if getattr(widget_obj, "_abort_flag", False):
                raise RuntimeError("Job cancelled by user.")
            self.n += n
            emitter.update_signal.emit(int(n))

        def __iter__(self) -> Iterator[Any]:
            if self.iterable is not None:
                for x in self.iterable:
                    yield x
                    self.update(1)

        def close(self) -> None:
            pass

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    return pbar, emitter, MockTqdm


def _add_cancel_button(widget_obj: Any, worker: Any, pbar: Any) -> None:
    """Attach a temporary `Cancel Job` button onto `widget_obj` for the lifetime of `worker`."""
    cancel_btn = PushButton(text="Cancel Job")
    cancel_btn.show()
    widget_obj.append(cancel_btn)

    def do_cancel() -> None:
        widget_obj._abort_flag = True
        cancel_btn.text = "Cancelling..."
        cancel_btn.enabled = False
        worker.quit()

    cancel_btn.changed.connect(do_cancel)

    def cleanup() -> None:
        pbar.close()
        cancel_btn.hide()
        try:
            widget_obj.remove(cancel_btn)
            cancel_btn.changed.disconnect(do_cancel)
        except Exception:
            pass

    worker.finished.connect(cleanup)


# 1. Downsample Tool
@magicgui(call_button="Downsample active image", downsample_by={"step": 0.000001})
def downsample_gui_widget(
    downsample_by: float = 1,
    is_mask: bool = False,
) -> Any:
    """Spatially downsample the active image or mask layer in XY (using nearest-neighbor sampling when `is_mask=True`)."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    downsample_gui_widget._abort_flag = False

    pbar, emitter, _ = _setup_progress(downsample_gui_widget, "Downsampling...")

    @thread_worker
    def _downsample_worker() -> Dict[str, Any]:
        try:
            emitter.total_signal.emit(1)
            if (
                getattr(raw_data, "is_lazy", False)
                and hasattr(raw_data, "extract_roi")
                and not is_mask
                and 0.0 < float(downsample_by) < 0.999
            ):
                ds = layer_data_to_float_tensor(raw_data, downsample_by=downsample_by)
            else:
                img = layer_data_to_float_tensor(raw_data)
                ds = downsample(tensor=img, scale=downsample_by, is_mask=is_mask)
            if getattr(downsample_gui_widget, "_abort_flag", False):
                raise RuntimeError("Cancelled")
            emitter.update_signal.emit(1)
            ds_np = ds.detach().cpu().numpy()
            acq_ds = dict((getattr(layer, "metadata", None) or {}).get("acquisition") or {})
            return {
                "action": "add_image",
                "name": f"{layer.name}_ds{float(downsample_by):g}",
                "data": ds_np,
                "metadata": {"acquisition": acq_ds, "source": "downsample"},
                "pipeline_step": {
                    "type": "preprocess",
                    "name": "downsample_image",
                    "kind": "stage",
                    "data_key": "processed",
                    "overwrite_key": True,
                    "params": {"downsample_by": float(downsample_by)},
                },
            }
        finally:
            if getattr(downsample_gui_widget, "_abort_flag", False):
                empty_device_cache()

    worker = _downsample_worker()
    _add_cancel_button(downsample_gui_widget, worker, pbar)
    return worker


# 2. False Color Tool
@magicgui(call_button="False-color spectrum")
def false_color_widget(
    min_slice: int = 0,
    max_slice: int = 40,
    axis: int = 0,
    colormap: str = "turbo",
) -> Any:
    """Collapse a frequency or temporal axis into an RGB false-color composite map weighted by slice intensity."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    img_ndim = int(raw_data.ndim)

    # Handle negative axis indexing properly for generic slicing
    _axis = axis if axis >= 0 else img_ndim + axis
    if not (0 <= _axis < img_ndim):
        raise ValueError(f"Invalid axis {_axis} for {img_ndim}D image")

    # Slice the requested frequency/frame sub-band along `_axis` before mapping index position to RGB hue
    slices = [slice(None)] * img_ndim
    slices[_axis] = slice(min_slice, max_slice)

    false_color_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(false_color_widget, "Generating colors...")

    @thread_worker
    def _false_color_worker() -> np.ndarray:
        import cellstream.viz as viz

        original_tqdm = getattr(viz, "tqdm", None)
        viz.tqdm = MockTqdm
        try:
            slc = raw_data[tuple(slices)]
            img = layer_data_to_float_tensor(slc)
            cc = color_by_axis(img=img, axis=axis, cmap=colormap)
            return cc.detach().cpu().numpy()
        finally:
            if original_tqdm is not None:
                viz.tqdm = original_tqdm
            if getattr(false_color_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _false_color_worker()
    _add_cancel_button(false_color_widget, worker, pbar)
    return worker


# 3. Hilbert Transform Tool
@magicgui(
    call_button="Compute Hilbert Transform",
    return_type={"choices": ["amp_phase", "real_imag", "complex"]},
)
def hilbert_transform_widget(
    normalize_histogram: bool = True,
    batch_size: str = "auto",
    return_type: str = "amp_phase",
) -> Any:
    """Compute the per-pixel complex Hilbert analytic signal to extract instantaneous wave phase and envelope."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    hilbert_transform_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(hilbert_transform_widget, "Hilbert Transform...")

    @thread_worker
    def _hilbert_worker() -> Any:
        import cellstream.hilbert as ht_module

        original_tqdm = getattr(ht_module, "tqdm", None)
        ht_module.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            bz: Union[str, int] = "auto" if str(batch_size).lower() == "auto" else int(batch_size)
            ht = hilbert_transform(
                image=img,
                normalize_histogram=normalize_histogram,
                batch_size=bz,
                return_type=return_type,
            )
            return ht
        finally:
            if original_tqdm is not None:
                ht_module.tqdm = original_tqdm
            if getattr(hilbert_transform_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _hilbert_worker()
    _add_cancel_button(hilbert_transform_widget, worker, pbar)
    return worker


# 4. FIR Filter Tool
@magicgui(
    call_button="Apply FIR Filter",
    filter_type={"choices": ["low_pass", "high_pass", "bandpass"]},
    cutoff_freq_low={"label": "Low Cutoff (Frac. Nyquist)", "step": 0.000001},
    cutoff_freq_high={"label": "High Cutoff (Frac. Nyquist)", "step": 0.000001},
)
def fir_filter_widget(
    filter_type: str = "low_pass",
    cutoff_freq_low: float = 0.05,
    cutoff_freq_high: float = 0.15,
    window_size: int = 101,
    batch_size: str = "auto",
) -> Any:
    """Apply a zero-phase windowed-sinc FIR temporal filter (bandpass, high-pass, or low-pass) to each pixel trace."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    fir_filter_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(fir_filter_widget, "Applying Filter...")

    @thread_worker
    def _filter_worker() -> np.ndarray:
        import cellstream.filters as flt_module

        original_tqdm = getattr(flt_module, "tqdm", None)
        flt_module.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            # Design symmetric zero-phase FIR impulse response so wave phase timing is not shifted
            if filter_type == "bandpass":
                ir = create_bandpass_filter(low_cutoff=cutoff_freq_low, high_cutoff=cutoff_freq_high, window_size=window_size)
            elif filter_type == "high_pass":
                ir = create_ir_filter(cutoff_freq=cutoff_freq_low, high_pass=True, window_size=window_size)
            else:
                ir = create_ir_filter(cutoff_freq=cutoff_freq_low, high_pass=False, window_size=window_size)

            bz: Union[str, int] = "auto" if str(batch_size).lower() == "auto" else int(batch_size)
            filtered = apply_fir_filter(img, ir, batch_size=bz)
            return filtered.cpu().numpy()
        finally:
            if original_tqdm is not None:
                flt_module.tqdm = original_tqdm
            if getattr(fir_filter_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _filter_worker()
    _add_cancel_button(fir_filter_widget, worker, pbar)
    return worker


@fir_filter_widget.filter_type.changed.connect
def _on_filter_type_changed(value: str) -> None:
    """Enable the upper frequency cutoff spinbox only when `bandpass` mode is selected."""
    fir_filter_widget.cutoff_freq_high.enabled = value == "bandpass"

fir_filter_widget.cutoff_freq_high.enabled = False

# 6. Image Registration Tool
@magicgui(
    call_button="Register Timeseries",
    registration_mode={
        "choices": ["WAVE_SAFE", "TRANSLATION", "RIGID_BODY", "SCALED_ROTATION", "AFFINE"],
        "tooltip": "WAVE_SAFE: GPU/CPU DoG phase correlation (best for drift & waves); StackReg modes model rotation/scaling",
    },
    reg_channel={"min": 0, "max": 16},
    temporal_block_s={
        "label": "Wave-Avg Window (s, 0=per-frame)",
        "min": 0.0,
        "max": 600.0,
        "step": 5.0,
        "tooltip": "Optional median window in seconds to average out traveling waves before shift fitting",
    },
    upsample_factor={"min": 1, "max": 50, "tooltip": "Subpixel precision (10 = 0.1 px)"},
    use_gpu={"label": "Use GPU (WAVE_SAFE)"},
    reference_mode={
        "choices": ["previous", "first", "mean"],
        "tooltip": "StackReg anchor mode",
    },
    downsample_factor={"min": 0.05, "max": 1.0, "step": 0.05},
)
def image_registration_widget(
    registration_mode: str = "WAVE_SAFE",
    reg_channel: int = 0,
    temporal_block_s: float = 0.0,
    upsample_factor: int = 10,
    use_gpu: bool = True,
    reference_mode: str = "previous",
    downsample_factor: float = 1.0,
) -> Any:
    """Register stage drift across a 2D timelapse using wave-safe DoG phase correlation or StackReg transforms."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    lmeta = dict(getattr(layer, "metadata", None) or {})
    acq = dict(lmeta.get("acquisition") or {})
    dt_val = acq.get("dt_s")
    if dt_val is None and acq.get("fs_hz"):
        dt_val = 1.0 / max(float(acq["fs_hz"]), 1e-12)
    dt_s = float(dt_val) if dt_val else 1.0

    is_wave_safe = str(registration_mode).upper() in ("WAVE_SAFE", "PHASE", "PHASE_CORR")
    try:
        src_itemsize = int(np.dtype(getattr(raw_data, "dtype", np.float32)).itemsize)
    except Exception:
        src_itemsize = 4
    n_elems = float(np.prod(raw_data.shape))
    in_bytes = n_elems * (float(src_itemsize) if is_wave_safe else 4.0)
    out_bytes = n_elems * 4.0
    proceed, _ = resolve_ram_budget_or_prompt("Image Registration", in_bytes + out_bytes + 512 * 1024**2, None)
    if not proceed:
        return None

    dev_str = str(get_compute_device(use_gpu=bool(use_gpu)))
    layer_name = str(layer.name)
    layer_scale = tuple(float(v) for v in layer.scale) if hasattr(layer, "scale") else None
    layer_translate = tuple(float(v) for v in layer.translate) if hasattr(layer, "translate") else None
    clims = tuple(float(c) for c in layer.contrast_limits) if hasattr(layer, "contrast_limits") else None

    image_registration_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(image_registration_widget, "Registering frames")

    @thread_worker
    def _registration_worker() -> Dict[str, Any]:
        from cellstream.registration import register_and_transform_image_timeseries

        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done: int, total: int) -> None:
                if getattr(image_registration_widget, "_abort_flag", False):
                    raise RuntimeError("Job cancelled by user.")
                if not read_state["init"]:
                    emitter.total_signal.emit(max(1, int(total)))
                    read_state["init"] = True
                delta = max(0, int(done) - read_state["last"])
                read_state["last"] = int(done)
                if delta > 0:
                    emitter.update_signal.emit(delta)

            img_src = materialize_layer_source(
                raw_data,
                keep_compact=is_wave_safe,
                progress_cb=_read_prog,
            )
            if getattr(image_registration_widget, "_abort_flag", False):
                raise RuntimeError("Cancelled")
            emitter.total_signal.emit(1)
            reg_kw = {
                "reg_channel": int(reg_channel),
                "downsample_factor": float(downsample_factor),
                "registration_mode": str(registration_mode),
                "reference_mode": str(reference_mode),
                "dt_s": float(dt_s),
                "temporal_block_s": float(temporal_block_s) if float(temporal_block_s) > 0 else None,
                "upsample_factor": int(upsample_factor),
                "device": dev_str,
                "return_tmats": True,
            }
            registered, tmats = register_and_transform_image_timeseries(img_src, **reg_kw)
            if getattr(image_registration_widget, "_abort_flag", False):
                raise RuntimeError("Cancelled")
            if is_wave_safe and isinstance(tmats, np.ndarray) and tmats.ndim == 2 and tmats.shape[-1] == 2:
                max_dy = float(np.max(np.abs(tmats[:, 0]))) if len(tmats) else 0.0
                max_dx = float(np.max(np.abs(tmats[:, 1]))) if len(tmats) else 0.0
                _logger.info(f"WAVE_SAFE registration complete (device={dev_str}, max |dy|={max_dy:.2f} px, max |dx|={max_dx:.2f} px)")
            emitter.update_signal.emit(1)

            reg_np = registered.detach().cpu().numpy() if isinstance(registered, torch.Tensor) else np.asarray(registered)
            acq_out = dict(acq)
            acq_out["registration_mode"] = str(registration_mode)
            out_dict = {
                "action": "add_image",
                "name": f"{layer_name}_reg",
                "data": reg_np,
                "colormap": "gray",
                "metadata": {
                    "acquisition": acq_out,
                    "source": "register_2d",
                    "registration_mode": str(registration_mode),
                },
                "pipeline_step": {
                    "type": "register",
                    "name": "register_2d",
                    "kind": "stage",
                    "data_key": "processed",
                    "overwrite_key": True,
                    "params": {
                        "reg_channel": int(reg_channel),
                        "registration_mode": str(registration_mode),
                        "upsample_factor": int(upsample_factor),
                        **(
                            {"temporal_block_s": float(temporal_block_s)}
                            if float(temporal_block_s) > 0
                            else {}
                        ),
                    },
                },
            }
            if layer_scale is not None:
                out_dict["scale"] = layer_scale
            if layer_translate is not None:
                out_dict["translate"] = layer_translate
            if clims is not None:
                out_dict["contrast_limits"] = clims
            return out_dict
        finally:
            if getattr(image_registration_widget, "_abort_flag", False):
                empty_device_cache()

    worker = _registration_worker()
    _add_cancel_button(image_registration_widget, worker, pbar)
    return worker


@image_registration_widget.registration_mode.changed.connect
def _on_registration_mode_changed(value: str) -> None:
    """Toggle wave-safe block/subpixel controls vs StackReg anchor controls."""
    is_ws = str(value).upper() in ("WAVE_SAFE", "PHASE", "PHASE_CORR")
    image_registration_widget.temporal_block_s.enabled = is_ws
    image_registration_widget.upsample_factor.enabled = is_ws
    image_registration_widget.use_gpu.enabled = is_ws
    image_registration_widget.reference_mode.enabled = not is_ws
    cur_ds = float(image_registration_widget.downsample_factor.value)
    if is_ws and abs(cur_ds - 0.25) < 1e-4:
        image_registration_widget.downsample_factor.value = 1.0
    elif (not is_ws) and abs(cur_ds - 1.0) < 1e-4:
        image_registration_widget.downsample_factor.value = 0.25


_on_registration_mode_changed(image_registration_widget.registration_mode.value)


# 7. Pixel Spectrum Profiling Tool
@magicgui(
    call_button="Profile Pixel Spectra",
    min_bin={"min": 1, "max": 4096},
    max_bin={"min": 2, "max": 8192},
    c_val={"step": 0.5, "min": 0.0, "max": 1000.0},
    filter_method={"choices": ["channel", "product", "min", "max"]},
    filter_channel={"min": 0, "max": 16},
    peak_constraint={"choices": ["exactly_one", "at_least_one"]},
)
def pixel_profile_widget(
    min_bin: int = 2,
    max_bin: int = 128,
    fft_batch_size: str = "auto",
    c_val: float = 4.5,
    filter_method: str = "channel",
    filter_channel: int = 0,
    peak_constraint: str = "exactly_one",
) -> Any:
    """Profile oscillating pixels without cell masks to build per-pixel expression and frequency tables."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    pixel_profile_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(pixel_profile_widget, "Profiling Pixels...")

    @thread_worker
    def _profile_worker() -> Any:
        import cellstream.fft.utils as fft_utils
        from cellstream.pixels.process import profile_image_pixels

        original_tqdm = getattr(fft_utils, "tqdm", None)
        fft_utils.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            device = str(get_compute_device(use_gpu=True))
            bz: Union[str, int] = "auto" if str(fft_batch_size).lower() == "auto" else int(fft_batch_size)
            df = profile_image_pixels(
                img=img,
                c_val=c_val,
                min_bin=min_bin,
                max_bin=max_bin,
                filter_method=filter_method,
                filter_channel=filter_channel,
                peak_constraint=peak_constraint,
                fft_batch_size=bz,
                device=device,
            )
            return df
        finally:
            if original_tqdm is not None:
                fft_utils.tqdm = original_tqdm
            if getattr(pixel_profile_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _profile_worker()
    _add_cancel_button(pixel_profile_widget, worker, pbar)
    return worker


# 8. Landscape Generation Tool
_default_landscape_choices = [
    "ch0_mean_adu", "ch1_mean_adu", "ch2_mean_adu",
    "ch0_freq_mhz", "ch0_z_score", "ch1_lock_in_z", "ch1_lock_in_amp",
    "ch1_pct_dFF", "seat_1_amp", "seat_2_amp",
    "E", "D", "E_amp", "D_amp", "E_norm_amp", "D_norm_amp",
    "E_z", "D_z", "E_sd", "D_sd", "F_bin",
]


@magicgui(
    call_button="Generate 2D Landscape",
    x_col={"choices": _default_landscape_choices},
    y_col={"choices": _default_landscape_choices},
    z_col={"choices": _default_landscape_choices},
    landscape_cmap={"choices": ["viridis", "turbo", "plasma", "inferno", "magma", "cividis", "coolwarm"]},
    percentile_min={"step": 0.5, "min": 0.0, "max": 49.9},
    percentile_max={"step": 0.5, "min": 50.1, "max": 100.0},
)
def landscape_generation_widget(
    x_col: str = "ch0_mean_adu",
    y_col: str = "ch1_mean_adu",
    z_col: str = "ch0_freq_mhz",
    landscape_cmap: str = "viridis",
    landscape_bins: int = 50,
    min_count: int = 10,
    percentile_min: float = 1.0,
    percentile_max: float = 99.0,
) -> Any:
    """Return parameters for binning a single-cell or pixel table into a 2D stoichiometry landscape."""
    return {
        "action": "generate_landscape",
        "x_col": x_col,
        "y_col": y_col,
        "z_col": z_col,
        "cmap": landscape_cmap,
        "bins": landscape_bins,
        "min_count": min_count,
        "percentiles": (percentile_min, percentile_max),
    }


def sync_landscape_columns_from_df(df: Any) -> None:
    """Populate `landscape_generation_widget` X/Y/Z dropdowns from a selected DataFrame."""
    try:
        num_cols = [
            str(c) for c in df.columns
            if np.issubdtype(df[c].dtype, np.number) and str(c) not in ("cell_id", "label_id", "x", "y")
        ]
        if not num_cols:
            num_cols = [str(c) for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        if not num_cols:
            return

        def _pick(preferred: Sequence[str], fallback_idx: int) -> str:
            for cand in preferred:
                if cand in num_cols:
                    return cand
            return num_cols[min(fallback_idx, len(num_cols) - 1)]

        cur_x = str(landscape_generation_widget.x_col.value)
        cur_y = str(landscape_generation_widget.y_col.value)
        cur_z = str(landscape_generation_widget.z_col.value)

        new_x = cur_x if cur_x in num_cols else _pick(["ch0_mean_adu", "D", "E", "D_mean"], 0)
        new_y = cur_y if cur_y in num_cols else _pick(["ch1_mean_adu", "E", "D", "E_mean"], 1)
        new_z = cur_z if cur_z in num_cols else _pick(["ch0_freq_mhz", "ch1_lock_in_z", "seat_1_amp", "E_amp", "F_bin"], 2)

        for ctrl, val in (
            (landscape_generation_widget.x_col, new_x),
            (landscape_generation_widget.y_col, new_y),
            (landscape_generation_widget.z_col, new_z),
        ):
            ctrl.choices = num_cols
            ctrl.value = val
    except Exception:
        pass


# 9. Hann Filter Tool
@magicgui(call_button="Apply Hann Filter")
def hann_filter_widget(
    norm_histogram: bool = False,
) -> Any:
    """Taper the start and end of a timelapse smoothly with a temporal Hann window to reduce FFT boundary leakage."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    hann_filter_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(hann_filter_widget, "Applying Hann Filter...")

    @thread_worker
    def _hann_worker() -> np.ndarray:
        import cellstream.utils as cs_utils
        from cellstream.utils import hann_image_series

        original_tqdm = getattr(cs_utils, "tqdm", None)
        cs_utils.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            res = hann_image_series(img=img, norm_histogram=norm_histogram)
            return res.detach().cpu().numpy()
        finally:
            if original_tqdm is not None:
                cs_utils.tqdm = original_tqdm
            if getattr(hann_filter_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _hann_worker()
    _add_cancel_button(hann_filter_widget, worker, pbar)
    return worker


# 10. Temporal Convolution Tool
@magicgui(call_button="Convolve Timeseries")
def temporal_convolution_widget(
    kernel_weights: str = "1.0, -1.0",
    batch_size: str = "512",
) -> Any:
    """Convolve a custom 1D numeric kernel along the time axis of every pixel (e.g. smoothing or finite difference)."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    temporal_convolution_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(temporal_convolution_widget, "Convolving Timeseries...")

    @thread_worker
    def _conv_worker() -> np.ndarray:
        import cellstream.utils as cs_utils
        from cellstream.utils import convolve_along_timeseries

        original_tqdm = getattr(cs_utils, "tqdm", None)
        cs_utils.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            try:
                weights = [float(x.strip()) for x in kernel_weights.split(",")]
            except ValueError as exc:
                raise ValueError("Kernel weights must be a comma-separated list of numbers.") from exc
            k_tensor = torch.tensor(weights, dtype=torch.float32)

            bz_val = 512 if str(batch_size).lower() == "auto" else int(batch_size)
            res = convolve_along_timeseries(
                video_tensor=img,
                kernel_weights=k_tensor,
                batch_size=bz_val,
            )
            return res.detach().cpu().numpy()
        finally:
            if original_tqdm is not None:
                cs_utils.tqdm = original_tqdm
            if getattr(temporal_convolution_widget, "_abort_flag", False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _conv_worker()
    _add_cancel_button(temporal_convolution_widget, worker, pbar)
    return worker

# 11. Phase Features Tool
@magicgui(
    call_button="Extract Phase Features",
    layout="vertical",
    smooth_sigma={"step": 0.000001},
    stream_decay={"step": 0.000001},
    stream_inject_rate={"step": 0.000001}
)
def phase_features_widget(
    smooth_sigma: float = 1.0,
    vector_spacing: int = 5,
    show_vectors: bool = False,
    show_angle_image: bool = False,
    show_magnitude_image: bool = False,
    show_wavelength_image: bool = False,
    show_defects: bool = False,
    defect_window_size: int = 5,
    show_streamlines: bool = False,
    show_phase_streamlines: bool = False,
    show_static_streamlines: bool = False,
    show_transport_highways: bool = False,
    show_forward_ftle: bool = False,
    show_backward_ftle: bool = False,
    ftle_integration_time: int = 20,
    stream_particles: int = 20000,
    stream_decay: float = 0.85,
    stream_inject_rate: float = 0.05,
    use_mask: bool = True,
    stream_mask: Labels = None,
) -> Any:
    """Compute traveling-wave phase velocity vectors, spiral topological defects, streamlines, and FTLE separatrices."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    raw_shape = tuple(raw_data.shape)
    is_4d = len(raw_shape) == 4
    is_z_first = False
    if is_4d:
        is_z_first = raw_shape[0] <= raw_shape[1]
    elif len(raw_shape) != 3:
        raise ValueError(f"Expected a 3D or 4D phase image. Got shape {raw_shape}.")

    # Resolve mask on main thread (Qt-safe) before entering worker
    mask_data = None
    if use_mask:
        mask_layer = stream_mask
        if mask_layer is None or mask_layer not in viewer.layers:
            # Fallback: auto-detect first Labels layer
            for l in viewer.layers:
                if isinstance(l, Labels):
                    mask_layer = l
                    break
        if mask_layer is not None:
            mask_data = mask_layer.data

    phase_features_widget._abort_flag = False
    pbar, emitter, MockTqdm = _setup_progress(phase_features_widget, "Extracting Phase Features...")

    @thread_worker
    def _flow_worker() -> List[Dict[str, Any]]:
        import cellstream.phase.utils as phase_utils
        from cellstream.phase.utils import generate_phase_features

        original_tqdm = getattr(phase_utils, "tqdm", None)
        phase_utils.tqdm = MockTqdm

        img = layer_data_to_float_tensor(raw_data)
        if is_4d:
            img = img[0] if is_z_first else img[:, 0]
        img = img.squeeze()
        if img.ndim != 3:
            raise ValueError(f"Expected a 3D phase image (T, Y, X). Got shape {raw_shape}.")
        
        device = str(get_compute_device(use_gpu=True))
        
        mask_tensor = None
        if mask_data is not None:
            mask_tensor = layer_data_to_float_tensor(mask_data).squeeze()
            if is_4d:
                if mask_tensor.ndim == 4:
                    mask_tensor = mask_tensor[0] if is_z_first else mask_tensor[:, 0]
        
        try:
            # Build the list of features to process based on UI checkboxes
            features_to_process = []
            
            if show_defects:
                features_to_process.append('winding_number')
            
            # These require basic velocity
            if show_angle_image or show_magnitude_image or show_vectors or show_wavelength_image:
                features_to_process.append('velocity')
            if show_wavelength_image:
                features_to_process.append('wavenumber')
                
            if show_forward_ftle:
                features_to_process.append('ftle_forward')
            if show_backward_ftle:
                features_to_process.append('ftle_backward')
                
            if show_streamlines or show_transport_highways:
                features_to_process.append('streamlines')
            if show_phase_streamlines:
                features_to_process.append('phase_streamlines')
                
            # Actually generate everything
            features = generate_phase_features(
                img,
                mask=mask_tensor if 'mask_tensor' in locals() and mask_tensor is not None else None,
                device=device,
                ftle_integration_time=ftle_integration_time,
                smooth_sigma=smooth_sigma,
                defect_window_size=defect_window_size,
                phase_features_to_process=features_to_process,
                stream_particles=stream_particles,
                stream_decay=stream_decay,
                stream_inject_rate=stream_inject_rate
            )
            
            outputs = []
            
            # Helper to restore singleton Z or C dimension for Napari if the input phase movie was 4D
            def _reshape(arr: np.ndarray) -> np.ndarray:
                if is_4d:
                    if is_z_first:
                        return np.expand_dims(arr, axis=0)
                    return np.expand_dims(arr, axis=1)
                return arr
            
            if 'winding_number' in features:
                outputs.append({
                    'action': 'add_image',
                    'data': _reshape(features['winding_number']),
                    'name': 'Winding Number (Defects)',
                    'colormap': 'bop blue',
                    'scale': layer.scale,
                    'translate': layer.translate
                })
                
            if 'velocity' in features:
                v_np = features['velocity'] # (T, 2, Y, X)
                vy_full = v_np[:, 1, :, :]
                vx_full = v_np[:, 0, :, :]
                
                if show_magnitude_image:
                    mag = np.sqrt(vx_full**2 + vy_full**2)
                    outputs.append({
                        'action': 'add_image', 'data': _reshape(mag),
                        'name': 'Velocity Magnitude', 'colormap': 'magma',
                        'scale': layer.scale, 'translate': layer.translate
                    })
                    
                if show_angle_image:
                    ang = np.arctan2(vy_full, vx_full)
                    outputs.append({
                        'action': 'add_image', 'data': _reshape(ang),
                        'name': 'Velocity Angle', 'colormap': 'hsv',
                        'scale': layer.scale, 'translate': layer.translate
                    })
                    
            if show_wavelength_image and 'wavenumber' in features:
                wavenumber = features['wavenumber']
                wavelength = 2 * np.pi / (wavenumber + 1e-8)
                wavelength = np.clip(wavelength, 0, 100)
                outputs.append({
                    'action': 'add_image', 'data': _reshape(wavelength),
                    'name': 'Spatial Wavelength', 'colormap': 'turbo',
                    'scale': layer.scale, 'translate': layer.translate
                })
                    
            if 'velocity' in features:
                if show_vectors:
                    v_np = features['velocity']
                    T_out, _, Y_out, X_out = v_np.shape
                    step = max(1, vector_spacing)
                    t_idx, y_idx, x_idx = np.meshgrid(
                        np.arange(T_out), np.arange(0, Y_out, step), np.arange(0, X_out, step), indexing='ij'
                    )
                    vx = v_np[:, 0, ::step, ::step].flatten()
                    vy = v_np[:, 1, ::step, ::step].flatten()
                    t_flat, y_flat, x_flat = t_idx.flatten(), y_idx.flatten(), x_idx.flatten()
                    dt = np.zeros_like(vx)
                    
                    if is_4d:
                        z_flat = np.zeros_like(t_flat)
                        if is_z_first:
                            starts = np.stack([z_flat, t_flat, y_flat, x_flat], axis=1)
                            directions = np.stack([dt, dt, vy, vx], axis=1)
                        else:
                            starts = np.stack([t_flat, z_flat, y_flat, x_flat], axis=1)
                            directions = np.stack([dt, dt, vy, vx], axis=1)
                    else:
                        starts = np.stack([t_flat, y_flat, x_flat], axis=1)
                        directions = np.stack([dt, vy, vx], axis=1)
                        
                    napari_vectors = np.stack([starts, directions], axis=1)
                    angles = np.arctan2(vy, vx)
                    outputs.append({
                        'action': 'add_vectors', 'data': napari_vectors, 
                        'name': 'Velocity Vectors', 'features': {'angle': angles},
                        'edge_color': 'angle', 'edge_colormap': 'hsv',
                        'scale': layer.scale, 'translate': layer.translate
                    })
                    
            if 'ftle_forward' in features:
                outputs.append({
                    'action': 'add_image', 'data': _reshape(features['ftle_forward']),
                    'name': 'Forward FTLE (Repelling)', 'colormap': 'inferno',
                    'scale': layer.scale, 'translate': layer.translate
                })
                
            if 'ftle_backward' in features:
                outputs.append({
                    'action': 'add_image', 'data': _reshape(features['ftle_backward']),
                    'name': 'Backward FTLE (Attracting)', 'colormap': 'inferno',
                    'scale': layer.scale, 'translate': layer.translate
                })
                
            if 'streamlines' in features:
                if show_streamlines:
                    outputs.append({
                        'action': 'add_image', 'data': _reshape(features['streamlines']),
                        'name': 'Dynamic Streamlines', 'colormap': 'inferno',
                        'scale': layer.scale, 'translate': layer.translate
                    })
                if show_transport_highways:
                    highways = features['streamlines'].mean(axis=0)
                    outputs.append({
                        'action': 'add_image', 'data': highways,
                        'name': 'Transport Highways (LCS)', 'colormap': 'magma',
                        'scale': layer.scale[-2:], 'translate': layer.translate[-2:]
                    })
                    
            if 'phase_streamlines' in features:
                rgb_np = np.moveaxis(features['phase_streamlines'], 1, -1)
                outputs.append({
                    'action': 'add_image', 'data': _reshape(rgb_np),
                    'name': 'Phase-Colored Flow', 'rgb': True,
                    'scale': layer.scale, 'translate': layer.translate
                })
                
            if show_static_streamlines and 'velocity' in features:
                from cellstream.phase.analytic import generate_instantaneous_streamlines
                static_img = generate_instantaneous_streamlines(
                    torch.from_numpy(features['velocity']).to(device),
                    num_particles=stream_particles, steps=50, device=device, mask=mask_tensor if 'mask_tensor' in locals() else None
                )
                outputs.append({
                    'action': 'add_image', 'data': _reshape(static_img.cpu().numpy()),
                    'name': 'Static Streamlines', 'colormap': 'inferno',
                    'scale': layer.scale, 'translate': layer.translate
                })
                
            return outputs
            
        finally:
            if original_tqdm is not None:
                phase_utils.tqdm = original_tqdm
            if getattr(phase_features_widget, '_abort_flag', False) and torch.cuda.is_available():
                torch.cuda.empty_cache()

    worker = _flow_worker()
    _add_cancel_button(phase_features_widget, worker, pbar)
    return worker


def _parse_auto_float(val: str, default: str = "auto") -> Union[str, float]:
    """Return `'auto'` when `val` is `'auto'` or empty, otherwise parse as `float`."""
    s = str(val).strip().lower()
    if not s or s == "auto":
        return default
    return float(s)


def _parse_auto_int(val: str, default: str = "auto") -> Union[str, int]:
    """Return `'auto'` when `val` is `'auto'` or empty, otherwise parse as rounded `int`."""
    s = str(val).strip().lower()
    if not s or s == "auto":
        return default
    return int(round(float(s)))


# 12. 2D FM-Barcode Auto-Segmentation & Single-Cell Extraction Tool
@magicgui(
    call_button="Auto-Segment FM Barcodes",
    carrier_channel={
        "min": 0,
        "max": 16,
        "tooltip": "Oscillatory carrier channel index (e.g., MinD) used to compute FM barcodes",
    },
    min_freq_mhz={
        "min": 0.0,
        "max": 5000.0,
        "step": 1.0,
        "tooltip": "Lower frequency bound in mHz (0 = auto; synced via 'Sync Band -> Transforms')",
    },
    max_freq_mhz={
        "min": 0.0,
        "max": 5000.0,
        "step": 1.0,
        "tooltip": "Upper frequency bound in mHz (0 = auto up to Nyquist; synced via 'Sync Band -> Transforms')",
    },
    z_thresh={
        "tooltip": "Spectral SNR gate ('auto' uses Rayleigh CFAR, or enter a number like 4.5)",
    },
    freq_cliff_mhz={
        "tooltip": "Intercellular frequency cliff in mHz ('auto' scales with dt & T, or enter e.g. 2.0)",
    },
    min_area_px={
        "tooltip": "Minimum segmented cell area in px ('auto' adapts to object scale, or enter e.g. 20)",
    },
    min_object_radius_px={
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "tooltip": "Optional minimum inscribed radius in px (>0 suppresses thin neurites/speckles, e.g. 3.0)",
    },
    fill_holes={
        "tooltip": "Fill enclosed non-oscillating hollow nuclei inside segmented cells",
    },
    time_resolved={
        "label": "Time-Resolved Masks (T, Y, X)",
        "tooltip": "Run sliding-window FM segmentation across time and overlay masks directly on the active movie",
    },
    window_frames={
        "label": "Window (frames, 0=auto)",
        "min": 0,
        "max": 10000,
        "step": 10,
        "tooltip": "Sliding spectral window length in frames (0 = auto ~T/4, min 24)",
    },
    step_frames={
        "label": "Step (frames, 0=auto)",
        "min": 0,
        "max": 10000,
        "step": 5,
        "tooltip": "Hop size between consecutive windows in frames (0 = auto window/2)",
    },
    track_lap={
        "label": "Track FM Barcodes (LAP)",
        "tooltip": "Link per-window FM masks across time via Hungarian LAP (mask IoU + displacement + EMA Δf)",
    },
    max_disp_px={
        "label": "LAP Max Disp (px)",
        "min": 1.0,
        "max": 500.0,
        "step": 1.0,
        "tooltip": "Maximum centroid displacement in pixels between adjacent windows",
    },
    max_df_mhz={
        "label": "LAP Max Δf (mHz)",
        "min": 0.2,
        "max": 50.0,
        "step": 0.5,
        "tooltip": "Maximum carrier frequency jump in mHz allowed when linking a cell across windows",
    },
    max_gap_windows={
        "label": "LAP Max Gap (win)",
        "min": 0,
        "max": 20,
        "step": 1,
        "tooltip": "Maximum number of consecutive missing windows bridged by gap closing",
    },
    min_track_windows={
        "label": "LAP Min Windows",
        "min": 1,
        "max": 200,
        "step": 1,
        "tooltip": "Discard transient tracks appearing in fewer than this many windows",
    },
    coalesce_nodal_splits={
        "label": "Coalesce Nodal Splits",
        "tooltip": "Merge adjacent same-frequency fragments transiently split across a standing-wave nodal waist",
    },
    extract_cell_stats={
        "tooltip": "Compute per-cell (or per-track) summary table in Results History",
    },
)
def fm_segment_2d_widget(
    carrier_channel: int = 0,
    min_freq_mhz: float = 0.0,
    max_freq_mhz: float = 0.0,
    z_thresh: str = "auto",
    freq_cliff_mhz: str = "auto",
    min_area_px: str = "auto",
    min_object_radius_px: float = 0.0,
    fill_holes: bool = True,
    time_resolved: bool = False,
    window_frames: int = 0,
    step_frames: int = 0,
    track_lap: bool = True,
    max_disp_px: float = 25.0,
    max_df_mhz: float = 3.5,
    max_gap_windows: int = 2,
    min_track_windows: int = 2,
    coalesce_nodal_splits: bool = True,
    extract_cell_stats: bool = True,
    use_gpu: bool = True,
) -> Any:
    """Automatically segment oscillating cells in 2D (static or time-resolved with optional LAP tracking) from FM barcodes."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    src_ndim = int(getattr(raw_data, "ndim", np.ndim(raw_data)))
    layer_name = str(layer.name)
    layer_meta = dict(getattr(layer, "metadata", None) or {})
    acq = dict(layer_meta.get("acquisition") or {})
    dt_s = float(acq.get("dt_s") or 1.0)
    vx = acq.get("voxel_um") if isinstance(acq.get("voxel_um"), dict) else {}
    px_um = float(vx["x"]) if vx.get("x") else None
    full_scale = tuple(float(v) for v in layer.scale) if getattr(layer, "scale", None) is not None else None
    full_translate = tuple(float(v) for v in layer.translate) if getattr(layer, "translate", None) is not None else None
    scale_2d = tuple(float(v) for v in layer.scale[-2:]) if full_scale is not None else None
    translate_2d = tuple(float(v) for v in layer.translate[-2:]) if full_translate is not None else None

    fm_segment_2d_widget._abort_flag = False
    mode_lbl = (
        "Segmenting & Tracking FM Timeseries..."
        if (time_resolved and track_lap)
        else ("Segmenting FM Timeseries..." if time_resolved else "Auto-Segmenting FM Barcodes...")
    )
    pbar, emitter, MockTqdm = _setup_progress(fm_segment_2d_widget, mode_lbl)

    def _render_fm_rgb_frame(
        f_arr: np.ndarray,
        z_arr: np.ndarray,
        z_thr_val: float,
        vmin_val: float,
        vmax_val: float,
        z_hi_val: float,
    ) -> np.ndarray:
        """Paint physical oscillation frequency into `turbo` RGB hue modulated by spectral Z-score brightness."""
        import matplotlib.pyplot as plt

        z_lo_val = max(1.0, z_thr_val - 1.5)
        f_norm = np.clip((f_arr - vmin_val) / max(vmax_val - vmin_val, 1e-6), 0.0, 1.0)
        alpha = np.clip((z_arr - z_lo_val) / max(z_hi_val - z_lo_val, 1e-6), 0.0, 1.0)[..., None]
        return np.clip(plt.cm.turbo(f_norm)[..., :3] * alpha * 255.0, 0, 255).astype(np.uint8)

    @thread_worker
    def _fm_seg_worker() -> Dict[str, Any]:
        import pandas as pd
        import cellstream.spectral as cs_spec
        from cellstream.compartments import (
            segment_fm_barcodes,
            segment_fm_barcodes_timeseries,
            track_fm_barcodes,
        )
        from cellstream.utils import normalize_dims

        orig_tqdm = getattr(cs_spec, "tqdm", None)
        cs_spec.tqdm = MockTqdm
        try:
            img = layer_data_to_float_tensor(raw_data)
            img4 = normalize_dims(img, 1, z_policy="max")
            T_len, C_len, H, W = img4.shape
            car_ch = min(max(0, int(carrier_channel)), C_len - 1)
            dev_str = str(get_compute_device(use_gpu=bool(use_gpu)))

            f_lo = float(min_freq_mhz) if float(min_freq_mhz) > 0.0 else None
            f_hi = float(max_freq_mhz) if float(max_freq_mhz) > 0.0 else None
            z_arg = _parse_auto_float(z_thresh, "auto")
            cliff_arg = _parse_auto_float(freq_cliff_mhz, "auto")
            area_arg = _parse_auto_int(min_area_px, "auto")

            # --- Branch A: Time-Resolved FM Masks (+ Optional LAP Tracker) ---
            if bool(time_resolved):
                w_f_arg = int(window_frames) if int(window_frames) > 0 else None
                s_f_arg = int(step_frames) if int(step_frames) > 0 else None
                win_masks, win_info = segment_fm_barcodes_timeseries(
                    img4,
                    window_frames=w_f_arg,
                    step_frames=s_f_arg,
                    carrier_channel=car_ch,
                    dt_s=dt_s,
                    min_freq_mhz=f_lo,
                    max_freq_mhz=f_hi,
                    pixel_um=px_um,
                    z_thresh=z_arg,
                    freq_cliff_mhz=cliff_arg,
                    min_area_px=area_arg,
                    min_object_radius_px=float(min_object_radius_px),
                    fill_holes=bool(fill_holes),
                    device=dev_str,
                    return_maps=True,
                )
                n_win = int(win_masks.shape[0])
                bounds = list(win_info.get("window_bounds") or [])
                f_maps = np.asarray(win_info["freq_maps"], dtype=np.float32)  # (N_win, H, W)
                z_maps = np.asarray(win_info["z_maps"], dtype=np.float32)
                a_maps = np.asarray(win_info["amp_maps"], dtype=np.float32)

                if len(bounds) == n_win and n_win > 0:
                    mids = np.array([0.5 * (float(a) + float(b) - 1.0) for a, b in bounds], dtype=np.float64)
                else:
                    mids = np.linspace(0.0, float(max(T_len - 1, 0)), max(n_win, 1), dtype=np.float64)
                nearest_win = np.argmin(np.abs(np.arange(T_len, dtype=np.float64)[:, None] - mids[None, :]), axis=1)

                tracks_df = None
                tracks_napari = None
                if bool(track_lap):
                    tracked_win, tracks_df = track_fm_barcodes(
                        win_masks,
                        win_info,
                        pixel_um=px_um,
                        max_disp_px=float(max_disp_px),
                        max_df_mhz=float(max_df_mhz),
                        max_gap_windows=int(max_gap_windows),
                        min_track_windows=int(min_track_windows),
                        coalesce_nodal_splits=bool(coalesce_nodal_splits),
                    )
                    tracked_win_np = tracked_win.detach().cpu().numpy().astype(np.int32, copy=False)
                    masks_tyx = tracked_win_np[nearest_win]
                    n_obj = int(len(tracks_df)) if tracks_df is not None else int(masks_tyx.max())

                    # Build per-window centroid coordinates for an optional napari Tracks overlay
                    trk_rows = []
                    for wi in range(n_win):
                        lbl_w = tracked_win_np[wi]
                        t_mid_f = float(mids[wi])
                        for tid in [int(x) for x in np.unique(lbl_w) if int(x) > 0]:
                            ys, xs = np.where(lbl_w == tid)
                            if len(ys) > 0:
                                if src_ndim == 4:
                                    trk_rows.append([tid, t_mid_f, 0.0, float(ys.mean()), float(xs.mean())])
                                else:
                                    trk_rows.append([tid, t_mid_f, float(ys.mean()), float(xs.mean())])
                    if trk_rows:
                        trk_arr = np.asarray(trk_rows, dtype=np.float32)
                        # Sort by (track_id, t) as required by napari.Viewer.add_tracks
                        order_t = np.lexsort((trk_arr[:, 1], trk_arr[:, 0]))
                        tracks_napari = trk_arr[order_t]
                else:
                    win_masks_np = win_masks.detach().cpu().numpy().astype(np.int32, copy=False)
                    masks_tyx = win_masks_np[nearest_win]
                    tracked_win_np = win_masks_np
                    n_obj = int(masks_tyx.max())

                # Render per-window RGB FM barcode frames and expand to T if under ~250 MB RAM
                z_thr_eff = float(z_arg) if not isinstance(z_arg, str) else 3.5
                active_all = np.isfinite(f_maps) & np.isfinite(z_maps) & (z_maps >= z_thr_eff)
                if np.any(active_all):
                    vmin = float(np.percentile(f_maps[active_all], 5.0))
                    vmax = float(np.percentile(f_maps[active_all], 95.0))
                    if vmax <= vmin + 1.0:
                        vmin = float(f_lo or 5.0)
                        vmax = float(f_hi or max(vmin + 10.0, 65.0))
                    z_hi = max(z_thr_eff + 2.0, float(np.percentile(z_maps[active_all], 95.0)))
                else:
                    vmin = float(f_lo or 5.0)
                    vmax = float(f_hi or 65.0)
                    z_hi = z_thr_eff + 3.0

                win_rgb = np.stack(
                    [_render_fm_rgb_frame(f_maps[wi], z_maps[wi], z_thr_eff, vmin, vmax, z_hi) for wi in range(n_win)],
                    axis=0,
                )
                rgb_bytes_est = int(T_len) * int(H) * int(W) * 3
                if rgb_bytes_est <= 250_000_000:
                    fm_rgb_out = win_rgb[nearest_win]  # (T, H, W, 3)
                    rgb_is_timeseries = True
                else:
                    fm_rgb_out = win_rgb[n_win // 2]  # (H, W, 3) fallback for giant movies
                    rgb_is_timeseries = False

                # Compact mask dtype for napari display
                mask_dtype = np.uint16 if int(masks_tyx.max()) < 65535 else np.int32
                masks_tyx_compact = masks_tyx.astype(mask_dtype, copy=False)

                # Align axes with active napari layer:
                # 4D (T, C, Y, X) movie -> (T, 1, Y, X) labels so T aligns with axis 0 and broadcasts across C
                if src_ndim == 4:
                    masks_display = masks_tyx_compact[:, np.newaxis, :, :]
                    fm_rgb_display = fm_rgb_out[:, np.newaxis, :, :, :] if rgb_is_timeseries else fm_rgb_out
                    ts_scale = (
                        (full_scale[0], 1.0, full_scale[-2], full_scale[-1])
                        if (full_scale is not None and len(full_scale) >= 4)
                        else None
                    )
                    ts_translate = (
                        (full_translate[0], 0.0, full_translate[-2], full_translate[-1])
                        if (full_translate is not None and len(full_translate) >= 4)
                        else None
                    )
                else:
                    masks_display = masks_tyx_compact
                    fm_rgb_display = fm_rgb_out
                    ts_scale = (
                        (full_scale[0], full_scale[-2], full_scale[-1])
                        if (full_scale is not None and len(full_scale) >= 3)
                        else None
                    )
                    ts_translate = (
                        (full_translate[0], full_translate[-2], full_translate[-1])
                        if (full_translate is not None and len(full_translate) >= 3)
                        else None
                    )

                info = {
                    "time_resolved": True,
                    "tracked": bool(track_lap),
                    "n_windows": n_win,
                    "n_frames": int(T_len),
                    "n_objects": n_obj,
                    "z_thresh": z_arg,
                    "freq_cliff_mhz": cliff_arg,
                    "min_freq_mhz": f_lo,
                    "max_freq_mhz": f_hi,
                    "dt_s": dt_s,
                    "window_bounds": bounds,
                    "window_times_s": list(win_info.get("window_times_s") or []),
                }
                attrs = {
                    "job_type": "fm_segment",
                    "acquisition": acq,
                    "carrier_channel": car_ch,
                    "min_freq_mhz": f_lo,
                    "max_freq_mhz": f_hi,
                    "z_thresh": z_arg,
                    "freq_cliff_mhz": cliff_arg,
                    "min_area_px": area_arg,
                    "min_object_radius_px": float(min_object_radius_px),
                    "fill_holes": bool(fill_holes),
                    "time_resolved": True,
                    "window_frames": w_f_arg,
                    "step_frames": s_f_arg,
                    "track_lap": bool(track_lap),
                    "max_disp_px": float(max_disp_px),
                    "max_df_mhz": float(max_df_mhz),
                    "max_gap_windows": int(max_gap_windows),
                    "min_track_windows": int(min_track_windows),
                    "coalesce_nodal_splits": bool(coalesce_nodal_splits),
                    "use_gpu": bool(use_gpu),
                    "resolved_info": info,
                }
                result_dict = {
                    "masks": masks_tyx_compact,
                    "window_masks": tracked_win_np,
                    "freq_maps": f_maps,
                    "z_maps": z_maps,
                    "amp_maps": a_maps,
                    "_attrs": attrs,
                }
                if extract_cell_stats and tracks_df is not None:
                    result_dict["tracks_df"] = tracks_df

                return {
                    "action": "add_fm_segment_result",
                    "layer_name": layer_name,
                    "time_resolved": True,
                    "tracked": bool(track_lap),
                    "masks": masks_display,
                    "fm_rgb": fm_rgb_display,
                    "rgb_is_timeseries": rgb_is_timeseries,
                    "tracks_napari": tracks_napari,
                    "cells_df": tracks_df,
                    "info": info,
                    "acq_meta": acq,
                    "scale": ts_scale,
                    "translate": ts_translate,
                    "scale_2d": scale_2d,
                    "translate_2d": translate_2d,
                    "result_dict": result_dict,
                }

            # --- Branch B: Classic Static 2D FM-Barcode Segmentation ---
            masks, feat = segment_fm_barcodes(
                img4,
                carrier_channel=car_ch,
                dt_s=dt_s,
                min_freq_mhz=f_lo,
                max_freq_mhz=f_hi,
                pixel_um=px_um,
                z_thresh=z_arg,
                freq_cliff_mhz=cliff_arg,
                min_area_px=area_arg,
                min_object_radius_px=float(min_object_radius_px),
                fill_holes=bool(fill_holes),
                acquisition_metadata=acq,
                device=dev_str,
                return_features=True,
            )

            f_map = np.asarray(feat["freq_mhz"], dtype=np.float32)
            z_map = np.asarray(feat["z_score"], dtype=np.float32)
            a_map = np.asarray(feat["amp_phys"], dtype=np.float32)
            info = dict(feat.get("info") or {})
            z_thr_eff = float(info.get("z_thresh") or 4.5)

            active_px = np.isfinite(f_map) & np.isfinite(z_map) & (z_map >= z_thr_eff)
            if np.any(active_px):
                vmin = float(np.percentile(f_map[active_px], 5.0))
                vmax = float(np.percentile(f_map[active_px], 95.0))
                if vmax <= vmin + 1.0:
                    vmin = float(info.get("min_freq_mhz") or 5.0)
                    vmax = float(info.get("max_freq_mhz") or max(vmin + 10.0, 65.0))
                z_hi = max(z_thr_eff + 2.0, float(np.percentile(z_map[active_px], 95.0)))
            else:
                vmin = float(info.get("min_freq_mhz") or 5.0)
                vmax = float(info.get("max_freq_mhz") or 65.0)
                z_hi = z_thr_eff + 3.0
            fm_rgb = _render_fm_rgb_frame(f_map, z_map, z_thr_eff, vmin, vmax, z_hi)

            cells_df = None
            if extract_cell_stats:
                mean_c = img4.float().mean(dim=0).detach().cpu().numpy()  # (C, H, W)
                dphi_all = None
                if C_len > 1 and int(masks.max()) > 0:
                    voc_all = cs_spec.generate_vocoder_features(
                        img4,
                        dt_s=dt_s,
                        min_freq_mhz=float(info.get("min_freq_mhz") or 5.0),
                        max_freq_mhz=float(info.get("max_freq_mhz") or (0.48 * 1000.0 / dt_s)),
                        carrier_channel=car_ch,
                        device=dev_str,
                    )
                    dphi_all = voc_all["dphi_deg"].detach().cpu().numpy()

                rows = []
                for cid in sorted(int(x) for x in np.unique(masks) if int(x) > 0):
                    m = masks == cid
                    ys, xs = np.where(m)
                    osc_m = m & (z_map >= z_thr_eff) & np.isfinite(f_map)
                    if not np.any(osc_m):
                        osc_m = m & np.isfinite(f_map)
                    row = {
                        "cell_id": cid,
                        "area_px": int(m.sum()),
                        "centroid_y": float(ys.mean()),
                        "centroid_x": float(xs.mean()),
                        "freq_mhz_mean": float(np.nanmedian(f_map[osc_m])) if np.any(osc_m) else np.nan,
                        "z_score_mean": float(np.nanmedian(z_map[m])),
                        "amp_phys_mean": float(np.nanmedian(a_map[osc_m])) if np.any(osc_m) else np.nan,
                    }
                    for ci in range(C_len):
                        row[f"ch{ci}_mean"] = float(np.nanmean(mean_c[ci][m]))
                        if dphi_all is not None and ci != car_ch:
                            row[f"ch{ci}_dphi_deg"] = float(np.nanmedian(dphi_all[ci][osc_m])) if np.any(osc_m) else np.nan
                    rows.append(row)
                cells_df = pd.DataFrame(rows)

            attrs = {
                "job_type": "fm_segment",
                "acquisition": acq,
                "carrier_channel": car_ch,
                "min_freq_mhz": info.get("min_freq_mhz"),
                "max_freq_mhz": info.get("max_freq_mhz"),
                "z_thresh": z_arg,
                "freq_cliff_mhz": cliff_arg,
                "min_area_px": area_arg,
                "min_object_radius_px": float(min_object_radius_px),
                "fill_holes": bool(fill_holes),
                "time_resolved": False,
                "use_gpu": bool(use_gpu),
                "resolved_info": info,
            }
            result_dict = {
                "masks": masks,
                "freq_mhz": f_map,
                "z_score": z_map,
                "amp_phys": a_map,
                "_attrs": attrs,
            }
            if cells_df is not None:
                result_dict["cells_df"] = cells_df

            return {
                "action": "add_fm_segment_result",
                "layer_name": layer_name,
                "time_resolved": False,
                "tracked": False,
                "masks": masks,
                "fm_rgb": fm_rgb,
                "rgb_is_timeseries": False,
                "freq_mhz": f_map,
                "z_score": z_map,
                "cells_df": cells_df,
                "info": info,
                "acq_meta": acq,
                "scale": scale_2d,
                "translate": translate_2d,
                "result_dict": result_dict,
            }
        finally:
            if orig_tqdm is not None:
                cs_spec.tqdm = orig_tqdm
            if getattr(fm_segment_2d_widget, "_abort_flag", False):
                empty_device_cache()

    worker = _fm_seg_worker()
    _add_cancel_button(fm_segment_2d_widget, worker, pbar)
    return worker


def _sync_fm_segment_2d_ui(*_: Any) -> None:
    """Show sliding-window controls when Time-Resolved is checked, and LAP controls when Tracking is checked."""
    show_ts = bool(fm_segment_2d_widget.time_resolved.value)
    show_lap = show_ts and bool(fm_segment_2d_widget.track_lap.value)
    for name in ("window_frames", "step_frames", "track_lap"):
        sub = getattr(fm_segment_2d_widget, name, None)
        if sub is not None:
            sub.visible = show_ts
            sub.enabled = show_ts
    for name in ("max_disp_px", "max_df_mhz", "max_gap_windows", "min_track_windows", "coalesce_nodal_splits"):
        sub = getattr(fm_segment_2d_widget, name, None)
        if sub is not None:
            sub.visible = show_lap
            sub.enabled = show_lap


fm_segment_2d_widget.time_resolved.changed.connect(_sync_fm_segment_2d_ui)
fm_segment_2d_widget.track_lap.changed.connect(_sync_fm_segment_2d_ui)
_sync_fm_segment_2d_ui()

# 12. Sub-frame Inter-Channel Lag Alignment Tool
@magicgui(
    call_button="Lag-Align Channels (Fourier)",
    channel_delays_s={
        "label": "channel delays (s)",
    },
    align_to_channel={
        "label": "reference channel",
        "min": 0,
        "max": 16,
    },
)
def lag_align_channels_widget(
    channel_delays_s: str = "auto",
    align_to_channel: int = 0,
) -> Any:
    """Shift multi-channel frames in Fourier space to remove sub-frame sequential exposure / turret delays."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    raw_data = layer.data
    layer_name = str(layer.name)
    layer_meta = dict(getattr(layer, "metadata", None) or {})
    acq = dict(layer_meta.get("acquisition") or {})
    dt_s = float(acq.get("dt_s") or 1.0)
    layer_scale = tuple(float(v) for v in layer.scale) if getattr(layer, "scale", None) is not None else None
    layer_translate = tuple(float(v) for v in layer.translate) if getattr(layer, "translate", None) is not None else None
    clims = tuple(float(v) for v in layer.contrast_limits) if getattr(layer, "contrast_limits", None) is not None else None

    raw_str = str(channel_delays_s or "").strip()
    is_auto = raw_str.lower() in ("", "auto")
    if is_auto:
        delays = [float(x) for x in (acq.get("channel_delays_s") or [])]
        ref_chk = min(max(0, int(align_to_channel)), max(0, len(delays) - 1)) if delays else 0
        if not delays or not any(abs(d - delays[ref_chk]) > 1e-6 for d in delays):
            if layer_meta.get("source") == "lag_align":
                raise ValueError("Active layer is already lag-aligned (channel_delays_s are all 0.0 s).")
            raise ValueError(
                "No non-zero channel_delays_s found in layer metadata (channels appear simultaneous or file lacks timing headers). "
                "Enter comma-separated channel delays in seconds (e.g. '0.0, 0.066, 0.157') to apply manual lag alignment."
            )
    else:
        delays = [float(tok.strip()) for tok in raw_str.strip("[]() ").split(",") if tok.strip()]
        if not delays:
            raise ValueError("Specify 'auto' or comma-separated channel delays in seconds (e.g. '0.0, 0.066, 0.157').")

    lag_align_channels_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(lag_align_channels_widget, "Lag-aligning channels...")

    @thread_worker
    def _lag_worker() -> Dict[str, Any]:
        from cellstream.spectral import shift_channel_lag_fourier

        try:
            emitter.total_signal.emit(1)
            img_t = layer_data_to_float_tensor(raw_data)
            C = int(img_t.shape[2] if img_t.dim() == 5 else (img_t.shape[1] if img_t.dim() == 4 else 1))
            ref_ch = min(max(0, int(align_to_channel)), max(0, C - 1))
            eff_delays = list(delays[:C]) if len(delays) >= C else (list(delays) + [0.0] * (C - len(delays)))
            # Apply fractional-frame linear phase ramp in temporal Fourier space so all channels align onto `ref_ch`
            aligned = shift_channel_lag_fourier(
                img_t,
                dt_s=dt_s,
                channel_delays_s=eff_delays,
                align_to_channel=ref_ch,
            )
            aligned_np = aligned.detach().cpu().numpy().astype(np.float32, copy=False)
            emitter.update_signal.emit(1)

            acq_out = dict(acq)
            acq_out["channel_delays_s"] = [0.0] * C
            step_params = {"align_to_channel": int(ref_ch)}
            if not is_auto:
                step_params["channel_delays_s"] = [float(d) for d in eff_delays]
            out = {
                "action": "add_image",
                "name": f"{layer_name}_lag_aligned",
                "data": aligned_np,
                "colormap": "gray",
                "metadata": {
                    "acquisition": acq_out,
                    "source": "lag_align",
                    "compensated_delays_s": eff_delays,
                    "delays_source": "auto_metadata" if is_auto else "manual",
                },
                "pipeline_step": {
                    "type": "lag_align",
                    "name": "lag_align_channels",
                    "kind": "stage",
                    "data_key": "processed",
                    "overwrite_key": True,
                    "params": step_params,
                },
            }
            if layer_scale is not None:
                out["scale"] = layer_scale
            if layer_translate is not None:
                out["translate"] = layer_translate
            if clims is not None:
                out["contrast_limits"] = clims
            return out
        finally:
            if getattr(lag_align_channels_widget, "_abort_flag", False):
                empty_device_cache()

    worker = _lag_worker()
    _add_cancel_button(lag_align_channels_widget, worker, pbar)
    return worker


from ._tooltips import IMAGE_TOOL_TOOLTIPS, apply_module_tooltips

apply_module_tooltips(
    {
        "downsample_gui_widget": downsample_gui_widget,
        "lag_align_channels_widget": lag_align_channels_widget,
        "false_color_widget": false_color_widget,
        "fm_segment_2d_widget": fm_segment_2d_widget,
        "hilbert_transform_widget": hilbert_transform_widget,
        "fir_filter_widget": fir_filter_widget,
        "image_registration_widget": image_registration_widget,
        "pixel_profile_widget": pixel_profile_widget,
        "landscape_generation_widget": landscape_generation_widget,
        "hann_filter_widget": hann_filter_widget,
        "temporal_convolution_widget": temporal_convolution_widget,
        "phase_features_widget": phase_features_widget,
    },
    IMAGE_TOOL_TOOLTIPS,
)
