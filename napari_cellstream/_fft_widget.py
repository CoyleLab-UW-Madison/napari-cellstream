"""
napari_cellstream._fft_widget

Non-blocking `@magicgui` + `@thread_worker` Fast Fourier Transform (FFT) panel.
Supports both full-spectrum `(F, C, Y, X)` feature stacks and carrier-locked 2D
peak/vocoder/lock-in extraction (including sub-bin 2-subwindow Hann Phase Vocoder,
CFAR Z-scores, exposure-midpoint channel delay compensation, and Cartesian
`(lock_in_x, lock_in_y)` phasors for Spatial Lock-In and `2 x 2` Dual-Phase Unmixing).
"""

from typing import Any, Dict, Optional

from magicgui import magicgui
from magicgui.widgets import PushButton
from napari import current_viewer
from napari.layers import Image
from napari.qt.threading import thread_worker
import numpy as np
import torch

from cellstream.fft import generate_fft_features, query_fft_features
from cellstream.metadata import AcquisitionMetadata, freq_mhz_to_fft_bins


_LOCK_IN_MODE_TIP = (
    "Phase projection used to convert Cartesian lock-in phasors (X, Y) into `lock_in`:\n"
    "• dual_phase (default): Lag-invariant coupling amplitude R = sqrt(X² + Y²) across all 0°–360° phase lags. Best when biological delay is unknown.\n"
    "• in_phase: Signed +X = A·cos(Δφ) projection. Peaks when the reporter rises synchronously with the carrier (0° front seat).\n"
    "• anti_phase: Signed −X = −A·cos(Δφ) projection. Peaks when the reporter is depleted where the carrier peaks (180° inverse).\n"
    "• custom_angle: Signed projection onto a custom carrier-relative seat angle (e.g. −34° for the trailing MinE back seat)."
)


@magicgui(
    call_button="Generate FFT Features",
    use_mhz_band={
        "label": "use frequency (mHz)",
        "tooltip": (
            "Choose whether frequency bounds are entered in physical millihertz (mHz) or raw FFT bin indices.\n"
            "Default: synced automatically when clicking `Sync Band -> Transforms`.\n"
            "Turn off only if you want exact integer FFT bin cutoffs independent of dt (s)."
        ),
    },
    min_freq_mhz={
        "step": 1.0,
        "min": 0.0,
        "max": 5000.0,
        "tooltip": (
            "Lower frequency bound (mHz) for carrier peak search / Vocoder / Lock-In (excludes slow drift & DC).\n"
            "Default: 8.0 mHz (synced by `Sync Band -> Transforms`).\n"
            "Lower for ultra-slow oscillators; raise to exclude photobleaching or slow focal drift."
        ),
    },
    max_freq_mhz={
        "step": 1.0,
        "min": 0.0,
        "max": 5000.0,
        "tooltip": (
            "Upper frequency cutoff (mHz) retained in the FFT stack and searched for carrier peaks.\n"
            "Default: synced from active layer Nyquist or `Sync Band -> Transforms`.\n"
            "Trim above your fastest expected wave harmonic to shrink RAM and output size."
        ),
    },
    min_bin={
        "min": 1,
        "max": 16383,
        "tooltip": (
            "Lower integer FFT bin cutoff for carrier peak querying (editable when 'use frequency (mHz)' is unchecked).\n"
            "Default: 2 (skips DC bin 0 and slow 1-cycle ramp bin 1)."
        ),
    },
    max_bin={
        "min": 2,
        "max": 16384,
        "tooltip": (
            "Upper integer FFT bin cutoff retained from rFFT (editable when 'use frequency (mHz)' is unchecked).\n"
            "Default: 128 (auto-expands to Nyquist when a movie is loaded)."
        ),
    },
    detrend_degree={
        "min": 0,
        "max": 2,
        "tooltip": (
            "Per-pixel polynomial detrending applied along time before FFT.\n"
            "Default: 0 (mean-centering only). Use 1 (linear) or 2 (quadratic) to suppress strong photobleaching ramps."
        ),
    },
    window={
        "choices": ["none", "hann"],
        "tooltip": (
            "Temporal apodization window applied before FFT.\n"
            "Default: 'none' (rectangular, sharpest main lobe). Choose 'hann' to suppress spectral leakage from non-integer cycle counts."
        ),
    },
    normalize_histogram={
        "tooltip": (
            "Standardize each frame & channel to zero mean / unit std before FFT.\n"
            "Default: True (removes global illumination flicker and bleaching).\n"
            "Uncheck to preserve physical raw ADU amplitude units for quantitative Lock-In or %ΔF/F."
        ),
    },
    blocks={
        "tooltip": (
            "Number of pixel batches used to cap RAM/VRAM during blocked FFT.\n"
            "Default: 'auto' (dynamically sizes batches to fit available memory). Enter an integer (e.g. 8) to force manual chunking."
        ),
    },
    use_gpu={
        "tooltip": (
            "Run blocked FFT / Phase Vocoder on CUDA or Apple MPS GPU when available.\n"
            "Default: follows bottom hardware telemetry pill. Uncheck to force CPU execution."
        ),
    },
    downsample_by={
        "step": 0.05,
        "min": 0.05,
        "max": 1.0,
        "tooltip": (
            "Spatial XY downsampling scale factor applied before FFT (1.0 = full resolution, 0.5 = half XY = 4× faster & 4× less RAM).\n"
            "Default: 1.0. Lower to 0.5 for rapid exploratory passes on large 1608×1608 FOVs."
        ),
    },
    return_full_spectra={
        "label": "Full 4D Spectra",
        "tooltip": (
            "Compute & return full 4D `(F, C, Y, X)` frequency stacks (e.g. for False-Color spectra or inspecting all bins).\n"
            "Default: False (saves GBs of RAM & speeds up FFT when you only need 2D queried / Vocoder / Lock-In maps)."
        ),
    },
    return_amplitude={
        "label": "  amplitude (4D)",
        "tooltip": (
            "Output full `(F, C, Y, X)` FFT amplitude spectrum stack.\n"
            "Default: True when 'Full 4D Spectra' is enabled."
        ),
        "visible": False,
    },
    return_norm_amp={
        "label": "  norm amplitude (4D)",
        "tooltip": (
            "Output `(F, C, Y, X)` fraction-of-total-spectrum amplitude (`|FFT| / sum(|FFT|)`).\n"
            "Default: False. Enable to compare relative spectral concentration across brightness levels."
        ),
        "visible": False,
    },
    return_phase={
        "label": "  phase (4D)",
        "tooltip": (
            "Output `(F, C, Y, X)` raw Fourier phase stack in (−π, π] radians.\n"
            "Default: False. Note: Lock-In computes phase internally even if you leave this unchecked."
        ),
        "visible": False,
    },
    return_z_score={
        "label": "  Z-score (4D)",
        "tooltip": (
            "Output `(F, C, Y, X)` per-pixel spectral SNR Z-score stack.\n"
            "Default: True when 'Full 4D Spectra' is enabled."
        ),
        "visible": False,
    },
    query_carrier_peaks={
        "label": "Query Carrier Features (2D Maps)",
        "tooltip": (
            "Extract compact 2D carrier-locked peak maps (`queried_amplitude`, `queried_z_score`, `frequencies_mhz`, `queried_phase_difference`) "
            "at each pixel's dominant frequency in `carrier_channel`.\n"
            "Default: True (fast, compact 2D maps for FM barcodes, Single-Cell Explorer, and Lock-In)."
        ),
    },
    carrier_channel={
        "label": "  carrier channel",
        "min": 0,
        "max": 16,
        "tooltip": (
            "Channel index of the primary MinDE wave carrier (usually 0 = MinD).\n"
            "Default: 0. All other channels are queried & phase-demodulated at this channel's local wave frequency and phase."
        ),
        "visible": True,
    },
    use_vocoder={
        "label": "  use phase vocoder (sub-bin + CFAR)",
        "tooltip": (
            "Upgrade peak querying to the 2-subwindow Hann Phase Vocoder (`vocoder=True`) for sub-bin mHz accuracy, "
            "physical ADU amplitude, and main-lobe/2nd-harmonic excluded Rayleigh-CFAR Z-scores.\n"
            "Default: True. Recommended ON for quantitative FM barcodes and biosensor titrations."
        ),
        "visible": True,
    },
    compensate_channel_delays={
        "label": "  compensate camera delays",
        "tooltip": (
            "Subtract sequential exposure-midpoint time offsets (`channel_delays_s` from ND2/OME metadata) before computing phase lags & Lock-In.\n"
            "Default: True. Prevents artificial ~5–10° phase shifts on sequential multi-channel acquisitions."
        ),
        "visible": True,
    },
    return_lock_in={
        "label": "  return lock-in",
        "tooltip": (
            "Compute static carrier-locked complex demodulation (`lock_in`, plus internal Cartesian `lock_in_x`, `lock_in_y` for "
            "downstream Spatial Lock-In & 2×2 Dual-Phase Unmixing).\n"
            "Default: False. Enable for weak reporters buried in cytosolic shot noise or dual-seat multiplexing."
        ),
        "visible": True,
    },
    lock_in_phase_mode={
        "label": "    lock-in mode",
        "choices": ["dual_phase", "in_phase", "anti_phase", "custom_angle"],
        "tooltip": _LOCK_IN_MODE_TIP,
        "visible": False,
    },
    lock_in_angle_deg={
        "label": "    seat angle (deg)",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "tooltip": (
            "Target carrier-relative phase seat in degrees when `lock-in mode` is `custom_angle`.\n"
            "Default: −34.0° (canonical trailing MinE back seat behind 0° MinD front seat).\n"
            "Adjust if probing a custom intermediate lag or live-measured MinE angle."
        ),
        "visible": False,
    },
    lock_in_smooth_px={
        "label": "    lock-in smooth (px)",
        "min": 0.0,
        "max": 12.0,
        "step": 0.5,
        "tooltip": (
            "Optional spatial Gaussian sigma (pixels) applied to signed Cartesian (X, Y) maps with carrier amplitude weighting "
            "before computing pixel-level lock-in amplitude, phase, Z-score, and pixel dual-phase unmixing.\n"
            "Default: 0.0 (no spatial smoothing). Try 2.0–3.0 px to cancel local pixel shot noise while keeping single-cell mask pooling unsmoothed."
        ),
        "visible": False,
    },
    return_lock_in_phase={
        "label": "    return lock-in phase",
        "tooltip": (
            "Also output 2D signed carrier-relative phase lag map `lock_in_phase` in (−π, π] radians (displayed in `twilight`).\n"
            "Default: False. Enable to inspect front-seat (~0°) vs. back-seat (~−34° to −40°) phase separation visually."
        ),
        "visible": False,
    },
)
def fft_gui_widget(
    use_mhz_band: bool = False,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 0.0,
    min_bin: int = 2,
    max_bin: int = 128,
    detrend_degree: int = 0,
    window: str = "none",
    normalize_histogram: bool = True,
    blocks: str = "auto",
    use_gpu: bool = False,
    downsample_by: float = 1.0,
    return_full_spectra: bool = False,
    return_amplitude: bool = True,
    return_norm_amp: bool = False,
    return_phase: bool = False,
    return_z_score: bool = True,
    query_carrier_peaks: bool = True,
    carrier_channel: int = 0,
    use_vocoder: bool = True,
    compensate_channel_delays: bool = True,
    return_lock_in: bool = False,
    lock_in_phase_mode: str = "dual_phase",
    lock_in_angle_deg: float = -34.0,
    lock_in_smooth_px: float = 0.0,
    return_lock_in_phase: bool = False,
) -> Any:
    """Launch a background `@thread_worker` running FFT feature generation and optional carrier query / vocoder / lock-in."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active image layer selected")

    fft_features_to_process = []
    if bool(return_full_spectra):
        if return_amplitude:
            fft_features_to_process.append("full_amplitude")
        if return_norm_amp:
            fft_features_to_process.append("normalized_amplitude")
        if return_phase:
            fft_features_to_process.append("phase")
        if return_z_score:
            fft_features_to_process.append("z_score")

    do_query = bool(query_carrier_peaks or return_lock_in)
    if not fft_features_to_process and not do_query:
        raise ValueError(
            "Enable at least one FFT output section: 'Full 4D Spectra' (with >= 1 feature checked) "
            "or 'Query Carrier Features (2D Maps)'."
        )

    from cellstream.utils import empty_device_cache, get_compute_device

    device = get_compute_device(use_gpu=bool(use_gpu))
    if use_gpu and device.type == "cpu":
        print("No GPU (CUDA/MPS) detected; switching to CPU mode...")

    fft_gui_widget._abort_flag = False
    print(f"Performing blocked FFT processing using device: {device}")

    # Derive camera sampling rate (fs_hz = 1 / dt_s) from movie metadata to translate physical mHz bounds into FFT bins
    raw_data = layer.data
    lmeta = getattr(layer, "metadata", None) or {}
    acq = dict(lmeta.get("acquisition") or {})
    fs_hz = acq.get("fs_hz")
    if fs_hz is None and acq.get("dt_s"):
        fs_hz = 1.0 / max(float(acq["dt_s"]), 1e-12)

    T_len = int(raw_data.shape[0])
    nyq_bins = max(2, T_len // 2 + 1)
    if bool(use_mhz_band) and float(max_freq_mhz) > 0.0 and fs_hz:
        lo_b, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=float(min_freq_mhz) if float(min_freq_mhz) > 0.0 else None,
            max_freq_mhz=float(max_freq_mhz),
            fs_hz=float(fs_hz),
            n_frames=T_len,
        )
        min_bin_eff = max(1, min(nyq_bins - 1, int(lo_b)))
        max_bin_eff = nyq_bins if hi_b is None else max(min_bin_eff + 1, min(nyq_bins, int(hi_b)))
    else:
        min_bin_eff = max(1, min(nyq_bins - 1, int(min_bin)))
        max_bin_eff = max(min_bin_eff + 1, min(nyq_bins, int(max_bin)))

    from ._image_tools_widgets import (
        _setup_progress,
        materialize_layer_source,
        resolve_ram_budget_or_prompt,
    )

    # Estimate input + output RAM before allocating large 4D frequency cubes so users can opt into 0.5x XY downsampling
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
    n_stack_maps = len(fft_features_to_process) + (
        3 if (do_query and not use_vocoder and not fft_features_to_process)
        else (1 if (do_query and not use_vocoder and "phase" not in fft_features_to_process) else 0)
    )
    if n_stack_maps > 0:
        output_bytes = (
            float(max_bin_eff)
            * float(c_len)
            * float(h_raw * w_raw)
            * scale_sq
            * 4.0
            * float(n_stack_maps)
        )
    else:
        # Compact 2D queried / Vocoder / Lock-In maps only (~12 float32 maps per channel)
        output_bytes = float(c_len) * float(h_raw * w_raw) * scale_sq * 4.0 * 12.0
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

    car_ch = min(max(0, int(carrier_channel)), max(0, c_len - 1))
    det_deg = int(detrend_degree) if int(detrend_degree) > 0 else None
    win_arg = None if str(window).strip().lower() in ("", "none") else str(window).strip().lower()
    sampling = {"fs": float(fs_hz), "N": int(T_len)} if fs_hz else None

    meta_obj = None
    if acq:
        try:
            meta_obj = AcquisitionMetadata.from_dict(acq)
        except Exception:
            meta_obj = None

    pbar, emitter, MockTqdm = _setup_progress(
        fft_gui_widget, description="Processing FFT batches"
    )

    @thread_worker
    def _fft_worker() -> Dict[str, Any]:
        import cellstream.fft.utils as fft_utils

        original_tqdm = getattr(fft_utils, "tqdm", None)

        def _fft_tqdm(iterable: Any = None, total: Optional[int] = None, **kwargs: Any) -> Any:
            return MockTqdm(iterable=iterable, total=total, desc="Processing FFT batches")

        fft_utils.tqdm = _fft_tqdm
        try:
            read_state = {"init": False, "last": 0}

            def _read_prog(done: int, total: int) -> None:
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

            # Build internal FFT feature list (compute phase/full_amplitude internally when Lock-In or Query needs them)
            internal_feats = list(fft_features_to_process)
            temp_added_feats = set()
            if do_query:
                for req in ("full_amplitude", "phase", "z_score"):
                    if req not in internal_feats:
                        internal_feats.append(req)
                        temp_added_feats.add(req)

            # When Phase Vocoder is active and full 4D spectra are not requested, skip building full 4D cubes
            # because the 2-subwindow Hann Phase Vocoder computes sub-bin frequency, CFAR Z, and lock-in directly
            need_raw_fft = bool(fft_features_to_process) or (do_query and not bool(use_vocoder))
            feature_dict: Dict[str, Any] = {}
            if need_raw_fft:
                emitter.desc_signal.emit("Processing FFT batches")
                feature_dict = generate_fft_features(
                    image_data,
                    normalize_histogram=bool(normalize_histogram),
                    max_bin=max_bin_eff,
                    batch_size=batch_size,
                    fft_features_to_process=internal_feats,
                    device=device,
                    detrend_degree=det_deg,
                    window=win_arg,
                    sampling=sampling,
                    metadata=meta_obj,
                )

            queried_dict = None
            if do_query:
                emitter.desc_signal.emit(
                    "Running Phase Vocoder & Lock-In" if bool(use_vocoder) else "Querying carrier peaks & Lock-In"
                )
                q_feats = ["full_amplitude", "z_score", "phase"]
                if return_norm_amp or "normalized_amplitude" in feature_dict:
                    q_feats.append("normalized_amplitude")
                seed_fft = feature_dict if feature_dict else {"full_amplitude": torch.zeros((max_bin_eff, c_len, 1, 1)), "_attrs": {"n_frames": T_len}}
                queried_dict = query_fft_features(
                    seed_fft,
                    cutoff_frequency_bin=min_bin_eff,
                    carrier_index=car_ch,
                    sampling=sampling,
                    peak_method="z_score" if "z_score" in seed_fft else "full_amplitude",
                    fft_features_to_process=q_feats,
                    vocoder=bool(use_vocoder),
                    return_lock_in=bool(return_lock_in),
                    phase_mode=str(lock_in_phase_mode),
                    phase_offset_deg=float(lock_in_angle_deg),
                    lock_in_smooth_px=float(lock_in_smooth_px),
                    return_lock_in_phase=bool(return_lock_in and return_lock_in_phase),
                    image=image_data if bool(use_vocoder) else None,
                    min_freq_mhz=float(min_freq_mhz) if (bool(use_mhz_band) and fs_hz) else None,
                    max_freq_mhz=float(max_freq_mhz) if (bool(use_mhz_band) and float(max_freq_mhz) > 0.0 and fs_hz) else None,
                    detrend_degree=int(detrend_degree) if int(detrend_degree) > 0 else 1,
                    window_mode=win_arg or "hann",
                    compensate_channel_delays=bool(compensate_channel_delays),
                    metadata=meta_obj,
                    device=device,
                    batch_size=batch_size,
                )
                # Strip temporary raw 4D stacks that the user did not explicitly request
                for tmp_k in temp_added_feats:
                    feature_dict.pop(tmp_k, None)

            out_dict: Dict[str, Any] = {}
            if queried_dict is not None:
                for k, v in queried_dict.items():
                    if k != "_attrs":
                        out_dict[k] = v
            for k, v in feature_dict.items():
                if k != "_attrs":
                    out_dict[k] = v

            # Store the temporal-mean baseline fluorescence map `(C, H, W)` from the loaded movie
            # so single-cell extraction always has `ch*_mean_adu` and `% dF/F` even on streamed `.nd2` movies.
            try:
                if isinstance(image_data, torch.Tensor):
                    ml = image_data.float().mean(dim=0)
                else:
                    ml_np = np.mean(np.asarray(image_data), axis=0, dtype=np.float64).astype(np.float32)
                    ml = torch.from_numpy(ml_np)
                if ml.dim() == 2:
                    ml = ml.unsqueeze(0)
                if ml.dim() == 3:
                    out_dict["mean_levels"] = ml
            except Exception:
                pass

            q_attrs = (queried_dict.get("_attrs") or {}) if isinstance(queried_dict, dict) else {}
            f_attrs = (feature_dict.get("_attrs") or {}) if isinstance(feature_dict, dict) else {}
            attrs = dict(f_attrs)
            attrs.update(q_attrs)
            attrs.update(
                {
                    "job_type": "fft_vocoder" if (do_query and bool(use_vocoder)) else "fft",
                    "use_mhz_band": bool(use_mhz_band),
                    "min_bin": int(min_bin_eff),
                    "max_bin": int(max_bin_eff),
                    "min_freq_mhz": float(min_freq_mhz) if bool(use_mhz_band) else 0.0,
                    "max_freq_mhz": float(max_freq_mhz) if bool(use_mhz_band) else 0.0,
                    "detrend_degree": int(detrend_degree),
                    "window": str(window),
                    "normalize_histogram": bool(normalize_histogram),
                    "downsample_by": float(ds_scale if ds_scale is not None else downsample_by),
                    "return_full_spectra": bool(return_full_spectra and bool(fft_features_to_process)),
                    "fft_features_to_process": list(fft_features_to_process),
                    "query_carrier_peaks": bool(do_query),
                    "carrier_index": int(car_ch),
                    "vocoder": bool(use_vocoder and do_query),
                    "return_lock_in": bool(return_lock_in),
                    "phase_mode": str(lock_in_phase_mode),
                    "phase_offset_deg": float(lock_in_angle_deg),
                    "lock_in_smooth_px": float(lock_in_smooth_px),
                    "compensate_channel_delays": bool(compensate_channel_delays),
                    "use_gpu": bool(use_gpu),
                    "acquisition": dict(acq) if acq else {},
                }
            )
            out_dict["_attrs"] = attrs
            return out_dict
        finally:
            if original_tqdm is not None:
                fft_utils.tqdm = original_tqdm
            if getattr(fft_gui_widget, "_abort_flag", False) and use_gpu:
                empty_device_cache(device)

    worker = _fft_worker()

    def do_cancel() -> None:
        fft_gui_widget._abort_flag = True
        cancel_fft_button.text = "Cancelling..."
        cancel_fft_button.enabled = False
        worker.quit()

    cancel_fft_button.text = "Cancel Job"
    cancel_fft_button.enabled = True
    cancel_fft_button.show()
    cancel_fft_button.changed.connect(do_cancel)

    def cleanup() -> None:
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
    """Keep physical frequency bounds (`mHz`) and discrete FFT bin cutoffs synchronized with the active movie timing."""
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
        fft_gui_widget.min_freq_mhz.enabled = use_mhz
        fft_gui_widget.max_freq_mhz.enabled = use_mhz
        fft_gui_widget.min_bin.enabled = not use_mhz
        fft_gui_widget.max_bin.enabled = not use_mhz

        T_len, fs_hz = get_active_layer_timing()
        if T_len is None or T_len < 2 or fs_hz is None or fs_hz <= 0:
            return

        nyq_bins = max(2, int(T_len) // 2 + 1)
        nyq_mhz = 500.0 * float(fs_hz)
        if getattr(fft_gui_widget.max_bin, "max", 0) < nyq_bins:
            fft_gui_widget.max_bin.max = nyq_bins
        if getattr(fft_gui_widget.min_bin, "max", 0) < max(1, nyq_bins - 1):
            fft_gui_widget.min_bin.max = max(1, nyq_bins - 1)
        if getattr(fft_gui_widget.max_freq_mhz, "max", 0.0) < nyq_mhz:
            fft_gui_widget.max_freq_mhz.max = round(nyq_mhz, 2)
        if getattr(fft_gui_widget.min_freq_mhz, "max", 0.0) < nyq_mhz:
            fft_gui_widget.min_freq_mhz.max = round(nyq_mhz, 2)

        if use_mhz:
            cur_f = float(fft_gui_widget.max_freq_mhz.value)
            if cur_f <= 0.0:
                b_seed = max(2, min(nyq_bins, int(fft_gui_widget.max_bin.value)))
                cur_f = round(min(nyq_mhz, max(0.5, (b_seed - 1) * fs_hz * 1000.0 / float(T_len))), 2)
                fft_gui_widget.max_freq_mhz.value = cur_f
            lo_f = min(cur_f, max(0.0, float(fft_gui_widget.min_freq_mhz.value)))
            lo_b, hi_b = freq_mhz_to_fft_bins(lo_f if lo_f > 0 else None, cur_f, fs_hz=fs_hz, n_frames=T_len)
            b_lo = max(1, min(nyq_bins - 1, int(lo_b)))
            b_hi = nyq_bins if hi_b is None else max(b_lo + 1, min(nyq_bins, int(hi_b)))
            fft_gui_widget.min_bin.value = int(b_lo)
            fft_gui_widget.max_bin.value = int(b_hi)
        else:
            b_lo = max(1, min(nyq_bins - 1, int(fft_gui_widget.min_bin.value)))
            b_hi = max(b_lo + 1, min(nyq_bins, int(fft_gui_widget.max_bin.value)))
            f_lo = round(min(nyq_mhz, max(0.0, b_lo * fs_hz * 1000.0 / float(T_len))), 2)
            f_hi = round(min(nyq_mhz, max(0.0, (b_hi - 1) * fs_hz * 1000.0 / float(T_len))), 2)
            fft_gui_widget.min_freq_mhz.value = float(f_lo)
            fft_gui_widget.max_freq_mhz.value = float(f_hi)
    finally:
        fft_gui_widget._syncing_band = False


fft_gui_widget._syncing_sections = False


def _sync_fft_query_lock_in_ui(source: str = "init") -> None:
    """Progressively reveal 4D spectrum checkboxes, carrier query controls, and custom lock-in seat angle inputs."""
    if getattr(fft_gui_widget, "_syncing_sections", False):
        return
    fft_gui_widget._syncing_sections = True
    try:
        w = fft_gui_widget
        show_full = bool(w.return_full_spectra.value)
        for sub in (w.return_amplitude, w.return_norm_amp, w.return_phase, w.return_z_score):
            sub.visible = show_full
            sub.enabled = show_full

        if source == "query" and not bool(w.query_carrier_peaks.value) and bool(w.return_lock_in.value):
            w.return_lock_in.value = False
        elif source == "lock_in" and bool(w.return_lock_in.value) and not bool(w.query_carrier_peaks.value):
            w.query_carrier_peaks.value = True

        show_q = bool(w.query_carrier_peaks.value)
        show_li = show_q and bool(w.return_lock_in.value)
        for sub in (w.carrier_channel, w.use_vocoder, w.compensate_channel_delays, w.return_lock_in):
            sub.visible = show_q
            sub.enabled = show_q
        for sub in (w.lock_in_phase_mode, w.lock_in_smooth_px, w.return_lock_in_phase):
            sub.visible = show_li
            sub.enabled = show_li
        show_ang = show_li and (str(w.lock_in_phase_mode.value) == "custom_angle")
        w.lock_in_angle_deg.visible = show_ang
        w.lock_in_angle_deg.enabled = show_ang
    finally:
        fft_gui_widget._syncing_sections = False


fft_gui_widget.sync_band_ui = _sync_fft_band_ui
fft_gui_widget.sync_lock_in_ui = _sync_fft_query_lock_in_ui
fft_gui_widget.use_mhz_band.changed.connect(lambda *_: _sync_fft_band_ui("toggle"))
fft_gui_widget.min_freq_mhz.changed.connect(lambda *_: _sync_fft_band_ui("freq"))
fft_gui_widget.max_freq_mhz.changed.connect(lambda *_: _sync_fft_band_ui("freq"))
fft_gui_widget.min_bin.changed.connect(lambda *_: _sync_fft_band_ui("bin"))
fft_gui_widget.max_bin.changed.connect(lambda *_: _sync_fft_band_ui("bin"))
fft_gui_widget.return_full_spectra.changed.connect(lambda *_: _sync_fft_query_lock_in_ui("full"))
fft_gui_widget.query_carrier_peaks.changed.connect(lambda *_: _sync_fft_query_lock_in_ui("query"))
fft_gui_widget.return_lock_in.changed.connect(lambda *_: _sync_fft_query_lock_in_ui("lock_in"))
fft_gui_widget.lock_in_phase_mode.changed.connect(lambda *_: _sync_fft_query_lock_in_ui("mode"))
_sync_fft_band_ui("init")
_sync_fft_query_lock_in_ui("init")
