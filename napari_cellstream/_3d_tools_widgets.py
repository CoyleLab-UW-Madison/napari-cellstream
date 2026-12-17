"""3D Volumetric registration, memory-bounded FM barcoding, and raycast rendering tools for napari-cellstream."""

from __future__ import annotations

import gc
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

from magicgui import magicgui
import matplotlib.image as mpimg
from napari import current_viewer
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
import numpy as np
import torch

from ._image_tools_widgets import _add_cancel_button, _setup_progress


_VIEWER_5D_CACHE: dict[int, dict] = {}
_VIEWER_VOCODER3D_CACHE: dict[int, dict] = {}


def set_viewer_5d_cache(viewer: Any, vol_5d: Any, acq_meta: dict, scale: Optional[Any] = None) -> None:
    """Cache the active 5D `(T, Z, C, Y, X)` volume for rapid 3D cutaway wave movie rendering."""
    if viewer is None:
        return
    _VIEWER_5D_CACHE[id(viewer)] = {
        "data": vol_5d,
        "acq_meta": dict(acq_meta or {}),
        "scale": scale,
    }


def set_viewer_vocoder3d_cache(
    viewer: Any,
    freq_zyx: Any,
    z_score_zyx: Any,
    structural_zyx: Any,
    masks_3d: Any,
    meta: dict,
) -> None:
    """Cache 3D FM vocoder maps and domain labels so raycast and cutaway tools can reuse them."""
    if viewer is None:
        return
    _VIEWER_VOCODER3D_CACHE[id(viewer)] = {
        "freq_zyx": freq_zyx,
        "z_score_zyx": z_score_zyx,
        "structural_zyx": structural_zyx,
        "masks_3d": masks_3d,
        "meta": dict(meta or {}),
    }


def _extract_acq_params(layer: Any) -> tuple[dict, float, tuple[float, float, float], list | None]:
    """Extract acquisition dictionary, frame interval `dt_s`, `(dz, dy, dx)` voxel spacing, and channel delays."""
    layer_meta = getattr(layer, "metadata", None) or {}
    acq = dict(layer_meta.get("acquisition", {}) or {}) if isinstance(layer_meta, dict) else {}
    dt_s = float(acq.get("dt_s") or (1.0 / float(acq["fs_hz"]) if acq.get("fs_hz") else 1.0))

    vox = acq.get("voxel_um") or {}
    dz = vox.get("z")
    dy = vox.get("y")
    dx = vox.get("x")
    scale = getattr(layer, "scale", None)
    if (dz is None or dy is None or dx is None) and scale is not None and len(scale) >= 3:
        if len(scale) == 5:
            dz = dz or float(scale[1])
            dy = dy or float(scale[3])
            dx = dx or float(scale[4])
        elif len(scale) == 4:
            dz = dz or float(scale[1])
            dy = dy or float(scale[2])
            dx = dx or float(scale[3])
        else:
            dz = dz or float(scale[0])
            dy = dy or float(scale[1])
            dx = dx or float(scale[2])
    voxel_um = (float(dz or 2.5), float(dy or 0.8), float(dx or 0.8))
    delays = acq.get("channel_delays_s")
    return acq, dt_s, voxel_um, list(delays) if delays is not None else None


@magicgui(
    call_button="Register 3D Z-Stack (dZ, dY, dX)",
    temporal_block_s={"step": 1.0, "min": 0.0, "max": 1000.0},
    upsample_factor={"min": 1, "max": 24},
)
def register_3d_widget(
    reg_channel: int = 0,
    temporal_block_s: float = 30.0,
    upsample_factor: int = 6,
    align_channel_lag: bool = True,
    use_gpu: bool = True,
) -> Any:
    """Register a 5D `(T, Z, C, Y, X)` volume with wave-safe temporal block averaging and optional channel lag alignment."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active Image layer selected")

    raw_data = np.asarray(layer.data)
    if raw_data.ndim != 5:
        raise ValueError(f"Expected 5D (T, Z, C, Y, X) volume for 3D registration, got shape {raw_data.shape}")

    acq_meta, dt_s, voxel_um, delays = _extract_acq_params(layer)
    scale = tuple(float(s) for s in layer.scale)
    clims = tuple(float(x) for x in layer.contrast_limits) if hasattr(layer, "contrast_limits") else None
    layer_name = str(layer.name)

    register_3d_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(register_3d_widget, "3D Z-Stack Registration (dZ, dY, dX)...")

    @thread_worker
    def _reg3d_worker() -> Dict[str, Any]:
        from cellstream.registration import (
            apply_shifts_to_volume_3d,
            build_shifts_3d_dataframe,
            compute_wave_safe_shifts_3d,
        )
        from cellstream.spectral import shift_channel_lag_fourier

        T, Z, C, H, W = raw_data.shape
        car_ch = min(max(0, int(reg_channel)), C - 1)
        n_warp_chunks = (T + 31) // 32
        do_lag = bool(align_channel_lag and delays and len(delays) >= C and any(abs(float(d)) > 1e-4 for d in delays[:C]))
        total_steps = 2 + n_warp_chunks + (Z if do_lag else 0)
        emitter.total_signal.emit(total_steps)

        try:
            with torch.no_grad():
                from cellstream.utils import empty_device_cache, get_compute_device

                # Average temporal blocks of `temporal_block_s` seconds before 3D phase correlation
                # so traveling intracellular MinDE waves cancel out and only true tissue drift is measured
                ch_np = np.ascontiguousarray(raw_data[:, :, car_ch : car_ch + 1], dtype=np.float32)
                use_dev = get_compute_device(use_gpu=bool(use_gpu))
                try:
                    # Compute block medians cleanly or move single channel if VRAM / unified memory allows
                    if use_dev.type == "cuda":
                        free_b = torch.cuda.mem_get_info(0)[0]
                    elif use_dev.type == "mps":
                        try:
                            import psutil
                            free_b = int(psutil.virtual_memory().available * 0.5)
                        except ImportError:
                            free_b = 2 * (1024 ** 3)
                    else:
                        free_b = 0
                    if use_dev.type in ("cuda", "mps") and ch_np.nbytes * 2.5 < free_b:
                        ch_t = torch.from_numpy(ch_np).to(use_dev)
                    else:
                        ch_t = torch.from_numpy(ch_np)
                    shifts_zyx, raw_shifts_zyx = compute_wave_safe_shifts_3d(
                        ch_t,
                        reg_channel=0,
                        dt_s=dt_s,
                        temporal_block_s=temporal_block_s,
                        upsample_factor=upsample_factor,
                        return_raw=True,
                    )
                    shifts_zyx = shifts_zyx.detach().cpu()
                    raw_shifts_zyx = raw_shifts_zyx.detach().cpu()
                    del ch_t
                except RuntimeError as exc:
                    if ("out of memory" in str(exc).lower() or use_dev.type == "mps") and use_dev.type != "cpu":
                        empty_device_cache(use_dev)
                        ch_t = torch.from_numpy(ch_np)
                        shifts_zyx, raw_shifts_zyx = compute_wave_safe_shifts_3d(
                            ch_t,
                            reg_channel=0,
                            dt_s=dt_s,
                            temporal_block_s=temporal_block_s,
                            upsample_factor=upsample_factor,
                            return_raw=True,
                        )
                    else:
                        raise
                del ch_np
                empty_device_cache(use_dev)
                emitter.update_signal.emit(1)

                out_dtype = raw_data.dtype if np.issubdtype(raw_data.dtype, np.integer) else np.float32
                reg_out = np.empty((T, Z, C, H, W), dtype=out_dtype)
                is_int = np.issubdtype(out_dtype, np.integer)
                for t0 in range(0, T, 32):
                    if getattr(register_3d_widget, "_abort_flag", False):
                        raise RuntimeError("Job cancelled by user.")
                    t1 = min(t0 + 32, T)
                    sub_np = np.ascontiguousarray(raw_data[t0:t1], dtype=np.float32)
                    sub_t = torch.from_numpy(sub_np)
                    if use_dev.type == "cuda":
                        try:
                            warped_t, _ = apply_shifts_to_volume_3d(
                                sub_t.to(use_dev),
                                shifts_zyx[t0:t1].to(use_dev),
                                mode="bilinear",
                                padding_mode="border",
                                chunk_frames=32,
                            )
                            warped_np = warped_t.detach().cpu().numpy()
                            del warped_t
                        except RuntimeError as exc:
                            if "out of memory" in str(exc).lower():
                                torch.cuda.empty_cache()
                                warped_t, _ = apply_shifts_to_volume_3d(
                                    sub_t, shifts_zyx[t0:t1], mode="bilinear", padding_mode="border", chunk_frames=32
                                )
                                warped_np = warped_t.detach().numpy()
                            else:
                                raise
                    else:
                        warped_t, _ = apply_shifts_to_volume_3d(
                            sub_t, shifts_zyx[t0:t1], mode="bilinear", padding_mode="border", chunk_frames=32
                        )
                        warped_np = warped_t.detach().numpy()

                    if is_int:
                        info = np.iinfo(out_dtype)
                        reg_out[t0:t1] = np.clip(np.rint(warped_np), info.min, info.max).astype(out_dtype)
                    else:
                        reg_out[t0:t1] = warped_np.astype(np.float32)
                    del sub_t, sub_np, warped_np
                    emitter.update_signal.emit(1)

                acq_out = dict(acq_meta)
                if do_lag:
                    assert delays is not None
                    for z in range(Z):
                        if getattr(register_3d_widget, "_abort_flag", False):
                            raise RuntimeError("Job cancelled by user.")
                        z_t = torch.from_numpy(np.ascontiguousarray(reg_out[:, z], dtype=np.float32))
                        aligned_z = shift_channel_lag_fourier(
                            z_t,
                            dt_s=dt_s,
                            channel_delays_s=delays[:C],
                            align_to_channel=car_ch,
                        ).numpy()
                        if is_int:
                            info = np.iinfo(out_dtype)
                            reg_out[:, z] = np.clip(np.rint(aligned_z), info.min, info.max).astype(out_dtype)
                        else:
                            reg_out[:, z] = aligned_z
                        emitter.update_signal.emit(1)
                    acq_out["channel_delays_s"] = [0.0] * C

                shifts_df = build_shifts_3d_dataframe(
                    shifts_zyx,
                    raw_shifts_zyx=raw_shifts_zyx,
                    dt_s=dt_s,
                    voxel_um=acq_out.get("voxel_um") or {"z": voxel_um[0], "y": voxel_um[1], "x": voxel_um[2]},
                )
                emitter.update_signal.emit(1)
                return {
                    "action": "add_reg3d_result",
                    "name": f"{layer_name}_reg3d",
                    "data": reg_out,
                    "shifts_df": shifts_df,
                    "acq_meta": acq_out,
                    "scale": scale,
                    "contrast_limits": clims,
                }
        finally:
            from cellstream.utils import empty_device_cache
            empty_device_cache()
            gc.collect()

    worker = _reg3d_worker()
    _add_cancel_button(register_3d_widget, worker, pbar)
    return worker


@magicgui(
    call_button="Generate 3D FM Barcodes",
    min_freq_mhz={"step": 0.5, "min": 0.1, "max": 500.0},
    max_freq_mhz={"step": 0.5, "min": 0.5, "max": 500.0},
    z_thresh={"step": 0.25, "min": 0.5, "max": 50.0},
    z_slab_size={"min": 1, "max": 32, "tooltip": "Number of Z-slices per GPU/RAM chunk"},
)
def volumetric_vocoder_3d_widget(
    carrier_channel: int = 0,
    min_freq_mhz: float = 15.0,
    max_freq_mhz: float = 52.0,
    z_thresh: float = 4.5,
    z_slab_size: int = 6,
    segment_3d_domains: bool = True,
    voxel_batch_size: str = "auto",
    use_gpu: bool = True,
) -> Any:
    """Compute memory-bounded Z-slabbed 3D Phase Vocoder FM barcodes and optional 3D iso-frequency domain masks."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")
    layer = viewer.layers.selection.active
    if layer is None or not isinstance(layer, Image):
        raise RuntimeError("No active Image layer selected")

    raw_data = np.asarray(layer.data)
    if raw_data.ndim != 5:
        raise ValueError(f"Expected 5D (T, Z, C, Y, X) volume for 3D Vocoder, got shape {raw_data.shape}")

    acq_meta, dt_s, voxel_um, delays = _extract_acq_params(layer)
    volumetric_vocoder_3d_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(volumetric_vocoder_3d_widget, "3D Volumetric FM Barcode...")

    @thread_worker
    def _vocoder3d_worker() -> Dict[str, Any]:
        from cellstream.compartments import segment_isofreq_objects_3d
        from cellstream.spectral import generate_vocoder_features
        from cellstream.viz3d import render_optical_slice_fm

        T, Z, C, H, W = raw_data.shape
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        slab_z = max(1, int(z_slab_size))
        n_slabs = (Z + slab_z - 1) // slab_z
        emitter.total_signal.emit(n_slabs + 2)

        from cellstream.utils import get_compute_device
        dev_str = str(get_compute_device(use_gpu=bool(use_gpu)))
        bz = "auto" if str(voxel_batch_size).strip().lower() == "auto" else int(voxel_batch_size)

        try:
            with torch.no_grad():
                # 1. Chunked 3D structural baseline across T to keep memory flat
                struct_ch = 0
                struct_sum = np.zeros((Z, H, W), dtype=np.float64)
                for t0 in range(0, T, 64):
                    t1 = min(t0 + 64, T)
                    struct_sum += raw_data[t0:t1, :, struct_ch].sum(axis=0, dtype=np.float64)
                structural = (struct_sum / float(max(1, T))).astype(np.float32)

                # 2. Z-slabbed 3D Vocoder computation
                slab_dicts = []
                for z0 in range(0, Z, slab_z):
                    if getattr(volumetric_vocoder_3d_widget, "_abort_flag", False):
                        raise RuntimeError("Job cancelled by user.")
                    z1 = min(z0 + slab_z, Z)
                    slab_t = torch.from_numpy(np.ascontiguousarray(raw_data[:, z0:z1], dtype=np.float32))
                    try:
                        vd = generate_vocoder_features(
                            slab_t,
                            dt_s=dt_s,
                            min_freq_mhz=min_freq_mhz,
                            max_freq_mhz=max_freq_mhz,
                            channel_delays_s=delays,
                            carrier_channel=car_ch,
                            batch_size=bz,
                            z_policy="keep",
                            device=dev_str,
                        )
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and dev_str == "cuda":
                            torch.cuda.empty_cache()
                            vd = generate_vocoder_features(
                                slab_t,
                                dt_s=dt_s,
                                min_freq_mhz=min_freq_mhz,
                                max_freq_mhz=max_freq_mhz,
                                channel_delays_s=delays,
                                carrier_channel=car_ch,
                                batch_size=bz,
                                z_policy="keep",
                                device="cpu",
                            )
                        else:
                            raise
                    slab_dicts.append(vd)
                    del slab_t
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    emitter.update_signal.emit(1)

                merged: dict = {}
                for k, v in slab_dicts[0].items():
                    if k == "_attrs":
                        merged["_attrs"] = dict(v)
                    elif isinstance(v, torch.Tensor):
                        merged[k] = torch.cat([sd[k] for sd in slab_dicts], dim=1).cpu().numpy()

                if "z_score" in merged:
                    p20, p95 = np.percentile(structural, [20.0, 95.0])
                    if p95 > 4.0 * max(p20, 1.0):
                        tissue_mask = structural > max(p20 * 2.0 + 1.5, p20 + 0.03 * (p95 - p20))
                        merged["z_score"][:, ~tissue_mask] = 0.0

                f_car = merged["freq_mhz"][car_ch].astype(np.float32, copy=False)
                z_car = merged["z_score"][car_ch].astype(np.float32, copy=False)
                a_car = merged["amp_phys"][car_ch].astype(np.float32, copy=False)

                masks_3d = None
                if segment_3d_domains:
                    masks_3d = segment_isofreq_objects_3d(
                        f_car,
                        z_car,
                        voxel_um=voxel_um,
                        z_thresh=z_thresh,
                        min_voxels=18,
                    )
                    merged["masks_3d"] = masks_3d
                emitter.update_signal.emit(1)

                fm_slices = np.stack(
                    [
                        (
                            np.clip(
                                render_optical_slice_fm(
                                    f_car,
                                    z_car,
                                    z_index=zi,
                                    structural_zyx=structural,
                                    z_min=z_thresh,
                                    vmin=min_freq_mhz,
                                    vmax=max_freq_mhz,
                                ),
                                0.0,
                                1.0,
                            )
                            * 255.0
                        ).astype(np.uint8)
                        for zi in range(Z)
                    ],
                    axis=0,
                )

                merged["structural"] = structural
                attrs = dict(merged.get("_attrs", {}))
                attrs["job_type"] = "volumetric_3d"
                attrs["acquisition"] = acq_meta
                attrs["voxel_um"] = list(voxel_um)
                attrs["carrier_channel"] = int(car_ch)
                attrs["min_freq_mhz"] = float(min_freq_mhz)
                attrs["max_freq_mhz"] = float(max_freq_mhz)
                attrs["z_thresh"] = float(z_thresh)
                attrs["use_gpu"] = bool(use_gpu)
                merged["_attrs"] = attrs

                emitter.update_signal.emit(1)
                return {
                    "action": "add_vocoder3d_result",
                    "vocoder_dict": merged,
                    "freq_zyx": f_car,
                    "z_score_zyx": z_car,
                    "amp_zyx": a_car,
                    "structural_zyx": structural,
                    "fm_slices_rgb": fm_slices,
                    "masks_3d": masks_3d,
                    "min_freq_mhz": float(min_freq_mhz),
                    "max_freq_mhz": float(max_freq_mhz),
                    "z_thresh": float(z_thresh),
                    "voxel_um": voxel_um,
                    "acq_meta": acq_meta,
                }
        finally:
            from cellstream.utils import empty_device_cache
            empty_device_cache()
            gc.collect()

    worker = _vocoder3d_worker()
    _add_cancel_button(volumetric_vocoder_3d_widget, worker, pbar)
    return worker


@magicgui(
    call_button="Render 3D Raycast",
    render_mode={"choices": ["cutaway_turntable", "full_turntable", "smoked_glass_turntable", "cutaway_still", "showcase_2x2"]},
    cmap={"choices": ["turbo", "viridis", "plasma", "magma", "coolwarm"]},
    elevation_deg={"step": 1.0, "min": -89.0, "max": 89.0},
    cutaway_deg={"step": 5.0, "min": 15.0, "max": 180.0},
    z_min={"step": 0.25, "min": 0.5, "max": 50.0},
    turntable_frames={"min": 12, "max": 120},
    max_grid_size={"min": 48, "max": 256},
)
def raycast_3d_widget(
    render_mode: str = "cutaway_turntable",
    cmap: str = "turbo",
    elevation_deg: float = 20.0,
    cutaway_deg: float = 90.0,
    z_min: float = 4.5,
    turntable_frames: int = 36,
    max_grid_size: int = 160,
) -> Any:
    """Render 3D volumetric raycast projections and 360-degree / cutaway turntable animations from 3D FM maps."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    def _find_layer(exact_name: str, fallback_substr: str) -> Optional[Any]:
        for lyr in viewer.layers:
            if lyr.name == exact_name:
                return lyr
        for lyr in viewer.layers:
            if fallback_substr in lyr.name.lower() and not getattr(lyr.data, "is_lazy", False) and lyr.data.ndim == 3:
                return lyr
        return None

    freq_lyr = _find_layer("3D_freq_mhz", "freq")
    zsc_lyr = _find_layer("3D_z_score", "z_score")
    str_lyr = _find_layer("3D_structural", "structural")
    dom_lyr = _find_layer("3D_domains", "domain")

    if freq_lyr is not None:
        freq_zyx = np.asarray(freq_lyr.data, dtype=np.float32)
        lmeta = getattr(freq_lyr, "metadata", None) or {}
        vox = tuple(float(v) for v in lmeta.get("voxel_um", freq_lyr.scale[-3:]))
        fmin = float(lmeta.get("min_freq_mhz", getattr(freq_lyr, "contrast_limits", (10.0, 55.0))[0]))
        fmax = float(lmeta.get("max_freq_mhz", getattr(freq_lyr, "contrast_limits", (10.0, 55.0))[1]))
    else:
        act = viewer.layers.selection.active
        if act is None or np.asarray(act.data).ndim < 3:
            raise RuntimeError("Run 'Generate 3D FM Barcodes' first or select a 3D volume layer.")
        arr = np.asarray(act.data, dtype=np.float32)
        if arr.ndim == 5:
            t_cur = int(viewer.dims.current_step[0]) if len(viewer.dims.current_step) > 0 else 0
            arr = arr[min(t_cur, arr.shape[0] - 1), :, 0]
        elif arr.ndim == 4:
            arr = arr[0]
        freq_zyx = arr
        vox = tuple(float(v) for v in act.scale[-3:])
        fmin, fmax = float(np.nanpercentile(freq_zyx, 5.0)), float(np.nanpercentile(freq_zyx, 99.0))

    z_score_zyx = np.asarray(zsc_lyr.data, dtype=np.float32) if zsc_lyr is not None else freq_zyx
    structural_zyx = np.asarray(str_lyr.data, dtype=np.float32) if str_lyr is not None else None
    domains_zyx = np.asarray(dom_lyr.data, dtype=np.int32) if dom_lyr is not None else None

    raycast_3d_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(raycast_3d_widget, "Rendering 3D Raycast...")

    @thread_worker
    def _raycast_worker() -> Dict[str, Any]:
        from cellstream.viz3d import render_volumetric_raycast, save_volumetric_showcase_card

        mode_l = str(render_mode).lower()
        try:
            with torch.no_grad():
                if mode_l == "showcase_2x2":
                    emitter.total_signal.emit(1)
                    with tempfile.TemporaryDirectory() as td:
                        out_png = Path(td) / "showcase.png"
                        save_volumetric_showcase_card(
                            out_png,
                            freq_zyx=freq_zyx,
                            z_score_zyx=z_score_zyx,
                            structural_zyx=structural_zyx,
                            domain_labels_zyx=domains_zyx,
                            voxel_um=vox,
                            z_min=z_min,
                            max_grid_size=max_grid_size,
                        )
                        card = mpimg.imread(str(out_png))[..., :3]
                        rgb = (np.clip(card, 0.0, 1.0) * 255.0).astype(np.uint8)
                    emitter.update_signal.emit(1)
                    return {"action": "add_image", "name": "3D_Raycast_Showcase", "data": rgb, "rgb": True}

                if mode_l == "cutaway_still":
                    emitter.total_signal.emit(1)
                    rgb_f = render_volumetric_raycast(
                        scalar_zyx=freq_zyx,
                        weight_zyx=z_score_zyx,
                        structural_zyx=structural_zyx,
                        domain_labels_zyx=domains_zyx,
                        voxel_um=vox,
                        azimuth_deg=35.0,
                        elevation_deg=elevation_deg,
                        mode="cutaway",
                        cutaway_deg=cutaway_deg,
                        cmap=cmap,
                        vmin=fmin,
                        vmax=fmax,
                        weight_thresh=z_min,
                        max_grid_size=max_grid_size,
                    )
                    emitter.update_signal.emit(1)
                    return {
                        "action": "add_image",
                        "name": "3D_Raycast_cutaway",
                        "data": (np.clip(rgb_f, 0.0, 1.0) * 255.0).astype(np.uint8),
                        "rgb": True,
                    }

                base_mode = {
                    "cutaway_turntable": "cutaway",
                    "full_turntable": "full",
                    "smoked_glass_turntable": "smoked_glass",
                }.get(mode_l, "cutaway")
                eff_cmap = "afmhot" if base_mode == "smoked_glass" else cmap
                scalar_in = z_score_zyx if base_mode == "smoked_glass" else freq_zyx
                vmin_in = z_min if base_mode == "smoked_glass" else fmin
                vmax_in = None if base_mode == "smoked_glass" else fmax

                n_fr = max(4, int(turntable_frames))
                emitter.total_signal.emit(n_fr)
                if base_mode == "cutaway":
                    cut_az = 35.0
                    angles = cut_az + 40.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, n_fr, endpoint=False))
                else:
                    cut_az = None
                    angles = (np.linspace(35.0, 395.0, n_fr, endpoint=False) + 180.0) % 360.0 - 180.0
                frames = []
                for az in angles:
                    if getattr(raycast_3d_widget, "_abort_flag", False):
                        raise RuntimeError("Job cancelled by user.")
                    fr = render_volumetric_raycast(
                        scalar_zyx=scalar_in,
                        weight_zyx=z_score_zyx,
                        structural_zyx=structural_zyx if structural_zyx is not None else z_score_zyx,
                        domain_labels_zyx=domains_zyx,
                        voxel_um=vox,
                        azimuth_deg=float(az),
                        elevation_deg=elevation_deg,
                        mode=base_mode,
                        cutaway_deg=cutaway_deg,
                        cutaway_azimuth_deg=cut_az,
                        cmap=eff_cmap,
                        vmin=vmin_in,
                        vmax=vmax_in,
                        weight_thresh=z_min,
                        max_grid_size=max_grid_size,
                    )
                    frames.append((np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8))
                    emitter.update_signal.emit(1)
                return {
                    "action": "add_image",
                    "name": f"3D_Raycast_{mode_l}",
                    "data": np.stack(frames, axis=0),
                    "rgb": True,
                }
        finally:
            from cellstream.utils import empty_device_cache
            empty_device_cache()
            gc.collect()

    worker = _raycast_worker()
    _add_cancel_button(raycast_3d_widget, worker, pbar)
    return worker


@magicgui(
    call_button="Render 3D Wave Movie",
    wave_mode={"choices": ["fm_wave_cutaway", "responder_wave_cutaway"]},
    wave_channel={"min": 0, "max": 16},
    wave_cmap={"choices": ["coolwarm_heated", "coolwarm", "afmhot", "inferno"]},
    start_frame={"min": -1, "max": 100000},
    num_frames={"min": 4, "max": 160},
    frame_stride={"min": 1, "max": 32},
    subframe_interp={"min": 1, "max": 4},
    cutaway_deg={"step": 5.0, "min": 15.0, "max": 180.0},
    elevation_deg={"step": 1.0, "min": -89.0, "max": 89.0},
    rock_angle_deg={"step": 2.0, "min": 0.0, "max": 60.0},
    z_min={"step": 0.25, "min": 0.5, "max": 50.0},
    max_grid_size={"min": 48, "max": 256},
)
def wave_cutaway_3d_widget(
    wave_mode: str = "fm_wave_cutaway",
    wave_channel: int = 1,
    wave_cmap: str = "coolwarm_heated",
    start_frame: int = -1,
    num_frames: int = 24,
    frame_stride: int = 1,
    subframe_interp: int = 2,
    cutaway_deg: float = 90.0,
    elevation_deg: float = 20.0,
    rock_angle_deg: float = 20.0,
    z_min: float = 4.5,
    max_grid_size: int = 144,
    use_gpu: bool = True,
) -> Any:
    """Render an animated 3D front-octant wedge cutaway movie showing interior wave propagation inside 3D tissues."""
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("No active napari viewer found")

    vmeta = getattr(viewer, "metadata", None)
    cache_5d = vmeta.get("_cellstream_5d_cache") if isinstance(vmeta, dict) else None
    if cache_5d is None:
        cache_5d = _VIEWER_5D_CACHE.get(id(viewer))
    cache_voc = vmeta.get("_cellstream_vocoder3d_cache") if isinstance(vmeta, dict) else None
    if cache_voc is None:
        cache_voc = _VIEWER_VOCODER3D_CACHE.get(id(viewer))

    # Resolve 5D volumetric timeseries (active 5D -> registered -> any 5D -> cache)
    vol_5d = None
    acq_meta: dict = {}
    dt_s = 8.98
    voxel_um = (2.5, 0.8, 0.8)

    act_lyr = viewer.layers.selection.active
    cand_5d = []
    if act_lyr is not None and isinstance(act_lyr, Image) and act_lyr.data.ndim == 5:
        cand_5d.append(act_lyr)
    cand_5d.extend([l for l in viewer.layers if isinstance(l, Image) and l.data.ndim == 5 and l.name.endswith("_reg3d")])
    cand_5d.extend([l for l in viewer.layers if isinstance(l, Image) and l.data.ndim == 5])

    if cand_5d:
        l5 = cand_5d[0]
        vol_5d = np.asarray(l5.data)
        acq_meta, dt_s, voxel_um, _ = _extract_acq_params(l5)
    elif isinstance(cache_5d, dict) and cache_5d.get("data") is not None:
        vol_5d = np.asarray(cache_5d["data"])
        acq_meta = dict(cache_5d.get("acq_meta") or {})
        dt_s = float(acq_meta.get("dt_s") or (1.0 / float(acq_meta["fs_hz"]) if acq_meta.get("fs_hz") else 8.98))
        vox = acq_meta.get("voxel_um") or {}
        voxel_um = (float(vox.get("z") or 2.5), float(vox.get("y") or 0.8), float(vox.get("x") or 0.8))
    else:
        raise RuntimeError("Load or register a 5D (T, Z, C, Y, X) volume first before rendering 3D wave movies.")

    def _find_layer(exact_name: str, fallback_substr: str) -> Optional[Any]:
        for lyr in viewer.layers:
            if lyr.name == exact_name:
                return lyr
        for lyr in viewer.layers:
            if fallback_substr in lyr.name.lower() and not getattr(lyr.data, "is_lazy", False) and lyr.data.ndim == 3:
                return lyr
        return None

    freq_lyr = _find_layer("3D_freq_mhz", "freq")
    zsc_lyr = _find_layer("3D_z_score", "z_score")
    str_lyr = _find_layer("3D_structural", "structural")
    dom_lyr = _find_layer("3D_domains", "domain")

    voc_meta = dict(cache_voc.get("meta") or {}) if isinstance(cache_voc, dict) else {}
    freq_zyx = np.asarray(freq_lyr.data, dtype=np.float32) if freq_lyr is not None else (
        np.asarray(cache_voc["freq_zyx"], dtype=np.float32) if isinstance(cache_voc, dict) and cache_voc.get("freq_zyx") is not None else None
    )
    z_score_zyx = np.asarray(zsc_lyr.data, dtype=np.float32) if zsc_lyr is not None else (
        np.asarray(cache_voc["z_score_zyx"], dtype=np.float32) if isinstance(cache_voc, dict) and cache_voc.get("z_score_zyx") is not None else None
    )
    structural_zyx = np.asarray(str_lyr.data, dtype=np.float32) if str_lyr is not None else (
        np.asarray(cache_voc["structural_zyx"], dtype=np.float32) if isinstance(cache_voc, dict) and cache_voc.get("structural_zyx") is not None else None
    )
    domains_zyx = np.asarray(dom_lyr.data, dtype=np.int32) if dom_lyr is not None else (
        np.asarray(cache_voc["masks_3d"], dtype=np.int32) if isinstance(cache_voc, dict) and cache_voc.get("masks_3d") is not None else None
    )

    lmeta = (getattr(freq_lyr, "metadata", None) or {}) if freq_lyr is not None else voc_meta
    if lmeta.get("voxel_um") is not None:
        voxel_um = tuple(float(v) for v in lmeta["voxel_um"])
    fmin = float(lmeta.get("min_freq_mhz", 33.0))
    fmax = float(lmeta.get("max_freq_mhz", 46.5))

    wave_cutaway_3d_widget._abort_flag = False
    pbar, emitter, _ = _setup_progress(wave_cutaway_3d_widget, "Rendering 3D Cutaway Wave Movie...")

    @thread_worker
    def _wave_cutaway_worker() -> Dict[str, Any]:
        from cellstream.utils import get_compute_device
        from cellstream.viz3d import render_volumetric_wave_movie

        dev_str = str(get_compute_device(use_gpu=bool(use_gpu)))
        state = {"init_total": False}

        def _on_progress(step_i: int, total_n: int) -> None:
            if getattr(wave_cutaway_3d_widget, "_abort_flag", False):
                raise RuntimeError("Job cancelled by user.")
            if not state["init_total"]:
                emitter.total_signal.emit(max(1, int(total_n)))
                state["init_total"] = True
            emitter.update_signal.emit(1)

        try:
            with torch.no_grad():
                movie_rgb = render_volumetric_wave_movie(
                    vol=vol_5d,
                    freq_zyx=freq_zyx,
                    z_score_zyx=z_score_zyx,
                    structural_zyx=structural_zyx,
                    domain_labels_zyx=domains_zyx,
                    mode=wave_mode,
                    wave_channel=wave_channel,
                    dt_s=dt_s,
                    min_freq_mhz=fmin,
                    max_freq_mhz=fmax,
                    voxel_um=voxel_um,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    frame_stride=frame_stride,
                    subframe_interp=subframe_interp,
                    wave_cmap=wave_cmap,
                    azimuth_deg=35.0,
                    elevation_deg=elevation_deg,
                    rock_angle_deg=rock_angle_deg,
                    cutaway_deg=cutaway_deg,
                    cutaway_azimuth_deg=35.0,
                    vmin_freq=fmin,
                    vmax_freq=fmax,
                    z_min=z_min,
                    max_grid_size=max_grid_size,
                    device=dev_str,
                    progress_cb=_on_progress,
                )
            lyr_name = "3D_Cutaway_FM_MinD_Waves" if str(wave_mode).lower() == "fm_wave_cutaway" else "3D_Cutaway_ERK_Waves"
            return {"action": "add_image", "name": lyr_name, "data": movie_rgb, "rgb": True}
        finally:
            from cellstream.utils import empty_device_cache
            empty_device_cache()
            gc.collect()

    worker = _wave_cutaway_worker()
    _add_cancel_button(wave_cutaway_3d_widget, worker, pbar)
    return worker


ALL_3D_TOOLS = [
    ("3D Z-Stack Registration", register_3d_widget, "3D Registered Volume"),
    ("3D Volumetric FM Barcode", volumetric_vocoder_3d_widget, "3D FM Barcode"),
    ("3D Raycast & Turntable", raycast_3d_widget, "3D Raycast"),
    ("3D Cutaway Wave Playback", wave_cutaway_3d_widget, "3D Cutaway Waves"),
]

from ._tooltips import TOOLS_3D_TOOLTIPS, apply_module_tooltips

apply_module_tooltips(
    {
        "register_3d_widget": register_3d_widget,
        "volumetric_vocoder_3d_widget": volumetric_vocoder_3d_widget,
        "raycast_3d_widget": raycast_3d_widget,
        "wave_cutaway_3d_widget": wave_cutaway_3d_widget,
    },
    TOOLS_3D_TOOLTIPS,
)
