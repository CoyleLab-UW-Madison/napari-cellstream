"""Tests for 5D volumetric SPIM loading, 5D Pixel Inspector, and 3D Tools widgets in napari-cellstream."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import napari.viewer
import numpy as np
import scipy.ndimage as ndi
import tifffile

import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._image_tools_widgets as tools_mod
from napari.components import ViewerModel
from napari_cellstream.spectral_analyzer import SpectralWidget


def _make_synthetic_spim_dir(root: Path, T: int = 24, Z: int = 6, H: int = 28, W: int = 28, dt_s: float = 5.0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "FlamingoMetaData.txt").write_text(
        "\n".join(
            [
                "<MetaData>",
                "  <Image>",
                "    <Size>",
                "      StepSizeX = 0.8",
                "      StepSizeY = 0.8",
                "      StepSizeZ = 2.5",
                f"      StepSizeT = {dt_s}",
                "    </Size>",
                "  </Image>",
                "</MetaData>",
            ]
        ),
        encoding="utf-8",
    )
    (root / "S000_t000000_V000_R0000_X000_Y000_C01_I0_D1_P00006_ImageTiming.txt").write_text(
        f"0.0\t{dt_s}\t1.0\n", encoding="utf-8"
    )
    (root / "S000_t000000_V000_R0000_X000_Y000_C02_I0_D1_P00006_ImageTiming.txt").write_text(
        f"1.5\t{dt_s}\t1.0\n", encoding="utf-8"
    )

    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)
    cell = (((zz - 2.5) / 1.8) ** 2 + ((yy - 14.0) / 5.5) ** 2 + ((xx - 14.0) / 5.5) ** 2) <= 1.0
    rng = np.random.default_rng(7)
    freq_hz = 0.030  # 30 mHz

    for t in range(T):
        time_s = t * dt_s
        dy = 0.08 * t
        dx = -0.07 * t
        c0 = np.full((Z, H, W), 95.0, dtype=np.float32)
        c1 = np.full((Z, H, W), 95.0, dtype=np.float32)
        w0 = 90.0 * np.sin(2.0 * np.pi * freq_hz * time_s)
        w1 = 65.0 * np.sin(2.0 * np.pi * freq_hz * (time_s + 1.5))
        c0[cell] += 420.0 + w0
        c1[cell] += 260.0 + w1
        if dy != 0.0 or dx != 0.0:
            c0 = 95.0 + ndi.shift(c0 - 95.0, (0.0, dy, dx), order=1, mode="nearest")
            c1 = 95.0 + ndi.shift(c1 - 95.0, (0.0, dy, dx), order=1, mode="nearest")
        c0 = np.clip(c0 + rng.normal(0.0, 2.0, size=c0.shape), 0, 65535).astype(np.uint16)
        c1 = np.clip(c1 + rng.normal(0.0, 2.0, size=c1.shape), 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(root / f"S000_t{t:06d}_V000_R0000_X000_Y000_C01_I0_D1_P00006.tif"), c0)
        tifffile.imwrite(str(root / f"S000_t{t:06d}_V000_R0000_X000_Y000_C02_I0_D1_P00006.tif"), c1)
    return root


def _await_condition(app, pred, timeout_s: float = 20.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        app.processEvents()
        if pred():
            for _ in range(5):
                app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("Timed out awaiting SpectralWidget 3D worker completion")


def test_5d_spim_load_inspector_and_3d_tools(tmp_path):
    from napari._qt.qt_event_loop import get_qapp
    from cellstream.io import load_zarr, write_to_zarr

    app = get_qapp()
    spim_dir = _make_synthetic_spim_dir(tmp_path / "spim_syn")

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    tools3d_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. Load volumetric SPIM folder cleanly
        lyr = sw.load_volumetric_stream(str(spim_dir), auto_crop_tissue=True, pool_xy=1)
        assert lyr is not None
        assert lyr.data.ndim == 5
        assert lyr.data.shape[0] == 24 and lyr.data.shape[1] == 6 and lyr.data.shape[2] == 2
        assert len(lyr.scale) == 5

        # 2. 5D Pixel Inspector at center Z=2
        vm.layers.selection.active = lyr
        vm.dims.set_current_step(1, 2)
        cx, cy = lyr.data.shape[-2] // 2, lyr.data.shape[-1] // 2
        sw.process_pixel(lyr, cx, cy, z=2)
        assert sw._axes is not None and sw._axes.shape == (3, 2)
        assert "mHz" in sw._axes[1, 0].get_xlabel()

        # 3. 3D Z-Stack Registration widget (dispatched automatically by SpectralWidget)
        tools3d_mod.register_3d_widget.temporal_block_s.value = 10.0
        tools3d_mod.register_3d_widget.use_gpu.value = False
        tools3d_mod.register_3d_widget()
        _await_condition(app, lambda: "spim_syn_reg3d" in [l.name for l in vm.layers])
        reg_lyr = vm.layers["spim_syn_reg3d"]
        vm.layers.selection.active = reg_lyr

        # 4. 3D Volumetric FM Barcode widget (dispatched automatically by SpectralWidget)
        tools3d_mod.volumetric_vocoder_3d_widget.min_freq_mhz.value = 15.0
        tools3d_mod.volumetric_vocoder_3d_widget.max_freq_mhz.value = 50.0
        tools3d_mod.volumetric_vocoder_3d_widget.z_thresh.value = 2.0
        tools3d_mod.volumetric_vocoder_3d_widget.z_slab_size.value = 3
        tools3d_mod.volumetric_vocoder_3d_widget.use_gpu.value = False
        tools3d_mod.volumetric_vocoder_3d_widget()
        _await_condition(app, lambda: "3D_FM_slices" in [l.name for l in vm.layers])
        for expected in ("3D_structural", "3D_z_score", "3D_freq_mhz", "3D_domains", "3D_FM_slices"):
            assert expected in [l.name for l in vm.layers]

        # Verify Vocoder_3D_Result_1 in Results History serializes cleanly to Zarr
        voc_data = next(v for v in sw.results_dict.values() if isinstance(v, dict) and "freq_mhz" in v)
        out_zarr = tmp_path / "voc3d.zarr"
        write_to_zarr(voc_data, str(out_zarr))
        loaded_z = load_zarr(str(out_zarr))
        assert "freq_mhz" in loaded_z and "masks_3d" in loaded_z

        # 5. 3D Raycast & Turntable widget (dispatched automatically by SpectralWidget)
        tools3d_mod.raycast_3d_widget.render_mode.value = "cutaway_turntable"
        tools3d_mod.raycast_3d_widget.turntable_frames.value = 12
        tools3d_mod.raycast_3d_widget.z_min.value = 2.0
        tools3d_mod.raycast_3d_widget.max_grid_size.value = 48
        tools3d_mod.raycast_3d_widget()
        _await_condition(app, lambda: "3D_Raycast_cutaway_turntable" in [l.name for l in vm.layers])
        ray_lyr = vm.layers["3D_Raycast_cutaway_turntable"]
        assert ray_lyr.rgb is True and ray_lyr.data.shape[0] == 12 and ray_lyr.data.ndim == 4

        # 6. 3D Cutaway Wave Playback widget — even after removing 5D layers (verifying cache fallback!)
        for lyr_5d in [l for l in list(vm.layers) if np.asarray(l.data).ndim == 5]:
            vm.layers.remove(lyr_5d)

        tools3d_mod.wave_cutaway_3d_widget.wave_mode.value = "fm_wave_cutaway"
        tools3d_mod.wave_cutaway_3d_widget.wave_channel.value = 0
        tools3d_mod.wave_cutaway_3d_widget.start_frame.value = 0
        tools3d_mod.wave_cutaway_3d_widget.num_frames.value = 4
        tools3d_mod.wave_cutaway_3d_widget.frame_stride.value = 1
        tools3d_mod.wave_cutaway_3d_widget.subframe_interp.value = 2
        tools3d_mod.wave_cutaway_3d_widget.z_min.value = 2.0
        tools3d_mod.wave_cutaway_3d_widget.max_grid_size.value = 48
        tools3d_mod.wave_cutaway_3d_widget.use_gpu.value = False
        tools3d_mod.wave_cutaway_3d_widget()
        _await_condition(app, lambda: "3D_Cutaway_FM_MinD_Waves" in [l.name for l in vm.layers])
        fm_wave_lyr = vm.layers["3D_Cutaway_FM_MinD_Waves"]
        assert fm_wave_lyr.rgb is True and fm_wave_lyr.data.shape[0] == 7 and fm_wave_lyr.data.dtype == np.uint8

        tools3d_mod.wave_cutaway_3d_widget.wave_mode.value = "responder_wave_cutaway"
        tools3d_mod.wave_cutaway_3d_widget.wave_channel.value = 1
        tools3d_mod.wave_cutaway_3d_widget.wave_cmap.value = "coolwarm_heated"
        tools3d_mod.wave_cutaway_3d_widget.start_frame.value = -1
        tools3d_mod.wave_cutaway_3d_widget.num_frames.value = 4
        tools3d_mod.wave_cutaway_3d_widget.frame_stride.value = 2
        tools3d_mod.wave_cutaway_3d_widget.subframe_interp.value = 1
        tools3d_mod.wave_cutaway_3d_widget()
        _await_condition(app, lambda: "3D_Cutaway_ERK_Waves" in [l.name for l in vm.layers])
        resp_wave_lyr = vm.layers["3D_Cutaway_ERK_Waves"]
        assert resp_wave_lyr.rgb is True and resp_wave_lyr.data.shape[0] == 4 and resp_wave_lyr.data.dtype == np.uint8
    finally:
        sw.close()
