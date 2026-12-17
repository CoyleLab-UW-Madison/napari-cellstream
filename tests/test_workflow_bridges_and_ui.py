"""UI and integration tests for `SpectralWidget` loading, band syncing, progress ETA, and telemetry."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import napari.viewer
import numpy as np
import tifffile

import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
import napari_cellstream._stft_widget as stft_mod
from napari.components import ViewerModel
from napari_cellstream.spectral_analyzer import SpectralWidget, build_pipeline_toml_for_result


def _await_condition(app, pred, timeout_s: float = 25.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        app.processEvents()
        if pred():
            for _ in range(5):
                app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("Timed out awaiting background worker completion")


def _write_4d_synthetic_ome_tif(
    path: Path,
    T: int = 120,
    C: int = 2,
    H: int = 32,
    W: int = 32,
    dt_s: float = 2.0,
    freq_hz: float = 0.040,
) -> Path:
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    mask = ((yy >= 6) & (yy < 26) & (xx >= 6) & (xx < 26)).astype(np.float32)
    sig0 = 180.0 + 45.0 * np.sin(2.0 * np.pi * freq_hz * t)[:, None, None] * mask[None, :, :]
    sig1 = 150.0 + 35.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None, None] * mask[None, :, :]
    arr = np.stack([sig0, sig1][:C], axis=1)
    arr = np.clip(arr, 0, 65535).astype(np.uint16)
    tifffile.imwrite(
        str(path),
        arr,
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "um",
        },
    )
    return path


def _make_spim_dir(root: Path, T: int = 8, Z: int = 4, H: int = 20, W: int = 20, dt_s: float = 3.0) -> Path:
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
    for t in range(T):
        c0 = np.full((Z, H, W), 120, dtype=np.uint16)
        c0[:, 4:16, 4:16] = 400 + 40 * (t % 3)
        tifffile.imwrite(str(root / f"S000_t{t:06d}_V000_R0000_X000_Y000_C01_I0_D1_P00001.tif"), c0)
    return root


def test_smart_open_dt_sync_band_squeeze_shapes_and_toml(tmp_path):
    from napari._qt.qt_event_loop import get_qapp
    from cellstream.runner import load_job_config, resolve_job_params, run_job

    app = get_qapp()
    tif_small = _write_4d_synthetic_ome_tif(tmp_path / "syn_4d.ome.tif", T=120, C=2, H=32, W=32, dt_s=2.0)
    spim_dir = _make_spim_dir(tmp_path / "spim_auto")

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    tools3d_mod.current_viewer = lambda: vm
    long_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. Unified smart Open Movie routes 4D TIFF in-memory and SPIM folder to 5D
        assert hasattr(sw, "open_movie_button")
        assert hasattr(sw, "load_mode_combo")
        assert hasattr(sw, "dt_spin")

        lyr_4d = sw.open_smart_movie(str(tif_small), mode="Auto")
        assert isinstance(lyr_4d.data, np.ndarray) and lyr_4d.data.shape == (120, 2, 32, 32)
        assert abs(sw.dt_spin.value() - 2.0) < 1e-3

        lyr_5d = sw.open_smart_movie(str(spim_dir), mode="Auto", auto_crop_tissue=False, pool_xy=1)
        assert lyr_5d.data.ndim == 5
        assert abs(sw.dt_spin.value() - 3.0) < 1e-3

        # Re-select 4D layer and edit dt_spin live -> updates acquisition & Pixel Inspector mHz axis
        vm.layers.selection.active = lyr_4d
        app.processEvents()
        assert abs(sw.dt_spin.value() - 2.0) < 1e-3

        sw.last_layer = lyr_4d
        sw.last_x = 16
        sw.last_y = 16
        sw.process_pixel(lyr_4d, 16, 16)
        assert "mHz" in sw._axes[1, 0].get_xlabel()

        sw.dt_spin.setValue(4.0)
        app.processEvents()
        assert abs(lyr_4d.metadata["acquisition"]["dt_s"] - 4.0) < 1e-6
        assert abs(lyr_4d.metadata["acquisition"]["fs_hz"] - 0.25) < 1e-6
        # Reset back to true 2.0 s for band & transform verification
        sw.dt_spin.setValue(2.0)
        app.processEvents()

        # 2. Sync Band -> Transforms from zoomed FFT axis (25..55 mHz around 40 mHz peak)
        sw._axes[1, 0].set_xlim(25.0, 55.0)
        band = sw.sync_band_to_widgets()
        assert band is not None
        assert 24.0 <= band[0] <= 26.0 and 54.0 <= band[1] <= 56.0
        assert abs(stft_mod.stft_gui_widget.min_freq_mhz.value - band[0]) < 0.2
        assert abs(stft_mod.stft_gui_widget.max_freq_mhz.value - band[1]) < 0.2
        assert abs(cwt_mod.generate_cwt_features_widget.min_freq_mhz.value - band[0]) < 0.2
        assert abs(cwt_mod.generate_cwt_features_widget.max_freq_mhz.value - band[1]) < 0.2
        assert abs(fft_mod.fft_gui_widget.max_freq_mhz.value - band[1]) < 0.2
        assert fft_mod.fft_gui_widget.max_bin.value >= 12

        # 3a. FFT with max_freq_mhz + _attrs provenance
        vm.layers.selection.active = lyr_4d
        fft_mod.fft_gui_widget.use_gpu.value = False
        fft_mod.fft_gui_widget.return_full_spectra.value = True
        fft_mod.fft_gui_widget.max_freq_mhz.value = 60.0
        fft_mod.fft_gui_widget()
        _await_condition(app, lambda: "FFT_z_score" in [l.name for l in vm.layers])
        fft_mod.fft_gui_widget.return_full_spectra.value = False

        # 3b. CWT with use_mhz_band=True + 4D viewer squeezing (banks==1 -> 4D T,C,Y,X layer, canonical 4D ch dict)
        vm.layers.selection.active = lyr_4d
        cwt_mod.generate_cwt_features_widget.use_mhz_band.value = True
        cwt_mod.generate_cwt_features_widget.min_freq_mhz.value = 25.0
        cwt_mod.generate_cwt_features_widget.max_freq_mhz.value = 55.0
        cwt_mod.generate_cwt_features_widget.num_filter_banks.value = 1
        cwt_mod.generate_cwt_features_widget.use_gpu.value = False
        cwt_mod.generate_cwt_features_widget.blocks.value = "8"
        cwt_mod.generate_cwt_features_widget()
        _await_condition(app, lambda: "amp" in [l.name for l in vm.layers] and "freq" in [l.name for l in vm.layers])

        cwt_amp_lyr = vm.layers["amp"]
        cwt_freq_lyr = vm.layers["freq"]
        assert cwt_amp_lyr.data.ndim == 4 and cwt_amp_lyr.data.shape == (120, 2, 32, 32)
        assert tuple(float(x) for x in cwt_amp_lyr.scale) == (1.0, 1.0, 1.0, 1.0)
        med_f = float(np.median(cwt_freq_lyr.data[:, 0, 10:22, 10:22]))
        assert 25.0 <= med_f <= 56.0

        # Canonical results_dict still preserves (T, 1, Y, X) per channel
        cwt_entry = next(
            (v for k, v in sw.results_dict.items() if isinstance(v, dict) and (v.get("_attrs") or {}).get("job_type") == "cwt"),
            None,
        )
        assert cwt_entry is not None
        assert cwt_entry[0]["amp"].shape == (120, 1, 32, 32)

        # 3c. STFT with banks==1 -> 4D viewer layer (T_out, C, Y, X) with hop scale
        vm.layers.selection.active = lyr_4d
        stft_mod.stft_gui_widget.n_fft.value = 32
        stft_mod.stft_gui_widget.hop_length.value = 4
        stft_mod.stft_gui_widget.min_freq_mhz.value = 20.0
        stft_mod.stft_gui_widget.max_freq_mhz.value = 60.0
        stft_mod.stft_gui_widget.use_gpu.value = False
        stft_mod.stft_gui_widget()
        _await_condition(app, lambda: "stft_freq" in [l.name for l in vm.layers])
        stft_freq_lyr = vm.layers["stft_freq"]
        assert stft_freq_lyr.data.ndim == 4 and stft_freq_lyr.data.shape[1] == 2
        assert tuple(float(x) for x in stft_freq_lyr.scale) == (4.0, 1.0, 1.0, 1.0)

        # 4. Grab Bounds from Shapes rectangle inside Extract Stream ROI
        vm.layers.selection.active = lyr_4d
        rect = np.array([[6.0, 8.0], [6.0, 24.0], [22.0, 24.0], [22.0, 8.0]], dtype=np.float32)
        vm.add_shapes([rect], shape_type="rectangle", name="TestROI")
        bounds = long_mod.grab_roi_bounds(viewer=vm, widget=long_mod.extract_stream_roi_widget)
        assert bounds == (6, 22, 8, 24)
        assert long_mod.extract_stream_roi_widget.y_start.value == 6
        assert long_mod.extract_stream_roi_widget.y_end.value == 22
        assert long_mod.extract_stream_roi_widget.x_start.value == 8
        assert long_mod.extract_stream_roi_widget.x_end.value == 24

        # 5. Export .toml for FFT, CWT, and STFT and validate with cellstream.runner dry-run
        for ti in range(sw.results_tree.topLevelItemCount()):
            item = sw.results_tree.topLevelItem(ti)
            rname = item.text(0)
            if not any(rname.startswith(pfx) for pfx in ("FFT_Result", "CWT_Result", "STFT_Result")):
                continue
            rdata = sw.results_dict[id(item)]
            toml_str = build_pipeline_toml_for_result(rname, rdata, fallback_source_path=str(tif_small))
            toml_path = tmp_path / f"{rname.split(' ')[0]}.toml"
            toml_path.write_text(toml_str, encoding="utf-8")

            cfg = load_job_config(toml_path)
            defaults = cfg.get("defaults", {})
            prev_out = None
            for job in cfg["jobs"]:
                jt, jm, rp = resolve_job_params(job, defaults, previous_output=prev_out)
                prev_out = run_job(jt, jm, rp, dry_run=True)
    finally:
        sw.close()


def test_lazy_uint16_stream_gui_widgets_end_to_end(tmp_path):
    """Ensure uint16 LazyMovieStream works directly in FFT, CWT, STFT, Hilbert, and FIR GUI widgets."""
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    tif_lazy = _write_4d_synthetic_ome_tif(tmp_path / "lazy_uint16.ome.tif", T=48, C=2, H=24, W=24, dt_s=2.0)

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        lyr = sw.load_lazy_stream(str(tif_lazy))
        assert getattr(lyr.data, "is_lazy", False) is True
        assert lyr.data.dtype == np.uint16

        vm.layers.selection.active = lyr
        fft_mod.fft_gui_widget.use_gpu.value = False
        fft_mod.fft_gui_widget.return_full_spectra.value = True
        fft_mod.fft_gui_widget.query_carrier_peaks.value = False
        fft_mod.fft_gui_widget.normalize_histogram.value = True
        fft_mod.fft_gui_widget.downsample_by.value = 1.0
        fft_mod.fft_gui_widget.max_freq_mhz.value = 0.0
        fft_mod.fft_gui_widget.max_bin.value = 12
        fft_mod.fft_gui_widget()
        _await_condition(app, lambda: "FFT_z_score" in [l.name for l in vm.layers])
        assert vm.layers["FFT_z_score"].data.shape == (12, 2, 24, 24)
        fft_mod.fft_gui_widget.return_full_spectra.value = False
        fft_mod.fft_gui_widget.query_carrier_peaks.value = True

        # Clean None return / cancel must not fail handlers
        assert sw.handle_fft_result(None) is None
        assert sw.handle_cwt_result(None) is None
        assert sw.handle_stft_result(None) is None
        assert sw.handle_image_tool_result(None, "FFT") is None
        ok_huge, _ = tools_mod.resolve_ram_budget_or_prompt("FFT", 1024.0 * (1024**3), None)
        assert ok_huge is False

        vm.layers.selection.active = lyr
        cwt_mod.generate_cwt_features_widget.use_mhz_band.value = False
        cwt_mod.generate_cwt_features_widget.min_scale.value = 2
        cwt_mod.generate_cwt_features_widget.max_scale.value = 10
        cwt_mod.generate_cwt_features_widget.num_filter_banks.value = 1
        cwt_mod.generate_cwt_features_widget.downsample_by.value = 1.0
        cwt_mod.generate_cwt_features_widget.blocks.value = "4"
        cwt_mod.generate_cwt_features_widget.use_gpu.value = False
        cwt_mod.generate_cwt_features_widget()
        _await_condition(app, lambda: "amp" in [l.name for l in vm.layers])
        assert vm.layers["amp"].data.shape == (48, 2, 24, 24)

        vm.layers.selection.active = lyr
        stft_mod.stft_gui_widget.n_fft.value = 16
        stft_mod.stft_gui_widget.hop_length.value = 4
        stft_mod.stft_gui_widget.downsample_by.value = 1.0
        stft_mod.stft_gui_widget.use_gpu.value = False
        stft_mod.stft_gui_widget()
        _await_condition(app, lambda: "stft_amp" in [l.name for l in vm.layers])

        vm.layers.selection.active = lyr
        tools_mod.hilbert_transform_widget.normalize_histogram.value = True
        tools_mod.hilbert_transform_widget()
        _await_condition(app, lambda: any("Hilbert" in l.name for l in vm.layers))

        vm.layers.selection.active = lyr
        tools_mod.fir_filter_widget.window_size.value = 11
        tools_mod.fir_filter_widget()
        _await_condition(app, lambda: any("FIR" in l.name for l in vm.layers))

        # Test image_registration_widget WAVE_SAFE <-> RIGID_BODY toggle and execution on LazyMovieStream
        reg_w = tools_mod.image_registration_widget
        reg_w.registration_mode.value = "RIGID_BODY"
        app.processEvents()
        assert reg_w.reference_mode.enabled is True
        assert reg_w.temporal_block_s.enabled is False
        assert abs(float(reg_w.downsample_factor.value) - 0.25) < 1e-4

        reg_w.registration_mode.value = "WAVE_SAFE"
        app.processEvents()
        assert reg_w.reference_mode.enabled is False
        assert reg_w.temporal_block_s.enabled is True
        assert reg_w.upsample_factor.enabled is True
        assert abs(float(reg_w.downsample_factor.value) - 1.0) < 1e-4

        vm.layers.selection.active = lyr
        reg_w.use_gpu.value = False
        reg_w()
        _await_condition(app, lambda: f"{lyr.name}_reg" in [l.name for l in vm.layers])
        reg_lyr = vm.layers[f"{lyr.name}_reg"]
        assert reg_lyr.data.shape == (48, 2, 24, 24)
        assert abs(reg_lyr.metadata["acquisition"]["dt_s"] - 2.0) < 1e-6
        assert reg_lyr.metadata["acquisition"]["registration_mode"] == "WAVE_SAFE"
    finally:
        sw.close()


def test_pixel_inspector_all_wavelets_without_ssqueezepy(tmp_path):
    import sys
    from unittest.mock import patch
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream.spectral_analyzer import WAVELET_PARAMS

    app = get_qapp()
    tif_small = _write_4d_synthetic_ome_tif(
        tmp_path / "syn_wavelets.ome.tif", T=96, C=2, H=20, W=20, dt_s=2.0
    )

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm

    with patch.dict(sys.modules, {"ssqueezepy": None, "ssqueezepy.experimental": None}):
        sw = SpectralWidget(vm, use_gpu=False)
        try:
            lyr = sw.open_smart_movie(str(tif_small), mode="Auto")
            vm.layers.selection.active = lyr
            sw.last_layer = lyr
            sw.last_x = 10
            sw.last_y = 10

            for wname in WAVELET_PARAMS:
                sw.wavelet_combo.setCurrentText(wname)
                app.processEvents()
                sw.process_pixel(lyr, 10, 10)
                assert len(sw.cwt_magnitudes) == 2
                assert np.all(np.isfinite(sw.cwt_magnitudes[0]))
                assert f"CWT: {wname}" in sw._axes[2, 0].get_title()
        finally:
            sw.close()


def test_bidirectional_freq_toggle_greyout_and_multistage_eta_progress(tmp_path):
    from napari._qt.qt_event_loop import get_qapp
    from napari._qt.widgets.qt_progress_bar import QtLabeledProgressBar

    app = get_qapp()
    tif_small = _write_4d_synthetic_ome_tif(
        tmp_path / "syn_toggle.ome.tif", T=100, C=2, H=20, W=20, dt_s=2.0
    )  # fs_hz = 0.5 Hz -> Nyquist = 250 mHz

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        lyr = sw.open_smart_movie(str(tif_small), mode="Auto")
        vm.layers.selection.active = lyr
        sw.fft_group.setChecked(True)
        sw.cwt_group.setChecked(True)
        sw.stft_group.setChecked(True)
        sw._sync_dt_spin_from_active_layer()
        app.processEvents()

        # --- 1. FFT toggle grey-out & bidirectional auto-population ---
        fft_mod.fft_gui_widget.use_mhz_band.value = False
        app.processEvents()
        assert fft_mod.fft_gui_widget.max_bin.enabled is True
        assert fft_mod.fft_gui_widget.max_freq_mhz.enabled is False
        fft_mod.fft_gui_widget.max_bin.value = 11  # (11 - 1) * 0.5 * 1000 / 100 = 50.0 mHz
        app.processEvents()
        assert abs(float(fft_mod.fft_gui_widget.max_freq_mhz.value) - 50.0) < 0.5

        fft_mod.fft_gui_widget.use_mhz_band.value = True
        app.processEvents()
        assert fft_mod.fft_gui_widget.max_freq_mhz.enabled is True
        assert fft_mod.fft_gui_widget.max_bin.enabled is False
        fft_mod.fft_gui_widget.max_freq_mhz.value = 100.0  # -> ~21 bins
        app.processEvents()
        assert 20 <= int(fft_mod.fft_gui_widget.max_bin.value) <= 22

        # --- 2. CWT toggle grey-out & bidirectional auto-population ---
        cwt_mod.generate_cwt_features_widget.use_mhz_band.value = False
        app.processEvents()
        assert cwt_mod.generate_cwt_features_widget.min_scale.enabled is True
        assert cwt_mod.generate_cwt_features_widget.max_scale.enabled is True
        assert cwt_mod.generate_cwt_features_widget.min_freq_mhz.enabled is False
        assert cwt_mod.generate_cwt_features_widget.max_freq_mhz.enabled is False
        cwt_mod.generate_cwt_features_widget.min_scale.value = 40
        cwt_mod.generate_cwt_features_widget.max_scale.value = 100
        app.processEvents()
        f_lo = float(cwt_mod.generate_cwt_features_widget.min_freq_mhz.value)
        f_hi = float(cwt_mod.generate_cwt_features_widget.max_freq_mhz.value)
        assert 0.5 < f_lo < f_hi <= 250.0

        cwt_mod.generate_cwt_features_widget.use_mhz_band.value = True
        app.processEvents()
        assert cwt_mod.generate_cwt_features_widget.min_freq_mhz.enabled is True
        assert cwt_mod.generate_cwt_features_widget.max_freq_mhz.enabled is True
        assert cwt_mod.generate_cwt_features_widget.min_scale.enabled is False
        assert cwt_mod.generate_cwt_features_widget.max_scale.enabled is False
        cwt_mod.generate_cwt_features_widget.min_freq_mhz.value = 20.0
        cwt_mod.generate_cwt_features_widget.max_freq_mhz.value = 60.0
        app.processEvents()
        assert int(cwt_mod.generate_cwt_features_widget.min_scale.value) < int(
            cwt_mod.generate_cwt_features_widget.max_scale.value
        )

        # --- 3. STFT toggle grey-out & bidirectional auto-population ---
        stft_mod.stft_gui_widget.n_fft.value = 100
        stft_mod.stft_gui_widget.use_mhz_band.value = True
        stft_mod.stft_gui_widget.min_freq_mhz.value = 20.0
        stft_mod.stft_gui_widget.max_freq_mhz.value = 80.0
        app.processEvents()
        assert stft_mod.stft_gui_widget.min_freq_mhz.enabled is True
        assert stft_mod.stft_gui_widget.min_bin.enabled is False
        assert int(stft_mod.stft_gui_widget.min_bin.value) == 4
        assert 16 <= int(stft_mod.stft_gui_widget.max_bin.value) <= 17

        stft_mod.stft_gui_widget.use_mhz_band.value = False
        app.processEvents()
        assert stft_mod.stft_gui_widget.min_bin.enabled is True
        assert stft_mod.stft_gui_widget.min_freq_mhz.enabled is False
        stft_mod.stft_gui_widget.min_bin.value = 6
        stft_mod.stft_gui_widget.max_bin.value = 21
        app.processEvents()
        assert abs(float(stft_mod.stft_gui_widget.min_freq_mhz.value) - 30.0) < 0.5
        assert abs(float(stft_mod.stft_gui_widget.max_freq_mhz.value) - 100.0) < 0.5

        # --- 4. Multi-stage QtLabeledProgressBar reset + remaining blocks + ETA ---
        dummy_owner = type("_DummyOwner", (), {"_abort_flag": False})()
        pbar, emitter, MockTqdm = tools_mod._setup_progress(
            dummy_owner, description="Computing GPU STFT blocks"
        )
        qt_bar = QtLabeledProgressBar(prog=pbar)
        pbar.events.value.connect(qt_bar._set_value)
        pbar.events.description.connect(qt_bar._set_description)
        pbar.events.eta.connect(qt_bar._set_eta)
        pbar.events.total.connect(qt_bar._set_total)
        try:
            # Stage 1: reading 361 lazy frames
            emitter.stage_signal.emit("Reading movie frames", 361)
            emitter.update_signal.emit(361)
            app.processEvents()
            assert qt_bar.qt_progress_bar.maximum() == 361
            assert qt_bar.qt_progress_bar.value() == 361

            # Stage 2: STFT blocks must reset cleanly to 0/406 (never overflow to 767!)
            mq = MockTqdm(range(406), desc="Computing GPU STFT blocks")
            app.processEvents()
            assert qt_bar.qt_progress_bar.maximum() == 406
            assert qt_bar.qt_progress_bar.value() == 0
            assert "406 left" in qt_bar.eta_label.text()

            time.sleep(0.02)
            mq.update(106)
            app.processEvents()
            assert qt_bar.qt_progress_bar.value() == 106
            eta_txt = qt_bar.eta_label.text()
            assert "106/406" in eta_txt
            assert "300 left, 26%" in eta_txt
            assert eta_txt.endswith("left")
        finally:
            qt_bar.close()
            pbar.close()
    finally:
        sw.close()


def test_hardware_telemetry_footer_cuda_mps_cpu_and_no_popup():
    from unittest.mock import patch
    from napari._qt.qt_event_loop import get_qapp
    import napari_cellstream._plugin as plugin_mod

    app = get_qapp()
    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    # 1. make_spectral_widget launches without blocking QMessageBox popup
    plugin_mod._USE_GPU = None
    sw = plugin_mod.make_spectral_widget(vm)
    try:
        assert hasattr(sw, "telemetry_bar")
        assert hasattr(sw, "accel_status_btn")
        assert hasattr(sw, "mem_status_label")
        assert "RAM" in sw.mem_status_label.text()

        # 2. Simulate Apple Silicon (MPS) active -> toggle off -> toggle back on
        fake_mps_on = {
            "cuda_available": False,
            "cuda_device_name": None,
            "mps_available": True,
            "mps_device_name": "Apple Silicon GPU",
            "has_gpu": True,
            "active_backend": "mps",
            "vram_used_bytes": None,
            "vram_total_bytes": None,
            "mps_allocated_bytes": int(1.25 * (1024**3)),
            "ram_used_bytes": int(10.0 * (1024**3)),
            "ram_total_bytes": int(24.0 * (1024**3)),
            "ram_avail_bytes": int(14.0 * (1024**3)),
            "ram_percent": 41.7,
            "torch_version": "2.x",
        }
        fake_mps_off = dict(fake_mps_on, active_backend="cpu")

        with patch(
            "cellstream.utils.query_hardware_telemetry",
            side_effect=lambda use_gpu=True: fake_mps_on if use_gpu else fake_mps_off,
        ):
            sw.set_gpu_enabled(True)
            app.processEvents()
            assert "MPS" in sw.accel_status_btn.text()
            assert "CUDA ✗  MPS ✓" in sw.mem_status_label.text()
            assert "MPS 1.2 GB" in sw.mem_status_label.text()
            assert sw.fft_gui.use_gpu.value is True
            assert sw.cwt_gui.use_gpu.value is True
            assert sw.stft_gui.use_gpu.value is True

            # Click pill -> toggles GPU off across all widgets
            sw.toggle_gpu_mode()
            app.processEvents()
            assert "CPU Mode (MPS off)" in sw.accel_status_btn.text()
            assert sw.fft_gui.use_gpu.value is False
            assert sw.cwt_gui.use_gpu.value is False
            assert sw.stft_gui.use_gpu.value is False

        # 3. Simulate CPU-only machine -> red CPU Only indicator & Free Cache hidden
        fake_cpu_only = dict(
            fake_mps_off,
            mps_available=False,
            has_gpu=False,
            mps_allocated_bytes=None,
        )
        with patch("cellstream.utils.query_hardware_telemetry", return_value=fake_cpu_only):
            sw.set_gpu_enabled(True)
            app.processEvents()
            assert sw.use_gpu is False
            assert sw.accel_status_btn.text() == "● CPU Only"
            assert sw.free_cache_btn.isVisible() is False
    finally:
        sw.close()


def test_cwt_and_stft_progressive_disclosure_lock_in_ui():
    from napari._qt.qt_event_loop import get_qapp
    import napari_cellstream._plugin as plugin_mod
    from cellstream.cwt.utils import generate_cwt_image_cellstreams

    app = get_qapp()
    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    sw = plugin_mod.make_spectral_widget(vm)
    try:
        sw.show()
        for tool_lbl, w in (("CWT Features", sw.cwt_gui), ("STFT Features", sw.stft_gui)):
            sw.select_tool("Spectral", tool_lbl)
            w.return_lock_in.value = False
            app.processEvents()
            assert w.lock_in_phase_mode.visible is False
            assert w.lock_in_smooth_frames.visible is False
            assert w.return_lock_in_phase.visible is False
            assert w.lock_in_phase_mode.enabled is False

            w.return_lock_in.value = True
            app.processEvents()
            assert w.lock_in_phase_mode.visible is True
            assert w.lock_in_smooth_frames.visible is True
            assert w.return_lock_in_phase.visible is True
            assert w.lock_in_phase_mode.enabled is True

            w.return_lock_in.value = False
            app.processEvents()
            assert w.lock_in_phase_mode.visible is False
            assert w.lock_in_phase_mode.enabled is False

        # Verify _process_cwt_result adds lock_in & twilight lock_in_phase layers cleanly
        t_ax = np.linspace(0, 2 * np.pi * 4, 48, dtype=np.float32)
        ch0 = np.broadcast_to(np.cos(t_ax)[:, None, None], (48, 8, 8)).copy()
        ch1 = np.broadcast_to(np.cos(t_ax + 0.6)[:, None, None], (48, 8, 8)).copy()
        mov = np.stack([ch0, ch1], axis=1)
        res = generate_cwt_image_cellstreams(
            mov,
            min_scale=10,
            max_scale=90,
            blocks=1,
            normalize_histogram=False,
            carrier_channel=0,
            channel_outputs={0: ["amp", "lock_in", "lock_in_phase"], 1: ["amp", "lock_in", "lock_in_phase"]},
        )
        sw._process_cwt_result(res)
        layer_names = [lyr.name for lyr in vm.layers]
        assert "lock_in" in layer_names
        assert "lock_in_phase" in layer_names
        assert vm.layers["lock_in_phase"].colormap.name == "twilight"
    finally:
        sw.close()


def test_fm_auto_segment_2d_widget_sync_layers_and_toml_execution(tmp_path):
    from napari._qt.qt_event_loop import get_qapp
    from napari.layers import Labels
    from cellstream.runner import load_job_config, resolve_job_params, run_job

    app = get_qapp()

    # Build a synthetic 2-channel 4D movie with two touching cells at distinct FM frequencies (25 vs 45 mHz)
    T, H, W, dt_s = 120, 40, 40, 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    c1 = ((yy - 20.0) ** 2 + (xx - 13.0) ** 2) <= 6.5**2
    c2 = ((yy - 20.0) ** 2 + (xx - 26.0) ** 2) <= 6.5**2
    rng = np.random.default_rng(7)
    ch0 = np.full((T, H, W), 200.0, dtype=np.float32) + rng.normal(0.0, 2.0, size=(T, H, W)).astype(np.float32)
    ch1 = np.full((T, H, W), 180.0, dtype=np.float32) + rng.normal(0.0, 2.0, size=(T, H, W)).astype(np.float32)
    ch0[:, c1] += 55.0 * np.sin(2.0 * np.pi * 0.025 * t)[:, None]
    ch1[:, c1] += 40.0 * np.cos(2.0 * np.pi * 0.025 * t)[:, None]
    ch0[:, c2] += 55.0 * np.sin(2.0 * np.pi * 0.045 * t)[:, None]
    ch1[:, c2] += 40.0 * np.sin(2.0 * np.pi * 0.045 * t)[:, None]
    arr = np.clip(np.stack([ch0, ch1], axis=1), 0, 65535).astype(np.uint16)

    tif_fm = tmp_path / "two_touching_fm.ome.tif"
    tifffile.imwrite(
        str(tif_fm),
        arr,
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 1.0,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 1.0,
            "PhysicalSizeYUnit": "um",
        },
    )

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        assert "FM Auto-Segment (2D)" in [
            sw.image_tools_combo.itemText(i) for i in range(sw.image_tools_combo.count())
        ]
        lyr = sw.open_smart_movie(str(tif_fm), mode="Auto")
        vm.layers.selection.active = lyr

        # Sync Band -> Transforms populates fm_segment_gui band bounds
        sw.last_layer = lyr
        sw.last_x = 13
        sw.last_y = 20
        sw.process_pixel(lyr, 13, 20)
        sw._axes[1, 0].set_xlim(15.0, 60.0)
        band = sw.sync_band_to_widgets()
        assert band is not None
        assert abs(float(sw.fm_segment_gui.min_freq_mhz.value) - band[0]) < 0.2
        assert abs(float(sw.fm_segment_gui.max_freq_mhz.value) - band[1]) < 0.2

        # Run 2D FM Auto-Segment widget
        vm.layers.selection.active = lyr
        sw.fm_segment_gui.carrier_channel.value = 0
        sw.fm_segment_gui.z_thresh.value = "auto"
        sw.fm_segment_gui.freq_cliff_mhz.value = "auto"
        sw.fm_segment_gui.min_area_px.value = "auto"
        sw.fm_segment_gui.extract_cell_stats.value = True
        sw.fm_segment_gui.use_gpu.value = False
        sw.fm_segment_gui()

        _await_condition(
            app,
            lambda: any(l.name.startswith("FM_Auto_Masks") for l in vm.layers)
            and any(l.name.startswith("FM_Barcode_RGB") for l in vm.layers),
        )

        mask_lyr = next(l for l in vm.layers if l.name.startswith("FM_Auto_Masks"))
        rgb_lyr = next(l for l in vm.layers if l.name.startswith("FM_Barcode_RGB"))
        assert isinstance(mask_lyr, Labels)
        assert mask_lyr.data.shape == (H, W)
        assert rgb_lyr.data.shape == (H, W, 3) and rgb_lyr.data.dtype == np.uint8

        # Two touching cells must get distinct labels
        lbl1 = int(mask_lyr.data[20, 13])
        lbl2 = int(mask_lyr.data[20, 26])
        assert lbl1 > 0 and lbl2 > 0 and lbl1 != lbl2
        assert len(np.unique(mask_lyr.data)) - 1 == 2

        # Results tree contains FM_Auto_Segment entry with cells_df (nested under Workspace Root)
        fm_item = None
        for ti in range(sw.results_tree.topLevelItemCount()):
            it = sw.results_tree.topLevelItem(ti)
            if it.text(0).startswith("FM_Auto_Segment"):
                fm_item = it
                break
            for ci in range(it.childCount()):
                ch = it.child(ci)
                if ch.text(0).startswith("FM_Auto_Segment"):
                    fm_item = ch
                    break
            if fm_item is not None:
                break
        assert fm_item is not None
        fm_rdata = sw.results_dict[id(fm_item)]
        assert "cells_df" in fm_rdata
        cells_df = fm_rdata["cells_df"]
        assert len(cells_df) == 2
        freqs_sorted = sorted(float(x) for x in cells_df["freq_mhz_mean"].values)
        assert abs(freqs_sorted[0] - 25.0) < 2.0
        assert abs(freqs_sorted[1] - 45.0) < 2.0
        assert "ch1_dphi_deg" in cells_df.columns

        # Export TOML and execute end-to-end via cellstream.runner (not just dry-run!)
        toml_str = build_pipeline_toml_for_result(fm_item.text(0), fm_rdata, fallback_source_path=str(tif_fm))
        out_dir = tmp_path / "fm_toml_out"
        toml_str = toml_str.replace("./outputs/cellstream_pipeline", str(out_dir))
        toml_path = tmp_path / "fm_export.toml"
        toml_path.write_text(toml_str, encoding="utf-8")

        cfg = load_job_config(toml_path)
        defaults = cfg.get("defaults", {})
        prev_out = None
        for job in cfg["jobs"]:
            jt, jm, rp = resolve_job_params(job, defaults, previous_output=prev_out)
            prev_out = run_job(jt, jm, rp, dry_run=False)

        assert (out_dir / "auto_masks" / f"{tif_fm.stem}_fm_masks.tif").exists()
        assert any(out_dir.glob("fft_summary.*"))
    finally:
        sw.close()


def test_fm_auto_segment_timeseries_and_lap_tracker_ui(tmp_path):
    """Test progressive-disclosure Time-Resolved FM Masks + LAP Tracker controls and 4D (T, 1, Y, X) overlay."""
    from napari._qt.qt_event_loop import get_qapp
    from napari.layers import Labels, Tracks

    app = get_qapp()
    T, C, H, W = 160, 2, 40, 40
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(19)
    arr = rng.normal(200.0, 2.5, size=(T, C, H, W)).astype(np.float32)

    for ti in range(T):
        frac = ti / float(max(1, T - 1))
        ma = ((yy - 12.0) ** 2 + (xx - (10.0 + 8.0 * frac)) ** 2) <= 4.2**2
        mb = ((yy - 28.0) ** 2 + (xx - (30.0 - 8.0 * frac)) ** 2) <= 4.2**2
        va = 60.0 * np.sin(2.0 * np.pi * 0.022 * float(t[ti]))
        vb = 60.0 * np.sin(2.0 * np.pi * 0.044 * float(t[ti]))
        arr[ti, 0, ma] += va
        arr[ti, 1, ma] += 0.7 * va
        arr[ti, 0, mb] += vb
        arr[ti, 1, mb] += 0.7 * vb

    tif_ts = tmp_path / "migrating_fm_4d.ome.tif"
    tifffile.imwrite(
        str(tif_ts),
        np.clip(arr, 0, 65535).astype(np.uint16),
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 1.0,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 1.0,
            "PhysicalSizeYUnit": "um",
        },
    )

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. Verify progressive-disclosure visibility toggling inside the active FM Auto-Segment panel
        sw.show()
        sw.select_tool("Masks & Aggregate", "FM Auto-Segment (2D)")
        app.processEvents()

        gui = sw.fm_segment_gui
        gui.time_resolved.value = False
        app.processEvents()
        assert gui.window_frames.visible is False
        assert gui.step_frames.visible is False
        assert gui.track_lap.visible is False
        assert gui.max_disp_px.visible is False
        assert gui.max_df_mhz.visible is False

        gui.time_resolved.value = True
        gui.track_lap.value = False
        app.processEvents()
        assert gui.window_frames.visible is True
        assert gui.step_frames.visible is True
        assert gui.track_lap.visible is True
        assert gui.max_disp_px.visible is False
        assert gui.coalesce_nodal_splits.visible is False

        gui.track_lap.value = True
        app.processEvents()
        assert gui.max_disp_px.visible is True
        assert gui.max_df_mhz.visible is True
        assert gui.max_gap_windows.visible is True
        assert gui.min_track_windows.visible is True
        assert gui.coalesce_nodal_splits.visible is True

        # 2. Load 4D movie and run untracked timeseries FM masks
        lyr = sw.open_smart_movie(str(tif_ts), mode="Auto")
        vm.layers.selection.active = lyr

        gui.carrier_channel.value = 0
        gui.min_freq_mhz.value = 10.0
        gui.max_freq_mhz.value = 75.0
        gui.z_thresh.value = "4.0"
        gui.min_area_px.value = "12"
        gui.window_frames.value = 64
        gui.step_frames.value = 32
        gui.track_lap.value = False
        gui.use_gpu.value = False
        gui()

        _await_condition(
            app,
            lambda: any(l.name.startswith("FM_Timeseries_Masks") for l in vm.layers),
        )
        untracked_lyr = next(l for l in vm.layers if l.name.startswith("FM_Timeseries_Masks"))
        assert isinstance(untracked_lyr, Labels)
        # 4D (T, C, Y, X) movie -> (T, 1, Y, X) Labels layer aligned with T axis
        assert untracked_lyr.data.shape == (T, 1, H, W)

        # 3. Re-select active movie, enable LAP tracking, and run tracked timeseries FM masks
        vm.layers.selection.active = lyr
        gui.track_lap.value = True
        gui.max_disp_px.value = 15.0
        gui.max_df_mhz.value = 4.5
        gui.max_gap_windows.value = 2
        gui.min_track_windows.value = 2
        gui.extract_cell_stats.value = True
        gui()

        _await_condition(
            app,
            lambda: any(l.name.startswith("FM_Tracked_Masks") for l in vm.layers),
        )
        tracked_lyr = next(l for l in vm.layers if l.name.startswith("FM_Tracked_Masks"))
        assert isinstance(tracked_lyr, Labels)
        assert tracked_lyr.data.shape == (T, 1, H, W)
        assert int(tracked_lyr.data.max()) == 2

        tracks_overlay = [l for l in vm.layers if l.name.startswith("FM_Tracks")]
        assert len(tracks_overlay) == 1 and isinstance(tracks_overlay[0], Tracks)

        # Verify tracks_df landed in Results History (nested under Workspace Root)
        trk_item = None
        for ti in range(sw.results_tree.topLevelItemCount()):
            it = sw.results_tree.topLevelItem(ti)
            if it.text(0).startswith("FM_Tracked_Timeseries"):
                trk_item = it
                break
            for ci in range(it.childCount()):
                ch = it.child(ci)
                if ch.text(0).startswith("FM_Tracked_Timeseries"):
                    trk_item = ch
                    break
            if trk_item is not None:
                break
        assert trk_item is not None
        rdata = sw.results_dict[id(trk_item)]
        assert "tracks_df" in rdata and len(rdata["tracks_df"]) == 2
        freqs_sorted = sorted(float(x) for x in rdata["tracks_df"]["freq_med_mhz"].values)
        assert abs(freqs_sorted[0] - 22.0) < 2.0
        assert abs(freqs_sorted[1] - 44.0) < 2.0
    finally:
        # Reset widget back to default static mode for subsequent tests
        sw.fm_segment_gui.time_resolved.value = False
        sw.close()






