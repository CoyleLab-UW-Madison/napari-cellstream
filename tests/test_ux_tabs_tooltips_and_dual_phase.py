"""Headless Qt tests for 5-tab workflow UX, FFT Vocoder/Lock-In, CWT split_at, Single-Cell Aggregation, 2x2 Dual-Phase Unmixing, and 100% tooltip coverage."""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import napari.viewer
import numpy as np
import pandas as pd
import pytest

import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._aggregate_widgets as agg_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
import napari_cellstream._stft_widget as stft_mod
from magicgui.widgets import PushButton
from napari.components import ViewerModel
from napari_cellstream.spectral_analyzer import SpectralWidget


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


def _make_3ch_dual_phase_movie(
    T: int = 128,
    H: int = 24,
    W: int = 24,
    dt_s: float = 2.0,
    freq_hz: float = 16.0 / (128.0 * 2.0),
    a_front: float = 4.5,
    a_back: float = 3.2,
    theta_back_deg: float = -36.0,
    channel_delays_s=(0.025, 0.091, 0.182),
):
    """3-channel traveling-wave movie `(T, 3, H, W)` with 2 cells (`id=1` and `id=2`) + camera exposure delays."""
    t_base = np.arange(T, dtype=np.float64) * dt_s
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    phi_xy = (2.0 * np.pi / float(W)) * xx + (np.pi / float(H)) * yy

    cell1 = (yy >= 2) & (yy < 11) & (xx >= 2) & (xx < 22)
    cell2 = (yy >= 13) & (yy < 22) & (xx >= 2) & (xx < 22)
    masks = np.zeros((H, W), dtype=np.int32)
    masks[cell1] = 1
    masks[cell2] = 2
    fg = (masks > 0).astype(np.float64)

    w = 2.0 * np.pi * freq_hz
    th_b = math.radians(theta_back_deg)
    t0 = (t_base + channel_delays_s[0])[:, None, None]
    t1 = (t_base + channel_delays_s[1])[:, None, None]
    t2 = (t_base + channel_delays_s[2])[:, None, None]

    # Cell 1: dual-seat (a_front on MinD + a_back on MinE); Cell 2: pure back-seat (0 on MinD + 5.0 on MinE)
    c1_m = cell1.astype(np.float64)[None]
    c2_m = cell2.astype(np.float64)[None]

    ch0 = 100.0 + 10.0 * np.cos(w * t0 + phi_xy[None]) * fg[None]
    ch1 = (
        100.0
        + (a_front * c1_m) * np.cos(w * t1 + phi_xy[None])
        + (a_back * c1_m + 5.0 * c2_m) * np.cos(w * t1 + phi_xy[None] + th_b)
    )
    ch2 = 100.0 + 6.0 * np.cos(w * t2 + phi_xy[None] + th_b) * fg[None]
    arr = np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)

    acq = {
        "source_path": "synthetic_dual_phase.nd2",
        "format": "synthetic",
        "raw_axes": "TCYX",
        "raw_shape": list(arr.shape),
        "sizes": {"T": T, "C": 3, "Y": H, "X": W},
        "dtype": "float32",
        "dt_s": dt_s,
        "fs_hz": 1.0 / dt_s,
        "channel_names": ["MinD", "GFP", "MinE"],
        "channel_delays_s": list(channel_delays_s),
    }
    return arr, masks, acq


def _patch_viewer(vm):
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    agg_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    tools3d_mod.current_viewer = lambda: vm
    long_mod.current_viewer = lambda: vm


def test_five_workflow_tabs_and_100pct_tooltip_coverage():
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        tab_names = [sw.toolbox_tabs.tabText(i) for i in range(sw.toolbox_tabs.count())]
        assert tab_names == ["Preprocess", "Spectral", "Masks & Aggregate", "3D Tools", "Long Movie"]
        for i in range(sw.toolbox_tabs.count()):
            assert len(sw.toolbox_tabs.tabToolTip(i).strip()) > 10

        # Verify key tools live in their workflow-stage dropdowns
        assert "Wave-Safe" in sw.preprocess_combo.toolTip() or "Downsample Image" in [
            sw.preprocess_combo.itemText(i) for i in range(sw.preprocess_combo.count())
        ]
        spec_items = [sw.spectral_combo.itemText(i) for i in range(sw.spectral_combo.count())]
        assert ["FFT Features", "CWT Features", "STFT Features", "Dual-Phase Unmix (Pixels)"] == spec_items[:4]
        ma_items = [sw.masks_agg_combo.itemText(i) for i in range(sw.masks_agg_combo.count())]
        assert "Attach Masks" in ma_items
        assert "FM Auto-Segment (2D)" in ma_items
        assert "Extract Single-Cell Data" in ma_items

        # Verify 100% tooltip coverage across every magicgui control in the plugin
        all_widgets = [
            fft_mod.fft_gui_widget,
            cwt_mod.generate_cwt_features_widget,
            stft_mod.stft_gui_widget,
            agg_mod.attach_masks_widget,
            agg_mod.extract_single_cell_widget,
            agg_mod.dual_phase_unmix_pixels_widget,
            tools_mod.downsample_gui_widget,
            tools_mod.lag_align_channels_widget,
            tools_mod.false_color_widget,
            tools_mod.fm_segment_2d_widget,
            tools_mod.hilbert_transform_widget,
            tools_mod.fir_filter_widget,
            tools_mod.image_registration_widget,
            tools_mod.pixel_profile_widget,
            tools_mod.landscape_generation_widget,
            tools_mod.hann_filter_widget,
            tools_mod.temporal_convolution_widget,
            tools_mod.phase_features_widget,
            *[w for _, w, _ in tools3d_mod.ALL_3D_TOOLS],
            *[w for _, w, _ in long_mod.ALL_LONG_MOVIE_TOOLS],
        ]
        missing = []
        for w in all_widgets:
            for child in w:
                if isinstance(child, PushButton):
                    continue
                if getattr(child, "name", "") in ("wavelet_choice", "wavelet_parameters", "nv"):
                    continue
                if not (child.tooltip or "").strip():
                    missing.append(f"{w.name}.{child.name}")
        assert missing == [], f"Controls missing tooltips: {missing}"
    finally:
        sw.close()
        app.processEvents()


def test_fft_vocoder_lock_in_single_cell_and_dual_phase_unmix_e2e(tmp_path):
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        arr, masks, acq = _make_3ch_dual_phase_movie()
        img_lyr = vm.add_image(arr, name="dual_phase_movie", metadata={"acquisition": acq})
        lbl_lyr = vm.add_labels(masks, name="cell_masks")
        vm.layers.selection.active = img_lyr
        sw._sync_dt_spin_from_active_layer()
        app.processEvents()

        # Verify camera channel delays appear in dt_spin tooltip
        assert "25.0 ms" in sw.dt_spin.toolTip()

        # 1. Verify FFT progressive disclosure for Vocoder & Lock-In custom_angle
        sw.select_tool("Spectral", "FFT Features")
        app.processEvents()
        fg = sw.fft_gui
        fg.query_carrier_peaks.value = False
        fg.return_lock_in.value = False
        app.processEvents()
        assert fg.use_vocoder.visible is False
        assert fg.lock_in_phase_mode.visible is False
        assert fg.lock_in_angle_deg.visible is False

        fg.return_lock_in.value = True
        fg.lock_in_phase_mode.value = "custom_angle"
        app.processEvents()
        assert fg.use_vocoder.visible is True
        assert fg.lock_in_phase_mode.visible is True
        assert fg.lock_in_angle_deg.visible is True

        # Run FFT + Phase Vocoder + Lock-In (with camera delay compensation!)
        fg.use_mhz_band.value = True
        fg.min_freq_mhz.value = 20.0
        fg.max_freq_mhz.value = 120.0
        fg.use_vocoder.value = True
        fg.carrier_channel.value = 0
        fg.compensate_channel_delays.value = True
        fg.lock_in_phase_mode.value = "dual_phase"
        fg.return_lock_in_phase.value = True
        fg.return_amplitude.value = False
        fg.return_z_score.value = False
        fg.use_gpu.value = False
        fg()
        _await_condition(app, lambda: "FFT_lock_in" in [l.name for l in vm.layers])

        assert "FFT_lock_in_phase" in [l.name for l in vm.layers]
        # Internal Cartesian lock_in_x / lock_in_y stay cleanly in Results History (not cluttering viewer)
        assert "FFT_lock_in_x" not in [l.name for l in vm.layers]
        sel_name, sel_obj = sw._get_selected_result_entry()
        assert sel_obj is not None and "lock_in_x" in sel_obj and "lock_in_y" in sel_obj

        # 2. Run Spectral -> Dual-Phase Unmix (Pixels) directly on the selected FFT Lock-In result
        sw.select_tool("Spectral", "Dual-Phase Unmix (Pixels)")
        app.processEvents()
        dp = sw.dual_phase_pixel_gui
        dp.readout_channel.value = 1
        dp.seat_1_angle_deg.value = 0.0
        dp.seat_2_source.value = "Fixed Angle"
        dp.seat_2_angle_deg.value = -36.0
        dp()
        app.processEvents()
        assert "Unmixed_Seat1_ch1" in [l.name for l in vm.layers]
        assert "Unmixed_Seat2_ch1" in [l.name for l in vm.layers]

        # Re-select the FFT Vocoder Lock-In root item in Results History for Single-Cell Extraction
        for i in range(sw.results_tree.topLevelItemCount()):
            it = sw.results_tree.topLevelItem(i)
            if "FFT_Vocoder" in it.text(0):
                sw.results_tree.setCurrentItem(it)
                break

        # 3. Run Masks & Aggregate -> Extract Single-Cell Data with Live 2nd Carrier Channel (EBFP-MinE = Ch2)
        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        app.processEvents()
        eg = sw.extract_cells_gui
        eg.source_mode.value = "Selected Results History"
        eg.labels_layer_name.value = "cell_masks"
        eg.spatial_weight.value = "carrier"
        eg.include_dual_phase_unmix.value = True
        eg.readout_channel.value = 1
        eg.seat_1_angle_deg.value = 0.0
        eg.seat_2_source.value = "Live 2nd Carrier Channel"
        eg.seat_2_channel.value = 2
        eg.seat_2_offset_deg.value = 0.0
        eg.paint_property.value = "seat_1_amp"
        eg.show_summary_plot.value = True
        app.processEvents()
        assert eg.seat_2_channel.visible is True
        assert eg.seat_2_angle_deg.visible is False

        eg()
        app.processEvents()

        # Verify DataFrame stored in Results History + painted layer + summary figure + auto-opened Cell Explorer!
        _, df_out = sw._get_selected_result_entry()
        assert isinstance(df_out, pd.DataFrame)
        assert len(df_out) == 2
        row1 = df_out.loc[df_out["cell_id"] == 1].iloc[0]
        row2 = df_out.loc[df_out["cell_id"] == 2].iloc[0]
        # Cell 1 had a_front=4.5, a_back=3.2; Cell 2 had a_front=0.0, a_back=5.0!
        assert abs(float(row1["seat_1_amp"]) - 4.5) < 0.35
        assert abs(float(row1["seat_2_amp"]) - 3.2) < 0.35
        assert abs(float(row2["seat_1_amp"]) - 0.0) < 0.35
        assert abs(float(row2["seat_2_amp"]) - 5.0) < 0.35
        assert abs(float(row1["seat_2_theta_deg"]) - (-36.0)) < 1.5
        assert "CellMap_seat_1_amp" in [l.name for l in vm.layers]
        assert eg._last_summary_fig is not None
        assert eg.open_in_cell_explorer.value is True
        assert sw.cell_explorer is not None and sw.cell_explorer.isVisible()
        assert sw.cell_explorer.x_combo.currentText() == "seat_1_amp"
        assert sw.cell_explorer.y_combo.currentText() == "seat_2_amp"
        assert sw.cell_explorer.color_combo.currentText() == "ch0_freq_mhz"
        assert sw.cell_explorer.masks_layer_combo.currentText() == "cell_masks"

        # Verify Export Table button writes Parquet (or safe CSV fallback) and CSV cleanly
        from cellstream.io import load_dataframe_safely

        pq_path = tmp_path / "single_cells.parquet"
        csv_path = tmp_path / "single_cells.csv"
        saved_pq = sw.export_selected_dataframe(str(pq_path))
        saved_csv = sw.export_selected_dataframe(str(csv_path))
        assert saved_pq is not None and os.path.exists(saved_pq)
        assert saved_csv == str(csv_path) and os.path.exists(saved_csv)
        assert len(load_dataframe_safely(saved_pq)) == 2
        assert len(pd.read_csv(saved_csv)) == 2
    finally:
        # Reset shared singleton widgets to clean defaults so other tests aren't affected
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.fft_gui.use_vocoder.value = False
        sw.fft_gui.query_carrier_peaks.value = False
        sw.extract_cells_gui.include_dual_phase_unmix.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        sw.close()
        app.processEvents()


def test_cwt_split_at_and_time_resolved_dual_phase_extraction():
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        arr, masks, acq = _make_3ch_dual_phase_movie(T=96, H=16, W=16, freq_hz=0.05)
        img_lyr = vm.add_image(arr, name="cwt_dual_movie", metadata={"acquisition": acq})
        vm.add_labels(masks, name="cwt_masks")
        vm.layers.selection.active = img_lyr
        sw._sync_dt_spin_from_active_layer()
        app.processEvents()

        sw.select_tool("Spectral", "CWT Features")
        app.processEvents()
        cg = sw.cwt_gui
        cg.use_mhz_band.value = True
        cg.min_freq_mhz.value = 25.0
        cg.max_freq_mhz.value = 90.0
        cg.split_at_frame.value = 48
        cg.carrier_channel.value = 0
        cg.compensate_channel_delays.value = True
        cg.normalize_histogram.value = False
        cg.mean_center.value = True
        cg.return_lock_in.value = True
        cg.lock_in_phase_mode.value = "custom_angle"
        cg.lock_in_angle_deg.value = -36.0
        cg.lock_in_smooth_frames.value = 3
        cg.blocks.value = "4"
        cg.use_gpu.value = False
        app.processEvents()
        assert cg.lock_in_angle_deg.visible is True

        cg()
        _await_condition(app, lambda: "lock_in" in [l.name for l in vm.layers])

        # Extract time-resolved single-cell trajectories + 2x2 Dual-Phase Unmixing on the CWT result!
        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        app.processEvents()
        eg = sw.extract_cells_gui
        eg.source_mode.value = "Selected Results History"
        eg.labels_layer_name.value = "cwt_masks"
        eg.include_dual_phase_unmix.value = True
        eg.readout_channel.value = 1
        eg.seat_1_angle_deg.value = 0.0
        eg.seat_2_source.value = "Live 2nd Carrier Channel"
        eg.seat_2_channel.value = 2
        eg.seat_2_offset_deg.value = 0.0
        eg.paint_property.value = "None"
        eg.show_summary_plot.value = True
        eg()
        app.processEvents()

        _, df_tf = sw._get_selected_result_entry()
        assert isinstance(df_tf, pd.DataFrame)
        assert "seat_1_amp" in df_tf.columns and "seat_2_amp" in df_tf.columns
        assert len(df_tf) == 2 * 96
        # Verify Cell 1 has strong Front Seat (> 0) and Cell 2 has near-zero Front Seat + strong Back Seat
        mid = df_tf[(df_tf["frame"] >= 16) & (df_tf["frame"] <= 80)]
        c1_s1 = float(mid.loc[mid["cell_id"] == 1, "seat_1_amp"].median())
        c2_s1 = float(mid.loc[mid["cell_id"] == 2, "seat_1_amp"].median())
        c2_s2 = float(mid.loc[mid["cell_id"] == 2, "seat_2_amp"].median())
        assert c1_s1 > c2_s1 + 1.0
        assert c2_s2 > c2_s1 + 1.5
        assert eg._last_summary_fig is not None
    finally:
        sw.cwt_gui.split_at_frame.value = 0
        sw.cwt_gui.return_lock_in.value = False
        sw.cwt_gui.lock_in_phase_mode.value = "dual_phase"
        sw.cwt_gui.normalize_histogram.value = True
        sw.cwt_gui.mean_center.value = False
        sw.extract_cells_gui.include_dual_phase_unmix.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        sw.close()
        app.processEvents()


def test_cell_explorer_smart_defaults_and_full_fft_lock_in_z():
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream._cell_explorer_widget import _choose_smart_default_columns

    # 1. Verify smart default column selection for dual-phase and standard FFT single-cell tables
    x_dp, y_dp, c_dp = _choose_smart_default_columns(
        ["cell_id", "area_px", "ch0_freq_mhz", "ch1_mean_adu", "ch1_lock_in_z", "seat_1_amp", "seat_2_amp"]
    )
    assert (x_dp, y_dp, c_dp) == ("seat_1_amp", "seat_2_amp", "ch0_freq_mhz")

    x_fft, y_fft, c_fft = _choose_smart_default_columns(
        ["cell_id", "area_px", "ch0_mean_adu", "ch1_mean_adu", "ch0_freq_mhz", "ch1_lock_in", "ch1_lock_in_z"]
    )
    assert (x_fft, y_fft, c_fft) == ("ch1_mean_adu", "ch1_lock_in_z", "ch0_freq_mhz")

    # 2. Verify full 4D FFT spectra are forwarded for coherent off-carrier lock_in_z and open_in_cell_explorer toggle works
    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        rng = np.random.default_rng(7)
        arr, masks, acq = _make_3ch_dual_phase_movie(T=128, H=20, W=20)
        # Add mild realistic Gaussian noise so off-carrier matched-filter sigma_1d_cell > 0
        arr = (arr + rng.normal(0.0, 0.25, size=arr.shape)).astype(np.float32)
        img_lyr = vm.add_image(arr, name="fft_lockin_z_movie", metadata={"acquisition": acq})
        vm.add_labels(np.zeros_like(masks), name="other_masks")
        vm.add_labels(masks, name="target_masks")
        vm.layers.selection.active = img_lyr
        sw._sync_dt_spin_from_active_layer()
        app.processEvents()

        sw.select_tool("Spectral", "FFT Features")
        fg = sw.fft_gui
        fg.use_mhz_band.value = True
        fg.min_freq_mhz.value = 20.0
        fg.max_freq_mhz.value = 120.0
        fg.return_full_spectra.value = True
        fg.return_amplitude.value = True
        fg.return_phase.value = True
        fg.return_z_score.value = True
        fg.query_carrier_peaks.value = True
        fg.use_vocoder.value = False
        fg.carrier_channel.value = 0
        fg.return_lock_in.value = True
        fg.lock_in_phase_mode.value = "dual_phase"
        fg.use_gpu.value = False
        fg()
        _await_condition(app, lambda: "FFT_lock_in" in [l.name for l in vm.layers])

        _, sel_fft = sw._get_selected_result_entry()
        assert sel_fft is not None and "full_amplitude" in sel_fft and "phase" in sel_fft
        assert getattr(sel_fft["full_amplitude"], "ndim", 0) == 4

        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        eg = sw.extract_cells_gui
        eg.source_mode.value = "Selected Results History"
        eg.labels_layer_name.value = "target_masks"
        eg.spatial_weight.value = "carrier"
        eg.include_dual_phase_unmix.value = False
        eg.paint_property.value = "None"
        eg.show_summary_plot.value = False
        eg.open_in_cell_explorer.value = False
        eg()
        app.processEvents()
        assert sw.cell_explorer is None

        _, df_z = sw._get_selected_result_entry()
        assert isinstance(df_z, pd.DataFrame) and len(df_z) == 2
        assert "ch1_lock_in_z" in df_z.columns
        assert np.all(np.isfinite(df_z["ch1_lock_in_z"].to_numpy()))
        assert float(df_z["ch1_lock_in_z"].min()) > 5.0

        # Re-select FFT result, convert 4D spectra to numpy (simulating Zarr reload), and run with open_in_cell_explorer=True
        for i in range(sw.results_tree.topLevelItemCount()):
            it = sw.results_tree.topLevelItem(i)
            if it.text(0).startswith("FFT_"):
                sw.results_tree.setCurrentItem(it)
                break
        sel_fft["full_amplitude"] = sel_fft["full_amplitude"].detach().cpu().numpy()
        sel_fft["phase"] = sel_fft["phase"].detach().cpu().numpy()
        eg.open_in_cell_explorer.value = True
        eg()
        app.processEvents()
        assert sw.cell_explorer is not None and sw.cell_explorer.isVisible()
        assert sw.cell_explorer.x_combo.currentText() == "ch1_mean_adu"
        assert sw.cell_explorer.y_combo.currentText() == "ch1_lock_in_z"
        assert sw.cell_explorer.color_combo.currentText() == "ch0_freq_mhz"
        assert sw.cell_explorer.masks_layer_combo.currentText() == "target_masks"
    finally:
        sw.fft_gui.return_full_spectra.value = False
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_phase.value = False
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.query_carrier_peaks.value = True
        sw.extract_cells_gui.include_dual_phase_unmix.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        sw.close()
        app.processEvents()


def test_lazy_movie_fft_vocoder_mean_adu_levels_and_all_cell_explorer_trace_modes(tmp_path):
    """Regression test for LazyMovieStream (.nd2-like) FFT Vocoder -> Extract Single-Cell -> CellExplorer sync modes."""
    import tifffile
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        arr, masks, acq = _make_3ch_dual_phase_movie(T=96, H=24, W=24, dt_s=2.0)
        # Shift baseline intensity of each channel distinctly so we can verify ch0/ch1/ch2 mean_adu!
        arr[:, 0] += 100.0   # ~200 ADU
        arr[:, 1] += 350.0   # ~450 ADU
        arr[:, 2] += 600.0   # ~700 ADU
        tif_p = tmp_path / "lazy_3ch_dual.tif"
        tifffile.imwrite(tif_p, arr, imagej=True, metadata={"axes": "TCYX", "finterval": 2.0})

        # Open as LazyMovieStream (exact path Auto uses for >500 MB 1608x1608 .nd2 movies!)
        lazy_lyr = sw.load_lazy_stream(str(tif_p))
        assert getattr(lazy_lyr.data, "is_lazy", False) is True
        vm.add_labels(masks, name="lazy_masks")
        vm.layers.selection.active = lazy_lyr
        app.processEvents()

        # Run FFT Features (Vocoder + Dual-Phase Lock-In) on the LazyMovieStream
        sw.select_tool("Spectral", "FFT Features")
        fg = sw.fft_gui
        fg.use_mhz_band.value = True
        fg.min_freq_mhz.value = 20.0
        fg.max_freq_mhz.value = 120.0
        fg.use_vocoder.value = True
        fg.query_carrier_peaks.value = True
        fg.carrier_channel.value = 0
        fg.return_lock_in.value = True
        fg.lock_in_phase_mode.value = "dual_phase"
        fg.return_lock_in_phase.value = True
        fg.return_amplitude.value = False
        fg.return_z_score.value = False
        fg.use_gpu.value = False
        fg()
        _await_condition(app, lambda: "FFT_lock_in" in [l.name for l in vm.layers])

        # Extract Single-Cell Data (2x2 Dual-Phase) and auto-open Cell Explorer
        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        eg = sw.extract_cells_gui
        eg.source_mode.value = "Selected Results History"
        eg.labels_layer_name.value = "lazy_masks"
        eg.spatial_weight.value = "carrier"
        eg.include_dual_phase_unmix.value = True
        eg.readout_channel.value = 1
        eg.seat_1_angle_deg.value = 0.0
        eg.seat_2_source.value = "Live 2nd Carrier Channel"
        eg.seat_2_channel.value = 2
        eg.seat_2_offset_deg.value = 0.0
        eg.paint_property.value = "None"
        eg.show_summary_plot.value = False
        eg.open_in_cell_explorer.value = True
        eg()
        app.processEvents()

        _, df_lazy = sw._get_selected_result_entry()
        assert isinstance(df_lazy, pd.DataFrame) and len(df_lazy) == 2
        # Verify ALL THREE channels' mean ADU intensity levels AND % dF/F are populated on LazyMovieStream!
        for c_i, exp_lvl in ((0, 200.0), (1, 450.0), (2, 700.0)):
            assert f"ch{c_i}_mean_adu" in df_lazy.columns
            assert abs(float(df_lazy[f"ch{c_i}_mean_adu"].mean()) - exp_lvl) < 5.0
        assert "ch1_pct_dFF" in df_lazy.columns
        assert "seat_1_pct_dFF" in df_lazy.columns
        assert "seat_2_pct_dFF" in df_lazy.columns

        ce = sw.cell_explorer
        assert ce is not None and ce.isVisible()
        # Verify CellExplorer picked the raw LazyMovieStream (NOT a 3D FFT_lock_in map!)
        assert ce._resolve_timeseries_layer() is lazy_lyr

        # Verify ALL 4 Inspector trace modes work cleanly on LazyMovieStream!
        ce.select_cell(1, from_fov=False)
        app.processEvents()
        assert sw._last_custom_traces is None  # Peak Carrier px uses process_pixel

        ce.inspector_mode_combo.setCurrentText("Phase-Aligned (Continuous)")
        app.processEvents()
        assert sw._last_custom_traces is not None
        assert sw._last_custom_traces.shape == (96, 3)
        assert "Phase-Aligned" in str(sw._last_custom_trace_meta["channel_titles"][0])
        pa_std = float(np.std(sw._last_custom_traces[:, 0]))

        ce.inspector_mode_combo.setCurrentText("Pole A-B (Carrier-Aligned)")
        app.processEvents()
        assert sw._last_custom_traces is not None
        assert "Pole A-B" in str(sw._last_custom_trace_meta["channel_titles"][0])
        pole_std = float(np.std(sw._last_custom_traces[:, 0]))

        ce.inspector_mode_combo.setCurrentText("Cell Mean")
        app.processEvents()
        assert sw._last_custom_traces is not None
        assert "Cell Mean" in str(sw._last_custom_trace_meta["channel_titles"][0])
        mean_std = float(np.std(sw._last_custom_traces[:, 0]))

        # Traveling wave across the cell cancels in Cell Mean, but is strongly recovered in Phase-Aligned & Pole A-B!
        assert pa_std > 2.0 * mean_std
        assert pole_std > 2.0 * mean_std

        # Switching back to Peak Carrier px clears custom traces cleanly
        ce.inspector_mode_combo.setCurrentText("Peak Carrier px")
        app.processEvents()
        assert sw._last_custom_traces is None
    finally:
        sw.fft_gui.return_full_spectra.value = False
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_phase.value = False
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.query_carrier_peaks.value = True
        sw.extract_cells_gui.include_dual_phase_unmix.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        sw.close()
        app.processEvents()
