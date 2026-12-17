"""Offscreen Qt + Napari integration tests for Single-Cell Explorer, FOV linking, and Chained Gating."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
from napari.components import ViewerModel
from napari.layers import Image, Labels, Shapes
import napari.viewer
import numpy as np
import pandas as pd
import zarr

from napari_cellstream.spectral_analyzer import SpectralWidget


def _build_synthetic_unified_zarr(root_dir: Path, stem: str = "fov_demo") -> tuple[Path, pd.DataFrame]:
    """Create a realistic unified `cellstream` `.zarr` + companion `*_fft_cells.parquet` with 6 distinct cells."""
    zpath = root_dir / f"{stem}.zarr"
    T, C, H, W = 40, 2, 48, 64
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s

    masks = np.zeros((H, W), dtype=np.int32)
    # 6 rectangular cells at distinct spatial boxes with distinct frequencies & responder lock-in Z
    specs = [
        # (cid, y0, y1, x0, x1, freq_mhz, car_z, green_expr, lock_in_z)
        (1, 4, 12, 4, 12, 45.0, 12.0, 1800.0, 9.5),
        (2, 4, 12, 22, 30, 52.0, 14.5, 2200.0, 12.2),
        (3, 4, 12, 42, 50, 48.0, 11.0, 400.0, 0.8),     # low expression
        (4, 26, 36, 6, 16, 60.0, 15.0, 1950.0, -0.4),   # high expr, non-responder
        (5, 26, 36, 26, 36, 18.0, 2.1, 2100.0, 6.0),    # sub-band drift artifact (low freq & low car_z)
        (6, 26, 36, 46, 56, 55.0, 13.2, 2500.0, 14.8),
    ]

    movie = np.full((T, C, H, W), 100.0, dtype=np.float32)
    lock_in_z_map = np.zeros((1, C, H, W), dtype=np.float32)
    car_z_map = np.zeros((1, C, H, W), dtype=np.float32)

    rows = []
    for cid, y0, y1, x0, x1, f_mhz, cz, g_expr, lz in specs:
        masks[y0:y1, x0:x1] = cid
        f_hz = f_mhz / 1000.0
        osc_car = 120.0 * np.sin(2.0 * np.pi * f_hz * t)[:, None, None]
        osc_resp = (35.0 if lz > 4.0 else 1.5) * np.sin(2.0 * np.pi * f_hz * t)[:, None, None]
        movie[:, 0, y0:y1, x0:x1] = 1000.0 + osc_car
        movie[:, 1, y0:y1, x0:x1] = g_expr + osc_resp
        lock_in_z_map[0, 1, y0:y1, x0:x1] = lz
        car_z_map[0, 0, y0:y1, x0:x1] = cz
        car_z_map[0, 1, y0:y1, x0:x1] = max(0.5, lz)

        ys, xs = np.nonzero(masks == cid)
        rows.append(
            {
                "cell_id": cid,
                "area_px": int(len(ys)),
                "centroid_y": float(ys.mean()),
                "centroid_x": float(xs.mean()),
                "MinD_561_frequencies_mhz_mean": f_mhz,
                "MinD_561_frequencies_mhz_sd": 1.2,
                "MinD_561_queried_z_score_mean": cz,
                "MinD_561_queried_z_score_sd": 0.8,
                "MinD_561_levels": 1000.0,
                "Green_488_levels": g_expr,
                "Green_488_lock_in_z_mean": lz,
                "Green_488_lock_in_z_sd": 0.9,
            }
        )

    df = pd.DataFrame(rows)
    parquet_path = root_dir / f"{stem}_fft_cells.parquet"
    df.to_parquet(parquet_path, index=False)

    store = zarr.open_group(str(zpath), mode="w")
    store.create_array("processed", data=movie, overwrite=True) if hasattr(store, "create_array") else store.array("processed", movie)
    store.create_array("masks", data=masks, overwrite=True) if hasattr(store, "create_array") else store.array("masks", masks)
    fft_grp = store.require_group("fft").require_group("processed")
    if hasattr(fft_grp, "create_array"):
        fft_grp.create_array("lock_in_z", data=lock_in_z_map, overwrite=True)
        fft_grp.create_array("queried_z_score", data=car_z_map, overwrite=True)
    else:
        fft_grp.array("lock_in_z", lock_in_z_map)
        fft_grp.array("queried_z_score", car_z_map)

    store.attrs["acquisition"] = {
        "dt_s": dt_s,
        "fs_hz": 1.0 / dt_s,
        "channel_names": ["MinD_561", "Green_488"],
        "sizes": {"T": T, "Z": 1, "C": C, "Y": H, "X": W},
    }
    store.attrs["fft_cells_table"] = str(parquet_path)
    return zpath, df


def _find_child_item(parent_item, key_name: str):
    for i in range(parent_item.childCount()):
        ch = parent_item.child(i)
        if ch.text(0) == key_name:
            return ch
        nested = _find_child_item(ch, key_name)
        if nested is not None:
            return nested
    return None


def test_zarr_table_discovery_double_click_fov_linking_and_chained_gating(tmp_path):
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    zpath1, df1 = _build_synthetic_unified_zarr(tmp_path, stem="fov_01")

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. Load unified Zarr -> auto-discovers companion `*_fft_cells.parquet` as `cell_data`
        loaded = sw.load_result_from_zarr(str(zpath1), show_dialog=False)
        assert loaded is not None
        root_item, data = loaded
        assert "cell_data" in data
        assert isinstance(data["cell_data"], pd.DataFrame)
        assert len(data["cell_data"]) == 6

        cell_item = _find_child_item(root_item, "cell_data")
        masks_item = _find_child_item(root_item, "masks")
        lockin_item = _find_child_item(root_item, "lock_in_z")
        assert cell_item is not None and "DataFrame [6 rows" in cell_item.text(1)
        assert masks_item is not None
        assert lockin_item is not None

        # 2. Double-clicking `masks` creates a proper Napari Labels layer (not Image)
        sw.on_tree_item_double_clicked(masks_item, 0)
        app.processEvents()
        masks_layers = [lyr for lyr in vm.layers if isinstance(lyr, Labels)]
        assert len(masks_layers) == 1
        assert masks_layers[0].data.shape == (48, 64)

        # 3. Double-clicking 4D `(1, C, Y, X)` static FFT feature squeezes leading singleton to `(C, Y, X)`
        sw.on_tree_item_double_clicked(lockin_item, 0)
        app.processEvents()
        lockin_lyr = vm.layers[f"{root_item.text(0)}_fft_processed_lock_in_z"]
        assert isinstance(lockin_lyr, Image)
        assert lockin_lyr.data.shape == (2, 48, 64)

        # 4. Double-clicking `cell_data` opens CellExplorerWidget & auto-populates movie layer + smart axes
        sw.on_tree_item_double_clicked(cell_item, 0)
        app.processEvents()
        ce = sw.cell_explorer
        assert ce is not None and ce.isVisible()
        assert len(ce.df) == 6
        # *_sd columns hidden when toggled on; smart defaults pick Green_488_levels & Green_488_lock_in_z_mean
        assert ce.x_combo.currentText() == "Green_488_levels"
        assert ce.y_combo.currentText() == "Green_488_lock_in_z_mean"
        assert ce.color_combo.currentText() == "MinD_561_frequencies_mhz_mean"

        # 5. Scatter -> FOV cell inspection (highlight Shapes + selected_label + camera zoom + Pixel Inspector mHz)
        ce.zoom_to_cell_check.setChecked(True)
        ce.sync_inspector_check.setChecked(True)
        ok = ce.select_cell(2)
        app.processEvents()
        assert ok is True
        assert ce.selected_cell_id == 2
        assert masks_layers[0].selected_label == 2
        assert "Selected_Cell_Highlight" in vm.layers
        assert isinstance(vm.layers["Selected_Cell_Highlight"], Shapes)
        assert len(vm.layers["Selected_Cell_Highlight"].data) == 1
        # Camera centered inside cell 2 (y in 4..12, x in 22..30)
        cam_y, cam_x = vm.camera.center[-2], vm.camera.center[-1]
        assert 4.0 <= cam_y <= 12.0 and 22.0 <= cam_x <= 30.0
        # Pixel Inspector synced to an interior pixel of cell 2 and rendered mHz frequency axis
        assert sw.last_x is not None and sw.last_y is not None
        assert int(masks_layers[0].data[sw.last_x, sw.last_y]) == 2
        assert "mHz" in sw._axes[1, 0].get_xlabel()

        # 6. Reverse FOV -> Scatter click: clicking inside cell 6 (y=30, x=50) selects cell 6 on scatter
        fake_fov_click = SimpleNamespace(button=1, modifiers=(), position=(0.0, 0.0, 30.0, 50.0))
        ce._on_viewer_mouse_click(vm, fake_fov_click)
        app.processEvents()
        assert ce.selected_cell_id == 6
        assert "Cell 6" in ce.cell_readout_label.text()

        # 7. Chained 2D Gating (`AND` logic across two different 2D scatter views!)
        # Gate 1: bona fide MinD carrier oscillation (freq >= 30 mHz AND carrier Z >= 8.0) -> drops cell 5
        ce.apply_box_gate(
            xmin=30.0,
            xmax=100.0,
            ymin=8.0,
            ymax=30.0,
            x_col="MinD_561_frequencies_mhz_mean",
            y_col="MinD_561_queried_z_score_mean",
            name="BonaFide_MinD_Carrier",
        )
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == {1, 2, 3, 4, 6}

        # Gate 2: high expression (>= 1000) AND positive in-phase lock-in Z (>= 4.0) -> keeps ONLY {1, 2, 6}!
        ce.apply_box_gate(
            xmin=1000.0,
            xmax=5000.0,
            ymin=4.0,
            ymax=30.0,
            x_col="Green_488_levels",
            y_col="Green_488_lock_in_z_mean",
            name="InPhase_Green_Responders",
        )
        app.processEvents()
        expected_ids = {1, 2, 6}
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == expected_ids

        # Live FOV Gated_Masks layer contains ONLY cell IDs {1, 2, 6}!
        gated_lyr_name = ce._gated_layer_name
        assert gated_lyr_name in vm.layers
        gated_fov_ids = set(int(x) for x in np.unique(vm.layers[gated_lyr_name].data)) - {0}
        assert gated_fov_ids == expected_ids

        # 8. Save gating scheme JSON (`cellstream-explorer` schema), clear gates, and reload onto a 2nd FOV
        scheme_fp = tmp_path / "responder_gate_scheme.json"
        saved_scheme = ce.save_gating_scheme(file_path=scheme_fp, scheme_name="Shiye_Green_Responders")
        assert saved_scheme is not None and Path(saved_scheme).is_file()
        raw_json = json.loads(Path(saved_scheme).read_text(encoding="utf-8"))
        assert raw_json["version"] == "1.0"
        assert len(raw_json["gates"]) == 2

        ce.clear_gates()
        app.processEvents()
        assert len(ce.get_gated_dataframe()) == 6
        assert gated_lyr_name not in vm.layers

        # Reload scheme -> restores exact {1, 2, 6} population and FOV Gated_Masks layer
        assert ce.load_gating_scheme(saved_scheme) is True
        app.processEvents()
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == expected_ids
        assert gated_lyr_name in vm.layers

        # 9. Push Gated -> Results History & Export Gated Table
        pushed = ce.push_gated_to_results_history()
        assert pushed is not None
        assert len(pushed["gated_cell_data"]) == 3
        assert set(int(x) for x in np.unique(pushed["gated_masks"])) - {0} == expected_ids

        exported_tbl = ce.export_gated_table(tmp_path / "gated_responders.parquet")
        assert exported_tbl is not None and Path(exported_tbl).is_file()
        df_reloaded = pd.read_parquet(exported_tbl)
        assert set(df_reloaded["cell_id"].tolist()) == expected_ids

        # 10. Measure Active Layers works directly on Napari Image + Labels layers
        df_live = ce.measure_from_viewer_layers()
        assert df_live is not None and len(df_live) == 6
    finally:
        sw.close()


def test_compact_resizability_square_aspect_and_self_contained_zarr_tables(tmp_path):
    """Verify free window shrinking (no QComboBox/QLabel size lock), 1:1 square plot aspect, and Parquet-free Zarr loading."""
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream._cell_explorer_widget import write_dataframe_to_zarr_group

    app = get_qapp()
    zpath, df_orig = _build_synthetic_unified_zarr(tmp_path, stem="self_contained")
    df_orig["construct_name"] = ["MccB_pos", "MccB_pos", "low_expr", "neg_ctrl", "drift", "MccB_pos"]

    # Embed table directly inside `<zarr>/tables/fft_cells` AND delete the external `.parquet` file!
    root_rw = zarr.open_group(str(zpath), mode="a")
    write_dataframe_to_zarr_group(root_rw, "fft_cells", df_orig)
    parquet_fp = tmp_path / "self_contained_fft_cells.parquet"
    parquet_fp.unlink()
    assert not parquet_fp.exists()

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        root_item, data = sw.load_result_from_zarr(str(zpath), show_dialog=False)
        # Raw `/tables` column arrays are hidden from tree clutter while `cell_data` DataFrame is loaded cleanly!
        assert "tables" not in data
        assert "cell_data" in data
        df_loaded = data["cell_data"]
        assert len(df_loaded) == 6
        assert list(df_loaded["construct_name"]) == list(df_orig["construct_name"])
        assert np.allclose(df_loaded["Green_488_lock_in_z_mean"], df_orig["Green_488_lock_in_z_mean"])

        cell_item = _find_child_item(root_item, "cell_data")
        sw.on_tree_item_double_clicked(cell_item, 0)
        app.processEvents()
        ce = sw.cell_explorer
        assert ce is not None

        # Verify compact minimum size hint so users can shrink the window freely on laptop/HiDPI screens
        min_hint = ce.minimumSizeHint()
        assert min_hint.width() <= 520, f"Window min width locked too wide: {min_hint.width()}"
        assert min_hint.height() <= 460, f"Window min height locked too tall: {min_hint.height()}"
        ce.resize(400, 420)
        app.processEvents()
        assert ce.width() == 400 and ce.height() == 420

        # Verify 1:1 square scatter box aspect ratio by default, and free aspect when unchecked
        assert ce.square_aspect_check.isChecked() is True
        assert abs(float(ce.ax.get_box_aspect()) - 1.0) < 1e-6
        ce.square_aspect_check.setChecked(False)
        app.processEvents()
        assert ce.ax.get_box_aspect() is None
        ce.square_aspect_check.setChecked(True)
        app.processEvents()

        # Verify selected-cell readout updates dynamically when switching axes
        ce.select_cell(1)
        ce.x_combo.setCurrentText("area_px")
        app.processEvents()
        assert "area_px=" in ce.cell_readout_label.text() or "area=64 px" in ce.cell_readout_label.text()

        # Also verify fallback synthesis when NEITHER `/tables/` NOR `.parquet` exists
        zpath_bare, _ = _build_synthetic_unified_zarr(tmp_path, stem="bare_zarr")
        (tmp_path / "bare_zarr_fft_cells.parquet").unlink()
        _, bare_data = sw.load_result_from_zarr(str(zpath_bare), show_dialog=False)
        assert "cell_data" in bare_data and len(bare_data["cell_data"]) == 6
    finally:
        sw.close()


def test_cell_inspector_sync_modes_physics_and_ui(tmp_path):
    """Verify Continuous Phase-Aligned, Pole A-B, Cell Mean, and Peak Carrier px inspector modes."""
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream._cell_explorer_widget import compute_cell_inspector_traces

    app = get_qapp()

    # 1. Physics check on a synthetic 3-channel traveling-wave cell with heavy pixel shot noise + common-mode flicker
    T, H, W = 96, 24, 24
    dt_s = 2.0
    t = np.arange(T, dtype=np.float64) * dt_s
    f0_hz = 0.055          # 55 mHz traveling wave
    f_flicker_hz = 0.018   # 18 mHz spatially uniform lamp flicker (should cancel to ~0 in Phase-Aligned & Pole A-B)

    yy, xx = np.mgrid[0:H, 0:W]
    dy, dx = yy - 11.5, xx - 11.5
    rr = np.hypot(dy, dx)
    mask_2d = ((rr <= 8.5) & (rr >= 2.5)).astype(np.int32)  # ~200-pixel cortical ring
    phi_spatial = np.arctan2(dy, dx)                        # continuous 0..2pi traveling phase

    rng = np.random.default_rng(42)
    flicker = 80.0 * np.cos(2.0 * np.pi * f_flicker_hz * t)[:, None, None]

    # ch0 = strong carrier; ch1 = weak in-phase responder buried in shot noise; ch2 = weak anti-phase responder
    ch0 = 1000.0 + 40.0 * np.cos(2.0 * np.pi * f0_hz * t[:, None, None] + phi_spatial[None, :, :]) + flicker
    ch1 = (
        800.0
        + 4.0 * np.cos(2.0 * np.pi * f0_hz * t[:, None, None] + phi_spatial[None, :, :])
        + flicker
        + rng.normal(0.0, 12.0, size=(T, H, W))
    )
    ch2 = (
        800.0
        + 4.0 * np.cos(2.0 * np.pi * f0_hz * t[:, None, None] + phi_spatial[None, :, :] + np.pi)
        + flicker
        + rng.normal(0.0, 12.0, size=(T, H, W))
    )
    movie = np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)

    res_cont = compute_cell_inspector_traces(
        movie, mask_2d, cell_id=1, mode="Phase-Aligned (Continuous)", carrier_channel=0, dt_s=dt_s, min_freq_mhz=30.0, max_freq_mhz=120.0
    )
    res_pole = compute_cell_inspector_traces(
        movie, mask_2d, cell_id=1, mode="Pole A-B (Carrier-Aligned)", carrier_channel=0, dt_s=dt_s, min_freq_mhz=30.0, max_freq_mhz=120.0
    )
    res_mean = compute_cell_inspector_traces(
        movie, mask_2d, cell_id=1, mode="Cell Mean", carrier_channel=0, dt_s=dt_s
    )
    assert res_cont is not None and res_pole is not None and res_mean is not None

    tr_c = res_cont["traces_tc"]
    tr_p = res_pole["traces_tc"]
    tr_m = res_mean["traces_tc"]

    # Trim edge frames slightly for Hilbert check
    sl = slice(8, T - 8)
    corr_in_cont = float(np.corrcoef(tr_c[sl, 0], tr_c[sl, 1])[0, 1])
    corr_anti_cont = float(np.corrcoef(tr_c[sl, 0], tr_c[sl, 2])[0, 1])
    corr_in_pole = float(np.corrcoef(tr_p[sl, 0], tr_p[sl, 1])[0, 1])
    corr_anti_pole = float(np.corrcoef(tr_p[sl, 0], tr_p[sl, 2])[0, 1])

    # Exact in-phase (+1) vs anti-phase (-1) recovery even under 3:1 single-pixel shot noise!
    assert corr_in_cont > 0.88
    assert corr_anti_cont < -0.88
    assert corr_in_pole > 0.80
    assert corr_anti_pole < -0.80

    # Continuous Phase-Aligned recovers strictly more traveling-wave carrier amplitude than binary Pole A-B
    amp_cont = float(np.std(tr_c[sl, 0]))
    amp_pole = float(np.std(tr_p[sl, 0]))
    assert amp_cont > amp_pole * 1.15

    # Exact common-mode flicker rejection: adding 80-amplitude uniform flicker changes aligned traces by < 1e-3
    movie_no_flicker = np.stack([ch0 - flicker, ch1 - flicker, ch2 - flicker], axis=1).astype(np.float32)
    tr_c_nf = compute_cell_inspector_traces(
        movie_no_flicker, mask_2d, cell_id=1, mode="Phase-Aligned (Continuous)", carrier_channel=0, dt_s=dt_s, min_freq_mhz=30.0, max_freq_mhz=120.0
    )["traces_tc"]
    tr_p_nf = compute_cell_inspector_traces(
        movie_no_flicker, mask_2d, cell_id=1, mode="Pole A-B (Carrier-Aligned)", carrier_channel=0, dt_s=dt_s, min_freq_mhz=30.0, max_freq_mhz=120.0
    )["traces_tc"]
    assert float(np.max(np.abs(tr_c[:, 0] - tr_c_nf[:, 0]))) < 1e-3
    assert float(np.max(np.abs(tr_p[:, 0] - tr_p_nf[:, 0]))) < 1e-3

    # Hann-windowed spectrum check: Cell Mean cancels wave & keeps flicker, while aligned traces show clean 55 mHz peak
    freqs_mhz = np.fft.rfftfreq(T, d=dt_s) * 1000.0
    k_flick = int(np.argmin(np.abs(freqs_mhz - 18.0)))
    k_wave = int(np.argmin(np.abs(freqs_mhz - 55.0)))
    hw = np.hanning(T)
    fft_cont_ch0 = np.abs(np.fft.rfft(tr_c[:, 0] * hw))
    fft_pole_ch0 = np.abs(np.fft.rfft(tr_p[:, 0] * hw))
    fft_mean_ch0 = np.abs(np.fft.rfft((tr_m[:, 0] - np.mean(tr_m[:, 0])) * hw))
    assert fft_mean_ch0[k_flick] > fft_mean_ch0[k_wave] * 5.0
    assert fft_cont_ch0[k_flick] < fft_cont_ch0[k_wave] * 0.01
    assert fft_pole_ch0[k_flick] < fft_pole_ch0[k_wave] * 0.01

    # 2. Uniform whole-cell flash edge case (coherence_r > 0.85 -> does NOT subtract out uniform oscillation)
    ch0_flash = 1000.0 + 30.0 * np.cos(2.0 * np.pi * f0_hz * t[:, None, None]) * np.ones((1, H, W))
    mov_flash = np.stack([ch0_flash, ch0_flash], axis=1).astype(np.float32)
    res_flash = compute_cell_inspector_traces(
        mov_flash, mask_2d, cell_id=1, mode="Phase-Aligned (Continuous)", carrier_channel=0, dt_s=dt_s
    )
    assert res_flash is not None
    assert res_flash["coherence_r"] > 0.95
    assert float(np.std(res_flash["traces_tc"][sl, 0])) > 18.0

    # 3. Live UI switching across all 4 modes inside CellExplorerWidget + SpectralWidget
    zpath, _ = _build_synthetic_unified_zarr(tmp_path, stem="sync_modes")
    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        root_item, _ = sw.load_result_from_zarr(str(zpath), show_dialog=False)
        cell_item = _find_child_item(root_item, "cell_data")
        sw.on_tree_item_double_clicked(cell_item, 0)
        app.processEvents()
        ce = sw.cell_explorer
        assert ce is not None

        ce.select_cell(1)
        for mode_str, expect_tok in [
            ("Phase-Aligned (Continuous)", "Phase-Aligned"),
            ("Pole A-B (Carrier-Aligned)", "Pole A-B"),
            ("Cell Mean", "Cell Mean"),
            ("Peak Carrier px", "Channel 0"),
        ]:
            ce.inspector_mode_combo.setCurrentText(mode_str)
            app.processEvents()
            t0 = sw._axes[0, 0].get_title()
            assert expect_tok in t0, f"Expected '{expect_tok}' in title '{t0}' for mode '{mode_str}'"

        # Switch back to Phase-Aligned and verify `refresh_plots()` keeps the cell trace instead of reverting to single px
        ce.inspector_mode_combo.setCurrentText("Phase-Aligned (Continuous)")
        app.processEvents()
        sw.refresh_plots()
        app.processEvents()
        assert "Phase-Aligned" in sw._axes[0, 0].get_title()
    finally:
        sw.close()


def test_1d_histogram_live_range_preview_and_chained_gating(tmp_path):
    """Verify side-by-side 1D histogram, '= Scatter X' vs 3rd-variable selection, live preview, Apply 1D Gate, and JSON roundtrip."""
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    # Note: in _build_synthetic_unified_zarr, cells 1,2,3 are 8x8 (area_px=64) and cells 4,5,6 are 10x10 (area_px=100)
    zpath, _ = _build_synthetic_unified_zarr(tmp_path, stem="hist_demo")

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    sw = SpectralWidget(vm, use_gpu=False)
    try:
        root_item, _ = sw.load_result_from_zarr(str(zpath), show_dialog=False)
        cell_item = _find_child_item(root_item, "cell_data")
        sw.on_tree_item_double_clicked(cell_item, 0)
        app.processEvents()
        ce = sw.cell_explorer
        assert ce is not None

        # 1. Default 1D histogram shows `area_px` alongside the scatter plot (X=Green_488_levels, Y=Green_488_lock_in_z_mean)
        assert ce.show_hist_check.isChecked() is True
        assert ce.hist_col_combo.currentText() == "area_px"
        assert ce._resolve_hist_column() == "area_px"
        assert ce._hist_span is not None
        assert ce.hist_bins_spin.value() == 50
        assert len(ce._hist_bar_patches) == 50
        ce.hist_bins_spin.setValue(120)
        app.processEvents()
        assert len(ce._hist_bar_patches) == 120
        ce.hist_bins_spin.setValue(50)
        app.processEvents()

        # 2. Selecting '= Scatter X' dynamically links to the scatter X axis
        ce.hist_col_combo.setCurrentText("= Scatter X")
        app.processEvents()
        assert ce._resolve_hist_column() == ce.x_combo.currentText()
        ce.x_combo.setCurrentText("MinD_561_frequencies_mhz_mean")
        app.processEvents()
        assert ce._resolve_hist_column() == "MinD_561_frequencies_mhz_mean"

        # 3. Switch 1D histogram back to 3rd variable `area_px` while keeping scatter on Green levels vs lock-in Z
        ce.x_combo.setCurrentText("Green_488_levels")
        ce.y_combo.setCurrentText("Green_488_lock_in_z_mean")
        ce.hist_col_combo.setCurrentText("area_px")
        app.processEvents()

        # Live preview drag (`80 <= area_px <= 120` keeps cells {4, 5, 6} and dims {1, 2, 3} to dark grey!)
        ce._on_hist_span_move(80.0, 120.0)
        app.processEvents()
        assert ce.apply_1d_gate_btn.isEnabled() is True
        assert ce.reset_1d_btn.isEnabled() is True
        assert "[1D preview]" in ce.ax.get_title()
        assert "3/6 cells" in ce.ax.get_title()
        # Committed inside_gate is still all 6 until user clicks Apply 1D Gate!
        assert int(ce.inside_gate.sum()) == 6
        assert int(ce._effective_display_mask().sum()) == 3

        # Clicking Reset clears the preview cleanly
        ce.clear_1d_preview()
        app.processEvents()
        assert ce._hist_preview_range is None
        assert "6/6 cells" in ce.ax.get_title()

        # 4. Drag/set live preview again and commit via Apply 1D Gate -> chains into gating_history + updates FOV Gated_Masks
        ce.set_1d_preview_range(80.0, 120.0)
        app.processEvents()
        assert ce.apply_1d_preview_gate() is True
        app.processEvents()
        assert len(ce.gating_history) == 1
        assert ce.gating_history[0]["type"] == "range_1d"
        assert ce.gating_history[0]["axis"] == "area_px"
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == {4, 5, 6}
        gated_fov_ids = set(int(x) for x in np.unique(vm.layers[ce._gated_layer_name].data)) - {0}
        assert gated_fov_ids == {4, 5, 6}

        # 5. Chain a 2D Box gate on top of the 1D range gate (`Green_488_lock_in_z_mean >= 4.0` -> drops cell 4, keeps {5, 6})
        ce.apply_box_gate(xmin=1500.0, xmax=3000.0, ymin=4.0, ymax=20.0, name="High_LockIn")
        app.processEvents()
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == {5, 6}

        # 6. Mixed 1D + 2D JSON scheme Save & Reload roundtrip!
        scheme_fp = tmp_path / "mixed_1d_2d_scheme.json"
        saved = ce.save_gating_scheme(file_path=scheme_fp, scheme_name="Area_Plus_LockIn")
        assert saved is not None
        ce.clear_gates()
        app.processEvents()
        assert len(ce.get_gated_dataframe()) == 6
        assert ce.load_gating_scheme(saved) is True
        app.processEvents()
        assert len(ce.gating_history) == 2
        assert ce.gating_history[0]["type"] == "range_1d"
        assert set(ce.get_gated_dataframe()["cell_id"].tolist()) == {5, 6}

        # 7. Log scale toggle + Hide gated + collapse 1D Hist panel work cleanly without errors
        ce.hist_log_check.setChecked(True)
        ce.hide_rejected_check.setChecked(True)
        ce.select_cell(6)
        app.processEvents()
        assert ce.hist_ax.get_xscale() == "log"
        ce.show_hist_check.setChecked(False)
        app.processEvents()
        assert ce.hist_panel.isVisible() is False
    finally:
        sw.close()


def test_multi_workspace_mask_movie_and_inspector_mode_sync(tmp_path):
    """Switching Cell Explorer across multiple Workspaces of identical FOV shape binds each Workspace's own masks, movie, and carrier channel."""
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        T, H, W = 64, 24, 24
        t = np.arange(T, dtype=np.float32)

        # Workspace 1 (`fov_A`): 2 cells (IDs 1, 2), carrier on ch0
        mov_a = np.full((T, 2, H, W), 100.0, dtype=np.float32)
        masks_a = np.zeros((H, W), dtype=np.int32)
        masks_a[2:10, 2:10] = 1
        masks_a[12:20, 12:20] = 2
        # Bipolar wave on ch0 inside cell 1
        mov_a[:, 0, 2:6, 2:10] += 30.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]
        mov_a[:, 0, 6:10, 2:10] -= 30.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]
        mov_a[:, 1, 2:6, 2:10] += 15.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]
        mov_a[:, 1, 6:10, 2:10] -= 15.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]

        # Workspace 2 (`fov_B`): IDENTICAL (24, 24) FOV shape, 3 cells (IDs 1, 2, 3), carrier on ch1!
        mov_b = np.full((T, 2, H, W), 200.0, dtype=np.float32)
        masks_b = np.zeros((H, W), dtype=np.int32)
        masks_b[1:7, 1:7] = 1
        masks_b[8:14, 8:14] = 2
        masks_b[15:23, 15:23] = 3
        # Bipolar wave on ch1 (carrier) and ch0 (readout) inside cell 3 (doesn't exist in Workspace 1!)
        mov_b[:, 1, 15:19, 15:23] += 40.0 * np.cos(2.0 * np.pi * 0.08 * t)[:, None, None]
        mov_b[:, 1, 19:23, 15:23] -= 40.0 * np.cos(2.0 * np.pi * 0.08 * t)[:, None, None]
        mov_b[:, 0, 15:19, 15:23] += 20.0 * np.cos(2.0 * np.pi * 0.08 * t)[:, None, None]
        mov_b[:, 0, 19:23, 15:23] -= 20.0 * np.cos(2.0 * np.pi * 0.08 * t)[:, None, None]

        lyr_mov_a = vm.add_image(mov_a, name="fov_A_movie", metadata={"acquisition": {"dt_s": 1.0, "channel_names": ["475", "555"]}})
        lyr_msk_a = vm.add_labels(masks_a, name="fov_A_masks")
        lyr_mov_b = vm.add_image(mov_b, name="fov_B_movie", metadata={"acquisition": {"dt_s": 1.0, "channel_names": ["475", "555"]}})
        lyr_msk_b = vm.add_labels(masks_b, name="fov_B_masks")

        ws_a = {
            "_attrs": {"workspace_name": "fov_A", "acquisition": {"dt_s": 1.0, "channel_names": ["475", "555"]}},
            "raw_timeseries": mov_a,
            "masks": masks_a,
            "fft": {"FFT_Vocoder_1": {"_attrs": {"carrier_index": 0, "min_freq_mhz": 20.0, "max_freq_mhz": 150.0}}},
            "_pipeline_log": [{"type": "fft", "params": {"carrier_channel": 0}}],
        }
        ws_b = {
            "_attrs": {"workspace_name": "fov_B", "acquisition": {"dt_s": 1.0, "channel_names": ["475", "555"]}},
            "raw_timeseries": mov_b,
            "masks": masks_b,
            "fft": {"FFT_Vocoder_1": {"_attrs": {"carrier_index": 1, "min_freq_mhz": 20.0, "max_freq_mhz": 150.0}}},
            "_pipeline_log": [{"type": "fft", "params": {"carrier_channel": 1}}],
        }

        df_a = pd.DataFrame({"cell_id": [1, 2], "x_val": [10.0, 20.0], "y_val": [5.0, 15.0], "area_px": [64, 64]})
        df_b = pd.DataFrame({"cell_id": [1, 2, 3], "x_val": [1.0, 2.0, 30.0], "y_val": [1.0, 2.0, 40.0], "area_px": [36, 36, 64]})

        # 1. Open Workspace 1 in Cell Explorer
        ce = sw.open_cell_explorer(df=df_a, root_data=ws_a, root_name="Workspace: fov_A", table_key="fft_cells")
        app.processEvents()
        assert ce._masks_layer is lyr_msk_a
        assert ce._timeseries_layer is lyr_mov_a
        assert ce.masks_layer_combo.currentText() == "fov_A_masks"
        assert ce._resolve_carrier_channel(2) == 0

        # 2. Switch to Workspace 2 (same 24x24 shape!) -> MUST switch masks, movie, and carrier_channel=1!
        ce = sw.open_cell_explorer(df=df_b, root_data=ws_b, root_name="Workspace: fov_B", table_key="fft_cells")
        app.processEvents()
        assert ce._masks_layer is lyr_msk_b
        assert ce._timeseries_layer is lyr_mov_b
        assert ce.masks_layer_combo.currentText() == "fov_B_masks"
        assert ce._resolve_carrier_channel(2) == 1

        # 3. Select cell 3 (only exists in Workspace 2!) in Peak Carrier px, then toggle to Phase-Aligned & Pole A-B!
        ce.inspector_mode_combo.setCurrentText("Peak Carrier px")
        ce.select_cell(3)
        app.processEvents()
        assert sw.last_layer is lyr_mov_b

        ce.inspector_mode_combo.setCurrentText("Phase-Aligned (Continuous)")
        app.processEvents()
        assert sw._last_custom_traces is not None
        assert "Cell 3 (Phase-Aligned)" in sw._last_custom_trace_meta["channel_titles"][0]
        assert float(np.std(sw._last_custom_traces[:, 1])) > 10.0

        ce.inspector_mode_combo.setCurrentText("Pole A-B (Carrier-Aligned)")
        app.processEvents()
        assert "Cell 3 (Pole A-B)" in sw._last_custom_trace_meta["channel_titles"][0]
        assert float(np.std(sw._last_custom_traces[:, 1])) > 10.0

        ce.inspector_mode_combo.setCurrentText("Cell Mean")
        app.processEvents()
        assert "Cell 3 (Cell Mean)" in sw._last_custom_trace_meta["channel_titles"][0]

        # 4. Switch BACK to Workspace 1 -> MUST rebind Workspace 1's masks & movie (not stay stuck on Workspace 2!)
        ce = sw.open_cell_explorer(df=df_a, root_data=ws_a, root_name="Workspace: fov_A", table_key="fft_cells")
        app.processEvents()
        assert ce._masks_layer is lyr_msk_a
        assert ce._timeseries_layer is lyr_mov_a
        assert ce.masks_layer_combo.currentText() == "fov_A_masks"
        assert ce._resolve_carrier_channel(2) == 0
    finally:
        if sw.cell_explorer is not None:
            sw.cell_explorer.close()
        sw.close()
