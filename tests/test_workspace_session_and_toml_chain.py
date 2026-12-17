"""Headless Qt end-to-end tests for Workspace Sessions, WYSIWYG Delete, Compact Zarr Save, and GUI -> Export .toml -> CLI round-trip."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import napari.viewer
import numpy as np
import pandas as pd
import tifffile
import zarr
from napari.components import ViewerModel

import cellstream as cs
import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._aggregate_widgets as agg_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
import napari_cellstream._stft_widget as stft_mod
from napari_cellstream.spectral_analyzer import SpectralWidget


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


def _await(app, pred, timeout_s: float = 25.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        app.processEvents()
        if pred():
            for _ in range(5):
                app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for background worker")


def _write_synthetic_3ch_tif_and_mask(tmp_path: Path, T: int = 128, H: int = 24, W: int = 24, dt_s: float = 2.0):
    t = np.arange(T, dtype=np.float64)[:, None, None] * dt_s
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    phi = (2.0 * np.pi / W) * xx + (np.pi / H) * yy

    mask = np.zeros((H, W), dtype=np.uint16)
    c1 = (yy >= 2) & (yy < 11) & (xx >= 2) & (xx < 22)
    c2 = (yy >= 13) & (yy < 22) & (xx >= 2) & (xx < 22)
    mask[c1] = 1
    mask[c2] = 2
    fg = (mask > 0).astype(np.float64)

    w = 2.0 * np.pi * (16.0 / (T * dt_s))
    th_b = math.radians(-36.0)
    rng = np.random.default_rng(11)

    ch0 = 100.0 + 10.0 * np.cos(w * (t + 0.025) + phi) * fg + rng.normal(0.0, 0.15, (T, H, W))
    ch1 = (
        100.0
        + (4.5 * c1[None]) * np.cos(w * (t + 0.091) + phi)
        + (3.2 * c1[None] + 5.0 * c2[None]) * np.cos(w * (t + 0.091) + phi + th_b)
        + rng.normal(0.0, 0.15, (T, H, W))
    )
    ch2 = 100.0 + 6.0 * np.cos(w * (t + 0.182) + phi + th_b) * fg + rng.normal(0.0, 0.15, (T, H, W))
    mov = np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)

    img_p = tmp_path / "demo_dual_phase.tif"
    msk_p = tmp_path / "demo_dual_phase_mask_1608.tif"
    tifffile.imwrite(img_p, mov, imagej=True, metadata={"axes": "TCYX", "finterval": dt_s})
    tifffile.imwrite(msk_p, mask)
    return img_p, msk_p, mask


def test_workspace_session_wysiwyg_delete_compact_zarr_and_toml_cli_roundtrip(tmp_path):
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        img_p, msk_p, mask_arr = _write_synthetic_3ch_tif_and_mask(tmp_path)

        # 1. Open Movie creates a virtual Workspace Session immediately (zero disk Zarr yet)
        mov_lyr = sw.open_smart_movie(str(img_p), mode="In-Memory")
        app.processEvents()
        assert sw.results_tree.topLevelItemCount() == 1
        ws_item = sw.results_tree.topLevelItem(0)
        assert ws_item.text(0).startswith("Workspace:")
        ws_dict = sw.results_dict[id(ws_item)]
        assert [s["type"] for s in ws_dict["_pipeline_log"]] == ["ingest"]

        # Add external mask layer carrying its source_path (as Napari sets on file load)
        vm.add_labels(mask_arr, name="demo_masks", metadata={"source_path": str(msk_p)})
        vm.layers.selection.active = mov_lyr
        app.processEvents()

        # 2. Preprocess -> Lag Align Channels (nests under Workspace + updates active movie layer mapping)
        sw.select_tool("Preprocess", "Lag Align Channels")
        lg = tools_mod.lag_align_channels_widget
        lg.channel_delays_s.value = "0.025, 0.091, 0.182"
        lg.align_to_channel.value = 0
        lg()
        _await(app, lambda: any(l.name.endswith("_lag_aligned") for l in vm.layers))
        assert [s["type"] for s in ws_dict["_pipeline_log"]] == ["ingest", "lag_align"]

        # Select the lag-aligned layer as input to FFT
        aligned_lyr = next(l for l in vm.layers if l.name.endswith("_lag_aligned"))
        vm.layers.selection.active = aligned_lyr
        app.processEvents()

        # 3. Run an unwanted trial FFT first, then a kept Vocoder + Lock-In FFT (two flavors coexist!)
        sw.select_tool("Spectral", "FFT Features")
        fg = sw.fft_gui
        fg.use_mhz_band.value = True
        fg.min_freq_mhz.value = 20.0
        fg.max_freq_mhz.value = 120.0
        fg.normalize_histogram.value = False
        fg.detrend_degree.value = 1
        fg.window.value = "hann"
        fg.query_carrier_peaks.value = False
        fg.use_vocoder.value = False
        fg.return_lock_in.value = False
        fg.return_amplitude.value = True
        fg.return_z_score.value = False
        fg.use_gpu.value = False
        fg()
        _await(app, lambda: any(ws_item.child(i).text(0).startswith("FFT_Result_") for i in range(ws_item.childCount())))
        trial_fft_item = next(
            ws_item.child(i) for i in range(ws_item.childCount()) if ws_item.child(i).text(0).startswith("FFT_Result_")
        )

        # Now run kept Vocoder + Dual-Phase Lock-In FFT
        vm.layers.selection.active = aligned_lyr
        fg.query_carrier_peaks.value = True
        fg.use_vocoder.value = True
        fg.carrier_channel.value = 0
        fg.return_lock_in.value = True
        fg.lock_in_phase_mode.value = "dual_phase"
        fg.return_lock_in_phase.value = True
        fg.return_amplitude.value = False
        fg()
        _await(app, lambda: any(ws_item.child(i).text(0).startswith("FFT_Vocoder_") for i in range(ws_item.childCount())))
        assert [s["type"] for s in ws_dict["_pipeline_log"]] == ["ingest", "lag_align", "fft", "fft"]

        # 4. WYSIWYG Delete: trash the unwanted trial FFT row -> removed from tree AND _pipeline_log!
        sw.results_tree.setCurrentItem(trial_fft_item)
        sw.delete_selected_result()
        app.processEvents()
        assert [s["type"] for s in ws_dict["_pipeline_log"]] == ["ingest", "lag_align", "fft"]
        assert any(ws_item.child(i).text(0).startswith("FFT_Vocoder_") for i in range(ws_item.childCount()))

        # Select kept Vocoder FFT and run Masks & Aggregate -> Extract Single-Cell Data (2x2 Live 2nd Carrier)
        voc_item = next(
            ws_item.child(i) for i in range(ws_item.childCount()) if ws_item.child(i).text(0).startswith("FFT_Vocoder_")
        )
        sw.results_tree.setCurrentItem(voc_item)
        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        eg = sw.extract_cells_gui
        eg.source_mode.value = "Selected Results History"
        eg.labels_layer_name.value = "demo_masks"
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

        assert [s["type"] for s in ws_dict["_pipeline_log"]] == ["ingest", "lag_align", "fft", "dual_phase_unmix"]
        assert ws_dict["_pipeline_log"][0]["params"].get("masks") == str(msk_p)
        assert sw.cell_explorer is not None and sw.cell_explorer.isVisible()
        assert sw.cell_explorer.x_combo.currentText() == "seat_1_amp"
        assert sw.cell_explorer.y_combo.currentText() == "seat_2_amp"
        df_gui = ws_dict["tables"]["fft_cells"]

        # 5. Save Workspace Zarr in compact mode (include_raw_timeseries=False)
        sw.results_tree.setCurrentItem(ws_item)
        compact_z = tmp_path / "gui_compact.zarr"
        saved_z = sw.save_result_to_zarr(str(compact_z), include_raw_timeseries=False, show_dialog=False)
        assert saved_z is not None and Path(saved_z).exists()
        rz = zarr.open(saved_z, mode="r")
        assert "raw_timeseries" not in rz and "processed" not in rz
        assert rz.attrs.get("raw_timeseries_pruned") is True
        assert "masks" in rz and "tables" in rz and "fft_cells" in rz["tables"]
        assert [s["type"] for s in rz.attrs["cellstream_pipeline_log"]] == [
            "ingest",
            "lag_align",
            "fft",
            "dual_phase_unmix",
        ]

        # 6. Export full-chain .toml with keep_raw_timeseries=False and ACTUALLY EXECUTE IT via cellstream CLI!
        toml_p = tmp_path / "exported_chain.toml"
        toml_txt = sw.export_result_to_toml(str(toml_p), keep_raw_timeseries=False, show_dialog=False)
        assert toml_txt is not None and toml_p.exists()
        assert 'keep_raw_timeseries = false' in toml_txt
        assert 'type = "ingest"' in toml_txt
        assert 'type = "lag_align"' in toml_txt
        assert 'type = "fft"' in toml_txt
        assert 'type = "dual_phase_unmix"' in toml_txt

        # Redirect output folder inside tmp_path and execute via cs.run_pipeline
        cli_out = tmp_path / "cli_out"
        toml_exec_p = tmp_path / "exec_chain.toml"
        toml_exec_p.write_text(
            toml_txt.replace('"./outputs/cellstream_pipeline"', f'"{cli_out}"'),
            encoding="utf-8",
        )
        cs.run_pipeline(toml_exec_p)

        cli_zarr = cli_out / "demo_dual_phase.zarr"
        assert cli_zarr.exists()
        r_cli = zarr.open(str(cli_zarr), mode="r")
        assert "raw_timeseries" not in r_cli and "processed" not in r_cli
        assert r_cli.attrs.get("raw_timeseries_pruned") is True

        # 7. Reload the CLI-produced compact Zarr back into napari-cellstream & compare numbers!
        loaded_item, loaded_ws = sw.load_result_from_zarr(str(cli_zarr), show_dialog=False)
        assert loaded_item is not None and isinstance(loaded_ws, dict)
        assert [s["type"] for s in loaded_ws["_pipeline_log"]] == [
            "ingest",
            "lag_align",
            "fft",
            "dual_phase_unmix",
        ]
        df_cli = next((v for v in loaded_ws.values() if isinstance(v, pd.DataFrame)), None)
        assert df_cli is not None and len(df_cli) == 2
        # Verify Explore Cells opens cleanly on the pruned compact CLI Zarr with smart Dual-Phase axes!
        ce_cli = sw.open_selected_in_cell_explorer()
        app.processEvents()
        assert ce_cli is not None and ce_cli.isVisible()
        assert ce_cli.x_combo.currentText() == "seat_1_amp"
        assert ce_cli.y_combo.currentText() == "seat_2_amp"
        for cid in (1, 2):
            g_row = df_gui.loc[df_gui["cell_id"] == cid].iloc[0]
            c_row = df_cli.loc[df_cli["cell_id"] == cid].iloc[0]
            assert abs(float(g_row["seat_1_amp"]) - float(c_row["seat_1_amp"])) < 0.2
            assert abs(float(g_row["seat_2_amp"]) - float(c_row["seat_2_amp"])) < 0.2
    finally:
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_phase.value = False
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.fft_gui.use_vocoder.value = False
        sw.fft_gui.query_carrier_peaks.value = False
        sw.extract_cells_gui.include_dual_phase_unmix.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        tools_mod.lag_align_channels_widget.channel_delays_s.value = "auto"
        sw.close()
        app.processEvents()


def test_ingest_to_zarr_load_mode_and_batch_folder_toml(tmp_path):
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        img_p, msk_p, _ = _write_synthetic_3ch_tif_and_mask(tmp_path, T=48, H=16, W=16)
        z_out_dir = tmp_path / "ingested_stores"
        lyr = sw.open_smart_movie(
            str(img_p),
            mode="Ingest to Zarr",
            output_dir=str(z_out_dir),
            masks_path=str(msk_p),
        )
        app.processEvents()
        assert lyr is not None
        assert (z_out_dir / "demo_dual_phase.zarr").exists()
        assert sw.results_tree.topLevelItemCount() == 1

        toml_batch = sw.export_result_to_toml(
            batch_folder_mode=True,
            keep_raw_timeseries=False,
            show_dialog=False,
        )
        assert toml_batch is not None
        assert f'images = "{tmp_path}"' in toml_batch
        assert 'keep_raw_timeseries = false' in toml_batch
    finally:
        sw.close()
        app.processEvents()


def test_auto_lag_align_and_generalized_widget_defaults(tmp_path):
    """Verify 'auto' lag-align default, full-frame ROI defaults (-1), and dynamic 2D landscape columns."""
    import pandas as pd
    import pytest
    from qtpy.QtWidgets import QTreeWidgetItem
    from napari._qt.qt_event_loop import get_qapp
    import napari_cellstream._long_movie_widgets as long_mod

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. Check generalized widget defaults (no Prime 95B or H9 colony box hardcoding!)
        import inspect

        lg = tools_mod.lag_align_channels_widget
        assert inspect.signature(lg._function).parameters["channel_delays_s"].default == "auto"
        lg.channel_delays_s.value = "auto"

        roi_w = long_mod.extract_stream_roi_widget
        roi_sig = inspect.signature(roi_w._function).parameters
        assert (
            roi_sig["y_start"].default,
            roi_sig["y_end"].default,
            roi_sig["x_start"].default,
            roi_sig["x_end"].default,
        ) == (0, -1, 0, -1)
        roi_w.y_start.value, roi_w.y_end.value = 0, -1
        roi_w.x_start.value, roi_w.x_end.value = 0, -1
        roi_w.t_start.value, roi_w.t_end.value = 0, -1
        roi_w.t_stride.value, roi_w.downsample_by.value = 1, 1.0
        roi_w.name_suffix.value = "ROI"

        assert inspect.signature(tools_mod.pixel_profile_widget._function).parameters["filter_method"].default == "channel"
        assert inspect.signature(tools_mod.landscape_generation_widget._function).parameters["x_col"].default == "ch0_mean_adu"

        # 2. Auto lag-align succeeds when layer metadata carries non-zero channel_delays_s
        arr = np.random.RandomState(0).randn(32, 3, 12, 12).astype(np.float32) + 50.0
        lyr = vm.add_image(
            arr,
            name="auto_nd2_mov",
            metadata={"acquisition": {"dt_s": 2.0, "fs_hz": 0.5, "channel_delays_s": [0.0, 0.0659, 0.1569]}},
        )
        vm.layers.selection.active = lyr
        lg()
        _await(app, lambda: any(l.name == "auto_nd2_mov_lag_aligned" for l in vm.layers))
        out_lyr = next(l for l in vm.layers if l.name == "auto_nd2_mov_lag_aligned")
        assert out_lyr.metadata["delays_source"] == "auto_metadata"
        assert out_lyr.metadata["acquisition"]["channel_delays_s"] == [0.0, 0.0, 0.0]

        # Re-running 'auto' on an already lag-aligned layer raises a clear ValueError
        vm.layers.selection.active = out_lyr
        with pytest.raises(ValueError, match="already lag-aligned"):
            lg()

        # Running 'auto' on a layer with no timing metadata raises a clear ValueError
        bare_lyr = vm.add_image(arr, name="bare_tif", metadata={"acquisition": {"dt_s": 2.0, "channel_delays_s": [0.0, 0.0, 0.0]}})
        vm.layers.selection.active = bare_lyr
        with pytest.raises(ValueError, match="No non-zero channel_delays_s"):
            lg()

        # 3. Extract Stream ROI with default (0, -1, 0, -1) extracts full spatial extent
        vm.layers.selection.active = bare_lyr
        roi_w()
        _await(app, lambda: any(l.name == "bare_tif_ROI" for l in vm.layers))
        roi_lyr = next(l for l in vm.layers if l.name == "bare_tif_ROI")
        assert tuple(roi_lyr.data.shape) == (32, 3, 12, 12)

        # 4. Selecting a DataFrame in Results tree auto-syncs landscape_generation_widget dropdowns
        df_legacy = pd.DataFrame({"E": [1.0, 2.0], "D": [3.0, 4.0], "E_amp": [5.0, 6.0]})
        it_leg = QTreeWidgetItem(["Legacy Pixel Profile", "DataFrame (2, 3)"])
        sw.results_tree.addTopLevelItem(it_leg)
        sw.results_dict[id(it_leg)] = df_legacy
        sw.results_tree.setCurrentItem(it_leg)
        app.processEvents()
        assert list(tools_mod.landscape_generation_widget.x_col.choices) == ["E", "D", "E_amp"]
        assert tools_mod.landscape_generation_widget.x_col.value == "D"
        assert tools_mod.landscape_generation_widget.y_col.value == "E"
        assert tools_mod.landscape_generation_widget.z_col.value == "E_amp"

        df_mod = pd.DataFrame({"cell_id": [1, 2], "ch0_mean_adu": [10.0, 20.0], "ch1_mean_adu": [5.0, 8.0], "ch0_freq_mhz": [30.0, 42.0]})
        it_mod = QTreeWidgetItem(["Single-Cell Data", "DataFrame (2, 4)"])
        sw.results_tree.addTopLevelItem(it_mod)
        sw.results_dict[id(it_mod)] = df_mod
        sw.results_tree.setCurrentItem(it_mod)
        app.processEvents()
        assert tools_mod.landscape_generation_widget.x_col.value == "ch0_mean_adu"
        assert tools_mod.landscape_generation_widget.y_col.value == "ch1_mean_adu"
        assert tools_mod.landscape_generation_widget.z_col.value == "ch0_freq_mhz"
    finally:
        tools_mod.lag_align_channels_widget.channel_delays_s.value = "auto"
        sw.close()
        app.processEvents()


def test_double_click_workspace_results_restores_layers_and_explorer(tmp_path):
    """Double-clicking ANY leaf inside a Workspace (raw/lazy movie, Lag Aligned, FFT leaf, masks, table) restores it."""
    import torch
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        img_p, msk_p, mask_arr = _write_synthetic_3ch_tif_and_mask(tmp_path, T=32, H=16, W=16)

        # Open as LazyMovieStream so we also verify double-clicking lazy `raw_timeseries`
        lyr = sw.load_lazy_stream(str(img_p))
        app.processEvents()
        assert sw.results_tree.topLevelItemCount() == 1
        ws_item = sw.results_tree.topLevelItem(0)
        ws_dict = sw.results_dict[id(ws_item)]

        # Attach masks, a Lag Aligned array child, an FFT dict child, and a Single-Cell DataFrame child
        sw._attach_step_to_workspace(
            ws_item,
            ws_dict,
            label="Lag Aligned",
            summary="Array [32x3x16x16]",
            step_type="lag_align",
            step_name="lag_align_channels",
            params={"align_to_channel": 0},
            data_key="processed",
            data_value=np.zeros((32, 3, 16, 16), dtype=np.float32),
            overwrite_key=True,
        )
        sw._attach_step_to_workspace(
            ws_item,
            ws_dict,
            label="FFT_Result (Vocoder)",
            summary="Dict (2 keys)",
            step_type="fft",
            step_name="fft_vocoder",
            params={},
            data_key="fft",
            data_value={
                "queried_amplitude": torch.ones((3, 16, 16), dtype=torch.float32),
                "masks": mask_arr.copy(),
            },
        )
        import pandas as pd

        sw._attach_step_to_workspace(
            ws_item,
            ws_dict,
            label="Single-Cell Data",
            summary="DataFrame (2 rows)",
            step_type="extract_cells",
            step_name="extract_cells",
            params={},
            data_key="tables",
            data_value=pd.DataFrame(
                {"cell_id": [1, 2], "ch0_freq_mhz": [32.0, 44.0], "ch1_lock_in_z": [8.0, 12.0]}
            ),
        )

        # Remove all layers from canvas to simulate user clearing canvas and restoring via double-click
        vm.layers.clear()
        assert len(vm.layers) == 0

        def _find_child(parent, text):
            for i in range(parent.childCount()):
                ch = parent.child(i)
                if ch.text(0) == text:
                    return ch
            raise AssertionError(f"Missing tree child {text!r}")

        # 1. Double-click lazy `raw_timeseries` -> restores LazyMovieStream image layer
        raw_it = _find_child(ws_item, "raw_timeseries")
        sw.on_tree_item_double_clicked(raw_it, 0)
        assert any(l.name.endswith("raw_timeseries") and getattr(l.data, "is_lazy", False) for l in vm.layers)

        # 2. Double-click `Lag Aligned` (label != dict key 'processed') -> restores ndarray layer
        lag_it = _find_child(ws_item, "Lag Aligned")
        sw.on_tree_item_double_clicked(lag_it, 0)
        assert any(l.name.endswith("Lag Aligned") and l.data.shape == (32, 3, 16, 16) for l in vm.layers)

        # 3. Double-click nested `FFT_Result (Vocoder) -> queried_amplitude` -> restores Tensor as ndarray layer
        fft_it = _find_child(ws_item, "FFT_Result (Vocoder)")
        amp_it = _find_child(fft_it, "queried_amplitude")
        sw.on_tree_item_double_clicked(amp_it, 0)
        assert any(l.name.endswith("queried_amplitude") and l.data.shape == (3, 16, 16) for l in vm.layers)

        # 4. Double-click nested `FFT_Result (Vocoder) -> masks` -> restores as napari Labels layer
        msk_it = _find_child(fft_it, "masks")
        sw.on_tree_item_double_clicked(msk_it, 0)
        msk_lyr = next(l for l in vm.layers if l.name.endswith("masks"))
        assert type(msk_lyr).__name__ == "Labels"

        # 5. Double-click `Single-Cell Data` -> opens CellExplorerWidget with the table
        tbl_it = _find_child(ws_item, "Single-Cell Data")
        sw.on_tree_item_double_clicked(tbl_it, 0)
        assert sw.cell_explorer is not None
        assert len(sw.cell_explorer.df) == 2
    finally:
        if sw.cell_explorer is not None:
            sw.cell_explorer.close()
        sw.close()
        app.processEvents()
