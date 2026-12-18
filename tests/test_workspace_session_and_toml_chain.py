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
        fg.return_full_spectra.value = True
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

        # Now run kept Vocoder + Dual-Phase Lock-In FFT (compact 2D only, no 4D full spectra!)
        vm.layers.selection.active = aligned_lyr
        fg.return_full_spectra.value = False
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

        # 6. Export full-chain .toml (default output_mode="compact") and ACTUALLY EXECUTE IT via cellstream CLI!
        toml_p = tmp_path / "exported_chain.toml"
        toml_txt = sw.export_result_to_toml(str(toml_p), show_dialog=False)
        assert toml_txt is not None and toml_p.exists()
        assert 'output_mode = "compact"' in toml_txt
        assert "images =" in toml_txt
        assert 'type = "lag_align"' in toml_txt
        assert 'type = "fft"' in toml_txt
        assert 'type = "dual_phase_unmix"' in toml_txt
        # Minimal canonical dialect omits boilerplate defaults (ingest, process_full_field, save_full_spectra=false)
        assert 'type = "ingest"' not in toml_txt
        assert "process_full_field" not in toml_txt

        # Verify explicit `output_mode="tables"` and `output_mode="full"` exports too
        assert 'output_mode = "tables"' in sw.export_result_to_toml(output_mode="tables", show_dialog=False)
        assert 'output_mode = "full"' in sw.export_result_to_toml(output_mode="full", show_dialog=False)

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
        sw.fft_gui.return_full_spectra.value = False
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_phase.value = False
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.query_carrier_peaks.value = True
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
            output_mode="tables",
            show_dialog=False,
        )
        assert toml_batch is not None
        assert f'images = "{tmp_path}"' in toml_batch
        assert 'output_mode = "tables"' in toml_batch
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


def test_attach_masks_from_tif_seg_npy_and_wysiwyg_detach(tmp_path):
    """Attach Cellpose masks (.tif and _seg.npy) from Masks & Aggregate tab -> Workspace, .toml, Zarr, and WYSIWYG detach."""
    from napari._qt.qt_event_loop import get_qapp
    import zarr

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        img_p, msk_tif, mask_arr = _write_synthetic_3ch_tif_and_mask(tmp_path, T=32, H=16, W=16)

        # Create a Cellpose-style `_seg.npy` dict file as well
        seg_npy = tmp_path / "cellpose_demo_seg.npy"
        np.save(str(seg_npy), {"masks": mask_arr.astype(np.uint16), "outlines": np.zeros_like(mask_arr)}, allow_pickle=True)

        # Open movie to create Workspace (no masks attached yet)
        sw.open_smart_movie(str(img_p), mode="Load to RAM")
        app.processEvents()
        ws_item = sw.results_tree.topLevelItem(0)
        ws_dict = sw.results_dict[id(ws_item)]
        assert "masks" not in ws_dict

        # 1. Attach Cellpose `_masks.tif` via Masks & Aggregate -> Attach Masks
        sw.select_tool("Masks & Aggregate", "Attach Masks")
        am = sw.attach_masks_gui
        am.mask_source.value = "From File (TIFF / PNG / NPY)"
        am.mask_file.value = msk_tif
        am.add_to_viewer.value = True
        am()
        app.processEvents()

        assert "masks" in ws_dict and ws_dict["masks"].shape == (16, 16)
        assert any(ws_item.child(i).text(0) == "masks" for i in range(ws_item.childCount()))
        assert any(l.name == msk_tif.stem and type(l).__name__ == "Labels" for l in vm.layers)
        assert "masks" in ws_item.text(1)

        # Exported .toml immediately adapts `ingest` to include `masks = ...` (single-file & batch folder)
        toml_single = sw.export_result_to_toml(show_dialog=False)
        assert toml_single is not None
        assert f'masks = "{msk_tif.resolve()}"' in toml_single
        toml_batch = sw.export_result_to_toml(batch_folder_mode=True, show_dialog=False)
        assert f'masks = "{tmp_path.resolve()}"' in toml_batch

        # Write to Zarr includes `/masks`
        z_out = tmp_path / "with_attached_masks.zarr"
        sw.save_result_to_zarr(file_path=str(z_out), include_raw_timeseries=False, show_dialog=False)
        zg = zarr.open_group(str(z_out), mode="r")
        assert "masks" in zg and zg["masks"].shape == (16, 16)

        # 2. Replace with Cellpose `_seg.npy` dict file (updates existing `masks` node in-place, no duplicate rows!)
        am.mask_file.value = seg_npy
        am.add_to_viewer.value = True
        am()
        app.processEvents()
        mask_children = [ws_item.child(i) for i in range(ws_item.childCount()) if ws_item.child(i).text(0) == "masks"]
        assert len(mask_children) == 1
        assert f'masks = "{seg_npy.resolve()}"' in sw.export_result_to_toml(show_dialog=False)

        # 3. WYSIWYG detach: deleting the `masks` row removes it from Workspace & exported .toml!
        sw.results_tree.setCurrentItem(mask_children[0])
        sw.delete_selected_result()
        app.processEvents()
        assert "masks" not in ws_dict
        assert 'masks =' not in sw.export_result_to_toml(show_dialog=False)
    finally:
        sw.attach_masks_gui.mask_source.value = "From File (TIFF / PNG / NPY)"
        sw.close()
        app.processEvents()


def test_fft_full_spectra_and_query_section_toggles(tmp_path):
    """Verify FFT 'Full 4D Spectra' (default OFF) vs 'Query Carrier Features' (default ON, Vocoder ON) toggles."""
    import inspect
    import pytest
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        sw.show()
        img_p, _, _ = _write_synthetic_3ch_tif_and_mask(tmp_path, T=48, H=16, W=16)
        mov_lyr = sw.open_smart_movie(str(img_p), mode="Load to RAM")
        app.processEvents()
        vm.layers.selection.active = mov_lyr

        sw.select_tool("Spectral", "FFT Features")
        fg = sw.fft_gui

        # 1. Check signature defaults: Full 4D Spectra OFF, Query Carrier Features ON, Vocoder ON
        sig = inspect.signature(fg._function).parameters
        assert sig["return_full_spectra"].default is False
        assert sig["query_carrier_peaks"].default is True
        assert sig["use_vocoder"].default is True

        # Reset widget to defaults and verify progressive disclosure visibility
        fg.return_full_spectra.value = False
        fg.query_carrier_peaks.value = True
        fg.use_vocoder.value = True
        fg.return_lock_in.value = False
        app.processEvents()

        assert fg.return_amplitude.visible is False
        assert fg.return_norm_amp.visible is False
        assert fg.return_phase.visible is False
        assert fg.return_z_score.visible is False
        assert fg.carrier_channel.visible is True
        assert fg.use_vocoder.visible is True
        assert fg.compensate_channel_delays.visible is True
        assert fg.return_lock_in.visible is True
        assert fg.lock_in_phase_mode.visible is False

        # 2. Running with default toggles produces compact 2D Vocoder maps ONLY (no 4D stacks!)
        fg.use_gpu.value = False
        fg.use_mhz_band.value = True
        fg.min_freq_mhz.value = 20.0
        fg.max_freq_mhz.value = 120.0
        fg()
        ws_item = sw.results_tree.topLevelItem(0)
        _await(app, lambda: any(ws_item.child(i).text(0).startswith("FFT_Vocoder_") for i in range(ws_item.childCount())))
        voc_item = next(ws_item.child(i) for i in range(ws_item.childCount()) if ws_item.child(i).text(0).startswith("FFT_Vocoder_"))
        voc_dict = sw.results_dict[id(voc_item)]
        assert "full_amplitude" not in voc_dict
        assert "queried_amplitude" in voc_dict and voc_dict["queried_amplitude"].ndim == 3
        # Default `save_full_spectra = false` is omitted from minimal exported `.toml`
        assert "save_full_spectra" not in sw.export_result_to_toml(show_dialog=False)

        # 3. Turning ON 'Full 4D Spectra' reveals 4D controls and emits 4D stacks + `save_full_spectra = true`
        vm.layers.selection.active = mov_lyr
        fg.return_full_spectra.value = True
        fg.query_carrier_peaks.value = False
        app.processEvents()
        assert fg.return_amplitude.visible is True
        assert fg.return_z_score.visible is True
        assert fg.carrier_channel.visible is False
        assert fg.use_vocoder.visible is False
        assert fg.return_lock_in.visible is False
        fg()
        _await(app, lambda: any(ws_item.child(i).text(0).startswith("FFT_Result_") for i in range(ws_item.childCount())))
        full_item = next(ws_item.child(i) for i in range(ws_item.childCount()) if ws_item.child(i).text(0).startswith("FFT_Result_"))
        full_dict = sw.results_dict[id(full_item)]
        assert "full_amplitude" in full_dict and full_dict["full_amplitude"].ndim == 4
        assert "save_full_spectra = true" in sw.export_result_to_toml(show_dialog=False)

        # 4. Unchecking BOTH output sections raises a clean ValueError
        vm.layers.selection.active = mov_lyr
        fg.return_full_spectra.value = False
        fg.query_carrier_peaks.value = False
        with pytest.raises(ValueError, match="Enable at least one FFT output section"):
            fg()
    finally:
        sw.fft_gui.return_full_spectra.value = False
        sw.fft_gui.return_amplitude.value = True
        sw.fft_gui.return_phase.value = False
        sw.fft_gui.return_z_score.value = True
        sw.fft_gui.query_carrier_peaks.value = True
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.return_lock_in.value = False
        sw.close()
        app.processEvents()


def test_load_and_apply_workflow_toml_and_starter_presets(tmp_path):
    """Verify 2-row Results bar menu, .toml file replay onto a new Workspace, channel validation, and starter preset replay."""
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream._workflow_replay import (
        STARTER_WORKFLOW_PRESETS,
        parse_workflow_toml,
        validate_workflow_against_workspace,
    )

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. All built-in starter presets parse cleanly as valid TOML workflows
        assert len(STARTER_WORKFLOW_PRESETS) >= 5
        for preset in STARTER_WORKFLOW_PRESETS:
            parsed = parse_workflow_toml(preset["toml"])
            assert len(parsed["stages"]) >= 2

        # 2. Create Movie B (synthetic 3-ch Dual-Phase movie) + attach masks via Masks & Aggregate -> Attach Masks
        img_p, msk_p, _ = _write_synthetic_3ch_tif_and_mask(tmp_path, T=96, H=24, W=24)
        sw.open_smart_movie(str(img_p), mode="Load to RAM")
        app.processEvents()
        ws_b_item = sw.results_tree.topLevelItem(0)
        ws_b_dict = sw.results_dict[id(ws_b_item)]

        sw.select_tool("Masks & Aggregate", "Attach Masks")
        sw.attach_masks_gui.mask_source.value = "From File (TIFF / PNG / NPY)"
        sw.attach_masks_gui.mask_file.value = msk_p
        sw.attach_masks_gui.add_to_viewer.value = True
        sw.attach_masks_gui()
        app.processEvents()

        # Verify channel-mismatch advisory catches out-of-range channel on a 2-ch mock dict
        p_live3 = parse_workflow_toml(
            next(p["toml"] for p in STARTER_WORKFLOW_PRESETS if p["id"] == "dual_phase_unmix_live_3ch")
        )
        warns_2ch = validate_workflow_against_workspace(
            p_live3, {"raw_timeseries": np.zeros((16, 2, 8, 8), dtype=np.float32)}
        )
        assert any("seat_2_channel = 2" in w for w in warns_2ch)

        # 3. Write an exported Movie A `.toml` (with a completely fake/non-existent Movie A ingest path!)
        #    and apply it directly onto Movie B's active Workspace!
        movie_a_toml = tmp_path / "movie_a_exported.toml"
        movie_a_toml.write_text(
            """
[defaults]
carrier_channel = 0
use_gpu = false

[[jobs]]
name = "ingest_movie"
type = "ingest"
images = "/nonexistent/path/from/movie_A.nd2"
masks = "/nonexistent/path/from/movie_A_masks.tif"
z_policy = "max"

[[jobs]]
name = "lag_align_channels"
type = "lag_align"
channel_delays_s = [0.025, 0.091, 0.182]
align_to_channel = 0

[[jobs]]
name = "fft_vocoder"
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 120.0
normalize_histogram = false
detrend_degree = 1
window = "hann"
vocoder = true
lock_in = true
phase_mode = "dual_phase"
spatial_weight = "carrier"
save_cell_table = true

[[jobs]]
name = "unmix_dual_phase"
type = "dual_phase_unmix"
source = "fft"
readout_channel = 1
seat_1_angle_deg = 0.0
seat_2_source = "carrier_channel"
seat_2_channel = 2
seat_2_offset_deg = 0.0
""",
            encoding="utf-8",
        )

        worker = sw.apply_workflow_toml(file_path=str(movie_a_toml), show_dialog=False, open_explorer=True)
        assert worker is not None
        _await(app, lambda: "tables" in ws_b_dict and "fft_cells" in ws_b_dict["tables"], timeout_s=45.0)

        # Verify Workspace B recorded the exact replayed chain (with Movie B's ingest path intact!)
        assert [s["type"] for s in ws_b_dict["_pipeline_log"]] == [
            "ingest",
            "lag_align",
            "fft",
            "dual_phase_unmix",
        ]
        reexported = sw.export_result_to_toml(show_dialog=False)
        assert str(img_p.name) in reexported
        assert "movie_A.nd2" not in reexported

        # Verify physics of replayed 2x2 unmixing on Movie B!
        df_b = ws_b_dict["tables"]["fft_cells"]
        assert len(df_b) == 2
        r1 = df_b.loc[df_b["cell_id"] == 1].iloc[0]
        r2 = df_b.loc[df_b["cell_id"] == 2].iloc[0]
        assert float(r1["seat_1_amp"]) > 3.0 and float(r1["seat_2_amp"]) > 2.0
        assert abs(float(r2["seat_1_amp"])) < 1.0 and float(r2["seat_2_amp"]) > 3.5
        assert sw.cell_explorer is not None and len(sw.cell_explorer.df) == 2

        # 4. Dynamic `Load / Apply .toml` menu lists Load file, Copy from Open Workspace (with Movie B!), and Starter Presets
        sw._populate_apply_workflow_menu()
        top_texts = [a.text() for a in sw.apply_workflow_menu.actions() if a.text()]
        assert "Load .toml File..." in top_texts
        assert "Copy from Open Workspace" in top_texts
        assert "Starter Presets (.toml)" in top_texts

        # 5. Open a 2nd Workspace (no masks!) and apply the built-in `fm_vocoder_autoseg` starter preset!
        sw.open_smart_movie(str(img_p), mode="Load to RAM")
        app.processEvents()
        ws_c_item = sw.results_tree.topLevelItem(1)
        ws_c_dict = sw.results_dict[id(ws_c_item)]
        sw.results_tree.setCurrentItem(ws_c_item)
        app.processEvents()

        from napari_cellstream._workflow_replay import get_starter_preset_by_id
        preset_toml = get_starter_preset_by_id("fm_vocoder_autoseg")["toml"]
        preset_toml = preset_toml.replace("use_gpu = true", "use_gpu = false").replace("max_freq_mhz = 65.0", "max_freq_mhz = 120.0")
        w2 = sw.apply_workflow_toml(toml_text=preset_toml, show_dialog=False, open_explorer=False)
        assert w2 is not None
        _await(app, lambda: "masks" in ws_c_dict and "tables" in ws_c_dict and "fft_cells" in ws_c_dict["tables"], timeout_s=45.0)
        assert int(np.sum(np.unique(ws_c_dict["masks"]) > 0)) >= 1
        assert len(ws_c_dict["tables"]["fft_cells"]) >= 1
        _await(app, lambda: sw.apply_workflow_button.text() == "Load / Apply .toml", timeout_s=5.0)
        assert sw.apply_workflow_button.menu() is sw.apply_workflow_menu
        assert "Applied workflow:" in sw.status_label.text()
    finally:
        if sw.cell_explorer is not None:
            sw.cell_explorer.close()
        sw.close()
        app.processEvents()


def test_workflow_nested_progress_indeterminate_and_cancel():
    """Verify nested Napari progress bars support indeterminate pulse (total=0), determinate ETA, and native Cancel."""
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()

    class _AbortBox:
        _abort_flag = False

    box = _AbortBox()
    cancelled = []
    p_parent, em_parent, _ = tools_mod._setup_progress(
        box, "Workflow (0/3)", cancel_cb=lambda: cancelled.append(True)
    )
    p_child, em_child, MockTqdm = tools_mod._setup_progress(
        box, "Preparing movie", nest_under=p_parent
    )
    try:
        assert p_child.nest_under is p_parent
        seen_totals = []
        seen_etas = []
        p_child.events.total.connect(lambda e: seen_totals.append(e.value))
        p_child.events.eta.connect(lambda e: seen_etas.append(e.value))

        # 1. Indeterminate busy pulse when total=0
        em_child.stage_signal.emit("[1/3] FM auto-segmentation", 0)
        app.processEvents()
        assert seen_totals[-1] == 0
        assert seen_etas[-1] == "working..."

        # 2. Smooth transition to determinate batched ETA via MockTqdm
        for _ in MockTqdm(range(4), desc="[2/3] Vocoder batches"):
            pass
        app.processEvents()
        assert seen_totals[-1] == 4
        assert "4/4" in seen_etas[-1] and "100%" in seen_etas[-1]

        # 3. Native Napari cancelable_progress cancel triggers callback
        if hasattr(p_parent, "cancel"):
            p_parent.cancel()
            assert cancelled == [True]
    finally:
        p_child.close()
        p_parent.close()
        app.processEvents()


def test_compact_zarr_offline_cell_traces_and_linked_video_loading(tmp_path):
    """Compact `.zarr` stores work 100% offline across all 4 Inspector modes via stapled `cell_traces` AND double-click to stream linked raw video on demand."""
    import shutil
    import cellstream as cs
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    img_p, _msk_p, _ = _write_synthetic_3ch_tif_and_mask(tmp_path, T=64, H=24, W=24)
    out_dir = tmp_path / "compact_out"
    toml_p = tmp_path / "compact_pipe.toml"
    toml_p.write_text(
        f"""
[defaults]
output = "{out_dir}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
name = "ingest_movie"
type = "ingest"
images = "{img_p}"
z_policy = "max"

[[jobs]]
name = "fft_vocoder"
type = "fft"
process_full_field = true
save_full_spectra = false
save_cell_table = true
min_freq_mhz = 20.0
max_freq_mhz = 120.0
detrend_degree = 1
window = "hann"
vocoder = true
lock_in = true
phase_mode = "dual_phase"
spatial_weight = "carrier"

[[jobs]]
name = "fm_auto_segment"
type = "segment_domains"
segment_method = "isofreq"
z_thresh = "auto"
freq_cliff_mhz = "auto"
min_area_px = "auto"
fill_holes = true

[[jobs]]
name = "unmix_dual_phase"
type = "dual_phase_unmix"
source = "fft"
readout_channel = 1
seat_1_angle_deg = 0.0
seat_2_source = "fixed"
seat_2_angle_deg = -34.0
""",
        encoding="utf-8",
    )
    cs.run_pipeline(toml_p)
    zp = out_dir / "demo_dual_phase.zarr"
    assert zp.exists()

    # Temporarily move the original raw TIFF away to prove 100% offline inspection works from stapled `cell_traces`!
    stashed_img = tmp_path / "stashed_raw.tif"
    shutil.move(str(img_p), str(stashed_img))

    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        root_item, ws_dict = sw.load_result_from_zarr(str(zp), show_dialog=False)
        app.processEvents()
        assert root_item is not None and "cell_traces" in ws_dict
        assert "raw_timeseries" not in ws_dict

        # Verify `raw_timeseries (linked)` row is present right inside the loaded Workspace tree
        linked_row = None
        for i in range(root_item.childCount()):
            ch = root_item.child(i)
            if ch.text(0) == "raw_timeseries (linked)":
                linked_row = ch
                break
        assert linked_row is not None
        assert "locate:" in linked_row.text(1).lower()

        # Open Cell Explorer -> automatically picks `fft_cells` (with seat_1_amp / seat_2_amp!), NOT bare `cells`!
        ce = sw.open_selected_in_cell_explorer()
        app.processEvents()
        assert ce is not None
        assert ce.x_combo.currentText() == "seat_1_amp"
        assert ce.y_combo.currentText() == "seat_2_amp"
        assert ce.load_video_btn.isHidden() is False
        assert ce.load_video_btn.text() == "Locate Video"

        # Click a cell and toggle ALL 4 Inspector modes with ZERO raw video on disk!
        first_cid = int(ce.df["cell_id"].iloc[0])
        for mode_name, expected_tag in [
            ("Peak Carrier px", "Peak px"),
            ("Phase-Aligned (Continuous)", "Phase-Aligned"),
            ("Pole A-B (Carrier-Aligned)", "Pole A-B"),
            ("Cell Mean", "Cell Mean"),
        ]:
            ce.inspector_mode_combo.setCurrentText(mode_name)
            ce.select_cell(first_cid)
            app.processEvents()
            assert sw._last_custom_traces is not None
            assert sw._last_custom_traces.shape == (64, 3)
            assert f"Cell {first_cid} ({expected_tag})" in sw._last_custom_trace_meta["channel_titles"][0]

        # Now restore the original TIFF and double-click `raw_timeseries (linked)` to lazy-stream it onto Napari!
        shutil.move(str(stashed_img), str(img_p))
        sw.on_tree_item_double_clicked(linked_row, 0)
        app.processEvents()
        assert "raw_timeseries" in ws_dict
        assert getattr(ws_dict["raw_timeseries"], "is_lazy", False) is True
        assert linked_row.text(0) == "raw_timeseries"
        assert "LazyStream" in linked_row.text(1)
        assert any("(Lazy)" in l.name for l in vm.layers)
        assert ce.load_video_btn.isHidden() is True
    finally:
        if sw.cell_explorer is not None:
            sw.cell_explorer.close()
        sw.close()
        app.processEvents()


def test_lock_in_smooth_px_gui_toml_and_replay(tmp_path):
    """Verify `lock_in_smooth_px` across FFT/CWT/STFT GUI widgets, minimal TOML export, and replay."""
    from napari._qt.qt_event_loop import get_qapp
    from napari_cellstream._workflow_replay import execute_workflow_on_workspace_data, parse_workflow_toml

    app = get_qapp()
    vm = ViewerModel()
    _patch_viewer(vm)
    sw = SpectralWidget(vm, use_gpu=False)
    try:
        # 1. All 3 Spectral widgets expose `lock_in_smooth_px` (default 0.0, revealed with `return_lock_in`)
        for w in (sw.fft_gui, sw.cwt_gui, sw.stft_gui):
            assert hasattr(w, "lock_in_smooth_px")
            assert float(w.lock_in_smooth_px.value) == 0.0
            w.return_lock_in.value = False
            app.processEvents()
            assert w.lock_in_smooth_px.enabled is False
            assert w.lock_in_smooth_px.native.isHidden() is True
            w.return_lock_in.value = True
            app.processEvents()
            assert w.lock_in_smooth_px.enabled is True
            assert w.lock_in_smooth_px.native.isHidden() is False

        # 2. Run FFT with `lock_in_smooth_px = 2.0`, verify minimal TOML emits it and hides `lock_in_x_smooth` from layers
        img_p, msk_p, _ = _write_synthetic_3ch_tif_and_mask(tmp_path, T=48, H=20, W=20)
        sw.open_smart_movie(str(img_p), mode="In-Memory")
        app.processEvents()

        sw.fft_gui.use_gpu.value = False
        sw.fft_gui.return_full_spectra.value = False
        sw.fft_gui.query_carrier_peaks.value = True
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.carrier_channel.value = 0
        sw.fft_gui.return_lock_in.value = True
        sw.fft_gui.lock_in_smooth_px.value = 2.0
        sw.fft_gui.min_bin.value = 2
        sw.fft_gui.max_bin.value = 16
        sw.fft_gui()
        _await(app, lambda: any(l.name == "FFT_lock_in" for l in vm.layers))

        assert not any("lock_in_x_smooth" in l.name for l in vm.layers)
        toml_sm = sw.export_result_to_toml(show_dialog=False)
        assert toml_sm is not None
        assert "lock_in_smooth_px = 2.0" in toml_sm

        # 3. Replay that exported TOML on the Workspace and verify `lock_in_x_smooth` is produced cleanly
        ws_item = sw.results_tree.topLevelItem(0)
        ws_dict = sw.results_dict[id(ws_item)]
        parsed = parse_workflow_toml(toml_sm)
        rep = execute_workflow_on_workspace_data(
            raw_movie=ws_dict["raw_timeseries"],
            acq_meta=dict((ws_dict.get("_attrs") or {}).get("acquisition") or {}),
            existing_masks=ws_dict.get("masks"),
            parsed=parsed,
        )
        fft_step = next(r for r in rep["results"] if r["step_type"] == "fft")
        assert fft_step["data_value"]["_attrs"]["lock_in_smooth_px"] == 2.0
        assert "lock_in_x_smooth" in fft_step["data_value"]
        assert "lock_in_x" in fft_step["data_value"]
    finally:
        for w in (sw.fft_gui, sw.cwt_gui, sw.stft_gui):
            w.return_lock_in.value = False
            w.lock_in_smooth_px.value = 0.0
        sw.close()
        app.processEvents()
