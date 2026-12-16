"""Integration tests for lazy long-movie streaming, Wave Navigator Scout, ROI extraction, and STFT widgets."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import time
import numpy as np
import tifffile

import napari
import napari.viewer
from napari.components import ViewerModel
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._stft_widget as stft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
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
    raise AssertionError("Timed out awaiting SpectralWidget background worker")


def _write_test_ome_tiff(path: Path, T: int = 120, H: int = 48, W: int = 48, dt_s: float = 8.0) -> Path:
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    mask = ((yy >= 10) & (yy < 28) & (xx >= 12) & (xx < 30)).astype(np.float32)
    f_hz = np.linspace(0.022, 0.048, T, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(f_hz) * dt_s
    arr = np.clip(
        210.0 + 30.0 * np.exp(-t / 300.0)[:, None, None] + 45.0 * np.sin(phase)[:, None, None] * mask[None, :, :],
        0,
        65535,
    ).astype(np.uint16)
    tifffile.imwrite(
        str(path),
        arr,
        compression="zlib",
        ome=True,
        metadata={
            "axes": "TYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 0.46,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.46,
            "PhysicalSizeYUnit": "um",
        },
    )
    return path


def test_long_movie_lazy_load_inspector_scout_roi_stft_tracker(tmp_path):
    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    tif_path = _write_test_ome_tiff(tmp_path / "long_fm_test.ome.tif")
    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    long_mod.current_viewer = lambda: vm

    widget = SpectralWidget(vm, use_gpu=False)
    try:
        tab_names = [widget.toolbox_tabs.tabText(i) for i in range(widget.toolbox_tabs.count())]
        assert "Long Movie" in tab_names
        assert hasattr(widget, "stream_long_button")
        assert hasattr(widget, "stft_gui")
        assert hasattr(widget, "spectrogram_combo")
        assert hasattr(widget, "detrend_check")

        # 1. Stream movie lazily without full load
        layer = widget.load_lazy_stream(str(tif_path))
        assert layer is not None
        assert getattr(layer.data, "is_lazy", False) is True
        assert layer.data.ndim == 4
        assert layer.data.shape == (120, 1, 48, 48)

        # 2. Pixel click + High-Pass Detrend + STFT (mHz) spectrogram toggle
        widget.last_layer = layer
        widget.last_x = 18
        widget.last_y = 20
        widget.process_pixel(layer, 18, 20)
        assert widget.canvas is not None
        assert len(widget.cwt_magnitudes) == 1

        widget.detrend_check.setChecked(True)
        widget.spectrogram_combo.setCurrentText("STFT (mHz)")
        app.processEvents()
        assert widget.detrend_pixel is True
        assert widget.spectrogram_mode == "STFT (mHz)"
        widget.update_time_cursor()

        # 3. Run Wave Navigator Scout through widget Signal dispatch
        vm.layers.selection.active = layer
        long_mod.wave_navigator_scout_widget.window_s.value = 160.0
        long_mod.wave_navigator_scout_widget.step_s.value = 80.0
        long_mod.wave_navigator_scout_widget.min_freq_mhz.value = 10.0
        long_mod.wave_navigator_scout_widget.max_freq_mhz.value = 60.0
        long_mod.wave_navigator_scout_widget.detrend_window.value = 15
        long_mod.wave_navigator_scout_widget.downsample_by.value = 0.5
        long_mod.wave_navigator_scout_widget.use_gpu.value = False
        long_mod.wave_navigator_scout_widget()
        _await_condition(app, lambda: "Nav_Activity_Heatmap" in [l.name for l in vm.layers])
        for nm in ("Nav_Wave_Amp", "Nav_FM_Freq_mHz", "Nav_Activity_Heatmap"):
            assert nm in [l.name for l in vm.layers]

        # 4. Extract Stream ROI
        vm.layers.selection.active = layer
        long_mod.extract_stream_roi_widget.y_start.value = 8
        long_mod.extract_stream_roi_widget.y_end.value = 34
        long_mod.extract_stream_roi_widget.x_start.value = 10
        long_mod.extract_stream_roi_widget.x_end.value = 36
        long_mod.extract_stream_roi_widget.t_start.value = 0
        long_mod.extract_stream_roi_widget.t_end.value = 100
        long_mod.extract_stream_roi_widget.t_stride.value = 1
        long_mod.extract_stream_roi_widget.downsample_by.value = 1.0
        long_mod.extract_stream_roi_widget.name_suffix.value = "ROI"
        long_mod.extract_stream_roi_widget()
        _await_condition(app, lambda: "long_fm_test_ROI" in [l.name for l in vm.layers])
        roi_layer = vm.layers["long_fm_test_ROI"]
        assert roi_layer.data.shape == (100, 1, 26, 26)

        # 5. Run STFT GUI Widget on ROI layer
        vm.layers.selection.active = roi_layer
        stft_mod.stft_gui_widget.min_freq_mhz.value = 10.0
        stft_mod.stft_gui_widget.max_freq_mhz.value = 60.0
        stft_mod.stft_gui_widget.n_fft.value = 64
        stft_mod.stft_gui_widget.hop_length.value = 4
        stft_mod.stft_gui_widget.detrend_window.value = 15
        stft_mod.stft_gui_widget.use_gpu.value = False
        stft_mod.stft_gui_widget.normalize_histogram.value = False
        stft_mod.stft_gui_widget()
        _await_condition(app, lambda: "stft_freq" in [l.name for l in vm.layers])
        assert "stft_amp" in [l.name for l in vm.layers]
        all_tree_labels = []
        for i in range(widget.results_tree.topLevelItemCount()):
            top_it = widget.results_tree.topLevelItem(i)
            all_tree_labels.append(top_it.text(0))
            for j in range(top_it.childCount()):
                all_tree_labels.append(top_it.child(j).text(0))
        assert any("STFT_Result" in lbl for lbl in all_tree_labels)

        # 6. Run FM Ridge & Flash Tracker
        long_mod.fm_ridge_tracker_widget.z_min.value = 1.5
        long_mod.fm_ridge_tracker_widget.min_freq_mhz.value = 12.0
        long_mod.fm_ridge_tracker_widget.max_freq_mhz.value = 58.0
        long_mod.fm_ridge_tracker_widget.smooth_sigma.value = 0.8
        long_mod.fm_ridge_tracker_widget.upscale.value = 1
        long_mod.fm_ridge_tracker_widget()
        _await_condition(app, lambda: "FM_Barcode_Movie_RGB" in [l.name for l in vm.layers])
        rgb_layer = vm.layers["FM_Barcode_Movie_RGB"]
        assert rgb_layer.rgb is True
    finally:
        widget.close()
