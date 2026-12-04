# AGENTS.md — `napari-cellstream`

`napari-cellstream` (`v0.2.0`) provides interactive napari exploration for `cellstream` time-lapse, spectral (FFT / CWT), volumetric 3D/5D, and phase-field datasets.

## 1. Architecture & Entry Points (`napari_cellstream/`)

- **`_plugin.py` (`make_spectral_widget`)**: npe2 widget factory (`napari.yaml` command `napari_cellstream.make_spectral_widget`). Auto-detects CUDA / Apple Silicon (`mps`) GPU acceleration without blocking popups, displays `splash.png`, calls `cellstream.viz.patch_napari_for_torch()`, and instantiates `SpectralWidget(viewer, use_gpu=...)` with a live bottom hardware & memory telemetry footer bar.
- **`spectral_analyzer.py` (`SpectralWidget`)**: Main dockable Qt coordinator hosting:
  - **Unified `Open Movie` & Zarr I/O**: Memory-safe loading via `cellstream.metadata.inspect_file_metadata`, `plan_memory_strategy`, and `load_image(..., return_metadata=True)` (`Auto | In-Memory | Lazy Stream | 3D / SPIM`), live editable `dt (s)` chip (`dt_spin`), and lazy Zarr-backed array wrappers for multi-hour datasets.
  - **Pixel Inspector (`process_pixel`) + `Sync Band -> Transforms`**: Shift+Click interactive pixel plots showing raw time series, frequency domain spectrum (plotted in **mHz** via `fs_hz` from `layer.metadata["acquisition"]`), and live `cellstream.cwt.cwt` scalogram, plus one-click syncing of inspected frequency bands to FFT (`max_freq_mhz`), CWT (`use_mhz_band`, `min_freq_mhz`–`max_freq_mhz`), and STFT widgets.
  - **Results History Tree**: Hierarchical result storage (`QTreeWidget`) with `Write to Zarr` / `Load Zarr` compatible with both Zarr v2 and Zarr v3 (`cellstream.io.write_to_zarr`, DataFrame Parquet/CSV saving via `save_dataframe_safely`) and `Export .toml` to serialize reproducible `cellstream run` pipelines.
- **`@magicgui` + `@thread_worker` Panels**:
  - `_fft_widget.py` (`fft_gui_widget`): Non-blocking batched FFT feature computation (`cellstream.fft.generate_fft_features`) with `max_freq_mhz` constraint and cancel support.
  - `_cwt_widget.py` (`generate_cwt_features_widget`): Filter-bank CWT feature computation (`cellstream.cwt.utils.generate_cwt_image_cellstreams`) supporting physical `use_mhz_band` bounds; emits 4D `(T, C, Y, X)` viewer layers when `num_filter_banks == 1` while retaining canonical tensors in Results History.
  - `_stft_widget.py` (`stft_gui_widget`): Rolling short-time spectral & FM-frequency computation (`Generate STFT features`) tuned for long, non-stationary movies.
  - **Sidebar Tab Container (`toolbox_tabs`)**:
    - **Image Toolbox** (`_image_tools_widgets.py`): `downsample_gui_widget`, `false_color_widget`, `hilbert_transform_widget`, `fir_filter_widget`, `image_registration_widget`, `pixel_profile_widget`, `landscape_generation_widget`, `hann_filter_widget`, `temporal_convolution_widget`, `phase_features_widget`.
    - **3D Tools** (`_3d_tools_widgets.py`, `ALL_3D_TOOLS`): `register_3d_widget` (3D Z-Stack Registration), `volumetric_vocoder_3d_widget` (3D Volumetric FM Barcode), `raycast_3d_widget` (3D Raycast & Turntable), `wave_cutaway_3d_widget` (3D Cutaway Wave Playback).
    - **Long Movie** (`_long_movie_widgets.py`, `ALL_LONG_MOVIE_TOOLS`): `wave_navigator_scout_widget` (Wave Navigator Scout), `extract_stream_roi_widget` + `Grab Bounds from Shapes / View` (`grab_roi_bounds`), `fm_ridge_tracker_widget` (FM Ridge & Flash Tracker).

## 2. Metadata & Scale Propagation Rules

- `load_image` attaches `AcquisitionMetadata.to_dict()` under `layer.metadata["acquisition"]` and resolves physical voxel scaling via `_resolve_napari_scale(arr, acq_meta)` using `voxel_um` (`z`, `y`, `x`) for 3D `(Z, Y, X)`, 4D `(1, z, y, x)`, and 5D `(1, z, 1, y, x)` layers.
- Preserve `layer.metadata["acquisition"]` and `layer.scale` / `layer.translate` across downstream layers so Pixel Inspector keeps accurate `Frequency (mHz)` axes and Zarr exports retain hardware provenance.

## 3. Headless & Offscreen Qt Guidelines

- Set offscreen Qt + cache env vars when running headlessly:
  ```bash
  QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl_cache XDG_CONFIG_HOME=/tmp/xdg_config python ...
  ```
- Under `QT_QPA_PLATFORM=offscreen` without an OpenGL context, avoid instantiating a full VisPy `napari.Viewer()` (`QOpenGLWidget`). Instead, initialize `napari._qt.qt_event_loop.get_qapp()`, construct `napari.components.ViewerModel()`, and mount `SpectralWidget(viewer_model, use_gpu=...)` (or napari Qt panels from `napari._qt`).
- Keep `PyQt6` compatibility in mind when grabbing widgets/frames (`QImage.sizeInBytes()` rather than `byteCount()`).
- When producing GUI screencast tutorials, follow [TUTORIAL_VIDEOS_GUIDELINES.md](TUTORIAL_VIDEOS_GUIDELINES.md) (Call-and-Response typewriter cadence, Arial/Helvetica typography, genuine widget interaction, and 5% lo-fi audio bed).
