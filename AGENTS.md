# AGENTS.md — `napari-cellstream`

`napari-cellstream` (`v0.2.0`) provides interactive napari exploration for `cellstream` time-lapse, spectral (FFT / CWT), volumetric 3D/5D, and phase-field datasets.

## 1. Architecture & Entry Points (`napari_cellstream/`)

- **`_plugin.py` (`make_spectral_widget`)**: npe2 widget factory (`napari.yaml` command `napari_cellstream.make_spectral_widget`). Prompts for GPU mode (sets `SSQ_GPU`), displays `splash.png`, calls `cellstream.viz.patch_napari_for_torch()`, and instantiates `SpectralWidget(viewer, use_gpu=...)`.
- **`spectral_analyzer.py` (`SpectralWidget`)**: Main dockable Qt coordinator hosting:
  - **Load Image / Zarr I/O**: Memory-safe loading via `cellstream.metadata.inspect_file_metadata`, `plan_memory_strategy`, and `load_image(..., return_metadata=True)` with `z_policy` support and automatic downsampling safeguards for large stacks.
  - **Pixel Inspector (`process_pixel`)**: Shift+Click interactive pixel plots showing raw time series, frequency domain spectrum (plotted in **mHz** via `fs_hz` from `layer.metadata["acquisition"]`, fraction of Nyquist, or FFT bin), and live `ssqueezepy.cwt` scalogram.
  - **Results History Tree**: Hierarchical result storage (`QTreeWidget`) with `Write to Zarr` / `Load Zarr` compatible with both Zarr v2 and Zarr v3 (`cellstream.io.write_to_zarr` with fallback `local_write_to_zarr` / `local_load_zarr_to_dict`).
- **`@magicgui` + `@thread_worker` Panels**:
  - `_fft_widget.py` (`fft_gui_widget`): Non-blocking batched FFT feature computation (`cellstream.fft.generate_fft_features`) with cancel support.
  - `_cwt_widget.py` (`generate_cwt_features_widget`): Filter-bank CWT feature computation (`cellstream.cwt.utils.generate_cwt_image_cellstreams`) for 4D `(T, C, X, Y)` layers.
  - `_image_tools_widgets.py`: **Image Toolbox** stack (`downsample_gui_widget`, `false_color_widget`, `hilbert_transform_widget`, `fir_filter_widget`, `image_registration_widget`, `pixel_profile_widget`, `landscape_generation_widget`, `hann_filter_widget`, `temporal_convolution_widget`, `phase_features_widget`).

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
