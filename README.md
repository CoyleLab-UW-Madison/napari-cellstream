# napari-cellstream (`0.2.0` / `cellstream2`)

A napari spectral analyzer for interactive pixel-level, 3D/5D, and phase-field signal processing on fluorescence microscopy datasets. Built for dynamic live-cell and multicellular imaging—including genetically encoded oscillator circuits (GEOs), programmable reaction-diffusion patterns, and volumetric lightsheet acquisitions—`napari-cellstream` connects directly to the [cellstream](https://github.com/CoyleLab-UW-Madison/cellstream) GPU/CPU signal processing toolbox.

---

## Features

### 1. Unified Loading, Calibration & Pixel Inspector
- **Unified `Open Movie` Bar (`Auto | In-Memory | Lazy Stream | 3D / SPIM`) + `dt (s)` chip:** Load Nikon `.nd2`, `.tif`/`.tiff`, Zarr v2/v3 `.zarr` stores, multi-hour OME-TIFF streams, and 3D Flamingo SPIM timepoint folders from one loader bar, and adjust frame interval `dt (s)` live when acquisition metadata is missing or overridden.
- **Z-Stack Policies & Memory Budgeting:** Configurable Z-stack handling (`max`, `mean`, `focus_weighted`, `keep`), memory strategy planning (`cellstream.metadata.plan_memory_strategy`), and automatic spatial/temporal downsampling prompts before loading oversized stacks.
- **Physical Voxel Scaling & `mHz` Axes:** Automatically propagates `AcquisitionMetadata` (`dt_s`, `fs_hz`, `voxel_um`) onto 3D, 4D, and 5D napari layers so **Pixel Inspector** (`Shift + Click`) reports Time Domain, FFT (`mHz`), and Wavelet Scalograms in physical units.
- **`Sync Band -> Transforms`:** Pushes an inspected pixel's frequency band directly into FFT (`max_freq_mhz`), CWT (`use_mhz_band`, `min_freq_mhz`–`max_freq_mhz`), STFT, and **FM Auto-Segment (2D)** parameters without manual bin/scale arithmetic.
- **Customizable Wavelets:** Supports GMW (`gamma`, `beta`), Morlet (`mu`), Bump, and additional wavelet families with interactive parameter controls.

### 2. Five Workflow-Stage Toolbox Tabs (Mirrors the `cellstream2` Architecture)
- **`Preprocess`:** **Downsample Image**, **Image Registration** (`WAVE_SAFE` DoG phase correlation & `StackReg` modes), **FIR Filter**, **Hann Filter**, and **Temporal Convolution**.
- **`Spectral`:**
  - **FFT Features** — Full-spectrum `(F, C, Y, X)` stacks plus progressive-disclosure **Carrier Peak Querying**, **2-Subwindow Hann Phase Vocoder (`vocoder=True`)**, and static **Carrier Lock-In** (`dual_phase`, `in_phase`, `anti_phase`, `custom_angle`) with automatic camera exposure-delay compensation (`channel_delays_s`).
  - **CWT Features** — Pure-PyTorch continuous wavelet decomposition across scales or `mHz` bands, **Seam-Safe Epoch Split (`split at frame`)**, and time-resolved **Lock-In** (`dual_phase` / `in_phase` / `anti_phase` / `custom_angle`).
  - **STFT Features** — Rolling short-time spectral, FM-frequency, and **Lock-In** maps with rolling baseline detrending (`detrend_window`) for multi-hour recordings.
  - **Dual-Phase Unmix (Pixels)** — Instant closed-form `2 × 2` front-seat (`MinD`) vs. back-seat (`MinE`) pixel unmixing from any FFT, CWT, or STFT Lock-In result (fixed angles or live 2nd-carrier channel).
  - **False-Color Spectra**, **Hilbert Transform**, and **Phase Features** (velocity vectors, topological defects, streamlines, and **Forward & Backward FTLE**).
- **`Masks & Aggregate`:**
  - **FM Auto-Segment (2D / Timeseries + LAP)** — Mask-free oscillating-cell auto-segmentation into editable `FM_Auto_Masks` / `FM_Tracked_Masks`, `FM_Barcode_RGB`, and napari `FM_Tracks`.
  - **Extract Single-Cell Data** — Aggregates any `Results History` FFT/Vocoder/CWT/STFT dict (using **Carrier-Weighted Spatial Lock-In**) or raw movie over any `Labels` layer, with optional **Dual-Phase Unmix (2×2)**, painted cell maps (`map_data_onto_mask`), and quick Matplotlib summary plots.
  - **Pixel Profile Spectra** and **Generate 2D Landscape**.
- **`3D Tools`:** Wave-safe **3D Z-Stack Registration** (`(dZ, dY, dX)` + Fourier inter-channel lag alignment), memory-slabbed **3D Volumetric FM Barcode**, **3D Raycast & Turntable**, and **3D Cutaway Wave Playback**.
- **`Long Movie`:** Streaming **Wave Navigator Scout**, interactive **Extract Stream ROI** with **Grab Bounds from Shapes / View**, and ROI **FM Ridge & Flash Tracker**.
- **Plain-English Hover Tooltips & Telemetry Footer:** Every parameter control and tab header includes hover tooltips explaining physical meaning, defaults, and tuning guidance, paired with a compact bottom `CUDA`/`MPS`/`CPU` & memory bar.

### 3. Zarr v2/v3 Results History, Single-Cell Explorer, Table Export & Shared `.toml` Presets
- **Unified Results Tree:** Browse raw stacks, spectral maps, Zarr crops, DataFrames, embedded `/tables`, and 3D feature volumes from the **Results History** panel.
- **Interactive Single-Cell Explorer (`Explore Cells`):** Double-click any cell DataFrame (or click **Explore Cells**) to launch interactive scatter plotting, bidirectional FOV cell linking, chained gating, and Continuous Phase-Aligned / Pole A-B / Cell Mean trace sync.
- **Zarr & Table Export:** Click **Write to Zarr** / **Load Zarr** (Zarr v2/v3 with embedded `/tables`), or click **Export Table** to save any single-cell or tracking DataFrame directly to Parquet or CSV.
- **Unified `Load / Apply .toml` Dropdown & `Export .toml`:** Apply any of the 7 canonical built-in starter presets (`fm_barcodes_vocoder`, `biosensor_lock_in`, `dual_phase_unmix`, `dual_phase_unmix_live_3ch`, `dynamic_cwt_lock_in`, `long_movie_stft_fm`, `volumetric_3d_waves`) directly from `cellstream.workflows.templates` onto an open Workspace, or click **Export .toml** to export an interactive analysis chain into an identical `cellstream run` CLI pipeline.

---

## Installation

Install both packages from the paired `cellstream2` branches via `pip`:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/cellstream.git@cellstream2
pip install git+https://github.com/CoyleLab-UW-Madison/napari-cellstream.git@cellstream2
```

**Recommended Setup:** For a single-step setup of PyTorch, napari, and `cellstream`, create an environment using `environment_cuda.yml` or `environment_cpu.yml` from the core [`cellstream` (`cellstream2`)](https://github.com/CoyleLab-UW-Madison/cellstream/tree/cellstream2) repository.

---

## Usage

1. **Launch napari:**
   ```bash
   napari
   ```
2. **Open the plugin:**
   Go to `Plugins` -> `napari-cellstream: cellstream spectral analyzer` (`Spectral Viewer`).
3. **Open Movie & Calibrate:**
   Use **Open Movie** (`Auto | In-Memory | Lazy Stream | 3D / SPIM`) to load `.nd2`, `.tif`/`.tiff`, `.zarr`, or SPIM folders cleanly, and verify/override frame spacing with the **`dt (s)`** chip.
4. **Pixel Inspector & `Sync Band -> Transforms`:**
   - Select a time-series or 5D layer and `Shift + Click` any pixel on the canvas to inspect its time-domain trace, `mHz` FFT spectrum, and CWT/STFT spectrogram.
   - Click **`Sync Band -> Transforms`** to propagate the inspected frequency window directly to FFT, CWT, and STFT widgets.
5. **Generate Features & Explore Tools:**
   - Run **Generate FFT features**, **Generate CWT features**, **Generate STFT features**, or switch across **Image Toolbox**, **3D Tools**, and **Long Movie** tabs.
6. **Results History, Zarr & Shared `.toml` Workflows:**
   - Double-click **Results History** entries to add scaled layers to napari, click **Write to Zarr** / **Load Zarr** for Zarr v2/v3 archiving, select any canonical starter preset in **`Load / Apply .toml`**, or click **Export .toml** to emit reproducible `cellstream run` CLI pipelines.
   - See the two-category [`TUTORIALS/`](https://github.com/CoyleLab-UW-Madison/cellstream/tree/cellstream2/TUTORIALS) guide in the `cellstream` repository: **6 Base-Case Workflows** (`TUTORIALS/base_cases/01..06`, matching the 7 shared `.toml` presets 1-to-1 with GUI videos, CLI configs, and executed notebooks) plus **5 Extended Biological Case Studies** (`TUTORIALS/case_studies/01..05`).

---

## Dependencies

Depends on the [`cellstream`](https://github.com/CoyleLab-UW-Madison/cellstream/tree/cellstream2) package (`>=0.2.0` required for 3D/5D scale propagation, lazy streaming, Zarr v3, and `mHz` spectral axes).
