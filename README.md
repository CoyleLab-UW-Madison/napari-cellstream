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

### 2. Spectral Feature Generation (FFT, CWT & STFT)
- **Choosing a Transform:**
  - **FFT** — Best when oscillation frequency and amplitude remain roughly stationary across the movie (fast whole-movie period/SNR barcoding).
  - **CWT** — Best for transient pulses, agonist-triggered bursts, or sharp time-localized wave packets across scales.
  - **STFT** — Best for multi-hour recordings where cellular oscillation frequencies drift slowly across cell-cycle stages or treatments.
- **FFT Features:** Non-blocking GPU/CPU full-image amplitude, normalized amplitude, phase, dominant frequency, and Z-score maps constrained by frequency bin or physical `max_freq_mhz` (with automatic grey-out & bidirectional synchronization).
- **CWT Features:** Pure-PyTorch continuous wavelet decomposition across scales or physical `mHz` bands; emits 4D `(T, C, Y, X)` napari layers when `num_filter_banks == 1` while preserving canonical shapes in Results History.
- **STFT Features:** Rolling short-time spectral & FM-frequency maps (`Generate STFT Features`) with rolling baseline detrending (`detrend_window`) for long, non-stationary recordings.
- **Live Hardware & Memory Telemetry Footer:** Compact bottom status bar indicating active compute acceleration (`CUDA`, Apple Silicon `MPS`, or `CPU`), live `VRAM`/`MPS`/`RAM` usage, one-click GPU/CPU mode switching, and `Free Cache`.

### 3. Image Toolbox, 3D Tools & Long Movie Tabs
- **Image Toolbox:** GPU/MPS/CPU-accelerated **FM Auto-Segment (2D)** (mask-free oscillating-cell auto-segmentation into editable `FM_Auto_Masks` `Labels` + `FM_Barcode_RGB` + per-cell summary tables & `.toml` export), **Phase Features** (analytical phase, topological defects, velocity vectors, streamlines, and **Forward & Backward FTLE**), **Downsample Image**, **False-Color Spectra**, **Hilbert Transform**, **FIR Filter**, **Image Registration** (`WAVE_SAFE` DoG phase correlation & `StackReg` modes), **Hann Filter**, **Temporal Convolution**, **Pixel Profile**, and **Landscape Generation**.
- **3D Tools:** Wave-safe **3D Z-Stack Registration** (`(dZ, dY, dX)` + Fourier inter-channel lag alignment), memory-slabbed **3D Volumetric FM Barcode**, **3D Raycast & Turntable** (`cutaway_turntable`, `smoked_glass`), and **3D Cutaway Wave Playback** inside a live volume cutout.
- **Long Movie:** Streaming **Wave Navigator Scout**, interactive **Extract Stream ROI** with **Grab Bounds from Shapes / View**, and ROI **FM Ridge & Flash Tracker**.

### 4. Zarr v2/v3 Results History & CLI `.toml` Export
- **Unified Results Tree:** Browse raw stacks, spectral maps, Zarr crops, DataFrames, and 3D feature volumes from the **Results History** panel.
- **Zarr & Table Export:** Click **Write to Zarr** or **Load Zarr** (compatible with Zarr v2/v3), or save summary DataFrames as Parquet (with transparent CSV fallback).
- **Reproducible CLI Workflows (`Export .toml`):** Export any **Results History** entry straight into a `cellstream run` `.toml` pipeline for headless/cluster execution.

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
6. **Results History, Zarr & CLI Export:**
   - Double-click **Results History** entries to add scaled layers to napari, click **Write to Zarr** / **Load Zarr** for Zarr v2/v3 archiving, or click **Export .toml** to export reproducible `cellstream run` CLI pipelines.
   - See [`TUTORIALS/`](https://github.com/CoyleLab-UW-Madison/cellstream/tree/cellstream2/TUTORIALS) in the `cellstream` repository for four end-to-end GUI video tutorials and matching `.toml` workflows.

---

## Dependencies

Depends on the [`cellstream`](https://github.com/CoyleLab-UW-Madison/cellstream/tree/cellstream2) package (`>=0.2.0` required for 3D/5D scale propagation, lazy streaming, Zarr v3, and `mHz` spectral axes).
