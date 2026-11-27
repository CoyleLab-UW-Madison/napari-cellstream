# napari-cellstream (`0.2.0` / `cellstream2`)

A napari spectral analyzer for interactive pixel-level, 3D/5D, and phase-field signal processing on fluorescence microscopy datasets. Built for dynamic live-cell and multicellular imaging—including genetically encoded oscillator circuits (GEOs), programmable reaction-diffusion patterns, and volumetric lightsheet acquisitions—`napari-cellstream` connects directly to the [cellstream](https://github.com/CoyleLab-UW-Madison/cellstream) GPU/CPU signal processing toolbox.

---

## Features

### 1. Pixel Inspector
- **Interactive Analysis:** `Shift + Click` on any image layer to inspect single-pixel dynamics in real time.
- **Multi-Domain View:** Instantly inspect:
  - **Time Domain:** Raw intensity trace over frames or physical elapsed time.
  - **Frequency Domain (FFT):** Power spectrum with automatic physical **`mHz`** frequency axes whenever frame-interval metadata (`dt_s`) is available.
  - **Scale-Time Domain (CWT):** Wavelet scalogram showing how oscillatory frequency content evolves over time.
- **Customizable Wavelets:** Supports multiple wavelet families (GMW, Morlet, Bump, and more) with adjustable parameters.

### 2. Metadata- & Memory-Aware Loading (2D, 3D & 5D)
- **Broad Format Support:** Load Nikon `.nd2`, `.tif`/`.tiff`, Zarr v2 and Zarr v3 `.zarr` stores, and 3D SPIM lightsheet timepoint sequence directories.
- **Z-Stack Policies & Memory Budgeting:** Configurable Z-stack handling (`max`, `mean`, `focus_weighted`, `keep`) and automatic memory planning with optional downsampling before loading oversized datasets.
- **Physical Voxel Scaling:** Automatically propagates physical `(Z, Y, X)` micron calibration (`voxel_um`) onto 3D and 5D napari image layers for true-aspect-ratio slicing and 3D viewing.

### 3. Spectral Feature Generation
- **FFT Features:** Generate full-image feature maps for amplitude, phase, dominant frequency, and Z-scores across specified frequency bins.
- **CWT Features:** Perform block-wise continuous wavelet decomposition across scales and bands.
- **GPU Acceleration:** Run spectral transforms on CUDA, Apple Silicon (MPS), or CPU seamlessly.

### 4. Phase Dynamics, Velocity, FTLE & Image Processing Tools
A suite of GPU-accelerated processing tools accessible directly from the sidebar:
- **Phase Features:** Unified extraction of analytical phase and topological winding numbers (phase defects).
- **Phase Velocity & Flow Topology:** GPU-accelerated streamline tracer producing **Transport Highways**, **Static Streamlines**, dense angle/magnitude fields, vector overlays, and **Forward & Backward FTLE** (Finite-Time Lyapunov Exponent) maps.
- **Downsample Image:** Spatial or temporal downsampling for rapid interactive exploration.
- **False-Color Spectra:** Color-coded projections across time, frequency, or scale axes.
- **Hilbert Transform:** Instantaneous amplitude and phase extraction.
- **FIR / Bandpass Filter:** Single-pass or bandpass temporal filtering to isolate target frequency bands.
- **Image Registration:** Drift correction across time-series stacks.
- **Hann Window & Temporal Convolution:** Leakage-reducing temporal windowing and custom kernel convolution.

### 5. Zarr v2/v3 Results Tree & Saving
- **Unified Results Tree:** Browse raw stacks, spectral maps, and phase-velocity layers cleanly from the results panel.
- **Direct Zarr Export:** Toggle `save_to_zarr` to persist generated layers cleanly back into source or output Zarr v2/v3 stores.

---

## Installation

Install `napari-cellstream` via pip:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/napari-cellstream.git
```

**Recommended Setup:** For one-step installation of PyTorch, napari, and `cellstream` (with pure-PyTorch reductions requiring no custom scatter extension builds), create an environment using `environment_cuda.yml` or `environment_cpu.yml` from the core [`cellstream`](https://github.com/CoyleLab-UW-Madison/cellstream) repository.

---

## Usage

1. **Launch napari:**
   ```bash
   napari
   ```
2. **Open the plugin:**
   Go to `Plugins` -> `napari-cellstream: cellstream spectral analyzer` (`Spectral Viewer`).
3. **Pixel Inspector:**
   - Click **Activate Pixel Inspector**.
   - Select any time-series or 5D volumetric layer (`(T, C, Y, X)`, `(T, Z, C, Y, X)`, or `(T, Y, X)`).
   - `Shift + Click` on a pixel to view its time-domain, FFT (`mHz`), and CWT views in the sidebar.
4. **Generate Features & Phase Dynamics:**
   - Use **Generate FFT features**, **Generate CWT features**, **Phase Features**, or the **Phase Velocity** / **Image Tools** panels to compute layers and inspect transport highways or FTLE fields.
5. **Zarr Results Management:**
   - Double-click items in the Results Tree to add properly scaled layers to napari, or enable `save_to_zarr` to archive computed outputs.

---

## Dependencies

Depends on the [cellstream](https://github.com/CoyleLab-UW-Madison/cellstream) package (`>=0.2.0` recommended for 3D/5D scale propagation, Zarr v3, and `mHz` spectral axes).
