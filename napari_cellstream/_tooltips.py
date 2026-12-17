"""
napari_cellstream._tooltips

Centralized plain-English hover tooltips for Preprocess, Masks & Aggregate,
Spectral secondary tools, 3D Tools, and Long Movie magicgui widgets.
Every tooltip follows the 3-part CellStream convention:
  1. What the parameter does in plain biological / signal terms,
  2. Recommended default,
  3. When to change it.
"""

from __future__ import annotations

from typing import Any, Mapping


IMAGE_TOOL_TOOLTIPS: dict[str, dict[str, str]] = {
    "downsample_gui_widget": {
        "downsample_by": (
            "Spatial XY scale factor applied to the active layer (0.5 = half width & height = 4× fewer pixels).\n"
            "Default: 0.5. Use 0.25–0.5 to speed up exploration on large 1608×1608 FOVs."
        ),
        "is_mask": (
            "Use nearest-neighbor interpolation instead of bilinear/area averaging.\n"
            "Default: False (for intensity movies). Check True when downsampling integer cell Masks/Labels so label IDs are not blended."
        ),
    },
    "lag_align_channels_widget": {
        "channel_delays_s": (
            "Use 'auto' to read per-channel exposure/timestamp delays directly from ND2/SPIM/OME metadata, "
            "or enter comma-separated delays in seconds (e.g. '0.0, 0.066, 0.157') for custom hardware calibration.\n"
            "Default: 'auto'. Removes sequential camera/turret phase lag in Fourier space before lock-in."
        ),
        "align_to_channel": (
            "Reference channel index that all other channels are shifted onto in time.\n"
            "Default: 0 (primary carrier channel)."
        ),
    },
    "false_color_widget": {
        "min_slice": (
            "Starting index along the chosen axis (e.g. lowest frequency bin or start frame) mapped to the bottom of the colormap.\n"
            "Default: 0. Raise above DC/drift bins (e.g. 2–5) when false-coloring FFT frequency stacks."
        ),
        "max_slice": (
            "Ending index along the chosen axis mapped to the top of the colormap.\n"
            "Default: 128. Trim to the upper edge of your oscillatory band so color contrast focuses on active cells."
        ),
        "axis": (
            "Dimension collapsed into color (0 = frequency/time axis for standard `(F/T, C, Y, X)` stacks).\n"
            "Default: 0."
        ),
        "colormap": (
            "Perceptual colormap used to paint slice position into RGB.\n"
            "Default: 'turbo' / 'hsv'. Use 'turbo' for frequency-coded FM barcodes."
        ),
    },
    "fm_segment_2d_widget": {
        "use_gpu": (
            "Run per-pixel FM Phase Vocoder & segmentation on CUDA / Apple MPS GPU when available.\n"
            "Default: follows bottom hardware telemetry pill. Uncheck to run on CPU."
        ),
    },
    "hilbert_transform_widget": {
        "normalize_histogram": (
            "Standardize each frame & channel to zero mean / unit std before Hilbert transform.\n"
            "Default: True. Keeps analytic amplitude consistent across slow bleaching."
        ),
        "batch_size": (
            "Number of pixels processed per chunk ('auto' or integer) to keep RAM usage safe.\n"
            "Default: 'auto'."
        ),
        "return_type": (
            "Output extracted from the complex Hilbert analytic signal:\n"
            "• 'phase': Instantaneous wave phase in (−π, π] radians (ideal input for Phase Features / velocity).\n"
            "• 'amplitude': Instantaneous wave envelope.\n"
            "• 'complex': Full analytic signal."
        ),
    },
    "fir_filter_widget": {
        "filter_type": (
            "Windowed-sinc zero-phase FIR temporal filter shape:\n"
            "• 'bandpass': Keeps only waves between low and high cutoff frequencies (best before Hilbert phase).\n"
            "• 'highpass': Strips slow photobleaching/drift.\n"
            "• 'lowpass': Smooths high-frequency shot noise."
        ),
        "cutoff_freq_low": (
            "Lower cutoff frequency as a fraction of Nyquist (0–1) or normalized frequency.\n"
            "Default: 0.05. Raise to remove stronger low-frequency drift."
        ),
        "cutoff_freq_high": (
            "Upper cutoff frequency (used by 'bandpass' and 'lowpass').\n"
            "Default: 0.35. Lower to suppress rapid camera shot noise."
        ),
        "window_size": (
            "Number of taps (frames) in the FIR kernel (larger = sharper frequency transition, slightly wider edge transient).\n"
            "Default: 31 frames (odd integer recommended)."
        ),
        "batch_size": (
            "Pixel batch size ('auto' or integer) to cap RAM during temporal filtering.\n"
            "Default: 'auto'."
        ),
    },
    "image_registration_widget": {
        "reg_channel": (
            "Channel index used to measure frame-to-frame stage drift.\n"
            "Default: 0. In `WAVE_SAFE` mode, temporal low-pass averaging removes traveling MinDE waves before measuring drift."
        ),
        "use_gpu": (
            "Accelerate `WAVE_SAFE` / phase-correlation registration on GPU.\n"
            "Default: follows bottom hardware pill (automatically disabled for CPU-only StackReg modes)."
        ),
        "downsample_factor": (
            "Internal XY downsampling used only while estimating XY shifts (applied back at full resolution).\n"
            "Default: 1 (full res). Set to 2 for faster drift estimation on large FOVs."
        ),
    },
    "pixel_profile_widget": {
        "min_bin": (
            "Lowest FFT frequency bin included when finding each pixel's dominant peak.\n"
            "Default: 2 (skips DC and slow 1-cycle ramp)."
        ),
        "max_bin": (
            "Highest FFT frequency bin retained during pixel profiling.\n"
            "Default: 128."
        ),
        "fft_batch_size": (
            "Pixel chunk size for blocked FFT ('auto' or integer).\n"
            "Default: 'auto'."
        ),
        "c_val": (
            "Spectral Z-score cutoff applied by `filter_method` to keep genuinely oscillating pixels.\n"
            "Default: 4.5 (for 'channel' mode; use ~25–35 if switching to multi-channel Z 'product' mode)."
        ),
        "filter_method": (
            "How spectral Z-scores are combined across channels (`channel`, `product`, `min`, or `max`).\n"
            "Default: 'channel' (evaluates `filter_channel` directly, safe for 1-, 2-, and 3-channel movies)."
        ),
        "filter_channel": (
            "Channel index (usually 0 = MinD carrier) evaluated against `c_val` to decide whether a pixel is oscillating.\n"
            "Default: 0."
        ),
        "peak_constraint": (
            "Require non-carrier channels to share the carrier's dominant frequency peak or allow independent peaks.\n"
            "Default: carrier-locked querying."
        ),
    },
    "landscape_generation_widget": {
        "x_col": (
            "DataFrame column plotted on the horizontal axis of the 2D landscape (e.g. MinD mean expression).\n"
            "Select a Pixel Profile DataFrame in Results History before running."
        ),
        "y_col": (
            "DataFrame column plotted on the vertical axis (e.g. MinE mean expression).\n"
            "Default: second channel expression."
        ),
        "z_col": (
            "DataFrame column averaged inside each 2D (X, Y) bin and shown as color (e.g. wave frequency or Z-score).\n"
            "Reveals how MinD/MinE stoichiometry tunes oscillation frequency."
        ),
        "landscape_cmap": (
            "Colormap for the binned 2D landscape surface.\n"
            "Default: 'viridis' / 'turbo'."
        ),
        "landscape_bins": (
            "Number of bins along each axis of the 2D histogram grid.\n"
            "Default: 50. Lower (25–35) for sparser cell datasets; raise (60–80) for millions of pixels."
        ),
        "min_count": (
            "Minimum number of pixels/cells required per 2D bin to display a color (suppresses noisy sparse edges).\n"
            "Default: 10."
        ),
        "percentile_min": (
            "Lower percentile clipping for X/Y axis display range (trims extreme low outliers).\n"
            "Default: 1.0."
        ),
        "percentile_max": (
            "Upper percentile clipping for X/Y axis display range (trims saturated bright pixels).\n"
            "Default: 99.0."
        ),
    },
    "hann_filter_widget": {
        "norm_histogram": (
            "Standardize each frame to zero mean / unit std before applying the temporal Hann taper.\n"
            "Default: True. Applying a Hann taper eliminates edge-wrap ringing prior to FFT."
        ),
    },
    "temporal_convolution_widget": {
        "kernel_weights": (
            "Comma-separated 1D kernel weights convolved along the time axis (e.g. '0.25, 0.5, 0.25' for gentle smoothing, or '-1, 0, 1' for temporal derivative).\n"
            "Default: symmetric smoothing kernel."
        ),
        "batch_size": (
            "Pixel batch size ('auto' or integer) to bound RAM during temporal convolution.\n"
            "Default: 'auto'."
        ),
    },
    "phase_features_widget": {
        "smooth_sigma": (
            "Gaussian spatial smoothing sigma (pixels) applied to complex phase `exp(iφ)` before computing phase velocity gradients.\n"
            "Default: 2.0 px. Increase on noisy movies to stabilize velocity vectors and defect detection."
        ),
        "vector_spacing": (
            "Grid spacing (pixels) between displayed phase-velocity arrows in napari.\n"
            "Default: 8 px. Increase if arrows look overcrowded."
        ),
        "show_vectors": "Overlay a napari Vectors layer showing local traveling-wave propagation velocity. Default: True.",
        "show_angle_image": "Output a 2D/3D map of local wave propagation direction angle in radians (`twilight`). Default: False.",
        "show_magnitude_image": "Output local wave speed magnitude `|v|` map (`magma`). Default: False.",
        "show_wavelength_image": "Output local spatial wavelength `2π / |∇φ|` map (pixels). Default: False.",
        "show_defects": "Detect and overlay topological spiral-wave phase singularities (winding number ±1 defects). Default: False.",
        "defect_window_size": (
            "Neighborhood loop radius (pixels) integrated to compute topological winding number.\n"
            "Default: 3 px. Keep small (2–4 px) to pinpoint spiral cores sharply."
        ),
        "show_streamlines": "Generate animated advected particle streamlines flowing along wave propagation trajectories. Default: False.",
        "show_phase_streamlines": "Render streamlines colored by instantaneous wave phase. Default: False.",
        "show_static_streamlines": "Render time-averaged static streamline field showing persistent intracellular wave highways. Default: False.",
        "show_transport_highways": "Highlight dominant persistent wave transport corridors across the movie. Default: False.",
        "show_forward_ftle": (
            "Compute Forward Finite-Time Lyapunov Exponent (FTLE) ridges revealing repelling wave separatrices/sources.\n"
            "Default: False."
        ),
        "show_backward_ftle": (
            "Compute Backward FTLE ridges revealing attracting wave sinks / collision boundaries.\n"
            "Default: False."
        ),
        "ftle_integration_time": (
            "Number of frames to advect tracer particles when computing forward/backward FTLE ridges.\n"
            "Default: 10 frames (roughly 0.5–1 wave cycle)."
        ),
        "stream_particles": "Number of synthetic tracer particles seeded for animated streamlines. Default: 500.",
        "stream_decay": "Trail persistence factor (0–1) controlling how long particle tails glow in streamline animations. Default: 0.9.",
        "stream_inject_rate": "Number of fresh tracer particles re-seeded per frame so active regions stay populated. Default: 50.",
        "use_mask": "Restrict phase velocity, defects, and streamlines to foreground pixels inside `stream_mask`. Default: False.",
        "stream_mask": "Binary or Labels mask layer constraining where phase features are evaluated when `use_mask` is checked.",
    },
}

TOOLS_3D_TOOLTIPS: dict[str, dict[str, str]] = {
    "register_3d_widget": {
        "reg_channel": (
            "Channel index used to measure 3D `(Z, Y, X)` drift across time.\n"
            "Default: 0 (or structural membrane/MinD channel)."
        ),
        "temporal_block_s": (
            "Window duration (seconds) averaged per drift-estimation block so traveling MinDE waves average out before measuring rigid tissue motion.\n"
            "Default: 60 s (~2–3 wave periods)."
        ),
        "upsample_factor": (
            "Sub-pixel phase-correlation upsampling factor (e.g. 4 = 0.25-voxel shift precision).\n"
            "Default: 4."
        ),
        "align_channel_lag": (
            "Fourier-shift sequential channels to zero inter-channel Z-sweep / turret acquisition delay (`channel_delays_s`).\n"
            "Default: True. Crucial for accurate 3D phase lags between MinD and MinE/reporters."
        ),
        "use_gpu": "Accelerate 3D FFT phase-correlation registration on GPU when available. Default: follows hardware pill.",
    },
    "volumetric_vocoder_3d_widget": {
        "carrier_channel": (
            "Channel index of the 3D oscillating MinDE carrier.\n"
            "Default: 1 (typical SPIM MinD channel; check your dataset's channel order)."
        ),
        "min_freq_mhz": "Lower frequency bound (mHz) searched per 3D voxel. Default: 15.0 mHz.",
        "max_freq_mhz": "Upper frequency bound (mHz) searched per 3D voxel. Default: 52.0 mHz.",
        "z_thresh": (
            "Minimum voxel CFAR Z-score required to treat a 3D voxel as an oscillating intracellular wave domain.\n"
            "Default: 4.5."
        ),
        "segment_3d_domains": (
            "Run 3D iso-frequency FM barcode segmentation (`segment_isofreq_objects_3d`) to label individual oscillating 3D cells/organoids.\n"
            "Default: True."
        ),
        "voxel_batch_size": "Number of voxels processed per GPU/CPU batch to bound VRAM. Default: 65536.",
        "use_gpu": "Run 3D Phase Vocoder on GPU when available. Default: follows hardware pill.",
    },
    "raycast_3d_widget": {
        "render_mode": (
            "Volumetric compositing mode (`fm_freq` paints 3D cells by FM frequency in turbo; `z_score` shows wave SNR; `structural` shows anatomy).\n"
            "Default: 'fm_freq'."
        ),
        "cmap": "Colormap applied to the volumetric raycast projection. Default: 'turbo'.",
        "elevation_deg": "Camera elevation tilt angle in degrees above the XY plane. Default: 25°.",
        "cutaway_deg": (
            "Optional front-octant wedge cutaway angle (degrees, 0 = full volume) to slice open dense 3D tissues and expose interior waves.\n"
            "Default: 0°."
        ),
        "z_min": "Minimum voxel Z-score opacity cutoff hiding non-oscillating background voxels. Default: 4.5.",
        "turntable_frames": "Number of 360° rotation frames rendered for the turntable movie. Default: 72.",
        "max_grid_size": "Maximum isotropic raycast volume grid size (voxels) for interactive render speed. Default: 256.",
    },
    "wave_cutaway_3d_widget": {
        "wave_mode": "3D wave visualization mode (`raw` intensity, `detrended` wave pulses, or `fm_blend`). Default: 'detrended'.",
        "wave_channel": "Channel index rendered as the traveling 3D wave inside the cutaway volume. Default: 1.",
        "wave_cmap": "Colormap used to paint traveling 3D wave crests. Default: 'magma' / 'cyan'.",
        "start_frame": "First movie frame index included in the rendered 3D wave movie. Default: 0.",
        "num_frames": "Number of source frames rendered in the volumetric cutaway movie. Default: 60.",
        "frame_stride": "Frame step between rendered timepoints (1 = every frame). Default: 1.",
        "subframe_interp": "Number of smooth temporal interpolation steps inserted between raw frames for smooth wave playback. Default: 1.",
        "cutaway_deg": "Cutaway wedge angle (degrees) exposing internal endomembrane/cytoplasmic 3D wave propagation. Default: 90°.",
        "elevation_deg": "Camera elevation tilt angle (degrees). Default: 25°.",
        "rock_angle_deg": "Gentle horizontal camera rocking amplitude (degrees) adding 3D depth parallax during wave playback. Default: 15°.",
        "z_min": "Minimum voxel Z-score masking non-oscillating background tissue. Default: 4.5.",
        "max_grid_size": "Maximum internal raycast grid size (voxels) balancing sharpness and render time. Default: 224.",
        "use_gpu": "Render 3D volumetric raycasting on GPU when available. Default: follows hardware pill.",
    },
}

LONG_MOVIE_TOOLTIPS: dict[str, dict[str, str]] = {
    "wave_navigator_scout_widget": {
        "window_s": (
            "Sliding FFT scout window length in seconds.\n"
            "Default: 360 s (6 min) — wide enough to resolve ~10–70 mHz waves cleanly while scanning multi-hour movies in seconds."
        ),
        "step_s": (
            "Time stride in seconds between consecutive scout windows.\n"
            "Default: 180 s (50% overlap). Increase for faster coarse scouting of 12–24 hour movies."
        ),
        "channel": "Carrier channel index scanned for oscillatory wave activity (usually 0 = MinD). Default: 0.",
        "min_freq_mhz": "Lowest frequency (mHz) searched per scout window. Default: 10.0 mHz.",
        "max_freq_mhz": "Highest frequency (mHz) searched per scout window. Default: 70.0 mHz.",
        "downsample_by": (
            "Spatial XY downsampling scale factor while scouting (0.5 = 4× faster & 4× less RAM).\n"
            "Default: 0.5 (ideal for rapid FOV-wide wave activity maps)."
        ),
        "use_gpu": "Run windowed scout FFT on GPU when available. Default: follows hardware pill.",
    },
    "extract_stream_roi_widget": {
        "y_start": "Top Y pixel coordinate of the ROI crop to materialize into RAM (0 = top edge; click `Grab Bounds from Shapes / View` to auto-fill). Default: 0.",
        "y_end": "Bottom Y pixel coordinate (exclusive; -1 = full image height). Default: -1.",
        "x_start": "Left X pixel coordinate of the ROI crop (0 = left edge). Default: 0.",
        "x_end": "Right X pixel coordinate (exclusive; -1 = full image width). Default: -1.",
        "t_start": "First frame index to extract from the lazy multi-hour movie stream. Default: 0.",
        "t_stride": "Temporal stride when materializing frames (1 = every frame; 2 = every 2nd frame). Default: 1.",
        "downsample_by": "Optional spatial XY downsampling applied during ROI materialization (1.0 = native resolution). Default: 1.0.",
        "name_suffix": "Label suffix appended to the newly materialized napari ROI layer name. Default: 'ROI'.",
    },
    "fm_ridge_tracker_widget": {
        "z_min": (
            "Minimum spectral SNR Z-score floor for retaining active FM ridge timepoints (combined with bimodal Otsu gating).\n"
            "Default: 3.0."
        ),
        "min_freq_mhz": "Lower physical frequency clamp (mHz) for tracked FM ridges. Default: 8.0 mHz.",
        "max_freq_mhz": "Upper physical frequency clamp (mHz) for tracked FM ridges. Default: 75.0 mHz.",
        "smooth_sigma": (
            "Gaussian temporal smoothing sigma (frames) applied along extracted FM ridges before classifying 5-state trajectories.\n"
            "Default: 1.5."
        ),
        "upscale": "Display/interpolation upscale factor for ridge overlays. Default: 1.",
        "channel": "Channel index whose STFT/CWT frequency ridge is tracked and classified. Default: 0.",
    },
}


def apply_tooltips_to_widget(widget: Any, tooltip_map: Mapping[str, str]) -> None:
    """Apply plain-English tooltips onto a magicgui `FunctionGui` and its native Qt children."""
    for name, tip in tooltip_map.items():
        if not tip:
            continue
        sub = getattr(widget, name, None)
        if sub is None:
            continue
        try:
            sub.tooltip = tip
        except Exception:
            pass
        # Propagate tooltip text onto the underlying native QWidget so Qt hover popups match
        native = getattr(sub, "native", None)
        if native is not None and hasattr(native, "setToolTip"):
            try:
                native.setToolTip(tip)
            except Exception:
                pass


def apply_module_tooltips(
    widgets_by_name: Mapping[str, object],
    catalog: Mapping[str, Mapping[str, str]],
) -> None:
    """Batch-apply tooltip catalogs to a dict of `{widget_name: magicgui_widget}`."""
    for w_name, tip_map in catalog.items():
        w = widgets_by_name.get(w_name)
        if w is not None:
            apply_tooltips_to_widget(w, tip_map)
