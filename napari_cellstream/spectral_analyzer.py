"""
napari_cellstream.spectral_analyzer

Main dockable Qt coordinator (`SpectralWidget`) integrating:
  1. Unified movie/Zarr/SPIM loading (`Open Movie`) and physical `dt (s)` calibration
  2. Interactive `Shift + Click` Pixel Inspector (time trace, FFT spectrum in `mHz`,
     and CWT/STFT time-frequency spectrogram) with one-click `Sync Band -> Transforms`
  3. Non-blocking `@thread_worker` FFT, CWT, and STFT feature generators
  4. Tabbed Image Toolbox, 3D Volumetric Tools, and Long-Movie Streaming panels
  5. Hierarchical Results History tree (Zarr v2/v3 I/O and reproducible `.toml` export)
  6. Live bottom hardware acceleration (`CUDA` / `MPS` / `CPU`) & memory telemetry bar
"""

import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import nd2
import numpy as np
import tifffile
import torch
import zarr

from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import Qt, QTimer, Signal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure


from cellstream.cwt import cwt

from ._fft_widget import fft_gui_widget
from ._cwt_widget import generate_cwt_features_widget
from ._stft_widget import stft_gui_widget
from ._aggregate_widgets import (
    attach_masks_widget,
    dual_phase_unmix_pixels_widget,
    extract_single_cell_widget,
)
from ._cell_explorer_widget import (
    CellExplorerWidget,
    discover_zarr_cell_dataframes,
    is_mask_key_or_array,
    synthesize_cell_dataframe_from_result_dict,
    write_dataframe_to_zarr_group,
)
from ._long_movie_widgets import ALL_LONG_MOVIE_TOOLS
from ._3d_tools_widgets import ALL_3D_TOOLS, set_viewer_5d_cache, set_viewer_vocoder3d_cache
from ._image_tools_widgets import (
    downsample_gui_widget,
    lag_align_channels_widget,
    false_color_widget,
    fm_segment_2d_widget,
    hilbert_transform_widget,
    fir_filter_widget,
    image_registration_widget,
    pixel_profile_widget,
    landscape_generation_widget,
    sync_landscape_columns_from_df,
    hann_filter_widget,
    temporal_convolution_widget,
    phase_features_widget
)
from ._workspace_session import (
    append_workspace_step,
    attach_external_mask_to_workspace,
    build_workspace_chain_toml,
    create_workspace_dict,
    is_workspace_dict,
    remove_workspace_step,
    save_workspace_to_zarr,
)
from ._workflow_replay import (
    STARTER_WORKFLOW_PRESETS,
    execute_workflow_on_workspace_data,
    get_starter_preset_by_id,
    parse_workflow_toml,
    validate_workflow_against_workspace,
)

import logging

logger = logging.getLogger(__name__)

# Wavelet family defaults and GUI parameter bounds `(default, min, max, step)`:
#   - 'gmw' (Generalized Morse Wavelet): `gamma` controls envelope symmetry (3 = Airy);
#     `beta` controls time-frequency trade-off (lower ~ 6-15 resolves sharp pulses/flashes,
#     higher ~ 30-60 resolves steady oscillatory frequencies).
#   - 'morlet': Gaussian-windowed complex sinusoid (`mu` carrier frequency).
#   - 'bump' / 'cmhat' / 'hhhat': Bandpass Bump, Complex Mexican Hat, and Hilbert-Hermite wavelets.
WAVELET_PARAMS: Dict[str, Dict[str, Tuple[Union[int, float], int, int, int]]] = {
    "gmw": {"gamma": (3, 0, 1000, 1), "beta": (60, 0, 1000, 1)},
    "morlet": {"mu": (13.4, 0, 1000, 1)},
    "bump": {"mu": (5, 0, 1000, 1), "s": (1, 0, 1000, 1), "om": (0, 0, 1000, 1)},
    "cmhat": {"mu": (1, 0, 1000, 1), "s": (1, 0, 1000, 1)},
    "hhhat": {"mu": (5, 0, 1000, 1)},
}

WAVELET_PARAM_TOOLTIPS: Dict[str, str] = {
    "gamma": (
        "GMW envelope symmetry parameter.\n"
        "Default: 3 (Airy wavelet — balanced symmetric envelope, zero skewness).\n"
        "Keep at 3 for almost all biological microscopy movies."
    ),
    "beta": (
        "GMW time-frequency trade-off parameter (controls number of wave cycles inside the wavelet).\n"
        "Default: 60 (high frequency precision for steady FM waves).\n"
        "Lower to 6–15 to capture sharp drug-onset transients or rapid bursts without temporal smearing."
    ),
    "mu": (
        "Central carrier frequency parameter of the Morlet / Bump / CMHat / HHHat wavelet.\n"
        "Default: 13.4 for Morlet (narrowband) or 5 for Bump/HHHat.\n"
        "Lower values improve time resolution; higher values sharpen frequency resolution."
    ),
    "s": (
        "Bandwidth / envelope spread parameter for Bump or Complex Mexican Hat wavelets.\n"
        "Default: 1. Smaller values yield wider time support and sharper frequency selectivity."
    ),
    "om": (
        "Frequency shift offset for the Bump wavelet.\n"
        "Default: 0 (centered at μ)."
    ),
}


class _SpectralToolGroupProxy:
    """Backwards-compatible shim for legacy `sw.fft_group.setChecked(True)` calls."""

    def __init__(self, parent_widget: Any, tool_label: str, mg_widget: Any) -> None:
        self._parent = parent_widget
        self._tool_label = tool_label
        self._mg = mg_widget
        self._checked = False

    def setChecked(self, checked: bool) -> None:
        """Activate the corresponding Spectral tab tool when checked."""
        self._checked = bool(checked)
        if checked:
            self._parent.select_tool("Spectral", self._tool_label)
            if hasattr(self._mg, "sync_band_ui"):
                self._mg.sync_band_ui("group")

    def isChecked(self) -> bool:
        """Return the last toggled state recorded on this proxy."""
        return bool(self._checked)


def _toml_quote(val: str) -> str:
    """Escape backslashes and double quotes to format a valid TOML basic string literal."""
    s = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def build_pipeline_toml_for_result(
    root_name: str,
    data: Any,
    fallback_source_path: Optional[str] = None,
    *,
    batch_folder_mode: bool = False,
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
    output_dir: str = "./outputs/cellstream_pipeline",
) -> str:
    """Serialize a Workspace Session or legacy Results History entry into a runnable `cellstream` TOML pipeline."""
    # Multi-step Workspace Sessions maintain an ordered `_pipeline_log` of every applied stage
    if is_workspace_dict(data):
        return build_workspace_chain_toml(
            data,
            root_name=root_name,
            batch_folder_mode=batch_folder_mode,
            output_mode=output_mode,
            keep_raw_timeseries=keep_raw_timeseries,
            output_dir=output_dir,
            fallback_source_path=fallback_source_path,
        )

    # Resolve CLI storage mode: 'compact' (2D maps + tables), 'tables' (Parquet/masks only), or 'full' (archival Zarr)
    eff_output_mode = "compact"
    if output_mode is not None and str(output_mode).strip():
        m = str(output_mode).strip().lower()
        if m in ("compact", "tables", "full"):
            eff_output_mode = m
        elif m in ("tables_only", "flat", "minimal", "none"):
            eff_output_mode = "tables"
    elif keep_raw_timeseries is not None:
        eff_output_mode = "full" if bool(keep_raw_timeseries) else "compact"

    # Extract input movie path; in batch mode, point to the parent folder to process all FOVs in an experiment
    attrs = data.get("_attrs", {}) if isinstance(data, dict) else {}
    if not isinstance(attrs, dict):
        attrs = {}
    acq = attrs.get("acquisition", {}) if isinstance(attrs.get("acquisition"), dict) else {}
    src_path = str(acq.get("source_path") or fallback_source_path or "input_movie.tif")
    if batch_folder_mode and src_path:
        from pathlib import Path as _Path

        sp_p = _Path(src_path)
        if sp_p.suffix:
            src_path = str(sp_p.parent)

    # Infer CLI job type from stored provenance attributes or the Results History node label
    job_type = str(attrs.get("job_type", "")).lower().strip()
    rn_low = str(root_name).lower()
    if not job_type:
        if rn_low.startswith("stft_result"):
            job_type = "stft"
        elif rn_low.startswith("cwt_result"):
            job_type = "cwt"
        elif rn_low.startswith("fft_result"):
            job_type = "fft"
        elif rn_low.startswith("fm_auto_segment"):
            job_type = "fm_segment"
        elif rn_low.startswith("scout_result"):
            job_type = "windowed_vocoder"
        elif rn_low.startswith("vocoder_3d") or rn_low.startswith("reg3d"):
            job_type = "volumetric_3d"
        else:
            job_type = "fft"

    is_3d = job_type == "volumetric_3d" or int((acq.get("sizes") or {}).get("Z", 1) or 1) > 1
    dt_s = acq.get("dt_s")
    carrier_ch = int(attrs.get("carrier_channel", 0) or 0)
    use_gpu = bool(attrs.get("use_gpu", True))

    lines = [
        f"# Exported from napari-cellstream Results History: {root_name}",
        "# Run dry-run: cellstream run <file>.toml --dry-run",
        "# Run job:     cellstream run <file>.toml",
    ]
    if dt_s:
        lines.append(f"# Acquisition: dt_s = {float(dt_s):.4f} s (fs_hz = {1.0 / float(dt_s):.6f} Hz)")
    lines.extend(
        [
            "",
            "[defaults]",
            f"images = {_toml_quote(src_path)}",
            f"output = {_toml_quote(output_dir)}",
            f"output_mode = {_toml_quote(eff_output_mode)}  # compact | tables | full",
            f"carrier_channel = {carrier_ch}",
            f"use_gpu = {'true' if use_gpu else 'false'}",
            "",
        ]
    )

    if job_type == "fm_segment":
        f_min = attrs.get("min_freq_mhz")
        f_max = attrs.get("max_freq_mhz")
        z_t = attrs.get("z_thresh", "auto")
        f_cl = attrs.get("freq_cliff_mhz", "auto")
        min_a = attrs.get("min_area_px", "auto")
        min_r = float(attrs.get("min_object_radius_px", 0.0) or 0.0)
        fill_h = bool(attrs.get("fill_holes", True))
        lines.extend(
            [
                "[[jobs]]",
                'name = "fm_auto_segment_fft"',
                'type = "fft"',
                'auto_segment = "isofreq"',
                "save_auto_masks = true",
                f"z_thresh = {_toml_quote(z_t) if isinstance(z_t, str) else z_t}",
                f"freq_cliff_mhz = {_toml_quote(f_cl) if isinstance(f_cl, str) else f_cl}",
                f"min_area_px = {_toml_quote(min_a) if isinstance(min_a, str) else min_a}",
                f"fill_holes = {'true' if fill_h else 'false'}",
            ]
        )
        if f_min is not None and float(f_min) > 0:
            lines.append(f"min_freq_mhz = {float(f_min)}")
        if f_max is not None and float(f_max) > 0:
            lines.append(f"max_freq_mhz = {float(f_max)}")
        if min_r > 0:
            lines.append(f"min_object_radius_px = {min_r}")
        lines.append("")
        return "\n".join(lines)

    if job_type == "volumetric_3d":
        f_min = float(attrs.get("min_freq_mhz", 15.0))
        f_max = float(attrs.get("max_freq_mhz", 52.0))
        z_thr = float(attrs.get("z_thresh", 4.5))
        lines.extend(
            [
                "[[jobs]]",
                'name = "volumetric_3d_vocoder"',
                'type = "volumetric_3d"',
                'z_policy = "keep"',
                f"min_freq_mhz = {f_min}",
                f"max_freq_mhz = {f_max}",
                f"z_thresh = {z_thr}",
                "",
            ]
        )
        return "\n".join(lines)

    # Standard 2D+T / 4D Zarr-chained pipeline: ingest -> compute
    lines.extend(
        [
            "[[jobs]]",
            'name = "ingest_movie"',
            'type = "ingest"',
            f'z_policy = "{"keep" if is_3d else "max"}"',
            "normalize_histogram = false",
            "",
        ]
    )

    if job_type in ("fft", "fft_vocoder"):
        max_bin = int(attrs.get("max_bin", 128))
        min_mhz = float(attrs.get("min_freq_mhz", 0.0) or 0.0)
        max_mhz = float(attrs.get("max_freq_mhz", 0.0) or 0.0)
        norm_h = bool(attrs.get("normalize_histogram", True))
        save_spec = bool(attrs.get("save_full_spectra", False))
        lines.extend(
            [
                "[[jobs]]",
                'name = "fft_features"',
                'type = "fft"',
                "process_full_field = true",
                f"save_full_spectra = {'true' if save_spec else 'false'}",
                f"cutoff_frequency_bin = {max(1, int(attrs.get('min_bin', 1)))}",
                f"max_bin = {max_bin}",
                f"normalize_histogram = {'true' if norm_h else 'false'}",
            ]
        )
        if min_mhz > 0.0:
            lines.append(f"min_freq_mhz = {min_mhz}")
        if max_mhz > 0.0:
            lines.append(f"max_freq_mhz = {max_mhz}")
        if attrs.get("detrend_degree") is not None:
            lines.append(f"detrend_degree = {int(attrs['detrend_degree'])}")
        if attrs.get("window"):
            lines.append(f"window = {_toml_quote(str(attrs['window']))}")
        if attrs.get("vocoder"):
            lines.append("vocoder = true")
        if attrs.get("return_lock_in") or attrs.get("lock_in"):
            lines.append("lock_in = true")
            pm = str(attrs.get("phase_mode", "dual_phase"))
            lines.append(f"phase_mode = {_toml_quote(pm)}")
            if pm in ("custom_angle", "seat_angle"):
                lines.append(f"phase_offset_deg = {float(attrs.get('phase_offset_deg', 0.0))}")
            sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
            if sm_px > 0.0:
                lines.append(f"lock_in_smooth_px = {sm_px}")
        lines.append("")
    elif job_type == "cwt":
        min_s = int(attrs.get("min_scale", 80))
        max_s = int(attrs.get("max_scale", 180))
        n_banks = int(attrs.get("num_filter_banks", 1))
        t_st = max(1, int(attrs.get("temporal_stride", 1) or 1))
        det_w = int(attrs.get("detrend_window", 0) or 0)
        split_f = int(attrs.get("split_at_frame", 0) or 0)
        norm_h = bool(attrs.get("normalize_histogram", True))
        mean_c = bool(attrs.get("mean_center", False))
        use_mhz = bool(attrs.get("use_mhz_band", False))
        f_unit = str(attrs.get("freq_unit", "hz"))
        nv_val = int(attrs.get("nv", 32) or 32)
        w_choice = str(attrs.get("wavelet_choice", "gmw"))
        w_params = attrs.get("wavelet_parameters")
        w_str = f"('{w_choice}', {repr(w_params)})" if w_params is not None else w_choice

        lines.extend(
            [
                "[[jobs]]",
                'name = "cwt_features"',
                'type = "cwt"',
                "process_full_field = true",
                f"min_scale = {min_s}",
                f"max_scale = {max_s}",
                f"num_filter_banks = {n_banks}",
                f"freq_unit = {_toml_quote(f_unit)}",
                f"normalize_histogram = {'true' if norm_h else 'false'}",
                f"mean_center = {'true' if mean_c else 'false'}",
                f"wavelet = {_toml_quote(w_str)}",
                f"nv = {nv_val}",
            ]
        )
        if use_mhz:
            lines.append(f"min_freq_mhz = {float(attrs.get('min_freq_mhz', 12.0))}")
            lines.append(f"max_freq_mhz = {float(attrs.get('max_freq_mhz', 65.0))}")
        if t_st > 1:
            lines.append(f"temporal_stride = {t_st}")
        if det_w >= 3:
            lines.append(f"detrend_window = {det_w}")
        if split_f > 0:
            lines.append(f"split_at = {split_f}")
        if attrs.get("return_lock_in") or attrs.get("lock_in"):
            lines.append("lock_in = true")
            pm = str(attrs.get("phase_mode", "dual_phase"))
            lines.append(f"phase_mode = {_toml_quote(pm)}")
            if pm in ("custom_angle", "seat_angle"):
                lines.append(f"phase_offset_deg = {float(attrs.get('phase_offset_deg', 0.0))}")
            sm_f = int(attrs.get("lock_in_smooth_frames", 5) or 5)
            if sm_f != 5:
                lines.append(f"lock_in_smooth_frames = {sm_f}")
            sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
            if sm_px > 0.0:
                lines.append(f"lock_in_smooth_px = {sm_px}")
        lines.append("")
    elif job_type == "stft":
        n_fft = int(attrs.get("n_fft", 256))
        hop = int(attrs.get("hop_length", 4))
        det_w = int(attrs.get("detrend_window", 15) or 0)
        f_min = float(attrs.get("min_freq_mhz", 8.0))
        f_max = float(attrs.get("max_freq_mhz", 65.0))
        norm_h = bool(attrs.get("normalize_histogram", False))
        mean_c = bool(attrs.get("mean_center", True))
        lines.extend(
            [
                "[[jobs]]",
                'name = "stft_features"',
                'type = "stft"',
                f"n_fft = {n_fft}",
                f"hop_length = {hop}",
                f"detrend_window = {det_w}",
                f"min_freq_mhz = {f_min}",
                f"max_freq_mhz = {f_max}",
                f"normalize_histogram = {'true' if norm_h else 'false'}",
                f"mean_center = {'true' if mean_c else 'false'}",
            ]
        )
        if attrs.get("return_lock_in") or attrs.get("lock_in"):
            lines.append("lock_in = true")
            pm = str(attrs.get("phase_mode", "dual_phase"))
            lines.append(f"phase_mode = {_toml_quote(pm)}")
            if pm in ("custom_angle", "seat_angle"):
                lines.append(f"phase_offset_deg = {float(attrs.get('phase_offset_deg', 0.0))}")
            sm_f = int(attrs.get("lock_in_smooth_frames", 3) or 3)
            if sm_f != 3:
                lines.append(f"lock_in_smooth_frames = {sm_f}")
            sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
            if sm_px > 0.0:
                lines.append(f"lock_in_smooth_px = {sm_px}")
        lines.append("")
    elif job_type == "windowed_vocoder":
        win_s = float(attrs.get("window_s", 360.0))
        step_s = float(attrs.get("step_s", 180.0))
        f_min = float(attrs.get("min_freq_mhz", 10.0))
        f_max = float(attrs.get("max_freq_mhz", 70.0))
        lines.extend(
            [
                "[[jobs]]",
                'name = "wave_navigator_scout"',
                'type = "windowed_vocoder"',
                f"window_s = {win_s}",
                f"step_s = {step_s}",
                f"min_freq_mhz = {f_min}",
                f"max_freq_mhz = {f_max}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "[[jobs]]",
                'name = "fft_features"',
                'type = "fft"',
                "process_full_field = true",
                "",
            ]
        )

    return "\n".join(lines)



class SpectralWidget(QWidget):
    """Main Napari dock widget coordinating live pixel spectral inspection, transforms, and Workspace Sessions."""

    def __init__(self, napari_viewer: Any, use_gpu: Optional[bool] = None) -> None:
        """Initialize the Pixel Inspector, 5-stage workflow toolbox, Results History tree, and GPU telemetry bar."""
        super().__init__()
        from cellstream.utils import query_hardware_telemetry

        self.viewer = napari_viewer
        init_hw = query_hardware_telemetry(use_gpu=True)
        self._has_gpu_hardware = bool(init_hw.get("has_gpu", False))
        self.use_gpu = bool(self._has_gpu_hardware if use_gpu is None else (bool(use_gpu) and self._has_gpu_hardware))
        self.cid = None
        self.canvas = None
        self.last_x = None
        self.last_y = None
        self.last_z = None
        self.last_layer = None
        self._last_custom_traces = None
        self._last_custom_trace_meta = None

        # Playback time-cursor synchronization state (throttled to 4 Hz during slider scrubbing)
        self.current_time_index = 0
        self.time_cursor_lines = []
        self._time_cursor_specs = []
        self.spectrogram_images = []
        self.cwt_magnitudes = []
        self.toolbar = None
        self._axes = None
        self._n_channels = 0
        self._linking = False
        self.viewer.dims.events.current_step.connect(self.update_time_cursor)
        self.last_update_time = 0.0
        self.update_interval = 0.25
        self._lazy_streams = []

        # Workspace Session and Results History registries
        self.cwt_count = 0
        self.stft_count = 0
        self.fft_count = 0
        self.fm_seg_count = 0
        self.reg3d_count = 0
        self.vocoder3d_count = 0
        self.results_dict = {}
        self._workspace_items = {}
        self._layer_to_ws_id = {}
        self._item_step_meta = {}
        self.cell_explorer: Optional[CellExplorerWidget] = None

        # Default Pixel Inspector spectral analysis parameters
        self.wavelet = "gmw"
        self.nv = 32
        self.do_plot_zscore = True
        self.wavelet_params = {}
        self.show_nyquist = False
        self.detrend_pixel = False
        self.detrend_window_frames = 15
        self.spectrogram_mode = "CWT"
        self.stft_inspector_n_fft = 128
        self.stft_inspector_hop = 4
        
        # Create controls
        self.create_controls()
        
        # Activation toggle
        self.activate_button = QPushButton("Activate Pixel Inspector")
        self.activate_button.setCheckable(True)
        self.activate_button.setChecked(True)
        self.activate_button.setToolTip(
            "Enable or pause interactive Shift+Click pixel plotting on the active napari movie.\n"
            "Default: Active. Uncheck if Shift+Click conflicts with manual ROI/label drawing."
        )
        self.activate_button.toggled.connect(self.toggle_activation)
        
        # Status indicator
        self.status_label = QLabel("Status: ACTIVE - Shift+Click on image")
        self.status_label.setStyleSheet("font-size: 11px; color: #9ecbff;")
        self.status_label.setWordWrap(True)
        
        # Plot container
        self.plot_container = QWidget()
        self.plot_container.setLayout(QVBoxLayout())
        self.plot_container.setMinimumWidth(100)
        
        # Spectral feature generator widgets (housed in the dedicated bottom-right `Spectral` tab)
        self.fft_gui = fft_gui_widget
        self.fft_gui.use_gpu.value = self.use_gpu
        self.fft_gui.use_gpu.enabled = self._has_gpu_hardware
        try:
            self.fft_gui.called.disconnect()
        except (ValueError, TypeError):
            pass
        self.fft_gui.called.connect(self.handle_fft_result)
        self.fft_gui.native.setVisible(True)

        self.cwt_gui = generate_cwt_features_widget
        self.cwt_gui.use_gpu.value = self.use_gpu
        self.cwt_gui.use_gpu.enabled = self._has_gpu_hardware
        try:
            self.cwt_gui.called.disconnect()
        except (ValueError, TypeError):
            pass
        self.cwt_gui.called.connect(self.handle_cwt_result)
        self.cwt_gui.native.setVisible(True)

        self.stft_gui = stft_gui_widget
        self.stft_gui.use_gpu.value = self.use_gpu
        self.stft_gui.use_gpu.enabled = self._has_gpu_hardware
        try:
            self.stft_gui.called.disconnect()
        except (ValueError, TypeError):
            pass
        self.stft_gui.called.connect(self.handle_stft_result)
        self.stft_gui.native.setVisible(True)

        self.extract_cells_gui = extract_single_cell_widget
        self.dual_phase_pixel_gui = dual_phase_unmix_pixels_widget
        self.extract_cells_gui._get_selected_result_cb = self._get_selected_result_entry
        self.dual_phase_pixel_gui._get_selected_result_cb = self._get_selected_result_entry

        # Unified smart movie opener + editable dt (s) chip
        self.open_movie_button = QPushButton("Open Movie")
        self.open_movie_button.setToolTip(
            "Smart-open TIFF, OME-TIFF, ND2, Zarr, or a 3D SPIM folder.\n"
            "Default: automatically reads frame interval dt (s) and sequential camera channel delays."
        )
        self.open_movie_button.clicked.connect(self.open_smart_dialog)
        self.load_button = self.open_movie_button  # Backwards-compatible alias

        self.load_mode_combo = QComboBox()
        self.load_mode_combo.addItems(["Auto", "In-Memory", "Lazy Stream", "3D / SPIM", "Ingest to Zarr"])
        self.load_mode_combo.setToolTip(
            "Choose how `Open Movie` loads files:\n"
            "• Auto (default): Creates an instant zero-copy Workspace Session in Results History (RAM for small movies, Lazy Stream for >1500 frames / >500 MB, 3D crop for Z-stacks).\n"
            "• In-Memory / Lazy Stream / 3D / SPIM: Force a specific virtual loader.\n"
            "• Ingest to Zarr: Immediately write a disk-backed CellStream .zarr store via `ingest` and open it as a Workspace Session."
        )

        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setRange(0.001, 36000.0)
        self.dt_spin.setDecimals(2)
        self.dt_spin.setSingleStep(0.5)
        self.dt_spin.setValue(1.0)
        self.dt_spin.setPrefix("dt: ")
        self.dt_spin.setSuffix(" s")
        self.dt_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.dt_spin.setAlignment(Qt.AlignCenter)
        self.dt_spin.setMinimumWidth(92)
        self.dt_spin.setToolTip(
            "Frame interval dt (seconds/frame) for the active movie layer.\n"
            "Auto-populated from ND2/OME metadata; edit manually to override physical mHz and hours axes."
        )
        self.dt_spin.valueChanged.connect(self._on_dt_spin_edited)

        # Backwards-compatible legacy button attributes (not shown in compact top bar)
        self.load_3d_button = QPushButton("Load 3D / SPIM")
        self.load_3d_button.setVisible(False)
        self.load_3d_button.clicked.connect(self.open_3d_spim_dialog)
        self.stream_long_button = QPushButton("Stream Long Movie")
        self.stream_long_button.setVisible(False)
        self.stream_long_button.clicked.connect(self.open_long_movie_dialog)

        load_row = QHBoxLayout()
        load_row.setContentsMargins(0, 0, 0, 0)
        load_row.setSpacing(6)
        load_row.addWidget(self.open_movie_button, 3)
        load_row.addWidget(self.load_mode_combo, 2)
        load_row.addWidget(self.dt_spin, 2)

        # Save plots button
        self.save_plot_button = QPushButton("Save Timeseries")
        self.save_plot_button.setToolTip(
            "Export the currently inspected pixel or Single-Cell Explorer trace to CSV or NumPy (.npy)."
        )
        self.save_plot_button.clicked.connect(self.save_timeseries)
        self.plot_container.layout().addWidget(self.save_plot_button, 0, Qt.AlignTop)
        
        # Top-Left column: Pure Pixel Inspector (loading, dt, Shift+Click settings, Sync Band)
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setAlignment(Qt.AlignTop)
        left_panel.setLayout(left_layout)
        
        left_layout.addLayout(load_row)
        left_layout.addWidget(self.status_label)
        left_layout.addWidget(self.activate_button)
        left_layout.addSpacing(6)
        left_layout.addWidget(self.controls_group)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(100)
        scroll_area.setWidget(left_panel)

        # Bottom-Left: Results History Tree
        self.results_panel = QGroupBox("     Results History")
        results_layout = QVBoxLayout()
        self.results_panel.setLayout(results_layout)

        self.results_tree = QTreeWidget()
        self.results_tree.setColumnCount(2)
        self.results_tree.setHeaderLabels(["Key/Channel/Feature", "Value/Type"])
        self.results_tree.setColumnWidth(0, 180)
        self.results_tree.setToolTip(
            "History of computed FFT, CWT, STFT, FM Masks, and Single-Cell Tables.\n"
            "• Double-click any array leaf to re-open it in napari, or any DataFrame to launch Single-Cell Explorer.\n"
            "• Highlight a result before running `Masks & Aggregate -> Extract Single-Cell Data` or `Spectral -> Dual-Phase Unmix (Pixels)`."
        )
        self.results_tree.itemDoubleClicked.connect(self.on_tree_item_double_clicked)
        self.results_tree.currentItemChanged.connect(self._on_results_tree_current_changed)
        results_layout.addWidget(self.results_tree)

        # Tidy 2-row semantic action bar under Results History
        from qtpy.QtWidgets import QMenu

        buttons_row1 = QHBoxLayout()
        buttons_row1.setSpacing(4)

        self.explore_cells_button = QPushButton("Explore Cells")
        self.explore_cells_button.setToolTip(
            "Open interactive Single-Cell Scatter, 1D Histogram, Bidirectional FOV Cell Inspector, and Chained Gating "
            "(or double-click any cell DataFrame in Results History)"
        )
        self.explore_cells_button.clicked.connect(self.open_selected_in_cell_explorer)
        buttons_row1.addWidget(self.explore_cells_button)

        self.write_zarr_button = QPushButton("Write to Zarr")
        self.write_zarr_button.setToolTip("Save the selected Workspace, feature dictionary, or embedded cell tables to a chunked Zarr store.")
        self.write_zarr_button.clicked.connect(self.save_result_to_zarr)
        buttons_row1.addWidget(self.write_zarr_button)

        self.load_zarr_button = QPushButton("Load Zarr")
        self.load_zarr_button.setToolTip("Load a previously saved CellStream Zarr store (including embedded /tables) into Results History.")
        self.load_zarr_button.clicked.connect(self.load_result_from_zarr)
        buttons_row1.addWidget(self.load_zarr_button)

        self.export_table_button = QPushButton("Export Table")
        self.export_table_button.setToolTip(
            "Export the selected DataFrame (Single-Cell Data, FM Tracks, Pixel Profile, or Reg3D Shifts) to Parquet or CSV."
        )
        self.export_table_button.clicked.connect(self.export_selected_dataframe)
        buttons_row1.addWidget(self.export_table_button)

        results_layout.addLayout(buttons_row1)

        buttons_row2 = QHBoxLayout()
        buttons_row2.setSpacing(4)

        self.apply_workflow_button = QPushButton("Load / Apply .toml")
        self.apply_workflow_button.setToolTip(
            "Load a .toml workflow file, clone an open Workspace's pipeline, or pick a built-in starter preset "
            "and replay all downstream stages directly onto the active Workspace."
        )
        self.apply_workflow_menu = QMenu(self)
        self.apply_workflow_menu.aboutToShow.connect(self._populate_apply_workflow_menu)
        self.apply_workflow_button.setMenu(self.apply_workflow_menu)
        buttons_row2.addWidget(self.apply_workflow_button, 2)

        self.export_toml_button = QPushButton("Export .toml")
        self.export_toml_button.setToolTip(
            "Preview and export the selected Workspace's exact pipeline as a reproducible `cellstream run` CLI .toml."
        )
        self.export_toml_button.clicked.connect(self.export_result_to_toml)
        buttons_row2.addWidget(self.export_toml_button, 1)

        self.delete_result_button = QPushButton("Trash")
        self.delete_result_button.setToolTip("Remove the selected entry (or Workspace step, updating its .toml) and free its memory.")
        self.delete_result_button.setStyleSheet("color: #ff6b6b;")
        self.delete_result_button.clicked.connect(self.delete_selected_result)
        buttons_row2.addWidget(self.delete_result_button, 1)

        results_layout.addLayout(buttons_row2)

        # Top horizontal splitter: Pixel Inspector controls (left) | Live 3-row Pixel Plots (right)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(scroll_area)
        splitter.addWidget(self.plot_container)
        splitter.setSizes([290, 350])

        main = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(5)
        main.setLayout(main_layout)

        # Top widget: two side-by-side panels
        top_widget = QWidget()
        top_row = QHBoxLayout(top_widget)
        top_row.addWidget(splitter)

        # Bottom widget: Results History tree (left) | 5-Tab Workflow Toolbox (right)
        bottom_panel = QWidget()
        bottom_layout = QHBoxLayout()

        def _dispatch_tool_result(result: Any, tool_name: str) -> None:
            """Route synchronous tool outputs or asynchronous `@thread_worker` jobs into `handle_image_tool_result`."""
            if result is None:
                return
            if hasattr(result, 'returned') and hasattr(result, 'start'):
                restore_func = self._show_activity_dock()
                result.returned.connect(lambda r: self.handle_image_tool_result(r, tool_name))
                result.finished.connect(restore_func)
                result.start()
            else:
                self.handle_image_tool_result(result, tool_name)

        def _build_stage_tab(
            tool_specs: Sequence[Tuple[str, Any, Optional[str]]],
            connect_default: bool = True,
        ) -> Tuple[QWidget, QComboBox, QStackedWidget]:
            """Assemble a workflow stage tab with a tool-selector dropdown above a scrollable widget stack."""
            panel = QWidget()
            lay = QVBoxLayout(panel)
            combo = QComboBox()
            stack = QStackedWidget()
            for label, mg_widget, result_name in tool_specs:
                combo.addItem(label)
                if hasattr(mg_widget, "use_gpu"):
                    mg_widget.use_gpu.value = self.use_gpu
                    mg_widget.use_gpu.enabled = self._has_gpu_hardware
                cont = QWidget()
                clay = QVBoxLayout(cont)
                clay.setAlignment(Qt.AlignTop)
                clay.addWidget(mg_widget.native)
                stack.addWidget(cont)
                if connect_default and result_name is not None:
                    try:
                        mg_widget.called.disconnect()
                    except (ValueError, TypeError):
                        pass
                    mg_widget.called.connect(lambda r, n=result_name: _dispatch_tool_result(r, n))
            combo.currentIndexChanged.connect(stack.setCurrentIndex)
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(stack)
            lay.addWidget(combo)
            lay.addWidget(sa)
            return panel, combo, stack

        # Tab 1: Preprocess
        preprocess_specs = [
            ("Downsample Image", downsample_gui_widget, "Downsampled"),
            ("Lag Align Channels", lag_align_channels_widget, "Lag Aligned"),
            ("Image Registration", image_registration_widget, "Registered Image"),
            ("FIR Filter", fir_filter_widget, "FIR Filter"),
            ("Hann Filter", hann_filter_widget, "Hann Filter"),
            ("Temporal Convolution", temporal_convolution_widget, "Temporal Convolution"),
        ]
        preprocess_panel, self.preprocess_combo, self.preprocess_stack = _build_stage_tab(preprocess_specs)
        self.preprocess_combo.setToolTip(
            "Select a preprocessing step to clean, downsample, motion-register, or temporally filter your movie before spectral analysis."
        )

        # Tab 2: Spectral (FFT / CWT / STFT + Dual-Phase Unmix + False-Color / Hilbert / Phase)
        spectral_specs = [
            ("FFT Features", self.fft_gui, None),
            ("CWT Features", self.cwt_gui, None),
            ("STFT Features", self.stft_gui, None),
            ("Dual-Phase Unmix (Pixels)", self.dual_phase_pixel_gui, "Dual-Phase Unmix"),
            ("False-Color Spectra", false_color_widget, "False Colored"),
            ("Hilbert Transform", hilbert_transform_widget, "Hilbert Transform"),
            ("Phase Features", phase_features_widget, "Phase Features"),
        ]
        spectral_panel, self.spectral_combo, self.spectral_stack = _build_stage_tab(spectral_specs)
        self.spectral_combo.setToolTip(
            "Select a spectral transform or phase-demodulation tool.\n"
            "Click `Sync Band -> Transforms` in the Pixel Inspector to auto-fill FFT, CWT, and STFT frequency bands."
        )
        self.spectral_combo.currentIndexChanged.connect(self._on_spectral_tool_changed)

        # Tab 3: Masks & Aggregate
        self.attach_masks_gui = attach_masks_widget
        self.fm_segment_gui = fm_segment_2d_widget
        masks_agg_specs = [
            ("Attach Masks", self.attach_masks_gui, "Attached Masks"),
            ("FM Auto-Segment (2D)", fm_segment_2d_widget, "FM Auto-Segment"),
            ("Extract Single-Cell Data", self.extract_cells_gui, "Single-Cell Data"),
            ("Pixel Profile Spectra", pixel_profile_widget, "Pixel Profile Spectra"),
            ("Generate 2D Landscape", landscape_generation_widget, "Generated Landscape"),
        ]
        masks_agg_panel, self.masks_agg_combo, self.masks_agg_stack = _build_stage_tab(masks_agg_specs)
        self.masks_agg_combo.setToolTip(
            "Attach external Cellpose/TIFF/NPY masks to the active Workspace, generate FM frequency-barcode cell masks/tracks, "
            "extract single-cell Spatial Lock-In & 2×2 Dual-Phase Unmixed tables, or build unsegmented pixel stoichiometry landscapes."
        )

        # Tab 4: 3D Tools
        tools_3d_panel, self.tools_3d_combo, self.tools_3d_stack = _build_stage_tab(ALL_3D_TOOLS)
        self.tools_3d_combo.setToolTip(
            "Volumetric 3D / 5D light-sheet (SPIM) tools: Z-stack projection, 3D registration, 3D Phase Vocoder, and volumetric raycasting."
        )

        # Tab 5: Long Movie
        long_tools_panel, self.long_tools_combo, self.long_tools_stack = _build_stage_tab(ALL_LONG_MOVIE_TOOLS)
        self.long_tools_combo.setToolTip(
            "Streaming tools for multi-hour multi-GB movies: Wave Navigator Scout, ROI Materialization, and FM Ridge Classification."
        )

        # Backwards-compatible aliases
        self.image_tools_combo = self.masks_agg_combo
        self.image_tools_stack = self.masks_agg_stack
        self.fft_group = _SpectralToolGroupProxy(self, "FFT Features", self.fft_gui)
        self.cwt_group = _SpectralToolGroupProxy(self, "CWT Features", self.cwt_gui)
        self.stft_group = _SpectralToolGroupProxy(self, "STFT Features", self.stft_gui)

        self.toolbox_tabs = QTabWidget()
        self.toolbox_tabs.addTab(preprocess_panel, "Preprocess")
        self.toolbox_tabs.addTab(spectral_panel, "Spectral")
        self.toolbox_tabs.addTab(masks_agg_panel, "Masks & Aggregate")
        self.toolbox_tabs.addTab(tools_3d_panel, "3D Tools")
        self.toolbox_tabs.addTab(long_tools_panel, "Long Movie")

        self.toolbox_tabs.setTabToolTip(
            0, "Stage 1 — Preprocess: Downsample, wave-safe motion registration, FIR/Hann filtering, and temporal smoothing."
        )
        self.toolbox_tabs.setTabToolTip(
            1, "Stage 2 — Spectral: FFT (+ Phase Vocoder & Lock-In), CWT (+ Lock-In & seam split), STFT, Dual-Phase Unmix, Hilbert, and Phase Velocity."
        )
        self.toolbox_tabs.setTabToolTip(
            2, "Stage 3 — Masks & Aggregate: FM Auto-Segment (2D / Timeseries + LAP), Single-Cell Spatial Lock-In & 2×2 Unmix tables, and 2D Landscapes."
        )
        self.toolbox_tabs.setTabToolTip(
            3, "3D Tools: Volumetric 5D SPIM Z-projection, 3D registration, 3D FM Vocoder, and GPU raycast movies."
        )
        self.toolbox_tabs.setTabToolTip(
            4, "Long Movie: Out-of-core Wave Navigator Scout, lazy Stream ROI extractor, and multi-hour FM Ridge Tracker."
        )
        self.toolbox_tabs.setCurrentIndex(1)
        self.toolbox_tabs.currentChanged.connect(self._on_toolbox_tab_changed)

        # Add widgets to bottom panel
        bottom_layout.addWidget(self.results_panel, 2)
        bottom_layout.addWidget(self.toolbox_tabs, 3)
        bottom_panel.setLayout(bottom_layout)
        bottom_panel.setMinimumWidth(100)

        ### Connect top and bottom widgets
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(top_widget)
        splitter.addWidget(bottom_panel)
        splitter.setSizes([450, 350])  
        
        # Compact 1-line hardware accelerator & memory telemetry footer strip
        self.telemetry_bar = QFrame()
        self.telemetry_bar.setFixedHeight(24)
        self.telemetry_bar.setStyleSheet(
            "QFrame { background-color: #1c2026; border-top: 1px solid #30363d; border-radius: 3px; }"
        )
        telemetry_layout = QHBoxLayout(self.telemetry_bar)
        telemetry_layout.setContentsMargins(8, 1, 8, 1)
        telemetry_layout.setSpacing(10)

        self.accel_status_btn = QPushButton()
        self.accel_status_btn.setFlat(True)
        self.accel_status_btn.setCursor(
            Qt.PointingHandCursor if self._has_gpu_hardware else Qt.ArrowCursor
        )
        self.accel_status_btn.clicked.connect(self.toggle_gpu_mode)

        self.mem_status_label = QLabel()
        self.mem_status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.free_cache_btn = QPushButton("Free Cache")
        self.free_cache_btn.setFixedHeight(18)
        self.free_cache_btn.setToolTip("Release cached PyTorch GPU allocator memory")
        self.free_cache_btn.setStyleSheet(
            "QPushButton { font-size: 10px; color: #9da7b3; background: #262c36; "
            "border: 1px solid #3b434f; border-radius: 3px; padding: 0px 6px; }"
            "QPushButton:hover { color: #ffffff; border-color: #58a6ff; }"
        )
        self.free_cache_btn.setVisible(self._has_gpu_hardware)
        self.free_cache_btn.clicked.connect(self.free_gpu_cache)

        telemetry_layout.addWidget(self.accel_status_btn, 0)
        telemetry_layout.addStretch(1)
        telemetry_layout.addWidget(self.mem_status_label, 0)
        telemetry_layout.addWidget(self.free_cache_btn, 0)

        # Finalize split-pane layout and bottom hardware telemetry bar
        main_layout.addWidget(splitter, 1)
        main_layout.addWidget(self.telemetry_bar, 0)
        self.setLayout(main_layout)
        self.setMinimumWidth(150)

        # Connect Napari layer events and start periodic hardware telemetry polling
        self.viewer.layers.selection.events.active.connect(self._sync_dt_spin_from_active_layer)
        self.viewer.layers.events.inserted.connect(self._refresh_labels_layer_choices)
        self.viewer.layers.events.removed.connect(self._refresh_labels_layer_choices)
        self.toggle_activation(True)
        self.propagate_wavelet_params_to_cwt_widget()
        self.fmax = self.fft_gui.max_bin.value
        self._sync_all_transform_band_uis()
        self._refresh_labels_layer_choices()

        self.refresh_hardware_telemetry()
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(2000)
        self._telemetry_timer.timeout.connect(self.refresh_hardware_telemetry)
        self._telemetry_timer.start()

    def select_tool(self, tab_name: str, tool_label: Optional[str] = None) -> None:
        """Programmatically activate a bottom-right workflow tab and optional tool inside it."""
        combo_map = {
            "Preprocess": self.preprocess_combo,
            "Spectral": self.spectral_combo,
            "Masks & Aggregate": self.masks_agg_combo,
            "3D Tools": self.tools_3d_combo,
            "Long Movie": self.long_tools_combo,
        }
        for i in range(self.toolbox_tabs.count()):
            if self.toolbox_tabs.tabText(i) == tab_name:
                self.toolbox_tabs.setCurrentIndex(i)
                break
        if tool_label is not None and tab_name in combo_map:
            combo = combo_map[tab_name]
            idx = combo.findText(tool_label)
            if idx >= 0:
                combo.setCurrentIndex(idx)

    def _on_spectral_tool_changed(self, idx: int) -> None:
        """Refresh physical frequency-band vs bin/scale controls when switching Spectral tools."""
        if idx == 0 and hasattr(self.fft_gui, "sync_band_ui"):
            self.fft_gui.sync_band_ui("tab")
        elif idx == 1 and hasattr(self.cwt_gui, "sync_band_ui"):
            self.cwt_gui.sync_band_ui("tab")
        elif idx == 2 and hasattr(self.stft_gui, "sync_band_ui"):
            self.stft_gui.sync_band_ui("tab")

    def _on_toolbox_tab_changed(self, idx: int) -> None:
        """Refresh frequency-band widgets or segmentation Labels dropdowns when switching workflow tabs."""
        tname = self.toolbox_tabs.tabText(idx)
        if tname == "Spectral":
            self._on_spectral_tool_changed(self.spectral_combo.currentIndex())
        elif tname == "Masks & Aggregate":
            self._refresh_labels_layer_choices()

    def _refresh_labels_layer_choices(self, event: Any = None) -> None:
        """Repopulate Napari Labels layer dropdowns whenever layers are inserted or removed."""
        for attr in ("extract_cells_gui", "attach_masks_gui"):
            w = getattr(self, attr, None)
            if w is not None and hasattr(w, "labels_layer_name"):
                try:
                    w.labels_layer_name.reset_choices()
                except Exception:
                    pass

    def _refresh_workspace_summary(self, ws_item: QTreeWidgetItem) -> None:
        """Update the step count badge and pipeline tooltip shown on a Workspace root item."""
        ws_dict = self.results_dict.get(id(ws_item))
        if not is_workspace_dict(ws_dict):
            return
        log = ws_dict.get("_pipeline_log") or []
        stages = [s for s in log if isinstance(s, dict) and s.get("kind", "stage") == "stage"]
        notes = [s for s in log if isinstance(s, dict) and s.get("kind", "stage") != "stage"]
        has_ext_masks = bool(ws_dict.get("masks") is not None)
        mask_badge = " · masks" if has_ext_masks else ""
        suffix = f" (+{len(notes)} note)" if notes else ""
        ws_item.setText(1, f"Workspace · {len(stages)} step{'s' if len(stages) != 1 else ''}{mask_badge}{suffix}")
        chain_txt = " -> ".join(str(s.get("type", "?")) for s in stages) if stages else "ingest"
        mask_src = (ws_dict.get("_attrs") or {}).get("masks_source_path")
        mask_line = f"\nAttached masks: {mask_src}" if mask_src else ("\nAttached masks: in-memory" if has_ext_masks else "")
        tip = (
            f"Workspace Session Pipeline:\n{chain_txt}{mask_line}\n\n"
            "• Delete any child node (including `masks`) to remove it from the session & exported .toml.\n"
            "• Click `Write to Zarr` to save unified .zarr (with optional raw-data pruning).\n"
            "• Click `Export .toml` to preview & export the entire reproducible CLI pipeline."
        )
        ws_item.setToolTip(0, tip)
        ws_item.setToolTip(1, tip)

    def _upsert_workspace_masks_tree_item(
        self,
        ws_item: QTreeWidgetItem,
        ws_dict: dict,
        masks_arr: Any,
        *,
        mask_path: Optional[str] = None,
        layer_name: Optional[str] = None,
    ) -> QTreeWidgetItem:
        """Attach masks onto `ws_dict` (updating `ingest.masks` for .toml) and show a WYSIWYG `masks` node under `ws_item`."""
        attach_external_mask_to_workspace(
            ws_dict,
            masks_arr,
            mask_path=mask_path,
            mask_layer_name=layer_name,
        )
        ws_id = (ws_dict.get("_attrs") or {}).get("workspace_id", "")

        existing = None
        raw_idx = -1
        for i in range(ws_item.childCount()):
            ch = ws_item.child(i)
            if ch.text(0) == "raw_timeseries":
                raw_idx = i
            elif ch.text(0) == "masks":
                existing = ch
                break

        if existing is None:
            child = QTreeWidgetItem()
            child.setText(0, "masks")
            insert_at = (raw_idx + 1) if raw_idx >= 0 else 0
            ws_item.insertChild(insert_at, child)
        else:
            child = existing

        arr_np = np.asarray(masks_arr)
        shp = "x".join(map(str, arr_np.shape))
        n_cells = int(np.sum(np.unique(arr_np) > 0)) if arr_np.size > 0 else 0
        src_note = f" · {os.path.basename(str(mask_path))}" if mask_path else ""
        child.setText(1, f"Labels [{shp}] ({n_cells} cells){src_note}")
        tip = (
            f"Attached Workspace Masks ({n_cells} cells, shape {arr_np.shape})\n"
            + (f"Source file: {mask_path}\n" if mask_path else "Source: in-memory Napari Labels layer\n")
            + "• Double-click to re-add to the napari canvas.\n"
            + "• Click Trash/Delete to detach from this Workspace & exported .toml."
        )
        child.setToolTip(0, tip)
        child.setToolTip(1, tip)

        self.results_dict[id(child)] = arr_np
        self._item_step_meta[id(child)] = {"ws_id": ws_id, "step_id": "", "data_key": "masks"}
        self._refresh_workspace_summary(ws_item)
        ws_item.setExpanded(True)
        return child

    def _register_workspace(
        self,
        *,
        source_path: str,
        raw_data: Any,
        acq_meta: Optional[dict],
        layer: Any = None,
        load_mode: str = "Auto",
        z_policy: str = "max",
        masks_path: Optional[str] = None,
        masks_data: Optional[Any] = None,
        existing_pipeline_log: Optional[list] = None,
        zarr_disk_path: Optional[str] = None,
        existing_dict: Optional[dict] = None,
        title_override: Optional[str] = None,
    ) -> Tuple[QTreeWidgetItem, Dict[str, Any]]:
        """Create a Zarr-structured Workspace Session root in Results History."""
        norm_p = os.path.normpath(str(source_path or "Dataset"))
        stem = os.path.splitext(os.path.basename(norm_p))[0] or os.path.basename(norm_p)
        if stem.lower().endswith(".ome"):
            stem = stem[:-4]

        # Build the in-memory Workspace dictionary mirroring a CellStream Zarr group hierarchy
        ws_dict = create_workspace_dict(
            source_path=source_path,
            raw_data=raw_data,
            acquisition=acq_meta,
            load_mode=load_mode,
            z_policy=z_policy,
            masks_path=masks_path,
            masks_data=masks_data,
            existing_pipeline_log=existing_pipeline_log,
            zarr_disk_path=zarr_disk_path,
        )
        if isinstance(existing_dict, dict):
            for k, v in existing_dict.items():
                if k in ("_attrs", "_pipeline_log"):
                    continue
                ws_dict.setdefault(k, v)
            old_attrs = existing_dict.get("_attrs")
            if isinstance(old_attrs, dict):
                merged_attrs = dict(old_attrs)
                merged_attrs.update(ws_dict["_attrs"])
                ws_dict["_attrs"] = merged_attrs

        ws_id = ws_dict["_attrs"]["workspace_id"]
        ws_title = title_override or f"Workspace: {stem}"
        ws_item = QTreeWidgetItem(self.results_tree)
        ws_item.setText(0, ws_title)
        self.results_dict[id(ws_item)] = ws_dict
        self._workspace_items[ws_id] = ws_item
        if layer is not None:
            self._layer_to_ws_id[id(layer)] = ws_id

        # For compact Zarr Workspaces where raw_timeseries was omitted to save disk space,
        # expose a dedicated `raw_timeseries (linked)` row that lazy-streams the original movie on double-click.
        src_str = str(source_path or "").strip()
        is_linked_movie = (
            "raw_timeseries" not in ws_dict
            and src_str
            and not src_str.lower().rstrip("/\\").endswith(".zarr")
        )
        if is_linked_movie:
            link_item = QTreeWidgetItem(ws_item)
            link_item.setText(0, "raw_timeseries (linked)")
            link_fname = os.path.basename(os.path.normpath(src_str))
            link_exists = os.path.isfile(src_str)
            link_item.setText(
                1,
                f"Double-click to stream: {link_fname}" if link_exists else f"Double-click to locate: {link_fname}",
            )
            link_tip = (
                f"Linked raw movie (omitted from compact Zarr to save disk):\n{src_str}\n\n"
                "Double-click to zero-copy stream into Napari (or locate if moved)."
            )
            link_item.setToolTip(0, link_tip)
            link_item.setToolTip(1, link_tip)
            self.results_dict[id(link_item)] = {
                "_linked_raw_video": True,
                "source_path": src_str,
                "ws_id": ws_id,
            }

        # Populate initial Workspace children while hiding internal `_attrs` and `_pipeline_log` metadata
        for k, v in ws_dict.items():
            if k in ("_attrs", "_pipeline_log"):
                continue
            child = QTreeWidgetItem(ws_item)
            child.setText(0, str(k))
            self.results_dict[id(child)] = v
            self.populate_tree(child, v)
            if k == "raw_timeseries":
                if getattr(v, "is_lazy", False):
                    shp = "x".join(map(str, v.shape))
                    child.setText(1, f"LazyStream [{shp}] ({v.dtype})")
                elif isinstance(v, (np.ndarray, torch.Tensor)):
                    shp = "x".join(map(str, v.shape))
                    child.setText(1, f"Array [{shp}] ({v.dtype})")
            else:
                self._item_step_meta[id(child)] = {"ws_id": ws_id, "step_id": "", "data_key": str(k)}

        self._refresh_workspace_summary(ws_item)
        ws_item.setExpanded(True)
        self.results_tree.setCurrentItem(ws_item)
        return ws_item, ws_dict

    def _resolve_active_workspace(self) -> Tuple[Optional[QTreeWidgetItem], Optional[Dict[str, Any]]]:
        """Return `(ws_item, ws_dict)` for the active movie/selection, or `(None, None)` if none exists."""
        # 1. Check whether the highlighted Results History item belongs to a Workspace Session
        cur = self.results_tree.currentItem()
        if cur is not None:
            r = cur
            while r.parent() is not None:
                r = r.parent()
            d = self.results_dict.get(id(r))
            if is_workspace_dict(d):
                return r, d

        # 2. Fall back to the active or last-inspected Napari layer and match by layer ID or source file path
        for lyr in (self.viewer.layers.selection.active, self.last_layer):
            if lyr is None:
                continue
            ws_id = self._layer_to_ws_id.get(id(lyr))
            if ws_id and ws_id in self._workspace_items:
                ws_item = self._workspace_items[ws_id]
                ws_dict = self.results_dict.get(id(ws_item))
                if is_workspace_dict(ws_dict):
                    return ws_item, ws_dict
            acq = (getattr(lyr, "metadata", None) or {}).get("acquisition") or {}
            src_p = acq.get("source_path")
            if src_p:
                for ws_item in self._workspace_items.values():
                    ws_dict = self.results_dict.get(id(ws_item))
                    if is_workspace_dict(ws_dict):
                        ws_src = (ws_dict.get("_attrs") or {}).get("source_path")
                        if ws_src and os.path.abspath(str(ws_src)) == os.path.abspath(str(src_p)):
                            self._layer_to_ws_id[id(lyr)] = ws_dict["_attrs"]["workspace_id"]
                            return ws_item, ws_dict
        return None, None

    def _attach_step_to_workspace(
        self,
        ws_item: QTreeWidgetItem,
        ws_dict: dict,
        *,
        label: str,
        summary: str,
        step_type: str,
        step_name: str,
        params: Optional[dict],
        data_key: str,
        data_value: Any,
        kind: str = "stage",
        overwrite_key: bool = False,
        populate_children: bool = True,
        new_layers: Optional[list] = None,
    ) -> QTreeWidgetItem:
        """Append a computed result & provenance step as a WYSIWYG child node under `ws_item`."""
        ws_id = ws_dict["_attrs"]["workspace_id"]
        sid, resolved_key = append_workspace_step(
            ws_dict,
            step_type=step_type,
            name=step_name,
            params=params or {},
            kind=kind,
            data_key=data_key,
            data_value=data_value,
            overwrite_key=overwrite_key,
        )
        child_item = QTreeWidgetItem(ws_item)
        child_item.setText(0, label)
        child_item.setText(1, summary)
        self.results_dict[id(child_item)] = data_value
        self._item_step_meta[id(child_item)] = {
            "ws_id": ws_id,
            "step_id": sid,
            "data_key": resolved_key,
        }
        if populate_children and isinstance(data_value, dict):
            self.populate_tree(child_item, data_value)
        if new_layers:
            for nl in new_layers:
                if nl is not None:
                    self._layer_to_ws_id[id(nl)] = ws_id
        self._refresh_workspace_summary(ws_item)
        ws_item.setExpanded(True)
        child_item.setExpanded(False)
        self.results_tree.setCurrentItem(child_item)
        return child_item

    def _get_selected_result_entry(self) -> Tuple[Optional[str], Any]:
        """Return `(name, data)` for the selected Results History entry (resolving Workspace children cleanly)."""
        item = self.results_tree.currentItem()
        if item is None and self.results_tree.topLevelItemCount() > 0:
            item = self.results_tree.topLevelItem(self.results_tree.topLevelItemCount() - 1)
        if item is None:
            return None, None

        # Walk up parent links to check whether the selection resides inside a Workspace Session
        chain = []
        curr = item
        while curr is not None:
            chain.append(curr)
            curr = curr.parent()
        root = chain[-1]
        root_data = self.results_dict.get(id(root))

        if is_workspace_dict(root_data):
            # When a specific step child (or array leaf inside it) is highlighted, return that step's payload
            if len(chain) >= 2:
                step_item = chain[-2]
                step_val = self.results_dict.get(id(step_item))
                if step_val is not None:
                    return step_item.text(0), step_val
            # When the Workspace root is highlighted directly, prefer the most recent spectral transform result
            for i in range(root.childCount() - 1, -1, -1):
                ch_it = root.child(i)
                ch_val = self.results_dict.get(id(ch_it))
                if isinstance(ch_val, dict) and not is_workspace_dict(ch_val):
                    t_low = ch_it.text(0).lower()
                    if any(tok in t_low for tok in ("fft", "cwt", "stft")):
                        return ch_it.text(0), ch_val
            return root.text(0), root_data

        return root.text(0), root_data

    def set_gpu_enabled(self, enabled: bool) -> None:
        """Enable or disable GPU acceleration (CUDA / Apple MPS) live across all plugin widgets."""
        from cellstream.utils import query_hardware_telemetry

        hw = query_hardware_telemetry(use_gpu=True)
        self._has_gpu_hardware = bool(hw.get("has_gpu", False))
        self.use_gpu = bool(enabled and self._has_gpu_hardware)

        for w_obj in (self.fft_gui, self.cwt_gui, self.stft_gui, self.fm_segment_gui):
            if w_obj is not None and hasattr(w_obj, "use_gpu"):
                w_obj.use_gpu.enabled = self._has_gpu_hardware
                w_obj.use_gpu.value = self.use_gpu

        if hasattr(image_registration_widget, "use_gpu"):
            is_ws = str(image_registration_widget.registration_mode.value).upper() in (
                "WAVE_SAFE",
                "PHASE",
                "PHASE_CORR",
            )
            image_registration_widget.use_gpu.enabled = bool(self._has_gpu_hardware and is_ws)
            image_registration_widget.use_gpu.value = self.use_gpu

        for _, mg_widget, _ in list(ALL_3D_TOOLS) + list(ALL_LONG_MOVIE_TOOLS):
            if hasattr(mg_widget, "use_gpu"):
                mg_widget.use_gpu.enabled = self._has_gpu_hardware
                mg_widget.use_gpu.value = self.use_gpu

        self.refresh_hardware_telemetry()

    def toggle_gpu_mode(self) -> None:
        """Toggle GPU acceleration on or off when compatible CUDA or Apple MPS hardware is available."""
        if not self._has_gpu_hardware:
            self.refresh_hardware_telemetry()
            return
        self.set_gpu_enabled(not self.use_gpu)

    def free_gpu_cache(self) -> None:
        """Run Python garbage collection and release unused PyTorch GPU allocator blocks."""
        import gc
        from cellstream.utils import empty_device_cache

        gc.collect()
        empty_device_cache()
        self.refresh_hardware_telemetry()

    def refresh_hardware_telemetry(self) -> Dict[str, Any]:
        """Query active compute backend and VRAM/RAM usage to update the bottom telemetry footer."""
        from cellstream.utils import query_hardware_telemetry

        hw = query_hardware_telemetry(use_gpu=bool(self.use_gpu))
        self._has_gpu_hardware = bool(hw.get("has_gpu", False))
        cuda_ok = bool(hw.get("cuda_available", False))
        mps_ok = bool(hw.get("mps_available", False))
        active = str(hw.get("active_backend", "cpu"))

        if active == "cuda":
            raw_name = str(hw.get("cuda_device_name") or "CUDA GPU")
            short_name = raw_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
            if len(short_name) > 22:
                short_name = short_name[:20] + "…"
            dot_color = "#3fb950"
            pill_text = f"● CUDA • {short_name}"
        elif active == "mps":
            dot_color = "#3fb950"
            pill_text = "● MPS • Apple Silicon"
        elif self._has_gpu_hardware:
            ready_tag = "CUDA" if cuda_ok else "MPS"
            dot_color = "#d29922"
            pill_text = f"● CPU Mode ({ready_tag} off)"
        else:
            dot_color = "#f85149"
            pill_text = "● CPU Only"

        self.accel_status_btn.setText(pill_text)
        self.accel_status_btn.setStyleSheet(
            f"QPushButton {{ font-size: 11px; font-weight: 600; color: {dot_color}; "
            "background: transparent; border: none; padding: 0px 2px; text-align: left; }"
            "QPushButton:hover { text-decoration: underline; }"
        )

        # Build compact accelerator availability and live VRAM/RAM pressure readout
        avail_chip = f"CUDA {'✓' if cuda_ok else '✗'}  MPS {'✓' if mps_ok else '✗'}"
        mem_parts = [avail_chip]
        high_pressure = False

        v_used = hw.get("vram_used_bytes")
        v_tot = hw.get("vram_total_bytes")
        mps_alloc = hw.get("mps_allocated_bytes")
        r_used = int(hw.get("ram_used_bytes") or 0)
        r_tot = int(hw.get("ram_total_bytes") or 0)
        r_pct = float(hw.get("ram_percent") or 0.0)

        if cuda_ok and v_used is not None and v_tot:
            vu_gb = float(v_used) / (1024.0**3)
            vt_gb = float(v_tot) / (1024.0**3)
            mem_parts.append(f"VRAM {vu_gb:.1f}/{vt_gb:.1f} GB")
            if vt_gb > 0 and (vu_gb / vt_gb) >= 0.85:
                high_pressure = True
        elif mps_ok and mps_alloc is not None:
            ma_gb = float(mps_alloc) / (1024.0**3)
            mem_parts.append(f"MPS {ma_gb:.1f} GB")

        if r_tot > 0:
            ru_gb = float(r_used) / (1024.0**3)
            rt_gb = float(r_tot) / (1024.0**3)
            mem_parts.append(f"RAM {ru_gb:.1f}/{rt_gb:.1f} GB")
            if r_pct >= 85.0:
                high_pressure = True

        mem_color = "#e3b341" if high_pressure else "#b1bac4"
        self.mem_status_label.setText("   •   ".join(mem_parts))
        self.mem_status_label.setStyleSheet(
            f"QLabel {{ font-size: 11px; color: {mem_color}; background: transparent; border: none; }}"
        )
        self.free_cache_btn.setVisible(self._has_gpu_hardware)

        tip_lines = [
            f"Active compute backend: {active.upper()}",
            f"PyTorch: {hw.get('torch_version', '')}",
            f"CUDA available: {'Yes (' + str(hw.get('cuda_device_name')) + ')' if cuda_ok else 'No'}",
            f"Apple MPS available: {'Yes' if mps_ok else 'No'}",
        ]
        if self._has_gpu_hardware:
            tip_lines.append("Click indicator to toggle GPU acceleration ON / OFF across all widgets.")
        tip_str = "\n".join(tip_lines)
        self.accel_status_btn.setToolTip(tip_str)
        self.mem_status_label.setToolTip(tip_str)
        return hw

    def _sync_all_transform_band_uis(self) -> None:
        """Synchronize FFT, CWT, and STFT frequency-band bounds with the active movie layer's sampling rate."""
        for w_attr in ("fft_gui", "cwt_gui", "stft_gui"):
            w_obj = getattr(self, w_attr, None)
            sync_fn = getattr(w_obj, "sync_band_ui", None)
            if callable(sync_fn):
                sync_fn("layer")

    def open_smart_dialog(self) -> None:
        """Prompt for a microscopy movie or volume and load it using the selected memory strategy."""
        mode = self.load_mode_combo.currentText() if hasattr(self, "load_mode_combo") else "Auto"
        if mode == "3D / SPIM":
            self.open_3d_spim_dialog()
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Movie or Volume",
            "",
            "Movie & Volume Files (*.ome.tif *.ome.tiff *.tif *.tiff *.nd2 *.zarr);;All Files (*)",
        )
        if file_path:
            self.open_smart_movie(file_path, mode=mode)

    def open_smart_movie(self, path: str, mode: Optional[str] = None, **kwargs: Any) -> Any:
        """Route a movie file or SPIM directory to In-Memory, Lazy Stream, 3D SPIM, or Ingest-to-Zarr loader."""
        mode_eff = (mode or (self.load_mode_combo.currentText() if hasattr(self, "load_mode_combo") else "Auto")).strip()
        if mode_eff == "In-Memory":
            return self.load_image(path, **kwargs)
        if mode_eff == "Lazy Stream":
            return self.load_lazy_stream(path, **kwargs)
        if mode_eff == "3D / SPIM":
            return self.load_volumetric_stream(path, **kwargs)
        if mode_eff == "Ingest to Zarr":
            return self.ingest_movie_to_zarr(path, **kwargs)

        # Inspect file header metadata without reading pixel frames to plan safe RAM allocation (30% system RAM cap)
        from cellstream.io import plan_memory_strategy
        from cellstream.metadata import inspect_file_metadata

        meta = inspect_file_metadata(path)
        plan = plan_memory_strategy(meta, z_policy="max", max_ram_fraction=0.30)
        # Route 3D Z-stacks / light-sheet SPIM folders to volumetric loader, multi-hour recordings to lazy streaming
        if meta.format == "spim_dir" or int(meta.sizes.get("Z", 1)) > 1:
            return self.load_volumetric_stream(path, **kwargs)
        if int(meta.sizes.get("T", 1)) >= 1500 or int(plan.output_float32_bytes) >= 500 * 1024 * 1024:
            return self.load_lazy_stream(path, **kwargs)
        return self.load_image(path, **kwargs)

    def ingest_movie_to_zarr(
        self,
        path: str,
        output_dir: Optional[str] = None,
        z_policy: str = "max",
        masks_path: Optional[str] = None,
    ) -> Any:
        """Immediately ingest a movie into a disk-backed CellStream `.zarr` store and open it as a Workspace."""
        from cellstream.stages import run_ingest_stage

        if not output_dir:
            default_dir = os.path.join(os.path.dirname(os.path.abspath(str(path))), "cellstream_zarr")
            chosen = QFileDialog.getExistingDirectory(
                self, "Select Output Folder for Ingested Zarr Store", default_dir
            )
            if not chosen:
                return None
            output_dir = chosen

        # Convert the raw microscopy file into a chunked Zarr group on disk with physical acquisition metadata
        res = run_ingest_stage(
            images_directory=str(path),
            masks_directory=masks_path,
            output=str(output_dir),
            z_policy=str(z_policy),
        )
        stores = res.get("stores") or []
        if not stores:
            raise RuntimeError(f"Ingest produced no Zarr store for: {path}")
        store_path = stores[0]

        # Register the ingested Zarr store in Results History and display its timeseries in Napari
        _, zdata = self.load_result_from_zarr(store_path, show_dialog=False)
        layer = None
        if isinstance(zdata, dict) and ("raw_timeseries" in zdata or "processed" in zdata):
            arr = zdata.get("processed", zdata.get("raw_timeseries"))
            acq = ((zdata.get("_attrs") or {}).get("acquisition")) or {}
            stem = os.path.splitext(os.path.basename(store_path))[0]
            add_kw = {"name": stem, "metadata": {"acquisition": acq, "zarr_store_path": store_path}}
            sc = self._resolve_napari_scale(arr, acq)
            if sc is not None:
                add_kw["scale"] = sc
            layer = self.viewer.add_image(arr, **add_kw)
            self._sync_dt_spin_from_active_layer()
            ws_id = ((zdata.get("_attrs") or {}).get("workspace_id"))
            if ws_id:
                self._layer_to_ws_id[id(layer)] = ws_id
        self.status_label.setText(f"Ingested to Zarr: {os.path.basename(store_path)}")
        return layer

    def _sync_dt_spin_from_active_layer(self, event: Any = None) -> None:
        """Read physical frame interval `dt (s)` and sequential camera channel delays from the active movie layer."""
        if not hasattr(self, "dt_spin"):
            return
        layer = self.viewer.layers.selection.active
        if layer is None:
            return
        acq = (getattr(layer, "metadata", None) or {}).get("acquisition") or {}
        dt_val = acq.get("dt_s")
        if dt_val is None and acq.get("fs_hz"):
            try:
                dt_val = 1.0 / float(acq["fs_hz"])
            except (TypeError, ValueError, ZeroDivisionError):
                dt_val = None
        if dt_val is not None:
            try:
                dt_f = float(dt_val)
            except (TypeError, ValueError):
                return
            if dt_f > 0:
                self.dt_spin.blockSignals(True)
                self.dt_spin.setValue(dt_f)
                self.dt_spin.blockSignals(False)

        # Surface detected filter-wheel / multi-channel camera exposure delays in the dt tooltip
        delays = acq.get("channel_delays_s")
        if delays and any(abs(float(d)) > 1e-6 for d in delays):
            d_str = ", ".join(f"{float(d) * 1000.0:.1f} ms" for d in delays)
            self.dt_spin.setToolTip(
                "Frame interval dt (seconds/frame) for the active movie layer.\n"
                f"Detected sequential camera channel delays: [{d_str}] (auto-compensated in Lock-In)."
            )
        else:
            self.dt_spin.setToolTip(
                "Frame interval dt (seconds/frame) for the active movie layer.\n"
                "Auto-populated from ND2/OME metadata; edit manually to override physical mHz and hours axes."
            )
        self._sync_all_transform_band_uis()

    def _on_dt_spin_edited(self, value: float) -> None:
        """Write user-edited frame interval `dt (s)` back to layer metadata, transform bounds, and pixel plots."""
        dt_f = float(value)
        if dt_f <= 0:
            return
        layer = self.viewer.layers.selection.active or self.last_layer
        if layer is None:
            return
        meta = dict(getattr(layer, "metadata", None) or {})
        acq = dict(meta.get("acquisition") or {})
        acq["dt_s"] = dt_f
        acq["fs_hz"] = 1.0 / dt_f
        meta["acquisition"] = acq
        layer.metadata = meta
        if getattr(layer.data, "is_lazy", False) and hasattr(layer.data, "metadata"):
            try:
                layer.data.metadata.dt_s = dt_f
                layer.data.metadata.fs_hz = 1.0 / dt_f
            except Exception:
                pass
        self._sync_all_transform_band_uis()
        if self.last_layer is layer and self.last_x is not None and self.last_y is not None:
            self.refresh_plots()

    def open_file_dialog(self) -> None:
        """Browse for a standard 2D timelapse file and load it directly into memory."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Image Files (*.tif *.tiff *.png *.jpg *.jpeg *.nd2)")
        if file_path:
            self.load_image(file_path)

    def open_3d_spim_dialog(self) -> None:
        """Browse for a 3D SPIM / Zarr directory or volumetric file and stream it with XY pooling."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select 3D SPIM / Zarr Folder (or Cancel for File)", "")
        if dir_path:
            self.load_volumetric_stream(dir_path)
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 3D/5D Volume File",
            "",
            "Volume Files (*.tif *.tiff *.nd2 *.zarr);;All Files (*)",
        )
        if file_path:
            self.load_volumetric_stream(file_path)

    def open_long_movie_dialog(self) -> None:
        """Browse for a multi-hour recording and attach it as an out-of-core lazy stream."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Stream Long Movie File",
            "",
            "Movie Files (*.ome.tif *.ome.tiff *.tif *.tiff *.nd2 *.zarr);;All Files (*)",
        )
        if file_path:
            self.load_lazy_stream(file_path)

    def load_lazy_stream(self, path: str, z_policy: str = "max") -> Any:
        """Attach a multi-hour timelapse lazily as a bounded-memory napari layer."""
        from cellstream.io import LazyMovieStream

        # Wrap disk file in an LRU-cached virtual array and sample 5 frames to estimate display contrast quickly
        lazy = LazyMovieStream(path, z_policy=z_policy)
        self._lazy_streams.append(lazy)
        acq_dict = lazy.metadata.to_dict()
        acq_dict["source_path"] = os.path.abspath(str(path))
        lo, hi = lazy.sample_contrast_limits(1.0, 99.6, n_samples=5)

        norm_path = os.path.normpath(path)
        stem, _ = os.path.splitext(norm_path)
        if stem.lower().endswith(".ome"):
            stem = stem[:-4]
        layer_name = os.path.basename(stem) or "LongStream"

        layer = self.viewer.add_image(
            lazy,
            name=layer_name,
            colormap="gray",
            contrast_limits=(lo, hi),
            metadata={"acquisition": acq_dict, "is_lazy_stream": True},
        )
        self._sync_dt_spin_from_active_layer()

        # Expand the FFT upper bin ceiling so long recordings can inspect frequencies up to full Nyquist
        if hasattr(self, "fft_gui") and hasattr(self.fft_gui, "max_bin"):
            nyq_bins = max(128, int(lazy.shape[0] // 2 + 1))
            if getattr(self.fft_gui.max_bin, "max", 0) < nyq_bins:
                self.fft_gui.max_bin.max = nyq_bins
            if int(self.fft_gui.max_bin.value) < nyq_bins:
                self.fft_gui.max_bin.value = nyq_bins

        logger.info(
            f"Streaming long movie '{layer_name}' shape={lazy.shape} dtype={lazy.dtype} "
            f"dt_s={acq_dict.get('dt_s')} contrast=({lo:.1f}, {hi:.1f})"
        )
        self._register_workspace(
            source_path=acq_dict["source_path"],
            raw_data=lazy,
            acq_meta=acq_dict,
            layer=layer,
            load_mode="Lazy Stream",
            z_policy=z_policy,
        )
        return layer

    def load_volumetric_stream(
        self,
        path: str,
        auto_crop_tissue: bool = True,
        pool_xy: Optional[int] = None,
        dark_offset_percentile: float = 1.0,
        t_stride: int = 1,
        keep_uint16: bool = True,
    ) -> Any:
        """Stream a 5D (T, Z, C, Y, X) or SPIM folder into memory with bounded chunking, tissue crop & XY pooling."""
        from cellstream.io import open_stream
        from cellstream.zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy

        norm_path = os.path.normpath(path)
        stem, ext = os.path.splitext(norm_path)
        layer_name = os.path.basename(norm_path) if os.path.isdir(norm_path) and not ext else os.path.basename(stem)

        with open_stream(path) as stream:
            meta_raw = stream.metadata
            T_raw = max(1, int(meta_raw.sizes.get("T", 1)))
            Y_raw = max(1, int(meta_raw.sizes.get("Y", 1)))
            X_raw = max(1, int(meta_raw.sizes.get("X", 1)))

            # Sample up to 3 distributed timepoints to estimate camera dark offset and find a tight tissue bounding box
            sample_pos = np.unique(np.linspace(0, T_raw - 1, num=min(3, T_raw)).round().astype(int)).tolist()
            sample_5d = stream.read_frames(sample_pos, z_policy="keep")

            dark_off = estimate_dark_offset(sample_5d, percentile=float(dark_offset_percentile))
            eff_pool = max(1, int(pool_xy)) if pool_xy is not None else (4 if min(Y_raw, X_raw) >= 512 else 1)
            crop_box = (
                find_tissue_bbox_3d(
                    sample_5d,
                    dark_offset=dark_off,
                    margin_xy_px=16,
                    multiple_of=max(1, eff_pool),
                )
                if (auto_crop_tissue and min(Y_raw, X_raw) >= 48)
                else None
            )

            # Read and spatially pool Z-stacks in bounded temporal chunks to stay within available RAM
            t_indices = list(range(0, T_raw, max(1, int(t_stride))))
            mem_plan = stream.plan(downsample_by=1.0 / float(eff_pool), t_stride=t_stride, z_policy="keep")
            step = max(1, min(len(t_indices), max(8, int(mem_plan.chunk_frames))))

            pooled_chunks = []
            for s in range(0, len(t_indices), step):
                chunk_raw = stream.read_frames(t_indices[s : s + step], z_policy="keep")
                pooled = pool_volume_xy(chunk_raw, pool_factor=eff_pool, dark_offset=dark_off, crop_box_yx=crop_box)
                if keep_uint16 and str(meta_raw.dtype) in ("uint16", "uint8", "int16"):
                    pooled_np = np.clip(np.rint(pooled.numpy()), 0, 65535).astype(np.uint16)
                else:
                    pooled_np = pooled.numpy().astype(np.float32)
                pooled_chunks.append(pooled_np)
                del chunk_raw, pooled
            vol = np.concatenate(pooled_chunks, axis=0) if len(pooled_chunks) > 1 else pooled_chunks[0]

        # Update physical voxel spacing and frame interval metadata after XY pooling and temporal striding
        meta_out = meta_raw.transformed(
            downsample_by=1.0 / float(eff_pool),
            t_stride=t_stride,
            z_reduced=False,
            z_policy="keep",
        )
        if vol.ndim == 5:
            meta_out.sizes.update(
                {"T": int(vol.shape[0]), "Z": int(vol.shape[1]), "C": int(vol.shape[2]), "Y": int(vol.shape[3]), "X": int(vol.shape[4])}
            )
        acq_dict = meta_out.to_dict()
        acq_dict["source_path"] = os.path.abspath(str(path))
        layer_meta = {"acquisition": acq_dict}
        add_kw = {"name": layer_name, "metadata": layer_meta, "colormap": "gray"}
        scale = self._resolve_napari_scale(vol, acq_dict)
        if scale is not None:
            add_kw["scale"] = scale
        layer = self.viewer.add_image(vol, **add_kw)
        self._sync_dt_spin_from_active_layer()
        set_viewer_5d_cache(self.viewer, vol, acq_dict, scale=scale)
        # Ensure FFT inspector spans full Nyquist frequency range for long SPIM timelapses
        if vol.ndim >= 4 and hasattr(self, "fft_gui") and hasattr(self.fft_gui, "max_bin"):
            nyq_bins = max(128, int(vol.shape[0] // 2 + 1))
            if getattr(self.fft_gui.max_bin, "max", 0) < nyq_bins:
                self.fft_gui.max_bin.max = nyq_bins
            if int(self.fft_gui.max_bin.value) < nyq_bins:
                self.fft_gui.max_bin.value = nyq_bins
        logger.info(
            f"Loaded volumetric layer '{layer_name}' shape={vol.shape} dtype={vol.dtype} pool_xy={eff_pool} crop={crop_box}"
        )
        self._register_workspace(
            source_path=acq_dict["source_path"],
            raw_data=vol,
            acq_meta=acq_dict,
            layer=layer,
            load_mode="3D / SPIM",
            z_policy="keep",
        )
        return layer

    def _resolve_napari_scale(self, arr: Any, acq_meta: Optional[dict] = None) -> Optional[Tuple[float, ...]]:
        """Return physical (Z, Y, X) scale tuple when volumetric Z spacing is present in metadata."""
        if not isinstance(acq_meta, dict):
            return None
        vox = acq_meta.get("voxel_um") or {}
        sizes = acq_meta.get("sizes") or {}
        vz, vy, vx = vox.get("z"), vox.get("y"), vox.get("x")
        z_size = int(sizes.get("Z", 1) or 1)
        if z_size <= 1 or not (vz and vy and vx):
            return None
        try:
            fz, fy, fx = float(vz), float(vy), float(vx)
        except (TypeError, ValueError):
            return None
        if fz <= 0 or fy <= 0 or fx <= 0:
            return None

        # Match physical micron spacing to 3D (Z,Y,X), 3D RGB (Z,Y,X,3/4), 4D (T,Z,Y,X), or 5D (T,Z,C,Y,X) axes
        if arr.ndim == 3 and arr.shape[0] == z_size:
            return (fz, fy, fx)
        if arr.ndim == 4 and arr.shape[0] == z_size and arr.shape[-1] in (3, 4):
            return (fz, fy, fx)
        if arr.ndim == 4 and arr.shape[1] == z_size:
            return (1.0, fz, fy, fx)
        if arr.ndim == 5 and arr.shape[1] == z_size:
            return (1.0, fz, 1.0, fy, fx)
        return None

    def load_image(self, path: str, z_policy: str = "max") -> Any:
        """Load a microscopy movie into RAM (with automatic spatial downsampling when needed) and open a Workspace."""
        if str(z_policy).lower() == "keep":
            return self.load_volumetric_stream(path)
        logger.info(f"Loading image from: {path}")
        is_dir = os.path.isdir(path)
        norm_path = os.path.normpath(path)
        stem, ext = os.path.splitext(norm_path)
        layer_name = os.path.basename(norm_path) if is_dir and not ext else os.path.basename(stem)
        ext_low = ext.lower()

        if not is_dir and ext_low not in (".nd2", ".tif", ".tiff", ".zarr"):
            logger.error(f"Invalid file type: {ext}")
            return None

        acq_meta = None
        ds_by = None
        try:
            from cellstream.metadata import inspect_file_metadata
            from cellstream.io import load_image as cs_load_image, plan_memory_strategy

            meta = inspect_file_metadata(path)
            if meta.sizes.get("Z", 1) > 1:
                logger.info(
                    f"Volumetric Z-stack detected (Z={meta.sizes['Z']}); applying z_policy='{z_policy}'."
                )

            # Check predicted float32 RAM usage before reading; apply 0.5x or 0.25x XY downsampling if oversized
            plan = plan_memory_strategy(meta, z_policy=z_policy, max_ram_fraction=0.30)
            if plan.recommended_mode != "in_memory_chunked":
                ds_by = 0.5
                plan_ds = plan_memory_strategy(meta, downsample_by=ds_by, z_policy=z_policy, max_ram_fraction=0.45)
                if plan_ds.recommended_mode != "in_memory_chunked":
                    ds_by = 0.25
                logger.warning(
                    f"Large movie ({plan.output_float32_bytes / (1024**3):.2f} GB float32) — "
                    f"auto-downsampling by {ds_by}x during chunked load to protect memory."
                )

            img_t, acq_meta = cs_load_image(
                path,
                downsample_by=ds_by,
                z_policy=z_policy,
                return_metadata=True,
            )
            image = img_t.detach().cpu().numpy()
        except Exception as exc:
            logger.warning(f"Metadata-aware cellstream loader fallback ({exc}); reading directly.")
            if is_dir:
                logger.error(f"Could not read directory dataset {path}: {exc}")
                return None
            if ext_low == ".nd2":
                image = nd2.imread(path)
            else:
                image = tifffile.imread(path)
            if image.ndim == 3:
                image = np.expand_dims(image, axis=1)
                logger.info("Inserting channel dimension...")

        if acq_meta is None:
            acq_meta = {}
        else:
            acq_meta = dict(acq_meta)
        acq_meta["source_path"] = os.path.abspath(str(path))
        layer_meta = {"acquisition": acq_meta}
        add_kw = {"name": layer_name, "metadata": layer_meta}
        scale = self._resolve_napari_scale(image, acq_meta)
        if scale is not None:
            add_kw["scale"] = scale
        layer = self.viewer.add_image(image, **add_kw)
        self._sync_dt_spin_from_active_layer()
        if image.ndim >= 4 and hasattr(self, "fft_gui") and hasattr(self.fft_gui, "max_bin"):
            nyq_bins = max(128, int(image.shape[0] // 2 + 1))
            if getattr(self.fft_gui.max_bin, "max", 0) < nyq_bins:
                self.fft_gui.max_bin.max = nyq_bins
            if int(self.fft_gui.max_bin.value) < nyq_bins:
                self.fft_gui.max_bin.value = nyq_bins
        ws_item, ws_dict = self._register_workspace(
            source_path=acq_meta["source_path"],
            raw_data=image,
            acq_meta=acq_meta,
            layer=layer,
            load_mode="In-Memory",
            z_policy=z_policy,
        )
        # Record any automatic load-time downsampling in the Workspace `ingest` step for reproducible `.toml` export
        if ds_by is not None:
            for st in ws_dict.get("_pipeline_log") or []:
                if isinstance(st, dict) and st.get("type") == "ingest":
                    st.setdefault("params", {})["downsample_by"] = float(ds_by)
                    break
        return layer

    def save_timeseries(self) -> None:
        """Export the active Single-Cell Explorer ROI trace or last Shift+Clicked pixel trace to CSV or `.npy`."""
        # Prefer custom ROI traces pushed from Single-Cell Explorer when active
        if getattr(self, "_last_custom_traces", None) is not None:
            ts_array = np.asarray(self._last_custom_traces, dtype=np.float64)
            if ts_array.ndim == 1:
                ts_array = ts_array[:, None]
            C = int(ts_array.shape[1])
            meta_c = getattr(self, "_last_custom_trace_meta", None) or {}
            stem = str(meta_c.get("save_stem") or "cell_trace")
            default_name = f"{stem}.csv"
            ch_names = meta_c.get("channel_names")
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Timeseries",
                default_name,
                "CSV Files (*.csv);;Numpy Files (*.npy);;All Files (*)",
            )
            if file_path:
                if file_path.endswith(".npy"):
                    np.save(file_path, ts_array)
                else:
                    if isinstance(ch_names, (list, tuple)) and len(ch_names) == C:
                        header = ",".join(str(c) for c in ch_names)
                    else:
                        header = ",".join([f"Channel_{c}" for c in range(C)])
                    np.savetxt(file_path, ts_array, delimiter=",", header=header, comments="")
                logger.info(f"Timeseries saved to: {file_path}")
            return

        if self.last_layer is None or self.last_x is None or self.last_y is None:
            logger.warning("No pixel selected to save.")
            return

        # Extract per-channel intensity trace `(T, C)` from lazy stream, 5D Z-stack, or 3D/4D movie
        data = self.last_layer.data
        if getattr(data, "is_lazy", False):
            pt = data.read_pixel_trace(self.last_x, self.last_y, z=self.last_z)
            C = int(pt.shape[1])
            ts_data = [pt[:, c] for c in range(C)]
            default_name = f"pixel_{self.last_x}_{self.last_y}.csv"
        elif data.ndim == 5:
            T, Z, C, X, Y = data.shape
            z_idx = int(np.clip(self.last_z if self.last_z is not None else self.viewer.dims.current_step[1], 0, Z - 1))
            ts_data = [data[:, z_idx, c, self.last_x, self.last_y].astype(np.float64) for c in range(C)]
            default_name = f"pixel_z{z_idx}_{self.last_x}_{self.last_y}.csv"
        else:
            if data.ndim == 3:
                data = data[:, np.newaxis, ...]
            T, C, X, Y = data.shape
            ts_data = [data[:, c, self.last_x, self.last_y].astype(np.float64) for c in range(C)]
            default_name = f"pixel_{self.last_x}_{self.last_y}.csv"

        ts_array = np.column_stack(ts_data)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Timeseries",
            default_name,
            "CSV Files (*.csv);;Numpy Files (*.npy);;All Files (*)",
        )

        if file_path:
            if file_path.endswith('.npy'):
                np.save(file_path, ts_array)
            else:
                header = ",".join([f"Channel_{c}" for c in range(C)])
                np.savetxt(file_path, ts_array, delimiter=",", header=header, comments="")
            logger.info(f"Timeseries saved to: {file_path}")

    def _show_activity_dock(self) -> Callable[[], None]:
        """Reveal Napari's background progress indicator during worker execution and return a cleanup callback."""
        restore_funcs: List[Callable[[], Any]] = []
        try:
            # Legacy Napari dockActivity layout
            if hasattr(self.viewer.window, '_qt_viewer') and hasattr(self.viewer.window._qt_viewer, 'dockActivity'):
                dock = self.viewer.window._qt_viewer.dockActivity
                if not dock.isVisible():
                    dock.show()
                    dock.raise_()
                    restore_funcs.append(lambda: dock.setVisible(False))
            # Napari QtActivityDialog overlay (0.4.18 – 0.7+)
            elif hasattr(self.viewer.window, '_qt_window') and hasattr(self.viewer.window._qt_window, '_activity_dialog'):
                qwin = self.viewer.window._qt_window
                dialog = qwin._activity_dialog
                status_bar = getattr(qwin, '_status_bar', None)
                was_visible = bool(dialog.isVisible())
                if not was_visible:
                    if status_bar is not None and hasattr(status_bar, '_toggle_activity_dock'):
                        status_bar._toggle_activity_dock(True)
                        restore_funcs.append(lambda: status_bar._toggle_activity_dock(False))
                    else:
                        dialog.show()
                        restore_funcs.append(lambda: dialog.hide())
                if hasattr(dialog, 'move_to_bottom_right'):
                    dialog.move_to_bottom_right()
                dialog.raise_()
        except Exception as e:
            logger.debug(f"Could not show activity dock: {e}")

        def restore() -> None:
            """Restore Napari's activity dialog visibility after the background worker finishes."""
            for f in restore_funcs:
                try:
                    f()
                except Exception:
                    pass

        return restore

    # FFT feature extraction handlers
    def handle_fft_result(self, result: Any) -> None:
        """Start an asynchronous FFT `@thread_worker` or process a synchronous FFT dictionary."""
        if result is None:
            return
        if hasattr(result, 'returned') and hasattr(result, 'start'):
            restore_func = self._show_activity_dock()
            result.returned.connect(self._process_fft_result)
            result.finished.connect(restore_func)
            result.start()
        else:
            self._process_fft_result(result)

    def _process_fft_result(self, result: Any) -> None:
        """Display full-field FFT / Phase Vocoder / Lock-In spatial maps in Napari and log them on the Workspace."""
        if not isinstance(result, dict):
            logger.error("FFT did not return a valid result")
            return

        # Name the result entry according to whether Phase Vocoder or Lock-In demodulation was enabled
        self.fft_count += 1
        attrs = result.get("_attrs", {}) if isinstance(result.get("_attrs"), dict) else {}
        tag = "Vocoder" if attrs.get("vocoder") else ("LockIn" if attrs.get("return_lock_in") else "Result")
        root_name = f"FFT_{tag}_{self.fft_count}"
        n_keys = sum(1 for k in result.keys() if k != "_attrs")
        ws_item, ws_dict = self._resolve_active_workspace()

        # Keep quadrature components (`lock_in_x`, `lock_in_y`, `lock_in_null_sigma`) in the Workspace dict
        # for downstream single-cell aggregation and 2x2 Dual-Phase unmixing without cluttering the layer list
        skip_viewer_keys = {
            "_attrs",
            "lock_in_x",
            "lock_in_y",
            "lock_in_x_smooth",
            "lock_in_y_smooth",
            "lock_in_null_sigma",
            "argmaxes",
            "frequencies",
            "mean_levels",
        }
        fft_acq = attrs.get("acquisition") or {}
        added_layers = []
        for key, data in result.items():
            if key in skip_viewer_keys:
                continue
            if not isinstance(data, (torch.Tensor, np.ndarray)):
                continue
            arr = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
            add_kw = {
                "name": f"FFT_{key}",
                "metadata": {"source": "fft", "feature": key, "acquisition": fft_acq},
            }
            # Apply domain-appropriate colormaps: rainbow `turbo` for mHz frequency, cyclic `twilight` for phase
            if key in ("frequencies_mhz", "freq_mhz"):
                add_kw["colormap"] = "turbo"
            elif key in ("phase", "queried_phase_difference", "lock_in_phase"):
                add_kw["colormap"] = "twilight"
            elif key in ("lock_in", "queried_amplitude"):
                add_kw["colormap"] = "magma"
            added_layers.append(self.viewer.add_image(arr, **add_kw))

        # Record CLI-compatible `fft` stage parameters on the active Workspace Session for `.toml` export
        if ws_item is not None and ws_dict is not None:
            fft_params = {
                "process_full_field": True,
                "save_full_spectra": bool(attrs.get("return_full_spectra", False)),
                "save_cell_table": True,
                "carrier_channel": int(attrs.get("carrier_index", 0) or 0),
                "cutoff_frequency_bin": max(1, int(attrs.get("min_bin", 1) or 1)),
                "max_bin": int(attrs.get("max_bin", 128) or 128),
                "normalize_histogram": bool(attrs.get("normalize_histogram", False)),
                "channel_names": "auto",
            }
            if float(attrs.get("min_freq_mhz", 0.0) or 0.0) > 0.0:
                fft_params["min_freq_mhz"] = float(attrs["min_freq_mhz"])
            if float(attrs.get("max_freq_mhz", 0.0) or 0.0) > 0.0:
                fft_params["max_freq_mhz"] = float(attrs["max_freq_mhz"])
            if attrs.get("detrend_degree") is not None and int(attrs.get("detrend_degree", 0)) > 0:
                fft_params["detrend_degree"] = int(attrs["detrend_degree"])
            if attrs.get("window") and str(attrs["window"]).lower() != "none":
                fft_params["window"] = str(attrs["window"]).lower()
            if attrs.get("vocoder"):
                fft_params["vocoder"] = True
            if attrs.get("return_lock_in"):
                fft_params["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                fft_params["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    fft_params["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                if float(attrs.get("lock_in_smooth_px", 0.0) or 0.0) > 0.0:
                    fft_params["lock_in_smooth_px"] = float(attrs["lock_in_smooth_px"])
                fft_params["spatial_weight"] = "carrier"
            if attrs.get("use_gpu") is not None:
                fft_params["use_gpu"] = bool(attrs["use_gpu"])

            self._attach_step_to_workspace(
                ws_item,
                ws_dict,
                label=root_name,
                summary=f"Dict ({n_keys} keys)",
                step_type="fft",
                step_name=f"fft_{tag.lower()}",
                params=fft_params,
                data_key="fft",
                data_value=result,
                kind="stage",
                overwrite_key=False,
                populate_children=True,
                new_layers=added_layers,
            )
        else:
            root_item = QTreeWidgetItem(self.results_tree)
            root_item.setText(0, root_name)
            root_item.setText(1, f"Dict ({n_keys} keys)")
            self.populate_tree(root_item, result)
            self.results_dict[id(root_item)] = result
            root_item.setExpanded(True)
            self.results_tree.setCurrentItem(root_item)

    # CWT feature extraction handlers
    def propagate_wavelet_params_to_cwt_widget(self) -> None:
        """Push the mother wavelet family, shape parameters, and `nv` voices/octave from Pixel Inspector to CWT GUI."""
        self.cwt_gui.nv.value = self.nv
        wavelet_tuple = self.get_wavelet_tuple()
        wavelet_choice = wavelet_tuple[0]
        wavelet_params = wavelet_tuple[1]
        self.cwt_gui.wavelet_choice.value = wavelet_choice
        self.cwt_gui.wavelet_parameters.value = wavelet_params
        if hasattr(self.cwt_gui, "sync_band_ui"):
            self.cwt_gui.sync_band_ui("wavelet")

    def handle_cwt_result(self, results: Any) -> None:
        """Start an asynchronous CWT `@thread_worker` or process a synchronous CWT dictionary."""
        if results is None:
            return
        if hasattr(results, 'returned') and hasattr(results, 'start'):
            restore_func = self._show_activity_dock()
            results.returned.connect(self._process_cwt_result)
            results.finished.connect(restore_func)
            results.start()
        else:
            self._process_cwt_result(results)

    def _process_cwt_result(self, results: Dict[str, Any]) -> None:
        """Stack per-channel CWT feature maps into time-aligned Napari overlays and log CWT stage provenance."""
        self.cwt_count += 1
        wavelet_name = self.cwt_gui.wavelet_choice.value
        nv_val = self.cwt_gui.nv.value
        root_name = f"CWT_Result_{self.cwt_count} (wavelet={wavelet_name}, nv={nv_val})"
        n_ch = sum(1 for k in results.keys() if k != "_attrs")
        ws_item, ws_dict = self._resolve_active_workspace()

        # Consolidate per-channel tensors across channels while preserving raw quadrature arrays inside `results_dict`
        consolidated: Dict[str, Any] = {}
        for channel_key, ch_data in results.items():
            if channel_key == '_attrs' or not isinstance(ch_data, dict):
                continue
            for key, arr in ch_data.items():
                if key in ("lock_in_x", "lock_in_y"):
                    continue
                if key not in consolidated:
                    consolidated[key] = []
                if isinstance(arr, torch.Tensor):
                    arr = arr.detach().cpu().numpy()
                elif hasattr(arr, "numpy"):
                    arr = arr.numpy()
                consolidated[key].append(arr)

        for key in consolidated:
            consolidated[key] = np.stack(consolidated[key], axis=0)

        attrs = results.get("_attrs", {}) if isinstance(results, dict) else {}
        t_stride = float(attrs.get("temporal_stride", 1) or 1)
        cwt_acq = attrs.get("acquisition")

        # Squeeze single-bank outputs to 4D `(T, C, Y, X)` and scale axis 0 by `temporal_stride` to align with raw frames
        added_layers = []
        for feature, array in consolidated.items():
            stacked = array.swapaxes(0, 1)  # (T_out, C, banks, Y, X)
            if stacked.ndim == 5 and stacked.shape[2] == 1:
                stacked = stacked[:, :, 0, :, :]
                scale_arg = [t_stride, 1.0, 1.0, 1.0]
            else:
                scale_arg = [t_stride, 1.0, 1.0, 1.0, 1.0]
            add_cwt_kw = {
                "name": f"{feature}",
                "scale": scale_arg,
                "metadata": {"source": "cwt", "feature": feature, "acquisition": cwt_acq},
            }
            if feature in ("phase", "lock_in_phase", "phase_difference"):
                add_cwt_kw["colormap"] = "twilight"
            added_layers.append(self.viewer.add_image(stacked, **add_cwt_kw))

        # Record CLI-compatible `cwt` stage parameters on the active Workspace Session
        if ws_item is not None and ws_dict is not None:
            w_choice = str(attrs.get("wavelet_choice", wavelet_name))
            w_params = attrs.get("wavelet_parameters")
            w_str = f"('{w_choice}', {repr(w_params)})" if w_params is not None else w_choice
            cwt_params = {
                "process_full_field": True,
                "save_cell_table": True,
                "carrier_channel": int(attrs.get("carrier_channel", 0) or 0),
                "min_scale": int(attrs.get("min_scale", 80) or 80),
                "max_scale": int(attrs.get("max_scale", 180) or 180),
                "num_filter_banks": int(attrs.get("num_filter_banks", 1) or 1),
                "freq_unit": str(attrs.get("freq_unit", "hz")),
                "normalize_histogram": bool(attrs.get("normalize_histogram", True)),
                "mean_center": bool(attrs.get("mean_center", False)),
                "wavelet": w_str,
                "nv": int(attrs.get("nv", nv_val) or nv_val),
            }
            if bool(attrs.get("use_mhz_band", False)):
                cwt_params["min_freq_mhz"] = float(attrs.get("min_freq_mhz", 12.0))
                cwt_params["max_freq_mhz"] = float(attrs.get("max_freq_mhz", 65.0))
            if int(attrs.get("temporal_stride", 1) or 1) > 1:
                cwt_params["temporal_stride"] = int(attrs["temporal_stride"])
            if int(attrs.get("detrend_window", 0) or 0) >= 3:
                cwt_params["detrend_window"] = int(attrs["detrend_window"])
            if int(attrs.get("split_at_frame", 0) or 0) > 0:
                cwt_params["split_at"] = int(attrs["split_at_frame"])
            if bool(attrs.get("return_lock_in", False)):
                cwt_params["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                cwt_params["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    cwt_params["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                if attrs.get("lock_in_smooth_frames") is not None:
                    cwt_params["lock_in_smooth_frames"] = int(attrs["lock_in_smooth_frames"])
                if float(attrs.get("lock_in_smooth_px", 0.0) or 0.0) > 0.0:
                    cwt_params["lock_in_smooth_px"] = float(attrs["lock_in_smooth_px"])
            self._attach_step_to_workspace(
                ws_item,
                ws_dict,
                label=root_name,
                summary=f"Dict ({n_ch} channels)",
                step_type="cwt",
                step_name="cwt_features",
                params=cwt_params,
                data_key="cwt",
                data_value=results,
                kind="stage",
                overwrite_key=False,
                populate_children=True,
                new_layers=added_layers,
            )
        else:
            root_item = QTreeWidgetItem(self.results_tree)
            root_item.setText(0, root_name)
            root_item.setText(1, f"Dict ({n_ch} channels)")
            self.populate_tree(root_item, results)
            self.results_dict[id(root_item)] = results
            root_item.setExpanded(True)
            self.results_tree.setCurrentItem(root_item)

    # STFT feature extraction handlers
    def handle_stft_result(self, results: Any) -> None:
        """Start an asynchronous STFT `@thread_worker` or process a synchronous STFT dictionary."""
        if results is None:
            return
        if hasattr(results, "returned") and hasattr(results, "start"):
            restore_func = self._show_activity_dock()
            results.returned.connect(self._process_stft_result)
            results.finished.connect(restore_func)
            results.start()
        else:
            self._process_stft_result(results)

    def _process_stft_result(self, results: Dict[str, Any]) -> None:
        """Stack sliding-window STFT feature maps with `hop_length` temporal scaling and log STFT provenance."""
        self.stft_count += 1
        attrs = results.get("_attrs", {}) if isinstance(results, dict) else {}
        n_fft_val = attrs.get("n_fft", self.stft_gui.n_fft.value)
        hop_val = int(attrs.get("hop_length", self.stft_gui.hop_length.value))
        root_name = f"STFT_Result_{self.stft_count} (n_fft={n_fft_val}, hop={hop_val})"
        n_ch = sum(1 for k in results.keys() if k != "_attrs")
        ws_item, ws_dict = self._resolve_active_workspace()

        consolidated: Dict[str, List[np.ndarray]] = {}
        for channel_key, ch_data in results.items():
            if channel_key == "_attrs" or not isinstance(ch_data, dict):
                continue
            for key, arr in ch_data.items():
                if key in ("lock_in_x", "lock_in_y"):
                    continue
                if key not in consolidated:
                    consolidated[key] = []
                if isinstance(arr, torch.Tensor):
                    arr = arr.detach().cpu().numpy()
                elif hasattr(arr, "numpy"):
                    arr = arr.numpy()
                consolidated[key].append(arr)

        # Scale axis 0 by `hop_length` so each STFT window aligns temporally with the raw movie timeline
        stft_acq = attrs.get("acquisition")
        added_layers = []
        for feature, chunks in consolidated.items():
            stacked = np.stack(chunks, axis=0).swapaxes(0, 1)  # (T_out, C, banks, Y, X)
            if stacked.ndim == 5 and stacked.shape[2] == 1:
                stacked = stacked[:, :, 0, :, :]
                scale_arg = [float(hop_val), 1.0, 1.0, 1.0]
            elif stacked.ndim == 5:
                scale_arg = [float(hop_val), 1.0, 1.0, 1.0, 1.0]
            else:
                scale_arg = [float(hop_val), 1.0, 1.0]
            add_kw = {
                "name": f"stft_{feature}",
                "scale": scale_arg,
                "metadata": {"source": "stft", "feature": feature, "acquisition": stft_acq},
            }
            if feature == "freq":
                add_kw["colormap"] = "turbo"
            elif feature in ("phase", "lock_in_phase", "phase_difference"):
                add_kw["colormap"] = "twilight"
            added_layers.append(self.viewer.add_image(stacked, **add_kw))

        if ws_item is not None and ws_dict is not None:
            stft_params = {
                "n_fft": int(n_fft_val),
                "hop_length": int(hop_val),
                "detrend_window": int(attrs.get("detrend_window", 15) or 0),
                "min_freq_mhz": float(attrs.get("min_freq_mhz", 8.0)),
                "max_freq_mhz": float(attrs.get("max_freq_mhz", 65.0)),
                "normalize_histogram": bool(attrs.get("normalize_histogram", False)),
                "mean_center": bool(attrs.get("mean_center", True)),
                "carrier_channel": int(attrs.get("carrier_channel", 0) or 0),
            }
            if bool(attrs.get("return_lock_in", False)):
                stft_params["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                stft_params["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    stft_params["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                if attrs.get("lock_in_smooth_frames") is not None:
                    stft_params["lock_in_smooth_frames"] = int(attrs["lock_in_smooth_frames"])
                if float(attrs.get("lock_in_smooth_px", 0.0) or 0.0) > 0.0:
                    stft_params["lock_in_smooth_px"] = float(attrs["lock_in_smooth_px"])
            self._attach_step_to_workspace(
                ws_item,
                ws_dict,
                label=root_name,
                summary=f"Dict ({n_ch} channels)",
                step_type="stft",
                step_name="stft_features",
                params=stft_params,
                data_key="stft",
                data_value=results,
                kind="stage",
                overwrite_key=False,
                populate_children=True,
                new_layers=added_layers,
            )
        else:
            root_item = QTreeWidgetItem(self.results_tree)
            root_item.setText(0, root_name)
            root_item.setText(1, f"Dict ({n_ch} channels)")
            self.populate_tree(root_item, results)
            self.results_dict[id(root_item)] = results
            root_item.setExpanded(True)
            self.results_tree.setCurrentItem(root_item)

    # Unified workflow toolbox result handler
    def handle_image_tool_result(
        self,
        result: Any,
        tool_name: str,
        parent_item: Optional[QTreeWidgetItem] = None,
    ) -> None:
        """Route preprocessing, FM segmentation, single-cell extraction, unmixing, and 3D tool outputs to Napari and Workspace."""
        if result is None:
            return
        import pandas as pd

        # Group multi-item list or tuple outputs under a single collapsible Results History parent node
        if isinstance(result, (list, tuple)):
            item_parent = parent_item if parent_item is not None else self.results_tree.invisibleRootItem()
            group_item = QTreeWidgetItem([tool_name, f"Group ({len(result)} items)"])
            item_parent.addChild(group_item)
            # Store indexed child payloads so the group can be written directly as a Zarr subgroup
            self.results_dict[id(group_item)] = {str(i): res.get('data') for i, res in enumerate(result) if isinstance(res, dict) and 'data' in res}

            for res in result:
                self.handle_image_tool_result(res, tool_name, parent_item=group_item)

            group_item.setExpanded(True)
            self.results_tree.setCurrentItem(group_item)
            return

        # Render spatial wave-propagation / phase-gradient vector fields as a Napari Vectors overlay
        if isinstance(result, dict) and result.get('action') == 'add_vectors':
            napari_vectors = result['data']
            name = result.get('name', tool_name)

            kwargs = {
                'edge_width': 1.5,
                'length': 1,
                'name': name,
                'edge_color': result.get('edge_color', 'cyan')
            }

            if 'features' in result:
                kwargs['features'] = result['features']
            if 'edge_colormap' in result:
                kwargs['edge_colormap'] = result['edge_colormap']
            if 'scale' in result:
                kwargs['scale'] = result['scale']
            if 'translate' in result:
                kwargs['translate'] = result['translate']

            self.viewer.add_vectors(napari_vectors, **kwargs)

            item_parent = parent_item if parent_item is not None else self.results_tree.invisibleRootItem()
            child_item = QTreeWidgetItem([name, f"Vectors {napari_vectors.shape}"])
            item_parent.addChild(child_item)
            self.results_dict[id(child_item)] = napari_vectors
            return

        # Display preprocessed movies (downsampled, lag-aligned, registered, filtered) or derived image maps
        if isinstance(result, dict) and result.get('action') == 'add_image':
            image_data = result['data']
            name = result.get('name', tool_name)

            kwargs = {'name': name}
            if 'colormap' in result:
                kwargs['colormap'] = result['colormap']
            if 'scale' in result:
                kwargs['scale'] = result['scale']
            if 'translate' in result:
                kwargs['translate'] = result['translate']
            if 'rgb' in result:
                kwargs['rgb'] = result['rgb']
            if 'contrast_limits' in result:
                kwargs['contrast_limits'] = result['contrast_limits']
            if 'metadata' in result:
                kwargs['metadata'] = result['metadata']

            new_img_lyr = self.viewer.add_image(image_data, **kwargs)

            # Attach pipeline stages (updating `processed` movie) or visual notes onto the active Workspace
            ws_item, ws_dict = (None, None) if parent_item is not None else self._resolve_active_workspace()
            pstep = result.get("pipeline_step") if isinstance(result.get("pipeline_step"), dict) else None
            if ws_item is not None and ws_dict is not None:
                if pstep is not None:
                    self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=name,
                        summary=f"Array {image_data.shape}",
                        step_type=str(pstep.get("type", "preprocess")),
                        step_name=str(pstep.get("name", tool_name)),
                        params=pstep.get("params") or {},
                        data_key=str(pstep.get("data_key", "processed")),
                        data_value=image_data,
                        kind=str(pstep.get("kind", "stage")),
                        overwrite_key=bool(pstep.get("overwrite_key", True)),
                        populate_children=False,
                        new_layers=[new_img_lyr],
                    )
                else:
                    self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=name,
                        summary=f"Array {image_data.shape}",
                        step_type="gui_viz",
                        step_name=str(tool_name),
                        params={"layer": name},
                        data_key=str(name).replace(" ", "_"),
                        data_value=image_data,
                        kind="note",
                        overwrite_key=False,
                        populate_children=False,
                        new_layers=[new_img_lyr],
                    )
            else:
                item_parent = parent_item if parent_item is not None else self.results_tree.invisibleRootItem()
                child_item = QTreeWidgetItem([name, f"Array {image_data.shape}"])
                item_parent.addChild(child_item)
                self.results_dict[id(child_item)] = image_data
            if hasattr(self, "fft_gui") and hasattr(self.fft_gui, "max_bin") and getattr(image_data, "ndim", 0) >= 3:
                nyq_bins = max(128, int(image_data.shape[0] // 2 + 1))
                if getattr(self.fft_gui.max_bin, "max", 0) < nyq_bins:
                    self.fft_gui.max_bin.max = nyq_bins
                if int(self.fft_gui.max_bin.value) < nyq_bins:
                    self.fft_gui.max_bin.value = nyq_bins
            return

        # Display 3D volumetric drift-corrected 5D stack and log per-frame `(dz, dy, dx)` shift telemetry
        if isinstance(result, dict) and result.get('action') == 'add_reg3d_result':
            reg_vol = result['data']
            name = result.get('name', 'Registered_3D')
            acq_meta = result.get('acq_meta', {})
            add_kw = {
                'name': name,
                'colormap': 'gray',
                'metadata': {'acquisition': acq_meta, 'source': 'register_3d'},
            }
            if result.get('scale') is not None:
                add_kw['scale'] = result['scale']
            if result.get('contrast_limits') is not None:
                add_kw['contrast_limits'] = result['contrast_limits']
            new_reg3d_lyr = self.viewer.add_image(reg_vol, **add_kw)
            set_viewer_5d_cache(self.viewer, reg_vol, acq_meta, scale=result.get("scale"))

            self.reg3d_count += 1
            shifts_df = result.get('shifts_df')
            ws_item, ws_dict = self._resolve_active_workspace()
            reg_lbl = f"Reg3D_Shifts_{self.reg3d_count} ({name})"
            if ws_item is not None and ws_dict is not None:
                ws_dict["processed"] = reg_vol
                self._attach_step_to_workspace(
                    ws_item,
                    ws_dict,
                    label=reg_lbl,
                    summary=f"DataFrame {shifts_df.shape}",
                    step_type="register_3d",
                    step_name="register_3d",
                    params={},
                    data_key="reg3d_shifts",
                    data_value=shifts_df,
                    kind="stage",
                    overwrite_key=False,
                    populate_children=False,
                    new_layers=[new_reg3d_lyr],
                )
            else:
                root = self.results_tree.invisibleRootItem()
                reg_item = QTreeWidgetItem([reg_lbl, f"DataFrame {shifts_df.shape}"])
                root.addChild(reg_item)
                self.results_dict[id(reg_item)] = shifts_df
                reg_item.setExpanded(True)
                self.results_tree.setCurrentItem(reg_item)
            return

        # Attach external cell segmentation masks (Cellpose / TIFF / NPY) onto the active Workspace and ingest provenance
        if isinstance(result, dict) and result.get('action') == 'attach_workspace_masks':
            masks_arr = np.asarray(result["masks"], dtype=np.int32)
            mask_path = result.get("mask_path")
            layer_name = str(result.get("layer_name") or "Attached_Masks")
            n_cells = int(result.get("n_cells") or 0)

            ws_item, ws_dict = self._resolve_active_workspace()
            if ws_item is None or ws_dict is None:
                # Fall back to most recently opened Workspace in Results History
                for i in range(self.results_tree.topLevelItemCount() - 1, -1, -1):
                    cand_item = self.results_tree.topLevelItem(i)
                    cand_dict = self.results_dict.get(id(cand_item))
                    if is_workspace_dict(cand_dict):
                        ws_item, ws_dict = cand_item, cand_dict
                        break

            if ws_item is None or ws_dict is None:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.warning(
                    self,
                    "No Active Workspace",
                    "Open a movie with `Open Movie` first to create a Workspace, then attach masks to it.",
                )
                return

            ws_id = (ws_dict.get("_attrs") or {}).get("workspace_id", "")
            ws_acq = (ws_dict.get("_attrs") or {}).get("acquisition") or {}
            if result.get("add_to_viewer", False):
                lbl_meta = {"acquisition": ws_acq}
                if mask_path:
                    lbl_meta["source_path"] = str(mask_path)
                add_kw = {"name": layer_name, "metadata": lbl_meta}
                scale = self._resolve_napari_scale(masks_arr, ws_acq)
                if scale is not None:
                    add_kw["scale"] = scale
                lbl_lyr = self.viewer.add_labels(masks_arr, **add_kw)
                if ws_id:
                    self._layer_to_ws_id[id(lbl_lyr)] = ws_id

            mask_child = self._upsert_workspace_masks_tree_item(
                ws_item,
                ws_dict,
                masks_arr,
                mask_path=mask_path,
                layer_name=layer_name,
            )
            self._refresh_labels_layer_choices()
            self.results_tree.setCurrentItem(mask_child)
            src_info = f" ({os.path.basename(str(mask_path))})" if mask_path else ""
            self.status_label.setText(f"Attached {n_cells} masks{src_info} -> {ws_item.text(0)}")
            logger.info(f"Attached {n_cells} masks to {ws_item.text(0)} (path={mask_path}).")
            return

        # Store single-cell Spatial Lock-In and 2x2 Dual-Phase Unmixed tables and optionally launch Cell Explorer
        if isinstance(result, dict) and result.get('action') == 'add_single_cell_table':
            df = result['dataframe']
            tname = str(result.get('name') or tool_name)
            ws_item, ws_dict = self._resolve_active_workspace()
            extra_lyrs = []
            for lspec in result.get('viewer_layers') or []:
                l_kw = {"name": lspec["name"]}
                for opt in ("scale", "translate", "colormap", "contrast_limits", "opacity", "rgb", "metadata"):
                    if opt in lspec and lspec[opt] is not None:
                        l_kw[opt] = lspec[opt]
                extra_lyrs.append(self.viewer.add_image(lspec["data"], **l_kw))

            if ws_item is not None and ws_dict is not None:
                # Attach the segmentation mask array and optional disk path onto the Workspace `ingest` step
                if result.get("labels_data") is not None:
                    self._upsert_workspace_masks_tree_item(
                        ws_item,
                        ws_dict,
                        result["labels_data"],
                        mask_path=result.get("labels_source_path"),
                        layer_name=result.get("labels_layer_name"),
                    )
                # Sync the chosen spatial weighting scheme back onto the upstream `fft` or `cwt` stage log
                sw_val = result.get("spatial_weight")
                if sw_val:
                    for st in reversed(ws_dict.get("_pipeline_log") or []):
                        if isinstance(st, dict) and st.get("type") in ("fft", "cwt"):
                            st.setdefault("params", {})["spatial_weight"] = str(sw_val)
                            st["params"]["save_cell_table"] = True
                            break
                dp_step = result.get("dual_phase_step")
                tbl_key = "fft_cells" if "fft" in tname.lower() else ("cwt_cells" if "cwt" in tname.lower() else "cells")
                ws_dict.setdefault("tables", {})[tbl_key] = df
                if isinstance(dp_step, dict):
                    self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=tname,
                        summary=f"DataFrame {df.shape}",
                        step_type=str(dp_step.get("type", "dual_phase_unmix")),
                        step_name=str(dp_step.get("name", "unmix_dual_phase")),
                        params=dp_step.get("params") or {},
                        data_key=tbl_key,
                        data_value=df,
                        kind="stage",
                        overwrite_key=False,
                        populate_children=False,
                        new_layers=extra_lyrs,
                    )
                else:
                    # Standard single-cell table produced directly by `fft` or `cwt` (`save_cell_table = true`)
                    child_tbl = QTreeWidgetItem(ws_item)
                    child_tbl.setText(0, tname)
                    child_tbl.setText(1, f"DataFrame {df.shape}")
                    self.results_dict[id(child_tbl)] = df
                    self._item_step_meta[id(child_tbl)] = {
                        "ws_id": ws_dict["_attrs"]["workspace_id"],
                        "step_id": "",
                        "data_key": tbl_key,
                    }
                    self._refresh_workspace_summary(ws_item)
                    ws_item.setExpanded(True)
                    self.results_tree.setCurrentItem(child_tbl)
            else:
                root = self.results_tree.invisibleRootItem()
                tbl_item = QTreeWidgetItem([tname, f"DataFrame {df.shape}"])
                root.addChild(tbl_item)
                self.results_dict[id(tbl_item)] = df
                tbl_item.setExpanded(True)
                self.results_tree.setCurrentItem(tbl_item)

            n_cells = int(df["cell_id"].nunique()) if ("cell_id" in df.columns and len(df) > 0) else len(df)
            self.status_label.setText(
                f"Extracted {n_cells} cells ({len(df)} rows × {df.shape[1]} cols) -> {tname}"
            )
            if bool(result.get("open_in_cell_explorer", False)) and len(df) > 0:
                ce = self.open_cell_explorer(
                    df=df,
                    root_data=ws_dict if ws_dict is not None else None,
                    root_name=ws_item.text(0) if ws_item is not None else tname,
                    table_key=tname,
                )
                lbl_pref = result.get("labels_layer_name")
                if lbl_pref and ce is not None:
                    idx_m = ce.masks_layer_combo.findText(str(lbl_pref))
                    if idx_m >= 0:
                        ce.masks_layer_combo.setCurrentIndex(idx_m)
            return

        # Display FM iso-frequency domain auto-segmentation (2D static, windowed timeseries, or LAP-tracked domains)
        if isinstance(result, dict) and result.get('action') == 'add_fm_segment_result':
            self.fm_seg_count += 1
            rdict = result['result_dict']
            info = result.get('info') or {}
            is_ts = bool(result.get('time_resolved', False))
            is_trk = bool(result.get('tracked', False))
            n_obj = int(info.get('n_objects', int(np.max(result['masks'])))) if result.get('masks') is not None else 0
            if is_ts and is_trk:
                root_name = f"FM_Tracked_Timeseries_{self.fm_seg_count} ({n_obj} tracks, {info.get('n_windows', '?')} win)"
            elif is_ts:
                root_name = f"FM_Timeseries_Masks_{self.fm_seg_count} ({info.get('n_windows', '?')} win)"
            else:
                root_name = f"FM_Auto_Segment_{self.fm_seg_count} ({n_obj} cells)"
            ws_item, ws_dict = self._resolve_active_workspace()

            base_meta = {
                'acquisition': result.get('acq_meta') or {},
                'source': 'fm_auto_segment_timeseries' if is_ts else 'fm_auto_segment_2d',
                'fm_info': info,
            }
            lyr_kw = {'metadata': dict(base_meta)}
            if result.get('scale') is not None:
                lyr_kw['scale'] = result['scale']
            if result.get('translate') is not None:
                lyr_kw['translate'] = result['translate']

            # Add false-color frequency-barcode RGB composite, integer cell/domain masks, and optional LAP tracks
            added_fm_lyrs = []
            if result.get('fm_rgb') is not None:
                rgb_kw = {'metadata': dict(base_meta)}
                if is_ts and not result.get('rgb_is_timeseries', False):
                    if result.get('scale_2d') is not None:
                        rgb_kw['scale'] = result['scale_2d']
                    if result.get('translate_2d') is not None:
                        rgb_kw['translate'] = result['translate_2d']
                else:
                    if result.get('scale') is not None:
                        rgb_kw['scale'] = result['scale']
                    if result.get('translate') is not None:
                        rgb_kw['translate'] = result['translate']
                rgb_name = f"FM_Timeseries_RGB_{self.fm_seg_count}" if is_ts else f"FM_Barcode_RGB_{self.fm_seg_count}"
                added_fm_lyrs.append(
                    self.viewer.add_image(
                        result['fm_rgb'],
                        name=rgb_name,
                        rgb=True,
                        **rgb_kw,
                    )
                )
            if result.get('masks') is not None:
                mask_name = (
                    f"FM_Tracked_Masks_{self.fm_seg_count}"
                    if (is_ts and is_trk)
                    else (f"FM_Timeseries_Masks_{self.fm_seg_count}" if is_ts else f"FM_Auto_Masks_{self.fm_seg_count}")
                )
                added_fm_lyrs.append(
                    self.viewer.add_labels(
                        result['masks'],
                        name=mask_name,
                        **lyr_kw,
                    )
                )
            if is_ts and is_trk and result.get('tracks_napari') is not None and len(result['tracks_napari']) > 0:
                try:
                    trk_kw = {'metadata': dict(base_meta), 'name': f"FM_Tracks_{self.fm_seg_count}"}
                    if result.get('scale') is not None:
                        trk_kw['scale'] = result['scale']
                    if result.get('translate') is not None:
                        trk_kw['translate'] = result['translate']
                    self.viewer.add_tracks(result['tracks_napari'], **trk_kw)
                except Exception as exc:
                    logger.debug(f"Skipping optional napari Tracks overlay: {exc}")

            if ws_item is not None and ws_dict is not None:
                fm_attrs = rdict.get("_attrs") if isinstance(rdict.get("_attrs"), dict) else {}
                if result.get("masks") is not None:
                    ws_dict["masks"] = result["masks"]
                seg_params = {
                    "segment_method": "isofreq",
                    "carrier_channel": int(fm_attrs.get("carrier_channel", 0) or 0),
                    "z_thresh": fm_attrs.get("z_thresh", "auto"),
                    "freq_cliff_mhz": fm_attrs.get("freq_cliff_mhz", "auto"),
                    "min_area_px": fm_attrs.get("min_area_px", "auto"),
                    "fill_holes": bool(fm_attrs.get("fill_holes", True)),
                    "save_masks_tif": True,
                }
                if float(fm_attrs.get("min_object_radius_px", 0.0) or 0.0) > 0:
                    seg_params["min_object_radius_px"] = float(fm_attrs["min_object_radius_px"])
                self._attach_step_to_workspace(
                    ws_item,
                    ws_dict,
                    label=root_name,
                    summary=f"Dict ({sum(1 for k in rdict if k != '_attrs')} items)",
                    step_type="track_4d" if (is_ts and is_trk) else "segment_domains",
                    step_name="fm_track_timeseries" if (is_ts and is_trk) else "fm_auto_segment",
                    params=seg_params,
                    data_key="masks" if (not is_ts) else "fm_timeseries",
                    data_value=rdict,
                    kind="stage",
                    overwrite_key=False,
                    populate_children=True,
                    new_layers=added_fm_lyrs,
                )
            else:
                root_item = QTreeWidgetItem(self.results_tree)
                root_item.setText(0, root_name)
                root_item.setText(1, f"Dict ({sum(1 for k in rdict if k != '_attrs')} items)")
                self.populate_tree(root_item, rdict)
                self.results_dict[id(root_item)] = rdict
                root_item.setExpanded(True)
                self.results_tree.setCurrentItem(root_item)

            if is_ts and is_trk:
                self.status_label.setText(
                    f"FM Timeseries + LAP: {n_obj} tracks across {info.get('n_windows', '?')} windows ({info.get('n_frames', '?')} frames)"
                )
            elif is_ts:
                self.status_label.setText(
                    f"FM Timeseries Masks: {info.get('n_windows', '?')} windows ({info.get('n_frames', '?')} frames, untracked)"
                )
            else:
                self.status_label.setText(
                    f"FM Auto-Segment: {n_obj} cells (z>={info.get('z_thresh', 'auto')}, cliff={info.get('freq_cliff_mhz', 'auto')} mHz)"
                )
            return

        # Display 3D Volumetric Phase Vocoder Z-stack frequency, SNR Z-score, and 3D domain volumes
        if isinstance(result, dict) and result.get('action') == 'add_vocoder3d_result':
            vdict = result['vocoder_dict']
            self.vocoder3d_count += 1
            root_name = f"Vocoder_3D_Result_{self.vocoder3d_count}"
            ws_item, ws_dict = self._resolve_active_workspace()
            if ws_item is not None and ws_dict is not None:
                v_attrs = vdict.get("_attrs") if isinstance(vdict.get("_attrs"), dict) else {}
                self._attach_step_to_workspace(
                    ws_item,
                    ws_dict,
                    label=root_name,
                    summary=f"Dict ({len(vdict)} keys)",
                    step_type="vocoder",
                    step_name="vocoder_3d",
                    params={
                        "min_freq_mhz": float(result.get("min_freq_mhz", 15.0)),
                        "max_freq_mhz": float(result.get("max_freq_mhz", 52.0)),
                        "z_thresh": float(result.get("z_thresh", 4.5)),
                        "carrier_channel": int(v_attrs.get("carrier_channel", 0) or 0),
                    },
                    data_key="vocoder",
                    data_value=vdict,
                    kind="stage",
                    overwrite_key=False,
                    populate_children=True,
                )
            else:
                root_item = QTreeWidgetItem(self.results_tree)
                root_item.setText(0, root_name)
                root_item.setText(1, f"Dict ({len(vdict)} keys)")
                self.populate_tree(root_item, vdict)
                self.results_dict[id(root_item)] = vdict
                root_item.setExpanded(True)
                self.results_tree.setCurrentItem(root_item)

            vox = result.get('voxel_um', (2.5, 0.8, 0.8))
            scale_3d = tuple(float(v) for v in vox)
            fmin = float(result.get('min_freq_mhz', 15.0))
            fmax = float(result.get('max_freq_mhz', 52.0))
            z_thr = float(result.get('z_thresh', 4.5))
            acq_meta = result.get('acq_meta', {})
            base_meta = {
                'acquisition': acq_meta,
                'voxel_um': list(scale_3d),
                'min_freq_mhz': fmin,
                'max_freq_mhz': fmax,
                'z_thresh': z_thr,
                'carrier_channel': int(vdict.get('_attrs', {}).get('carrier_channel', 1)),
            }
            set_viewer_vocoder3d_cache(
                self.viewer,
                result.get("freq_zyx"),
                result.get("z_score_zyx"),
                result.get("structural_zyx"),
                result.get("masks_3d"),
                base_meta,
            )

            if result.get('structural_zyx') is not None:
                self.viewer.add_image(
                    result['structural_zyx'],
                    name='3D_structural',
                    colormap='gray',
                    scale=scale_3d,
                    visible=False,
                    metadata=dict(base_meta),
                )
            if result.get('z_score_zyx') is not None:
                self.viewer.add_image(
                    result['z_score_zyx'],
                    name='3D_z_score',
                    colormap='magma',
                    scale=scale_3d,
                    visible=False,
                    metadata=dict(base_meta),
                )
            if result.get('freq_zyx') is not None:
                self.viewer.add_image(
                    result['freq_zyx'],
                    name='3D_freq_mhz',
                    colormap='turbo',
                    contrast_limits=(fmin, fmax),
                    scale=scale_3d,
                    visible=False,
                    metadata=dict(base_meta),
                )
            if result.get('masks_3d') is not None:
                self.viewer.add_labels(
                    result['masks_3d'],
                    name='3D_domains',
                    scale=scale_3d,
                    visible=False,
                    metadata=dict(base_meta),
                )
            if result.get('fm_slices_rgb') is not None:
                self.viewer.add_image(
                    result['fm_slices_rgb'],
                    name='3D_FM_slices',
                    rgb=True,
                    scale=scale_3d,
                    visible=True,
                    metadata=dict(base_meta),
                )
            return

        # Compute and render a binned 2D pixel stoichiometry landscape from the selected Pixel Profile table
        if isinstance(result, dict) and result.get('action') == 'generate_landscape':
            current_item = self.results_tree.currentItem()
            if current_item is None:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.warning(self, "No Selection", "Please select a Pixel Profile DataFrame in the Results tree first.")
                return

            df = self.results_dict.get(id(current_item))
            if not isinstance(df, pd.DataFrame):
                _, _, _, resolved_val = self._resolve_tree_item_value(current_item)
                if isinstance(resolved_val, pd.DataFrame):
                    df = resolved_val
            if not isinstance(df, pd.DataFrame):
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Invalid Selection", "Selected item is not a DataFrame.")
                return

            plot_config = result

            # Compute binned 2D stoichiometry statistics and render the landscape figure
            from cellstream.pixels.utils import compute_2d_landscape, plot_2d_landscape
            import matplotlib.pyplot as plt
            try:
                x_col = plot_config['x_col']
                y_col = plot_config['y_col']
                z_col = plot_config['z_col']
                missing = [c for c in (x_col, y_col, z_col) if c not in df.columns]
                if missing:
                    from qtpy.QtWidgets import QMessageBox
                    sync_landscape_columns_from_df(df)
                    QMessageBox.warning(
                        self,
                        "Column Not Found",
                        f"Selected DataFrame does not contain column(s): {', '.join(missing)}.\n"
                        f"Dropdowns have been refreshed from this table's columns; choose X/Y/Z and run again.",
                    )
                    return

                stats = compute_2d_landscape(
                    df,
                    x_col=x_col,
                    y_col=y_col,
                    z_col=z_col,
                    bins=plot_config.get('bins', 100),
                    min_count=plot_config.get('min_count', 10),
                    percentiles=plot_config.get('percentiles', (1.0, 99.0))
                )

                # Store computed landscape bin statistics in Results History for `.pbz2` archival
                root = self.results_tree.invisibleRootItem()
                stats_item = QTreeWidgetItem([f"Landscape Stats ({z_col})", f"Dict (shape: {stats['mean'].shape})"])
                root.addChild(stats_item)
                self.results_dict[id(stats_item)] = stats
                stats_item.setExpanded(True)
                self.results_tree.setCurrentItem(stats_item)

                plot_2d_landscape(
                    stats,
                    title=f"Landscape: {z_col} over {x_col} vs {y_col}",
                    x_label=x_col,
                    y_label=y_col,
                    colorbar_label=z_col,
                    cmap=plot_config.get('cmap', 'viridis')
                )
                plt.show()
            except Exception as e:
                logger.error(f"Failed to plot 2D landscape: {e}")
            return

        # Register standalone DataFrames, structured tool dictionaries (e.g. pixel Dual-Phase unmixing), or raw arrays
        if isinstance(result, pd.DataFrame):
            desc = f"DataFrame {result.shape}"
            logger.info(f"{tool_name} returned a DataFrame with {result.shape[0]} rows.")

            root = self.results_tree.invisibleRootItem()
            tool_item = QTreeWidgetItem([tool_name, desc])
            root.addChild(tool_item)
            self.results_dict[id(tool_item)] = result

        elif isinstance(result, dict):
            attrs = result.get("_attrs") if isinstance(result.get("_attrs"), dict) else {}
            viewer_layers = attrs.get("_viewer_layers") if isinstance(attrs, dict) else None
            n_entries = sum(1 for k in result.keys() if k != "_attrs")
            desc = f"Dict ({n_entries} items)"
            ws_item, ws_dict = self._resolve_active_workspace()

            added_dict_lyrs = []
            if viewer_layers:
                for lspec in viewer_layers:
                    l_arr = lspec["data"]
                    l_kw = {"name": lspec["name"]}
                    for opt in ("scale", "translate", "colormap", "contrast_limits", "opacity", "rgb", "metadata"):
                        if opt in lspec and lspec[opt] is not None:
                            l_kw[opt] = lspec[opt]
                    added_dict_lyrs.append(self.viewer.add_image(l_arr, **l_kw))

            if ws_item is not None and ws_dict is not None:
                jt = str(attrs.get("job_type", "")).lower().strip()
                if jt == "dual_phase_unmix":
                    s2_mode = str(attrs.get("seat_2_source", "fixed"))
                    dp_params = {
                        "source": str(attrs.get("unmix_source_kind", "fft")),
                        "readout_channel": int(attrs.get("readout_channel", 1)),
                        "seat_1_angle_deg": float(attrs.get("seat_1_angle_deg", 0.0)),
                        "seat_2_source": s2_mode,
                        "min_sep_deg": float(attrs.get("min_sep_deg", 10.0)),
                    }
                    if s2_mode == "carrier_channel":
                        dp_params["seat_2_channel"] = int(attrs.get("seat_2_channel", 2))
                        dp_params["seat_2_offset_deg"] = float(attrs.get("seat_2_offset_deg", 0.0))
                    else:
                        dp_params["seat_2_angle_deg"] = float(attrs.get("seat_2_angle_deg", -34.0))
                    tool_item = self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=tool_name,
                        summary=desc,
                        step_type="dual_phase_unmix",
                        step_name="dual_phase_unmix_pixels",
                        params=dp_params,
                        data_key="dual_phase",
                        data_value=result,
                        kind="stage",
                        overwrite_key=False,
                        populate_children=True,
                        new_layers=added_dict_lyrs,
                    )
                elif jt in ("windowed_vocoder", "track_4d", "phase", "pixels"):
                    st_params = {
                        k: v for k, v in attrs.items()
                        if k not in ("job_type", "acquisition", "_viewer_layers")
                        and isinstance(v, (bool, int, float, str))
                    }
                    tool_item = self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=tool_name,
                        summary=desc,
                        step_type=jt,
                        step_name=jt,
                        params=st_params,
                        data_key=jt,
                        data_value=result,
                        kind="stage",
                        overwrite_key=False,
                        populate_children=bool(viewer_layers),
                        new_layers=added_dict_lyrs,
                    )
                else:
                    tool_item = self._attach_step_to_workspace(
                        ws_item,
                        ws_dict,
                        label=tool_name,
                        summary=desc,
                        step_type="gui_viz",
                        step_name=str(tool_name),
                        params={},
                        data_key=str(tool_name).replace(" ", "_").lower(),
                        data_value=result,
                        kind="note",
                        overwrite_key=False,
                        populate_children=bool(viewer_layers),
                        new_layers=added_dict_lyrs,
                    )
                if not viewer_layers:
                    for key, array in result.items():
                        if key == "_attrs":
                            continue
                        if isinstance(array, pd.DataFrame):
                            child_item = QTreeWidgetItem([str(key), f"DataFrame {array.shape}"])
                            tool_item.addChild(child_item)
                            self.results_dict[id(child_item)] = array
                            continue
                        if isinstance(array, torch.Tensor):
                            array = array.cpu().numpy()
                        elif hasattr(array, 'numpy'):
                            array = array.numpy()
                        self.viewer.add_image(
                            array,
                            name=f"{tool_name} [{key}]",
                            metadata={"source": tool_name, "channel": key}
                        )
                        child_item = QTreeWidgetItem([str(key), f"Array {array.shape}"])
                        tool_item.addChild(child_item)
                        self.results_dict[id(child_item)] = array
                return
            else:
                root = self.results_tree.invisibleRootItem()
                tool_item = QTreeWidgetItem([tool_name, desc])
                root.addChild(tool_item)
                self.results_dict[id(tool_item)] = result

                if viewer_layers:
                    self.populate_tree(tool_item, result)
                else:
                    for key, array in result.items():
                        if key == "_attrs":
                            continue
                        if isinstance(array, pd.DataFrame):
                            child_item = QTreeWidgetItem([str(key), f"DataFrame {array.shape}"])
                            tool_item.addChild(child_item)
                            self.results_dict[id(child_item)] = array
                            continue
                        if isinstance(array, torch.Tensor):
                            array = array.cpu().numpy()
                        elif hasattr(array, 'numpy'):
                            array = array.numpy()

                        self.viewer.add_image(
                            array,
                            name=f"{tool_name} [{key}]",
                            metadata={"source": tool_name, "channel": key}
                        )

                        child_item = QTreeWidgetItem([str(key), f"Array {array.shape}"])
                        tool_item.addChild(child_item)
                        self.results_dict[id(child_item)] = array

        else:
            desc = f"Array {result.shape}"
            new_arr_lyr = self.viewer.add_image(
                result,
                name=f"{tool_name} Result",
                metadata={"source": tool_name}
            )
            ws_item, ws_dict = self._resolve_active_workspace()
            if ws_item is not None and ws_dict is not None:
                tool_item = self._attach_step_to_workspace(
                    ws_item,
                    ws_dict,
                    label=tool_name,
                    summary=desc,
                    step_type="gui_filter",
                    step_name=str(tool_name),
                    params={},
                    data_key=str(tool_name).replace(" ", "_").lower(),
                    data_value=result,
                    kind="note",
                    overwrite_key=False,
                    populate_children=False,
                    new_layers=[new_arr_lyr],
                )
            else:
                root = self.results_tree.invisibleRootItem()
                tool_item = QTreeWidgetItem([tool_name, desc])
                root.addChild(tool_item)
                self.results_dict[id(tool_item)] = result

        tool_item.setExpanded(True)
        self.results_tree.setCurrentItem(tool_item)

    # Interactive Pixel Inspector controls and live plot synchronization
    def create_controls(self) -> None:
        """Build the Pixel Inspector parameter panel for wavelet selection, detrending, and band syncing."""
        self.controls_group = QGroupBox("     Pixel Inspector Settings")
        self.controls_group.setCheckable(True)
        self.controls_group.setChecked(True)
        self.controls_group.setToolTip(
            "Controls for live Shift+Click single-pixel plots (time trace, FFT spectrum, and CWT/STFT spectrogram)."
        )

        # Collapsible inner container toggled by the Pixel Inspector group checkbox
        controls_content = QWidget()
        controls_content.setVisible(True)
        self.controls_group.toggled.connect(controls_content.setVisible)
        controls_layout = QVBoxLayout(controls_content)

        # Mother wavelet family selector
        wavelet_layout = QHBoxLayout()
        wavelet_layout.addWidget(QLabel("Wavelet:"))
        self.wavelet_combo = QComboBox()
        self.wavelet_combo.addItems(list(WAVELET_PARAMS.keys()))
        self.wavelet_combo.setCurrentText(self.wavelet)
        self.wavelet_combo.setToolTip(
            "Mother wavelet family used for both the live Pixel Inspector spectrogram and the Spectral -> CWT Features widget:\n"
            "• gmw (default): Generalized Morse Wavelet — ideal general-purpose choice (tune `beta` for time vs frequency resolution).\n"
            "• morlet: Classical Gaussian-windowed complex sinusoid (tune `mu`).\n"
            "• bump / cmhat / hhhat: Specialized bandpass / Mexican-hat / Hilbert-Hermite wavelets."
        )
        self.wavelet_combo.currentTextChanged.connect(self.wavelet_changed)
        wavelet_layout.addWidget(self.wavelet_combo)
        controls_layout.addLayout(wavelet_layout)

        # Dynamic form for family-specific wavelet shape parameters (`gamma`, `beta`, `mu`, etc.)
        self.params_container = QGroupBox("Wavelet Parameters")
        self.params_layout = QFormLayout()
        self.params_container.setLayout(self.params_layout)
        controls_layout.addWidget(self.params_container)
        self.create_wavelet_params_controls()

        # Wavelet frequency resolution density (`nv` voices per octave)
        nv_layout = QHBoxLayout()
        nv_layout.addWidget(QLabel("Voices / Octave (nv):"))
        self.nv_spin = QSpinBox()
        self.nv_spin.setRange(1, 1000)
        self.nv_spin.setValue(self.nv)
        self.nv_spin.setToolTip(
            "Number of wavelet voices per octave (`nv`) controlling frequency resolution density in CWT.\n"
            "Default: 32 (smooth high-resolution frequency axis). Lower to 16 for faster full-FOV CWT; raise to 64 for ultra-fine frequency separation."
        )
        self.nv_spin.valueChanged.connect(self.nv_changed)
        nv_layout.addWidget(self.nv_spin)
        controls_layout.addLayout(nv_layout)

        # Row-3 time-frequency spectrogram selector (multi-scale CWT vs sliding-window STFT in mHz)
        spec_mode_layout = QHBoxLayout()
        spec_mode_layout.addWidget(QLabel("Spectrogram:"))
        self.spectrogram_combo = QComboBox()
        self.spectrogram_combo.addItems(["CWT", "STFT (mHz)"])
        self.spectrogram_combo.setCurrentText(self.spectrogram_mode)
        self.spectrogram_combo.setToolTip(
            "Choose which live time-frequency spectrogram is plotted in Row 3 on Shift+Click:\n"
            "• CWT (default): Multi-scale Continuous Wavelet Transform.\n"
            "• STFT (mHz): Sliding Hann Short-Time Fourier Transform (best preview for multi-hour movies)."
        )
        self.spectrogram_combo.currentTextChanged.connect(self.spectrogram_mode_changed)
        spec_mode_layout.addWidget(self.spectrogram_combo)
        controls_layout.addLayout(spec_mode_layout)

        # High-pass rolling-mean baseline subtraction to suppress photobleaching and slow drift
        detrend_row = QHBoxLayout()
        self.detrend_check = QCheckBox("High-Pass Detrend")
        self.detrend_check.setChecked(self.detrend_pixel)
        self.detrend_check.setToolTip(
            "Subtract a rolling-mean local baseline from the inspected pixel trace before plotting FFT/CWT/STFT.\n"
            "Default: False. Enable on long movies to suppress photobleaching and slow <4 mHz drift."
        )
        self.detrend_check.stateChanged.connect(self.detrend_changed)
        detrend_row.addWidget(self.detrend_check)
        detrend_row.addWidget(QLabel("Win:"))
        self.detrend_win_spin = QSpinBox()
        self.detrend_win_spin.setRange(3, 255)
        self.detrend_win_spin.setSingleStep(2)
        self.detrend_win_spin.setValue(self.detrend_window_frames)
        self.detrend_win_spin.setToolTip(
            "Rolling baseline window width in frames used when `High-Pass Detrend` is checked.\n"
            "Default: 15 frames (~2–3× a typical wave period)."
        )
        self.detrend_win_spin.valueChanged.connect(self.detrend_window_changed)
        detrend_row.addWidget(self.detrend_win_spin)
        controls_layout.addLayout(detrend_row)

        # Spectral SNR Z-score normalization toggle
        self.zscore_check = QCheckBox("Normalize Spectra (Z-Score)")
        self.zscore_check.setChecked(self.do_plot_zscore)
        self.zscore_check.setToolTip(
            "Plot the pixel's FFT spectrum in SNR Z-score units (standard deviations above spectral background) instead of raw amplitude.\n"
            "Default: True (makes oscillatory peaks stand out immediately above broadband noise)."
        )
        self.zscore_check.stateChanged.connect(self.zscore_changed)
        controls_layout.addWidget(self.zscore_check)

        # Dimensionless Nyquist-fraction frequency axis toggle
        self.nyquist_check = QCheckBox("Show X-axis as Fraction of Nyquist")
        self.nyquist_check.setChecked(self.show_nyquist)
        self.nyquist_check.setToolTip(
            "Display FFT frequencies as a dimensionless fraction of the Nyquist frequency (0–1) instead of physical mHz.\n"
            "Default: False (shows physical mHz when dt is known)."
        )
        self.nyquist_check.stateChanged.connect(self.nyquist_changed)
        controls_layout.addWidget(self.nyquist_check)

        # Spectrogram color-scale contrast controls (per-pixel Auto vs locked Manual comparison)
        contrast_group = QGroupBox("Spectrogram Contrast")
        contrast_layout_inner = QVBoxLayout()

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.contrast_combo = QComboBox()
        self.contrast_combo.addItems(["Auto", "Manual"])
        self.contrast_combo.setToolTip(
            "Color-scale contrast for the live pixel spectrogram.\n"
            "• Auto (default): Auto-scales every click to min–max.\n"
            "• Manual: Locks min/max handles across clicks to compare weak vs strong oscillating pixels apples-to-apples."
        )
        self.contrast_combo.currentTextChanged.connect(self.contrast_mode_changed)
        mode_layout.addWidget(self.contrast_combo)
        contrast_layout_inner.addLayout(mode_layout)

        # Dual-handle range slider matching Napari layer contrast sliders
        from superqt import QDoubleRangeSlider
        self.contrast_slider_widget = QWidget()
        slider_layout = QVBoxLayout()
        slider_layout.setContentsMargins(0, 0, 0, 0)
        self.contrast_slider = QDoubleRangeSlider(Qt.Horizontal)
        self.contrast_slider.setRange(0, 1)
        self.contrast_slider.setValue((0, 1))
        self.contrast_slider.setToolTip("Drag lower/upper handles to lock spectrogram color limits in Manual mode.")
        self.contrast_slider.valueChanged.connect(self._on_contrast_slider_changed)
        slider_layout.addWidget(self.contrast_slider)
        self.contrast_limits_label = QLabel("0.000 – 1.000")
        self.contrast_limits_label.setStyleSheet("font-size: 10px; color: #aaa;")
        slider_layout.addWidget(self.contrast_limits_label)
        self.contrast_slider_widget.setLayout(slider_layout)
        self.contrast_slider_widget.setVisible(False)
        contrast_layout_inner.addWidget(self.contrast_slider_widget)

        contrast_group.setLayout(contrast_layout_inner)
        controls_layout.addWidget(contrast_group)

        # Playback time-cursor tracking toggle
        self.track_cursor_check = QCheckBox("Track Playback Cursor")
        self.track_cursor_check.setChecked(True)
        self.track_cursor_check.setToolTip(
            "Draw and update a vertical time-cursor line on the pixel plots as you scrub the napari time slider.\n"
            "Default: True. Uncheck for smoother playback on very slow machines."
        )
        controls_layout.addWidget(self.track_cursor_check)

        # Plot refresh and one-click `Sync Band -> Transforms` action buttons
        spec_btn_row = QHBoxLayout()
        spec_btn_row.setContentsMargins(0, 0, 0, 0)
        spec_btn_row.setSpacing(6)
        self.refresh_button = QPushButton("Refresh Plots")
        self.refresh_button.setToolTip("Recompute and redraw the live pixel plots for the last Shift+Clicked coordinate.")
        self.refresh_button.clicked.connect(self.refresh_plots)
        self.sync_band_button = QPushButton("Sync Band -> Transforms")
        self.sync_band_button.setToolTip(
            "Push the zoomed FFT frequency window (or auto-detected dominant peak band ±55%) into Spectral -> FFT, CWT, STFT "
            "and Masks & Aggregate -> FM Auto-Segment."
        )
        self.sync_band_button.clicked.connect(self.sync_band_to_widgets)
        spec_btn_row.addWidget(self.refresh_button, 1)
        spec_btn_row.addWidget(self.sync_band_button, 1)
        controls_layout.addLayout(spec_btn_row)

        group_layout = QVBoxLayout()
        group_layout.addWidget(controls_content)
        self.controls_group.setLayout(group_layout)

    def create_wavelet_params_controls(self) -> None:
        """Rebuild spinboxes for the active mother wavelet family's shape parameters."""
        while self.params_layout.rowCount() > 0:
            self.params_layout.removeRow(0)

        params = WAVELET_PARAMS.get(self.wavelet, {})
        self.wavelet_params = {}

        for param_name, param_config in params.items():
            default, min_val, max_val, step = param_config

            if isinstance(default, int):
                spinbox: Union[QSpinBox, QDoubleSpinBox] = QSpinBox()
                spinbox.setRange(int(min_val), int(max_val))
                spinbox.setSingleStep(int(step))
            else:
                spinbox = QDoubleSpinBox()
                spinbox.setRange(min_val, max_val)
                spinbox.setSingleStep(step)
                spinbox.setDecimals(6)

            spinbox.setValue(default)
            tip = WAVELET_PARAM_TOOLTIPS.get(param_name, f"Wavelet shape parameter '{param_name}'.")
            spinbox.setToolTip(tip)
            lbl = QLabel(f"{param_name}:")
            lbl.setToolTip(tip)
            spinbox.valueChanged.connect(self.param_changed)

            self.wavelet_params[param_name] = spinbox
            self.params_layout.addRow(lbl, spinbox)

        self.params_container.setVisible(len(params) > 0)

    def wavelet_changed(self, value: str) -> None:
        """Update the mother wavelet family, rebuild shape controls, redraw pixel plots, and sync CWT GUI."""
        self.wavelet = value
        self.create_wavelet_params_controls()
        self.refresh_plots()
        self.propagate_wavelet_params_to_cwt_widget()

    def param_changed(self, value: float) -> None:
        """Redraw live pixel plots and propagate updated wavelet shape parameters to the CWT widget."""
        self.refresh_plots()
        self.propagate_wavelet_params_to_cwt_widget()

    def nv_changed(self, value: int) -> None:
        """Update voices per octave (`nv`), redraw pixel plots, and sync the CWT widget."""
        self.nv = value
        self.refresh_plots()
        self.propagate_wavelet_params_to_cwt_widget()

    def zscore_changed(self, state: int) -> None:
        """Toggle spectral SNR Z-score normalization on the live FFT and spectrogram panels."""
        self.do_plot_zscore = (state == 2)
        self.refresh_plots()
        self.propagate_wavelet_params_to_cwt_widget()

    def nyquist_changed(self, state: int) -> None:
        """Toggle the FFT x-axis between physical `mHz` and dimensionless fraction of Nyquist."""
        self.show_nyquist = (state == 2)
        self.refresh_plots()

    def spectrogram_mode_changed(self, mode: str) -> None:
        """Switch Row 3 of the Pixel Inspector between multi-scale CWT and sliding-window STFT (`mHz`)."""
        self.spectrogram_mode = str(mode)
        self.refresh_plots()

    def detrend_changed(self, state: int) -> None:
        """Enable or disable rolling-mean baseline subtraction on the inspected pixel trace."""
        self.detrend_pixel = (state == 2)
        self.refresh_plots()

    def detrend_window_changed(self, val: int) -> None:
        """Update the rolling baseline window length (in frames) and refresh detrended pixel plots."""
        self.detrend_window_frames = int(val)
        if self.detrend_pixel:
            self.refresh_plots()

    def contrast_mode_changed(self, mode: str) -> None:
        """Switch spectrogram color scaling between per-click Auto scaling and locked Manual limits."""
        self.contrast_mode = mode
        self.contrast_slider_widget.setVisible(mode == "Manual")
        if mode == "Manual" and self.cwt_magnitudes:
            # Pad slider bounds by 50% beyond current data range so users can widen or tighten contrast freely
            all_min = min(np.nanmin(m) for m in self.cwt_magnitudes)
            all_max = max(np.nanmax(m) for m in self.cwt_magnitudes)
            span = all_max - all_min if all_max > all_min else 1.0
            padded_min = all_min - 0.5 * span
            padded_max = all_max + 0.5 * span
            self.contrast_slider.blockSignals(True)
            self.contrast_slider.setRange(padded_min, padded_max)
            self.contrast_slider.setValue((all_min, all_max))
            self.contrast_slider.blockSignals(False)
            self._update_contrast_label(all_min, all_max)
        self.apply_contrast_from_mode()

    def apply_contrast_from_mode(self) -> None:
        """Apply Auto or Manual `clim` color bounds across all active channel spectrograms."""
        if not self.spectrogram_images or not self.cwt_magnitudes:
            return

        mode = self.contrast_combo.currentText()

        if mode == "Manual":
            # Expand slider track bounds if a newly clicked pixel exceeds previous limits, preserving handle positions
            all_min = min(np.nanmin(m) for m in self.cwt_magnitudes)
            all_max = max(np.nanmax(m) for m in self.cwt_magnitudes)
            span = all_max - all_min if all_max > all_min else 1.0
            range_min = min(self.contrast_slider.minimum(), all_min - 0.5 * span)
            range_max = max(self.contrast_slider.maximum(), all_max + 0.5 * span)
            self.contrast_slider.blockSignals(True)
            self.contrast_slider.setRange(range_min, range_max)
            self.contrast_slider.blockSignals(False)
            vmin, vmax = self.contrast_slider.value()

        for im, cwt_mag in zip(self.spectrogram_images, self.cwt_magnitudes):
            if mode == "Auto":
                v0, v1 = np.nanmin(cwt_mag), np.nanmax(cwt_mag)
            elif mode == "Manual":
                v0, v1 = vmin, vmax
            else:
                return
            im.set_clim(v0, v1)

        if self.canvas:
            self.canvas.draw_idle()

    def _on_contrast_slider_changed(self, value: Tuple[float, float]) -> None:
        """Update spectrogram color limits interactively as the Manual range slider handles move."""
        vmin, vmax = value
        self._update_contrast_label(vmin, vmax)
        if self.contrast_combo.currentText() == "Manual":
            self.apply_contrast_from_mode()

    def _update_contrast_label(self, vmin: float, vmax: float) -> None:
        """Format the numeric readout below the Manual spectrogram contrast slider."""
        self.contrast_limits_label.setText(f"{vmin:.3f} \u2013 {vmax:.3f}")

    def _on_xlim_changed(self, changed_ax: Any) -> None:
        """Synchronize horizontal zoom across channels (linking Time Row 0 with Spectrogram Row 2)."""
        if self._linking or self._axes is None:
            return
        self._linking = True
        try:
            xlim = changed_ax.get_xlim()
            changed_row = None
            for r in range(3):
                for c in range(self._n_channels):
                    if self._axes[r, c] is changed_ax:
                        changed_row = r
                        break
                if changed_row is not None:
                    break

            if changed_row is None:
                return

            # Time traces (row 0) and spectrograms (row 2) share time; FFT spectra (row 1) link across channels
            if changed_row in (0, 2):
                sync_rows = [0, 2]
            else:
                sync_rows = [1]

            for c in range(self._n_channels):
                for row in sync_rows:
                    ax = self._axes[row, c]
                    if ax is not changed_ax:
                        ax.set_xlim(xlim)
        finally:
            self._linking = False

    def sync_band_to_widgets(self) -> Optional[Tuple[float, float]]:
        """Sync the inspected frequency window (or dominant FFT peak band) into FFT, CWT, STFT, and FM Segment widgets."""
        from cellstream.metadata import freq_mhz_to_cwt_scales, freq_mhz_to_fft_bins

        layer = self.last_layer or self.viewer.layers.selection.active
        if layer is None or not hasattr(layer, "data") or getattr(layer.data, "ndim", 0) < 3:
            return None
        T = int(layer.data.shape[0])
        acq = (getattr(layer, "metadata", None) or {}).get("acquisition") or {}
        dt_val = acq.get("dt_s") or (self.dt_spin.value() if hasattr(self, "dt_spin") else 1.0)
        fs_hz = acq.get("fs_hz") or (1.0 / max(float(dt_val), 1e-12))
        fs_hz = float(fs_hz)
        nyq_mhz = 0.5 * fs_hz * 1000.0

        # If the user zoomed into an FFT sub-band (<90% of full axis), convert those zoomed limits to physical mHz
        lo_mhz, hi_mhz = None, None
        if self._axes is not None and self._axes.shape[0] >= 2 and len(self._axes[1, 0].lines) > 0:
            line0 = self._axes[1, 0].lines[0]
            xdata = np.asarray(line0.get_xdata(), dtype=np.float64)
            xlabel = str(self._axes[1, 0].get_xlabel() or "")
            xlim = self._axes[1, 0].get_xlim()
            if len(xdata) >= 2:
                full_lo, full_hi = float(xdata.min()), float(xdata.max())
                is_bins = "bin" in xlabel.lower()
                is_nyq = "nyquist" in xlabel.lower()
                if (xlim[1] - xlim[0]) < 0.90 * max(1e-6, (full_hi - full_lo)):
                    x0, x1 = float(max(0.0, xlim[0])), float(xlim[1])
                    if is_bins:
                        df_mhz = (fs_hz * 1000.0) / float(T)
                        lo_mhz, hi_mhz = max(0.5, x0 * df_mhz), min(nyq_mhz, x1 * df_mhz)
                    elif is_nyq:
                        lo_mhz, hi_mhz = max(0.5, x0 * nyq_mhz), min(nyq_mhz, x1 * nyq_mhz)
                    else:
                        lo_mhz, hi_mhz = max(0.5, x0), min(nyq_mhz, x1)

            if lo_mhz is None:
                # When unzoomed, locate the highest-SNR non-DC oscillatory peak across channels and span 0.45x–1.55x
                best_amp = -np.inf
                best_freq_mhz = 40.0
                for ci in range(self._axes.shape[1]):
                    if not self._axes[1, ci].lines:
                        continue
                    lx = np.asarray(self._axes[1, ci].lines[0].get_xdata(), dtype=np.float64)
                    ly = np.asarray(self._axes[1, ci].lines[0].get_ydata(), dtype=np.float64)
                    if "bin" in xlabel.lower():
                        lx = lx * (fs_hz * 1000.0) / float(T)
                    elif "nyquist" in xlabel.lower():
                        lx = lx * nyq_mhz
                    mask = np.isfinite(lx) & np.isfinite(ly) & (lx >= max(2.0, 2.0 * fs_hz * 1000.0 / float(T)))
                    if np.any(mask):
                        idx_pk = int(np.argmax(ly[mask]))
                        pk_y = float(ly[mask][idx_pk])
                        if pk_y > best_amp:
                            best_amp = pk_y
                            best_freq_mhz = float(lx[mask][idx_pk])
                lo_mhz = max(2.0, round(0.45 * best_freq_mhz, 1))
                hi_mhz = min(nyq_mhz, round(1.55 * best_freq_mhz, 1))

        if lo_mhz is None or hi_mhz is None or hi_mhz <= lo_mhz:
            lo_mhz, hi_mhz = 10.0, min(nyq_mhz, 65.0)

        lo_mhz = float(round(max(0.5, lo_mhz), 1))
        hi_mhz = float(round(min(nyq_mhz, max(lo_mhz + 2.0, hi_mhz)), 1))

        # 1. Push physical mHz band into STFT widget
        if hasattr(self, "stft_gui"):
            if hasattr(self.stft_gui, "use_mhz_band"):
                self.stft_gui.use_mhz_band.value = True
            self.stft_gui.min_freq_mhz.value = lo_mhz
            self.stft_gui.max_freq_mhz.value = hi_mhz
            if hasattr(self.stft_gui, "sync_band_ui"):
                self.stft_gui.sync_band_ui("freq")

        # 2. Push physical mHz band and corresponding discrete rfft bin indices into FFT widget
        lo_bin, hi_bin = freq_mhz_to_fft_bins(lo_mhz, hi_mhz, fs_hz=fs_hz, n_frames=T)
        if hasattr(self, "fft_gui"):
            if hasattr(self.fft_gui, "use_mhz_band"):
                self.fft_gui.use_mhz_band.value = True
            if hasattr(self.fft_gui, "min_freq_mhz"):
                self.fft_gui.min_freq_mhz.value = lo_mhz
            if hasattr(self.fft_gui, "max_freq_mhz"):
                self.fft_gui.max_freq_mhz.value = hi_mhz
            self.fft_gui._syncing_band = True
            try:
                if lo_bin is not None and hasattr(self.fft_gui, "min_bin"):
                    if getattr(self.fft_gui.min_bin, "max", 0) < int(lo_bin):
                        self.fft_gui.min_bin.max = int(lo_bin)
                    self.fft_gui.min_bin.value = max(1, int(lo_bin))
                if hi_bin is not None:
                    if getattr(self.fft_gui.max_bin, "max", 0) < int(hi_bin):
                        self.fft_gui.max_bin.max = int(hi_bin)
                    self.fft_gui.max_bin.value = int(hi_bin)
            finally:
                self.fft_gui._syncing_band = False

        # 3. Push physical mHz band and mother-wavelet scale indices (adjusted for temporal stride) into CWT widget
        if hasattr(self, "cwt_gui"):
            if hasattr(self.cwt_gui, "use_mhz_band"):
                self.cwt_gui.use_mhz_band.value = True
            if hasattr(self.cwt_gui, "min_freq_mhz"):
                self.cwt_gui.min_freq_mhz.value = lo_mhz
                self.cwt_gui.max_freq_mhz.value = hi_mhz
            t_st = max(1, int(getattr(self.cwt_gui.temporal_stride, "value", 1)))
            T_eff = max(4, T // t_st)
            fs_eff = fs_hz / float(t_st)
            try:
                s0, s1 = freq_mhz_to_cwt_scales(
                    min_freq_mhz=lo_mhz,
                    max_freq_mhz=hi_mhz,
                    fs_hz=fs_eff,
                    n_frames=T_eff,
                    wavelet=self.get_wavelet_tuple(),
                    nv=int(self.nv),
                )
                self.cwt_gui._syncing_band = True
                try:
                    self.cwt_gui.min_scale.value = int(s0)
                    self.cwt_gui.max_scale.value = int(s1)
                finally:
                    self.cwt_gui._syncing_band = False
            except Exception as exc:
                logger.debug(f"Scale conversion skipped during Sync Band: {exc}")

        # 4. Push physical mHz band into 2D FM Auto-Segment widget
        if hasattr(self, "fm_segment_gui"):
            if hasattr(self.fm_segment_gui, "min_freq_mhz"):
                self.fm_segment_gui.min_freq_mhz.value = lo_mhz
            if hasattr(self.fm_segment_gui, "max_freq_mhz"):
                self.fm_segment_gui.max_freq_mhz.value = hi_mhz

        self.status_label.setText(f"Synced band {lo_mhz:.1f}–{hi_mhz:.1f} mHz -> FFT / CWT / STFT / FM Segment")
        return (lo_mhz, hi_mhz)

    def refresh_plots(self) -> None:
        """Recompute and redraw the 3-row Pixel Inspector figure for the active cell trace or clicked pixel."""
        if getattr(self, "_last_custom_traces", None) is not None:
            meta_c = getattr(self, "_last_custom_trace_meta", None) or {}
            lyr_c = meta_c.get("layer") or self.last_layer
            acq_live = ((getattr(lyr_c, "metadata", None) or {}).get("acquisition") if lyr_c is not None else None) or meta_c.get("acq_meta")
            self.plot_timeseries_traces(
                self._last_custom_traces,
                acq_meta=acq_live,
                channel_titles=meta_c.get("channel_titles"),
                save_stem=meta_c.get("save_stem"),
                channel_names=meta_c.get("channel_names"),
                layer=lyr_c,
                is_custom_trace=True,
            )
            self.propagate_wavelet_params_to_cwt_widget()
            return
        if self.last_layer and self.last_x is not None and self.last_y is not None:
            self.process_pixel(self.last_layer, self.last_x, self.last_y, z=self.last_z)
            self.propagate_wavelet_params_to_cwt_widget()

    def get_wavelet_tuple(self) -> Tuple[str, Dict[str, Union[int, float]]]:
        """Return `(wavelet_name, parameter_dict)` reflecting current Pixel Inspector wavelet spinbox values."""
        params_dict: Dict[str, Union[int, float]] = {}
        for param_name, spinbox in self.wavelet_params.items():
            params_dict[param_name] = spinbox.value()
        return (self.wavelet, params_dict)

    def toggle_activation(self, active: bool) -> None:
        """Register or unregister the `Shift + Click` Napari mouse callback for live pixel inspection."""
        if active:
            if self.cid is None:
                self.cid = self.viewer.mouse_drag_callbacks.append(self.on_click)
            self.status_label.setText("Status: ACTIVE - Shift+Click on image")
            self.activate_button.setText("Deactivate Pixel Inspector")
        else:
            if self.cid is not None:
                self.viewer.mouse_drag_callbacks.remove(self.cid)
                self.cid = None
            self.status_label.setText("Status: INACTIVE - Click button to activate")
            self.activate_button.setText("Activate Pixel Inspector")

    def update_time_cursor(self, event: Any = None) -> None:
        """Move the vertical playback time-cursor line across time and spectrogram axes as the user scrubs frames."""
        if self.canvas is None or not hasattr(self, "time_cursor_lines"):
            return

        if not self.track_cursor_check.isChecked():
            return

        # Throttle Matplotlib canvas redraws during rapid Napari time-slider scrubbing
        now = time.time()
        if now - self.last_update_time < self.update_interval:
            return

        current_t = self.viewer.dims.current_step[0]
        self.current_time_index = current_t

        if getattr(self, "_time_cursor_specs", None):
            for line, scale_x in self._time_cursor_specs:
                if scale_x is not None:
                    line.set_xdata([float(current_t) * float(scale_x)])
        else:
            for line in self.time_cursor_lines:
                line.set_xdata([current_t])

        self.canvas.draw_idle()
        self.last_update_time = now

    def on_click(self, viewer: Any, event: Any) -> None:
        """Convert a `Shift + Left-Click` on the active Napari image layer into voxel coordinates and plot its trace."""
        if event.button != 1 or "Shift" not in event.modifiers:
            return

        try:
            layer = viewer.layers.selection.active
            if layer is None:
                return

            # Map world canvas coordinates into integer `(x, y)` pixel indices (and Z-plane index for 5D volumes)
            pos_data = layer.world_to_data(event.position)
            spatial_coords = pos_data[-2:]
            x, y = map(int, spatial_coords)
            z_idx = None
            if layer.data.ndim == 5:
                Z = int(layer.data.shape[1])
                if len(pos_data) >= 5 and np.isfinite(pos_data[1]):
                    z_idx = int(np.clip(round(float(pos_data[1])), 0, Z - 1))
                elif len(viewer.dims.current_step) > 1:
                    z_idx = int(np.clip(int(viewer.dims.current_step[1]), 0, Z - 1))
                else:
                    z_idx = Z // 2

            self.last_layer = layer
            self.last_x = x
            self.last_y = y
            self.last_z = z_idx

            self.process_pixel(layer, x, y, z=z_idx)

        except Exception as e:
            logger.error(f"Error processing click: {e}")

    def process_pixel(self, layer: Any, x: int, y: int, z: Optional[int] = None) -> None:
        """Extract per-channel timeseries traces at pixel `(x, y)` (or 5D voxel `(z, x, y)`) and render spectral plots."""
        # Normalize 3D `(T, Y, X)`, 4D `(T, C, Y, X)`, 5D `(T, Z, C, Y, X)`, and `LazyMovieStream` shapes
        data = layer.data
        is_lazy = bool(getattr(data, "is_lazy", False))
        is_5d = (data.ndim == 5)
        implicit_ch = False
        if is_5d:
            T, Z, C, X, Y = data.shape
            if z is None:
                z = int(self.viewer.dims.current_step[1]) if len(self.viewer.dims.current_step) > 1 else Z // 2
            z_idx = int(np.clip(int(z), 0, Z - 1))
            self.last_z = z_idx
        elif data.ndim == 3:
            if not is_lazy:
                data = data[:, np.newaxis, ...]
                T, C, X, Y = data.shape
            else:
                T, X, Y = data.shape
                C = 1
                implicit_ch = True
            z_idx = None
        else:
            T, C, X, Y = data.shape
            z_idx = None

        if not (0 <= x < X and 0 <= y < Y):
            logger.warning(f"Coordinates out of bounds: ({x}, {y})")
            return

        self._last_custom_traces = None
        self._last_custom_trace_meta = None

        # Read single-pixel fluorescence intensity across all T frames and C channels
        traces_lazy = data.read_pixel_trace(x, y, z=z_idx) if is_lazy else None
        traces_tc = np.empty((T, C), dtype=np.float64)
        channel_titles = []
        for c in range(C):
            if is_lazy:
                traces_tc[:, c] = traces_lazy[:, 0 if implicit_ch else c].astype(np.float64, copy=True)
            elif is_5d:
                traces_tc[:, c] = data[:, z_idx, c, x, y].astype(np.float64)
            else:
                traces_tc[:, c] = data[:, c, x, y].astype(np.float64)
            if is_5d:
                channel_titles.append(f"Ch {c} (Z={z_idx},{x},{y})" if C > 1 else f"Time (Z={z_idx},{x},{y})")
            else:
                channel_titles.append(f"Channel {c} - Time Domain" if C > 1 else "Time Domain")

        layer_meta = getattr(layer, "metadata", None) or {}
        acq_meta = layer_meta.get("acquisition", {}) if isinstance(layer_meta, dict) else {}
        self.plot_timeseries_traces(
            traces_tc,
            acq_meta=acq_meta,
            channel_titles=channel_titles,
            layer=layer,
            is_custom_trace=False,
        )

    def plot_timeseries_traces(
        self,
        traces_tc: np.ndarray,
        acq_meta: Optional[dict] = None,
        channel_titles: Optional[list] = None,
        save_stem: Optional[str] = None,
        channel_names: Optional[list] = None,
        layer: Optional[Any] = None,
        is_custom_trace: bool = True,
    ) -> None:
        """Render a `(T, C)` trace array into the 3-row `(Time, FFT mHz, CWT/STFT)` Inspector panel."""
        arr_tc = np.asarray(traces_tc, dtype=np.float64)
        if arr_tc.ndim == 1:
            arr_tc = arr_tc[:, None]
        T, C = int(arr_tc.shape[0]), int(arr_tc.shape[1])
        if T < 2 or C < 1:
            return

        if is_custom_trace:
            self._last_custom_traces = arr_tc.copy()
            self._last_custom_trace_meta = {
                "acq_meta": dict(acq_meta or {}),
                "channel_titles": list(channel_titles) if channel_titles is not None else None,
                "save_stem": save_stem,
                "channel_names": list(channel_names) if channel_names is not None else None,
                "layer": layer,
            }
            if layer is not None:
                self.last_layer = layer

        # Reset Matplotlib artist references from the previous figure to avoid retaining stale Line2D objects
        self.time_cursor_lines = []
        self._time_cursor_specs = []
        self.spectrogram_images = []
        self.cwt_magnitudes = []
        self._axes = None

        # Resolve physical sampling frequency (`fs_hz`) and frame interval (`dt_s`) from layer acquisition metadata
        acq_meta = dict(acq_meta or {})
        fs_hz = acq_meta.get("fs_hz")
        dt_s = acq_meta.get("dt_s")
        if fs_hz is None and dt_s:
            try:
                fs_hz = 1.0 / float(dt_s)
            except (TypeError, ValueError, ZeroDivisionError):
                fs_hz = None
        if dt_s is None and fs_hz:
            try:
                dt_s = 1.0 / float(fs_hz)
            except (TypeError, ValueError, ZeroDivisionError):
                dt_s = None

        # Display elapsed time in hours automatically for multi-hour recordings (>= 3600 s); otherwise use frame index
        use_hours = bool(dt_s is not None and float(dt_s) > 0 and T * float(dt_s) >= 3600.0)
        if use_hours:
            x_scale = float(dt_s) / 3600.0
            t_axis = np.arange(T, dtype=np.float64) * x_scale
            t_label = "Time (h)"
        else:
            x_scale = 1.0
            t_axis = np.arange(T, dtype=np.float64)
            t_label = "Time"

        # Dispose of any existing Matplotlib canvas and zoom/pan toolbar before embedding a new figure
        if self.canvas:
            if self.toolbar:
                self.plot_container.layout().removeWidget(self.toolbar)
                self.toolbar.deleteLater()
                self.toolbar = None
            self.plot_container.layout().removeWidget(self.canvas)
            self.canvas.deleteLater()
            self.canvas = None

        plt.style.use('dark_background')
        fig = Figure()
        self.canvas = FigureCanvas(fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plot_container.layout().addWidget(self.canvas)

        self.toolbar = NavigationToolbar(self.canvas, self.plot_container)
        self.plot_container.layout().addWidget(self.toolbar)

        # Build a 3-row x C-column grid: Row 0 = Time Trace, Row 1 = 1D FFT Spectrum, Row 2 = Time-Frequency Spectrogram
        if C > 1:
            axes = fig.subplots(3, C, squeeze=False)
        else:
            axes = fig.subplots(3, 1, squeeze=False)

        for c in range(C):
            # Mean-center trace to remove DC offset, and optionally subtract a rolling local baseline for photobleaching
            ts = arr_tc[:, c].astype(np.float64, copy=True)
            ts -= np.mean(ts)
            if getattr(self, "detrend_pixel", False) and T >= 5:
                from scipy.ndimage import uniform_filter1d
                win_w = max(3, min(int(getattr(self, "detrend_window_frames", 15)), T))
                ts = ts - uniform_filter1d(ts, size=win_w, mode="reflect")

            # Row 0: Mean-centered (and optionally detrended) fluorescence time trace with live playback cursor
            logger.debug("Plotting time domain")
            ax = axes[0, c] if C > 1 else axes[0, 0]
            ax.clear()
            ax.plot(t_axis, ts)
            det_tag = " [Detrend]" if getattr(self, "detrend_pixel", False) else ""
            if channel_titles is not None and c < len(channel_titles):
                title_t = f"{channel_titles[c]}{det_tag}"
            else:
                title_t = f"Channel {c} - Time Domain{det_tag}" if C > 1 else f"Time Domain{det_tag}"
            ax.set_title(title_t, fontsize=9.0 if C > 1 else None)
            ax.set_xlabel(t_label)

            cursor = ax.axvline(self.current_time_index * x_scale, color='red', linestyle='dotted')
            self.time_cursor_lines.append(cursor)
            self._time_cursor_specs.append((cursor, x_scale))

            # Row 1: One-sided FFT amplitude spectrum in physical mHz (optionally Z-scored against spectral background)
            logger.debug("Plotting freq domain")
            ax = axes[1, c] if C > 1 else axes[1, 0]
            ax.clear()
            fft = np.abs(np.fft.rfft(ts))

            if self.do_plot_zscore:
                fft_mean = np.mean(fft)
                fft_std = max(float(np.std(fft)), 1e-9)
                fft = (fft - fft_mean) / fft_std

            self.fmax = min(self.fft_gui.max_bin.value, fft.shape[0])

            if getattr(self, 'show_nyquist', False):
                x_vals = np.linspace(0, 1.0, len(fft))[:self.fmax]
                ax.set_xlabel("Frequency (Fraction of Nyquist)")
            elif fs_hz is not None and float(fs_hz) > 0:
                freqs_mhz = np.fft.rfftfreq(T, d=1.0 / float(fs_hz)) * 1000.0
                x_vals = freqs_mhz[:self.fmax]
                ax.set_xlabel("Frequency (mHz)")
            else:
                x_vals = np.arange(self.fmax)
                ax.set_xlabel("FFT bin number")

            ax.plot(x_vals, fft[:self.fmax], color='#FF91A4')
            ax.set_title("Frequency Domain")

            # Row 2: Time-frequency spectrogram — either sliding Hann-window STFT (`mHz`) or multi-scale CWT scalogram
            ax = axes[2, c] if C > 1 else axes[2, 0]
            ax.clear()
            spec_mode = getattr(self, "spectrogram_mode", "CWT")
            if spec_mode.startswith("STFT") and T >= 16:
                n_fft_eff = max(16, min(int(getattr(self, "stft_inspector_n_fft", 128)), T))
                hop_eff = max(1, int(getattr(self, "stft_inspector_hop", 4))) if T > 512 else 1
                win = torch.hann_window(n_fft_eff, dtype=torch.float32)
                stft_c = torch.stft(
                    torch.from_numpy(ts.astype(np.float32)),
                    n_fft=n_fft_eff,
                    hop_length=hop_eff,
                    window=win,
                    center=True,
                    pad_mode="reflect",
                    return_complex=True,
                ).abs().numpy()
                if dt_s is not None and float(dt_s) > 0:
                    stft_freqs = np.fft.rfftfreq(n_fft_eff, d=float(dt_s)) * 1000.0
                    # Match the FFT subplot's displayed upper frequency bound when constrained,
                    # otherwise display up to the full STFT Nyquist frequency.
                    if self.fmax < (T // 2 + 1) and len(x_vals) > 0 and fs_hz is not None and float(fs_hz) > 0 and not getattr(self, "show_nyquist", False):
                        f_hi_cap = float(x_vals[-1])
                    else:
                        f_hi_cap = float(stft_freqs[-1])
                    keep = (stft_freqs >= 0.0) & (stft_freqs <= min(max(f_hi_cap, 1.0), float(stft_freqs[-1])))
                    if np.any(keep):
                        stft_c = stft_c[keep]
                        y_lo, y_hi = float(stft_freqs[keep][0]), float(stft_freqs[keep][-1])
                    else:
                        y_lo, y_hi = float(stft_freqs[0]), float(stft_freqs[-1])
                    y_lbl = "mHz"
                else:
                    y_lo, y_hi = 0.0, float(max(1, stft_c.shape[0] - 1))
                    y_lbl = "Bin"
                cwt_mag = stft_c
                # Column-wise Z-scoring normalizes each time slice independently so damped oscillations stay clear
                if self.do_plot_zscore:
                    m_s = np.mean(cwt_mag, axis=0, keepdims=True)
                    s_s = np.maximum(np.std(cwt_mag, axis=0, keepdims=True), 1e-6)
                    cwt_mag = (cwt_mag - m_s) / s_s
                im = ax.imshow(
                    cwt_mag,
                    aspect='auto',
                    origin='lower',
                    cmap='turbo',
                    extent=[float(t_axis[0]), float(t_axis[-1]), y_lo, y_hi],
                )
                ax.set_title(f"STFT Spectrogram{det_tag}")
                ax.set_xlabel(t_label)
                ax.set_ylabel(y_lbl)
            else:
                wavelet_tuple = self.get_wavelet_tuple()
                logger.debug("Plotting cwt domain")
                from cellstream.utils import get_compute_device
                resolved_cwt_dev = get_compute_device(use_gpu=bool(self.use_gpu))
                cwt_dev = str(resolved_cwt_dev) if resolved_cwt_dev.type != "cpu" else None
                Wx, _ = cwt(ts, wavelet=wavelet_tuple, nv=self.nv, device=cwt_dev)
                if isinstance(Wx, torch.Tensor):
                    cwt_mag = Wx.abs().cpu().numpy()
                else:
                    cwt_mag = np.abs(Wx)
                if self.do_plot_zscore:
                    cwt_mag_mean = np.mean(cwt_mag, axis=0)
                    cwt_mag_std = np.maximum(np.std(cwt_mag, axis=0), 1e-6)
                    cwt_mag = (cwt_mag - cwt_mag_mean) / cwt_mag_std
                im = ax.imshow(
                    cwt_mag,
                    aspect='auto',
                    origin='lower',
                    cmap='viridis',
                    extent=[float(t_axis[0]), float(t_axis[-1]), 0.0, float(cwt_mag.shape[0])],
                )
                ax.set_title(f"CWT: {wavelet_tuple[0]}{det_tag}")
                ax.set_xlabel(t_label)
                ax.set_ylabel("Scale")

            self.spectrogram_images.append(im)
            self.cwt_magnitudes.append(cwt_mag)

            cursor = ax.axvline(self.current_time_index * x_scale, color='red', linestyle='dotted')
            self.time_cursor_lines.append(cursor)
            self._time_cursor_specs.append((cursor, x_scale))

        # Link horizontal zoom across channels (and link Row 0 time traces with Row 2 spectrograms)
        self._axes = axes
        self._n_channels = C
        for c in range(C):
            for row in range(3):
                axes[row, c].callbacks.connect('xlim_changed', self._on_xlim_changed)

        self.apply_contrast_from_mode()

        fig.tight_layout()
        self.canvas.draw()

    def closeEvent(self, event: Any) -> None:
        """Stop telemetry timers, disconnect viewer callbacks, close lazy movie streams, and close Cell Explorer."""
        if hasattr(self, "_telemetry_timer") and self._telemetry_timer is not None:
            try:
                self._telemetry_timer.stop()
            except Exception:
                pass
        if self.cid is not None:
            try:
                self.viewer.mouse_drag_callbacks.remove(self.cid)
            except (ValueError, RuntimeError):
                pass
        
        try:
            self.viewer.dims.events.current_step.disconnect(self.update_time_cursor)
        except (ValueError, RuntimeError):
            pass

        try:
            self.viewer.layers.selection.events.active.disconnect(self._sync_dt_spin_from_active_layer)
        except (ValueError, RuntimeError):
            pass

        for gui_attr, cb in (
            ("fft_gui", self.handle_fft_result),
            ("cwt_gui", self.handle_cwt_result),
            ("stft_gui", self.handle_stft_result),
        ):
            g = getattr(self, gui_attr, None)
            if g is not None:
                try:
                    g.called.disconnect(cb)
                except (ValueError, RuntimeError, TypeError):
                    pass

        for ls in getattr(self, "_lazy_streams", []):
            try:
                ls.close()
            except Exception:
                pass
        self._lazy_streams = []

        if getattr(self, "cell_explorer", None) is not None:
            try:
                self.cell_explorer.close()
            except Exception:
                pass
            self.cell_explorer = None

        super().closeEvent(event)

    def populate_tree(self, root_item: QTreeWidgetItem, data: Any) -> None:
        """Recursively populate Results History tree nodes for nested dictionaries, arrays, and cell tables."""
        import pandas as pd

        if isinstance(data, dict):
            for k, v in data.items():
                if k == "_pipeline_log":
                    continue
                child = QTreeWidgetItem(root_item)
                child.setText(0, str(k))
                self.populate_tree(child, v)
        elif isinstance(data, pd.DataFrame):
            root_item.setText(
                1,
                f"DataFrame [{len(data)} rows x {len(data.columns)} cols] (double-click to explore)",
            )
        elif isinstance(data, (torch.Tensor, np.ndarray)):
            shape_str = "x".join(map(str, data.shape))
            dtype_str = str(data.dtype)
            type_name = "Tensor" if isinstance(data, torch.Tensor) else "Array"
            root_item.setText(1, f"{type_name} [{shape_str}] ({dtype_str})")
        elif isinstance(data, (int, float, str, list, tuple)):
            root_item.setText(1, str(data))
        else:
            root_item.setText(1, f"{type(data).__name__}: {str(data)}")

    def _resolve_tree_item_value(self, item: QTreeWidgetItem) -> Tuple[QTreeWidgetItem, Any, List[str], Any]:
        """Return `(root_item, root_data, path, leaf_value)` for a `QTreeWidgetItem`."""
        chain = []
        curr: Optional[QTreeWidgetItem] = item
        while curr is not None:
            chain.append(curr)
            curr = curr.parent()
        chain.reverse()

        path = [node.text(0) for node in chain]
        root_item = chain[0]
        root_data = self.results_dict.get(id(root_item))
        if root_data is None:
            return root_item, None, path, None

        # Anchor at the deepest ancestor registered directly in `results_dict`
        # so Workspace children whose display label differs from their dict key resolve accurately
        anchor_idx = 0
        val = root_data
        for idx in range(len(chain) - 1, 0, -1):
            cand = self.results_dict.get(id(chain[idx]))
            if cand is not None:
                anchor_idx = idx
                val = cand
                break

        for key in path[anchor_idx + 1 :]:
            if isinstance(val, dict):
                if key in val:
                    val = val[key]
                elif key.isdigit() and int(key) in val:
                    val = val[int(key)]
                else:
                    return root_item, root_data, path, None
            else:
                return root_item, root_data, path, None
        return root_item, root_data, path, val

    def open_cell_explorer(
        self,
        df: Any,
        root_data: Optional[dict] = None,
        root_name: str = "Result",
        table_key: str = "cell_data",
        auto_populate_canvas: bool = True,
    ) -> CellExplorerWidget:
        """Open (or update and focus) the Single-Cell Scatter, FOV Inspector & Chained Gating window."""
        if self.cell_explorer is None:
            self.cell_explorer = CellExplorerWidget(viewer=self.viewer, spectral_widget=self)
            self.cell_explorer.setWindowFlags(
                Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
            )

        self.cell_explorer.set_context(
            df=df,
            root_data=root_data,
            root_name=root_name,
            table_key=table_key,
            auto_populate_canvas=auto_populate_canvas,
        )
        self.cell_explorer.show()
        self.cell_explorer.raise_()
        self.cell_explorer.activateWindow()
        return self.cell_explorer

    def open_selected_in_cell_explorer(self, *_: Any) -> CellExplorerWidget:
        """Open Single-Cell Explorer on the selected Results History DataFrame/result, or measure active layers."""
        import pandas as pd

        current_item = self.results_tree.currentItem()
        if current_item is None and self.results_tree.topLevelItemCount() > 0:
            current_item = self.results_tree.topLevelItem(self.results_tree.topLevelItemCount() - 1)

        # Search the highlighted node, its Workspace `/tables`, or synthesize a cell table from spatial maps + masks
        if current_item is not None:
            root_item, root_data, path, val = self._resolve_tree_item_value(current_item)
            root_name = root_item.text(0)
            if isinstance(val, pd.DataFrame):
                return self.open_cell_explorer(
                    df=val,
                    root_data=root_data if isinstance(root_data, dict) else None,
                    root_name=root_name,
                    table_key=path[-1],
                )
            if isinstance(root_data, dict):
                for pref_key in (
                    "fft_cell_data",
                    "fft_cells",
                    "dual_phase_cells",
                    "cwt_cell_data",
                    "cwt_cells",
                    "stft_cells",
                    "cell_data",
                    "cells_df",
                    "gated_cell_data",
                    "tracks_df",
                    "tracks_data",
                ):
                    if isinstance(root_data.get(pref_key), pd.DataFrame):
                        return self.open_cell_explorer(
                            df=root_data[pref_key],
                            root_data=root_data,
                            root_name=root_name,
                            table_key=pref_key,
                        )
                if isinstance(root_data.get("tables"), dict):
                    tbls = root_data["tables"]
                    ordered_tbl_keys = [
                        k for k in ("fft_cells", "dual_phase_cells", "cwt_cells", "stft_cells", "cells") if k in tbls
                    ] + [k for k in tbls.keys() if k not in ("fft_cells", "dual_phase_cells", "cwt_cells", "stft_cells", "cells")]
                    for k_tbl in ordered_tbl_keys:
                        v_tbl = tbls[k_tbl]
                        if isinstance(v_tbl, pd.DataFrame):
                            return self.open_cell_explorer(
                                df=v_tbl,
                                root_data=root_data,
                                root_name=root_name,
                                table_key=str(k_tbl),
                            )
                for k_sub, v_sub in root_data.items():
                    if isinstance(v_sub, pd.DataFrame):
                        return self.open_cell_explorer(
                            df=v_sub,
                            root_data=root_data,
                            root_name=root_name,
                            table_key=str(k_sub),
                        )
                synth_df = synthesize_cell_dataframe_from_result_dict(root_data, source_name=root_name)
                if synth_df is not None and len(synth_df) > 0:
                    root_data["cell_data"] = synth_df
                    child = QTreeWidgetItem(root_item)
                    child.setText(0, "cell_data")
                    self.populate_tree(child, synth_df)
                    return self.open_cell_explorer(
                        df=synth_df,
                        root_data=root_data,
                        root_name=root_name,
                        table_key="cell_data",
                    )

        # Fallback: open Single-Cell Explorer and measure directly from active Napari Labels + Image layers
        if self.cell_explorer is None:
            self.cell_explorer = CellExplorerWidget(viewer=self.viewer, spectral_widget=self)
            self.cell_explorer.setWindowFlags(
                Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
            )
        self.cell_explorer.measure_from_viewer_layers()
        self.cell_explorer.show()
        self.cell_explorer.raise_()
        self.cell_explorer.activateWindow()
        return self.cell_explorer

    def _on_results_tree_current_changed(
        self,
        current: Optional[QTreeWidgetItem],
        previous: Optional[QTreeWidgetItem] = None,
    ) -> None:
        """Sync DataFrame-dependent widget dropdowns (e.g. 2D Landscape) to the highlighted table."""
        if current is None:
            return
        try:
            import pandas as pd
            val = self.results_dict.get(id(current))
            if not isinstance(val, pd.DataFrame):
                _, _, _, resolved = self._resolve_tree_item_value(current)
                val = resolved
            if isinstance(val, pd.DataFrame):
                sync_landscape_columns_from_df(val)
        except Exception:
            pass

    def on_tree_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        """Handle double clicks on leaf tree items to add layers to canvas or open Single-Cell Explorer."""
        import pandas as pd

        # Only act on leaf items (items without nested child rows)
        if item.childCount() > 0:
            return

        root_item, data, path, val = self._resolve_tree_item_value(item)
        if data is None or val is None:
            return

        # Load linked raw movie on demand when double-clicking `raw_timeseries (linked)` inside a compact Zarr Workspace
        if isinstance(val, dict) and val.get("_linked_raw_video"):
            self.load_linked_raw_video_for_workspace(
                ws_item=root_item,
                ws_dict=data if isinstance(data, dict) else None,
                linked_item=item,
                show_dialog=True,
            )
            return

        # Launch Single-Cell Scatter & Gating Explorer when double-clicking any cell or track DataFrame
        if isinstance(val, pd.DataFrame):
            self.open_cell_explorer(
                df=val,
                root_data=data if isinstance(data, dict) else None,
                root_name=path[0],
                table_key=path[-1],
            )
            logger.info(f"Opened Single-Cell Explorer for {path[0]} -> {path[-1]} ({len(val)} rows).")
            return

        # Re-add LazyMovieStream, tensor, NumPy array, or Zarr array leaves onto the Napari canvas
        is_lazy = bool(getattr(val, "is_lazy", False))
        val_shape = getattr(val, "shape", None)
        has_2d_shape = isinstance(val_shape, tuple) and len(val_shape) >= 2
        is_array_like = (
            is_lazy
            or (isinstance(val, (torch.Tensor, np.ndarray)) and has_2d_shape)
            or (has_2d_shape and hasattr(val, "dtype") and hasattr(val, "__getitem__"))
        )
        if is_array_like:
            # Build a concise Napari layer name from tree hierarchy labels (stripping 'Workspace: ')
            clean_parts = [
                p[len("Workspace: "):].strip() if str(p).startswith("Workspace: ") else str(p)
                for p in path
            ]
            layer_name = "_".join(p for p in clean_parts if p)

            # Inherit physical `dt_s` and micron voxel metadata from the enclosing step or root Workspace
            layer_meta: Dict[str, Any] = {}
            curr_anc = item.parent()
            while curr_anc is not None:
                anc_obj = self.results_dict.get(id(curr_anc))
                if isinstance(anc_obj, dict) and isinstance(anc_obj.get("_attrs"), dict) and "acquisition" in anc_obj["_attrs"]:
                    layer_meta["acquisition"] = anc_obj["_attrs"]["acquisition"]
                    break
                curr_anc = curr_anc.parent()
            if "acquisition" not in layer_meta and isinstance(data, dict) and isinstance(data.get("_attrs"), dict) and "acquisition" in data["_attrs"]:
                layer_meta["acquisition"] = data["_attrs"]["acquisition"]

            ws_id_link = (
                data["_attrs"].get("workspace_id")
                if (is_workspace_dict(data) and isinstance(data.get("_attrs"), dict))
                else None
            )

            if is_lazy:
                layer_meta["is_lazy_stream"] = True
                add_kw: Dict[str, Any] = {"name": layer_name, "colormap": "gray", "metadata": layer_meta}
                try:
                    lo, hi = val.sample_contrast_limits(1.0, 99.6, n_samples=5)
                    add_kw["contrast_limits"] = (lo, hi)
                except Exception:
                    pass
                scale = self._resolve_napari_scale(val, layer_meta.get("acquisition"))
                if scale is not None:
                    add_kw["scale"] = scale
                added_lyr = self.viewer.add_image(val, **add_kw)
                if ws_id_link:
                    self._layer_to_ws_id[id(added_lyr)] = ws_id_link
                logger.info(f"Added LazyMovieStream {layer_name} back to napari canvas.")
                return

            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            elif not isinstance(val, np.ndarray):
                val = np.asarray(val)

            # Route integer cell/domain segmentation masks to `add_labels` rather than `add_image`
            leaf_key = path[-1] if path else ""
            if is_mask_key_or_array(leaf_key, val):
                val_lbl = val.astype(np.int32, copy=False)
                add_kw = {"name": layer_name, "metadata": layer_meta}
                scale = self._resolve_napari_scale(val_lbl, layer_meta.get("acquisition"))
                if scale is not None:
                    add_kw["scale"] = scale
                added_lyr = self.viewer.add_labels(val_lbl, **add_kw)
                if ws_id_link:
                    self._layer_to_ws_id[id(added_lyr)] = ws_id_link
                logger.info(f"Added mask Labels layer {layer_name} to napari canvas.")
                return

            # Static full-field FFT maps saved as `(1, C, Y, X)` in Zarr broadcast across all T frames when squeezed to `(C, Y, X)`
            val_disp = val
            if val_disp.ndim == 4 and val_disp.shape[0] == 1 and any("fft" in str(p).lower() for p in path):
                val_disp = val_disp[0]

            add_kw = {"name": layer_name, "metadata": layer_meta}
            scale = self._resolve_napari_scale(val_disp, layer_meta.get("acquisition"))
            if scale is not None:
                add_kw["scale"] = scale
            added_lyr = self.viewer.add_image(val_disp, **add_kw)
            if ws_id_link:
                self._layer_to_ws_id[id(added_lyr)] = ws_id_link
            logger.info(f"Added {layer_name} to napari canvas.")
        else:
            from qtpy.QtWidgets import QMessageBox
            QMessageBox.information(
                self, "Not an Image/Array",
                f"Selected item value is: {val}\n(Only arrays, tensors, and DataFrames can be opened)"
            )

    def save_result_to_zarr(
        self,
        file_path: Optional[str] = None,
        *,
        include_raw_timeseries: Optional[bool] = None,
        include_full_spectra: bool = False,
        show_dialog: bool = True,
    ) -> Optional[str]:
        """Save the selected Workspace Session or result root to a Zarr store (with optional raw-data pruning)."""
        # Guard against `QPushButton.clicked` passing a boolean `checked` positional argument
        if not isinstance(file_path, (str, os.PathLike)) or not str(file_path).strip():
            file_path = None
        else:
            file_path = str(file_path)

        current_item = self.results_tree.currentItem()
        if current_item is None and self.results_tree.topLevelItemCount() > 0:
            current_item = self.results_tree.topLevelItem(self.results_tree.topLevelItemCount() - 1)
        if current_item is None:
            if show_dialog:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.warning(self, "No Selection", "Please select a result or Workspace from the tree.")
            return None

        root_item, data, path, selected_val = self._resolve_tree_item_value(current_item)
        if data is None:
            if show_dialog:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.warning(self, "No Data", "Could not find the data associated with the selected item.")
            return None

        # Dedicated Workspace Session writer supporting compact (raw-pruned) or full archival `.zarr` output
        if is_workspace_dict(data):
            inc_raw = include_raw_timeseries
            inc_4d = bool(include_full_spectra)
            if file_path is None:
                if show_dialog and inc_raw is None:
                    from qtpy.QtWidgets import QDialog, QDialogButtonBox

                    dlg = QDialog(self)
                    dlg.setWindowTitle("Save Workspace to Zarr")
                    dlay = QVBoxLayout(dlg)
                    dlay.addWidget(QLabel(f"<b>{root_item.text(0)}</b>"))
                    cb_raw = QCheckBox("Include raw movie timeseries (uncheck for compact results-only Zarr)")
                    cb_raw.setChecked(True)
                    cb_4d = QCheckBox("Include full 4D FFT spectra cubes (large)")
                    cb_4d.setChecked(bool(include_full_spectra))
                    dlay.addWidget(cb_raw)
                    dlay.addWidget(cb_4d)
                    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
                    bb.accepted.connect(dlg.accept)
                    bb.rejected.connect(dlg.reject)
                    dlay.addWidget(bb)
                    if dlg.exec_() != QDialog.Accepted:
                        return None
                    inc_raw = bool(cb_raw.isChecked())
                    inc_4d = bool(cb_4d.isChecked())
                safe_stem = (
                    root_item.text(0)
                    .replace("Workspace:", "")
                    .strip()
                    .replace(" ", "_")
                    .replace("=", "-")
                    .replace(",", "")
                )
                file_path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save Workspace Zarr Store",
                    f"{safe_stem or 'workspace'}.zarr",
                    "Zarr Store (*.zarr);;All Files (*)",
                )
                if not file_path:
                    return None
            if inc_raw is None:
                inc_raw = True
            try:
                out_z = save_workspace_to_zarr(
                    data,
                    file_path,
                    include_raw_timeseries=bool(inc_raw),
                    include_full_spectra=bool(inc_4d),
                )
                self.status_label.setText(f"Saved Workspace Zarr -> {os.path.basename(out_z)}")
                if show_dialog:
                    from qtpy.QtWidgets import QMessageBox
                    QMessageBox.information(self, "Save Successful", f"Successfully saved Workspace Zarr to:\n{out_z}")
                return out_z
            except Exception as e:
                logger.error(f"Error writing Workspace to zarr: {e}")
                if show_dialog:
                    from qtpy.QtWidgets import QMessageBox
                    QMessageBox.critical(self, "Save Failed", f"Failed to save Workspace to Zarr:\n{str(e)}")
                raise

        import pandas as pd
        target_df = selected_val if isinstance(selected_val, pd.DataFrame) else (data if isinstance(data, pd.DataFrame) else None)
        if target_df is not None:
            # Export standalone DataFrames directly as Parquet (falling back to CSV if PyArrow is unavailable)
            name_src = "_".join(path) if isinstance(selected_val, pd.DataFrame) else root_item.text(0)
            suggested_name = name_src.replace(" ", "_").replace("=", "-").replace(",", "") + ".parquet"
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save DataFrame",
                suggested_name,
                "Parquet / CSV Files (*.parquet *.csv);;Parquet Files (*.parquet);;CSV Files (*.csv);;All Files (*)"
            )
            if not file_path:
                return None
            try:
                from cellstream.io import save_dataframe_safely
                saved_path = save_dataframe_safely(target_df, file_path)
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.information(self, "Save Successful", f"Successfully saved DataFrame to:\n{saved_path}")
            except Exception as e:
                logger.error(f"Error writing DataFrame: {e}")
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.critical(self, "Save Failed", f"Failed to save DataFrame:\n{str(e)}")
            return None

        if isinstance(data, dict) and 'edges' in data and 'mean' in data:
            # Export 2D pixel stoichiometry landscape bin statistics to compressed `.pbz2`
            suggested_name = root_item.text(0).replace(" ", "_").replace("=", "-").replace(",", "") + ".pbz2"
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Landscape Stats",
                suggested_name,
                "Compressed Pickle (*.pbz2);;All Files (*)"
            )
            if not file_path:
                return None
            try:
                from cellstream.pixels.utils import save_landscape
                save_landscape(data, file_path)
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.information(self, "Save Successful", f"Successfully saved Landscape Stats to:\n{file_path}")
            except Exception as e:
                logger.error(f"Error saving landscape stats: {e}")
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.critical(self, "Save Failed", f"Failed to save Landscape Stats:\n{str(e)}")
            return None

        suggested_name = root_item.text(0).replace(" ", "_").replace("=", "-").replace(",", "") + ".zarr"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Zarr Store",
            suggested_name,
            "Zarr Store (*.zarr);;All Files (*)"
        )
        if not file_path:
            return None

        # Write feature arrays to Zarr while embedding DataFrames under `/tables/*` and companion `.parquet` sidecars
        try:
            zarr_payload = data
            embedded_dfs = {}
            if isinstance(data, dict):
                from cellstream.io import save_dataframe_safely

                stem_base = file_path[:-5] if file_path.lower().endswith(".zarr") else file_path
                attrs_copy = dict(data.get("_attrs") or {}) if isinstance(data.get("_attrs"), dict) else {}
                clean_dict = {}
                for k_entry, v_entry in data.items():
                    if k_entry == "_attrs":
                        continue
                    if isinstance(v_entry, pd.DataFrame):
                        embedded_dfs[str(k_entry)] = v_entry
                        tbl_fp = f"{stem_base}_{k_entry}.parquet"
                        saved_tbl = save_dataframe_safely(v_entry, tbl_fp)
                        attr_name = "fft_cells_table" if "fft" in str(k_entry).lower() else "cells_table"
                        attrs_copy.setdefault(attr_name, str(saved_tbl))
                        attrs_copy[f"{k_entry}_table"] = str(saved_tbl)
                    else:
                        clean_dict[k_entry] = v_entry
                if attrs_copy:
                    clean_dict["_attrs"] = attrs_copy
                zarr_payload = clean_dict

            try:
                from cellstream.io import write_to_zarr
                write_to_zarr(zarr_payload, file_path)
            except ImportError:
                self.local_write_to_zarr(zarr_payload, file_path)

            if embedded_dfs:
                root_out = zarr.open_group(str(file_path), mode="a")
                for tbl_key, tbl_df in embedded_dfs.items():
                    write_dataframe_to_zarr_group(root_out, tbl_key, tbl_df)

            from qtpy.QtWidgets import QMessageBox
            QMessageBox.information(self, "Save Successful", f"Successfully saved to:\n{file_path}")
        except Exception as e:
            logger.error(f"Error writing to zarr: {e}")
            from qtpy.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Save Failed", f"Failed to save to Zarr:\n{str(e)}")
        return None

    def export_selected_dataframe(self, file_path: Optional[str] = None) -> Optional[str]:
        """Export the selected Results History DataFrame to Parquet or CSV."""
        import pandas as pd
        from qtpy.QtWidgets import QMessageBox

        current_item = self.results_tree.currentItem()
        if current_item is None and self.results_tree.topLevelItemCount() > 0:
            current_item = self.results_tree.topLevelItem(self.results_tree.topLevelItemCount() - 1)
        if current_item is None:
            QMessageBox.warning(self, "No Selection", "Select a DataFrame in Results History first.")
            return None

        # Resolve a DataFrame either directly from the highlighted node or from its enclosing Workspace `/tables`
        _, root_data, _, resolved_val = self._resolve_tree_item_value(current_item)
        data = resolved_val if resolved_val is not None else self.results_dict.get(id(current_item))
        if isinstance(data, dict):
            df_cand = next((v for v in data.values() if isinstance(v, pd.DataFrame)), None)
            if df_cand is None and isinstance(data.get("tables"), dict):
                df_cand = next((v for v in data["tables"].values() if isinstance(v, pd.DataFrame)), None)
            data = df_cand
        if not isinstance(data, pd.DataFrame) and isinstance(root_data, dict):
            if isinstance(root_data.get("tables"), dict):
                df_cand = next((v for v in root_data["tables"].values() if isinstance(v, pd.DataFrame)), None)
                if df_cand is not None:
                    data = df_cand
        if not isinstance(data, pd.DataFrame):
            QMessageBox.warning(
                self,
                "Not a Table",
                "Selected Results History item is not a DataFrame. Run `Masks & Aggregate -> Extract Single-Cell Data` or select a table entry.",
            )
            return None

        if not file_path:
            safe_stem = current_item.text(0).split("(")[0].strip().replace(" ", "_").lower()
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Export Single-Cell Table",
                f"{safe_stem}.parquet",
                "Parquet Files (*.parquet);;CSV Files (*.csv);;All Files (*)",
            )
            if not file_path:
                return None

        try:
            if str(file_path).lower().endswith(".csv"):
                data.to_csv(file_path, index=False)
                saved_path = str(file_path)
            else:
                if not str(file_path).lower().endswith(".parquet"):
                    file_path = f"{file_path}.parquet"
                from cellstream.io import save_dataframe_safely

                saved_path = str(save_dataframe_safely(data, file_path) or file_path)
            self.status_label.setText(f"Exported table ({len(data)} rows) -> {os.path.basename(saved_path)}")
            return saved_path
        except Exception as exc:
            logger.error(f"Error exporting table: {exc}")
            QMessageBox.critical(self, "Export Failed", f"Failed to export table:\n{exc}")
            return None

    def export_result_to_toml(
        self,
        file_path: Optional[str] = None,
        *,
        batch_folder_mode: bool = False,
        output_mode: Optional[str] = None,
        keep_raw_timeseries: Optional[bool] = None,
        show_dialog: bool = True,
    ) -> Optional[str]:
        """Preview and export the selected Workspace Session or result as a runnable `cellstream` .toml pipeline."""
        from qtpy.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit

        # Guard against `QPushButton.clicked` passing a boolean `checked` positional argument
        if not isinstance(file_path, (str, os.PathLike)) or not str(file_path).strip():
            file_path = None
        else:
            file_path = str(file_path)

        current_item = self.results_tree.currentItem()
        if current_item is None and self.results_tree.topLevelItemCount() > 0:
            current_item = self.results_tree.topLevelItem(self.results_tree.topLevelItemCount() - 1)
        if current_item is None:
            if show_dialog:
                QMessageBox.warning(self, "No Selection", "Please select a Workspace or result from Results History first.")
            return None

        root_item = current_item
        while root_item.parent() is not None:
            root_item = root_item.parent()

        root_name = root_item.text(0)
        data = self.results_dict.get(id(root_item))
        if data is None:
            if show_dialog:
                QMessageBox.warning(self, "No Data", "Could not find metadata for the selected result.")
            return None

        fallback_src = None
        for lyr in [self.last_layer, self.viewer.layers.selection.active]:
            if lyr is not None:
                acq = (getattr(lyr, "metadata", None) or {}).get("acquisition") or {}
                if acq.get("source_path"):
                    fallback_src = acq["source_path"]
                    break

        init_mode = "compact"
        if output_mode is not None and str(output_mode).strip():
            m = str(output_mode).strip().lower()
            if m in ("compact", "tables", "full"):
                init_mode = m
            elif m in ("tables_only", "flat", "minimal", "none"):
                init_mode = "tables"
        elif keep_raw_timeseries is not None:
            init_mode = "full" if bool(keep_raw_timeseries) else "compact"

        def _render(batch_m: bool, out_m: str) -> str:
            """Re-serialize the pipeline preview whenever batch folder mode or storage tier changes."""
            return build_pipeline_toml_for_result(
                root_name,
                data,
                fallback_source_path=fallback_src,
                batch_folder_mode=batch_m,
                output_mode=out_m,
            )

        toml_text = _render(bool(batch_folder_mode), init_mode)

        if file_path is None and show_dialog:
            dlg = QDialog(self)
            dlg.setWindowTitle(f"Export CellStream .toml Pipeline — {root_name}")
            dlg.resize(700, 540)
            dlay = QVBoxLayout(dlg)

            mode_row = QHBoxLayout()
            mode_lbl = QLabel("Output mode:")
            mode_combo = QComboBox()
            mode_choices = [
                ("compact", "Compact — tables/masks + compact .zarr, no timeseries (Recommended)"),
                ("tables", "Tables Only — flat .parquet & masks only, no .zarr (~5 MB/movie)"),
                ("full", "Full Archive — archival .zarr including raw & registered movies"),
            ]
            for val, label in mode_choices:
                mode_combo.addItem(label, val)
            mode_combo.setCurrentIndex(next((i for i, (v, _) in enumerate(mode_choices) if v == init_mode), 0))
            mode_combo.setToolTip(
                "Controls what `cellstream run` writes to disk:\n"
                "• compact (default): streams per-movie in RAM; writes flat .parquet/masks + lightweight .zarr (2D maps & masks only, zero timeseries I/O).\n"
                "• tables: streams per-movie in RAM; writes ONLY flat .parquet tables, masks, and shift telemetry (no .zarr directory).\n"
                "• full: writes full archival .zarr including raw_timeseries and processed movies."
            )
            mode_row.addWidget(mode_lbl)
            mode_row.addWidget(mode_combo, 1)
            dlay.addLayout(mode_row)

            cb_batch = QCheckBox(
                "Batch folder mode (replace single movie/mask path with parent folder for multi-FOV CLI runs)"
            )
            cb_batch.setChecked(bool(batch_folder_mode))
            dlay.addWidget(cb_batch)

            preview = QPlainTextEdit()
            preview.setReadOnly(True)
            preview.setStyleSheet("font-family: monospace; font-size: 11px;")
            preview.setPlainText(toml_text)
            dlay.addWidget(preview, 1)

            def _refresh_preview(*_: Any) -> None:
                """Refresh the read-only TOML preview text when dialog controls are toggled."""
                sel_mode = str(mode_combo.currentData() or "compact")
                preview.setPlainText(_render(cb_batch.isChecked(), sel_mode))

            mode_combo.currentIndexChanged.connect(_refresh_preview)
            cb_batch.toggled.connect(_refresh_preview)

            bb = QDialogButtonBox()
            save_btn = bb.addButton("Save .toml...", QDialogButtonBox.AcceptRole)
            bb.addButton(QDialogButtonBox.Cancel)
            save_btn.clicked.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            dlay.addWidget(bb)

            if dlg.exec_() != QDialog.Accepted:
                return None
            toml_text = preview.toPlainText()

            safe_stem = (
                root_name.replace("Workspace:", "")
                .split("(")[0]
                .strip()
                .replace(" ", "_")
                .lower()
            )
            suggested_name = f"{safe_stem or 'cellstream'}_pipeline.toml"
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Export Cellstream TOML Pipeline",
                suggested_name,
                "TOML Pipeline (*.toml);;All Files (*)",
            )
            if not file_path:
                return None

        if file_path is not None:
            if not file_path.lower().endswith(".toml"):
                file_path = f"{file_path}.toml"
            try:
                with open(file_path, "w", encoding="utf-8") as fh:
                    fh.write(toml_text)
                self.status_label.setText(f"Exported TOML pipeline -> {os.path.basename(file_path)}")
                if show_dialog:
                    QMessageBox.information(
                        self,
                        "Export Successful",
                        f"Exported runnable cellstream pipeline to:\n{file_path}",
                    )
            except Exception as exc:
                logger.error(f"Error exporting TOML pipeline: {exc}")
                if show_dialog:
                    QMessageBox.critical(self, "Export Failed", f"Failed to write TOML file:\n{exc}")
                return None
        return toml_text

    def _populate_apply_workflow_menu(self) -> None:
        """Dynamically rebuild the `Load / Apply .toml` menu (Load File, Open Workspaces, Starter Presets)."""
        from qtpy.QtWidgets import QMenu

        menu = self.apply_workflow_menu
        menu.clear()

        act_load = menu.addAction("Load .toml File...")
        act_load.triggered.connect(lambda *_: self._load_workflow_toml_dialog())

        # Submenu: Copy from another open Workspace
        ws_cur_item, _ = self._resolve_active_workspace()
        copy_menu = QMenu("Copy from Open Workspace", menu)
        n_copy = 0
        for i in range(self.results_tree.topLevelItemCount()):
            cand_item = self.results_tree.topLevelItem(i)
            cand_dict = self.results_dict.get(id(cand_item))
            if not is_workspace_dict(cand_dict):
                continue
            stages = [
                s for s in (cand_dict.get("_pipeline_log") or [])
                if isinstance(s, dict) and s.get("kind", "stage") == "stage" and s.get("type") not in ("ingest", "manifest")
            ]
            if not stages:
                continue
            tag = " (current)" if cand_item is ws_cur_item else ""
            chain_txt = " -> ".join(str(s.get("type", "?")) for s in stages)
            act_ws = copy_menu.addAction(f"{cand_item.text(0)}{tag}  [{len(stages)} step{'s' if len(stages) != 1 else ''}: {chain_txt}]")
            act_ws.triggered.connect(lambda _chk=False, src_it=cand_item: self._copy_workflow_from_workspace(src_it))
            n_copy += 1
        if n_copy == 0:
            empty_act = copy_menu.addAction("(No Workspace with downstream steps yet)")
            empty_act.setEnabled(False)
        menu.addMenu(copy_menu)

        menu.addSeparator()

        # Submenu: Built-in Starter Presets
        preset_menu = QMenu("Starter Presets (.toml)", menu)
        for preset in STARTER_WORKFLOW_PRESETS:
            act_p = preset_menu.addAction(preset["label"])
            act_p.setToolTip(preset["description"])
            act_p.triggered.connect(
                lambda _chk=False, pid=preset["id"], plbl=preset["label"]: self.apply_workflow_toml(
                    preset_id=pid, source_label=plbl, show_dialog=True
                )
            )
        menu.addMenu(preset_menu)

    def _load_workflow_toml_dialog(self) -> Optional[Any]:
        """Browse for a `.toml` pipeline file on disk, preview/edit it, and apply to the active Workspace."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load CellStream Workflow (.toml)",
            "",
            "TOML Workflows (*.toml);;All Files (*)",
        )
        if not file_path:
            return None
        return self.apply_workflow_toml(file_path=file_path, show_dialog=True)

    def _copy_workflow_from_workspace(self, src_ws_item: QTreeWidgetItem) -> Optional[Any]:
        """Clone `src_ws_item`'s recorded `.toml` pipeline and apply it onto the currently active Workspace."""
        src_dict = self.results_dict.get(id(src_ws_item))
        if not is_workspace_dict(src_dict):
            return None
        toml_txt = build_workspace_chain_toml(src_dict, root_name=src_ws_item.text(0))
        return self.apply_workflow_toml(
            toml_text=toml_txt,
            source_label=f"Copied from {src_ws_item.text(0)}",
            show_dialog=True,
        )

    def apply_workflow_toml(
        self,
        toml_text: Optional[str] = None,
        *,
        file_path: Optional[Union[str, os.PathLike]] = None,
        preset_id: Optional[str] = None,
        source_label: Optional[str] = None,
        show_dialog: bool = True,
        open_explorer: bool = True,
    ) -> Optional[Any]:
        """
        Parse, optionally preview/edit, and replay a `.toml` workflow onto the active Workspace.

        Ignores `ingest` / `manifest` file paths so the recipe runs directly on the active Workspace's
        movie and attached masks in a background `@thread_worker`.
        """
        from napari.qt.threading import thread_worker
        from qtpy.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QPlainTextEdit

        ws_item, ws_dict = self._resolve_active_workspace()
        if ws_item is None or ws_dict is None:
            for i in range(self.results_tree.topLevelItemCount() - 1, -1, -1):
                cand_item = self.results_tree.topLevelItem(i)
                cand_dict = self.results_dict.get(id(cand_item))
                if is_workspace_dict(cand_dict):
                    ws_item, ws_dict = cand_item, cand_dict
                    break
        if ws_item is None or ws_dict is None:
            if show_dialog:
                QMessageBox.warning(
                    self,
                    "No Active Workspace",
                    "Open a movie with `Open Movie` first to create a Workspace, then apply a .toml workflow to it.",
                )
            return None

        if toml_text is None and file_path is not None:
            with open(str(file_path), "r", encoding="utf-8") as fh:
                toml_text = fh.read()
            source_label = source_label or os.path.basename(str(file_path))
        elif toml_text is None and preset_id is not None:
            preset = get_starter_preset_by_id(str(preset_id))
            if preset is None:
                raise ValueError(f"Unknown starter workflow preset: '{preset_id}'")
            toml_text = preset["toml"]
            source_label = source_label or preset["label"]

        if not toml_text or not str(toml_text).strip():
            raise ValueError("No TOML workflow content provided.")

        ws_acq = (ws_dict.get("_attrs") or {}).get("acquisition") or {}
        raw_movie = ws_dict.get("processed") if ws_dict.get("processed") is not None else ws_dict.get("raw_timeseries")
        if raw_movie is None:
            if show_dialog:
                QMessageBox.warning(self, "No Movie Data", f"Workspace '{ws_item.text(0)}' has no movie timeseries to process.")
            return None
        existing_masks = ws_dict.get("masks")

        if show_dialog:
            dlg = QDialog(self)
            dlg.setWindowTitle(f"Apply Workflow (.toml) -> {ws_item.text(0)}")
            dlg.resize(700, 560)
            dlay = QVBoxLayout(dlg)

            shp_txt = "x".join(map(str, raw_movie.shape)) if hasattr(raw_movie, "shape") else "?"
            dt_txt = f"{float(ws_acq.get('dt_s')):.3g} s" if ws_acq.get("dt_s") else "unset"
            msk_txt = "attached" if existing_masks is not None else "none (use Attach Masks or segment_domains)"
            hdr = QLabel(
                f"<b>Target Workspace:</b> {ws_item.text(0)}  |  <b>Shape:</b> [{shp_txt}]  |  "
                f"<b>dt:</b> {dt_txt}  |  <b>Masks:</b> {msk_txt}<br>"
                f"<span style='color:#8b949e;'>Source: {source_label or 'TOML Workflow'} "
                f"(any <code>ingest</code> paths below are ignored so stages run on this Workspace)</span>"
            )
            hdr.setWordWrap(True)
            dlay.addWidget(hdr)

            warn_label = QLabel("")
            warn_label.setWordWrap(True)
            warn_label.setStyleSheet("color: #f0b429; padding: 3px 4px;")
            dlay.addWidget(warn_label)

            editor = QPlainTextEdit()
            editor.setPlainText(str(toml_text))
            editor.setStyleSheet("font-family: monospace; font-size: 11px;")
            dlay.addWidget(editor, 1)

            cb_open_exp = QCheckBox("Open Single-Cell Explorer automatically if a cell table is produced")
            cb_open_exp.setChecked(bool(open_explorer))
            dlay.addWidget(cb_open_exp)

            bb = QDialogButtonBox()
            browse_btn = bb.addButton("Browse .toml...", QDialogButtonBox.ActionRole)
            run_btn = bb.addButton("Apply to Workspace", QDialogButtonBox.AcceptRole)
            bb.addButton(QDialogButtonBox.Cancel)

            def _validate_editor() -> None:
                """Live-validate edited TOML text against the active Workspace dimensions and masks."""
                try:
                    p_chk = parse_workflow_toml(editor.toPlainText())
                    warns = validate_workflow_against_workspace(p_chk, ws_dict)
                    stage_str = " -> ".join(s["type"] for s in p_chk["stages"])
                    if warns:
                        warn_label.setStyleSheet("color: #f0b429; padding: 3px 4px;")
                        warn_label.setText(f"Stages: {stage_str}\n⚠ " + "\n⚠ ".join(warns))
                    else:
                        warn_label.setStyleSheet("color: #3fb950; padding: 3px 4px;")
                        warn_label.setText(f"Ready to run {len(p_chk['stages'])} stage(s): {stage_str}")
                    run_btn.setEnabled(True)
                except Exception as exc:
                    warn_label.setStyleSheet("color: #ff6b6b; padding: 3px 4px;")
                    warn_label.setText(f"TOML error: {exc}")
                    run_btn.setEnabled(False)

            def _browse_inside() -> None:
                """Allow replacing the editor contents from another `.toml` file inside the preview dialog."""
                fp, _ = QFileDialog.getOpenFileName(dlg, "Load TOML Workflow", "", "TOML Workflows (*.toml);;All Files (*)")
                if fp:
                    with open(fp, "r", encoding="utf-8") as fh:
                        editor.setPlainText(fh.read())

            editor.textChanged.connect(_validate_editor)
            browse_btn.clicked.connect(_browse_inside)
            run_btn.clicked.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            dlay.addWidget(bb)
            _validate_editor()

            if dlg.exec_() != QDialog.Accepted:
                return None
            toml_text = editor.toPlainText()
            open_explorer = bool(cb_open_exp.isChecked())

        parsed = parse_workflow_toml(str(toml_text))
        n_stages = max(1, len(parsed["stages"]))
        wf_title = str(source_label or "Workflow")
        from ._image_tools_widgets import _setup_progress

        class _WfAbortBox:
            _abort_flag = False

        abort_box = _WfAbortBox()
        cancel_holder: Dict[str, Optional[Callable[[], None]]] = {"fn": None}

        def _invoke_cancel() -> None:
            """Trigger cancellation from either the Napari progress bar or the inline Cancel button."""
            fn = cancel_holder.get("fn")
            if fn is not None:
                fn()
            else:
                abort_box._abort_flag = True

        # Set up nested Napari activity progress bars (overall pipeline stages + inner batch/frame progress)
        pbar_overall, em_overall, _ = _setup_progress(
            abort_box,
            f"Workflow (0/{n_stages})",
            cancel_cb=_invoke_cancel,
        )
        pbar_sub, em_sub, MockTqdm = _setup_progress(
            abort_box,
            "Preparing movie",
            nest_under=pbar_overall,
        )
        em_overall.stage_signal.emit(f"Workflow (0/{n_stages})", n_stages)
        em_sub.stage_signal.emit("Preparing movie", 0)

        # Keep the inline status bar synchronized on the Qt main thread as stages and sub-steps execute
        em_overall.desc_signal.connect(lambda d: self.status_label.setText(f"{wf_title} • {d}"))
        em_sub.stage_signal.connect(lambda d, _t: self.status_label.setText(f"{wf_title} • {d}"))

        restore_dock = self._show_activity_dock()
        self.status_label.setText(f"Workflow ({wf_title}): starting {n_stages} stage(s)...")

        stage_ctx = {"prefix": f"[0/{n_stages}]"}
        overall_done = {"n": 0}

        @thread_worker
        def _replay_worker() -> Dict[str, Any]:
            """Execute all parsed `.toml` stages in a background thread while forwarding batch progress."""
            import cellstream.fft.utils as fft_utils
            import cellstream.spectral as cs_spec
            import cellstream.stft.utils as stft_utils

            orig_fft_tqdm = getattr(fft_utils, "tqdm", None)
            orig_spec_tqdm = getattr(cs_spec, "tqdm", None)
            orig_stft_tqdm = getattr(stft_utils, "tqdm", None)

            def _wrapped_tqdm(
                iterable: Any = None,
                total: Optional[int] = None,
                desc: Optional[str] = None,
                **kwargs: Any,
            ) -> Any:
                """Redirect internal `cellstream` tqdm loops into the Qt-safe sub-stage progress emitter."""
                lbl = f"{stage_ctx['prefix']} {desc}" if desc else f"{stage_ctx['prefix']} Computing batches"
                return MockTqdm(iterable=iterable, total=total, desc=lbl, **kwargs)

            fft_utils.tqdm = _wrapped_tqdm
            cs_spec.tqdm = _wrapped_tqdm
            stft_utils.tqdm = _wrapped_tqdm

            read_state = {"init": False, "last": 0}

            def _read_prog(done: int, total: int) -> None:
                """Report lazy-stream frame materialization progress and honor user cancellation."""
                if abort_box._abort_flag:
                    raise RuntimeError("Workflow replay cancelled by user.")
                if not read_state["init"]:
                    em_sub.stage_signal.emit("Reading movie frames", max(1, int(total)))
                    read_state["init"] = True
                delta = max(0, int(done) - read_state["last"])
                read_state["last"] = int(done)
                if delta > 0:
                    em_sub.update_signal.emit(delta)

            def _stage_prog(done: int, tot: int, msg: str) -> None:
                """Advance the top-level stage progress bar as each `.toml` job completes."""
                cur_n = min(int(tot), max(0, int(done)))
                stage_ctx["prefix"] = f"[{min(cur_n + 1, int(tot))}/{int(tot)}]"
                em_overall.desc_signal.emit(str(msg))
                delta = cur_n - overall_done["n"]
                if delta > 0:
                    em_overall.update_signal.emit(delta)
                    overall_done["n"] = cur_n

            def _substage_prog(desc: str, tot: int) -> None:
                """Reset the nested progress bar for a new sub-operation within the active stage."""
                em_sub.stage_signal.emit(str(desc), int(tot))

            try:
                return execute_workflow_on_workspace_data(
                    raw_movie=raw_movie,
                    acq_meta=ws_acq,
                    existing_masks=existing_masks,
                    parsed=parsed,
                    progress_cb=_stage_prog,
                    read_progress_cb=_read_prog,
                    substage_cb=_substage_prog,
                    abort_check=lambda: bool(abort_box._abort_flag),
                )
            finally:
                if orig_fft_tqdm is not None:
                    fft_utils.tqdm = orig_fft_tqdm
                if orig_spec_tqdm is not None:
                    cs_spec.tqdm = orig_spec_tqdm
                if orig_stft_tqdm is not None:
                    stft_utils.tqdm = orig_stft_tqdm

        worker = _replay_worker()

        # Convert `Load / Apply .toml` into a live `Cancel Workflow` button while the background worker runs
        orig_btn_text = self.apply_workflow_button.text()
        orig_btn_style = self.apply_workflow_button.styleSheet()

        def _cancel_workflow() -> None:
            """Set the cooperative abort flag and request worker shutdown on user cancel."""
            if abort_box._abort_flag:
                return
            abort_box._abort_flag = True
            self.apply_workflow_button.setText("Cancelling...")
            self.apply_workflow_button.setEnabled(False)
            self.status_label.setText(f"Cancelling workflow ({wf_title})...")
            worker.quit()

        cancel_holder["fn"] = _cancel_workflow

        self.apply_workflow_button.setMenu(None)
        self.apply_workflow_button.setText("Cancel Workflow")
        self.apply_workflow_button.setStyleSheet("color: #ff6b6b; font-weight: 600;")
        self.apply_workflow_button.clicked.connect(_cancel_workflow)

        def _cleanup_workflow() -> None:
            """Restore the `Load / Apply .toml` menu button and close progress bars after worker completion."""
            try:
                self.apply_workflow_button.clicked.disconnect(_cancel_workflow)
            except Exception:
                pass
            self.apply_workflow_button.setText(orig_btn_text)
            self.apply_workflow_button.setStyleSheet(orig_btn_style)
            self.apply_workflow_button.setMenu(self.apply_workflow_menu)
            self.apply_workflow_button.setEnabled(True)
            try:
                pbar_sub.close()
            except Exception:
                pass
            try:
                pbar_overall.close()
            except Exception:
                pass
            restore_dock()

        def _on_done(replay_out: dict) -> None:
            """Attach replayed stage outputs onto the active Workspace on the Qt main thread."""
            self._apply_workflow_replay_results(
                ws_item,
                ws_dict,
                replay_out,
                open_explorer=bool(open_explorer),
            )

        def _on_err(exc: Exception) -> None:
            """Report unexpected workflow execution errors unless cancelled by the user."""
            logger.error(f"Workflow replay failed: {exc}")
            self.status_label.setText(f"Workflow replay stopped: {exc}")
            if show_dialog and not abort_box._abort_flag:
                QMessageBox.critical(self, "Workflow Replay Failed", f"Could not complete workflow replay:\n{exc}")

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_err)
        worker.finished.connect(_cleanup_workflow)
        worker.start()
        return worker

    def _apply_workflow_replay_results(
        self,
        ws_item: QTreeWidgetItem,
        ws_dict: dict,
        replay_out: dict,
        *,
        open_explorer: bool = True,
    ) -> None:
        """Attach every replayed workflow stage's outputs onto `ws_item`, Napari layers, and Cell Explorer."""
        ws_acq = (ws_dict.get("_attrs") or {}).get("acquisition") or {}
        last_df = None
        last_tbl_key = "fft_cells"
        want_open_exp = False
        n_attached = 0

        for step in replay_out.get("results") or []:
            added_layers = []
            for lspec in step.get("viewer_layers") or []:
                l_data = lspec["data"]
                l_meta = dict(lspec.get("metadata") or {})
                l_kw: dict = {"name": lspec["name"], "metadata": l_meta}
                scale = self._resolve_napari_scale(l_data, l_meta.get("acquisition") or ws_acq)
                if scale is not None:
                    l_kw["scale"] = scale
                if lspec.get("kind") == "labels":
                    lyr = self.viewer.add_labels(np.asarray(l_data, dtype=np.int32), **l_kw)
                else:
                    if lspec.get("colormap"):
                        l_kw["colormap"] = lspec["colormap"]
                    lyr = self.viewer.add_image(l_data, **l_kw)
                added_layers.append(lyr)

            step_data_key = str(step.get("data_key") or "")
            if step.get("dataframe") is not None:
                tkey = str(step.get("table_key") or "fft_cells")
                ws_dict.setdefault("tables", {})[tkey] = step["dataframe"]
                last_df = step["dataframe"]
                last_tbl_key = tkey
                step_data_key = ""
                if step.get("open_explorer"):
                    want_open_exp = True

            self._attach_step_to_workspace(
                ws_item,
                ws_dict,
                label=str(step["label"]),
                summary=str(step["summary"]),
                step_type=str(step["step_type"]),
                step_name=str(step["step_name"]),
                params=dict(step.get("params") or {}),
                data_key=step_data_key,
                data_value=step["data_value"],
                kind=str(step.get("kind") or "stage"),
                overwrite_key=bool(step.get("overwrite_key", False)),
                populate_children=isinstance(step["data_value"], dict),
                new_layers=added_layers,
            )
            if step.get("masks_array") is not None:
                ws_dict["masks"] = step["masks_array"]
            n_attached += 1

        self._refresh_labels_layer_choices()
        self._refresh_workspace_summary(ws_item)
        skipped = replay_out.get("skipped") or []
        skip_msg = f" ({len(skipped)} skipped)" if skipped else ""
        self.status_label.setText(f"Applied workflow: {n_attached} step(s) added to {ws_item.text(0)}{skip_msg}")

        if open_explorer and want_open_exp and last_df is not None and len(last_df) > 0:
            self.open_cell_explorer(
                df=last_df,
                root_data=ws_dict,
                root_name=ws_item.text(0),
                table_key=last_tbl_key,
            )

    def load_linked_raw_video_for_workspace(
        self,
        ws_item: Optional[QTreeWidgetItem] = None,
        ws_dict: Optional[dict] = None,
        linked_item: Optional[QTreeWidgetItem] = None,
        file_path: Optional[str] = None,
        show_dialog: bool = True,
    ) -> Any:
        """Zero-copy lazy-stream the linked original raw movie (`.nd2`/`.tif`) for a compact `.zarr` Workspace."""
        from cellstream.io import LazyMovieStream

        # Resolve `(ws_item, ws_dict)` from whichever handle was passed by Results History or Cell Explorer
        if ws_dict is None and ws_item is not None:
            cand = self.results_dict.get(id(ws_item))
            if isinstance(cand, dict):
                ws_dict = cand
        if ws_item is None and ws_dict is not None:
            for it in self._workspace_items.values():
                if self.results_dict.get(id(it)) is ws_dict:
                    ws_item = it
                    break
        if ws_dict is None:
            ws_item, ws_dict = self._resolve_active_workspace()
        if not isinstance(ws_dict, dict):
            return None

        attrs = ws_dict.get("_attrs") if isinstance(ws_dict.get("_attrs"), dict) else {}
        acq = dict(attrs.get("acquisition") or {}) if isinstance(attrs.get("acquisition"), dict) else {}

        src_p = str(
            file_path
            or ((self.results_dict.get(id(linked_item)) or {}).get("source_path") if linked_item is not None else "")
            or attrs.get("source_path")
            or acq.get("source_path")
            or ""
        ).strip()

        # Prompt the user to locate the raw microscopy file if it was moved to another drive or directory
        if not src_p or not os.path.isfile(src_p):
            if not show_dialog:
                return None
            hint_dir = os.path.dirname(src_p) if (src_p and os.path.isdir(os.path.dirname(src_p))) else ""
            picked, _ = QFileDialog.getOpenFileName(
                self,
                f"Locate Linked Raw Video ({os.path.basename(src_p) or 'movie'})",
                hint_dir,
                "Microscopy Movies (*.nd2 *.tif *.tiff *.ome.tif *.ome.tiff *.lif *.czi);;All Files (*)",
            )
            if not picked:
                return None
            src_p = str(picked)

        try:
            # Attach the original video via `LazyMovieStream` so multi-GB recordings open without copying frames
            lazy_stream = LazyMovieStream(src_p)
            stream_acq = dict(acq)
            if hasattr(lazy_stream, "metadata") and isinstance(lazy_stream.metadata, dict):
                for mk, mv in lazy_stream.metadata.items():
                    stream_acq.setdefault(mk, mv)
            elif hasattr(lazy_stream, "metadata") and hasattr(lazy_stream.metadata, "to_dict"):
                for mk, mv in lazy_stream.metadata.to_dict().items():
                    stream_acq.setdefault(mk, mv)
            stream_acq["source_path"] = src_p

            stem = os.path.splitext(os.path.basename(os.path.normpath(src_p)))[0]
            l_meta = {"acquisition": stream_acq, "source_path": src_p, "is_lazy_stream": True}
            l_kw: dict = {"name": f"{stem} (Lazy)", "metadata": l_meta}
            scale = self._resolve_napari_scale(lazy_stream, stream_acq)
            if scale is not None:
                l_kw["scale"] = scale

            lyr = self.viewer.add_image(lazy_stream, **l_kw)
            ws_dict["raw_timeseries"] = lazy_stream
            attrs["source_path"] = src_p
            attrs["acquisition"] = stream_acq
            ws_dict["_attrs"] = attrs
            ws_id = attrs.get("workspace_id")
            if ws_id:
                self._layer_to_ws_id[id(lyr)] = ws_id

            # Convert the `raw_timeseries (linked)` placeholder row into a live `LazyStream` node in Results History
            if linked_item is None and ws_item is not None:
                for i in range(ws_item.childCount()):
                    ch = ws_item.child(i)
                    ch_val = self.results_dict.get(id(ch))
                    if ch.text(0).startswith("raw_timeseries") or (isinstance(ch_val, dict) and ch_val.get("_linked_raw_video")):
                        linked_item = ch
                        break
            if linked_item is not None:
                linked_item.setText(0, "raw_timeseries")
                shp = "x".join(map(str, lazy_stream.shape))
                linked_item.setText(1, f"LazyStream [{shp}] ({lazy_stream.dtype})")
                linked_item.setToolTip(0, f"Zero-copy LazyMovieStream:\n{src_p}")
                linked_item.setToolTip(1, f"Zero-copy LazyMovieStream:\n{src_p}")
                self.results_dict[id(linked_item)] = lazy_stream

            if self.cell_explorer is not None and self.cell_explorer.root_data is ws_dict:
                self.cell_explorer._timeseries_layer = lyr
                self.cell_explorer._update_load_video_button()

            self.status_label.setText(f"Linked raw movie loaded (zero-copy stream): {os.path.basename(src_p)}")
            return lyr
        except Exception as exc:
            logger.error(f"Could not load linked raw movie '{src_p}': {exc}")
            if show_dialog:
                from qtpy.QtWidgets import QMessageBox

                QMessageBox.critical(self, "Could Not Load Linked Video", f"Failed to stream '{src_p}':\n{exc}")
            return None

    def load_result_from_zarr(
        self,
        dir_path: Optional[str] = None,
        show_dialog: bool = True,
    ) -> Optional[Tuple[QTreeWidgetItem, Any]]:
        """Load a saved Zarr store directory (and any companion single-cell tables) into Results History."""
        # Guard against `QPushButton.clicked` passing a boolean `checked` positional argument
        if not isinstance(dir_path, (str, os.PathLike)) or not str(dir_path).strip():
            dir_path = QFileDialog.getExistingDirectory(
                self,
                "Select Zarr Store Directory",
                ""
            )
            if not dir_path:
                return None
        else:
            dir_path = str(dir_path)

        try:
            # Open the directory store (supporting both Zarr v2 and Zarr v3 layouts) and read array hierarchy
            root = zarr.open(dir_path, mode="r")
            data = self.local_load_zarr_to_dict(root)

            # Auto-discover embedded `/tables/*` or companion `.parquet` single-cell DataFrames
            if isinstance(data, dict):
                cell_tables = discover_zarr_cell_dataframes(dir_path, root, loaded_dict=data)
                for tbl_key, tbl_df in cell_tables.items():
                    data[tbl_key] = tbl_df

            norm_dir = os.path.normpath(dir_path)
            dir_name = os.path.basename(norm_dir)
            if not dir_name:
                dir_name = os.path.basename(os.path.dirname(norm_dir))

            root_name = f"Loaded_{dir_name}"

            # Register structured Zarr groups as full Workspace Sessions preserving recorded pipeline provenance
            if isinstance(data, dict):
                z_attrs = data.get("_attrs") if isinstance(data.get("_attrs"), dict) else {}
                acq_z = z_attrs.get("acquisition") if isinstance(z_attrs.get("acquisition"), dict) else {}
                src_p = str(acq_z.get("source_path") or z_attrs.get("source_path") or os.path.abspath(dir_path))
                prev_log = z_attrs.get("cellstream_pipeline_log") if isinstance(z_attrs.get("cellstream_pipeline_log"), list) else None
                root_item, data = self._register_workspace(
                    source_path=src_p,
                    raw_data=data.get("raw_timeseries"),
                    acq_meta=acq_z,
                    load_mode="Load Zarr",
                    masks_data=data.get("masks"),
                    existing_pipeline_log=prev_log,
                    zarr_disk_path=os.path.abspath(dir_path),
                    existing_dict=data,
                    title_override=root_name,
                )
            else:
                root_item = QTreeWidgetItem(self.results_tree)
                root_item.setText(0, root_name)
                root_item.setText(1, "Zarr Array")
                self.populate_tree(root_item, data)
                self.results_dict[id(root_item)] = data
                root_item.setExpanded(True)
                self.results_tree.setCurrentItem(root_item)

            if show_dialog:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.information(self, "Load Successful", f"Successfully loaded Zarr store from:\n{dir_path}")
            return root_item, data

        except Exception as e:
            logger.error(f"Error loading from zarr: {e}")
            if show_dialog:
                from qtpy.QtWidgets import QMessageBox
                QMessageBox.critical(self, "Load Failed", f"Failed to load Zarr store:\n{str(e)}")
            raise

    def delete_selected_result(self) -> None:
        """Delete the selected result (or Workspace step, updating its WYSIWYG TOML log) from tree & memory."""
        current_item = self.results_tree.currentItem()
        if current_item is None:
            from qtpy.QtWidgets import QMessageBox
            QMessageBox.warning(self, "No Selection", "Please select a result to delete.")
            return

        # When deleting a child step inside a Workspace Session, prune its stage entry from `_pipeline_log`
        parent = current_item.parent()
        ws_item_to_refresh = None
        step_meta = self._item_step_meta.pop(id(current_item), None)
        if parent is not None and step_meta is not None:
            ws_id = step_meta.get("ws_id")
            ws_item = self._workspace_items.get(ws_id)
            if ws_item is not None:
                ws_dict = self.results_dict.get(id(ws_item))
                if is_workspace_dict(ws_dict):
                    remove_workspace_step(
                        ws_dict,
                        step_id=step_meta.get("step_id") or None,
                        data_key=step_meta.get("data_key") or None,
                    )
                    ws_item_to_refresh = ws_item
        elif parent is None:
            # When deleting an entire Workspace root, remove all layer-to-workspace mappings
            root_obj = self.results_dict.get(id(current_item))
            if is_workspace_dict(root_obj):
                ws_id = (root_obj.get("_attrs") or {}).get("workspace_id")
                if ws_id:
                    self._workspace_items.pop(ws_id, None)
                    for lid in [k for k, v in self._layer_to_ws_id.items() if v == ws_id]:
                        self._layer_to_ws_id.pop(lid, None)

        data_objects: List[np.ndarray] = []

        def collect_and_remove(item: QTreeWidgetItem) -> None:
            """Recursively unbind `results_dict` references and collect deleted arrays for Napari layer cleanup."""
            item_id = id(item)
            self._item_step_meta.pop(item_id, None)
            if item_id in self.results_dict:
                obj = self.results_dict.pop(item_id)
                if isinstance(obj, (np.ndarray, torch.Tensor)):
                    if isinstance(obj, torch.Tensor):
                        data_objects.append(obj.cpu().numpy())
                    else:
                        data_objects.append(obj)
                del obj

            for i in range(item.childCount()):
                collect_and_remove(item.child(i))

        collect_and_remove(current_item)

        # Remove any Napari layers backed by the deleted arrays so underlying memory can be reclaimed
        layers_to_remove = []
        for layer in self.viewer.layers:
            if not isinstance(layer.data, np.ndarray):
                continue

            for obj in data_objects:
                if layer.data is obj or (layer.data.base is not None and layer.data.base is obj):
                    layers_to_remove.append(layer)
                    break
                elif obj.base is not None and layer.data.base is obj.base:
                    layers_to_remove.append(layer)
                    break

        for layer in layers_to_remove:
            self.viewer.layers.remove(layer)

        if parent is not None:
            parent.removeChild(current_item)
        else:
            index = self.results_tree.indexOfTopLevelItem(current_item)
            self.results_tree.takeTopLevelItem(index)

        if ws_item_to_refresh is not None:
            self._refresh_workspace_summary(ws_item_to_refresh)

        import gc
        gc.collect()

    def local_write_to_zarr(
        self,
        data: Any,
        path: str,
        chunks: Any = True,
        compressor: Any = "default",
    ) -> None:
        """Write an array, tensor, or nested dictionary to a Zarr directory store using Blosc Zstandard compression."""
        if compressor == "default":
            compressor = zarr.Blosc(cname="zstd", clevel=5, shuffle=zarr.Blosc.BITSHUFFLE)

        if isinstance(data, (torch.Tensor, np.ndarray)):
            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy()
            z = zarr.open(
                path,
                mode="w",
                shape=data.shape,
                dtype=data.dtype,
                chunks=chunks,
                compressor=compressor,
            )
            z[:] = data
        elif isinstance(data, dict):
            store = zarr.DirectoryStore(path)
            root = zarr.group(store=store, overwrite=True)
            self.local_write_dict_to_zarr_group(root, data, chunks=chunks, compressor=compressor)
        else:
            raise TypeError(f"Unsupported data type for write_to_zarr: {type(data)}")

    def local_write_dict_to_zarr_group(
        self,
        group: Any,
        d: Dict[str, Any],
        chunks: Any = True,
        compressor: Any = None,
    ) -> None:
        """Recursively serialize a Python dictionary of arrays and scalar metadata into a Zarr group."""
        for k, v in d.items():
            key = str(k)
            if isinstance(v, dict):
                subgroup = group.create_group(key)
                self.local_write_dict_to_zarr_group(subgroup, v, chunks=chunks, compressor=compressor)
            elif isinstance(v, (torch.Tensor, np.ndarray)):
                if isinstance(v, torch.Tensor):
                    v = v.detach().cpu().numpy()
                group.array(key, v, chunks=chunks, compressor=compressor)
            elif isinstance(v, (int, float, str, list, tuple)):
                group.attrs[key] = v
            else:
                try:
                    arr = np.array(v)
                    group.array(key, arr, chunks=chunks, compressor=compressor)
                except Exception:
                    print(f"Warning: Could not save key {key} of type {type(v)} to Zarr.")

    def local_load_zarr_to_dict(self, zarr_item: Any) -> Any:
        """Recursively load a Zarr v2 or v3 group or array into nested Python dictionaries and NumPy arrays."""
        if hasattr(zarr_item, "items") or hasattr(zarr_item, "members"):
            d: Dict[str, Any] = {}
            iterator = zarr_item.items() if hasattr(zarr_item, "items") else zarr_item.members()
            for name, child in iterator:
                # Skip virtual metadata keys and embedded `/tables` column groups (handled by table discovery)
                if name in ("_attrs", "tables"):
                    continue
                d[name] = self.local_load_zarr_to_dict(child)

            if hasattr(zarr_item, "attrs") and len(zarr_item.attrs) > 0:
                d["_attrs"] = {}
                for attr_key, attr_val in zarr_item.attrs.items():
                    d["_attrs"][attr_key] = attr_val

            return d

        elif hasattr(zarr_item, "shape") and hasattr(zarr_item, "dtype"):
            return np.asarray(zarr_item[...])
        else:
            return zarr_item

