"""
napari_cellstream._workflow_replay

Load, preview, validate, and replay reproducible `.toml` workflows (from disk,
from another open Workspace, or from built-in starter presets) directly onto an
active Napari Workspace Session without leaving the GUI.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore

logger = logging.getLogger(__name__)


def _load_canonical_starter_presets() -> List[Dict[str, str]]:
    """
    Load the single-source-of-truth starter `.toml` presets from `cellstream.workflows.templates`
    so `napari-cellstream`'s dropdown, `cellstream init`, and `TUTORIALS/base_cases/` stay
    strictly in sync.
    """
    try:
        from cellstream.workflows.templates import get_gui_starter_presets

        presets = get_gui_starter_presets()
        if presets:
            return presets
    except Exception as exc:
        logger.debug("Falling back to inline starter presets: %s", exc)
    return [
        {
            "id": "fm_barcodes_vocoder",
            "label": "01 - Mask-Free FM Barcodes + Phase Vocoder",
            "description": "Phase Vocoder + Spatial Lock-In -> mask-free iso-frequency FM domain segmentation -> single-cell table.",
            "toml": """# CellStream Preset: 01 - Mask-Free FM Barcodes + Phase Vocoder

[defaults]
output_mode = "compact"
carrier_channel = 0
use_gpu = true

[[jobs]]
type = "fft"
min_freq_mhz = 8.0
max_freq_mhz = 65.0
vocoder = true
lock_in = true

[[jobs]]
type = "segment_domains"
""",
        }
    ]


STARTER_WORKFLOW_PRESETS: List[Dict[str, str]] = _load_canonical_starter_presets()

_PRESET_ID_ALIASES: Dict[str, str] = {
    "fm_vocoder_autoseg": "fm_barcodes_vocoder",
    "fm_segment": "fm_barcodes_vocoder",
    "dual_phase_unmix_fixed": "dual_phase_unmix",
    "dynamic_stft_waves": "long_movie_stft_fm",
    "dynamic_cwt": "dynamic_cwt_lock_in",
    "volumetric_3d": "volumetric_3d_waves",
}


def get_starter_preset_by_id(preset_id: str) -> Optional[Dict[str, str]]:
    """Look up a built-in `.toml` starter workflow preset by its string identifier or legacy alias."""
    target = _PRESET_ID_ALIASES.get(str(preset_id).strip(), str(preset_id).strip())
    for p in STARTER_WORKFLOW_PRESETS:
        if p["id"] == target:
            return p
    return None


def parse_workflow_toml(toml_text: str) -> Dict[str, Any]:
    """
    Parse a `cellstream run` `.toml` workflow string into defaults + replayable downstream stages.
    Ignores `ingest` and `manifest` jobs (since the active GUI Workspace already supplies the movie & masks).
    """
    raw = tomllib.loads(str(toml_text or ""))
    defaults = dict(raw.get("defaults") or {})
    jobs_raw = raw.get("jobs") or []
    if not isinstance(jobs_raw, list) or len(jobs_raw) == 0:
        raise ValueError("TOML contains no [[jobs]] stages to apply.")

    stages: List[Dict[str, Any]] = []
    skipped_ingest: List[str] = []
    for idx, entry in enumerate(jobs_raw):
        if not isinstance(entry, dict):
            continue
        stype = str(entry.get("type") or "").strip().lower()
        sname = str(entry.get("name") or f"{stype}_{idx + 1}").strip()
        if stype in ("ingest", "manifest"):
            skipped_ingest.append(stype)
            continue
        params = {k: v for k, v in entry.items() if k not in ("type", "name", "input", "output")}
        # Inherit relevant top-level defaults when not overridden per-job
        if "carrier_channel" not in params and "carrier_index" not in params and "carrier_channel" in defaults:
            params["carrier_channel"] = defaults["carrier_channel"]
        if "use_gpu" not in params and "use_gpu" in defaults:
            params["use_gpu"] = defaults["use_gpu"]
        stages.append({"type": stype, "name": sname, "params": params})

    if not stages:
        raise ValueError("TOML only contains ingest/manifest steps and no downstream analysis stages to apply.")

    return {
        "defaults": defaults,
        "stages": stages,
        "skipped_ingest": skipped_ingest,
    }


def validate_workflow_against_workspace(parsed: Dict[str, Any], ws_dict: Dict[str, Any]) -> List[str]:
    """Return human-readable advisory warnings (e.g. channel index out of bounds) before running replay."""
    warnings: List[str] = []
    raw_src = ws_dict.get("processed") if ws_dict.get("processed") is not None else ws_dict.get("raw_timeseries")
    c_len = None
    if raw_src is not None and hasattr(raw_src, "shape"):
        shp = tuple(int(s) for s in raw_src.shape)
        if len(shp) == 5:
            c_len = shp[2]
        elif len(shp) == 4:
            c_len = shp[1]
        elif len(shp) == 3:
            c_len = 1

    has_masks = ws_dict.get("masks") is not None
    stages = parsed.get("stages") or []
    will_segment = any(s.get("type") == "segment_domains" for s in stages)

    if c_len is not None:
        for st in stages:
            st_type = st.get("type", "")
            p = st.get("params") or {}
            for ch_key in ("carrier_channel", "carrier_index", "readout_channel", "reg_channel", "align_to_channel"):
                if ch_key in p and p[ch_key] is not None:
                    try:
                        val = int(p[ch_key])
                        if val < 0 or val >= c_len:
                            warnings.append(
                                f"Stage '{st.get('name', st_type)}' sets {ch_key} = {val}, "
                                f"but active movie only has {c_len} channel(s) (valid: 0..{c_len - 1})."
                            )
                    except Exception:
                        pass
            if st_type == "dual_phase_unmix" and str(p.get("seat_2_source", "fixed")).lower() in ("carrier_channel", "live", "channel"):
                s2c = int(p.get("seat_2_channel", 2))
                if s2c >= c_len:
                    warnings.append(
                        f"Stage '{st.get('name')}' uses Live 2nd Carrier seat_2_channel = {s2c}, "
                        f"but active movie has {c_len} channel(s). Switch seat_2_source = \"fixed\" or adjust channel index."
                    )

    if not has_masks and not will_segment:
        if any(s.get("type") == "dual_phase_unmix" for s in stages):
            warnings.append(
                "No masks attached to this Workspace yet: `dual_phase_unmix` will output pixel maps instead of a Single-Cell table "
                "(attach masks via Masks & Aggregate -> Attach Masks or add a `segment_domains` stage for cell tables)."
            )
    return warnings


def build_single_cell_table_from_fft(
    fft_dict: Dict[str, Any],
    mask_2d: np.ndarray,
    *,
    carrier_channel: int = 0,
    spatial_weight: str = "carrier",
    min_area_px: int = 10,
    dual_phase_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Aggregate an FFT/Vocoder result dict over a 2D label mask into the canonical single-cell DataFrame
    (matching `Extract Single-Cell Data`, with optional closed-form `2 x 2` Dual-Phase Unmixing).
    """
    from cellstream.analysis import extract_single_cell_data
    from cellstream.spectral import unmix_dual_phase

    maps_3d: Dict[str, torch.Tensor] = {}
    for k, v in fft_dict.items():
        if k in ("_attrs", "mean_levels"):
            continue
        if isinstance(v, (torch.Tensor, np.ndarray)):
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
            if t.dim() == 4 and int(t.shape[0]) == 1:
                t = t[0]
            if t.dim() == 3:
                maps_3d[k] = t.float()

    if not maps_3d:
        raise ValueError("FFT result contains no 3D `(C, H, W)` feature maps to aggregate over cell masks.")

    sample_t = next(iter(maps_3d.values()))
    C_f, H_f, W_f = int(sample_t.shape[0]), int(sample_t.shape[1]), int(sample_t.shape[2])
    car_idx = min(max(0, int(carrier_channel)), max(0, C_f - 1))

    # Resize integer cell masks with nearest-neighbor sampling if FFT maps were computed on a downsampled grid
    m2d = np.asarray(mask_2d)
    if m2d.ndim == 3:
        m2d = m2d[m2d.shape[0] // 2]
    if tuple(int(s) for s in m2d.shape[-2:]) != (H_f, W_f):
        m2d = (
            torch.nn.functional.interpolate(
                torch.from_numpy(m2d.astype(np.float32))[None, None],
                size=(H_f, W_f),
                mode="nearest",
            )[0, 0]
            .long()
            .numpy()
        )
    else:
        m2d = m2d.astype(np.int64, copy=False)

    # Align temporal-mean baseline intensity map `(C, H, W)` so single-cell `% dF/F` can be computed
    mean_lvls = None
    if fft_dict.get("mean_levels") is not None:
        ml = fft_dict["mean_levels"]
        ml_t = ml if isinstance(ml, torch.Tensor) else torch.as_tensor(ml)
        ml_t = ml_t.float()
        if ml_t.dim() == 2:
            ml_t = ml_t.unsqueeze(0)
        if ml_t.dim() == 3 and int(ml_t.shape[0]) == C_f:
            if tuple(int(s) for s in ml_t.shape[-2:]) != (H_f, W_f):
                ml_t = torch.nn.functional.interpolate(ml_t.unsqueeze(0), size=(H_f, W_f), mode="area")[0]
            mean_lvls = ml_t

    full_fft_opt = None
    if (
        isinstance(fft_dict.get("full_amplitude"), (torch.Tensor, np.ndarray))
        and isinstance(fft_dict.get("phase"), (torch.Tensor, np.ndarray))
    ):
        fa = fft_dict["full_amplitude"]
        ph = fft_dict["phase"]
        fa_t = fa if isinstance(fa, torch.Tensor) else torch.as_tensor(fa)
        ph_t = ph if isinstance(ph, torch.Tensor) else torch.as_tensor(ph)
        if fa_t.dim() == 4 and ph_t.dim() == 4 and tuple(int(s) for s in fa_t.shape[-2:]) == (H_f, W_f):
            full_fft_opt = {"full_amplitude": fa_t, "phase": ph_t}

    # Pool per-pixel maps and Cartesian lock-in phasors `(X, Y)` inside each cell mask before taking magnitude
    # so out-of-phase shot noise cancels out rather than rectifying positively
    agg = extract_single_cell_data(
        {"all": torch.from_numpy(m2d.astype(np.int64))},
        maps_3d,
        mean_levels_image=mean_lvls,
        spatial_weight=str(spatial_weight),
        carrier_index=car_idx,
        full_fft_features=full_fft_opt,
    )["all"]

    # Filter out small debris fragments and compute each cell's 2D area and centroid coordinates
    n_lbls = int(next(iter(agg.values())).shape[1])
    areas = np.bincount(m2d.reshape(-1), minlength=n_lbls)
    valid_cids = [cid for cid in range(1, n_lbls) if areas[cid] >= int(min_area_px)]
    if not valid_cids:
        valid_cids = [cid for cid in range(1, n_lbls) if areas[cid] > 0]

    yy_m, xx_m = np.indices((H_f, W_f))
    sum_y = np.bincount(m2d.reshape(-1), weights=yy_m.reshape(-1), minlength=n_lbls)
    sum_x = np.bincount(m2d.reshape(-1), weights=xx_m.reshape(-1), minlength=n_lbls)

    df_cols: Dict[str, Any] = {
        "cell_id": np.array(valid_cids, dtype=np.int64),
        "area_px": areas[valid_cids].astype(np.int64),
        "centroid_y": (sum_y[valid_cids] / np.maximum(areas[valid_cids], 1)).astype(np.float32),
        "centroid_x": (sum_x[valid_cids] / np.maximum(areas[valid_cids], 1)).astype(np.float32),
    }

    key_alias = {
        "queried_amplitude": "amp",
        "amp_phys_locked": "amp",
        "amp_phys": "amp",
        "queried_z_score": "z_score",
        "z_score_locked": "z_score",
        "frequencies_mhz": "freq_mhz",
        "freq_mhz": "freq_mhz",
        "queried_phase_difference": "phase_diff_rad",
        "lock_in": "lock_in",
        "lock_in_x": "lock_in_x",
        "lock_in_y": "lock_in_y",
        "lock_in_phase": "lock_in_phase_rad",
        "levels": "mean_adu",
    }
    for raw_k, tensor in agg.items():
        if raw_k.endswith("_sd"):
            continue
        short_k = key_alias.get(raw_k, raw_k)
        arr_cn = tensor[:, valid_cids].detach().cpu().numpy().astype(np.float32)
        for c in range(arr_cn.shape[0]):
            col_k = f"ch{c}_{short_k}"
            if col_k not in df_cols:
                df_cols[col_k] = arr_cn[c]
            if raw_k == "lock_in_phase":
                df_cols[f"ch{c}_lock_in_phase_deg"] = np.rad2deg(arr_cn[c])

    # Derive carrier-normalized recruitment load (`lock_in / carrier_amp`) and percent modulation (`% dF/F`)
    car_amp_col = f"ch{car_idx}_amp"
    if car_amp_col in df_cols:
        car_denom = np.maximum(df_cols[car_amp_col], 1e-6)
        for c in range(C_f):
            if f"ch{c}_lock_in" in df_cols:
                df_cols[f"ch{c}_load"] = df_cols[f"ch{c}_lock_in"] / car_denom
            if f"ch{c}_mean_adu" in df_cols and f"ch{c}_lock_in" in df_cols:
                df_cols[f"ch{c}_pct_dFF"] = 100.0 * df_cols[f"ch{c}_lock_in"] / np.maximum(df_cols[f"ch{c}_mean_adu"], 1e-3)

    # Optionally invert the cell-pooled `(X, Y)` phasor onto two non-orthogonal phase seats (e.g. MinD 0 deg vs MinE -34 deg)
    if isinstance(dual_phase_params, dict):
        rc = min(max(0, int(dual_phase_params.get("readout_channel", 1))), max(0, C_f - 1))
        if f"ch{rc}_lock_in_x" in df_cols and f"ch{rc}_lock_in_y" in df_cols:
            lx_v = df_cols[f"ch{rc}_lock_in_x"]
            ly_v = df_cols[f"ch{rc}_lock_in_y"]
            s1_deg = float(dual_phase_params.get("seat_1_angle_deg", 0.0))
            s2_src = str(dual_phase_params.get("seat_2_source", "fixed")).strip().lower()
            if s2_src in ("carrier_channel", "live", "channel", "live 2nd carrier channel"):
                s2c = min(max(0, int(dual_phase_params.get("seat_2_channel", 2))), max(0, C_f - 1))
                if f"ch{s2c}_lock_in_x" not in df_cols:
                    raise ValueError(f"Live 2nd carrier channel {s2c} is not available in FFT lock-in outputs.")
                th2_v = np.rad2deg(np.arctan2(df_cols[f"ch{s2c}_lock_in_y"], df_cols[f"ch{s2c}_lock_in_x"])) + float(
                    dual_phase_params.get("seat_2_offset_deg", 0.0)
                )
            else:
                th2_v = float(dual_phase_params.get("seat_2_angle_deg", -34.0))

            unm = unmix_dual_phase(
                lx_v,
                ly_v,
                theta_1_deg=s1_deg,
                theta_2_deg=th2_v,
                min_sep_deg=float(dual_phase_params.get("min_sep_deg", 10.0)),
            )
            df_cols["seat_1_amp"] = unm["seat_1"]
            df_cols["seat_2_amp"] = unm["seat_2"]
            df_cols["vif"] = np.broadcast_to(unm["vif"], unm["seat_1"].shape).astype(np.float32)
            df_cols["seat_2_theta_deg"] = np.broadcast_to(unm["theta_2_deg"], unm["seat_1"].shape).astype(np.float32)
            if car_amp_col in df_cols:
                car_denom = np.maximum(df_cols[car_amp_col], 1e-6)
                df_cols["seat_1_load"] = df_cols["seat_1_amp"] / car_denom
                df_cols["seat_2_load"] = df_cols["seat_2_amp"] / car_denom
            if f"ch{rc}_mean_adu" in df_cols:
                g_denom = np.maximum(df_cols[f"ch{rc}_mean_adu"], 1e-3)
                df_cols["seat_1_pct_dFF"] = 100.0 * df_cols["seat_1_amp"] / g_denom
                df_cols["seat_2_pct_dFF"] = 100.0 * df_cols["seat_2_amp"] / g_denom

    return pd.DataFrame(df_cols)


def _parse_auto_num(val: Any, cast: Callable[[Any], Any], default: Any = "auto") -> Any:
    """Return `'auto'` for auto/blank strings, otherwise cast the parameter to `int` or `float`."""
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("", "auto"):
        return "auto"
    return cast(val)


def execute_workflow_on_workspace_data(
    *,
    raw_movie: Any,
    acq_meta: Dict[str, Any],
    existing_masks: Optional[np.ndarray],
    parsed: Dict[str, Any],
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    read_progress_cb: Optional[Callable[[int, int], None]] = None,
    substage_cb: Optional[Callable[[str, int], None]] = None,
    abort_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Execute parsed `.toml` workflow stages in memory against a Workspace's movie and masks.
    Returns a dict with `"results"` (ordered step outputs to attach to the Workspace & Napari)
    and `"skipped"` (any skipped/no-op notes).
    """
    from cellstream.compartments import segment_fm_barcodes
    from cellstream.fft import generate_fft_features, query_fft_features
    from cellstream.metadata import AcquisitionMetadata, freq_mhz_to_fft_bins
    from cellstream.registration import register_wave_safe, register_wave_safe_3d
    from cellstream.spectral import shift_channel_lag_fourier, unmix_dual_phase
    from cellstream.stft.utils import generate_stft_image_cellstreams
    from cellstream.utils import get_compute_device, normalize_dims
    from ._image_tools_widgets import materialize_layer_source

    stages: List[Dict[str, Any]] = list(parsed.get("stages") or [])
    total = len(stages)
    if progress_cb:
        progress_cb(0, max(1, total), f"Preparing movie ({total} stages)")
    if substage_cb:
        substage_cb("Reading movie frames", 0)

    img_raw = materialize_layer_source(
        raw_movie,
        downsample_by=None,
        keep_compact=True,
        progress_cb=read_progress_cb,
    )
    if abort_check and abort_check():
        raise RuntimeError("Workflow replay cancelled by user.")
    work_t = img_raw.float() if isinstance(img_raw, torch.Tensor) else torch.from_numpy(np.asarray(img_raw, dtype=np.float32))
    if work_t.dim() == 3:
        work_t = work_t.unsqueeze(1)

    cur_acq = dict(acq_meta or {})
    dt_s = float(cur_acq.get("dt_s") or (1.0 / float(cur_acq["fs_hz"]) if cur_acq.get("fs_hz") else 1.0))
    fs_hz = float(cur_acq.get("fs_hz") or (1.0 / max(dt_s, 1e-12)))
    cur_acq["dt_s"] = dt_s
    cur_acq["fs_hz"] = fs_hz

    cur_masks = np.asarray(existing_masks, dtype=np.int32) if existing_masks is not None else None
    last_fft: Optional[Dict[str, Any]] = None
    last_fft_car: int = int((parsed.get("defaults") or {}).get("carrier_channel", 0))
    last_fft_sw: str = "carrier"
    pending_fft_table: bool = False
    emitted_cell_table: bool = False
    has_later_unmix = any(s.get("type") == "dual_phase_unmix" for s in stages)

    step_results: List[Dict[str, Any]] = []
    skipped_notes: List[str] = []

    for idx, st in enumerate(stages):
        if abort_check and abort_check():
            raise RuntimeError("Workflow replay cancelled by user.")
        stype = str(st.get("type") or "").lower()
        sname = str(st.get("name") or stype)
        p = dict(st.get("params") or {})
        use_gpu = bool(p.get("use_gpu", (parsed.get("defaults") or {}).get("use_gpu", True)))
        dev = get_compute_device(use_gpu=use_gpu)
        if progress_cb:
            progress_cb(idx, max(1, total), f"Stage {idx + 1}/{total}: {sname} ({stype})")
        if substage_cb:
            substage_cb(f"[{idx + 1}/{total}] Starting {sname}", 0)

        C_len = int(work_t.shape[2] if work_t.dim() == 5 else work_t.shape[1])
        T_len = int(work_t.shape[0])

        # ---- 1. LAG ALIGN ----
        if stype == "lag_align":
            ref_ch = min(max(0, int(p.get("align_to_channel", p.get("carrier_channel", 0)))), max(0, C_len - 1))
            raw_delays = p.get("channel_delays_s")
            is_auto = raw_delays is None or (isinstance(raw_delays, str) and raw_delays.strip().lower() in ("", "auto"))
            delays = [float(x) for x in (cur_acq.get("channel_delays_s") or [])] if is_auto else [float(x) for x in raw_delays]
            if not delays or not any(abs(d - delays[min(ref_ch, len(delays) - 1)]) > 1e-6 for d in delays[:C_len]):
                skipped_notes.append(f"Skipped `{sname}` (channels already aligned / zero channel_delays_s).")
                if progress_cb:
                    progress_cb(idx + 1, max(1, total), f"Stage {idx + 1}/{total}: {sname} (already aligned)")
                continue
            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] Lag-aligning {C_len} ch", 0)
            eff_delays = list(delays[:C_len]) + [0.0] * max(0, C_len - len(delays))
            work_t = shift_channel_lag_fourier(work_t, dt_s=dt_s, channel_delays_s=eff_delays, align_to_channel=ref_ch)
            aligned_np = work_t.detach().cpu().numpy().astype(np.float32, copy=False)
            cur_acq = dict(cur_acq)
            cur_acq["channel_delays_s"] = [0.0] * C_len
            rec_params: Dict[str, Any] = {"align_to_channel": int(ref_ch)}
            if not is_auto:
                rec_params["channel_delays_s"] = [float(d) for d in eff_delays]
            step_results.append(
                {
                    "label": "Lag Aligned",
                    "summary": f"Array [{'x'.join(map(str, aligned_np.shape))}] (float32)",
                    "step_type": "lag_align",
                    "step_name": sname,
                    "params": rec_params,
                    "data_key": "processed",
                    "data_value": aligned_np,
                    "overwrite_key": True,
                    "viewer_layers": [
                        {
                            "kind": "image",
                            "name": f"{sname}_lag_aligned",
                            "data": aligned_np,
                            "colormap": "gray",
                            "metadata": {"acquisition": dict(cur_acq), "source": "lag_align", "compensated_delays_s": eff_delays},
                        }
                    ],
                }
            )

        # ---- 2. REGISTER ----
        elif stype == "register":
            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] Wave-safe registration", 0)
            rch = min(max(0, int(p.get("reg_channel", p.get("carrier_channel", 0)))), max(0, C_len - 1))
            ups = int(p.get("upsample_factor", 8))
            if work_t.dim() == 5:
                blk_s = float(p.get("temporal_block_s", 30.0))
                reg_out = register_wave_safe_3d(work_t, reg_channel=rch, dt_s=dt_s, temporal_block_s=blk_s, upsample_factor=ups)
                work_t = reg_out[0] if isinstance(reg_out, tuple) else reg_out
            else:
                blk_s_raw = p.get("temporal_block_s")
                blk_s = float(blk_s_raw) if (blk_s_raw is not None and float(blk_s_raw) > 0) else None
                reg_out = register_wave_safe(work_t, reg_channel=rch, dt_s=dt_s, temporal_block_s=blk_s, upsample_factor=ups)
                work_t = reg_out[0] if isinstance(reg_out, tuple) else reg_out
            reg_np = work_t.detach().cpu().numpy().astype(np.float32, copy=False)
            step_results.append(
                {
                    "label": "Registered Image",
                    "summary": f"Array [{'x'.join(map(str, reg_np.shape))}] (float32)",
                    "step_type": "register",
                    "step_name": sname,
                    "params": {
                        "reg_channel": int(rch),
                        "registration_mode": str(p.get("registration_mode", "WAVE_SAFE")),
                        "upsample_factor": int(ups),
                    },
                    "data_key": "processed",
                    "data_value": reg_np,
                    "overwrite_key": True,
                    "viewer_layers": [
                        {
                            "kind": "image",
                            "name": f"{sname}_registered",
                            "data": reg_np,
                            "colormap": "gray",
                            "metadata": {"acquisition": dict(cur_acq), "source": "register"},
                        }
                    ],
                }
            )

        # ---- 3. FFT / PHASE VOCODER / LOCK-IN ----
        elif stype == "fft":
            img4 = normalize_dims(work_t, 1, z_policy="max")
            car_ch = min(max(0, int(p.get("carrier_channel", p.get("carrier_index", 0)))), max(0, int(img4.shape[1]) - 1))
            # Convert physical mHz band cutoffs into discrete FFT bin indices using the camera sampling rate fs_hz
            nyq_bins = max(2, T_len // 2 + 1)
            f_lo = float(p.get("min_freq_mhz") or 0.0)
            f_hi = float(p.get("max_freq_mhz") or 0.0)
            if f_hi > 0.0:
                lo_b, hi_b = freq_mhz_to_fft_bins(f_lo if f_lo > 0 else None, f_hi, fs_hz=fs_hz, n_frames=T_len)
                min_bin_eff = max(1, min(nyq_bins - 1, int(lo_b)))
                max_bin_eff = nyq_bins if hi_b is None else max(min_bin_eff + 1, min(nyq_bins, int(hi_b)))
            else:
                min_bin_eff = max(1, min(nyq_bins - 1, int(p.get("cutoff_frequency_bin", p.get("min_bin", 2)))))
                max_bin_eff = max(min_bin_eff + 1, min(nyq_bins, int(p.get("max_bin", nyq_bins))))

            use_voc = bool(p.get("vocoder", True))
            do_lock_in = bool(p.get("lock_in", p.get("return_lock_in", True)))
            save_full = bool(p.get("save_full_spectra", False))
            norm_hist = bool(p.get("normalize_histogram", False))
            det_deg = int(p.get("detrend_degree", 1))
            win_mode = str(p.get("window", "hann"))
            pm = str(p.get("phase_mode", "dual_phase"))
            p_off_deg = float(p.get("phase_offset_deg", 0.0))
            sw_val = str(p.get("spatial_weight", "carrier"))
            li_smooth_px = float(p.get("lock_in_smooth_px", 0.0) or 0.0)

            meta_obj = None
            try:
                meta_obj = AcquisitionMetadata.from_dict(cur_acq)
            except Exception:
                meta_obj = None
            sampling = {"fs": fs_hz, "N": T_len}

            feat_dict: Dict[str, Any] = {}
            if save_full or not use_voc:
                feat_list = ["full_amplitude", "phase", "z_score"]
                feat_dict = generate_fft_features(
                    img4,
                    normalize_histogram=norm_hist,
                    max_bin=max_bin_eff,
                    batch_size="auto",
                    fft_features_to_process=feat_list,
                    device=dev,
                    detrend_degree=det_deg if det_deg > 0 else None,
                    window=None if win_mode.lower() in ("", "none") else win_mode.lower(),
                    sampling=sampling,
                    metadata=meta_obj,
                )

            seed_fft = feat_dict if feat_dict else {
                "full_amplitude": torch.zeros((max_bin_eff, int(img4.shape[1]), 1, 1)),
                "_attrs": {"n_frames": T_len},
            }
            if substage_cb:
                substage_cb(
                    f"[{idx + 1}/{total}] {'Phase Vocoder & Lock-In' if use_voc else 'Querying FFT peaks'}",
                    0,
                )
            queried = query_fft_features(
                seed_fft,
                cutoff_frequency_bin=min_bin_eff,
                carrier_index=car_ch,
                sampling=sampling,
                peak_method="z_score" if "z_score" in seed_fft else "full_amplitude",
                fft_features_to_process=["full_amplitude", "z_score", "phase"],
                vocoder=use_voc,
                return_lock_in=do_lock_in,
                phase_mode=pm,
                phase_offset_deg=p_off_deg,
                lock_in_smooth_px=li_smooth_px,
                return_lock_in_phase=do_lock_in,
                image=img4 if use_voc else None,
                min_freq_mhz=f_lo if f_lo > 0.0 else None,
                max_freq_mhz=f_hi if f_hi > 0.0 else None,
                detrend_degree=det_deg if det_deg > 0 else 1,
                window_mode="hann" if win_mode.lower() in ("", "none") else win_mode.lower(),
                compensate_channel_delays=True,
                metadata=meta_obj,
                device=dev,
                batch_size="auto",
            )

            out_fft: Dict[str, Any] = {}
            for k, v in queried.items():
                if k != "_attrs":
                    out_fft[k] = v
            if save_full:
                for k, v in feat_dict.items():
                    if k != "_attrs" and k not in out_fft:
                        out_fft[k] = v
            out_fft["mean_levels"] = img4.float().mean(dim=0).cpu()
            attrs = dict(queried.get("_attrs") or {})
            attrs.update(
                {
                    "job_type": "fft_vocoder" if use_voc else "fft",
                    "min_bin": min_bin_eff,
                    "max_bin": max_bin_eff,
                    "min_freq_mhz": f_lo,
                    "max_freq_mhz": f_hi,
                    "detrend_degree": det_deg,
                    "window": win_mode,
                    "normalize_histogram": norm_hist,
                    "return_full_spectra": save_full,
                    "carrier_index": car_ch,
                    "vocoder": use_voc,
                    "return_lock_in": do_lock_in,
                    "phase_mode": pm,
                    "phase_offset_deg": p_off_deg,
                    "lock_in_smooth_px": li_smooth_px,
                    "use_gpu": use_gpu,
                    "acquisition": dict(cur_acq),
                }
            )
            out_fft["_attrs"] = attrs
            last_fft = out_fft
            last_fft_car = car_ch
            last_fft_sw = sw_val

            skip_v = {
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
            v_layers = []
            for k, v in out_fft.items():
                if k in skip_v or not isinstance(v, (torch.Tensor, np.ndarray)):
                    continue
                arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                cmap = "turbo" if k in ("frequencies_mhz", "freq_mhz") else ("twilight" if "phase" in k else ("magma" if k in ("lock_in", "queried_amplitude") else "gray"))
                v_layers.append(
                    {
                        "kind": "image",
                        "name": f"FFT_{k}",
                        "data": arr,
                        "colormap": cmap,
                        "metadata": {"source": "fft", "feature": k, "acquisition": dict(cur_acq)},
                    }
                )

            tag = "Vocoder" if use_voc else ("LockIn" if do_lock_in else "Result")
            n_k = sum(1 for k in out_fft if k != "_attrs")
            rec_p = dict(p)
            rec_p["carrier_channel"] = car_ch
            step_results.append(
                {
                    "label": f"FFT_{tag}",
                    "summary": f"Dict ({n_k} keys)",
                    "step_type": "fft",
                    "step_name": sname,
                    "params": rec_p,
                    "data_key": "fft",
                    "data_value": out_fft,
                    "overwrite_key": False,
                    "viewer_layers": v_layers,
                }
            )

            want_tbl = bool(p.get("save_cell_table", True))
            if want_tbl and cur_masks is not None and not has_later_unmix:
                if substage_cb:
                    substage_cb(f"[{idx + 1}/{total}] Single-cell aggregation", 0)
                df_cells = build_single_cell_table_from_fft(
                    out_fft, cur_masks, carrier_channel=car_ch, spatial_weight=sw_val
                )
                emitted_cell_table = True
                step_results.append(
                    {
                        "label": f"SingleCell_FFT ({sname})",
                        "summary": f"DataFrame {df_cells.shape}",
                        "step_type": "note",
                        "step_name": "extract_single_cell_table",
                        "kind": "note",
                        "params": {"spatial_weight": sw_val},
                        "data_key": "tables",
                        "table_key": "fft_cells",
                        "data_value": df_cells,
                        "dataframe": df_cells,
                        "open_explorer": True,
                        "viewer_layers": [],
                    }
                )
            elif want_tbl and cur_masks is None:
                pending_fft_table = True

        # ---- 4. SEGMENT DOMAINS (FM AUTO-SEGMENT) ----
        elif stype == "segment_domains":
            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] FM auto-segmentation", 0)
            img4 = normalize_dims(work_t, 1, z_policy="max")
            car_ch = min(max(0, int(p.get("carrier_channel", last_fft_car))), max(0, int(img4.shape[1]) - 1))
            px_um = (cur_acq.get("voxel_um") or {}).get("x")
            f_lo = float(p["min_freq_mhz"]) if p.get("min_freq_mhz") else None
            f_hi = float(p["max_freq_mhz"]) if p.get("max_freq_mhz") else None
            labels_np, seg_info = segment_fm_barcodes(
                img4,
                carrier_channel=car_ch,
                dt_s=dt_s,
                min_freq_mhz=f_lo,
                max_freq_mhz=f_hi,
                pixel_um=float(px_um) if px_um else None,
                z_thresh=_parse_auto_num(p.get("z_thresh", "auto"), float, "auto"),
                freq_cliff_mhz=_parse_auto_num(p.get("freq_cliff_mhz", "auto"), float, "auto"),
                min_area_px=_parse_auto_num(p.get("min_area_px", "auto"), int, "auto"),
                min_object_radius_px=float(p.get("min_object_radius_px", 0.0)),
                fill_holes=bool(p.get("fill_holes", True)),
                acquisition_metadata=cur_acq,
                device=str(dev),
                return_features=True,
            )
            labels_i32 = np.asarray(labels_np, dtype=np.int32)
            cur_masks = labels_i32
            n_cells = int(np.sum(np.unique(labels_i32) > 0))
            seg_dict: Dict[str, Any] = {"labels": labels_i32}
            if isinstance(seg_info, dict):
                for mk in ("freq_mhz", "z_score"):
                    if mk in seg_info and seg_info[mk] is not None:
                        seg_dict[mk] = np.asarray(seg_info[mk], dtype=np.float32)
            seg_dict["_attrs"] = {"job_type": "segment_domains", "n_cells": n_cells, "acquisition": dict(cur_acq)}
            step_results.append(
                {
                    "label": f"FM Auto-Segment ({n_cells} cells)",
                    "summary": f"Labels [{'x'.join(map(str, labels_i32.shape))}] ({n_cells} cells)",
                    "step_type": "segment_domains",
                    "step_name": sname,
                    "params": dict(p),
                    "data_key": "segment_domains",
                    "data_value": seg_dict,
                    "masks_array": labels_i32,
                    "overwrite_key": False,
                    "viewer_layers": [
                        {
                            "kind": "labels",
                            "name": f"FM_Auto_Masks_{sname}",
                            "data": labels_i32,
                            "metadata": {"source": "segment_domains", "acquisition": dict(cur_acq)},
                        }
                    ],
                }
            )
            if pending_fft_table and last_fft is not None and not has_later_unmix:
                if substage_cb:
                    substage_cb(f"[{idx + 1}/{total}] Single-cell aggregation", 0)
                df_cells = build_single_cell_table_from_fft(
                    last_fft, cur_masks, carrier_channel=last_fft_car, spatial_weight=last_fft_sw
                )
                emitted_cell_table = True
                pending_fft_table = False
                step_results.append(
                    {
                        "label": "SingleCell_FFT (Auto-Masked)",
                        "summary": f"DataFrame {df_cells.shape}",
                        "step_type": "note",
                        "step_name": "extract_single_cell_table",
                        "kind": "note",
                        "params": {"spatial_weight": last_fft_sw},
                        "data_key": "tables",
                        "table_key": "fft_cells",
                        "data_value": df_cells,
                        "dataframe": df_cells,
                        "open_explorer": True,
                        "viewer_layers": [],
                    }
                )

        # ---- 5. DUAL-PHASE UNMIX ----
        elif stype == "dual_phase_unmix":
            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] 2x2 Dual-Phase unmix", 0)
            if last_fft is None or "lock_in_x" not in last_fft or "lock_in_y" not in last_fft:
                raise ValueError("Stage `dual_phase_unmix` requires a preceding `fft` stage with `lock_in = true`.")
            if cur_masks is not None:
                df_dp = build_single_cell_table_from_fft(
                    last_fft,
                    cur_masks,
                    carrier_channel=last_fft_car,
                    spatial_weight=last_fft_sw,
                    dual_phase_params=p,
                )
                emitted_cell_table = True
                step_results.append(
                    {
                        "label": f"SingleCell_DualPhase ({sname})",
                        "summary": f"DataFrame {df_dp.shape}",
                        "step_type": "dual_phase_unmix",
                        "step_name": sname,
                        "params": dict(p),
                        "data_key": "tables",
                        "table_key": "fft_cells",
                        "data_value": df_dp,
                        "dataframe": df_dp,
                        "open_explorer": True,
                        "viewer_layers": [],
                    }
                )
            else:
                lx = last_fft.get("lock_in_x_smooth", last_fft["lock_in_x"])
                ly = last_fft.get("lock_in_y_smooth", last_fft["lock_in_y"])
                lx_np = lx.detach().cpu().numpy() if isinstance(lx, torch.Tensor) else np.asarray(lx)
                ly_np = ly.detach().cpu().numpy() if isinstance(ly, torch.Tensor) else np.asarray(ly)
                rc = min(max(0, int(p.get("readout_channel", 1))), lx_np.shape[0] - 1)
                s1_deg = float(p.get("seat_1_angle_deg", 0.0))
                s2_src = str(p.get("seat_2_source", "fixed")).lower()
                if s2_src in ("carrier_channel", "live", "channel"):
                    s2c = min(max(0, int(p.get("seat_2_channel", 2))), lx_np.shape[0] - 1)
                    th2 = np.rad2deg(np.arctan2(ly_np[s2c], lx_np[s2c])) + float(p.get("seat_2_offset_deg", 0.0))
                else:
                    th2 = float(p.get("seat_2_angle_deg", -34.0))
                unm = unmix_dual_phase(lx_np[rc], ly_np[rc], theta_1_deg=s1_deg, theta_2_deg=th2)
                dp_dict = {
                    "Unmixed_Seat1": unm["seat_1"],
                    "Unmixed_Seat2": unm["seat_2"],
                    "Unmixed_VIF": unm["vif"],
                    "_attrs": {"job_type": "dual_phase_unmix", "acquisition": dict(cur_acq), **p},
                }
                step_results.append(
                    {
                        "label": "Dual-Phase Unmix (Pixels)",
                        "summary": "Dict (3 items)",
                        "step_type": "dual_phase_unmix",
                        "step_name": sname,
                        "params": dict(p),
                        "data_key": "dual_phase",
                        "data_value": dp_dict,
                        "overwrite_key": False,
                        "viewer_layers": [
                            {"kind": "image", "name": f"Unmixed_Seat1_ch{rc}", "data": unm["seat_1"], "colormap": "magma", "metadata": {"acquisition": dict(cur_acq)}},
                            {"kind": "image", "name": f"Unmixed_Seat2_ch{rc}", "data": unm["seat_2"], "colormap": "viridis", "metadata": {"acquisition": dict(cur_acq)}},
                        ],
                    }
                )

        # ---- 6. STFT ----
        elif stype == "stft":
            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] Computing Dynamic STFT", 0)
            img4 = normalize_dims(work_t, 1, z_policy="max")
            car_ch = min(max(0, int(p.get("carrier_channel", 0))), max(0, int(img4.shape[1]) - 1))
            n_fft = int(p.get("n_fft", min(128, max(16, T_len // 2))))
            hop = int(p.get("hop_length", 4))
            det_w = int(p.get("detrend_window", 15))
            f_lo = float(p.get("min_freq_mhz") or 8.0)
            f_hi = float(p.get("max_freq_mhz") or 65.0)
            lo_b, hi_b = freq_mhz_to_fft_bins(f_lo, f_hi, fs_hz=fs_hz, n_frames=n_fft)
            nyq_stft = max(2, n_fft // 2 + 1)
            min_b = max(1, min(nyq_stft - 1, int(lo_b)))
            max_b = nyq_stft if hi_b is None else max(min_b + 1, min(nyq_stft, int(hi_b)))
            do_li = bool(p.get("return_lock_in", p.get("lock_in", False)))
            ch_outs = ["amp", "freq", "z_score"] + (["lock_in"] if do_li else [])
            stft_res = generate_stft_image_cellstreams(
                img=img4,
                n_fft=n_fft,
                hop_length=hop,
                detrend_window=det_w if det_w > 0 else None,
                freq_unit="mhz",
                min_bin=min_b,
                max_bin=max_b,
                blocks="auto",
                use_gpu=use_gpu,
                downsample_by=None,
                normalize_histogram=bool(p.get("normalize_histogram", False)),
                mean_center=bool(p.get("mean_center", True)),
                carrier_channel=car_ch,
                channel_outputs=ch_outs,
                sampling={"fs": fs_hz, "N": T_len},
                phase_mode=str(p.get("phase_mode", "dual_phase")),
                phase_offset_deg=float(p.get("phase_offset_deg", 0.0)),
                lock_in_smooth_frames=int(p.get("lock_in_smooth_frames", 3)),
                lock_in_smooth_px=float(p.get("lock_in_smooth_px", 0.0) or 0.0),
                channel_delays_s=list(cur_acq.get("channel_delays_s") or []) or None,
            )
            n_ch = sum(1 for k in stft_res if k != "_attrs")
            v_layers = []
            # Stack amp/freq/lock_in across channels cleanly as (T_out, C, Y, X)
            for feat in ("freq", "amp", "lock_in"):
                ch_arrs = []
                for c_k in sorted(k for k in stft_res if k != "_attrs" and isinstance(stft_res[k], dict)):
                    if feat in stft_res[c_k]:
                        a = stft_res[c_k][feat]
                        ch_arrs.append(a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a))
                if ch_arrs:
                    stk = np.stack(ch_arrs, axis=1)
                    if stk.ndim == 5 and stk.shape[2] == 1:
                        stk = stk[:, :, 0]
                    v_layers.append(
                        {
                            "kind": "image",
                            "name": f"STFT_{feat}",
                            "data": stk,
                            "colormap": "turbo" if feat == "freq" else "magma",
                            "metadata": {"source": "stft", "feature": feat, "acquisition": dict(cur_acq)},
                        }
                    )
            step_results.append(
                {
                    "label": f"STFT_Result (n_fft={n_fft})",
                    "summary": f"Dict ({n_ch} channels)",
                    "step_type": "stft",
                    "step_name": sname,
                    "params": dict(p),
                    "data_key": "stft",
                    "data_value": stft_res,
                    "overwrite_key": False,
                    "viewer_layers": v_layers,
                }
            )

        # ---- 7. CWT (Time-Resolved Wavelets + Optional Lock-In & Split-At) ----
        elif stype == "cwt":
            import ast
            from cellstream.cwt import generate_cwt_image_cellstreams
            from cellstream.metadata import freq_mhz_to_cwt_scales

            if substage_cb:
                substage_cb(f"[{idx + 1}/{total}] Computing Time-Resolved CWT", 0)
            img4 = normalize_dims(work_t, 1, z_policy="max")
            n_ch_c = int(img4.shape[1])
            car_ch = min(max(0, int(p.get("carrier_channel", 0))), max(0, n_ch_c - 1))
            wavelet_arg = p.get("wavelet", "gmw")
            if isinstance(wavelet_arg, str) and wavelet_arg.strip().startswith("("):
                try:
                    wavelet_arg = ast.literal_eval(wavelet_arg)
                except Exception:
                    pass
            nv_val = int(p.get("nv", 32))
            f_lo = p.get("min_freq_mhz")
            f_hi = p.get("max_freq_mhz")
            if f_lo is not None or f_hi is not None:
                min_s, max_s = freq_mhz_to_cwt_scales(
                    min_freq_mhz=float(f_lo) if f_lo is not None else None,
                    max_freq_mhz=float(f_hi) if f_hi is not None else None,
                    fs_hz=fs_hz,
                    n_frames=T_len,
                    wavelet=wavelet_arg,
                    nv=nv_val,
                )
                freq_u = str(p.get("freq_unit", "mhz"))
            else:
                min_s = int(p.get("min_scale", 80))
                max_s = int(p.get("max_scale", 180))
                freq_u = str(p.get("freq_unit", "hz"))

            do_li = bool(p.get("return_lock_in", p.get("lock_in", False)))
            ch_outs: Dict[int, List[str]] = {}
            for ch_i in range(n_ch_c):
                feats = ["amp", "freq", "z_score"] if ch_i == car_ch else ["amp", "z_score"]
                if do_li:
                    for lk in ("lock_in", "lock_in_x", "lock_in_y", "lock_in_phase"):
                        if lk not in feats:
                            feats.append(lk)
                ch_outs[ch_i] = feats

            split_at_val = p.get("split_at", p.get("split_at_frame"))
            if isinstance(split_at_val, (int, float)) and int(split_at_val) <= 0:
                split_at_val = None
            det_w = p.get("detrend_window")
            det_w_eff = int(det_w) if (det_w is not None and int(det_w) > 0) else None

            cwt_res = generate_cwt_image_cellstreams(
                img=img4,
                min_scale=int(min_s),
                max_scale=int(max_s),
                num_filter_banks=int(p.get("num_filter_banks", 1)),
                blocks=p.get("blocks", "auto"),
                use_gpu=use_gpu,
                downsample_by=None,
                temporal_stride=int(p.get("temporal_stride", 1)),
                detrend_window=det_w_eff,
                normalize_histogram=bool(p.get("normalize_histogram", not do_li)),
                mean_center=bool(p.get("mean_center", do_li)),
                carrier_channel=car_ch,
                channel_outputs=ch_outs,
                sampling={"fs": fs_hz, "N": T_len},
                freq_unit=freq_u,
                wavelet=wavelet_arg,
                nv=nv_val,
                split_at=split_at_val,
                phase_mode=str(p.get("phase_mode", "dual_phase")),
                phase_offset_deg=float(p.get("phase_offset_deg", 0.0)),
                lock_in_smooth_frames=int(p.get("lock_in_smooth_frames", 5)),
                lock_in_smooth_px=float(p.get("lock_in_smooth_px", 0.0) or 0.0),
                channel_delays_s=list(cur_acq.get("channel_delays_s") or []) or None,
            )
            n_ch_out = sum(1 for k in cwt_res if k != "_attrs")
            v_layers = []
            for feat in ("freq", "amp", "lock_in", "z_score"):
                ch_arrs = []
                for c_k in sorted(k for k in cwt_res if k != "_attrs" and isinstance(cwt_res[k], dict)):
                    if feat in cwt_res[c_k]:
                        a = cwt_res[c_k][feat]
                        ch_arrs.append(a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a))
                if ch_arrs:
                    stk = np.stack(ch_arrs, axis=1)
                    if stk.ndim == 5 and stk.shape[2] == 1:
                        stk = stk[:, :, 0]
                    v_layers.append(
                        {
                            "kind": "image",
                            "name": f"CWT_{feat}",
                            "data": stk,
                            "colormap": "turbo" if feat == "freq" else "magma",
                            "metadata": {"source": "cwt", "feature": feat, "acquisition": dict(cur_acq)},
                        }
                    )
            step_results.append(
                {
                    "label": "CWT_Result",
                    "summary": f"Dict ({n_ch_out} channels)",
                    "step_type": "cwt",
                    "step_name": sname,
                    "params": dict(p),
                    "data_key": "cwt",
                    "data_value": cwt_res,
                    "overwrite_key": False,
                    "viewer_layers": v_layers,
                }
            )

        else:
            skipped_notes.append(f"Skipped CLI-only / unsupported GUI stage `{sname}` (`type = {stype}`).")

        if progress_cb:
            progress_cb(idx + 1, max(1, total), f"Finished {idx + 1}/{total}: {sname}")

    if progress_cb:
        progress_cb(max(1, total), max(1, total), "Workflow replay complete.")

    return {
        "results": step_results,
        "skipped": skipped_notes,
        "emitted_cell_table": emitted_cell_table,
    }
