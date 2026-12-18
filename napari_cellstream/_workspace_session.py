"""
napari_cellstream._workspace_session

Zarr-structured Workspace Session manager, WYSIWYG provenance log,
unified Zarr writer (with optional raw-timeseries pruning), and full-chain
`cellstream run` `.toml` pipeline serializer.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import zarr


FULL_SPECTRA_4D_KEYS = frozenset({"full_amplitude", "normalized_amplitude", "phase", "z_score"})


def _toml_val(val: Any) -> str:
    """Serialize a Python scalar or list cleanly as a TOML literal."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return "0.0" if not np.isfinite(f) else repr(f)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in val) + "]"
    s = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def is_workspace_dict(obj: Any) -> bool:
    """Return True if `obj` is a Workspace Session dictionary."""
    if not isinstance(obj, dict):
        return False
    attrs = obj.get("_attrs")
    if isinstance(attrs, dict) and attrs.get("is_workspace"):
        return True
    return isinstance(obj.get("_pipeline_log"), list)


def new_step_id() -> str:
    """Generate a compact 10-character identifier for a pipeline provenance step."""
    return uuid.uuid4().hex[:10]


def create_workspace_dict(
    *,
    source_path: str,
    raw_data: Any,
    acquisition: Optional[Dict[str, Any]] = None,
    load_mode: str = "Auto",
    z_policy: str = "max",
    masks_path: Optional[str] = None,
    masks_data: Optional[Any] = None,
    existing_pipeline_log: Optional[List[Dict[str, Any]]] = None,
    zarr_disk_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an in-memory Zarr-structured Workspace Session dict rooted at an `ingest` step."""
    ws_id = uuid.uuid4().hex[:12]
    acq = dict(acquisition or {})
    if source_path and not acq.get("source_path"):
        acq["source_path"] = str(source_path)

    # Keep all Z-planes intact for 3D volumetric / SPIM datasets; default 2D movies to max-Z projection
    is_3d = int((acq.get("sizes") or {}).get("Z", 1) or 1) > 1 or str(load_mode) == "3D / SPIM"
    eff_z = "keep" if (is_3d and str(z_policy).lower() != "max") else str(z_policy or ("keep" if is_3d else "max"))

    ingest_params: Dict[str, Any] = {
        "images": str(source_path or "input_movie.tif"),
        "z_policy": eff_z,
    }
    if masks_path:
        ingest_params["masks"] = str(masks_path)

    if existing_pipeline_log and isinstance(existing_pipeline_log, list) and len(existing_pipeline_log) > 0:
        pipeline_log = []
        for entry in existing_pipeline_log:
            if isinstance(entry, dict):
                e = dict(entry)
                e.setdefault("step_id", new_step_id())
                e.setdefault("kind", "stage")
                pipeline_log.append(e)
    else:
        pipeline_log = [
            {
                "step_id": new_step_id(),
                "type": "ingest",
                "name": "ingest_movie",
                "kind": "stage",
                "data_key": "raw_timeseries",
                "params": ingest_params,
            }
        ]

    ws: Dict[str, Any] = {}
    if raw_data is not None:
        ws["raw_timeseries"] = raw_data
    if masks_data is not None:
        ws["masks"] = masks_data

    ws["_pipeline_log"] = pipeline_log
    ws["_attrs"] = {
        "is_workspace": True,
        "workspace_id": ws_id,
        "source_path": str(source_path or ""),
        "load_mode": str(load_mode),
        "zarr_disk_path": str(zarr_disk_path) if zarr_disk_path else "",
        "acquisition": acq,
        "cellstream_pipeline_log": _sanitize_log_for_attrs(pipeline_log),
    }
    return ws


def _sanitize_log_for_attrs(log: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Make a JSON/Zarr-attrs-safe copy of `_pipeline_log`."""
    out: List[Dict[str, Any]] = []
    for st in log:
        if not isinstance(st, dict):
            continue
        clean_params: Dict[str, Any] = {}
        for k, v in (st.get("params") or {}).items():
            if isinstance(v, (bool, int, float, str)):
                clean_params[str(k)] = v
            elif isinstance(v, (np.integer,)):
                clean_params[str(k)] = int(v)
            elif isinstance(v, (np.floating,)):
                clean_params[str(k)] = float(v)
            elif isinstance(v, (list, tuple)):
                clean_params[str(k)] = [
                    int(x) if isinstance(x, np.integer) else (float(x) if isinstance(x, np.floating) else x)
                    for x in v
                    if isinstance(x, (bool, int, float, str, np.integer, np.floating))
                ]
        out.append(
            {
                "step_id": str(st.get("step_id") or new_step_id()),
                "type": str(st.get("type") or "custom"),
                "name": str(st.get("name") or st.get("type") or "step"),
                "kind": str(st.get("kind") or "stage"),
                "data_key": str(st.get("data_key") or ""),
                "params": clean_params,
            }
        )
    return out


def sync_workspace_attrs(ws: Dict[str, Any]) -> None:
    """Keep `ws['_attrs']['cellstream_pipeline_log']` synchronized with `ws['_pipeline_log']`."""
    if not isinstance(ws, dict):
        return
    attrs = ws.setdefault("_attrs", {})
    if isinstance(attrs, dict):
        attrs["is_workspace"] = True
        attrs["cellstream_pipeline_log"] = _sanitize_log_for_attrs(ws.get("_pipeline_log") or [])


def next_unique_data_key(ws: Dict[str, Any], base_key: str, *, overwrite: bool = False) -> str:
    """Return `base_key` if free (or `overwrite=True`), otherwise `base_key_2`, `base_key_3`, ..."""
    if overwrite or base_key not in ws:
        return base_key
    idx = 2
    while f"{base_key}_{idx}" in ws:
        idx += 1
    return f"{base_key}_{idx}"


def attach_external_mask_to_workspace(
    ws: Dict[str, Any],
    mask_data: Any,
    mask_path: Optional[str] = None,
    *,
    mask_layer_name: Optional[str] = None,
) -> str:
    """Attach a Napari Labels mask array to `ws['masks']` and bind its file path onto the `ingest` step."""
    ws["masks"] = mask_data
    log = ws.setdefault("_pipeline_log", [])
    if mask_path:
        for st in log:
            if isinstance(st, dict) and str(st.get("type", "")).lower() == "ingest":
                st.setdefault("params", {})["masks"] = str(mask_path)
                break
        ws.setdefault("_attrs", {})["masks_source_path"] = str(mask_path)
    if mask_layer_name:
        ws.setdefault("_attrs", {})["masks_layer_name"] = str(mask_layer_name)
    sync_workspace_attrs(ws)
    return "masks"


def append_workspace_step(
    ws: Dict[str, Any],
    *,
    step_type: str,
    name: str,
    params: Optional[Dict[str, Any]] = None,
    kind: str = "stage",
    data_key: Optional[str] = None,
    data_value: Any = None,
    overwrite_key: bool = False,
) -> Tuple[str, str]:
    """
    Append an ordered provenance step to `ws['_pipeline_log']` and store optional data under `ws[resolved_key]`.

    Returns `(step_id, resolved_data_key)`.
    """
    sid = new_step_id()
    resolved_key = ""
    if data_key:
        resolved_key = next_unique_data_key(ws, data_key, overwrite=overwrite_key)
        if data_value is not None:
            ws[resolved_key] = data_value

    step_rec: Dict[str, Any] = {
        "step_id": sid,
        "type": str(step_type),
        "name": str(name or step_type),
        "kind": str(kind),
        "data_key": resolved_key,
        "params": dict(params or {}),
    }
    ws.setdefault("_pipeline_log", []).append(step_rec)
    sync_workspace_attrs(ws)
    return sid, resolved_key


def remove_workspace_step(
    ws: Dict[str, Any],
    *,
    step_id: Optional[str] = None,
    data_key: Optional[str] = None,
) -> bool:
    """
    WYSIWYG deletion: remove a step from `ws['_pipeline_log']` and its associated entry from `ws`.
    Returns True if anything was removed.
    """
    if not isinstance(ws, dict):
        return False
    removed = False
    log = ws.get("_pipeline_log")
    if isinstance(log, list):
        new_log = []
        for st in log:
            if not isinstance(st, dict):
                continue
            match_id = bool(step_id and st.get("step_id") == step_id)
            match_key = bool(data_key and not step_id and st.get("data_key") == data_key and st.get("type") != "ingest")
            if match_id or match_key:
                removed = True
                if not data_key and st.get("data_key"):
                    data_key = str(st.get("data_key"))
                continue
            new_log.append(st)
        ws["_pipeline_log"] = new_log

    if data_key and data_key in ws and data_key not in ("_attrs", "_pipeline_log"):
        ws.pop(data_key, None)
        removed = True

    if data_key == "masks":
        # If user trashed the masks node, remove external masks binding from ingest
        for st in ws.get("_pipeline_log") or []:
            if isinstance(st, dict) and str(st.get("type", "")).lower() == "ingest":
                (st.get("params") or {}).pop("masks", None)
        (ws.get("_attrs") or {}).pop("masks_source_path", None)

    if removed:
        sync_workspace_attrs(ws)
    return removed


def _resolve_export_output_mode(
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
) -> str:
    """Normalize export verbosity flags into canonical `'compact'`, `'tables'`, or `'full'` modes."""
    if output_mode is not None and str(output_mode).strip():
        m = str(output_mode).strip().lower()
        if m in ("compact", "tables", "full"):
            return m
        if m in ("tables_only", "flat", "minimal", "none"):
            return "tables"
    if keep_raw_timeseries is not None:
        return "full" if bool(keep_raw_timeseries) else "compact"
    return "compact"


# Implicit canonical defaults pruned from minimal `.toml` exports unless overridden
_CANONICAL_STAGE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "ingest": {
        "z_policy": "max",
        "t_stride": 1,
        "pool_xy": 1,
        "auto_crop_tissue": False,
        "normalize_histogram": False,
        "mean_center": False,
    },
    "lag_align": {
        "channel_delays_s": "auto",
    },
    "register": {
        "registration_mode": "WAVE_SAFE",
        "upsample_factor": 8,
        "suppress_col_fpn": True,
        "smooth_sigma_frames": 2.0,
        "drift_threshold_px": 0.0,
        "drift_threshold_vox": 0.0,
    },
    "fft": {
        "process_full_field": True,
        "save_full_spectra": False,
        "save_cell_table": True,
        "channel_names": "auto",
        "phase_mode": "dual_phase",
        "spatial_weight": "carrier",
        "phase_offset_deg": 0.0,
        "lock_in_smooth_px": 0.0,
    },
    "cwt": {
        "process_full_field": True,
        "save_cell_table": True,
        "num_filter_banks": 1,
        "blocks": "auto",
        "bank_method": "max_pool",
        "temporal_stride": 1,
        "phase_mode": "dual_phase",
        "spatial_weight": "carrier",
        "compensate_channel_delays": True,
        "lock_in_smooth_frames": 5,
        "lock_in_smooth_px": 0.0,
    },
    "stft": {
        "num_filter_banks": 1,
        "blocks": "auto",
        "mean_center": True,
        "normalize_histogram": False,
        "phase_mode": "dual_phase",
        "phase_offset_deg": 0.0,
        "compensate_channel_delays": True,
        "lock_in_smooth_frames": 3,
        "lock_in_smooth_px": 0.0,
    },
    "segment_domains": {
        "segment_method": "isofreq",
        "z_thresh": "auto",
        "freq_cliff_mhz": "auto",
        "min_area_px": "auto",
        "fill_holes": True,
        "rag_merge": True,
        "save_masks_tif": True,
        "min_object_radius_px": 0.0,
    },
    "dual_phase_unmix": {
        "source": "fft",
        "seat_1_angle_deg": 0.0,
        "seat_2_source": "fixed",
        "seat_2_offset_deg": 0.0,
        "min_sep_deg": 10.0,
    },
}


def _is_default_val(val: Any, default_val: Any) -> bool:
    """Compare a TOML parameter value against its canonical implicit default."""
    if isinstance(default_val, bool):
        return isinstance(val, bool) and val is default_val
    if isinstance(default_val, (int, float)) and isinstance(val, (int, float)) and not isinstance(val, bool):
        return abs(float(val) - float(default_val)) <= 1e-9
    if isinstance(default_val, str) and isinstance(val, str):
        return val.strip().lower() == default_val.strip().lower()
    return val == default_val


def _prune_stage_params(
    stype: str,
    params: Dict[str, Any],
    *,
    carrier_ch: int,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Remove redundant default-valued knobs and uncalibrated raw bin/scale indices
    (when physical mHz bounds are present) so exported `.toml` files stay concise
    and readable for biologists.
    """
    cleaned: Dict[str, Any] = {}
    raw_p = dict(params)

    # Normalize `return_lock_in` alias to canonical `lock_in`
    if stype in ("fft", "cwt", "stft") and "return_lock_in" in raw_p and "lock_in" not in raw_p:
        raw_p["lock_in"] = bool(raw_p.pop("return_lock_in"))
    elif stype in ("fft", "cwt", "stft") and "return_lock_in" in raw_p:
        raw_p.pop("return_lock_in", None)

    if verbose:
        for pk, pv in raw_p.items():
            if pv is None or pk in ("name", "type", "output", "use_gpu", "keep_raw_timeseries", "output_mode"):
                continue
            if pk == "carrier_channel" and int(pv) == carrier_ch and stype != "ingest":
                continue
            cleaned[pk] = pv
        return cleaned

    defaults_map = dict(_CANONICAL_STAGE_DEFAULTS.get(stype, {}))
    has_mhz_band = (raw_p.get("min_freq_mhz") is not None) or (raw_p.get("max_freq_mhz") is not None)

    if stype == "fft" and bool(raw_p.get("vocoder", False)):
        # Phase Vocoder mode natively preserves physical ADU, linear detrending, and Hann tapering
        defaults_map.update({"normalize_histogram": False, "detrend_degree": 1, "window": "hann"})
    if stype == "cwt" and bool(raw_p.get("lock_in", False)):
        defaults_map.update({"normalize_histogram": False, "mean_center": True})

    for pk, pv in raw_p.items():
        if pv is None or pk in ("name", "type", "output", "use_gpu", "keep_raw_timeseries", "output_mode"):
            continue
        if stype == "ingest" and pk in ("images", "masks"):
            # `images` and `masks` are lifted into `[defaults]`
            continue
        if pk in ("carrier_channel", "carrier_index") and int(pv) == carrier_ch and stype != "ingest":
            continue
        if stype == "lag_align" and pk == "align_to_channel" and int(pv) == carrier_ch:
            continue
        if stype == "segment_domains" and pk == "segment_method" and str(pv).strip().lower() in ("isofreq", "auto"):
            continue
        if stype == "dual_phase_unmix" and pk == "source" and str(pv).strip().lower() in ("fft", "auto"):
            continue
        # Prefer physical mHz over brittle movie-length-dependent bin or scale indices
        if stype == "fft" and has_mhz_band and pk in ("cutoff_frequency_bin", "max_bin"):
            continue
        if stype == "cwt" and has_mhz_band and pk in ("min_scale", "max_scale", "freq_unit"):
            continue
        if stype == "cwt" and pk == "split_at" and int(pv) == 0 if isinstance(pv, (int, float)) else False:
            continue
        if pk in defaults_map and _is_default_val(pv, defaults_map[pk]):
            continue
        cleaned[pk] = pv

    return cleaned


def build_workspace_chain_toml(
    ws: Dict[str, Any],
    *,
    root_name: str = "Workspace",
    batch_folder_mode: bool = False,
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
    output_dir: str = "./outputs/cellstream_pipeline",
    fallback_source_path: Optional[str] = None,
    verbose: bool = False,
) -> str:
    """
    Serialize an entire Workspace Session's `_pipeline_log` into a concise, runnable
    `cellstream run` `.toml` pipeline.

    Places `images` (and optional `masks`) in `[defaults]`, prunes implicit default
    parameters (unless `verbose=True`), prefers physical `mHz` frequency bounds over
    raw bin/scale indices, and preserves every non-deleted stage in exact order.
    """
    eff_output_mode = _resolve_export_output_mode(output_mode=output_mode, keep_raw_timeseries=keep_raw_timeseries)
    attrs = ws.get("_attrs", {}) if isinstance(ws.get("_attrs"), dict) else {}
    acq = attrs.get("acquisition", {}) if isinstance(attrs.get("acquisition"), dict) else {}
    log = list(ws.get("_pipeline_log") or attrs.get("cellstream_pipeline_log") or [])

    # Determine source movie path, optional external masks path, and global defaults
    src_path = str(acq.get("source_path") or attrs.get("source_path") or fallback_source_path or "input_movie.tif")
    masks_path: Optional[str] = str(attrs["masks_source_path"]) if attrs.get("masks_source_path") else None
    carrier_ch = 0
    use_gpu = True
    for st in log:
        if not isinstance(st, dict):
            continue
        p = st.get("params") or {}
        if st.get("type") == "ingest":
            if p.get("images"):
                src_path = str(p["images"])
            if p.get("masks"):
                masks_path = str(p["masks"])
        if "carrier_channel" in p:
            try:
                carrier_ch = int(p["carrier_channel"])
            except Exception:
                pass
        elif "carrier_index" in p:
            try:
                carrier_ch = int(p["carrier_index"])
            except Exception:
                pass
        if "use_gpu" in p:
            use_gpu = bool(p["use_gpu"])

    if batch_folder_mode and src_path:
        sp_p = Path(src_path)
        if sp_p.suffix:
            src_path = str(sp_p.parent)
    if batch_folder_mode and masks_path:
        mp_p = Path(masks_path)
        if mp_p.suffix:
            masks_path = str(mp_p.parent)

    raw_stage_steps = [s for s in log if isinstance(s, dict) and s.get("kind", "stage") == "stage"]
    non_ingest_stages = [s for s in raw_stage_steps if str(s.get("type", "")).lower() != "ingest"]
    chain_display = [str(s.get("type", "?")) for s in (non_ingest_stages or raw_stage_steps)]
    chain_summary = " -> ".join(chain_display) if chain_display else "ingest"

    lines: List[str] = [
        f"# Exported from napari-cellstream Workspace: {root_name}",
        f"# Pipeline chain: {chain_summary}",
        "# Run: cellstream run <file>.toml",
    ]
    if not batch_folder_mode:
        lines.append("# Tip: To batch-run an entire experiment folder, replace `images` with your folder path.")
    dt_s = acq.get("dt_s")
    if dt_s:
        try:
            dt_f = float(dt_s)
            if dt_f > 0:
                lines.append(f"# Acquisition: dt_s = {dt_f:.4f} s (fs_hz = {1.0 / dt_f:.6f} Hz)")
        except Exception:
            pass

    lines.extend(
        [
            "",
            "[defaults]",
            f"images = {_toml_val(src_path)}",
        ]
    )
    if masks_path:
        lines.append(f"masks = {_toml_val(masks_path)}")
    lines.extend(
        [
            f"output = {_toml_val(output_dir)}",
            f"output_mode = {_toml_val(eff_output_mode)}  # compact | tables | full",
            f"carrier_channel = {carrier_ch}",
        ]
    )
    if not use_gpu or verbose:
        lines.append(f"use_gpu = {_toml_val(use_gpu)}")
    lines.append("")

    # Count occurrences of each stage type so `name` is only emitted when disambiguating duplicates
    type_counts: Dict[str, int] = {}
    for st in raw_stage_steps:
        t = str(st.get("type") or "").strip().lower()
        type_counts[t] = type_counts.get(t, 0) + 1

    emitted_any_job = False
    used_names: Dict[str, int] = {}
    for st in log:
        if not isinstance(st, dict):
            continue
        kind = str(st.get("kind") or "stage").lower()
        stype = str(st.get("type") or "").strip().lower()
        sname = str(st.get("name") or stype or "step").strip()
        params = dict(st.get("params") or {})

        if kind != "stage" or stype in ("gui_viz", "gui_filter", "note"):
            note_params = ", ".join(f"{k}={v}" for k, v in params.items()) if params else ""
            lines.append(f"# [GUI-only note] {sname} ({note_params})" if note_params else f"# [GUI-only note] {sname}")
            continue

        pruned = _prune_stage_params(stype, params, carrier_ch=carrier_ch, verbose=verbose)

        # Omit boilerplate `ingest` job when `[defaults].images` carries the path and no custom ingest flags were set
        if stype == "ingest" and (not verbose) and len(non_ingest_stages) > 0 and len(pruned) == 0:
            continue

        cnt = used_names.get(sname, 0) + 1
        used_names[sname] = cnt
        emit_name = sname if cnt == 1 else f"{sname}_{cnt}"

        lines.append("[[jobs]]")
        if verbose or type_counts.get(stype, 0) > 1:
            lines.append(f"name = {_toml_val(emit_name)}")
        lines.append(f"type = {_toml_val(stype)}")
        for pk, pv in pruned.items():
            lines.append(f"{pk} = {_toml_val(pv)}")
        lines.append("")
        emitted_any_job = True

    if not emitted_any_job:
        lines.extend(["[[jobs]]", 'type = "ingest"', ""])

    return "\n".join(lines).rstrip() + "\n"


def save_workspace_to_zarr(
    ws: Dict[str, Any],
    zarr_path: str | Path,
    *,
    include_raw_timeseries: bool = True,
    include_full_spectra: bool = False,
) -> str:
    """
    Persist a Workspace Session dict into a self-contained unified `.zarr` store
    (Zarr v2 & v3 compatible) matching `cellstream run` layout:
      - `raw_timeseries` / `processed` (optional via `include_raw_timeseries`)
      - `masks`
      - `fft/`, `cwt/`, `stft/`, `dual_phase/` (omitting 4D full spectra unless `include_full_spectra=True`)
      - `/tables/*` embedded DataFrames + companion Parquet/CSV sidecars
      - `attrs["acquisition"]` and `attrs["cellstream_pipeline_log"]`
    """
    from cellstream.io import (
        _sanitize_metadata,
        create_zarr_array,
        save_dataframe_safely,
        write_dataframe_to_zarr_group,
    )

    out_path = str(zarr_path)
    if not out_path.lower().endswith(".zarr"):
        out_path = f"{out_path}.zarr"
    stem_base = out_path[:-5]

    root = zarr.open_group(out_path, mode="w")
    attrs = dict(ws.get("_attrs") or {}) if isinstance(ws.get("_attrs"), dict) else {}
    acq = attrs.get("acquisition") if isinstance(attrs.get("acquisition"), dict) else {}
    if acq:
        root.attrs["acquisition"] = _sanitize_metadata(acq)
    root.attrs["cellstream_pipeline_log"] = _sanitize_metadata(
        _sanitize_log_for_attrs(ws.get("_pipeline_log") or attrs.get("cellstream_pipeline_log") or [])
    )
    if not include_raw_timeseries:
        root.attrs["raw_timeseries_pruned"] = True

    def _to_np(val: Any) -> Optional[np.ndarray]:
        if val is None:
            return None
        if getattr(val, "is_lazy", False) and hasattr(val, "materialize"):
            val = val.materialize()
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().numpy()
        if isinstance(val, np.ndarray):
            return val
        try:
            return np.asarray(val)
        except Exception:
            return None

    def _write_arr(grp: Any, key: str, val: Any) -> None:
        arr = _to_np(val)
        if arr is None or arr.ndim == 0:
            return
        if key in grp:
            del grp[key]
        # Chunk 3D/4D arrays one XY plane per chunk so slicing a single frame or frequency bin stays fast
        chunks: Any = True
        if arr.ndim == 4:
            chunks = (1, 1, arr.shape[-2], arr.shape[-1])
        elif arr.ndim == 3:
            chunks = (1, arr.shape[-2], arr.shape[-1])
        create_zarr_array(grp, name=key, data=arr, chunks=chunks, compressor="default", overwrite=True)

    def _write_nested(grp: Any, d: Dict[str, Any], *, is_spectral: bool = False) -> None:
        sub_attrs = d.get("_attrs") if isinstance(d.get("_attrs"), dict) else None
        if sub_attrs:
            for ak, av in _sanitize_metadata(sub_attrs).items():
                try:
                    grp.attrs[str(ak)] = av
                except Exception:
                    pass
        for k, v in d.items():
            if k in ("_attrs", "_pipeline_log"):
                continue
            # Omit multi-gigabyte 4D frequency cubes in compact exports unless explicitly requested
            if is_spectral and (not include_full_spectra) and k in FULL_SPECTRA_4D_KEYS:
                if getattr(v, "ndim", 0) == 4:
                    continue
            if isinstance(v, pd.DataFrame):
                write_dataframe_to_zarr_group(root, str(k), v)
                tbl_fp = f"{stem_base}_{k}.parquet"
                saved_tbl = save_dataframe_safely(v, tbl_fp)
                root.attrs[f"{k}_table"] = str(saved_tbl)
                if "fft" in str(k).lower():
                    root.attrs.setdefault("fft_cells_table", str(saved_tbl))
                else:
                    root.attrs.setdefault("cells_table", str(saved_tbl))
            elif isinstance(v, dict):
                sub = grp.require_group(str(k))
                _write_nested(sub, v, is_spectral=is_spectral or str(k).startswith(("fft", "cwt", "stft")))
            else:
                _write_arr(grp, str(k), v)

    # When saving a compact Zarr (omitting raw_timeseries) and masks + movie exist without precomputed cell_traces,
    # precompute and attach the 4-mode single-cell trace bank so offline Pixel Inspector browsing still works.
    if (not include_raw_timeseries) and ("cell_traces" not in ws) and ("masks" in ws):
        ts_cand = ws.get("processed") if ws.get("processed") is not None else ws.get("raw_timeseries")
        if ts_cand is not None and not getattr(ts_cand, "is_lazy", False):
            try:
                from cellstream.spectral import extract_cell_inspector_trace_bank

                car_c = 0
                for st in reversed(ws.get("_pipeline_log") or []):
                    if isinstance(st, dict) and st.get("type") in ("fft", "segment_domains"):
                        sp = st.get("params") or {}
                        if sp.get("carrier_channel") is not None or sp.get("carrier_index") is not None:
                            car_c = int(sp.get("carrier_channel", sp.get("carrier_index", 0)))
                            break
                dt_v = (attrs.get("acquisition") or {}).get("dt_s")
                tb = extract_cell_inspector_trace_bank(ts_cand, ws["masks"], carrier_channel=car_c, dt_s=dt_v)
                if tb and "cell_ids" in tb:
                    ct_g = root.require_group("cell_traces")
                    _write_nested(ct_g, tb, is_spectral=False)
            except Exception:
                pass

    for key, val in ws.items():
        if key in ("_attrs", "_pipeline_log"):
            continue
        if not include_raw_timeseries and key in ("raw_timeseries", "processed"):
            continue
        if isinstance(val, pd.DataFrame):
            write_dataframe_to_zarr_group(root, str(key), val)
            tbl_fp = f"{stem_base}_{key}.parquet"
            saved_tbl = save_dataframe_safely(val, tbl_fp)
            root.attrs[f"{key}_table"] = str(saved_tbl)
            if "fft" in str(key).lower():
                root.attrs.setdefault("fft_cells_table", str(saved_tbl))
            else:
                root.attrs.setdefault("cells_table", str(saved_tbl))
        elif key == "tables" and isinstance(val, dict):
            for tk, tdf in val.items():
                if isinstance(tdf, pd.DataFrame):
                    write_dataframe_to_zarr_group(root, str(tk), tdf)
                    tbl_fp = f"{stem_base}_{tk}.parquet"
                    saved_tbl = save_dataframe_safely(tdf, tbl_fp)
                    root.attrs[f"{tk}_table"] = str(saved_tbl)
                    if "fft" in str(tk).lower():
                        root.attrs.setdefault("fft_cells_table", str(saved_tbl))
                    else:
                        root.attrs.setdefault("cells_table", str(saved_tbl))
        elif isinstance(val, dict):
            is_spec = str(key).startswith(("fft", "cwt", "stft", "dual_phase"))
            sub = root.require_group(str(key))
            if str(key).startswith("fft") and "processed" not in val and "raw_timeseries" not in val:
                # Mirror `fft/processed` layout so CLI stages & Zarr reload find maps cleanly
                sub_inner = sub.require_group("processed")
                _write_nested(sub_inner, val, is_spectral=True)
            else:
                _write_nested(sub, val, is_spectral=is_spec)
        else:
            _write_arr(root, str(key), val)

    attrs["zarr_disk_path"] = out_path
    ws["_attrs"] = attrs
    return out_path
