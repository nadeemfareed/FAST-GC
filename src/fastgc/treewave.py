"""FAST_TREEWAVE: waveform tree segmentation of height-normalised point clouds.

Unlike FAST_ITD's methods (watershed, lmf, yun2021, ...), which all detect trees from a rasterised
CHM/DSM surface, this stage works directly on the point cloud: it assigns a ``tree_id``, ``story``
(canopy/understory) and ``stem_ladder_n`` (confirmed-stem count) to every point, which a raster
contour method cannot do. It is therefore its own pipeline stage with its own input (a run's
FAST_NORMALIZED point cloud, not a CHM raster) rather than a method registered under
``fastgc.itd_algorithms``.

Formalised here from the FAST-GC QGIS/CloudCompare plugin, where this method (including the
hierarchical, supportive-evidence segmentation refinements -- vertical-skew-reversal-driven
directed splits, a weighted split-confidence combination rather than an all-or-nothing gate, and
the continuous per-tree ``tree_confidence`` score) was developed and benchmarked before being
ported into the engine proper. See ``src/fastgc/_treewave/`` for the implementation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .monster import DEFAULT_BACKEND, log_info, run_stage
from ._treewave.stage import find_normalized, segment_file

PRODUCT_TREEWAVE = "FAST_TREEWAVE"

TREEWAVE_METHOD_CHOICES = ("wave", "gmm")


def _existing_output(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file():
        return True
    return any(path.iterdir())


def _write_manifest(out_root: Path, *, source_root: Path, method: str, sources: list, outputs: list) -> None:
    payload = {
        "module": PRODUCT_TREEWAVE,
        "method": method,
        "source_root": str(source_root),
        "sources": [str(p) for p in sources],
        "outputs": outputs,
        "message": (
            "FAST_TREEWAVE segments a run's height-normalised point cloud directly: tree_id, story "
            "and stem_ladder_n are written onto FAST_NORMALIZED.las (and its FAST_GC.las sibling, "
            "if present) rather than into a separate tree-cloud file. A per-tree CSV and a "
            "*_crowns.shp polygon layer are written alongside it."
        ),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_treewave_from_processed_root(
    processed_root: str | Path,
    *,
    sensor_mode: str = "",
    method: str = "wave",
    treewave_min_height: float = 1.0,
    treewave_prominence: float = 0.0,
    treewave_tile_m: float = 60.0,
    treewave_buffer_m: float = 6.0,
    treewave_understory: bool = False,
    treewave_plots: bool = False,
    treewave_cdm: bool = False,
    treewave_cdm_res: float = 1.0,
    skip_existing: bool = False,
    overwrite: bool = False,
    n_jobs: int = 1,
    joblib_backend: str = DEFAULT_BACKEND,
    joblib_batch_size: int | str = "auto",
    joblib_pre_dispatch: str | int = "2*n_jobs",
    **kwargs: Any,
) -> str:
    in_path = Path(processed_root)
    if not in_path.exists():
        raise FileNotFoundError(f"FAST_TREEWAVE input not found: {in_path}")

    method = str(method).strip().lower()
    if method not in TREEWAVE_METHOD_CHOICES:
        raise ValueError(f"Unsupported treewave method: {method} (choices: {TREEWAVE_METHOD_CHOICES})")

    sources = find_normalized(in_path, sensor_mode)
    if not sources:
        raise FileNotFoundError(
            "No height-normalised point cloud found under "
            f"{in_path}. Run ground classification with FAST_NORMALIZED enabled first."
        )

    out_root = (in_path.parent if in_path.name.endswith("_tiles") else in_path) / PRODUCT_TREEWAVE
    if skip_existing and _existing_output(out_root) and not overwrite:
        log_info(f"[SKIP] Existing FAST_TREEWAVE output found: {out_root}")
        return str(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    log_info(f"FAST_TREEWAVE method: {method}")
    log_info(f"FAST_TREEWAVE sources: {len(sources)}")

    def _task(f: Path):
        stem = f.stem.replace(".copc", "").replace("_FAST_NORMALIZED", "").replace("FAST_NORMALIZED", "") or f.stem
        n = segment_file(
            f, out_root / f"{stem}_trees.csv",
            min_height=treewave_min_height, prominence=treewave_prominence, tile=treewave_tile_m,
            buffer=treewave_buffer_m, log=log_info, method=method, plots=treewave_plots, cdm=treewave_cdm,
            res=treewave_cdm_res, understory=treewave_understory,
        )
        return {"file": str(f), "trees": n}

    summary = run_stage(
        stage_name=f"FAST-GC derive FAST_TREEWAVE [{method}]",
        items=sources,
        worker=_task,
        item_name_fn=lambda p: p.name,
        n_jobs=n_jobs,
        backend=joblib_backend,
        batch_size=joblib_batch_size,
        pre_dispatch=joblib_pre_dispatch,
        source=str(in_path),
        unit="file",
    )

    outputs = [str(r.result) for r in summary.records if r.result is not None]
    _write_manifest(out_root, source_root=in_path, method=method, sources=sources, outputs=outputs)
    return str(out_root)


__all__ = ["PRODUCT_TREEWAVE", "TREEWAVE_METHOD_CHOICES", "run_treewave_from_processed_root"]
