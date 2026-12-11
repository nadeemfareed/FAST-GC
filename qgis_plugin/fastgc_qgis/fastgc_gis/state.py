"""Inspect an existing FAST-GC output folder so a re-run can resume, skip or ask instead of redoing work."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# what each optional product needs to exist before it can be derived
PRODUCT_DEPS = {
    "FAST_DEM": ("FAST_DEM",),
    "FAST_DSM": ("FAST_DSM",),
    "FAST_NORMALIZED": ("FAST_NORMALIZED",),
    "FAST_CHM": ("FAST_NORMALIZED", "FAST_CHM"),
}


@dataclass
class Assessment:
    verdict: str = "fresh"            # fresh | complete | partial | changed
    reason: str = ""
    n_tiles: int = 0                  # tiles in the manifest
    n_raw: int = 0                    # raw tile files on disk
    n_done: int = 0                   # tiles with a classified FAST_GC output
    merged: bool = False
    products: Dict[str, Tuple[int, int]] = field(default_factory=dict)   # name -> (tiles done, tiles expected)
    chm: Dict[str, int] = field(default_factory=dict)                    # CHM method -> tiles done
    workspace: Optional[Path] = None

    def product_done(self, name: str) -> bool:
        d = self.products.get(name)
        return bool(d) and d[1] > 0 and d[0] >= d[1]

    def chm_done(self, methods) -> bool:
        ms = [m for m in (methods or ["p2r"])]
        return bool(self.n_tiles) and all(self.chm.get(m, 0) >= self.n_tiles for m in ms)

    def missing_extras(self, wanted, chm_methods=None) -> List[str]:
        """Selected optional products whose tile outputs are not all present yet."""
        out = []
        for p in wanted:
            if p not in PRODUCT_DEPS:
                continue
            if not (self.chm_done(chm_methods) if p == "FAST_CHM" else self.product_done(p)):
                out.append(p)
        return out

    def summary(self) -> str:
        if self.verdict == "fresh":
            return "No earlier results in this output folder."
        if self.verdict == "changed":
            return f"Earlier results exist but {self.reason}."
        s = f"{self.n_done}/{self.n_tiles} tiles classified, {self.n_raw}/{self.n_tiles} raw tiles on disk"
        s += ", merged ground cloud present." if self.merged else ", no merged ground cloud yet."
        done = [f"{k.replace('FAST_', '')} {a}/{b}" for k, (a, b) in self.products.items() if b and a]
        return s + (" Products: " + ", ".join(done) + "." if done else "")


def _covered(ids: List[str], d: Path) -> int:
    if not d.is_dir():
        return 0
    names = [f for f in os.listdir(d) if not f.endswith(".json")]
    if not names:
        return 0
    n = 0
    for tid in ids:
        if any(f.startswith(tid) and (len(f) == len(tid) or f[len(tid)] in "._") for f in names):
            n += 1
    return n


def inspect(out_dir, sensor: str, in_path: str = "", tile_size_m=None, buffer_m=None) -> Assessment:
    sensor = str(sensor).upper()
    ws = Path(str(out_dir)) / f"{sensor}_tiles"
    a = Assessment(workspace=ws)
    mf = ws / "tile_manifest.json"
    if not mf.exists():
        return a
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:                                    # noqa: BLE001
        a.verdict, a.reason = "changed", "the previous tile manifest is damaged"
        return a
    if m.get("use_existing_tiles"):
        a.verdict = "fresh"
        return a
    same_in = (os.path.normcase(os.path.normpath(str(m.get("input_path", "")))) ==
               os.path.normcase(os.path.normpath(str(in_path)))) if in_path else True
    if not same_in:
        a.verdict, a.reason = "changed", "the output folder holds results of a different input"
        return a
    for key, val, label in (("tile_size_m", tile_size_m, "tile size"), ("buffer_m", buffer_m, "buffer")):
        try:
            if val not in (None, "") and m.get(key) is not None and abs(float(m[key]) - float(val)) > 1e-9:
                a.verdict, a.reason = "changed", f"{label} changed ({m[key]:g} -> {float(val):g} m)"
                return a
        except (TypeError, ValueError):
            pass
    ids = [t["tile_id"] for t in m.get("tiles", [])]
    a.n_tiles = len(ids)
    tiles_dir = ws / "tiles"
    a.n_raw = sum(1 for f in tiles_dir.glob("*.las")) if tiles_dir.is_dir() else 0
    proc = ws / f"Processed_{sensor}"
    a.n_done = _covered(ids, proc / "FAST_GC")
    mdir = ws / f"Merged_{sensor}"
    a.merged = mdir.is_dir() and any(f.name.endswith(("_FAST_GC.las", "_FAST_GC.laz")) for f in mdir.iterdir())
    for p in PRODUCT_DEPS:
        if p == "FAST_CHM":
            cd = proc / "FAST_CHM"
            if cd.is_dir():
                for sub in sorted(x for x in cd.iterdir() if x.is_dir()):
                    a.chm[sub.name] = _covered(ids, sub)
            a.products[p] = (max(a.chm.values(), default=0), len(ids))
        else:
            a.products[p] = (_covered(ids, proc / p), len(ids))
    a.verdict = "complete" if (a.n_tiles and a.n_done >= a.n_tiles and a.merged) else (
        "partial" if (a.n_done or a.n_raw) else "fresh")
    return a
