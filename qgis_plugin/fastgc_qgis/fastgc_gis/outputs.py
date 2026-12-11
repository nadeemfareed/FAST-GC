"""Discover what a fastgc stage produced."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from .runs import RunInfo

RASTER_EXT = {".tif", ".tiff"}
VECTOR_EXT = {".gpkg", ".geojson", ".shp"}
CLOUD_EXT = {".las", ".laz"}
_PRODUCT = re.compile(r"(FAST_[A-Z]+(?:_[A-Z]+)*)")
# Merged_* holds the merged rasters/clouds; these products are only written per tile (not merged by fastgc)
_TILE_LEVEL = ("FAST_STRUCTURE", "FAST_ITD", "FAST_TREECLOUDS", "FAST_TERRAIN_HYDROLOGY_VECTOR")


@dataclass
class ProductOutput:
    product: str
    kind: str                 # raster | vector | pointcloud
    path: str

    @property
    def name(self) -> str:
        return Path(self.path).stem


def _kind(path: Path) -> str:
    e = path.suffix.lower()
    return "raster" if e in RASTER_EXT else "vector" if e in VECTOR_EXT else "pointcloud" if e in CLOUD_EXT else ""


def _product_of(path: Path, root: Path) -> str:
    for part in list(path.relative_to(root).parts[::-1]):
        m = _PRODUCT.search(part)
        if m:
            return m.group(1)
    return root.name


def _scan(root: Path, since: Optional[float]) -> List[ProductOutput]:
    out = []
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*")):
        k = _kind(f) if f.is_file() else ""
        if k and (since is None or f.stat().st_mtime >= since):
            out.append(ProductOutput(_product_of(f, root), k, str(f)))
    return out


def discover_outputs(where: Union[RunInfo, str], since: Optional[float] = None) -> List[ProductOutput]:
    """Outputs of a run. ``since`` (epoch seconds) keeps only files written by the stage that just ran."""
    if isinstance(where, RunInfo):
        res = _scan(where.merged, since)
        for d in _TILE_LEVEL:
            res += _scan(where.processed / d, since)
        return res
    return _scan(Path(where), since)


def discover_plot_outputs(collection, since: Optional[float] = None) -> List[ProductOutput]:
    """Per-plot products of a FAST-GIS ``plots-run`` (the FAST_* folders beside the Plot_* inputs)."""
    root = Path(collection)
    out: List[ProductOutput] = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and d.name.startswith("FAST_"):
                out += _scan(d, since)
    return out


def discover_single_outputs(out_dir, since: Optional[float] = None) -> List[ProductOutput]:
    """Point clouds written by an untiled ``--workflow run`` (FAST_GC and FAST_NORMALIZED only)."""
    root = Path(out_dir)
    out: List[ProductOutput] = []
    for prod in ("FAST_GC", "FAST_NORMALIZED", "FAST_TREECLOUDS"):
        d = root / prod
        if d.is_dir():
            out += [ProductOutput(prod, o.kind, o.path) for o in _scan(d, since) if o.kind == "pointcloud"]
    return out


def discover_treewave_outputs(out_dir, since: Optional[float] = None) -> List[ProductOutput]:
    """What the waveform tree-segmentation tool wrote: the CSV/CDM/plot diagnostics in FAST_TREEWAVE, plus the
    point cloud(s) it just tagged with tree_id/story/stem_ladder_n -- not a dedicated tree-cloud file (the tool
    writes those attributes onto the run's own FAST_NORMALIZED.las and FAST_GC sibling in place; see
    treewave_product.py), so they have to be found where those products actually live: FAST_GC/FAST_NORMALIZED at
    the run root for an untiled run, or <sensor>_tiles/Merged_<sensor> for a tiled one. ``since`` is what limits
    this to the files this step just touched rather than every normalized cloud the run has ever produced."""
    root = Path(str(out_dir))
    d = root / "FAST_TREEWAVE"
    scanned = _scan(d, since)
    # the canopy depth model (raster) and the per-tree crown polygons (vector, *_crowns.shp) this step writes
    # into the same folder -- both are meant to open straight in QGIS after the run, which is exactly what this
    # list drives (see plugin.py's _load()); the per-tree CSV sits in this same folder too but _kind() already
    # returns "" for .csv (not a GIS layer QGIS can add), so it's correctly left out without checking for it here.
    # cdm.py also writes several small companion rasters beside the main *_cdm.tif (*_cdm_treeid.tif, a tree-id
    # lookup; *_cdm_crownwidth.tif, a crown cross-section marker; *_cdm_widthlength.tif, a shape ratio; and
    # *_cdm_rgb.tif, a ready-made colour composite that already renders correctly on its own) -- none of them is
    # the canopy_top/depth/clear_base picture plugin.py styles as a grey CHM on load, so only the file actually
    # named "..._cdm" gets that product tag; the companions still open (at QGIS's own default rendering, which
    # is already right for the RGB composite), just without being mistaken for the CHM-styled one.
    rasters = [o for o in scanned if o.kind == "raster"]
    out = ([ProductOutput("FAST_CDM", o.kind, o.path) for o in rasters if Path(o.path).stem.endswith("_cdm")]
          + [ProductOutput("FAST_CDM_AUX", o.kind, o.path) for o in rasters if not Path(o.path).stem.endswith("_cdm")]
          + [ProductOutput("FAST_CROWNS", o.kind, o.path) for o in scanned if o.kind == "vector"])
    seen = set()
    roots = [root / "FAST_GC", root / "FAST_NORMALIZED"] + [m for t in root.glob("*_tiles") for m in t.glob("Merged_*")]
    for r in roots:
        for o in _scan(r, since):
            if o.kind == "pointcloud" and o.path not in seen:
                seen.add(o.path)
                out.append(o)
    return out
