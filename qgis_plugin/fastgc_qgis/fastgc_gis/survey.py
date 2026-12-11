"""Decide how a folder of LAS/LAZ files should be processed: one study area (wall-to-wall tiles) or several."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .resources import las_info

Box = Tuple[float, float, float, float]          # xmin, xmax, ymin, ymax


def list_las(folder: Path, recursive: bool) -> List[Path]:
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(f for f in it if f.suffix.lower() in (".las", ".laz"))


def file_boxes(files: Sequence[Path]) -> Optional[List[Box]]:
    out = []
    for f in files:
        i = las_info(str(f))
        if not i:
            return None
        out.append((i[1], i[2], i[3], i[4]))
    return out


def group_regions(boxes: Sequence[Box], tol: float = 1.0) -> List[List[int]]:
    """Connected groups of files whose bounding boxes overlap or touch (within ``tol`` metres)."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    order = sorted(range(n), key=lambda i: boxes[i][0])
    for a, i in enumerate(order):                     # sweep on xmin: neighbours are close in this order
        xi0, xi1, yi0, yi1 = boxes[i]
        for j in order[a + 1:]:
            xj0, xj1, yj0, yj1 = boxes[j]
            if xj0 > xi1 + tol:
                break
            if yj0 <= yi1 + tol and yi0 <= yj1 + tol:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def unique_names(files: Sequence[Path]) -> List[str]:
    seen, out = {}, []
    for f in files:
        k = seen.get(f.stem, 0)
        seen[f.stem] = k + 1
        out.append(f.stem if k == 0 else f"{f.stem}_{k + 1}")
    return out
