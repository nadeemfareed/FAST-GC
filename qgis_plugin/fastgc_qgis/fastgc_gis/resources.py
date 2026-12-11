"""Pick the number of parallel workers from the computer's CPU and free memory, and the data size.

fastgc runs one tile per worker, and each worker holds a (buffered) tile in memory, so too many workers on a
small-RAM machine swap or crash, and more workers than tiles are wasted. There is no GPU path in the engine.
"""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path
from typing import Optional, Tuple

GB = 1024 ** 3


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:                                    # noqa: BLE001
        return os.cpu_count() or 1


def available_ram_gb() -> Optional[float]:
    """Free + reclaimable memory in GB, or None if it cannot be determined."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dw_length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
            m = MS(); m.dw_length = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.avail / GB
        if sys.platform == "darwin":
            import subprocess  # nosec B404 -- fixed argv below, no shell, no external input
            out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout  # nosec B603 B607 -- standard
            # macOS system utility, fixed argv, used read-only for a memory check
            page = 16384 if "16384" in out.splitlines()[0] else 4096
            free = sum(int(ln.split(":")[1].strip(" .")) for ln in out.splitlines()
                       if ln.startswith(("Pages free", "Pages inactive", "Pages speculative")))
            return free * page / GB
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GB
    except Exception:                                    # noqa: BLE001
        return None
    return None


def las_info(path: str) -> Optional[Tuple[int, float, float, float, float]]:
    """(points, xmin, xmax, ymin, ymax) from a LAS/LAZ header, else None."""
    try:
        with open(path, "rb") as f:
            h = f.read(375)
        if h[:4] != b"LASF":
            return None
        minor = h[25]
        n = struct.unpack_from("<I", h, 107)[0]
        if minor >= 4 and len(h) >= 255:
            n = struct.unpack_from("<Q", h, 247)[0] or n
        maxx, minx, maxy, miny = struct.unpack_from("<4d", h, 179)
        return int(n), minx, maxx, miny, maxy
    except Exception:                                    # noqa: BLE001
        return None


def dataset_stats(in_path: str, recursive: bool = False, want_extent: bool = False):
    """(total points, bounding area m², file count) from LAS/LAZ headers (first 200 files)."""
    p = Path(in_path)
    if p.is_file():
        files = [p]
    else:
        files = []
        for f in (p.rglob("*") if recursive else p.glob("*")):
            if f.suffix.lower() in (".las", ".laz"):
                files.append(f)
                if len(files) >= 200:
                    break
        files.sort()
    n, boxes = 0, []
    for fp in files:
        i = las_info(str(fp))
        if i:
            n += i[0]; boxes.append(i[1:])
    if not boxes:
        return None
    xmin = min(b[0] for b in boxes); xmax = max(b[1] for b in boxes)
    ymin = min(b[2] for b in boxes); ymax = max(b[3] for b in boxes)
    if want_extent:
        return n, max((xmax - xmin) * (ymax - ymin), 1.0), len(boxes), xmax - xmin, ymax - ymin
    return n, max((xmax - xmin) * (ymax - ymin), 1.0), len(boxes)


def suggest_workers(in_path: str, tile_size_m: float, buffer_m: float, recursive: bool = False) -> Tuple[Optional[int], str]:
    """(workers, explanation). workers is None when nothing sensible can be derived (engine default then applies)."""
    try:
        tile_size_m = float(tile_size_m or 0); buffer_m = float(buffer_m or 0)
    except (TypeError, ValueError):
        return None, ""
    try:
        return _suggest(in_path, tile_size_m, buffer_m, recursive)
    except Exception:                                    # noqa: BLE001  (never let a heuristic break a run)
        return None, ""


def _suggest(in_path: str, tile_size_m: float, buffer_m: float, recursive: bool = False) -> Tuple[Optional[int], str]:
    cpus = cpu_count()
    cpu_workers = max(1, cpus - 1) if cpus > 2 else cpus
    ram = available_ram_gb()
    st = dataset_stats(in_path, recursive) if in_path else None
    if not st or not tile_size_m:
        return None, ""
    pts, area, _ = st
    side = tile_size_m + 2 * (buffer_m or 0)
    pts_tile = pts * min(1.0, side * side / area)
    ntiles = max(1, math.ceil(area / (tile_size_m ** 2)))
    per_worker = 0.6 + 0.5 * pts_tile / 1e6          # GB; measured ~0.8 GB for a 0.75 M-point tile
    jobs = cpu_workers
    why = [f"{cpus} cores"]
    if ram:
        by_ram = max(1, int(ram * 0.75 / per_worker))
        why.append(f"{ram:.0f} GB free RAM, ~{per_worker:.1f} GB per worker")
        jobs = min(jobs, by_ram)
    if ntiles < jobs:
        jobs = ntiles
        why.append(f"only ~{ntiles} tiles")
    return max(1, jobs), f"Auto workers: {max(1, jobs)} ({'; '.join(why)})"


def _geokeys_usable(payload: bytes) -> bool:
    """True if the GeoTIFF key directory names a real EPSG code (not 0 / user-defined 32767)."""
    try:
        n = struct.unpack_from("<H", payload, 6)[0]
        for i in range(n):
            key, loc, cnt, val = struct.unpack_from("<4H", payload, 8 + 8 * i)
            if key in (3072, 2048) and loc == 0 and val not in (0, 32767):
                return True
    except Exception:  # nosec B110 -- a malformed/truncated header just means "treat as not georeferenced"
        pass
    return False


def has_crs(path: str) -> Optional[bool]:
    """True/False whether a LAS/LAZ header carries a coordinate system (GeoTIFF keys or WKT); None if unreadable."""
    try:
        with open(path, "rb") as f:
            h = f.read(375)
            if h[:4] != b"LASF":
                return None
            minor = h[25]
            hdr_size = struct.unpack_from("<H", h, 94)[0]
            n_vlr = struct.unpack_from("<I", h, 100)[0]
            f.seek(hdr_size)
            for _ in range(n_vlr):                       # VLRs: 54-byte header + payload
                vh = f.read(54)
                if len(vh) < 54:
                    break
                user = vh[2:18].split(b"\0")[0]
                rec, length = struct.unpack_from("<HH", vh, 18)
                if user == b"LASF_Projection" and rec in (34735, 2111, 2112):
                    data = f.read(length)
                    if rec != 34735 or _geokeys_usable(data):
                        return True
                    continue
                f.seek(length, 1)
            if minor >= 4 and len(h) >= 255:             # extended VLRs (WKT often lives here)
                start, n_ev = struct.unpack_from("<QI", h, 235)
                if start and n_ev:
                    f.seek(start)
                    for _ in range(min(n_ev, 64)):
                        eh = f.read(60)
                        if len(eh) < 60:
                            break
                        user = eh[2:18].split(b"\0")[0]
                        rec = struct.unpack_from("<H", eh, 18)[0]
                        length = struct.unpack_from("<Q", eh, 20)[0]
                        if user == b"LASF_Projection" and rec in (34735, 2111, 2112):
                            data = f.read(length)
                            if rec != 34735 or _geokeys_usable(data):
                                return True
                            continue
                        f.seek(length, 1)
        return False
    except Exception:                                    # noqa: BLE001
        return None
