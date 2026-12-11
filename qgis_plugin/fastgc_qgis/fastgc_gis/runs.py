"""Find and remember fastgc tiled-run workspaces so later stages can auto-link to the previous run."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import settings
from .schema import SENSORS

MANIFEST = "tile_manifest.json"


@dataclass(frozen=True)
class RunInfo:
    workspace: Path          # e.g. <out>/ALS_tiles  (holds tile_manifest.json)
    sensor: str              # ALS | ULS | TLS

    @property
    def out_dir(self) -> Path:
        return self.workspace.parent

    @property
    def processed(self) -> Path:
        return self.workspace / f"Processed_{self.sensor}"

    @property
    def merged(self) -> Path:
        return self.workspace / f"Merged_{self.sensor}"


def _sensor_of(ws: Path) -> Optional[str]:
    m = re.match(r"^(ALS|ULS|TLS)_tiles$", ws.name, re.I)
    if m:
        return m.group(1).upper()
    for s in SENSORS:
        if (ws / f"Processed_{s}").exists() or (ws / f"Merged_{s}").exists():
            return s
    try:
        import json
        s = str(json.loads((ws / MANIFEST).read_text(encoding="utf-8")).get("sensor_mode", "")).upper()
        return s if s in SENSORS else None
    except Exception:
        return None


def resolve_run(path) -> Optional[RunInfo]:
    """Accepts an output folder, a ``<SENSOR>_tiles`` workspace, or its Processed_/Merged_ subfolder."""
    if not path:
        return None
    p = Path(str(path))
    ws = None
    if (p / MANIFEST).exists():
        ws = p
    elif p.name.startswith(("Processed_", "Merged_")) and (p.parent / MANIFEST).exists():
        ws = p.parent
    elif p.is_dir():
        cands = [d for d in p.glob("*_tiles") if (d / MANIFEST).exists()]
        if cands:
            ws = max(cands, key=lambda d: (d / MANIFEST).stat().st_mtime)
    if ws is None:
        return None
    sensor = _sensor_of(ws)
    return RunInfo(ws, sensor) if sensor else None


def remember_run(info: RunInfo) -> None:
    settings.set("last_run", str(info.workspace))


def last_run() -> Optional[RunInfo]:
    return resolve_run(settings.get("last_run", ""))
