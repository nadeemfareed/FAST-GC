"""Load a sibling module by file path, whether it ships as source (.py) or as a compiled
extension (.so / .pyd / .pyi stub next to one). Kept tiny and uncompiled: it has to run
before any compiled module can be found, and there is nothing here worth protecting."""
import importlib.machinery
import importlib.util
from pathlib import Path


def find(directory: Path, stem: str) -> Path:
    directory = Path(directory)
    py = directory / f"{stem}.py"
    if py.exists():
        return py
    for suf in importlib.machinery.EXTENSION_SUFFIXES:
        cand = directory / f"{stem}{suf}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no source or compiled module found for {stem!r} in {directory}")


def load(directory: Path, stem: str):
    path = find(directory, stem)
    spec = importlib.util.spec_from_file_location(stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
