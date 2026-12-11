"""Turn a values dict into a ``fastgc`` argv list (and validate it)."""
import re
import shlex
from typing import Any, Dict, List, Sequence

from .schema import GIS_FLAG, GIS_PARAMS, PARAMS, Param, Task, param_by_name


def _as_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if str(x) != ""]
    return [s for s in re.split(r"[\s,;]+", str(v).strip()) if s]


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    f = float(v)
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)


def validate(values: Dict[str, Any], task: Task = None) -> List[str]:
    errs: List[str] = []
    if not values.get("in_path"):
        errs.append("Input path is required.")
    if not values.get("sensor_mode"):
        errs.append("Sensor mode (ALS / ULS / TLS) is required.")
    for p in PARAMS:
        v = values.get(p.name)
        if v in (None, "", []):
            continue
        if p.kind == "choice" and v not in p.choices:
            errs.append(f"{p.label}: '{v}' is not one of {', '.join(p.choices)}.")
        elif p.kind == "multichoice":
            bad = [x for x in _as_list(v) if x not in p.choices]
            if bad:
                errs.append(f"{p.label}: unknown value(s) {', '.join(bad)}.")
        elif p.kind in ("float", "int"):
            try:
                n = float(v)
            except (TypeError, ValueError):
                errs.append(f"{p.label}: '{v}' is not a number.")
                continue
            if p.minimum is not None and n < p.minimum:
                errs.append(f"{p.label}: must be >= {p.minimum:g}.")
            if p.maximum is not None and n > p.maximum:
                errs.append(f"{p.label}: must be <= {p.maximum:g}.")
        elif p.kind == "floatlist":
            try:
                [float(x) for x in _as_list(v)]
            except ValueError:
                errs.append(f"{p.label}: expected numbers separated by spaces.")
    return errs


def build_command(engine: Sequence[str], values: Dict[str, Any]) -> List[str]:
    """``engine`` is the argv prefix, e.g. ['/path/to/fastgc'] or [python, '-m', 'fastgc'].

    Values equal to None / '' are omitted so fastgc applies its own defaults.
    """
    argv: List[str] = list(engine)
    argv += ["--in_path", str(values["in_path"])]
    if values.get("out_dir"):
        argv += ["--out_dir", str(values["out_dir"])]
    for p in PARAMS:
        v = values.get(p.name)
        if p.kind == "tristate":
            if v in ("on", True):
                argv.append("--" + p.flags[0])
            elif v in ("off", False):
                argv.append("--" + p.flags[1])
            continue
        if v is None or v == "" or v == []:
            continue
        if p.kind == "bool":
            if v:
                argv.append(p.flag)
        elif p.kind in ("choice", "str"):
            argv += [p.flag, str(v)]
        elif p.kind in ("float", "int"):
            argv += [p.flag, _num(v)]
        elif p.kind == "multichoice":
            items = _as_list(v)
            if "all" in items:
                items = ["all"]
            if items:
                argv += [p.flag] + items
        elif p.kind in ("floatlist", "strlist"):
            items = _as_list(v)
            if p.kind == "floatlist":
                items = [_num(x) for x in items]
            if items:
                argv += [p.flag] + items
    extra = values.get("extra_args")
    if extra:
        argv += shlex.split(str(extra), posix=True)
    return argv


def display_command(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def build_gis_command(engine: Sequence[str], values: Dict[str, Any], out_dir: str) -> List[str]:
    """``fastgc gis ...``: sample plots and clip them out of the point cloud into ``out_dir``."""
    argv: List[str] = list(engine) + ["gis", "--in_path", str(values["in_path"]), "--out_dir", str(out_dir),
                                      "--sensor_mode", str(values["sensor_mode"])]
    for p in GIS_PARAMS:
        v = values.get(p.name)
        if v is None or v == "":
            continue
        flag = "--" + GIS_FLAG.get(p.name, p.name)
        argv += [flag, _num(v) if p.kind in ("float", "int") else str(v)]
    return argv
