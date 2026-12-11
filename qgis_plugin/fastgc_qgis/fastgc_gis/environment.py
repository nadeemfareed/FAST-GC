"""Find or install the FAST-GC engine (the ``fastgc`` console script).

QGIS and CloudCompare embed their own Python, usually older than the 3.12+ that
fastgc needs, so fastgc lives in a separate environment that we create on demand.
"""
import os
import re
import shutil
import subprocess  # nosec B404 -- used only with fixed argv/argv[0] from controlled discovery, never shell=True; see call sites
import sys
from pathlib import Path
from typing import Tuple, Callable, List, Optional

from .settings import _path as settings_file

MIN_PY = (3, 12)
MAX_PY = (3, 14)
_PY_PREFERENCE = {(3, 13): 0, (3, 12): 1, (3, 14): 2}   # 3.14 last: some wheels (PySide6) do not load there yet


class EngineNotFound(RuntimeError):
    pass


def _flags():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def managed_venv_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "fastgc-gis" / "venv"


def _venv_bin(venv: Path, name: str) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / (name + ".exe")
    return venv / "bin" / name


_HOST_ENV = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE",
             "PYTHONPLATLIBDIR", "VIRTUAL_ENV", "CONDA_PREFIX", "GDAL_DATA", "GDAL_DRIVER_PATH", "GDAL_PLUGINS",
             "PROJ_LIB", "PROJ_DATA", "QGIS_PREFIX_PATH", "OSGEO4W_ROOT", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH",
             "GEOTIFF_CSV", "GDAL_FILENAME_IS_UTF8")
_HOST_PATH_WORDS = ("qgis", "osgeo4w", "cloudcompare")


def clean_env(extra: Optional[dict] = None) -> dict:
    """Environment for child Pythons with everything inherited from QGIS / CloudCompare removed
    (their PYTHONHOME, GDAL/PROJ data folders and program folders on PATH would break fastgc)."""
    env = dict(os.environ)
    for k in _HOST_ENV:
        env.pop(k, None)
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                  if p and not any(w in p.lower() for w in _HOST_PATH_WORDS))
    env["PYTHONNOUSERSITE"] = "1"          # never pick up packages from the user's global site-packages
    env["PIP_USER"] = "0"                   # pip must install into the venv, not --user
    env["PIP_REQUIRE_VIRTUALENV"] = "0"
    env.update(extra or {})
    return env


def _run(argv, timeout=30, with_error=False):
    try:
        # argv[0] is always a path this module discovered itself (find_engine()/find_python(), or a path the user
        # set in the plugin's own settings dialog), never a string built from file content or network input;
        # shell=False (the default) throughout, so there is no shell-metacharacter risk either.
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=clean_env(),  # nosec B603
                           stdin=subprocess.DEVNULL, **_flags())
        out = (r.stdout + r.stderr).strip()
        if with_error:
            return r.returncode == 0, out
        return out if r.returncode == 0 else None
    except Exception as e:  # noqa: BLE001
        return (False, str(e)) if with_error else None


def engine_version(exe: str) -> Optional[str]:
    """'0.2.1' if ``exe`` is a working fastgc, else None."""
    out = _run([exe, "--version"])
    m = re.search(r"(\d+\.\d+(?:\.\d+)?\S*)", out or "")
    return m.group(1) if m else None


def _version_tuple(v: str) -> Tuple[int, ...]:
    """'0.3.0' -> (0, 3, 0); a trailing pre-release/build tag (e.g. '0.3.0rc1') is dropped, not parsed."""
    parts = []
    for p in v.split("."):
        m = re.match(r"\d+", p)
        parts.append(int(m.group(0)) if m else 0)
    return tuple(parts)


def engine_supports(exe: str, min_version: Tuple[int, ...]) -> bool:
    """True if ``exe``'s reported version is >= ``min_version`` (e.g. ``(0, 3, 0)``). False (not an exception) for
    an engine that doesn't start, or whose version can't be parsed -- callers should treat that as "assume the
    older, more conservative behaviour" rather than fail the whole run over a version check."""
    v = engine_version(exe)
    if not v:
        return False
    return _version_tuple(v) >= min_version


def find_engine(configured: str = "") -> str:
    """Resolve the fastgc executable: configured path > managed venv > PATH."""
    cands: List[str] = []
    if configured:
        cands.append(configured)
    cands.append(str(_venv_bin(managed_venv_dir(), "fastgc")))
    which = shutil.which("fastgc")
    if which:
        cands.append(which)
    for c in cands:
        if c and Path(c).exists() and engine_version(c):
            return c
    # an engine the user already installed (conda / python.org / uv environment)
    for py in _extra_python_candidates():
        p = Path(py)
        for c in (p.parent / "Scripts" / "fastgc.exe", p.parent / "fastgc.exe", p.parent / "fastgc"):
            if c.exists() and engine_version(str(c)):
                return str(c)
    raise EngineNotFound(
        "The FAST-GC engine was not found. Install it from the plugin menu "
        "(FAST-GC > Install / update engine) or run:  python -m pip install fastgc  "
        "(requires Python 3.12-3.14), then set its path in the FAST-GC settings.")


def _py_version(exe: str):
    out = _run([exe, "-c", "import sys;print('%d.%d'%sys.version_info[:2])"])
    try:
        a, b = out.split(".")
        return int(a), int(b)
    except Exception:
        return None


def _host_dirs() -> set:
    """Folders of the application we are embedded in (QGIS, CloudCompare): their Python is not usable."""
    out = set()
    for p in (sys.executable, getattr(sys, "_base_executable", ""), sys.prefix,
              os.environ.get("QGIS_PREFIX_PATH", ""), os.environ.get("OSGEO4W_ROOT", "")):
        if p:
            q = p if os.path.isdir(p) else os.path.dirname(p)
            out.add(os.path.normcase(os.path.realpath(q)))
    return out


def _is_host_python(path: str) -> bool:
    rp = os.path.normcase(os.path.realpath(path))
    low = rp.lower()
    if "qgis" in low or "cloudcompare" in low or "osgeo4w" in low:
        return True
    return any(rp == d or rp.startswith(d + os.sep) or os.path.dirname(rp) == d for d in _host_dirs())


def _can_make_venv(exe: str) -> bool:
    return _run([exe, "-c", "import venv, ensurepip, sys; print(1)"]) is not None


def _extra_python_candidates() -> List[str]:
    """Pythons in the usual places that are often not on PATH (python.org, conda, uv, pyenv)."""
    out: List[str] = []
    home = Path.home()
    win = sys.platform == "win32"
    exe = "python.exe" if win else "bin/python"
    if win:
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        for r in (local / "Programs" / "Python", Path(os.environ.get("ProgramFiles", "C:/Program Files")), Path("C:/")):
            for v in ("314", "313", "312"):
                for p in (r / f"Python{v}" / "python.exe", r / "Python" / f"Python{v}" / "python.exe"):
                    if p.exists():
                        out.append(str(p))
        uvdirs = [Path(os.environ.get("APPDATA", "")) / "uv" / "python", local / "uv" / "python"]
        pyenv = [home / ".pyenv" / "pyenv-win" / "versions"]
    else:
        for p in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"):
            if Path(p).exists():
                out.append(p)
        uvdirs = [home / ".local" / "share" / "uv" / "python", home / "Library" / "Application Support" / "uv" / "python"]
        pyenv = [home / ".pyenv" / "versions"]
    # conda-style installs: the base interpreter and every environment in it
    conda_roots = [home / n for n in ("anaconda3", "miniconda3", "miniforge3", "mambaforge", "micromamba", ".conda")]
    conda_roots += [Path(os.environ.get("ProgramData", "C:/ProgramData")) / n
                    for n in ("anaconda3", "miniconda3")] if win else []
    conda_roots += [Path(p) for p in os.environ.get("CONDA_PREFIX", "").split(os.pathsep) if p]
    for r in conda_roots:
        out.append(str(r / exe))
        for envs in (r / "envs", ):
            if envs.is_dir():
                out += [str(e / exe) for e in sorted(envs.iterdir(), reverse=True)]
    for d in uvdirs + pyenv:                      # uv / pyenv keep one folder per version
        if d.is_dir():
            out += [str(e / exe) for e in sorted(d.iterdir(), reverse=True)]
            out += [str(e / "install" / exe) for e in sorted(d.iterdir(), reverse=True)]
    return out


def find_python() -> Optional[str]:
    """A real CPython 3.12-3.14 that can create venvs, never the host app's own interpreter."""
    from . import settings
    cands: List[str] = []
    configured = settings.get("python_path", "")
    if configured:
        cands.append(configured)
    if sys.platform == "win32":
        for v in ("3.14", "3.13", "3.12"):
            out = _run(["py", f"-{v}", "-c", "import sys;print(sys.executable)"])
            if out:
                cands.append(out.splitlines()[-1])
    for v in ("3.14", "3.13", "3.12"):
        w = shutil.which(f"python{v}")
        if w:
            cands.append(w)
    cands += _extra_python_candidates()
    for n in ("python3", "python"):
        w = shutil.which(n)
        if w:
            cands.append(w)
    seen = set()
    found: List[Tuple[int, str]] = []
    for c in cands:
        key = os.path.normcase(os.path.realpath(c))
        if key in seen or not Path(c).exists():
            continue
        seen.add(key)
        if _is_host_python(c) and c != configured:
            continue
        v = _py_version(c)
        if v and MIN_PY <= v <= MAX_PY and _can_make_venv(c):
            if c == configured:
                return c
            found.append((_PY_PREFERENCE.get(v, 9), c))
            if v in ((3, 13), (3, 12)):          # a preferred version: no need to look further
                return c
    return min(found, key=lambda t: t[0])[1] if found else None


def install_engine(on_line: Optional[Callable[[str], None]] = None, upgrade: bool = True,
                   version: str = "") -> str:
    """Create the managed venv and ``pip install fastgc`` from PyPI. Returns the exe path."""
    say = on_line or (lambda s: None)
    py = find_python()
    if not py:
        raise EngineNotFound(
            "No usable Python 3.12-3.14 found. QGIS' and CloudCompare's own Python cannot be used. "
            "Install Python 3.12, 3.13 or 3.14 from python.org (or create a conda environment with python=3.12: conda create -n fastgc python=3.12), "
            "then retry. If it is installed in an unusual place, set \"python_path\" in the FAST-GC settings file "
            "(" + str(settings_file()) + ").")
    venv = managed_venv_dir()
    vpy_path = _venv_bin(venv, "python")
    if vpy_path.exists():                   # a venv left by an earlier failed attempt may be broken or not isolated
        ok, out = _run([str(vpy_path), "-c", "import sys;print(int(sys.prefix!=sys.base_prefix));"
                        "print('%d.%d'%sys.version_info[:2])"], with_error=True)
        good = ok and out.split()[:1] == ["1"] and not _is_host_python(str(vpy_path))
        try:
            vv = tuple(int(x) for x in out.split()[-1].split("."))
            good = good and MIN_PY <= vv <= MAX_PY
        except Exception:
            good = False
        if not good:
            say(f"Existing environment {venv} is unusable; recreating it.")
            shutil.rmtree(venv, ignore_errors=True)
    if not _venv_bin(venv, "python").exists():
        say(f"Creating environment in {venv} using {py}")
        venv.parent.mkdir(parents=True, exist_ok=True)
        # `py` is a Python interpreter path resolved by find_python()/settings, not external input
        r = subprocess.run([py, "-m", "venv", str(venv)], capture_output=True, text=True, env=clean_env(),  # nosec B603
                           stdin=subprocess.DEVNULL, **_flags())
        if r.returncode != 0:
            raise RuntimeError(f"Could not create the environment with {py}:\n{(r.stdout + r.stderr).strip()}")
    vpy = str(_venv_bin(venv, "python"))
    spec = f"fastgc=={version}" if version else "fastgc>=0.2.1"
    cmd = [vpy, "-m", "pip", "install", "--disable-pip-version-check"] + (["--upgrade"] if upgrade else []) + [spec]
    say("Running: " + " ".join(cmd))
    # cmd is built entirely from `vpy` (our own freshly-created venv interpreter) and a fixed, hard-coded
    # pip/package-name argument list; nothing here comes from an untrusted source.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=clean_env(),  # nosec B603
                         stdin=subprocess.DEVNULL, **_flags())
    for line in p.stdout:
        say(line.rstrip())
    if p.wait() != 0:
        raise RuntimeError("pip failed; see the log above.")
    exe = str(_venv_bin(venv, "fastgc"))
    v = engine_version(exe)
    if not v:
        ok, out = _run([exe, "--version"], timeout=60, with_error=True)
        raise RuntimeError("fastgc installed but did not start. Output of 'fastgc --version':\n" + (out or "(none)"))
    say(f"FAST-GC {v} ready: {exe}")
    return exe


def ensure_engine(on_line: Optional[Callable[[str], None]] = None,
                  on_progress: Optional[Callable[[float], None]] = None) -> Tuple[str, bool]:
    """Return (exe, installed_now). Installs the engine into the managed venv if none is usable.

    ``on_progress`` receives 0-100 (a rough estimate derived from pip's output)."""
    from . import settings
    try:
        return find_engine(settings.get("engine_path", "")), False
    except EngineNotFound:
        pass
    n = {"seen": 0}
    expected = 60                              # typical number of pip output lines for fastgc

    def say(line):
        n["seen"] += 1
        if on_line:
            on_line(line)
        if on_progress:
            on_progress(min(95.0, 5.0 + 90.0 * n["seen"] / expected))
    exe = install_engine(say)
    settings.set("engine_path", exe)
    if on_progress:
        on_progress(100.0)
    return exe, True


def engine_python(engine: str) -> Optional[str]:
    """The Python interpreter of the venv that holds ``engine`` (has laspy, numpy, scipy, shapely, rasterio)."""
    engine = shutil.which(engine) or engine                      # a bare "fastgc" resolves through PATH
    try:
        if not Path(engine).exists():
            engine = find_engine(engine)
    except Exception:  # nosec B110 -- fall through to the glob-based search below if resolution fails
        pass
    exe = Path(engine)
    for c in (exe.with_name("python.exe"), exe.with_name("python"), exe.parent / "python3",
              exe.parent.parent / "python.exe", exe.parent.parent / "bin" / "python"):   # conda: <env>/Scripts/fastgc.exe
        if c.exists():
            return str(c)
    try:                                                          # last resort: the managed venv's interpreter
        for c in (_venv_bin(managed_venv_dir(), "python"),):
            if Path(c).exists():
                return str(c)
    except Exception:  # nosec B110 -- no managed venv yet is a normal, expected case, not a failure to surface
        pass
    return None


def ensure_gui_deps(engine: str, on_line: Optional[Callable[[str], None]] = None) -> str:
    """Make sure the engine's venv has a Qt binding (PySide6) so the FAST-GC window can run there, in its own
    process, instead of inside a host application (CloudCompare) whose Python has no Qt. Returns the venv Python."""
    py = engine_python(engine)
    if not py:
        raise RuntimeError("The FAST-GC engine's Python was not found.")
    # `py` is the engine venv's own interpreter (engine_python()); the import-check string is a fixed literal,
    # never user- or file-derived.
    r = subprocess.run([py, "-c", "import PySide6.QtWidgets"], capture_output=True, text=True, env=clean_env(),  # nosec B603
                       stdin=subprocess.DEVNULL, **_flags())
    if r.returncode == 0:
        return py
    if on_line:
        on_line("Installing the window toolkit (PySide6) into the FAST-GC environment, first time only ...")
    # same `py`; package name and flags are fixed literals, not external input.
    p = subprocess.Popen([py, "-m", "pip", "install", "--disable-pip-version-check", "PySide6-Essentials"],  # nosec B603
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=clean_env(),
                         stdin=subprocess.DEVNULL, **_flags())
    for line in p.stdout:
        if on_line:
            on_line(line.rstrip())
    if p.wait() != 0:
        raise RuntimeError("Could not install PySide6 into the FAST-GC environment; see the log.")
    r = subprocess.run([py, "-c", "import PySide6.QtWidgets"], capture_output=True, text=True, env=clean_env(),  # nosec B603 -- same rationale as above
                       stdin=subprocess.DEVNULL, **_flags())
    if r.returncode != 0:
        raise RuntimeError("PySide6 was installed but does not load in the FAST-GC environment "
                           "(Python version or runtime clash). Set \"python_path\" to a Python 3.12 or 3.13 and "
                           "delete the fastgc-gis environment folder to rebuild it.\n" + (r.stderr or "")[-600:])
    return py
