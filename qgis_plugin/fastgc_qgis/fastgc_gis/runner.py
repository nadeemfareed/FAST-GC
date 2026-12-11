"""Run fastgc as a subprocess, stream its log, parse progress, support cancel."""
import os
import re
import signal
import subprocess  # nosec B404 -- used only with fixed argv/argv[0] from controlled discovery, never shell=True; see call sites
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# "FAST-GC | [████░░] |  16.7% | 1/6 | ..."  (stage name, percent)
# Real engine lines carry an optional sensor column:
#   "TILING | ALS | [██░░] |  25.0% | 1/4 | 1.12 tiles/s | elapsed 0.89s | ETA 2.67s | CPU 52% | ..."
_PROGRESS = re.compile(r"^\s*(?P<stage>[A-Za-z0-9_\-\. ]+?)\s*\|(?:\s*[A-Za-z0-9_\-]+\s*\|)?\s*\[[^\]]*\]\s*\|"
                       r"\s*(?P<pct>\d+(?:\.\d+)?)%(?P<rest>.*)$")


def parse_progress(line: str):
    """Return (stage, percent) for a fastgc progress line, else None."""
    d = parse_progress_detail(line)
    return (d[0], d[1]) if d else None


def parse_progress_detail(line: str):
    """(stage, percent, detail) e.g. ('FAST-GC', 25.0, '1/4 tiles · ETA 09:53'), else None."""
    m = _PROGRESS.match(line)
    if not m:
        return None
    rest = m.group("rest")
    count = re.search(r"\|\s*(\d+/\d+)\s*\|", rest)
    eta = re.search(r"ETA\s+([0-9:.hms ]+?)\s*(?:\||$)", rest)
    el = re.search(r"elapsed\s+([0-9:.hms ]+?)\s*(?:\||$)", rest)
    parts = []
    if count:
        parts.append(count.group(1))
    if el:
        parts.append("elapsed " + el.group(1).strip())
    if eta:
        parts.append("ETA " + eta.group(1).strip())
    return m.group("stage").strip(), float(m.group("pct")), " · ".join(parts)


_STAGE_NAMES = {
    "TILING": "Tiling", "PROCESSING": "Processing", "FAST-GC": "Ground classification",
    "FAST-DEM": "DEM", "FAST-DSM": "DSM", "FAST-NORMALIZED": "Normalised cloud", "FAST-CHM": "CHM",
    "FAST-TERRAIN": "Terrain and hydrology", "FAST-STRUCTURE": "Forest structure",
    "FAST-ITD": "Tree detection", "MERGE": "Merging",
}


def friendly_stage(stage: str) -> str:
    """'FAST-GC' -> 'Ground classification'; 'MERGE FAST-CHM' -> 'Merging CHM'."""
    st = stage.strip().upper().replace("_", "-")
    if st.startswith("MERGE "):
        return "Merging " + friendly_stage(st[6:])
    return _STAGE_NAMES.get(st, stage.strip().title())


_DONE = re.compile(r"^\[DONE\]\s+(?P<name>[A-Za-z0-9\-_]+)(?:\s*\|\s*\w+)?\s*:\s*(?P<rest>.*)$")


def parse_done(line: str):
    """Message for a finished fastgc stage, e.g. '✔ Ground classification: 4 tiles (29.5 s)', else None."""
    m = _DONE.match(line)
    if not m:
        return None
    rest = m.group("rest")
    elapsed = re.search(r"elapsed=([\d.]+)s", rest)
    failed = re.search(r"failed=(\d+)", rest)
    what = rest.split("|")[0].strip()
    msg = f"{friendly_stage(m.group('name'))}" + (f": {what}" if what else "")
    if elapsed:
        msg += f" ({float(elapsed.group(1)):.1f} s)"
    if failed and int(failed.group(1)) > 0:
        return f"✘ {msg} — {failed.group(1)} failed"
    return f"✔ {msg}"


@dataclass
class RunResult:
    returncode: int
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.cancelled


class Runner:
    """Thread-safe: ``cancel()`` may be called from the GUI thread while ``run`` blocks elsewhere."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._cancelled = threading.Event()

    def run(self, argv: Sequence[str],
            on_line: Optional[Callable[[str], None]] = None,
            on_progress: Optional[Callable[..., None]] = None,
            cwd: Optional[str] = None) -> RunResult:
        from .environment import clean_env      # never leak the host app's Python/GDAL/PROJ into fastgc
        env = clean_env({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = (subprocess.CREATE_NO_WINDOW |
                                   subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            kw["start_new_session"] = True
        self._cancelled.clear()
        # `argv` is always a CLI command this plugin itself assembled (pipeline.py's _*_cmd() helpers), never raw
        # text from a file, network response, or other untrusted source; shell=False (the default).
        self._proc = subprocess.Popen(  # nosec B603
            list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            cwd=cwd, env=env, bufsize=0, **kw)
        buf = b""
        stream = self._proc.stdout
        while True:
            chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
            if not chunk:
                break
            buf += chunk
            # progress bars redraw with \r; treat \r and \n as line ends
            parts = re.split(rb"[\r\n]+", buf)
            buf = parts.pop()
            for raw in parts:
                self._emit(raw, on_line, on_progress)
        if buf:
            self._emit(buf, on_line, on_progress)
        rc = self._proc.wait()
        stream.close()
        return RunResult(rc, self._cancelled.is_set())

    @staticmethod
    def _emit(raw: bytes, on_line, on_progress):
        line = raw.decode("utf-8", errors="replace").rstrip()
        if not line:
            return
        prog = parse_progress_detail(line)
        if prog and on_progress:
            on_progress(friendly_stage(prog[0]), prog[1], prog[2])
        if on_line:
            on_line(line)

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self):
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        self._cancelled.set()
        try:
            if sys.platform == "win32":
                # fixed argv targeting only our own tracked child PID; no external input involved. Full path isn't
                # used because taskkill is a built-in Windows command with no filesystem presence to pin to; it is
                # always resolved from the trusted System32 directory via PATH.
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],  # nosec B603 B607
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:  # nosec B110 -- best-effort cancel; proc.kill() right below is the real fallback
            try:
                proc.kill()
            except Exception:  # nosec B110 -- the process may have already exited between the two kill attempts
                pass
