"""Shared core for the FAST-GC QGIS and CloudCompare front ends.

Pure standard library: it never imports ``fastgc`` itself. FAST-GC is run as a
subprocess from its own Python (3.12-3.14) environment, so the host
application's embedded Python (QGIS, CloudCompare) can be any version.
"""
__version__ = "0.2.1"

CITATION = ("Fareed, N.; Numata, I.; Silva, C.A.; Prichard, S.J. FAST-GC: A Fully Adaptive Self-Tuning "
            "Ground Classification Algorithm for Multi-Platform LiDAR Sensors. Sensors 2026, 26(21), 7032. "
            "https://doi.org/10.3390/s26217032")

from .schema import PARAMS, TASKS, SENSORS, param_by_name, task_by_id  # noqa: F401
from .command import build_command, validate  # noqa: F401
from .runner import Runner, RunResult, parse_progress  # noqa: F401
from .environment import (  # noqa: F401
    EngineNotFound, find_engine, engine_version, install_engine, managed_venv_dir,
)
from .outputs import discover_outputs, ProductOutput  # noqa: F401
from .runs import RunInfo, resolve_run, last_run  # noqa: F401
from .pipeline import run_task, plan, StageResult  # noqa: F401
