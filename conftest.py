"""Make the src-layout package importable for tests without requiring an editable install
(the project is built with maturin, so a full `pip install -e .` needs a Rust toolchain)."""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
