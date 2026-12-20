"""Where the (large) data lives.

Order: MOFGAP_DATA environment variable, then the path written in data_dir.txt
(not tracked by git), then ./data.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LOCAL = ROOT / "data_dir.txt"


def data_dir() -> Path:
    if os.environ.get("MOFGAP_DATA"):
        return Path(os.environ["MOFGAP_DATA"])
    if _LOCAL.exists():
        return Path(_LOCAL.read_text(encoding="utf-8").strip())
    return ROOT / "data"


RAW = data_dir() / "raw"
PROCESSED = data_dir() / "processed"
