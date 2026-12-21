"""Common constants and file helpers for VitalDB EEG-BIS pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Union

DEFAULT_TRACKS = [
    "BIS/EEG1_WAV",
    "BIS/EEG2_WAV",
    "BIS/BIS",
    "BIS/SQI",
]

RAW_COLUMNS = ["EEG1", "EEG2", "BIS", "SQI"]


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if missing and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: Union[str, Path]) -> Path:
    """Write JSON data as formatted UTF-8 text."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return p
