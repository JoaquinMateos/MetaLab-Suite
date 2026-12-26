"""Record anything you want to plot, step by step, and save it with the run.

``Tracer`` is a tiny mixin used by every ``BaseSolver`` in the suite. Inside
your solver, call it once per step with whatever you want to visualise later::

    self.trace(best=best_value, mean=float(population.mean()))
    self.trace(positions=population.copy())      # arrays become JSON lists

Each keyword becomes a **named series** with one entry per call. At the end of
the run the series are written into the result JSON under ``"traces"`` (which
is saved under ``solutions/``), and the GUI draws every numeric series
automatically in its "Your traces" section.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays and containers to JSON-friendly values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return value


class Tracer:
    """Named per-step series collected by a solver for its graphics."""

    def __init__(self) -> None:
        self.traces: dict[str, list[Any]] = {}

    def trace(self, **values: Any) -> None:
        """Append one entry to each named series, e.g. ``self.trace(best=..., mean=...)``."""
        for key, value in values.items():
            self.traces.setdefault(key, []).append(to_jsonable(value))

    def traces_dict(self) -> dict[str, list[Any]]:
        """The recorded series as a plain JSON-ready dictionary."""
        return {key: list(series) for key, series in self.traces.items()}

    def save_traces(self, path: str | Path) -> Path:
        """Save the series to their own JSON file (optional: the run JSON has them too)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.traces_dict(), indent=2), encoding="utf-8")
        return path
