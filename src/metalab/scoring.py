"""Shared helpers for the Codabench ingestion / scoring programs.

Each problem keeps its own *rules* (how a run is executed, validated and
scored), but the plumbing --- finding the instances and the submission,
importing it, locating a solver class, reading predictions and reference data
--- is identical and lives here.
"""

from __future__ import annotations

import html
import inspect
import json
from pathlib import Path
from types import ModuleType

from metalab.workspace import load_module  # noqa: F401  (re-exported for the autograders)


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------
def find_instances(input_dir: Path) -> list[Path]:
    """Instance JSON files, preferring an ``instances/`` sub-directory."""
    for sub in (input_dir / "instances", input_dir):
        if sub.is_dir():
            files = sorted(p for p in sub.glob("*.json") if not p.name.startswith("."))
            if files:
                return files
    return []


def find_submission(submission_dir: Path) -> Path | None:
    """Locate the solver script inside a submission (file or directory)."""
    if submission_dir.is_file():
        return submission_dir
    if not submission_dir.is_dir():
        return None
    preferred = submission_dir / "solver.py"
    if preferred.exists():
        return preferred
    candidates = [p for p in sorted(submission_dir.glob("*.py")) if p.name != "__init__.py"]
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        if any(token in text for token in ("Base", "def solve", "def reoptimize")):
            return candidate
    return candidates[0] if candidates else None


def find_solver_class(
    module: ModuleType, base_cls: type, method_name: str | None = None
) -> type:
    """Return the first concrete subclass of ``base_cls`` defined in ``module``.

    When ``method_name`` is provided (e.g. ``"solve"``), a concrete class
    defined in the submission module that implements that method is also
    accepted. This lets students upload a complete ``student_<problem>.py``
    file that re-declares its own abstract base class instead of importing the
    provided one.
    """
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, base_cls)
            and value is not base_cls
            and not inspect.isabstract(value)
        ):
            return value
    if method_name is not None:
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and value is not base_cls
                and not inspect.isabstract(value)
                and getattr(value, "__module__", None) == module.__name__
                and not value.__name__.startswith("Base")
                and callable(getattr(value, method_name, None))
            ):
                return value
    raise ValueError(f"submission defines no concrete {base_cls.__name__} subclass")


# ---------------------------------------------------------------------------
# Predictions / reference
# ---------------------------------------------------------------------------
def load_predictions(input_dir: Path) -> dict:
    """Read the ingestion output (``res/predictions.json`` or legacy ``.txt``)."""
    for candidate in (
        input_dir / "res" / "predictions.json",
        input_dir / "predictions.json",
        input_dir / "res" / "predictions.txt",
        input_dir / "predictions.txt",
    ):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise SystemExit(f"no predictions file found under {input_dir}")


def load_reference(input_dir: Path) -> dict:
    """Optional reference data.

    Two shapes are supported: a single ``reference.json`` mapping (returned
    as-is) or a directory of instance JSON files carrying ``name`` and
    ``optimum`` (mapped by ``name``).
    """
    for candidate in (input_dir / "ref" / "reference.json", input_dir / "reference.json"):
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    for sub in (input_dir / "ref", input_dir / "instances", input_dir):
        if sub.is_dir():
            reference: dict[str, dict] = {}
            for path in sorted(sub.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict) and "name" in data and "optimum" in data:
                    reference[data["name"]] = data
            if reference:
                return reference
    return {}


# ---------------------------------------------------------------------------
# Codabench output
# ---------------------------------------------------------------------------
def write_scores(
    output_dir: Path,
    score: float,
    per_instance: dict[str, float],
    title: str = "Submission results",
) -> Path:
    """Write Codabench-compatible ``scores.json`` and ``detailed_results.html``.

    ``scores.json`` contains scalar keys only (``score`` plus one key per
    instance) so every value can be mapped to a leaderboard column.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, float] = {"score": float(score)}
    for name, value in per_instance.items():
        scores[str(name)] = float(value)
    scores_path = output_dir / "scores.json"
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")

    rows = "\n".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{float(value):.6g}</td></tr>"
        for name, value in per_instance.items()
    )
    document = (
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;}"
        "table{border-collapse:collapse;}td,th{border:1px solid #cbd5e1;"
        "padding:6px 12px;text-align:right;}td:first-child,th:first-child{text-align:left;}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p><strong>Overall score:</strong> {float(score):.6g}</p>"
        "<table><thead><tr><th>Instance</th><th>Score</th></tr></thead><tbody>"
        f"{rows}</tbody></table></body></html>\n"
    )
    (output_dir / "detailed_results.html").write_text(document, encoding="utf-8")
    return scores_path
