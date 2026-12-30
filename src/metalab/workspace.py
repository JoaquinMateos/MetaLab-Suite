"""Problem workspace + solver runner shared by every GUI and autograder.

A :class:`ProblemWorkspace` describes the folder layout of one problem::

    <problem>/
      student_<p>.py, random_search_<p>.py     # student-facing solvers
      instances/  solutions/
      given/  autograder/

It discovers instances and solver scripts, and runs a solver script in a
subprocess under the uniform command-line contract
``--instance <json> --out <json> --seed <int>`` with a wall-clock and a CPU
timeout.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_module(path: str | Path, prefix: str = "module") -> ModuleType:
    """Import a Python file as a module (used for submissions and figure hooks)."""
    path = Path(path)
    parent = str(path.parent.resolve())
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(f"{prefix}_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Solver runner (subprocess + strict wall/CPU timeout)
# ---------------------------------------------------------------------------
def _cpu_limiter(cpu_seconds: float):
    """Return a ``preexec_fn`` enforcing a hard CPU-time limit (POSIX)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX platforms
        return None

    def _limit() -> None:  # pragma: no cover - runs in the child process
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_seconds), int(cpu_seconds) + 1))

    return _limit


def run_solver_script(
    script: str | Path,
    instance: str | Path,
    out: str | Path,
    seed: int = 0,
    wall_limit: float = 60.0,
    cpu_limit: float | None = None,
    cwd: str | Path = REPO_ROOT,
) -> dict:
    """Run a solver script in a subprocess and return its parsed JSON result.

    The solver must accept ``--instance --out --seed`` and write a JSON object
    to ``--out``. Returns ``{"ok", "result", "error", "runtime_s"}``.
    """
    out = Path(out)
    cpu_seconds = wall_limit if cpu_limit is None else cpu_limit
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        str(Path(script).resolve()),
        "--instance",
        str(Path(instance).resolve()),
        "--out",
        str(out.resolve()),
        "--seed",
        str(seed),
    ]

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=wall_limit,
            preexec_fn=_cpu_limiter(cpu_seconds),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "result": None,
            "error": f"timeout: exceeded the {wall_limit:g}s wall / {cpu_seconds:g}s CPU limit",
            "runtime_s": time.perf_counter() - started,
        }

    runtime = time.perf_counter() - started
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        return {
            "ok": False,
            "result": None,
            "error": f"solver exited with code {proc.returncode}: " + " | ".join(tail),
            "runtime_s": runtime,
        }
    if not out.exists():
        return {"ok": False, "result": None, "error": "solver produced no output file",
                "runtime_s": runtime}
    return {
        "ok": True,
        "result": json.loads(out.read_text(encoding="utf-8")),
        "error": None,
        "runtime_s": runtime,
    }


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
@dataclass
class ProblemWorkspace:
    """Paths and helpers for one problem folder."""

    folder: Path
    repo_root: Path = REPO_ROOT
    non_solver_files: frozenset[str] = frozenset({"__init__.py", "run_local.py"})

    @classmethod
    def from_app(
        cls,
        app_file: str | Path,
        extra_non_solver_files: Iterable[str] = (),
    ) -> ProblemWorkspace:
        """Build the workspace from a GUI file located in ``<problem>/given/``."""
        return cls(
            folder=Path(app_file).resolve().parents[1],
            non_solver_files=frozenset({"__init__.py", "run_local.py"})
            | frozenset(extra_non_solver_files),
        )

    # -- directories --------------------------------------------------------
    @property
    def instances_dir(self) -> Path:
        return self.folder / "instances"

    @property
    def solutions_dir(self) -> Path:
        return self.folder / "solutions"

    @property
    def given_dir(self) -> Path:
        return self.folder / "given"

    # -- discovery ----------------------------------------------------------
    def instances(self) -> list[Path]:
        return sorted(self.instances_dir.glob("*.json"))

    def solvers(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("*.py") if p.name not in self.non_solver_files)
