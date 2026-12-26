"""Problem workspace + solver runner shared by every GUI and autograder.

A :class:`ProblemWorkspace` describes the folder layout of one problem::

    <problem>/
      student_<p>.py, random_search_<p>.py     # student-facing solvers
      instances/  solutions/
      given/  autograder/

It discovers instances and solver scripts, lists the editable project files
(for the GUI editor), and runs a solver script in a subprocess under the
uniform command-line contract ``--instance <json> --out <json> --seed <int>``
with a wall-clock and a CPU timeout.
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

# Directories never shown in the file explorer / never walked.
_SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".mypy_cache", ".ipynb_checkpoints", "node_modules",
}
_TEXT_SUFFIXES = {
    ".py", ".md", ".toml", ".json", ".txt", ".tex", ".yaml", ".yml", ".cfg", ".ini",
}
_TEXT_NAMES = {"LICENSE", ".gitignore", ".python-version"}
_MAX_EDITABLE_BYTES = 400_000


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

    # -- project files (for the GUI editor) ---------------------------------
    def project_files(self) -> list[str]:
        """Sorted repo-relative paths of editable text files.

        Skips caches, virtual environments and embedded git repositories (e.g. a
        nested clone), which should never show up in the GUI editor.
        """
        files: list[str] = []
        root = self.repo_root
        for dirpath, dirnames, filenames in os.walk(root):
            current = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _SKIP_DIRS and not (current / d / ".git").exists()
            )
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.suffix.lower() not in _TEXT_SUFFIXES and name not in _TEXT_NAMES:
                    continue
                try:
                    if path.stat().st_size > _MAX_EDITABLE_BYTES:
                        continue
                except OSError:
                    continue
                files.append(path.relative_to(root).as_posix())
        return sorted(files)

    def resolve(self, rel: str) -> Path:
        """Resolve a repo-relative path, refusing anything outside the repo."""
        root = self.repo_root.resolve()
        path = (root / rel).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"path escapes the repository: {rel}")
        return path

    def read_text(self, rel: str) -> str:
        return self.resolve(rel).read_text(encoding="utf-8")

    def write_text(self, rel: str, content: str) -> Path:
        path = self.resolve(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path
