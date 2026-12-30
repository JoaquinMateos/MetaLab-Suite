"""Build ready-to-upload Codabench v2 competition bundles for MetaLab Suite.

Each generated bundle contains everything Codabench needs to run student
submissions and display results:

* ``competition.yaml`` (pages, task, phase, leaderboard, fact sheet);
* ``pages/``, ``terms.md`` and a generated ``logo.png``;
* ``input_data/instances/`` --- the shared seed-0 instances;
* ``reference_data/reference.json`` --- optional scoring reference overrides;
* ``ingestion_program/`` --- a self-contained ingestion entry point with the
  problem package and the shared ``metalab`` layer copied in;
* ``scoring_program/`` --- a self-contained scoring entry point;
* ``starting_kit/`` --- a solver template and a working baseline submission.

Run it from the repository root::

    uv run python codabench/build_bundles.py

The bundles are written to ``dist/codabench/`` (git-ignored) as both unzipped
directories and ``<problem>_bundle.zip`` archives ready to upload on Codabench.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT_DIR = ROOT / "dist" / "codabench"
DEFAULT_DOCKER_IMAGE = "codalab/codalab-legacy:py312"


@dataclass(frozen=True)
class ProblemSpec:
    folder: str
    title: str
    description: str
    student_file: str
    baseline_file: str
    score_summary: str
    sorting: str  # "asc" (lower is better) or "desc" (higher is better)
    instances_summary: str
    evaluation_details: str
    reference: dict = field(default_factory=dict)
    needs_simpy: bool = False


PROBLEMS: dict[str, ProblemSpec] = {
    "wind_farm_layout_optimization": ProblemSpec(
        folder="wind_farm_layout_optimization",
        title="MetaLab Suite — Wind Farm Layout Optimization",
        description=(
            "Place N turbines inside a terrain polygon to maximise expected power "
            "under the simplified Jensen wake model, avoiding exclusion zones and "
            "respecting minimum spacing."
        ),
        student_file="student_wflo.py",
        baseline_file="random_search_wflo.py",
        score_summary="mean normalised expected power (higher is better, capped at 1)",
        sorting="desc",
        instances_summary=(
            "* **`toy`** — 10 turbines, 2400 x 2400 m square terrain, one exclusion "
            "zone, 4 wind directions (3 speed bins).\n"
            "* **`hard`** — 24 turbines, irregular terrain with three exclusion zones, "
            "12 wind directions (4 speed bins)."
        ),
        evaluation_details=(
            "The ingestion program runs the submitted solver script as a subprocess "
            "on both instances under a wall-clock and CPU timeout (60 s each).\n\n"
            "* Every layout is checked for feasibility: turbines must lie inside the "
            "terrain, outside exclusion zones and respect the minimum spacing. An "
            "infeasible layout scores **0**.\n"
            "* Per-instance score: `min(1, expected_power_mw / reference_power_mw)`, "
            "where the reference power is the wake-free upper bound when no "
            "reference data is provided.\n"
            "* Overall `score`: mean over instances (higher is better)."
        ),
    ),
    "dynamic_drone_routing": ProblemSpec(
        folder="dynamic_drone_routing",
        title="MetaLab Suite — Dynamic Drone Routing Problem",
        description=(
            "Dispatch a drone fleet over a 480-minute workday with static and "
            "dynamically revealed orders, minimising distance, unserved orders and "
            "battery swaps while respecting payload capacity and battery range."
        ),
        student_file="student_ddrp.py",
        baseline_file="random_search_ddrp.py",
        score_summary=(
            "sum of per-instance costs Distance + 1000*Unserved + 10*Swaps "
            "(lower is better)"
        ),
        sorting="asc",
        instances_summary=(
            "* **`toy`** — 3 drones, capacity 3 kg, range 40, 8 static + 6 dynamic "
            "orders.\n"
            "* **`hard`** — 6 drones, capacity 2.5 kg, range 34, clustered demand: "
            "20 static + 25 dynamic orders."
        ),
        evaluation_details=(
            "The ingestion program runs the submitted policy inside the SimPy engine "
            "with a strict CPU timeout per dynamic event (2 s), a total wall budget "
            "per workday (120 s), and physical validation of payload, battery and "
            "range constraints.\n\n"
            "* Invalid plans (constraint violations, timeout or crash) cost **1e9**.\n"
            "* Valid per-instance cost: `Distance + 1000 * Unserved + 10 * Swaps` "
            "(lower is better).\n"
            "* Overall `score`: sum over instances."
        ),
        needs_simpy=True,
    ),
    "multimodal_continuous_optimization": ProblemSpec(
        folder="multimodal_continuous_optimization",
        title="MetaLab Suite — Multimodal Continuous Optimization",
        description=(
            "Find the global optimum of a multimodal continuous terrain using only a "
            "black-box evaluator callback and at most `max_evaluations` calls."
        ),
        student_file="student_mmco.py",
        baseline_file="random_search_mmco.py",
        score_summary="mean normalised distance to the hidden optimum (lower is better)",
        sorting="asc",
        instances_summary=(
            "* **`toy`** — 2-D Rastrigin, budget 2 000 evaluations, tolerance 1e-4.\n"
            "* **`hard`** — 10-D Schwefel, budget 100 000 evaluations, tolerance 1e-2."
        ),
        evaluation_details=(
            "The ingestion program runs the submitted solver against each terrain "
            "with a wall-clock and CPU timeout (60 s each) and the strict evaluation "
            "budget enforced by the environment.\n\n"
            "* A timeout, crash or over-budget call marks the instance **invalid**.\n"
            "* Per-instance error: "
            "`||best_x - optimum|| / (sqrt(n) * (upper - lower))` (lower is better).\n"
            "* Overall `score`: mean over instances; invalid instances receive "
            "penalty `1e9`."
        ),
    ),
    "bitnet_local_optimization": ProblemSpec(
        folder="bitnet_local_optimization",
        title="MetaLab Suite — BitNet Ternary Network Optimization",
        description=(
            "Train a tiny BitNet b1.58-style MLP whose weights and biases are strictly "
            "ternary {-1, 0, 1} using a black-box local-search metaheuristic under a "
            "fixed evaluation budget."
        ),
        student_file="student_bitnet.py",
        baseline_file="random_search_bitnet.py",
        score_summary="mean best classification cost across instances (lower is better)",
        sorting="asc",
        instances_summary=(
            "* **`toy`** — 2-D noisy XOR, architecture 2 -> 4 -> 1 (17 ternary "
            "parameters), budget 2 000 evaluations.\n"
            "* **`hard`** — 2-D Two Moons, architecture 2 -> 6 -> 4 -> 1 (51 ternary "
            "parameters), budget 15 000 evaluations."
        ),
        evaluation_details=(
            "The ingestion program runs the submitted solver against each instance "
            "under wall-clock and CPU timeouts (60 s each), the strict evaluation "
            "budget, and ternary validation `w in {-1, 0, 1}^D`. It also runs each "
            "submission twice with the same seed to verify deterministic execution.\n\n"
            "* Invalid runs (timeout, crash, non-ternary vector, budget exceeded or "
            "non-deterministic) receive penalty `1e9`.\n"
            "* To receive a score, the submitted best solution must reach accuracy "
            ">= 0.85 on both instances and strictly improve on the random-search "
            "baseline cost (`toy` < 0.5790764569, `hard` < 0.3308820718).\n"
            "* Per-instance score: best cost reported by the environment (lower is "
            "better); overall `score`: mean over instances."
        ),
        reference={
            "toy": {"min_accuracy": 0.85, "baseline_cost": 0.5790764569006517},
            "hard": {"min_accuracy": 0.85, "baseline_cost": 0.330882071782253},
        },
    ),
}


# ---------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------
def _yaml_str(text: str) -> str:
    return json.dumps(str(text))


def _copy_py_tree(source: Path, destination: Path) -> None:
    """Copy every Python file (except bytecode caches) preserving structure."""
    for path in sorted(source.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _copy_simpy(destination: Path) -> None:
    """Vendor the pure-Python SimPy package (DDRP needs it; py312 image has no SimPy)."""
    try:
        import simpy
    except ImportError as exc:  # pragma: no cover - depends on the build environment
        raise SystemExit(
            "SimPy is required to build the DDRP bundle (run `uv sync` first)."
        ) from exc
    source = Path(simpy.__file__).resolve().parent
    target = destination / "simpy"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _make_logo(path: Path, label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 2.0), dpi=110)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.text(
        0.5, 0.64, "MetaLab Suite", ha="center", va="center",
        color="white", fontsize=19, fontweight="bold", transform=ax.transAxes,
    )
    ax.text(
        0.5, 0.29, label, ha="center", va="center",
        color="#38bdf8", fontsize=10.5, transform=ax.transAxes,
    )
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _zip_directory(directory: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())


# ---------------------------------------------------------------------------
# Generated files
# ---------------------------------------------------------------------------
def _competition_yaml(spec: ProblemSpec, docker_image: str) -> str:
    return f"""# Codabench v2 competition bundle generated by codabench/build_bundles.py
version: 2
title: {_yaml_str(spec.title)}
description: {_yaml_str(spec.description)}
image: logo.png
terms: pages/terms.md
registration_auto_approve: true
docker_image: {_yaml_str(docker_image)}
enable_detailed_results: true
make_programs_available: true

pages:
  - title: Overview
    file: pages/overview.md
  - title: Data
    file: pages/data.md
  - title: Evaluation
    file: pages/evaluation.md

tasks:
  - index: 0
    name: Assignment task
    description: {_yaml_str(spec.description)}
    is_public: false
    input_data: input_data
    reference_data: reference_data
    scoring_program: scoring_program
    ingestion_program: ingestion_program

solutions: []

phases:
  - index: 0
    name: Assignment
    description: {_yaml_str(spec.description)}
    start: 2026-01-01
    end: 2035-12-31
    execution_time_limit: 900
    tasks:
      - 0
    starting_kit: starting_kit
    public_data: input_data

fact_sheet:
  method_name:
    key: method_name
    type: text
    title: Method name
    selection: ""
    is_required: "false"
    is_on_leaderboard: "true"

leaderboards:
  - index: 0
    title: Results
    key: Results
    submission_rule: Force_Last
    columns:
      - title: Overall score
        key: score
        index: 0
        sorting: {spec.sorting}
      - title: toy
        key: toy
        index: 1
        sorting: {spec.sorting}
      - title: hard
        key: hard
        index: 2
        sorting: {spec.sorting}
"""


def _overview_page(spec: ProblemSpec) -> str:
    return f"""# {spec.title}

{spec.description}

This is a **MetaLab Suite** coding assignment benchmark. The full development
suite (simulators, GUIs, tests and instructions) is available at
<https://github.com/JoaquinMateos/MetaLab-Suite>; see the problem's
`README.md` for the complete technical guide.

## How to submit

1. Develop and test your metaheuristic locally in `{spec.student_file}` (or in a
   new `.py` file defining a concrete solver subclass). Use `run_local.py` and
   the Streamlit GUI to inspect results and plots.
2. Zip your solver file(s). The zip may contain one `.py` file (for example
   `solver.py` or your `{spec.student_file}`) or several modules; at least one
   file must define your concrete solver class (or expose the solver CLI).
3. Open this benchmark on Codabench, go to **My Submissions** and upload the
   zip. The result appears on the **Results** leaderboard with the overall
   `score`, the per-instance `toy` and `hard` values, and a detailed results
   page.

The starting kit contains a solver template and a working baseline submission
you can upload immediately to see the pipeline end to end.

## Scoring at a glance

{spec.score_summary}. See the **Evaluation** page for the exact rules and
validation checks.
"""


def _data_page(spec: ProblemSpec) -> str:
    return f"""# Data

The benchmark uses the repository's shared **seed-0** instances. They are
committed to the MetaLab Suite repository and are also supplied to the
ingestion program under `input_data/instances/`.

## Instances

{spec.instances_summary}

Both instances are deterministic JSON files; they are available as public data
in this benchmark and in the repository under
`{spec.folder}/instances/`.
"""


def _evaluation_page(spec: ProblemSpec) -> str:
    return f"""# Evaluation

The ingestion program runs your submitted code on the two shared instances
(`toy` and `hard`) and writes `predictions.json`. The scoring program turns
those predictions into per-instance values and an overall score, written to
`scores.json` (also shown in the detailed results page).

## Checks and score

{spec.evaluation_details}

## Leaderboard columns

| Column | Meaning |
| --- | --- |
| `score` | Overall score ({'higher' if spec.sorting == 'desc' else 'lower'} is better) |
| `toy` | Per-instance value on `toy` |
| `hard` | Per-instance value on `hard` |

You can also include a **Method name** in the submission fact sheet; it is
shown alongside your result on the leaderboard.
"""


TERMS_PAGE = """# Terms

By participating in this benchmark you agree to submit your own work and to
respect the assignment rules of the MetaLab Suite. Do not modify the provided
simulators, generators or evaluation code to change results; the graders run
their own copies of the instances and simulators.

Results and detailed evaluation output are stored on Codabench and made
visible on the benchmark leaderboard according to the submission rules.
"""


def _starting_kit_readme(spec: ProblemSpec) -> str:
    return f"""# Starting kit — {spec.title}

This folder contains everything you need to prepare a Codabench submission.

* `solver.py` — a copy of the provided `{spec.student_file}` template. Implement
  your metaheuristic here (or in a separate module).
* `sample_submission.zip` — a working baseline submission (the provided random
  search) so you can test the Codabench pipeline immediately.

## Submit

1. Implement your solver and test it locally (see the repository README for
   `{spec.folder}`).
2. Create a zip containing your solver file(s), for example:

   ```bash
   zip submission.zip solver.py
   ```

3. On the Codabench benchmark page, open **My Submissions**, upload
   `submission.zip`, and wait for ingestion + scoring to finish.
4. Your result appears on the **Results** leaderboard and in the submission's
   detailed results page.

Your submission must define a concrete solver class (or, for script-based
problems, the same `--instance/--out/--seed` CLI contract as the provided
solver files). Only the Python files needed by your solver belong in the zip;
the simulator and shared MetaLab helpers are already available in the grading
environment.
"""


def _ingestion_wrapper(folder: str) -> str:
    return f'''"""Codabench ingestion entry point for {folder} (generated)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
for _path in (SRC, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
_existing = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = os.pathsep.join(
    entry for entry in (str(SRC), str(HERE), _existing) if entry
)

from {folder}.autograder.ingestion import main  # noqa: E402

if __name__ == "__main__":
    main()
'''


def _scoring_wrapper(folder: str) -> str:
    return f'''"""Codabench scoring entry point for {folder} (generated)."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
for _path in (SRC, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from {folder}.autograder.score import main  # noqa: E402

if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Bundle builder
# ---------------------------------------------------------------------------
def build_bundle(
    spec: ProblemSpec,
    out_dir: Path = DEFAULT_OUT_DIR,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> tuple[Path, Path]:
    """Build one competition bundle directory and its zip archive."""
    problem_dir = ROOT / spec.folder
    if not problem_dir.is_dir():
        raise SystemExit(f"problem folder not found: {problem_dir}")
    bundle_dir = out_dir / spec.folder
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Top-level metadata and documentation pages.
    (bundle_dir / "competition.yaml").write_text(
        _competition_yaml(spec, docker_image), encoding="utf-8"
    )
    _make_logo(bundle_dir / "logo.png", spec.folder.replace("_", " ").title())
    pages = bundle_dir / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    (pages / "overview.md").write_text(_overview_page(spec), encoding="utf-8")
    (pages / "data.md").write_text(_data_page(spec), encoding="utf-8")
    (pages / "evaluation.md").write_text(_evaluation_page(spec), encoding="utf-8")
    (pages / "terms.md").write_text(TERMS_PAGE, encoding="utf-8")

    # Input data: the shared instances.
    input_instances = bundle_dir / "input_data" / "instances"
    input_instances.mkdir(parents=True, exist_ok=True)
    for path in sorted((problem_dir / "instances").glob("*.json")):
        shutil.copy2(path, input_instances / path.name)

    # Reference data (optional overrides; always write a JSON object).
    reference_dir = bundle_dir / "reference_data"
    reference_dir.mkdir(parents=True, exist_ok=True)
    (reference_dir / "reference.json").write_text(
        json.dumps(spec.reference, indent=2), encoding="utf-8"
    )

    # Ingestion program: wrapper + copied packages + vendored SimPy if needed.
    ingestion_dir = bundle_dir / "ingestion_program"
    ingestion_dir.mkdir(parents=True, exist_ok=True)
    (ingestion_dir / "metadata.yaml").write_text(
        "command: python3 ingestion.py /app/input_data /app/output /app/ingested_program\n",
        encoding="utf-8",
    )
    (ingestion_dir / "ingestion.py").write_text(
        _ingestion_wrapper(spec.folder), encoding="utf-8"
    )
    _copy_py_tree(ROOT / "src" / "metalab", ingestion_dir / "src" / "metalab")
    _copy_py_tree(problem_dir, ingestion_dir / spec.folder)
    if spec.needs_simpy:
        _copy_simpy(ingestion_dir)

    # Scoring program: wrapper + copied packages.
    scoring_dir = bundle_dir / "scoring_program"
    scoring_dir.mkdir(parents=True, exist_ok=True)
    (scoring_dir / "metadata.yaml").write_text(
        "command: python3 score.py /app/input /app/output\n",
        encoding="utf-8",
    )
    (scoring_dir / "score.py").write_text(_scoring_wrapper(spec.folder), encoding="utf-8")
    _copy_py_tree(ROOT / "src" / "metalab", scoring_dir / "src" / "metalab")
    _copy_py_tree(problem_dir, scoring_dir / spec.folder)

    # Starting kit: template solver + working baseline submission zip.
    kit_dir = bundle_dir / "starting_kit"
    kit_dir.mkdir(parents=True, exist_ok=True)
    (kit_dir / "README.md").write_text(
        _starting_kit_readme(spec), encoding="utf-8"
    )
    shutil.copy2(problem_dir / spec.student_file, kit_dir / "solver.py")

    sample_dir = kit_dir / "_sample_submission"
    sample_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(problem_dir / spec.baseline_file, sample_dir / "solver.py")
    _zip_directory(sample_dir, kit_dir / "sample_submission.zip")
    shutil.rmtree(sample_dir)

    zip_path = out_dir / f"{spec.folder}_bundle.zip"
    _zip_directory(bundle_dir, zip_path)
    return bundle_dir, zip_path


def build_bundles(
    out_dir: Path | str = DEFAULT_OUT_DIR,
    only: list[str] | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> list[Path]:
    """Build bundles for all (or selected) problems; return the zip paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(PROBLEMS) if not only else list(only)
    zips: list[Path] = []
    for name in names:
        if name not in PROBLEMS:
            raise ValueError(f"unknown problem '{name}' (choose from {sorted(PROBLEMS)})")
        _bundle_dir, zip_path = build_bundle(PROBLEMS[name], out, docker_image)
        zips.append(zip_path)
        print(f"Built {name}: {zip_path}")
    return zips


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Codabench competition bundles.")
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help="where to write bundle directories and zips (default: dist/codabench)",
    )
    parser.add_argument(
        "--only", nargs="+", choices=sorted(PROBLEMS), default=None,
        help="build only the selected problem(s) (default: all four)",
    )
    parser.add_argument(
        "--docker-image", default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image written in competition.yaml (default: {DEFAULT_DOCKER_IMAGE})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    return build_bundles(args.out_dir, only=args.only, docker_image=args.docker_image)


if __name__ == "__main__":
    main()
