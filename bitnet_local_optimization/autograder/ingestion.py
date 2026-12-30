"""Codabench **ingestion program** for the BitNet local-search assignment.

For every instance it runs the submitted solver against the ternary environment
and enforces the hard limits of this problem:

* a **wall-clock timeout** (``--time-limit``) and a **CPU-time timeout**
  (``--cpu-limit``), monitored in-process with ``signal.setitimer``;
* the **maximum evaluation budget** and the **ternary constraint** ``w in
  {-1, 0, 1}^D``, both enforced by the environment itself;
* **deterministic execution**: when enabled (default), the solver is run twice
  with the same seed and the two results must match.

A run that times out, exceeds the budget, sends an invalid vector, crashes or
is non-deterministic is recorded as **invalid** (``score.py`` then charges a
severe penalty).

Output: ``<output_dir>/predictions.json``.

Codabench invocation (positional arguments)::

    python ingestion.py <input_dir> <output_dir> <submission_dir>

Local test (from the repository root)::

    uv run python -m bitnet_local_optimization.autograder.ingestion \
        bitnet_local_optimization /tmp/bitnet_out \
        bitnet_local_optimization/random_search_bitnet.py
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

from bitnet_local_optimization.given.simulator_bitnet import (
    BitNetEnvironment,
    EvaluationBudgetExceeded,
    Instance,
    InvalidWeightVector,
)
from bitnet_local_optimization.student_bitnet import BaseSolver, BudgetExhausted
from metalab.scoring import find_instances, find_solver_class, find_submission, load_module


class SolverTimeout(Exception):
    """Raised when a solver exceeds its wall-clock or CPU-time budget."""


# ---------------------------------------------------------------------------
# Time limits (wall-clock + CPU)
# ---------------------------------------------------------------------------
def run_with_limits(solver: BaseSolver, wall_limit: float, cpu_limit: float) -> None:
    """Run ``solver.solve()`` under a wall-clock and a CPU-time limit."""

    def _on_wall(signum, frame):  # pragma: no cover - signal handler
        raise SolverTimeout(f"wall-clock limit of {wall_limit:g}s exceeded")

    def _on_cpu(signum, frame):  # pragma: no cover - signal handler
        raise SolverTimeout(f"CPU-time limit of {cpu_limit:g}s exceeded")

    old_wall = signal.signal(signal.SIGALRM, _on_wall)
    old_cpu = signal.signal(signal.SIGPROF, _on_cpu)
    signal.setitimer(signal.ITIMER_REAL, wall_limit)
    signal.setitimer(signal.ITIMER_PROF, cpu_limit)
    try:
        solver.solve()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGALRM, old_wall)
        signal.signal(signal.SIGPROF, old_cpu)


def _empty_record(instance: Instance) -> dict:
    return {
        "arch": list(instance.arch),
        "n_params": instance.n_params,
        "budget": instance.max_evaluations,
        "evaluations": 0,
        "budget_exceeded": False,
        "invalid_calls": 0,
        "best_weights": None,
        "best_cost": None,
        "accuracy": None,
        "loss": None,
        "sparsity": None,
        "valid": False,
        "deterministic": None,
        "reason": None,
    }


def run_solver(
    instance: Instance,
    solver_cls: type[BaseSolver],
    wall_limit: float,
    cpu_limit: float,
    seed: int,
) -> dict:
    """Run one solver against one instance and return a prediction record."""
    started = time.perf_counter()
    env = BitNetEnvironment(instance, strict_budget=True)
    record = _empty_record(instance)

    try:
        solver = solver_cls(
            evaluate=env.evaluate,
            n_params=instance.n_params,
            arch=instance.arch,
            budget=instance.max_evaluations,
            seed=seed,
        )
    except Exception as exc:  # noqa: BLE001 - a bad submission must not crash the grader
        record["reason"] = f"solver construction failed: {type(exc).__name__}: {exc}"
        record["runtime_s"] = time.perf_counter() - started
        return record

    try:
        run_with_limits(solver, wall_limit, cpu_limit)
        if solver.best_weights is None:
            record["reason"] = "solver returned no valid ternary solution"
        elif env.budget_exceeded:
            record["reason"] = "evaluation budget exceeded"
        elif env.invalid_calls:
            record["reason"] = f"invalid ternary vector(s) submitted ({env.invalid_calls})"
        else:
            record["valid"] = True
    except (EvaluationBudgetExceeded, BudgetExhausted) as exc:
        record["reason"] = f"budget: {exc}"
        record["budget_exceeded"] = True
    except InvalidWeightVector as exc:
        record["reason"] = f"invalid weights: {exc}"
    except SolverTimeout as exc:
        record["reason"] = f"timeout: {exc}"
    except Exception as exc:  # noqa: BLE001 - any submission crash invalidates the solution
        record["reason"] = f"crash: {type(exc).__name__}: {exc}"
    finally:
        report = env.report()
        record["evaluations"] = report["evaluations"]
        record["budget_exceeded"] = bool(record["budget_exceeded"] or report["budget_exceeded"])
        record["invalid_calls"] = report["invalid_calls"]
        record["best_weights"] = report["best_weights"]
        record["best_cost"] = report["best_cost"]
        record["accuracy"] = report["best_accuracy"]
        record["loss"] = report["best_loss"]
        record["sparsity"] = report["best_sparsity"]
        record["runtime_s"] = time.perf_counter() - started
        if record["valid"] and (env.budget_exceeded or env.invalid_calls):
            record["valid"] = False
            if record["reason"] is None:
                record["reason"] = "invalid run"
    return record


def _outcome_signature(record: dict) -> tuple:
    """The part of two runs that must match for deterministic execution."""
    return (
        record.get("valid"),
        record.get("best_weights"),
        record.get("best_cost"),
        record.get("accuracy"),
        record.get("evaluations"),
        record.get("budget_exceeded"),
        record.get("invalid_calls"),
    )


# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------
def run(
    input_dir: Path,
    output_dir: Path,
    submission_dir: Path,
    wall_limit: float = 60.0,
    cpu_limit: float = 60.0,
    check_determinism: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    instances = find_instances(input_dir)
    submission = find_submission(submission_dir)
    if submission is None:
        raise SystemExit(f"no submission found in {submission_dir}")
    if not instances:
        raise SystemExit(f"no instance JSON found under {input_dir}")

    print(f"Ingestion: {len(instances)} instance(s), submission = {submission}")
    module = load_module(submission)
    try:
        solver_cls = find_solver_class(module, BaseSolver, method_name="solve")
        solver_error = None
    except Exception as exc:  # noqa: BLE001
        solver_cls = None
        solver_error = str(exc)

    predictions: dict[str, dict] = {}
    for instance_path in instances:
        instance = Instance.load(instance_path)
        name = instance.name
        if solver_cls is None:
            record = _empty_record(instance)
            record["reason"] = f"solver error: {solver_error}"
            record["runtime_s"] = 0.0
            predictions[name] = record
            print(f"  - {name}: SOLVER ERROR ({solver_error})")
            continue

        seed = int(instance.seed)
        record = run_solver(instance, solver_cls, wall_limit, cpu_limit, seed=seed)
        if record["valid"] and check_determinism:
            second = run_solver(instance, solver_cls, wall_limit, cpu_limit, seed=seed)
            if _outcome_signature(record) != _outcome_signature(second):
                record["valid"] = False
                record["deterministic"] = False
                record["reason"] = "non-deterministic: two runs with the same seed differ"
                record["runtime_s"] = float(record.get("runtime_s", 0.0)) + float(
                    second.get("runtime_s", 0.0)
                )
            else:
                record["deterministic"] = True
        elif record["valid"]:
            record["deterministic"] = None

        predictions[name] = record
        print(
            f"  - {name}: valid={record['valid']} "
            f"evaluations={record['evaluations']}/{record['budget']} "
            f"cost={record['best_cost'] if record['best_cost'] is not None else 'n/a'} "
            f"accuracy={record['accuracy'] if record['accuracy'] is not None else 'n/a'} "
            f"deterministic={record['deterministic']} "
            f"({record['runtime_s']:.2f}s)"
            + (f"  [{record['reason']}]" if record["reason"] else "")
        )

    (output_dir / "predictions.json").write_text(
        json.dumps({"instances": predictions}, indent=2), encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'predictions.json'}")
    return predictions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Codabench ingestion program (BitNet).")
    parser.add_argument("input_dir", nargs="?", type=Path, default=Path("/app/input"))
    parser.add_argument("output_dir", nargs="?", type=Path, default=Path("/app/output"))
    parser.add_argument("submission_dir", nargs="?", type=Path, default=Path("/app/submission"))
    parser.add_argument("--time-limit", type=float, default=60.0, help="wall-clock seconds")
    parser.add_argument("--cpu-limit", type=float, default=60.0, help="CPU seconds")
    parser.add_argument(
        "--skip-determinism-check", action="store_true",
        help="do not run the solver twice to verify deterministic output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(
        args.input_dir,
        args.output_dir,
        args.submission_dir,
        wall_limit=args.time_limit,
        cpu_limit=args.cpu_limit,
        check_determinism=not args.skip_determinism_check,
    )


if __name__ == "__main__":
    main()
