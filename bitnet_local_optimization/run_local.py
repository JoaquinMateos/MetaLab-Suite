"""Local test harness for the BitNet local-search assignment.

Runs a solver against the budget-enforced ternary environment from the
terminal, so you can iterate quickly without Streamlit or the autograder.

From the repository root::

    # the provided random-search baseline (default), on the toy instance
    uv run python bitnet_local_optimization/run_local.py

    # a specific instance, the student skeleton, a custom file, and plots
    uv run python bitnet_local_optimization/run_local.py \
        --instance bitnet_local_optimization/instances/hard.json
    uv run python bitnet_local_optimization/run_local.py --solver student --plots
    uv run python bitnet_local_optimization/run_local.py --solver my_solver.py

The environment is the referee: it counts every evaluation and *cuts* (default)
or *penalises* (``--penalise``) any call beyond the budget or with a non-ternary
vector.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitnet_local_optimization.given.simulator_bitnet import (  # noqa: E402
    BitNetEnvironment,
    EvaluationBudgetExceeded,
    Instance,
    InvalidWeightVector,
)
from bitnet_local_optimization.random_search_bitnet import RandomSearchSolver  # noqa: E402
from bitnet_local_optimization.student_bitnet import (  # noqa: E402
    BaseSolver,
    BudgetExhausted,
    MySolver,
)
from metalab.scoring import find_solver_class, load_module  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_INSTANCES_DIR = HERE / "instances"
DEFAULT_SOLUTIONS_DIR = HERE / "solutions"

KNOWN_SOLVERS: dict[str, type[BaseSolver]] = {
    "random_search": RandomSearchSolver,
    "student": MySolver,
    "my_solver": MySolver,
}


# ---------------------------------------------------------------------------
# Solver discovery
# ---------------------------------------------------------------------------
def load_solver(spec: str) -> type[BaseSolver]:
    """Resolve ``--solver`` to a solver class (keyword, the skeleton, or a file)."""
    if spec in KNOWN_SOLVERS:
        return KNOWN_SOLVERS[spec]
    path = Path(spec)
    if not path.is_file():
        raise SystemExit(
            f"unknown solver '{spec}'. Use one of {sorted(KNOWN_SOLVERS)} or a path to a .py file."
        )
    return find_solver_class(load_module(path), BaseSolver, method_name="solve")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a BitNet solver locally.")
    parser.add_argument(
        "--instance", type=Path, default=DEFAULT_INSTANCES_DIR / "toy.json",
        help="instance JSON produced by generate_instances_bitnet.py",
    )
    parser.add_argument(
        "--solver", default="random_search",
        help="'random_search', 'student' or a path to a .py file defining a BaseSolver",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--penalise", action="store_true",
        help="penalise over-budget / invalid calls instead of cutting the run",
    )
    parser.add_argument("--out", type=Path, default=None, help="where to save the run JSON")
    parser.add_argument(
        "--plots", action="store_true",
        help="also save decision-boundary, network and convergence PNGs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    instance = Instance.load(args.instance)
    env = BitNetEnvironment(instance, strict_budget=not args.penalise)
    solver_cls = load_solver(args.solver)

    # The solver only ever sees the black-box callback --- never the dataset.
    solver = solver_cls(
        evaluate=env.evaluate,
        n_params=instance.n_params,
        arch=instance.arch,
        budget=instance.max_evaluations,
        seed=args.seed,
    )

    started = time.perf_counter()
    error = None
    try:
        solver.solve()
    except NotImplementedError as exc:
        print(f"Solver      : {solver.name}  ({solver_cls.__name__})")
        print(f"[skeleton] {exc}")
        print("[skeleton] Implement MySolver.solve() in student_bitnet.py, then run again.")
        return {}
    except (BudgetExhausted, EvaluationBudgetExceeded, InvalidWeightVector) as exc:
        error = str(exc)
    runtime = time.perf_counter() - started

    report = env.report()
    _print_report(instance, solver, report, runtime, error)

    out = args.out or (DEFAULT_SOLUTIONS_DIR / f"{instance.name}_{solver.name}.json")
    result = {
        "solver": solver.name,
        "solver_class": solver_cls.__name__,
        "seed": args.seed,
        "runtime_s": runtime,
        "error": error,
        "solver_history": [[int(q), float(v)] for q, v in solver.history],
        "traces": solver.traces_dict(),
        **env.export(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved       : {out}")

    if args.plots and report["best_weights"] is not None:
        from bitnet_local_optimization.visualize_bitnet import save_visualizations

        paths = save_visualizations(
            instance, result, DEFAULT_SOLUTIONS_DIR / "figures",
            prefix=f"{instance.name}_{solver.name}",
        )
        for path in paths:
            print(f"Plot        : {path}")
    return report


def _print_report(instance, solver, report, runtime, error) -> None:
    print(f"Instance    : {instance.name}  ({instance.dataset}, arch {list(instance.arch)})")
    print(f"Solver      : {solver.name}  ({type(solver).__name__})")
    print(f"Budget      : {report['budget']} evaluations")
    print("-" * 54)
    print(f"Evaluations : {report['evaluations']} / {report['budget']}")
    if report["best_cost"] is not None:
        print(f"Best cost   : {report['best_cost']:.6g}")
        print(f"Accuracy    : {report['best_accuracy'] * 100:.1f}%")
        print(f"Sparsity    : {report['best_sparsity'] * 100:.1f}%")
    else:
        print("Best cost   : n/a")
    print(f"Valid       : {report['valid']}" + (f"   [{error}]" if error else ""))
    print(f"Runtime     : {runtime:.3f} s")


if __name__ == "__main__":
    main()
