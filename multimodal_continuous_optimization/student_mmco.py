"""Student API for the Population-based Multimodal Continuous Optimization assignment.

Your metaheuristic must find the strongest rescue signal (the **global optimum**)
in a continuous, multimodal terrain, using at most ``budget`` evaluations.

The black-box contract
----------------------
You interact with the terrain **only** through a callback::

    value = self.evaluate(x)     # one coordinates vector -> one cost (minimise)

You never see the mathematical function, its name, its gradient or its optimum.
The callback *is* the environment. Every call consumes one evaluation from the
budget; when the budget is spent the environment refuses further calls (and the
run is invalid), so plan your budget carefully.

Implement your method in :class:`MySolver` below. The only algorithm you are
given is the random search in ``random_search_mmco.py``; test your code with
``run_local.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from metalab.trace import Tracer


class BudgetExhausted(RuntimeError):
    """Raised when a solver tries to evaluate beyond its evaluation budget."""


# =============================================================================
# The interface --- implement this
# =============================================================================
class BaseSolver(Tracer, ABC):
    """Abstract base class for every MMCO solver.

    Parameters
    ----------
    evaluate:
        The black-box callback ``evaluate(coords) -> float`` (to **minimise**).
    dimension, lower, upper:
        The search space: ``x in [lower, upper]^dimension``.
    budget:
        Maximum number of evaluations the solver may spend.
    seed:
        Seed for ``self.rng`` (a :class:`numpy.random.Generator`).

    Subclasses must set :attr:`name` and implement :meth:`solve`.

    Record anything you want to plot with ``self.trace(name=value)`` (one call
    per step / generation); the series are saved with the run and drawn by the GUI.
    """

    name = "base"

    def __init__(
        self,
        evaluate: Callable[[Sequence[float] | np.ndarray], float],
        dimension: int,
        lower: float,
        upper: float,
        budget: int,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.evaluate = evaluate  # the ONLY window onto the terrain
        self.dimension = int(dimension)
        self.lower = float(lower)
        self.upper = float(upper)
        self.budget = int(budget)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.queries = 0
        self.best_x: np.ndarray | None = None
        self.best_value = float("inf")
        self.history: list[tuple[int, float]] = []  # (queries, best-so-far)

    # -- helpers ------------------------------------------------------------
    @property
    def remaining(self) -> int:
        """Evaluations left in the budget."""
        return max(0, self.budget - self.queries)

    def propose(self) -> np.ndarray:
        """A uniformly random point inside the domain."""
        return self.rng.uniform(self.lower, self.upper, size=self.dimension)

    def propose_population(self, size: int) -> np.ndarray:
        """``size`` uniformly random points (shape ``(size, dimension)``)."""
        return self.rng.uniform(self.lower, self.upper, size=(size, self.dimension))

    def clip(self, x: Sequence[float] | np.ndarray) -> np.ndarray:
        """Keep a candidate inside the domain."""
        return np.clip(np.asarray(x, dtype=float), self.lower, self.upper)

    def query(self, x: Sequence[float] | np.ndarray) -> float:
        """Evaluate ``x`` (one budget unit) and update the incumbent.

        Returns the (minimised) cost. Raises :class:`BudgetExhausted` if the
        solver has already spent its whole budget.
        """
        if self.queries >= self.budget:
            raise BudgetExhausted(f"evaluation budget of {self.budget} exhausted")
        point = np.asarray(x, dtype=float)
        value = float(self.evaluate(point))
        self.queries += 1
        if value < self.best_value:
            self.best_value = value
            self.best_x = point.copy()
            self.history.append((self.queries, value))
        return value

    @abstractmethod
    def solve(self) -> np.ndarray:
        """Search for the global optimum and return the best point found."""
        raise NotImplementedError


class MySolver(BaseSolver):
    """Skeleton for **your** metaheuristic --- fill in :meth:`solve`.

    Replace the ``raise`` with your algorithm. Design questions:

    * single-solution (hill climbing, simulated annealing) or population-based
      (DE, PSO, GA, CMA-ES)? The budget favours methods that use it well.
    * how do you keep a healthy **exploration / exploitation** balance?
    * how do you handle the strict budget (never call past ``self.budget``)?

    Useful primitives: :meth:`propose`, :meth:`propose_population`,
    :meth:`clip`, :meth:`query` and ``self.rng``.
    """

    name = "my_solver"

    def solve(self) -> np.ndarray:
        # TODO 1 --- build an initial population / starting point.
        #     population = self.propose_population(30)

        # TODO 2 --- iterate while self.queries < self.budget, evaluating only
        #            through self.query(...) and steering the population toward
        #            better regions (mutation / crossover / velocity / ...).
        #            Optional: self.trace(best=self.best_value, queries=self.queries)

        # TODO 3 --- return the best point found (self.best_x).
        raise NotImplementedError("Implement MySolver.solve() --- see the TODO notes above.")


def figures(data: dict):
    """Optional: return your own matplotlib figures to show in the GUI.

    ``data`` is the run result dict (``data["traces"]`` holds the series you
    recorded with ``self.trace(...)``). Return a ``Figure``, a list of
    ``Figure``, a list of ``(title, Figure)`` pairs, or ``{title: Figure}``.
    Every figure is shown under "Your graphics" and saved as PNG under
    ``solutions/figures/``.

    Example::

        from metalab import plots

        def figures(data):
            return [("best value", plots.convergence_figure(data["traces"]["best"]))]
    """
    return []


# =============================================================================
# Shared command-line contract (used by the GUI and the autograder)
# =============================================================================
def build_arg_parser(description: str = "MMCO solver") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--instance", type=Path, required=True, help="instance JSON")
    parser.add_argument("--out", type=Path, required=True, help="where to write the run JSON")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    return parser


def run_cli(solver_cls: type[BaseSolver], argv: list[str] | None = None) -> dict:
    """Run ``solver_cls`` on an instance and write the standard result JSON."""
    from multimodal_continuous_optimization.given.simulator_mmco import (
        EvaluationBudgetExceeded,
        Instance,
        SignalEnvironment,
    )

    args = build_arg_parser(f"{solver_cls.__name__} --- MMCO solver").parse_args(argv)
    instance = Instance.load(args.instance)
    env = SignalEnvironment(instance)  # strict budget: over-budget calls raise
    solver = solver_cls(
        evaluate=env.evaluate, dimension=instance.dimension,
        lower=instance.lower, upper=instance.upper,
        budget=instance.max_evaluations, seed=args.seed,
    )

    started = time.perf_counter()
    error = None
    try:
        solver.solve()
    except NotImplementedError as exc:
        print(f"[skeleton] {exc}")
        return {}
    except (BudgetExhausted, EvaluationBudgetExceeded) as exc:
        error = str(exc)
    runtime = time.perf_counter() - started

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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = env.report()
    print(f"[{solver.name}] evaluations={report['evaluations']}/{report['budget']} "
          f"best={report['best_value']:.6g} gap={report['gap']:.6g} valid={report['valid']}")
    return result


if __name__ == "__main__":
    run_cli(MySolver)
