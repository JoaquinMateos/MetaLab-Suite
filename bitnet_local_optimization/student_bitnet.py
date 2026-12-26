"""Student API and **skeleton** for the Discrete Ternary Neural Network (BitNet)
Optimization assignment.

Your metaheuristic must find a strictly **ternary** weight vector
``w in {-1, 0, 1}^D`` that minimises the classification cost of a tiny
BitNet b1.58-style MLP on a 2-D toy dataset, using at most ``budget``
evaluations.

The black-box contract
----------------------
You interact with the network **only** through a callback::

    cost = self.evaluate(weights)     # one ternary vector -> one scalar cost (minimise)

You never see the dataset, labels or the loss code inside your search; the
callback *is* the environment. Every call consumes one evaluation from the
budget (even repeated or invalid vectors). Use :meth:`BaseSolver.query` to
count calls safely and keep track of the incumbent.

Flattened weight-vector layout
------------------------------
A candidate ``weights`` is a 1-D integer vector of length
``D = n_params(arch)`` with every entry in ``{-1, 0, 1}`` (0 = pruned
connection). Layers are stored from input to output. For each layer with
``fan_in`` inputs and ``fan_out`` outputs:

* the weight matrix ``W`` has shape ``(fan_in, fan_out)`` and is stored
  **row-major** (input neuron first): index
  ``layer_start + i * fan_out + j`` is the weight from input ``i`` to output
  neuron ``j``;
* the bias vector ``b`` has shape ``(fan_out,)`` and is stored right after
  ``W``: index ``layer_start + fan_in * fan_out + j``;
* the layers are concatenated in order.

For ``arch = [2, 4, 1]`` (``D = 17``):

* layer 0 weights: indices ``0..7`` (``W0`` shape ``2 x 4``, row-major),
  layer 0 biases: indices ``8..11``;
* layer 1 weights: indices ``12..15`` (``W1`` shape ``4 x 1``),
  layer 1 bias: index ``16``.

Helpers (imported below, ready to use):

* :func:`parameter_layout` --- layer slices, shapes and for each output neuron
  the flat indices of its incoming weights plus bias (for flip/reset/swap
  neighborhoods);
* :func:`neuron_indices` --- compact ``per layer -> per neuron -> indices``;
* :func:`unpack_weights` --- ``[(W_0, b_0), ..., (W_out, b_out)]``;
* :func:`pack_weights` --- inverse of :func:`unpack_weights`.

Record anything you want to plot with ``self.trace(name=value)``; at the end of
the run the series are saved in the run JSON and drawn by the GUI.
"""

from __future__ import annotations

import argparse
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from bitnet_local_optimization.given.simulator_bitnet import (
    BitNetEnvironment,
    EvaluationBudgetExceeded,
    Instance,
    InvalidWeightVector,
    neuron_indices,
    pack_weights,
    parameter_layout,
    unpack_weights,
    validate_vector,
)
from bitnet_local_optimization.given.simulator_bitnet import (
    n_params as parameter_count,
)
from metalab.trace import Tracer

n_params = parameter_count  # re-exported helper: number of ternary parameters

__all__ = [
    "BaseSolver",
    "BudgetExhausted",
    "MySolver",
    "figures",
    "n_params",
    "neuron_indices",
    "pack_weights",
    "parameter_layout",
    "run_cli",
    "unpack_weights",
]


class BudgetExhausted(RuntimeError):
    """Raised when a solver tries to evaluate beyond its evaluation budget."""


# =============================================================================
# The interface --- implement this
# =============================================================================
class BaseSolver(Tracer, ABC):
    """Abstract base class for every BitNet local-search solver.

    Parameters
    ----------
    evaluate:
        The black-box callback ``evaluate(weights) -> float`` (to **minimise**).
    n_params, arch:
        The length of the ternary vector and the MLP architecture (e.g.
        ``arch=(2, 4, 1)``); the architecture is known so you can build
        neuron-level or layer-level neighborhoods.
    budget:
        Maximum number of evaluations the solver may spend.
    seed:
        Seed for ``self.rng`` (a :class:`numpy.random.Generator`).

    Subclasses must set :attr:`name` and implement :meth:`solve`.
    """

    name = "base"

    def __init__(
        self,
        evaluate,
        n_params: int,
        arch,
        budget: int,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.evaluate = evaluate  # the ONLY window onto the network
        self.arch = tuple(int(v) for v in arch)
        expected = parameter_count(self.arch)
        if int(n_params) != expected:
            raise ValueError(
                f"n_params={n_params} does not match arch {list(self.arch)} "
                f"(expected {expected})"
            )
        self.n_params = int(n_params)
        self.budget = int(budget)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.queries = 0
        self.best_weights: np.ndarray | None = None
        self.best_value = float("inf")
        self.history: list[tuple[int, float]] = []  # (queries, best cost)

    # -- helpers ------------------------------------------------------------
    @property
    def remaining(self) -> int:
        """Evaluations left in the budget."""
        return max(0, self.budget - self.queries)

    def propose(self) -> np.ndarray:
        """A uniformly random ternary vector in ``{-1, 0, 1}^D``."""
        return self.rng.integers(-1, 2, size=self.n_params, dtype=np.int64)

    def propose_population(self, size: int) -> np.ndarray:
        """``size`` uniformly random ternary vectors (shape ``(size, D)``)."""
        return self.rng.integers(-1, 2, size=(size, self.n_params), dtype=np.int64)

    def query(self, weights) -> float:
        """Evaluate ``weights`` (one budget unit) and update the incumbent.

        Returns the (minimised) cost. Raises :class:`BudgetExhausted` if the
        solver has already spent its whole budget.
        """
        if self.queries >= self.budget:
            raise BudgetExhausted(f"evaluation budget of {self.budget} exhausted")
        candidate = np.asarray(weights)
        valid_vector: np.ndarray | None
        try:
            valid_vector = validate_vector(candidate, self.n_params)
        except InvalidWeightVector:
            valid_vector = None
        value = float(self.evaluate(candidate))
        self.queries += 1
        if valid_vector is not None and value < self.best_value:
            self.best_value = value
            self.best_weights = valid_vector.copy()
            self.history.append((self.queries, value))
        return value

    @abstractmethod
    def solve(self) -> np.ndarray:
        """Search for a ternary vector that minimises the network cost."""
        raise NotImplementedError


class MySolver(BaseSolver):
    """Skeleton for **your** local-search metaheuristic --- fill in :meth:`solve`.

    Replace the ``raise`` with your algorithm. Design questions:

    * **Initial solution** --- random ternary vector (``self.propose()``),
      all zeros, or a sparse start?
    * **Neighborhood** --- flip one weight (``-1 -> 0 -> 1`` or random other
      value), flip all incoming weights of a neuron (``neuron_indices``), swap
      two hidden neurons of the same layer, reset a dead neuron, or perturb a
      whole layer?
    * **Strategy** --- hill climbing, steepest-ascent hill climbing, simulated
      annealing, tabu search or variable neighborhood search (VNS)?
    * **Budget** --- stop when ``self.remaining == 0``; never call past
      ``self.budget``.

    Useful primitives: :meth:`propose`, :meth:`propose_population`,
    :meth:`query`, ``self.rng`` and the layout helpers ``parameter_layout`` /
    ``neuron_indices`` / ``unpack_weights`` / ``pack_weights``.
    """

    name = "my_solver"

    def solve(self) -> np.ndarray:
        # TODO 1 --- initial ternary vector, e.g. weights = self.propose().
        # TODO 2 --- while self.remaining > 0: build a neighbor (flip one
        #            entry, flip a neuron, swap two hidden neurons, ...),
        #            evaluate it with cost = self.query(neighbor), accept or
        #            reject according to your strategy.
        #            Optional: self.trace(best=self.best_value,
        #                                   queries=self.queries)
        # TODO 3 --- return self.best_weights (the best vector found).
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
            return [("my best trace", plots.convergence_figure(data["traces"]["best"]))]
    """
    return []


# =============================================================================
# Shared command-line contract (used by the GUI and the autograder)
# =============================================================================
def build_arg_parser(description: str = "BitNet solver") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--instance", type=Path, required=True, help="instance JSON")
    parser.add_argument("--out", type=Path, required=True, help="where to write the run JSON")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    return parser


def run_cli(solver_cls: type[BaseSolver], argv: list[str] | None = None) -> dict:
    """Run ``solver_cls`` on an instance and write the standard result JSON."""
    args = build_arg_parser(f"{solver_cls.__name__} --- BitNet solver").parse_args(argv)
    instance = Instance.load(args.instance)
    env = BitNetEnvironment(instance)  # strict budget: over-budget calls raise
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
        print(f"[skeleton] {exc}")
        return {}
    except (BudgetExhausted, EvaluationBudgetExceeded, InvalidWeightVector) as exc:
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
    best_cost = report["best_cost"]
    accuracy = report["best_accuracy"]
    sparsity = report["best_sparsity"]
    print(
        f"[{solver.name}] evaluations={report['evaluations']}/{report['budget']} "
        f"best_cost={best_cost if best_cost is not None else float('nan'):.6g} "
        f"accuracy={accuracy * 100 if accuracy is not None else float('nan'):.1f}% "
        f"sparsity={sparsity * 100 if sparsity is not None else float('nan'):.1f}% "
        f"valid={report['valid']}"
    )
    return result


if __name__ == "__main__":
    try:
        run_cli(MySolver)
    except NotImplementedError as exc:
        print(f"[skeleton] {exc}")
        print("[skeleton] Open student_bitnet.py, implement MySolver.solve(), then run again.")
