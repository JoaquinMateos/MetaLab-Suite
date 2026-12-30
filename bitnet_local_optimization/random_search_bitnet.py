"""The only algorithm you are given: a random ternary search (OOP example).

It samples uniformly random weight vectors from ``{-1, 0, 1}^D`` and keeps the
best one until the evaluation budget is spent. Read it to learn how to subclass
:class:`BaseSolver` and query the black-box callback, then implement your own
local-search metaheuristic in ``student_bitnet.py``.

Run it with ``run_local.py`` (from the repository root)::

    uv run python bitnet_local_optimization/run_local.py --solver random_search
    uv run python bitnet_local_optimization/run_local.py --solver random_search \
        --instance bitnet_local_optimization/instances/hard.json
"""

from __future__ import annotations

import numpy as np

from bitnet_local_optimization.student_bitnet import BaseSolver, run_cli


class RandomSearchSolver(BaseSolver):
    """Sample random ternary vectors, keep the best --- the weakest baseline.

    With no memory and no neighborhood it struggles to find even a single
    useful weight in the larger architecture. Improving on it is your task.
    """

    name = "random_search"

    def solve(self) -> np.ndarray:
        while self.queries < self.budget:
            previous = self.best_value
            self.query(self.propose())  # one random ternary vector, one evaluation
            if self.best_value < previous:  # new incumbent: record it for the GUI
                self.trace(best=self.best_value, evaluations=self.queries)
        return self.best_weights if self.best_weights is not None else self.propose()


if __name__ == "__main__":
    run_cli(RandomSearchSolver)
