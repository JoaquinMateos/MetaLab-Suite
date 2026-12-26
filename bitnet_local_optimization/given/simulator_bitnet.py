"""Environment engine for the Discrete Ternary Neural Network (BitNet)
Optimization assignment --- the *given* "ground truth".

Narrative
---------
You must train a tiny **BitNet b1.58-style** feed-forward network where every
weight and bias is strictly **ternary**: ``w in {-1, 0, 1}``. Because the
parameters are discrete (and hidden activations may also be non-differentiable),
standard backpropagation does not apply: a local-search metaheuristic must find
a ternary configuration that minimises the classification cost on a 2-D toy
dataset.

The scarce resource is the **evaluation budget**. Every call to
:meth:`BitNetEnvironment.evaluate` consumes one evaluation (even for an invalid
or repeated vector); once the budget is exhausted the environment either
**cuts** (raises :class:`EvaluationBudgetExceeded`, the default) or **penalises**
(returns a large value) any further call. A run that exceeds the budget, or
that sends a non-ternary vector, is *invalid*.

Weight-vector layout
--------------------
A candidate solution is a 1-D integer vector of length ``D = n_params(arch)``.
Layers are stored from input to output. For each layer with ``fan_in`` inputs
and ``fan_out`` outputs:

* the weight matrix ``W`` has shape ``(fan_in, fan_out)`` and is stored
  row-major (input neuron first): index ``layer_start + i * fan_out + j`` is the
  weight from input ``i`` to output neuron ``j``;
* the bias vector ``b`` has shape ``(fan_out,)`` and is stored right after
  ``W``: index ``layer_start + fan_in * fan_out + j``.

The helpers :func:`parameter_layout`, :func:`neuron_indices`,
:func:`unpack_weights` and :func:`pack_weights` expose this layout so students
can build neuron-level or layer-level neighborhoods without guessing indices.

Run the demo with (from the repository root)::

    uv run python -m bitnet_local_optimization.given.simulator_bitnet \
        --instance bitnet_local_optimization/instances/toy.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_INSTANCES_DIR = Path(__file__).resolve().parent.parent / "instances"

TERNARY_VALUES = (-1, 0, 1)
ACTIVATIONS = ("tanh", "relu", "sign", "step")
LOSSES = ("bce", "mse", "zero_one")


# =============================================================================
# Flattened weight layout helpers
# =============================================================================
class InvalidWeightVector(ValueError):
    """Raised when a candidate is not a ternary vector ``{-1, 0, 1}^D``."""


def validate_arch(arch: Sequence[int]) -> tuple[int, ...]:
    """Validate an architecture like ``[2, 4, 1]`` and return it as a tuple."""
    sizes = tuple(int(v) for v in arch)
    if len(sizes) < 2:
        raise ValueError("architecture needs at least an input and an output layer")
    if any(size < 1 for size in sizes):
        raise ValueError("every layer size must be >= 1")
    if sizes[-1] != 1:
        raise ValueError("the output layer must have exactly one neuron (binary classification)")
    return sizes


def n_params(arch: Sequence[int]) -> int:
    """Number of ternary parameters (weights + biases) of ``arch``."""
    sizes = validate_arch(arch)
    return int(
        sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))
    )


def parameter_layout(arch: Sequence[int]) -> list[dict[str, Any]]:
    """Describe where every layer, bias and neuron lives in the flat vector.

    Returns one dictionary per layer with:

    * ``layer`` --- layer index (0 = input -> first hidden);
    * ``in_features`` / ``out_features`` --- layer dimensions;
    * ``weight_slice`` / ``bias_slice`` --- flat ``slice`` objects;
    * ``weight_shape`` --- ``(in_features, out_features)``;
    * ``neurons`` --- for each output neuron ``j``, the flat indices of all
      incoming weights ``W[i, j]`` followed by its bias ``b[j]`` (useful for
      neuron flips, resets and dead-neuron neighborhoods).
    """
    sizes = validate_arch(arch)
    offset = 0
    layout: list[dict[str, Any]] = []
    for layer, (fan_in, fan_out) in enumerate(
        zip(sizes, sizes[1:], strict=False)
    ):
        weight_start = offset
        weight_count = fan_in * fan_out
        bias_start = weight_start + weight_count
        offset = bias_start + fan_out
        neurons = tuple(
            tuple(
                [weight_start + i * fan_out + j for i in range(fan_in)]
                + [bias_start + j]
            )
            for j in range(fan_out)
        )
        layout.append(
            {
                "layer": layer,
                "in_features": fan_in,
                "out_features": fan_out,
                "weight_slice": slice(weight_start, bias_start),
                "bias_slice": slice(bias_start, offset),
                "weight_shape": (fan_in, fan_out),
                "neurons": neurons,
            }
        )
    return layout


def neuron_indices(arch: Sequence[int]) -> list[list[list[int]]]:
    """Flat indices feeding each output neuron of each layer (weights + bias)."""
    return [
        [list(neuron) for neuron in layer["neurons"]]
        for layer in parameter_layout(arch)
    ]


def validate_vector(weights: Any, length: int | None = None) -> np.ndarray:
    """Return an ``int64`` ternary vector or raise :class:`InvalidWeightVector`."""
    array = np.asarray(weights)
    if array.ndim != 1:
        raise InvalidWeightVector(
            f"expected a 1-D weight vector, got shape {array.shape}"
        )
    if length is not None and array.shape[0] != length:
        raise InvalidWeightVector(
            f"expected {length} parameters, got {array.shape[0]}"
        )
    if array.dtype == np.bool_:
        raise InvalidWeightVector("boolean arrays are not ternary weight vectors")
    try:
        values = array.astype(float)
    except (TypeError, ValueError) as exc:
        raise InvalidWeightVector("weights must be numeric values in {-1, 0, 1}") from exc
    if not np.all(np.isfinite(values)):
        raise InvalidWeightVector("weights must be finite values in {-1, 0, 1}")
    if not np.all((values == -1.0) | (values == 0.0) | (values == 1.0)):
        raise InvalidWeightVector("every weight and bias must be in {-1, 0, 1}")
    return values.astype(np.int64)


def unpack_weights(weights: Any, arch: Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unpack a flat ternary vector into ``[(W_0, b_0), ..., (W_out, b_out)]``."""
    sizes = validate_arch(arch)
    vector = validate_vector(weights, n_params(sizes))
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for info in parameter_layout(sizes):
        matrix = vector[info["weight_slice"]].reshape(info["weight_shape"]).astype(float)
        bias = vector[info["bias_slice"]].astype(float)
        layers.append((matrix, bias))
    return layers


def pack_weights(
    layers: Sequence[tuple[Any, Any]], arch: Sequence[int]
) -> np.ndarray:
    """Flatten ``[(W_0, b_0), ...]`` into a ternary vector (inverse of unpack)."""
    sizes = validate_arch(arch)
    layout = parameter_layout(sizes)
    if len(layers) != len(layout):
        raise ValueError(f"expected {len(layout)} layer(s), got {len(layers)}")
    pieces: list[np.ndarray] = []
    for (matrix, bias), info in zip(layers, layout, strict=True):
        matrix_array = np.asarray(matrix, dtype=float)
        bias_array = np.asarray(bias, dtype=float).reshape(-1)
        if matrix_array.shape != info["weight_shape"]:
            raise ValueError(
                f"layer {info['layer']}: expected weight shape "
                f"{info['weight_shape']}, got {matrix_array.shape}"
            )
        if bias_array.shape != (info["out_features"],):
            raise ValueError(
                f"layer {info['layer']}: expected {info['out_features']} bias value(s)"
            )
        pieces.append(matrix_array.reshape(-1))
        pieces.append(bias_array)
    return validate_vector(np.concatenate(pieces), n_params(sizes))


# =============================================================================
# Forward pass and losses
# =============================================================================
def apply_activation(pre_activation: np.ndarray, activation: str) -> np.ndarray:
    """Hidden-layer activation function."""
    if activation == "tanh":
        return np.tanh(pre_activation)
    if activation == "relu":
        return np.maximum(pre_activation, 0.0)
    if activation == "sign":
        return np.where(pre_activation >= 0.0, 1.0, -1.0)
    if activation == "step":
        return (pre_activation >= 0.0).astype(float)
    raise ValueError(f"unknown activation '{activation}' (choose from {sorted(ACTIVATIONS)})")


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically safe logistic function."""
    clipped = np.clip(np.asarray(logits, dtype=float), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def forward_logits(
    weights: Any,
    arch: Sequence[int],
    points: Any,
    activation: str = "tanh",
) -> np.ndarray:
    """Forward pass returning one raw output logit per point (shape ``(N,)``)."""
    sizes = validate_arch(arch)
    data = np.asarray(points, dtype=float)
    if data.ndim != 2 or data.shape[1] != sizes[0]:
        raise ValueError(
            f"expected points with shape (N, {sizes[0]}), got {data.shape}"
        )
    layers = unpack_weights(weights, sizes)
    hidden = data
    for matrix, bias in layers[:-1]:
        hidden = apply_activation(hidden @ matrix + bias, activation)
    output_matrix, output_bias = layers[-1]
    return (hidden @ output_matrix + output_bias).reshape(-1)


def classification_loss(logits: np.ndarray, labels: np.ndarray, loss: str) -> float:
    """Compute the selected scalar loss to minimise."""
    y = np.asarray(labels, dtype=float)
    if loss == "zero_one":
        predictions = (np.asarray(logits) >= 0.0).astype(float)
        return float(np.mean(predictions != y))
    probabilities = sigmoid(logits)
    if loss == "bce":
        clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))
    if loss == "mse":
        return float(np.mean((probabilities - y) ** 2))
    raise ValueError(f"unknown loss '{loss}' (choose from {sorted(LOSSES)})")


def _score_vector(vector: np.ndarray, instance: Instance) -> dict[str, float]:
    logits = forward_logits(
        vector, instance.arch, instance.points, instance.activation
    )
    labels = np.asarray(instance.labels, dtype=int)
    raw_loss = classification_loss(logits, labels, instance.loss)
    predictions = (logits >= 0.0).astype(int)
    accuracy = float(np.mean(predictions == labels)) if labels.size else 0.0
    sparsity = float(np.mean(vector == 0))
    cost = float(raw_loss + float(instance.lambda_sparse) * (1.0 - sparsity))
    return {
        "loss": raw_loss,
        "cost": cost,
        "accuracy": accuracy,
        "error": 1.0 - accuracy,
        "sparsity": sparsity,
        "n_nonzero": int(np.count_nonzero(vector)),
    }


def score_weights(weights: Any, instance: Instance) -> dict[str, float]:
    """Validate ternary weights and compute loss, cost, accuracy and sparsity."""
    vector = validate_vector(weights, instance.n_params)
    return _score_vector(vector, instance)


# =============================================================================
# Instance
# =============================================================================
@dataclass
class Instance:
    """A deterministic 2-D classification dataset plus a ternary network setup."""

    name: str
    dataset: str
    arch: tuple[int, ...]
    points: list[list[float]]
    labels: list[int]
    activation: str = "tanh"
    loss: str = "bce"
    max_evaluations: int = 2000
    lambda_sparse: float = 0.0
    seed: int = 0

    @property
    def n_params(self) -> int:
        return n_params(self.arch)

    # -- (de)serialisation --------------------------------------------------
    def to_dict(self) -> dict:
        data = asdict(self)
        data["arch"] = list(self.arch)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Instance:
        payload = dict(data)
        payload["arch"] = tuple(int(v) for v in payload["arch"])
        payload["points"] = [[float(x), float(y)] for x, y in payload["points"]]
        payload["labels"] = [int(v) for v in payload["labels"]]
        return cls(**payload)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Instance:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# =============================================================================
# Environment
# =============================================================================
class EvaluationBudgetExceeded(RuntimeError):
    """Raised (strict mode) when the solver evaluates beyond the budget."""


class BitNetEnvironment:
    """The referee: scores ternary networks and enforces the evaluation budget.

    Parameters
    ----------
    instance:
        The dataset and network setup (architecture, activation, loss, budget).
    strict_budget:
        ``True`` (default) -> exceeding the budget raises
        :class:`EvaluationBudgetExceeded` and an invalid weight vector raises
        :class:`InvalidWeightVector` ("cut"). ``False`` -> both return
        ``penalty`` ("penalise") and flag the run invalid.
    penalty:
        Value returned in lenient mode for an over-budget or invalid call.
    """

    def __init__(
        self,
        instance: Instance,
        strict_budget: bool = True,
        penalty: float = 1e12,
    ) -> None:
        self.instance = instance
        self.arch = validate_arch(instance.arch)
        self.n_params = n_params(self.arch)
        self.budget = int(instance.max_evaluations)
        if self.budget < 1:
            raise ValueError("max_evaluations must be positive")
        if instance.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation '{instance.activation}'")
        if instance.loss not in LOSSES:
            raise ValueError(f"unknown loss '{instance.loss}'")
        if float(instance.lambda_sparse) < 0:
            raise ValueError("lambda_sparse must be >= 0")
        self.points = np.asarray(instance.points, dtype=float)
        self.labels = np.asarray(instance.labels, dtype=int)
        if self.points.ndim != 2 or self.points.shape[1] != self.arch[0]:
            raise ValueError(
                f"instance points must have shape (N, {self.arch[0]}), got {self.points.shape}"
            )
        if self.labels.shape != (self.points.shape[0],):
            raise ValueError("points and labels must have the same number of rows")
        if self.labels.size == 0:
            raise ValueError("the dataset must contain at least one point")
        if not np.all((self.labels == 0) | (self.labels == 1)):
            raise ValueError("labels must be 0 or 1")

        self.strict_budget = strict_budget
        self.penalty = float(penalty)

        self.evaluations = 0
        self.over_budget_calls = 0
        self.invalid_calls = 0
        self.budget_exceeded = False
        self.invalid_weights = False
        self.best_value = float("inf")
        self.best_weights: np.ndarray | None = None
        self.best_loss: float | None = None
        self.best_accuracy: float | None = None
        self.best_sparsity: float | None = None
        self.trace: list[tuple[int, float, float]] = []  # (evaluations, best cost, accuracy)

    # -- convenience --------------------------------------------------------
    @property
    def remaining(self) -> int:
        """Evaluations left in the budget."""
        return max(0, self.budget - self.evaluations)

    def random_solution(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """A uniformly random ternary weight vector in ``{-1, 0, 1}^D``."""
        rng = rng if rng is not None else np.random.default_rng(self.instance.seed)
        return rng.integers(-1, 2, size=self.n_params, dtype=np.int64)

    # -- the objective ------------------------------------------------------
    def evaluate(self, weights: Any) -> float:
        """Evaluate a ternary weight vector and count one evaluation.

        Invalid vectors count as an evaluation too: in strict mode they raise
        :class:`InvalidWeightVector`, otherwise they return ``penalty``. Both
        cases flag the run invalid. Over-budget calls behave the same way with
        :class:`EvaluationBudgetExceeded`.
        """
        if self.evaluations >= self.budget:
            self.over_budget_calls += 1
            self.budget_exceeded = True
            if self.strict_budget:
                raise EvaluationBudgetExceeded(
                    f"evaluation budget of {self.budget} exhausted "
                    f"({self.over_budget_calls} over-budget call(s))"
                )
            return self.penalty

        self.evaluations += 1
        try:
            vector = validate_vector(weights, self.n_params)
        except InvalidWeightVector:
            self.invalid_calls += 1
            self.invalid_weights = True
            if self.strict_budget:
                raise
            return self.penalty

        metrics = _score_vector(vector, self.instance)
        cost = float(metrics["cost"])
        if cost < self.best_value:
            self.best_value = cost
            self.best_weights = vector.copy()
            self.best_loss = float(metrics["loss"])
            self.best_accuracy = float(metrics["accuracy"])
            self.best_sparsity = float(metrics["sparsity"])
            self.trace.append((self.evaluations, cost, float(metrics["accuracy"])))
        return cost

    def evaluate_many(self, candidates: Sequence[Any]) -> list[float]:
        """Evaluate a list of weight vectors (counts as ``len(candidates)`` calls)."""
        return [self.evaluate(candidate) for candidate in candidates]

    # -- reporting ----------------------------------------------------------
    def report(self) -> dict:
        return {
            "instance": self.instance.name,
            "dataset": self.instance.dataset,
            "arch": list(self.arch),
            "n_params": self.n_params,
            "activation": self.instance.activation,
            "loss": self.instance.loss,
            "lambda_sparse": float(self.instance.lambda_sparse),
            "budget": self.budget,
            "evaluations": self.evaluations,
            "remaining": self.remaining,
            "over_budget_calls": self.over_budget_calls,
            "invalid_calls": self.invalid_calls,
            "budget_exceeded": self.budget_exceeded,
            "invalid_weights": self.invalid_weights,
            "best_cost": float(self.best_value) if self.best_weights is not None else None,
            "best_loss": self.best_loss,
            "best_accuracy": self.best_accuracy,
            "best_sparsity": self.best_sparsity,
            "best_weights": (
                [int(v) for v in self.best_weights]
                if self.best_weights is not None
                else None
            ),
            "valid": not self.budget_exceeded and self.invalid_calls == 0,
        }

    def export(self, max_trace: int = 600) -> dict:
        """Full run description (for the GUI, autograder and visualizer)."""
        trace = self.trace
        if len(trace) > max_trace:  # downsample so the JSON stays small
            keep = np.linspace(0, len(trace) - 1, max_trace).astype(int)
            trace = [trace[i] for i in keep]
        return {
            "instance": self.instance.to_dict(),
            "report": self.report(),
            "trace": [
                [int(evals), float(cost), float(accuracy)]
                for evals, cost, accuracy in trace
            ],
        }


# =============================================================================
# CLI demo (random ternary sampling --- the weakest possible "algorithm")
# =============================================================================
def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="BitNet environment demo (random sampling).")
    parser.add_argument("--instance", type=Path, default=DEFAULT_INSTANCES_DIR / "toy.json")
    parser.add_argument("--samples", type=int, default=200, help="random samples to draw")
    args = parser.parse_args(argv)

    instance = Instance.load(args.instance)
    env = BitNetEnvironment(instance)
    rng = np.random.default_rng(instance.seed)

    for _ in range(min(args.samples, env.budget)):
        env.evaluate(env.random_solution(rng))
    report = env.report()

    print(f"Instance   : {report['instance']}  ({report['dataset']}, arch {report['arch']})")
    print(f"Parameters : {report['n_params']} ternary values  "
          f"(activation={report['activation']}, loss={report['loss']})")
    print(f"Budget     : {report['budget']} evaluations "
          f"(used {report['evaluations']}, {report['remaining']} left)")
    if report["best_cost"] is not None:
        print(f"Best cost  : {report['best_cost']:.6g}  "
              f"accuracy={report['best_accuracy'] * 100:.1f}%  "
              f"sparsity={report['best_sparsity'] * 100:.1f}%")
    else:
        print("Best cost  : n/a (no valid evaluation)")
    print(f"Valid      : {report['valid']}")
    return report


if __name__ == "__main__":
    main()
