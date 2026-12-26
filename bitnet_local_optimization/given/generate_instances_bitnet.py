"""Deterministic instance generator for the BitNet local-search assignment.

Each instance is a self-contained JSON file with:

* a 2-D binary classification dataset (``points`` and ``labels``);
* the MLP ``arch`` (e.g. ``[2, 4, 1]`` or ``[2, 6, 4, 1]``);
* the hidden ``activation`` (``tanh``, ``relu``, ``sign`` or ``step``);
* the ``loss`` mode (``bce``, ``mse`` or ``zero_one``);
* the evaluation ``max_evaluations`` budget, the optional sparsity penalty
  ``lambda_sparse`` and the ``seed``.

Two ready-made instances are provided:

* ``toy``  --- 2-D noisy XOR, architecture ``2 -> 4 -> 1`` (17 ternary
  parameters), budget 2 000 evaluations;
* ``hard`` --- 2-D Two Moons, architecture ``2 -> 6 -> 4 -> 1`` (51 ternary
  parameters), budget 15 000 evaluations.

Datasets are sampled deterministically with ``numpy.random.default_rng(seed)``.

Run it with (from the repository root)::

    uv run python -m bitnet_local_optimization.given.generate_instances_bitnet --name all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from bitnet_local_optimization.given.simulator_bitnet import (
    ACTIVATIONS,
    LOSSES,
    Instance,
    validate_arch,
)

DEFAULT_INSTANCES_DIR = Path(__file__).resolve().parent.parent / "instances"


# =============================================================================
# Deterministic 2-D datasets
# =============================================================================
def make_xor(
    rng: np.random.Generator,
    n_points: int = 160,
    noise: float = 0.05,
) -> tuple[list[list[float]], list[int]]:
    """Noisy quadrant XOR in ``[-1, 1]^2`` (labels 1 when both signs agree)."""
    clean = rng.uniform(-1.0, 1.0, size=(n_points, 2))
    labels = (clean[:, 0] * clean[:, 1] >= 0.0).astype(int)
    points = np.clip(clean + rng.normal(0.0, noise, size=clean.shape), -1.0, 1.0)
    return points.tolist(), labels.tolist()


def make_circles(
    rng: np.random.Generator,
    n_points: int = 160,
    noise: float = 0.04,
) -> tuple[list[list[float]], list[int]]:
    """Concentric circles: inner ring (label 0) and outer ring (label 1)."""
    n_inner = n_points // 2
    n_outer = n_points - n_inner
    theta_inner = rng.uniform(0.0, 2.0 * np.pi, size=n_inner)
    theta_outer = rng.uniform(0.0, 2.0 * np.pi, size=n_outer)
    inner = np.column_stack([0.35 * np.cos(theta_inner), 0.35 * np.sin(theta_inner)])
    outer = np.column_stack([0.90 * np.cos(theta_outer), 0.90 * np.sin(theta_outer)])
    points = np.vstack([inner, outer])
    points = points + rng.normal(0.0, noise, size=points.shape)
    labels = np.concatenate([np.zeros(n_inner, dtype=int), np.ones(n_outer, dtype=int)])
    order = rng.permutation(n_points)
    return points[order].tolist(), labels[order].tolist()


def make_two_moons(
    rng: np.random.Generator,
    n_points: int = 240,
    noise: float = 0.08,
) -> tuple[list[list[float]], list[int]]:
    """Two interleaving half-circles (the classic two-moons dataset)."""
    n_outer = n_points // 2
    n_inner = n_points - n_outer
    t_outer = rng.uniform(0.0, np.pi, size=n_outer)
    t_inner = rng.uniform(0.0, np.pi, size=n_inner)
    outer = np.column_stack([np.cos(t_outer), np.sin(t_outer)])
    inner = np.column_stack([1.0 - np.cos(t_inner), 0.5 - np.sin(t_inner)])
    points = np.vstack([outer, inner]) - np.array([0.5, 0.25])
    points = points + rng.normal(0.0, noise, size=points.shape)
    labels = np.concatenate([np.zeros(n_outer, dtype=int), np.ones(n_inner, dtype=int)])
    order = rng.permutation(n_points)
    return points[order].tolist(), labels[order].tolist()


DATASETS = {
    "circles": make_circles,
    "xor": make_xor,
    "two_moons": make_two_moons,
}


def validate(instance: Instance) -> None:
    """Guarantee the instance is well-posed (raise otherwise)."""
    arch = validate_arch(instance.arch)
    if arch[0] != 2:
        raise ValueError("BitNet datasets are 2-D, so arch[0] must be 2")
    if instance.activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation '{instance.activation}'")
    if instance.loss not in LOSSES:
        raise ValueError(f"unknown loss '{instance.loss}'")
    if instance.max_evaluations < 1:
        raise ValueError("max_evaluations must be positive")
    if float(instance.lambda_sparse) < 0:
        raise ValueError("lambda_sparse must be >= 0")
    points = np.asarray(instance.points, dtype=float)
    labels = np.asarray(instance.labels, dtype=int)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 1:
        raise ValueError("points must have shape (N, 2)")
    if labels.shape != (points.shape[0],):
        raise ValueError("points and labels must have the same number of rows")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be 0 or 1")
    if labels.min() == labels.max():
        raise ValueError("the dataset must contain both classes")


# =============================================================================
# Instances
# =============================================================================
def toy_instance(
    seed: int = 0,
    activation: str = "tanh",
    loss: str = "bce",
    lambda_sparse: float = 0.0,
) -> Instance:
    """2-D noisy XOR with a tiny 2 -> 4 -> 1 ternary network (17 parameters)."""
    rng = np.random.default_rng(seed)
    points, labels = make_xor(rng, n_points=160, noise=0.05)
    instance = Instance(
        name="toy",
        dataset="xor",
        arch=(2, 4, 1),
        points=points,
        labels=labels,
        activation=activation,
        loss=loss,
        max_evaluations=2_000,
        lambda_sparse=lambda_sparse,
        seed=seed,
    )
    validate(instance)
    return instance


def hard_instance(
    seed: int = 0,
    activation: str = "tanh",
    loss: str = "bce",
    lambda_sparse: float = 0.0,
) -> Instance:
    """2-D Two Moons with a deeper 2 -> 6 -> 4 -> 1 network (51 parameters)."""
    rng = np.random.default_rng(seed)
    points, labels = make_two_moons(rng, n_points=240, noise=0.08)
    instance = Instance(
        name="hard",
        dataset="two_moons",
        arch=(2, 6, 4, 1),
        points=points,
        labels=labels,
        activation=activation,
        loss=loss,
        max_evaluations=15_000,
        lambda_sparse=lambda_sparse,
        seed=seed,
    )
    validate(instance)
    return instance


BUILDERS = {"toy": toy_instance, "hard": hard_instance}


def build(
    name: str,
    seed: int = 0,
    *,
    activation: str | None = None,
    loss: str | None = None,
    lambda_sparse: float | None = None,
) -> Instance:
    """Build one instance; optional keyword overrides change its configuration."""
    if name not in BUILDERS:
        raise ValueError(f"unknown instance '{name}' (choose from {sorted(BUILDERS)})")
    overrides: dict[str, Any] = {}
    if activation is not None:
        overrides["activation"] = activation
    if loss is not None:
        overrides["loss"] = loss
    if lambda_sparse is not None:
        overrides["lambda_sparse"] = float(lambda_sparse)
    return BUILDERS[name](seed=seed, **overrides)


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate BitNet instances (JSON).")
    parser.add_argument("--name", choices=[*sorted(BUILDERS), "all"], default="all")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the dataset")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_INSTANCES_DIR)
    parser.add_argument(
        "--activation", choices=ACTIVATIONS, default=None,
        help="override the hidden activation (default: per instance)",
    )
    parser.add_argument(
        "--loss", choices=LOSSES, default=None,
        help="override the loss mode (default: per instance)",
    )
    parser.add_argument(
        "--lambda-sparse", type=float, default=None,
        help="override the sparsity penalty (default: 0.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    names = list(BUILDERS) if args.name == "all" else [args.name]
    written: list[Path] = []
    for name in names:
        instance = build(
            name,
            seed=args.seed,
            activation=args.activation,
            loss=args.loss,
            lambda_sparse=args.lambda_sparse,
        )
        out = instance.save(args.out_dir / f"{name}.json")
        written.append(out)
        print(
            f"Wrote '{name}': {instance.dataset}, arch {list(instance.arch)}, "
            f"{instance.n_params} params, {len(instance.points)} points, "
            f"budget={instance.max_evaluations} -> {out}"
        )
    return written


if __name__ == "__main__":
    main()
