"""Visualize a BitNet ternary-network solution.

Given an instance and a solution (a run JSON or a raw weight vector), produce:

* a **2-D decision boundary** overlaid with the dataset points;
* a **sparse network graph** with active edges coloured by sign (blue = +1,
  red = -1) and pruned 0 weights faded in the background;
* a **convergence curve** with best cost and accuracy vs evaluations used;
* optionally a **side-by-side comparison** of two solutions.

CLI (from the repository root)::

    uv run python bitnet_local_optimization/visualize_bitnet.py \
        --instance bitnet_local_optimization/instances/toy.json \
        --solution bitnet_local_optimization/solutions/toy_random_search.json

The same figure builders are imported by the Streamlit GUI
(``given/app_bitnet.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from bitnet_local_optimization.given.simulator_bitnet import (  # noqa: E402
    Instance,
    forward_logits,
    score_weights,
    sigmoid,
    unpack_weights,
)
from metalab.plots import save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_INSTANCES_DIR = HERE / "instances"
DEFAULT_OUT_DIR = HERE / "solutions" / "figures"

CLASS_COLORS = {0: "#2563eb", 1: "#dc2626"}
POSITIVE_EDGE = "#2563eb"
NEGATIVE_EDGE = "#dc2626"
PRUNED_EDGE = "#64748b"


# ---------------------------------------------------------------------------
# Solution loading
# ---------------------------------------------------------------------------
def extract_weights(solution: Any) -> list[int]:
    """Pull the ternary weight vector out of a run JSON (or pass a raw list)."""
    if isinstance(solution, dict):
        report = solution.get("report") or {}
        for candidate in (
            solution.get("best_weights"),
            report.get("best_weights"),
            solution.get("weights"),
            report.get("weights"),
        ):
            if candidate is not None:
                return list(candidate)
        raise ValueError("solution JSON has no best_weights field")
    return list(solution)


def load_solution(path: str | Path) -> Any:
    """Load a run JSON or a raw JSON weight list."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Decision boundary
# ---------------------------------------------------------------------------
def _draw_decision(
    ax,
    instance: Instance,
    weights: Any,
    resolution: int = 140,
) -> dict[str, float]:
    points = np.asarray(instance.points, dtype=float)
    labels = np.asarray(instance.labels, dtype=int)
    metrics = score_weights(weights, instance)

    x_lo, x_hi = float(points[:, 0].min()), float(points[:, 0].max())
    y_lo, y_hi = float(points[:, 1].min()), float(points[:, 1].max())
    pad = 0.12 * max(x_hi - x_lo, y_hi - y_lo, 1e-6)
    x_lo, x_hi = x_lo - pad, x_hi + pad
    y_lo, y_hi = y_lo - pad, y_hi + pad

    xs = np.linspace(x_lo, x_hi, resolution)
    ys = np.linspace(y_lo, y_hi, resolution)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    logits = forward_logits(weights, instance.arch, grid, instance.activation)
    probabilities = sigmoid(logits).reshape(xx.shape)
    ax.contourf(
        xx, yy, probabilities, levels=20, cmap="RdBu_r", vmin=0.0, vmax=1.0,
        alpha=0.72, zorder=0,
    )
    ax.contour(xx, yy, probabilities, levels=[0.5], colors="#0f172a",
               linewidths=1.5, zorder=1)

    point_logits = forward_logits(weights, instance.arch, points, instance.activation)
    predictions = (point_logits >= 0.0).astype(int)
    for cls in (0, 1):
        mask = labels == cls
        if np.any(mask):
            ax.scatter(
                points[mask, 0], points[mask, 1], s=28, c=CLASS_COLORS[cls],
                edgecolors="white", linewidths=0.8, zorder=3,
                label=f"class {cls}",
            )
    wrong = predictions != labels
    if np.any(wrong):
        ax.scatter(
            points[wrong, 0], points[wrong, 1], s=64, facecolors="none",
            edgecolors="black", linewidths=1.0, zorder=4, label="misclassified",
        )

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(alpha=0.15)
    ax.legend(loc="best", fontsize=8, framealpha=0.92)
    return metrics


def decision_boundary_figure(
    instance: Instance,
    weights: Any,
    resolution: int = 140,
    title: str | None = None,
) -> Figure:
    """2-D decision regions with the dataset points and misclassifications."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    metrics = _draw_decision(ax, instance, weights, resolution)
    if title is None:
        title = (
            f"{instance.name} | accuracy {metrics['accuracy'] * 100:.1f}% | "
            f"cost {metrics['cost']:.4f} | sparsity {metrics['sparsity'] * 100:.1f}%"
        )
    ax.set_title(title, fontsize=10.5)
    return fig


# ---------------------------------------------------------------------------
# Sparse network graph
# ---------------------------------------------------------------------------
def network_figure(
    instance: Instance,
    weights: Any,
    title: str | None = None,
) -> Figure:
    """Draw the MLP: active edges coloured by sign, pruned 0 edges faded."""
    arch = tuple(int(v) for v in instance.arch)
    layers = unpack_weights(weights, arch)
    metrics = score_weights(weights, instance)
    sizes = list(arch)
    max_size = max(sizes)
    n_layers = len(sizes)

    fig_w = max(7.0, 1.8 * n_layers + 2.0)
    fig_h = max(5.0, 0.55 * max_size + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    positions: list[list[tuple[float, float]]] = []
    for layer, size in enumerate(sizes):
        ys = [(size - 1) / 2.0 - i for i in range(size)]
        positions.append([(float(layer), float(y)) for y in ys])

    # Pruned (0) edges first, faded into the background.
    for layer_index, (matrix, _bias) in enumerate(layers):
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] != 0.0:
                    continue
                x1, y1 = positions[layer_index][i]
                x2, y2 = positions[layer_index + 1][j]
                ax.plot(
                    [x1, x2], [y1, y2], color=PRUNED_EDGE, alpha=0.10,
                    linewidth=0.7, linestyle=(0, (2, 3)), zorder=1,
                )

    # Active edges: blue for +1, red for -1.
    for layer_index, (matrix, _bias) in enumerate(layers):
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                weight = float(matrix[i, j])
                if weight == 0.0:
                    continue
                x1, y1 = positions[layer_index][i]
                x2, y2 = positions[layer_index + 1][j]
                color = POSITIVE_EDGE if weight > 0 else NEGATIVE_EDGE
                ax.plot(
                    [x1, x2], [y1, y2], color=color, alpha=0.72,
                    linewidth=1.4, zorder=2,
                )

    # Bias nodes (diamonds) below each non-input layer.
    bottom = min(y for layer in positions for _x, y in layer)
    bias_y = bottom - 1.05
    for layer_index, (_matrix, bias) in enumerate(layers):
        bias_x = float(layer_index + 1)
        for j, bias_value in enumerate(bias):
            if float(bias_value) == 0.0:
                continue
            color = POSITIVE_EDGE if bias_value > 0 else NEGATIVE_EDGE
            node_x, node_y = positions[layer_index + 1][j]
            ax.plot(
                [bias_x, node_x], [bias_y, node_y], color=color, alpha=0.5,
                linewidth=1.0, zorder=2,
            )
        ax.scatter(
            [bias_x], [bias_y], marker="D", s=64, facecolors="white",
            edgecolors="#0f172a", linewidths=1.1, zorder=5,
        )
        ax.text(bias_x, bias_y - 0.42, f"b{layer_index + 1}", ha="center",
                va="top", fontsize=7, color="#334155")

    # Neurons.
    for layer_index, size in enumerate(sizes):
        if layer_index == 0:
            face = "#dbeafe"
        elif layer_index == n_layers - 1:
            face = "#fee2e2"
        else:
            face = "#f1f5f9"
        for i in range(size):
            x, y = positions[layer_index][i]
            ax.add_patch(Circle((x, y), 0.18, facecolor=face,
                                edgecolor="#0f172a", linewidth=1.1, zorder=4))
            if layer_index == 0:
                label = f"x{i + 1}"
            elif layer_index == n_layers - 1:
                label = "y"
            else:
                label = f"h{layer_index}.{i + 1}"
            ax.text(x, y, label, ha="center", va="center", fontsize=6.8,
                    color="#0f172a", zorder=6)

    handles = [
        Line2D([0], [0], color=POSITIVE_EDGE, lw=2, label="+1 weight"),
        Line2D([0], [0], color=NEGATIVE_EDGE, lw=2, label="-1 weight"),
        Line2D([0], [0], color=PRUNED_EDGE, lw=1, linestyle=(0, (2, 3)),
               alpha=0.4, label="0 (pruned)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="#0f172a", markersize=7, label="bias"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=4, fontsize=8, frameon=False)
    ax.set_xlim(-0.55, n_layers - 0.45)
    ax.set_ylim(bias_y - 0.85, max(y for layer in positions for _x, y in layer) + 0.65)
    ax.set_aspect("equal")
    ax.axis("off")
    if title is None:
        title = (
            f"{instance.name} | sparse ternary network "
            f"(sparsity {metrics['sparsity'] * 100:.1f}%, "
            f"{int(round((1.0 - metrics['sparsity']) * instance.n_params))} active)"
        )
    ax.set_title(title, fontsize=11, pad=10)
    return fig


# ---------------------------------------------------------------------------
# Convergence
# ---------------------------------------------------------------------------
def convergence_figure(data: Any, title: str | None = None) -> Figure:
    """Best cost and accuracy vs evaluations from a run dict or trace list."""
    if isinstance(data, dict):
        trace = data.get("trace") or []
        solver = data.get("solver", "solver")
        instance = data.get("instance")
        instance_name = instance.get("name") if isinstance(instance, dict) else instance
    else:
        # Accept a trace list of (evaluations, cost[, accuracy]); a raw weight
        # vector has no trace points.
        trace = [
            point for point in data
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        solver = ""
        instance_name = ""

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if not trace:
        ax.text(0.5, 0.5, "No evaluations recorded", ha="center", va="center",
                transform=ax.transAxes, color="#64748b")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("best cost")
    else:
        xs = [float(point[0]) for point in trace]
        costs = [float(point[1]) for point in trace]
        ax.plot(xs, costs, color="#16a34a", linewidth=1.6, marker="o",
                markersize=3, label="best cost")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("best cost (lower is better)", color="#16a34a")
        ax.tick_params(axis="y", labelcolor="#16a34a")
        lines: list[Any] = list(ax.get_lines())
        if all(len(point) >= 3 for point in trace):
            accuracies = [float(point[2]) for point in trace]
            right = ax.twinx()
            (acc_line,) = right.plot(
                xs, accuracies, color="#2563eb", linewidth=1.4, linestyle="--",
                marker="s", markersize=2.5, label="accuracy",
            )
            right.set_ylabel("accuracy", color="#2563eb")
            right.set_ylim(0.0, 1.02)
            right.tick_params(axis="y", labelcolor="#2563eb")
            lines.append(acc_line)
        ax.legend(lines, [str(line.get_label()) for line in lines], fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    default = f"{instance_name or 'run'} | convergence" + (f" ({solver})" if solver else "")
    ax.set_title(title or default)
    return fig


# ---------------------------------------------------------------------------
# Comparison / saving
# ---------------------------------------------------------------------------
def comparison_figure(
    instance: Instance,
    solutions: dict[str, Any],
    resolution: int = 120,
) -> Figure:
    """Side-by-side decision boundaries for two (or more) solutions."""
    items = list(solutions.items())
    if not items:
        raise ValueError("comparison needs at least one solution")
    fig, axes = plt.subplots(
        1, len(items), figsize=(6.2 * len(items), 5.4), squeeze=False
    )
    for ax, (label, weights) in zip(axes[0], items, strict=True):
        metrics = _draw_decision(ax, instance, weights, resolution)
        ax.set_title(
            f"{label}: accuracy {metrics['accuracy'] * 100:.1f}% | "
            f"cost {metrics['cost']:.4g}",
            fontsize=10,
        )
    fig.suptitle(f"{instance.name} | solution comparison", fontsize=12)
    fig.tight_layout()
    return fig


def save_visualizations(
    instance: Instance,
    data: Any,
    out_dir: str | Path,
    prefix: str | None = None,
) -> list[Path]:
    """Save decision-boundary, network and convergence PNGs; return their paths."""
    weights = extract_weights(data)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if prefix is None:
        solver = data.get("solver", "solution") if isinstance(data, dict) else "solution"
        prefix = f"{instance.name}_{solver}"
    return [
        save_figure(
            decision_boundary_figure(instance, weights),
            out / f"{prefix}_decision_boundary.png",
        ),
        save_figure(
            network_figure(instance, weights),
            out / f"{prefix}_network.png",
        ),
        save_figure(
            convergence_figure(data),
            out / f"{prefix}_convergence.png",
        ),
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a BitNet solution.")
    parser.add_argument(
        "--instance", type=Path, default=DEFAULT_INSTANCES_DIR / "toy.json",
        help="instance JSON produced by generate_instances_bitnet.py",
    )
    parser.add_argument(
        "--solution", type=Path, required=True,
        help="run JSON with best_weights (or a raw JSON list of weights)",
    )
    parser.add_argument(
        "--compare", type=Path, default=None,
        help="optional second solution for a side-by-side decision-boundary figure",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    instance = Instance.load(args.instance)
    data = load_solution(args.solution)
    weights = extract_weights(data)
    metrics = score_weights(weights, instance)
    paths = save_visualizations(instance, data, args.out_dir)

    if args.compare is not None:
        other_data = load_solution(args.compare)
        other_weights = extract_weights(other_data)
        label_a = data.get("solver", "solution A") if isinstance(data, dict) else "solution A"
        label_b = (
            other_data.get("solver", "solution B")
            if isinstance(other_data, dict) else "solution B"
        )
        paths.append(
            save_figure(
                comparison_figure(instance, {label_a: weights, label_b: other_weights}),
                Path(args.out_dir) / f"{instance.name}_comparison.png",
            )
        )

    print(
        f"Instance   : {instance.name}  ({instance.dataset}, arch {list(instance.arch)})"
    )
    print(
        f"Solution   : accuracy={metrics['accuracy'] * 100:.1f}%  "
        f"cost={metrics['cost']:.6g}  sparsity={metrics['sparsity'] * 100:.1f}%"
    )
    for path in paths:
        print(f"Saved      : {path}")
    return paths


if __name__ == "__main__":
    main()
