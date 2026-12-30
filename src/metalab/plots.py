"""Ready-made matplotlib figures to build your own graphics quickly.

A solver script opts into custom graphics by defining::

    def figures(data):
        from metalab import plots
        return [
            ("my convergence", plots.convergence_figure(data["traces"]["best"])),
        ]

``data`` is the run result dictionary (the same JSON that is saved under
``solutions/``); ``data["traces"]`` holds everything recorded with
``self.trace(...)``. The GUI calls ``figures(data)`` after every run, shows the
returned figures and saves them as PNGs under ``solutions/figures/``.

Supported return shapes: one ``Figure``; a list of ``Figure``; a list of
``(title, Figure)`` pairs; or a ``{title: Figure}`` dictionary.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def _xy(series) -> tuple[list, list]:
    """Accept ``[y1, y2, ...]`` or ``[[x1, y1], [x2, y2], ...]`` -> ``(xs, ys)``."""
    series = list(series)
    if series and isinstance(series[0], (list, tuple)) and len(series[0]) == 2:
        return [p[0] for p in series], [p[1] for p in series]
    return list(range(1, len(series) + 1)), series


def convergence_figure(
    series,
    title: str = "Convergence",
    xlabel: str = "step",
    ylabel: str = "value",
    reference: float | None = None,
    color: str = "#16a34a",
) -> Figure:
    """Best-so-far curve from a list of values or of ``(x, y)`` pairs.

    ``reference`` draws an optional dashed horizontal line (e.g. the optimum).
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs, ys = _xy(series)
    ax.plot(xs, ys, color=color)
    if reference is not None:
        ax.axhline(reference, color="#94a3b8", linestyle="--", linewidth=1, label="reference")
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return fig


def bar_figure(
    labels,
    first,
    second=None,
    first_name: str = "first",
    second_name: str = "second",
    title: str = "",
    ylabel: str = "",
) -> Figure:
    """Grouped bars for one or two series (e.g. best point vs optimum per dimension)."""
    fig, ax = plt.subplots(figsize=(8, 5.2))
    idx = list(range(len(labels)))
    width = 0.4 if second is not None else 0.6
    offset = 0.2 if second is not None else 0.0
    ax.bar([i - offset for i in idx], list(first), width=width, color="#94a3b8",
           label=first_name)
    if second is not None:
        ax.bar([i + offset for i in idx], list(second), width=width, color="#dc2626",
               label=second_name)
    ax.set_xticks(idx)
    ax.set_xticklabels([str(v) for v in labels])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 115) -> Path:
    """Save a figure to ``path`` (tightly cropped) and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return path


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_point(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and _is_number(value[0])
        and _is_number(value[1])
    )


def scalar_traces(traces: dict) -> dict[str, list]:
    """Keep only the traces that are sequences of numbers or ``(x, y)`` pairs."""
    out: dict[str, list] = {}
    for key, series in (traces or {}).items():
        if (
            isinstance(series, list)
            and series
            and (all(_is_number(v) for v in series) or all(_is_point(v) for v in series))
        ):
            out[key] = series
    return out


def trace_figures(traces: dict) -> dict[str, Figure]:
    """One small convergence figure per numeric trace recorded by the solver."""
    return {
        key: convergence_figure(series, title=key, ylabel=key)
        for key, series in scalar_traces(traces).items()
    }
