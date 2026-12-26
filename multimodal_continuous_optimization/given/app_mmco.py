"""Interactive Streamlit GUI for the MMCO assignment.

The shared chrome (sidebar, solver execution, figure rendering and the project
file editor) lives in :mod:`metalab.gui`; this file only draws the terrain (for
2-D instances), the best coordinates against the hidden signal, and the
convergence curve.

Run it with (from the repository root)::

    uv run streamlit run multimodal_continuous_optimization/given/app_mmco.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from metalab import gui  # noqa: E402
from metalab.workspace import ProblemWorkspace  # noqa: E402
from multimodal_continuous_optimization.given.simulator_mmco import FUNCTIONS  # noqa: E402


# ---------------------------------------------------------------------------
# Problem-specific plotting
# ---------------------------------------------------------------------------
def landscape_figure(data: dict) -> plt.Figure:
    """2-D: the terrain with the signal and the best point; n-D: coordinates."""
    inst = data["instance"]
    report = data["report"]
    spec = FUNCTIONS[inst["function"]]
    optimum = np.asarray(inst["optimum"], dtype=float)
    best_x = report.get("best_x")
    lo, hi = inst["bounds"]
    n = int(inst["dimension"])

    if n == 2:
        grid = np.linspace(lo, hi, 160)
        xx, yy = np.meshgrid(grid, grid)
        points = np.stack([xx, yy], axis=-1) - optimum + spec.argmin
        zz = spec.fn(points)
        zz = zz - float(zz.min())
        fig, ax = plt.subplots(figsize=(8, 6.4))
        ax.contourf(xx, yy, np.log1p(zz), levels=30, cmap="viridis")
        ax.scatter(*optimum, marker="*", s=260, c="gold", edgecolors="black",
                   zorder=5, label="true signal")
        if best_x is not None:
            ax.scatter(*best_x, marker="X", s=140, c="crimson", edgecolors="white",
                       zorder=6, label="best found")
        ax.set_title(f"{inst['function']} terrain ({inst['name']})")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(loc="upper right", fontsize=8)
        return fig

    fig, ax = plt.subplots(figsize=(8, 5.2))
    idx = np.arange(n)
    ax.bar(idx - 0.2, optimum, width=0.4, color="#94a3b8", label="true signal")
    if best_x is not None:
        ax.bar(idx + 0.2, best_x, width=0.4, color="#dc2626", label="best found")
    ax.set_xticks(idx)
    ax.set_xlabel("dimension")
    ax.set_ylabel("coordinate")
    ax.set_title(f"{inst['function']} ({inst['name']}): coordinates vs the hidden signal")
    ax.legend(fontsize=8)
    return fig


def convergence_figure(data: dict) -> plt.Figure:
    trace = data.get("trace") or []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if trace:
        ax.plot([p[0] for p in trace], [p[1] for p in trace], color="#16a34a")
    ax.axhline(data["report"].get("optimum_value", 0.0), color="#94a3b8",
               linestyle="--", linewidth=1, label="optimum")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("best value")
    ax.set_title("Convergence (best-so-far)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    gui.setup_page("MMCO Studio — MetaLab Suite")
    ws = ProblemWorkspace.from_app(__file__)

    def generate() -> None:
        from multimodal_continuous_optimization.given.generate_instances_mmco import main as gen
        gen([])

    instance_path = gui.sidebar_instance(ws, generate)
    inst = json.loads(instance_path.read_text(encoding="utf-8"))
    solver_path = gui.sidebar_solver(ws)
    seed, time_limit, run = gui.sidebar_run("Run solver")

    gui.header(
        "MMCO Studio",
        "Find the strongest rescue signal (the global optimum) of a multimodal "
        "terrain without exceeding the evaluation budget.",
    )
    gui.metrics([
        ("Function", inst["function"]),
        ("Dimension", inst["dimension"]),
        ("Budget", inst["max_evaluations"]),
        ("Bounds", f"[{inst['bounds'][0]}, {inst['bounds'][1]}]"),
    ])

    if run:
        gui.execute(ws, solver_path, instance_path, seed, time_limit)

    data = st.session_state.get(gui.RUN_KEY)
    tab_view, tab_files = st.tabs(["Visualiser", "Project files"])
    with tab_view:
        if data is None:
            st.info("Choose a solver in the sidebar and press **Run solver**.")
        else:
            report = data["report"]
            gui.metrics([
                ("Evaluations", f"{report['evaluations']} / {report['budget']}"),
                ("Best value", f"{report['best_value']:.6g}"),
                ("Gap", f"{report['gap']:.3g}"),
                ("Hit", "yes" if report["hit"] else "no"),
                ("Valid", "yes" if report["valid"] else "no"),
            ])
            left, right = st.columns([3, 2])
            with left:
                gui.show_and_save_figure(ws, data, landscape_figure(data), "landscape")
            with right:
                gui.show_and_save_figure(ws, data, convergence_figure(data), "convergence")
            with st.expander("Your graphics", expanded=bool(data.get("traces"))):
                gui.render_student_graphics(ws, data)
            with st.expander("Solver output (JSON)"):
                st.json({k: v for k, v in data.items()
                         if k not in ("trace", "solver_history")})
    with tab_files:
        gui.file_explorer(ws)


if __name__ == "__main__":
    main()
