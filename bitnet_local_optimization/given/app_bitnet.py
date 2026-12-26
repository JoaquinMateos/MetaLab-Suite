"""Interactive Streamlit GUI for the BitNet local-search assignment.

The shared chrome (sidebar, solver execution, figure rendering, local saving
and the project file editor) lives in :mod:`metalab.gui`; this file only draws
the problem-specific pictures: the decision boundary, the sparse ternary
network graph, and the convergence curve.

Run it with (from the repository root)::

    uv run streamlit run bitnet_local_optimization/given/app_bitnet.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from bitnet_local_optimization.given.simulator_bitnet import Instance  # noqa: E402
from bitnet_local_optimization.visualize_bitnet import (  # noqa: E402
    convergence_figure,
    decision_boundary_figure,
    network_figure,
)
from metalab import gui  # noqa: E402
from metalab.workspace import ProblemWorkspace  # noqa: E402


def main() -> None:
    gui.setup_page("BitNet Studio — MetaLab Suite")
    ws = ProblemWorkspace.from_app(__file__, extra_non_solver_files={"visualize_bitnet.py"})

    def generate() -> None:
        from bitnet_local_optimization.given.generate_instances_bitnet import main as gen
        gen([])

    instance_path = gui.sidebar_instance(ws, generate)
    instance = Instance.load(instance_path)
    solver_path = gui.sidebar_solver(ws)
    seed, time_limit, run = gui.sidebar_run("Run solver")

    gui.header(
        "BitNet Studio",
        "Search a strictly ternary {-1, 0, 1} weight configuration that minimises "
        "the classification cost of a tiny BitNet-style network.",
    )
    gui.metrics([
        ("Architecture", " -> ".join(str(v) for v in instance.arch)),
        ("Parameters D", instance.n_params),
        ("Budget", instance.max_evaluations),
        ("Activation / loss", f"{instance.activation} / {instance.loss}"),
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
            best_cost = report.get("best_cost")
            accuracy = report.get("best_accuracy")
            sparsity = report.get("best_sparsity")
            gui.metrics([
                ("Evaluations", f"{report['evaluations']} / {report['budget']}"),
                ("Best cost", f"{best_cost:.6g}" if best_cost is not None else "n/a"),
                ("Accuracy", f"{accuracy * 100:.1f} %" if accuracy is not None else "n/a"),
                ("Sparsity", f"{sparsity * 100:.1f} %" if sparsity is not None else "n/a"),
                ("Valid", "yes" if report["valid"] else "no"),
            ])
            weights = report.get("best_weights")
            if not weights:
                st.warning("This run produced no valid ternary weight vector.")
            else:
                left, right = st.columns([3, 2])
                with left:
                    gui.show_and_save_figure(
                        ws, data, decision_boundary_figure(instance, weights),
                        "decision_boundary",
                    )
                with right:
                    gui.show_and_save_figure(
                        ws, data, convergence_figure(data), "convergence"
                    )
                gui.show_and_save_figure(
                    ws, data, network_figure(instance, weights), "network",
                    max_height=430,
                )
            with st.expander("Your graphics", expanded=bool(data.get("traces"))):
                gui.render_student_graphics(ws, data)
            with st.expander("Solver output (JSON)"):
                st.json({k: v for k, v in data.items()
                         if k not in ("instance", "trace", "solver_history")})
    with tab_files:
        gui.file_explorer(ws)


if __name__ == "__main__":
    main()
