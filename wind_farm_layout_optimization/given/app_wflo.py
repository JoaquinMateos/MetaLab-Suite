"""Interactive Streamlit GUI for the WFLO assignment.

The shared chrome (sidebar, solver execution, figure rendering and the project
file editor) lives in :mod:`metalab.gui`; this file only supplies the
problem-specific plot: terrain, exclusion zones, turbines and the Jensen wake
cones.

Run it with (from the repository root)::

    uv run streamlit run wind_farm_layout_optimization/given/app_wflo.py
"""

from __future__ import annotations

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
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from metalab import gui  # noqa: E402
from metalab.workspace import ProblemWorkspace  # noqa: E402
from wind_farm_layout_optimization.given.simulator_wflo import (  # noqa: E402
    WindFarmEnvironment,
    polygon_bounds,
)


# ---------------------------------------------------------------------------
# Problem-specific plotting
# ---------------------------------------------------------------------------
def wake_cone(env: WindFarmEnvironment, position, direction_deg: float,
              length: float) -> np.ndarray:
    """Polygon of a Jensen wake cone starting at ``position`` (expanding cone)."""
    d = env.instance.turbine.rotor_diameter
    k = env.instance.turbine.wake_decay
    theta = np.deg2rad(direction_deg)
    along = np.array([np.cos(theta), np.sin(theta)])
    perp = np.array([-along[1], along[0]])
    origin = np.asarray(position, dtype=float)

    xs = np.linspace(0.0, length, 24)
    half = d / 2.0 + k * xs
    left = origin + xs[:, None] * along + half[:, None] * perp
    right = origin + xs[:, None] * along - half[:, None] * perp
    return np.vstack([left, right[::-1]])


def figure_layout(env, layout, scenario, draw_cones: bool = True) -> plt.Figure:
    inst = env.instance
    x0, y0, x1, y1 = polygon_bounds(inst.terrain)
    fig, ax = plt.subplots(figsize=(9, 6.5))

    terrain = np.asarray(inst.terrain + [inst.terrain[0]], dtype=float)
    ax.fill(terrain[:, 0], terrain[:, 1], color="#e8f5e9", edgecolor="#2e7d32",
            linewidth=2, zorder=0, label="terrain")
    for i, zone in enumerate(inst.exclusion_zones):
        poly = np.asarray(zone + [zone[0]], dtype=float)
        ax.fill(poly[:, 0], poly[:, 1], color="#ffcdd2", edgecolor="#c62828",
                hatch="//", linewidth=1.2, zorder=1,
                label="exclusion zone" if i == 0 else None)
    if draw_cones and scenario is not None and layout:
        length = float(np.hypot(x1 - x0, y1 - y0))
        for position in layout:
            cone = wake_cone(env, position, scenario.direction_deg, length)
            ax.add_patch(MplPolygon(cone, closed=True, facecolor="#1976d2",
                                    alpha=0.12, edgecolor="none", zorder=2))
    if layout:
        pts = np.asarray(layout, dtype=float)
        ax.scatter(pts[:, 0], pts[:, 1], s=55, c="crimson", edgecolors="white",
                   linewidths=1.0, zorder=4, label="turbines")
    if scenario is not None:
        theta = np.deg2rad(scenario.direction_deg)
        cxn = float(np.mean([p[0] for p in inst.terrain]))
        cyn = float(np.max([p[1] for p in inst.terrain]))
        scale = 0.12 * (x1 - x0)
        ax.annotate("", xy=(cxn + scale * np.cos(theta), cyn + scale * np.sin(theta)),
                    xytext=(cxn, cyn),
                    arrowprops={"arrowstyle": "-|>", "color": "#1565c0", "lw": 2})

    ax.set_aspect("equal")
    ax.set_xlim(x0 - 0.03 * (x1 - x0), x1 + 0.03 * (x1 - x0))
    ax.set_ylim(y0 - 0.03 * (y1 - y0), y1 + 0.03 * (y1 - y0))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = "Turbine layout"
    if scenario is not None:
        title += f" — wakes for wind from {scenario.direction_deg:.0f}° at {scenario.speed:.0f} m/s"
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    return fig


def convergence_figure(history: list[float], solver: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(history, color="darkgreen")
    ax.set_xlabel("iteration")
    ax.set_ylabel("best expected power (MW)")
    ax.set_title(f"Convergence — {solver}")
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    gui.setup_page("WFLO Studio — MetaLab Suite")
    ws = ProblemWorkspace.from_app(__file__)

    def generate() -> None:
        from wind_farm_layout_optimization.given.generate_instances_wflo import main as gen
        gen([])

    instance_path = gui.sidebar_instance(ws, generate)
    env = WindFarmEnvironment.from_file(instance_path)
    solver_path = gui.sidebar_solver(ws)

    st.sidebar.header("View")
    directions = sorted({round(s.direction_deg) for s in env.instance.wind_rose})
    dominant = max(env.instance.wind_rose, key=lambda s: s.probability)
    direction = st.sidebar.selectbox(
        "Wake direction", directions,
        index=(directions.index(round(dominant.direction_deg))
               if round(dominant.direction_deg) in directions else 0),
    )
    scenario = next(s for s in env.instance.wind_rose if round(s.direction_deg) == direction)
    draw_cones = st.sidebar.checkbox("Draw wake cones", value=True)

    seed, time_limit, run = gui.sidebar_run("Run solver")

    gui.header("WFLO Studio",
               "Load an instance, pick a solver script, run it, and inspect the "
               "turbine layout together with the Jensen wake cones.")
    gui.metrics([
        ("Turbines N", env.instance.n_turbines),
        ("Exclusion zones", len(env.instance.exclusion_zones)),
        ("Wind scenarios", len(env.instance.wind_rose)),
        ("Min. spacing", f"{env.instance.min_spacing:.0f} m"),
    ])

    if run:
        gui.execute(ws, solver_path, instance_path, seed, time_limit)

    data = st.session_state.get(gui.RUN_KEY)
    tab_view, tab_files = st.tabs(["Visualiser", "Project files"])
    with tab_view:
        if data is None:
            st.info("Choose a solver in the sidebar and press **Run solver**.")
            gui.show_figure(figure_layout(env, env.random_layout(seed=0), scenario, draw_cones))
        else:
            report = data.get("report") or env.evaluate(data["layout"])
            gui.metrics([
                ("Expected power", f"{report['expected_power_mw']:.2f} MW"),
                ("Efficiency", f"{report['expected_efficiency'] * 100:.1f} %"),
                ("Feasible", "yes" if report["feasible"] else "no"),
                ("Runtime", f"{data['runtime_s']:.2f} s"),
            ])
            if not report["feasible"]:
                st.warning("Infeasible layout — " + ", ".join(
                    f"{k}: {report[k]}" for k in ("outside_terrain", "inside_exclusion",
                                                  "spacing_violations") if report.get(k)
                ))
            left, right = st.columns([3, 2])
            with left:
                gui.show_and_save_figure(
                    ws, data, figure_layout(env, data["layout"], scenario, draw_cones), "layout"
                )
            with right:
                history = data.get("history") or []
                if history:
                    gui.show_and_save_figure(
                        ws, data,
                        convergence_figure(history, data.get("solver", "solver")),
                        "convergence",
                    )
                else:
                    st.info("This solver did not report a convergence history.")
            with st.expander("Your graphics", expanded=bool(data.get("traces"))):
                gui.render_student_graphics(ws, data)
            with st.expander("Solver output (JSON)"):
                st.json({k: v for k, v in data.items() if k != "layout"})
    with tab_files:
        gui.file_explorer(ws)


if __name__ == "__main__":
    main()
