"""Shared Streamlit base for every MetaLab Suite problem GUI.

A problem app only supplies its own ``figure_*`` function(s); the shared chrome
in this module gives it, for free:

* page setup and the sidebar (instance, solver, seed, time limit, Run);
* execution of the chosen solver script in a subprocess, with timeout and
  error handling, storing the parsed result in ``st.session_state["run"]``;
* figure rendering as a tightly cropped PNG sized to fit the viewport;
* a **Project files** tab where the user can browse and edit any text file of
  the repository (e.g. tweak a solver, save it, and run it again).
"""

from __future__ import annotations

import io
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402

from metalab.workspace import ProblemWorkspace, run_solver_script  # noqa: E402

RUN_KEY = "run"


# ---------------------------------------------------------------------------
# Page / layout helpers
# ---------------------------------------------------------------------------
def setup_page(title: str) -> None:
    """Configure the Streamlit page (wide layout, no emoji icon)."""
    st.set_page_config(page_title=title, layout="wide")


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def metrics(items: Iterable[tuple[str, object]]) -> None:
    """Render a row of ``(label, value)`` metric cards."""
    items = list(items)
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items, strict=True):
        col.metric(label, value)


# ---------------------------------------------------------------------------
# Figures: tight PNG + viewport-friendly width
# ---------------------------------------------------------------------------
def figure_png(fig: plt.Figure, dpi: int = 115) -> bytes:
    """Render a figure to tightly-cropped PNG bytes and close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return buffer.getvalue()


def fit_width(aspect: float, max_height: int = 540, max_width: int = 1040) -> int:
    """Pixel width that keeps an image of the given aspect ratio <= ``max_height``."""
    return int(min(max_width, max(360, max_height * aspect)))


def show_figure(fig: plt.Figure, aspect: float | None = None,
                max_height: int = 540) -> None:
    """Display a matplotlib figure fitted to the viewport."""
    if aspect is None:
        width_in, height_in = fig.get_size_inches()
        aspect = float(width_in) / float(height_in)
    st.image(figure_png(fig), width=fit_width(aspect, max_height=max_height))


# ---------------------------------------------------------------------------
# Sidebar: instance, solver, run
# ---------------------------------------------------------------------------
def sidebar_instance(ws: ProblemWorkspace,
                     generate: Callable[[], None] | None = None) -> Path:
    """Instance selector. Calls ``generate()`` if there are no instances yet."""
    st.sidebar.header("Instance")
    files = ws.instances()
    if not files and generate is not None:
        with st.spinner("No instances found — generating the defaults..."):
            generate()
        files = ws.instances()
    choice = st.sidebar.selectbox("JSON instance", [p.name for p in files])
    return ws.instances_dir / choice


def sidebar_solver(ws: ProblemWorkspace) -> Path:
    """Solver selector (root-level scripts of the problem) + custom path."""
    st.sidebar.header("Solver")
    solvers = ws.solvers()
    choice = st.sidebar.selectbox("Python solver script", [p.name for p in solvers])
    custom = st.sidebar.text_input("...or a custom path", value="")
    return Path(custom) if custom.strip() else (ws.folder / choice)


def sidebar_run(label: str = "Run solver", default_time: float = 20.0) -> tuple[int, float, bool]:
    """Seed, time-limit and Run button. Returns ``(seed, time_limit, clicked)``."""
    st.sidebar.header("Run")
    seed = st.sidebar.number_input("Seed", value=0, step=1)
    time_limit = st.sidebar.slider("Time limit (s)", 1.0, 120.0, default_time, step=1.0)
    clicked = st.sidebar.button(label, type="primary")
    return int(seed), float(time_limit), bool(clicked)


def execute(ws: ProblemWorkspace, solver_path: Path, instance_path: Path,
            seed: int, time_limit: float, key: str = RUN_KEY) -> dict | None:
    """Run ``solver_path`` on ``instance_path`` and keep the result in session state."""
    with st.spinner(f"Running {solver_path.name}..."), tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.json"
        outcome = run_solver_script(
            solver_path, instance_path, out, seed=seed,
            wall_limit=time_limit, cpu_limit=time_limit,
        )
    if not outcome["ok"]:
        st.error(f"Solver failed: {outcome['error']}")
        st.session_state.pop(key, None)
        return None
    data = {**outcome["result"], "solver_file": solver_path.name,
            "runtime_s": outcome["runtime_s"]}
    st.session_state[key] = data
    return data


# ---------------------------------------------------------------------------
# Project files: browse + edit + save any text file of the repository
# ---------------------------------------------------------------------------
def file_explorer(ws: ProblemWorkspace) -> None:
    """A file browser / editor for the whole repository, inside the GUI."""
    st.subheader("Project files")
    st.caption(
        "Browse and edit any text file of the repository. Save, switch back to "
        "the Visualiser tab and press Run to see the effect of your change."
    )
    files = ws.project_files()
    if not files:
        st.info("No editable files found.")
        return

    current = st.selectbox("File", files, key="mm_file")
    try:
        content = ws.read_text(current)
    except OSError as exc:
        st.error(f"Cannot read {current}: {exc}")
        return

    edited = st.text_area("Content", content, height=460, key=f"mm_editor::{current}")
    col_save, col_revert, _ = st.columns([1, 1, 4])
    if col_save.button("Save", type="primary", disabled=(edited == content)):
        ws.write_text(current, edited)
        st.success(f"Saved {current}")
        st.rerun()
    if col_revert.button("Revert"):
        st.session_state.pop(f"mm_editor::{current}", None)
        st.rerun()

    with st.expander("Create a new file"):
        new_path = st.text_input("Relative path", value="", placeholder="e.g. my_solver.py")
        if st.button("Create") and new_path.strip():
            try:
                ws.write_text(new_path.strip(), "")
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success(f"Created {new_path.strip()}")
                st.rerun()
