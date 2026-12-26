"""Shared, problem-agnostic helpers for the MetaLab Suite problems.

* :class:`~metalab.trace.Tracer` -- record per-step series for your graphics.
* :mod:`metalab.plots` -- ready-made matplotlib figures.
* :mod:`metalab.workspace` -- problem folders, discovery and the solver runner.
* :mod:`metalab.gui` -- the shared Streamlit base (sidebar, figures, file editor).
* :mod:`metalab.scoring` -- Codabench ingestion/score plumbing.
"""

from metalab.trace import Tracer

__all__ = ["Tracer"]
