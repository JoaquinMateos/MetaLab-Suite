# MetaLab Suite

> An educational suite of **metaheuristic optimization** problems — each one
> a self-contained folder with a simulator, a baseline solver, an instance
> generator and an interactive **Streamlit GUI** with a built-in code editor.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-6E56CF.svg)](https://github.com/astral-sh/uv)

---

## What is this?

MetaLab Suite is a teaching resource for **metaheuristics**: hill climbing,
simulated annealing, tabu search, iterated local search, population-based
methods and friends. Each folder is a complete, runnable optimisation problem
where students can:

1. **generate** reproducible instances,
2. **run** a reference baseline solver,
3. **explore** the solution space in a local web GUI,
4. **record anything they need per step** and **draw their own figures**,
5. **keep every run and every figure saved locally** under `solutions/`,
6. **submit** their solver to Codabench and track results on a leaderboard.

Everything is managed with a single [**uv**](https://docs.astral.sh/uv/) project:
one lockfile, one virtual environment, many problems.

---

## Problems

| Folder | Problem | Objective | Baseline |
| --- | --- | --- | --- |
| [`wind_farm_layout_optimization/`](wind_farm_layout_optimization/README.md) | Wind Farm Layout Optimization (WFLO) — **assignment** | maximise expected power | random search (example only) |
| [`dynamic_drone_routing/`](dynamic_drone_routing/README.md) | Dynamic Drone Routing Problem (DDRP) — **assignment** | minimise distance + unserved penalty | random search (example only) |
| [`multimodal_continuous_optimization/`](multimodal_continuous_optimization/README.md) | Multimodal Continuous Optimization (MMCO) — **assignment** | find the global optimum within an evaluation budget | random sampling (example only) |
| [`bitnet_local_optimization/`](bitnet_local_optimization/README.md) | Discrete Ternary Neural Network (BitNet) Optimization — **assignment** | minimise classification cost with ternary weights `{-1, 0, 1}` | random sampling (example only) |

Each problem README is the place to start: it walks through the GUI, how to
change the solver, and how to record data and plot your own graphics.

### Theory handouts

The first three problems have standalone PDF handouts in [`docs/`](docs/)
(BitNet's guide is its README):

| PDF | Level | Contents |
| --- | --- | --- |
| [`wind_farm_layout_optimization.pdf`](docs/wind_farm_layout_optimization.pdf) | assignment | WFLO theory: terrain & exclusions, simplified Jensen wake model, objective (no worked algorithm) |
| [`dynamic_drone_routing.pdf`](docs/dynamic_drone_routing.pdf) | advanced | the Dynamic Drone Routing Problem (Dorling et al., 2016): objective, capacity/battery constraints, rolling-horizon and tabu search |
| [`multimodal_continuous_optimization.pdf`](docs/multimodal_continuous_optimization.pdf) | assignment | the multimodal-terrain family, the hidden signal, the distance objective and the evaluation budget |

---

## Requirements

* Python 3.11–3.13 (pinned to 3.12 in `.python-version`)
* [uv](https://docs.astral.sh/uv/getting-started/installation/)

uv is the only prerequisite — it will fetch and manage the Python interpreter
and every dependency for you.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# or via Homebrew
brew install uv
```

---

## Quick start

```bash
# 1. clone
git clone https://github.com/JoaquinMateos/MetaLab-Suite.git
cd MetaLab-Suite

# 2. create the environment (one venv for the whole suite)
uv sync

# 3. open a GUI (from the repository root)
uv run streamlit run wind_farm_layout_optimization/given/app_wflo.py
uv run streamlit run dynamic_drone_routing/given/app_ddrp.py
uv run streamlit run multimodal_continuous_optimization/given/app_mmco.py
uv run streamlit run bitnet_local_optimization/given/app_bitnet.py
```

Streamlit prints a local URL (default <http://localhost:8501>); open it in your
browser.

### Shared instances

Every problem ships its **shared benchmark instances** committed in the
repository (`instances/toy.json` and `instances/hard.json`), all generated with
the generators' fixed default **`--seed 0`** and NumPy's deterministic
`default_rng(0)`. Every student therefore starts from the exact same data.

The generators are deterministic: running them again with the default seed
recreates the committed files byte-for-byte (a test enforces this). To
reproduce them explicitly or create extra experimental instances:

```bash
# recreate the shared instances (identical to the committed ones)
uv run python -m wind_farm_layout_optimization.given.generate_instances_wflo --name all
uv run python -m dynamic_drone_routing.given.generate_instances_ddrp --name all
uv run python -m multimodal_continuous_optimization.given.generate_instances_mmco --name all
uv run python -m bitnet_local_optimization.given.generate_instances_bitnet --name all

# extra experimental instances, without overwriting the shared ones
uv run python -m wind_farm_layout_optimization.given.generate_instances_wflo \
    --name all --seed 42 --out-dir /tmp/wflo_extra
```

> Prefer developing and comparing algorithms on the shared `toy` and `hard`
> instances; keep the same solver seed too (`Seed` in the sidebar / `--seed` on
> the CLI) when comparing two methods.

Add `--group dev` to be explicit about the development tools (pytest, ruff,
ipykernel) — they are part of the `dev` dependency group and are installed by a
plain `uv sync` as well.

---

## Using the GUIs

All four GUIs share the same layout, built on `metalab.gui`.

### Sidebar — choose what to run

| Control | What it does |
| --- | --- |
| **Instance** | Pick an instance JSON; if none exist yet the GUI generates the defaults for you. |
| **Solver** | Pick a solver script from the problem folder, or type a **custom path**. Any `.py` file you create in the problem folder appears in the list. |
| **Seed** / **Time limit** | Reproducibility seed and the wall/CPU budget for the solver subprocess. |
| **Run** | Runs the solver in a subprocess, saves the result and refreshes the view. |
| Problem-specific **View** controls | WFLO: wake direction and cones. DDRP: map size, step-by-step timeline, playback. |

### Visualiser

The main view shows the metric cards, the problem's built-in figures, an
expander with the solver output (JSON), and a **Your graphics** expander with
everything your solver recorded or drew (see below).

### Where your results are saved

Every run is saved locally (both folders are git-ignored):

| Output | Location |
| --- | --- |
| Full run JSON (report, layouts/routes, `traces`, ...) | `<problem>/solutions/<instance>_<solver>.json` |
| Every displayed figure as PNG | `<problem>/solutions/figures/<instance>_<solver>_<name>.png` |

The GUI shows a toast with the exact JSON path after each run.

---

## How to change the solver

* Open `student_<problem>.py` in your editor.
* Implement the single abstract method of `MySolver` (`solve` or `reoptimize`).
  The docstring lists the design questions; the `random_search_<problem>.py`
  file is the only complete algorithm given and a working example to copy.
* Select `student_<problem>.py` in the sidebar and press **Run**.

You can also add a brand-new script at the root of a problem folder (for
example `my_method.py`). Define your class and end the file with:

```python
if __name__ == "__main__":
    run_cli(MySolver)   # or run_cli(YourClass)
```

Every solver script follows the same command-line contract, which is also what
the GUI and the autograders call:

```bash
uv run python -m <problem>.<solver_file> \
    --instance <problem>/instances/toy.json \
    --out <problem>/solutions/toy_yoursolver.json \
    --seed 0
```

---

## How to record data and draw your own graphics

This is a three-step workflow that works identically in all four problems.

### 1. Record whatever you need, step by step

Every `BaseSolver` inherits from `metalab.trace.Tracer`. Inside your algorithm,
call `self.trace(...)` once per iteration / re-optimisation with any keyword
names you like:

```python
self.trace(best=best_value)
self.trace(best=best_value, current=value, temperature=temperature)
self.trace(population=population.copy())  # NumPy arrays become JSON lists
```

Every keyword becomes a named series (`data["traces"]["best"]`, ...) that is
written into the run JSON and saved locally with the rest of the run.

### 2. Let the GUI plot them — or write `figures(data)`

* All **numeric series** (plain numbers or `(x, y)` pairs) are plotted
  automatically: one small convergence figure each, inside **Your graphics**,
  and saved as PNG under `solutions/figures/`.
* For **custom plots**, define a function `figures(data)` in your solver script.
  The GUI imports your solver file, calls `figures(data)` after the run and
  displays + saves every returned figure. `data` is the run result dictionary
  (the same JSON that is saved under `solutions/`, including `data["traces"]`).

```python
from metalab import plots

def figures(data):
    traces = data.get("traces") or {}
    figures = []
    if "best" in traces:
        figures.append(("best so far", plots.convergence_figure(traces["best"])))
    if "current" in traces:
        figures.append(("candidate values", plots.convergence_figure(
            traces["current"], color="#dc2626", title="Sampled values")))
    return figures
```

Return shapes accepted by the hook: one `Figure`; a list of `Figure`; a list
of `(title, Figure)` pairs; or a `{title: Figure}` dictionary. Any matplotlib
figure works — build it from `data["traces"]`, the final solution or the report.

`metalab.plots` ships quick builders: `convergence_figure(series, ...)` and
`bar_figure(labels, first, second, ...)`, plus `save_figure(fig, path)` if you
also want to save figures from a standalone script.

### 3. Everything is saved locally at the end

| What | File |
| --- | --- |
| Your recorded traces + full report/solution | `<problem>/solutions/<instance>_<solver>.json` |
| Auto trace plots and `figures(data)` outputs | `<problem>/solutions/figures/<instance>_<solver>_<name>.png` |

The solver's `run_cli` writes the JSON (including `"traces"`); the GUI saves
both the JSON and the PNGs for the selected run. Both locations are git-ignored
and ready to attach to your report.

> Keep executable code in a solver file under `if __name__ == "__main__":`.
> The GUI imports the file in-process to call `figures(data)`, so top-level code
> outside that guard would run when the figures are rendered.

### Editing the built-in visualiser (optional)

If you want to change the problem's **built-in** figures (rather than adding
your own), edit the `figure_*` functions in `given/app_<problem>.py`. They
receive the same run `data` dictionary and return a matplotlib `Figure`; the
GUI shows and saves them with `gui.show_and_save_figure(ws, data, fig, "name")`.
This only affects your local GUI — grading uses the simulator, not the app.

---

## Codabench integration

Each problem can be published as a **Codabench v2 benchmark** so students can
upload their own metaheuristic and see their results on the leaderboard.

Build all four upload bundles (written to the git-ignored `dist/codabench/`):

```bash
uv run python codabench/build_bundles.py
```

Each `dist/codabench/<problem>_bundle.zip` contains the task definition, pages,
shared instances, ingestion/scoring programs, reference data and a starting kit.

### Publishing (course organizer)

1. Upload `<problem>_bundle.zip` on Codabench via **Benchmarks -> Management
   -> Upload** (one benchmark per problem).
2. Share the benchmark link with students. They can download the starting kit
   (template solver + working baseline) from the benchmark page.
3. Results appear automatically on the **Results** leaderboard after each
   submission: the overall `score`, the per-instance `toy` and `hard` values,
   and a detailed results page.

### Submitting (student)

1. Implement your metaheuristic locally in `student_<problem>.py` (or a new
   `.py` file defining a concrete solver class).
2. Zip your solver file(s), e.g. `zip submission.zip student_bitnet.py` (or
   `solver.py`).
3. Upload the zip under **My Submissions** on the Codabench benchmark page.

The ingestion program runs the shared `toy` and `hard` instances with the
problem's timeout and validity checks; the scoring program writes Codabench's
`scores.json` (`score`, `toy`, `hard`) plus `detailed_results.html`.

Bundles run on Codabench's default `codalab/codalab-legacy:py312` image (NumPy
and SciPy are included; SimPy is vendored into the DDRP bundle). A custom image
is optional — see [`codabench/README.md`](codabench/README.md) for the full
guide, bundle layout, Dockerfile and local dry-run instructions.

---

## Repository structure

```
MetaLab Suite/
├── pyproject.toml                 # the single uv project & shared dependencies
├── uv.lock                        # fully reproducible dependency lock
├── .python-version                # interpreter pin (3.12)
├── README.md                      # you are here
├── LICENSE                        # MIT
├── docs/                          # theory handouts (PDF) per problem
│   ├── wind_farm_layout_optimization.pdf   # assignment (theory)
│   ├── dynamic_drone_routing.pdf           # advanced
│   └── multimodal_continuous_optimization.pdf
├── codabench/                     # Codabench v2 bundle builder + upload guide
│   ├── build_bundles.py           # builds dist/codabench/<problem>_bundle.zip
│   ├── Dockerfile                 # optional custom image
│   └── README.md
├── src/
│   └── metalab/                   # shared layer used by every problem
│       ├── __init__.py
│       ├── trace.py               # Tracer: record per-step series for graphics
│       ├── plots.py               # ready-made matplotlib figures + save_figure
│       ├── workspace.py           # ProblemWorkspace + loader + solver runner
│       ├── gui.py                 # Streamlit base: sidebar, figures, traces,
│       │                          #   local PNG/JSON saving
│       └── scoring.py             # Codabench ingestion/score plumbing
├── wind_farm_layout_optimization/ # Problem #1 — student assignment
│   ├── student_wflo.py            # YOUR FILE: OOP skeleton (BaseWFLOSolver + MySolver)
│   ├── random_search_wflo.py      # the ONLY algorithm given (random search)
│   ├── instances/                 # shared seed-0 toy.json, hard.json (committed)
│   ├── solutions/                 # your outputs (git-ignored)
│   ├── given/                     # provided — read, do not edit
│   │   ├── simulator_wflo.py      #   WindFarmEnvironment (Jensen wakes)
│   │   ├── generate_instances_wflo.py
│   │   └── app_wflo.py            #   Streamlit GUI
│   └── autograder/                # Codabench ingestion.py + score.py
├── dynamic_drone_routing/         # Problem #2 — SimPy simulation assignment
│   ├── student_ddrp.py            # YOUR FILE: OOP skeleton (BaseSolver + MySolver)
│   ├── random_search_ddrp.py      # the ONLY algorithm given (random search)
│   ├── instances/                 # shared seed-0 toy.json, hard.json (committed)
│   ├── solutions/                 # your outputs (git-ignored)
│   ├── given/                     # provided — read, do not edit
│   │   ├── simulator_ddrp.py      #   SimPy engine
│   │   ├── generate_instances_ddrp.py
│   │   ├── assets/                #   optional PNG icons (drone/depot/package)
│   │   └── app_ddrp.py            #   Streamlit visualiser
│   └── autograder/                # Codabench ingestion.py + score.py
├── multimodal_continuous_optimization/   # Problem #3 — budget-constrained optimization
│   ├── student_mmco.py            # YOUR FILE: BaseSolver (black box) + MySolver
│   ├── random_search_mmco.py      # the ONLY algorithm given (random search)
│   ├── run_local.py               # terminal test harness
│   ├── README.md                  # technical guide
│   ├── instances/                 # shared seed-0 toy.json, hard.json (committed)
│   ├── solutions/                 # your outputs (git-ignored)
│   ├── given/                     # provided — read, do not edit
│   │   ├── simulator_mmco.py      #   environment engine (evaluation budget)
│   │   ├── generate_instances_mmco.py
│   │   └── app_mmco.py            #   Streamlit visualiser
│   └── autograder/                # Codabench ingestion.py + score.py
└── bitnet_local_optimization/     # Problem #4 — local search on ternary networks
    ├── student_bitnet.py          # YOUR FILE: BaseSolver (black box) + MySolver
    ├── random_search_bitnet.py    # the ONLY algorithm given (random search)
    ├── visualize_bitnet.py        # decision boundary, network graph, convergence
    ├── run_local.py               # terminal test harness
    ├── README.md                  # technical guide
    ├── instances/                 # shared seed-0 toy.json, hard.json (committed)
    ├── solutions/                 # your outputs (git-ignored)
    ├── given/                     # provided — read, do not edit
    │   ├── simulator_bitnet.py    #   ternary network environment + budget
    │   ├── generate_instances_bitnet.py
    │   └── app_bitnet.py          #   Streamlit GUI
    └── autograder/                # Codabench ingestion.py + score.py
```

### Anatomy of a problem folder

Every problem follows a **“given vs. yours”** split and keeps the folder root clean:
only *your* file, the random-search example, the data and the README live there;
the provided tools and the autograder are tucked into subfolders.

| Path | Purpose |
| --- | --- |
| `student_<problem>.py` | **Your file**: OOP skeleton (abstract base + `MySolver`) and a `figures(data)` template |
| `random_search_<problem>.py` | The **only** algorithm given (random search, OOP); also shows `self.trace(...)` |
| `instances/` | Shared benchmark JSONs (`toy`, `hard`; seed 0, committed) |
| `solutions/` | Your outputs: run JSON + `figures/*.png` (git-ignored) |
| `given/simulator_<problem>.py` | Provided: the objective / simulation (the "ground truth") |
| `given/generate_instances_<problem>.py` | Provided: builds the `toy` and `hard` instances |
| `given/app_<problem>.py` | Provided: Streamlit GUI (a thin plotting layer over `metalab.gui`) |
| `autograder/ingestion.py`, `autograder/score.py` | Backend: Codabench ingestion + scoring programs |
| `README.md` | Technical guide: GUI tour, solver workflow, graphics guide |
| `codabench/build_bundles.py` | Packages every problem into an uploadable Codabench bundle |

### Shared layer (`src/metalab/`)

The four GUIs do **not** duplicate their scaffolding:

* `metalab.trace` — `Tracer` mixin: `self.trace(name=value)` records per-step
  series into the run JSON.
* `metalab.plots` — `convergence_figure`, `bar_figure`, `trace_figures`,
  `save_figure`.
* `metalab.workspace` — `ProblemWorkspace` (instances and solvers),
  `load_module`, and the single `run_solver_script` with wall/CPU timeout.
* `metalab.gui` — Streamlit chrome: sidebar, run + error handling, figure
  sizing, `show_and_save_figure`, and `render_student_graphics` (auto traces +
  `figures(data)` hook).
* `metalab.scoring` — Codabench ingestion/score plumbing.

Each `given/app_<problem>.py` only defines its problem-specific `figure_*`
functions and a short `main()`.

---

## Shared tooling

Core dependencies (see `pyproject.toml`):

* **Mathematical evaluation** — `numpy`, `scipy`, `pandas`, `networkx`
* **Discrete-event simulation** — `simpy`
* **Visualisation & GUIs** — `matplotlib`, `plotly`, `streamlit`
* **Quality of life** — `tqdm`

Development group (`uv sync --group dev`): `pytest`, `pytest-cov`, `ruff`,
`ipykernel` — these are installed by default by `uv sync`.

Common commands:

```bash
uv sync                 # install runtime deps (+ the dev group by default)
uv sync --group dev     # same, explicit about dev tooling
uv run ruff check .     # lint
uv run pytest           # run the test suite
```

---

## The README rule

> **Whenever a problem folder is finished, it gets a comprehensive `README.md`
> focused on the student workflow: how to use the GUI, how to change the solver
> and add their own graphics (recording traces, `figures(data)`, local saving),
> the folder structure, and the exact `uv run …` commands to launch the GUI,
> the baseline solver and the instance generator.**

This keeps every problem self-explanatory and the suite consistent.

---

## License

Released under the [MIT License](LICENSE) (Copyright 2026 Joaquin Mateos).
