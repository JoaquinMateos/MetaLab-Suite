# Wind Farm Layout Optimization — Assignment

> **MetaLab Suite · Problem #1 · student assignment**
> Place turbines to maximise expected power while mitigating the wake effect.

This folder is a **self-contained assignment**. Background theory (model, wake
physics, objective and constraints) is in
[`../docs/wind_farm_layout_optimization.pdf`](../docs/wind_farm_layout_optimization.pdf);
**this README is the hands-on guide** to the GUI, your solver, your own graphics
and the autograder.

> **The root of this folder contains only what you need:** your skeleton, the
> random-search example, the data and this README. Everything provided is under
> `given/`, and the autograder under `autograder/`. The random search is the
> *only* algorithm given — every other method is yours to design.

---

## 1. The task in one paragraph

Choose the positions of `N` turbines inside a buildable **terrain polygon**,
avoiding the **exclusion zones** and respecting a **minimum spacing**. For every
scenario of the **wind rose**, upwind turbines slow the wind reaching the
turbines behind them (simplified **Jensen wake model**), and each turbine turns
its (reduced) wind speed into power through a cubic curve. You must
**maximise the expected power** over the whole wind rose. The PDF has the full
formulation.

---

## 2. Quick start — open the GUI

From the **repository root**:

```bash
uv run streamlit run wind_farm_layout_optimization/given/app_wflo.py
```

or from **inside this folder**:

```bash
uv run streamlit run given/app_wflo.py
```

Streamlit prints a local URL (default <http://localhost:8501>); open it in your
browser. The shared benchmark instances (`instances/toy.json`, `instances/hard.json`,
generated with the fixed default seed 0) are committed in the repository, so
every student works on the same data. If the folder is ever empty, the GUI
regenerates them with seed 0 automatically.

### 2.1 The sidebar — what to run

1. **JSON instance** — pick `toy.json` or `hard.json`.
2. **Python solver script** — `random_search_wflo.py`, `student_wflo.py`, any
   new `.py` file you create in this folder, or type a custom path.
3. **Seed** and **Time limit (s)** — reproducibility seed and a hard wall/CPU
   budget for the solver subprocess.
4. **Run solver** — runs the selected script, saves the result and refreshes
   the view.
5. **View** — choose the **wake direction** and toggle **Draw wake cones**.

### 2.2 The visualiser

After a run you get:

* **metric cards**: expected power (MW), efficiency (%), feasibility, runtime;
* the **turbine layout**: terrain polygon, exclusion zones, turbines and the
  Jensen wake cones for the selected wind direction (infeasible layouts show a
  warning listing the violated constraints);
* the **convergence curve** from `history`;
* **Your graphics** (collapsed by default when empty): the numeric series you
  recorded with `self.trace(...)` and every figure returned by your
  `figures(data)` hook — see §4;
* **Solver output (JSON)**: the full result dictionary.

Before running anything the layout is shown with a random feasible layout so
you can explore the terrain and the wake cones.

### 2.3 Where your results are saved

| Output | File |
| --- | --- |
| Full run JSON (layout, report, `history`, `traces`, runtime) | `solutions/<instance>_<solver>.json` |
| Every displayed figure as PNG | `solutions/figures/<instance>_<solver>_<name>.png` |

Both folders are git-ignored. A toast after each run shows the JSON path.

---

## 3. Folder structure

```
wind_farm_layout_optimization/
├── README.md                     # this guide
├── student_wflo.py               # YOUR skeleton (BaseWFLOSolver + MySolver + figures template)
├── random_search_wflo.py         # the ONLY algorithm given (random search, uses self.trace)
├── instances/                    # shared toy.json, hard.json (seed 0, committed)
├── solutions/                    # your run JSON + figures/ (git-ignored)
├── given/                        # provided tools — read, do not edit
│   ├── simulator_wflo.py         #   WindFarmEnvironment (Jensen wake physics)
│   ├── generate_instances_wflo.py#   builds the toy/hard instances
│   └── app_wflo.py               #   Streamlit GUI (thin plotting layer)
└── autograder/
    ├── ingestion.py              # Codabench ingestion (timeout + constraints)
    └── score.py                  # Codabench scoring
```

All commands below are run **from the repository root**, after `uv sync`.

---

## 4. Changing the solver

Open `student_wflo.py`. It contains
the abstract interface and an empty `MySolver`:

```python
class BaseWFLOSolver(Tracer, ABC):
    def __init__(self, env, seed=0): ...
    @abstractmethod
    def solve(self, time_limit=None) -> list[list[float]]: ...

class MySolver(BaseWFLOSolver):   # <- implement this
    def solve(self, time_limit=None):
        raise NotImplementedError
```

Implement `solve` by walking **one** solution through the search space:

1. **initial solution** — e.g. `self.env.random_layout(seed=self.seed)`;
2. **perturbation** — a move that produces a neighbouring layout;
3. **acceptance** — hill climbing, simulated annealing, tabu, ...;
4. call `self.record(value)` each iteration (drives the built-in convergence
   curve) and optionally `self.trace(...)` (§5);
5. return the best feasible layout.

Useful helpers inherited from the base class:

| Helper | Meaning |
| --- | --- |
| `self.score(layout)` | expected power in MW (quantity to maximise) |
| `self.env.is_feasible(layout)` | checks terrain, exclusions and spacing |
| `self.env.random_layout(seed=...)` | a random feasible layout |
| `self.record(best_value)` | append best-so-far to `history` |
| `self.trace(**series)` | record anything per step for your graphics |
| `self.env.evaluate(layout)` | full report (power, efficiency, violations, ...) |

Run your solver from the GUI, or from the terminal:

```bash
uv run python -m wind_farm_layout_optimization.student_wflo \
    --instance wind_farm_layout_optimization/instances/toy.json \
    --out wind_farm_layout_optimization/solutions/toy_mysolver.json
```

Until you implement `solve`, the command prints a friendly reminder.

### Writing a brand-new solver file

Create `my_solver.py` in this folder. Subclass `BaseWFLOSolver` and end the file
with:

```python
from wind_farm_layout_optimization.student_wflo import BaseWFLOSolver, run_cli

class MyMethod(BaseWFLOSolver):
    name = "my_method"

    def solve(self, time_limit=None):
        ...

if __name__ == "__main__":
    run_cli(MyMethod)
```

Any `.py` file in this folder automatically appears in the sidebar's solver
list. Keep executable code under `if __name__ == "__main__":` (the GUI imports
your file to render your custom figures).

### The only algorithm given: random search

```bash
uv run python -m wind_farm_layout_optimization.random_search_wflo \
    --instance wind_farm_layout_optimization/instances/toy.json \
    --out wind_farm_layout_optimization/solutions/toy_random.json
```

Read `random_search_wflo.py` to see how to subclass the base, call `self.score`
and record convergence; then beat it in `student_wflo.py`.

---

## 5. Recording data and drawing your own graphics

### 5.1 Record per-step data with `self.trace(...)`

Every solver inherits from `metalab.trace.Tracer`. Inside your loop, call
`self.trace(...)` with any keyword names; each keyword becomes a named series
with one entry per call:

```python
def solve(self, time_limit=None):
    layout = self.env.random_layout(seed=self.seed)
    best_value = self.score(layout)
    self.trace(best=best_value, current=best_value, temperature=1.0)
    while budget_remains:
        candidate = perturb(layout)
        value = self.score(candidate)
        ...
        self.record(best_value)
        self.trace(best=best_value, current=value, temperature=temperature)
    return best_layout
```

Values can be numbers, lists, `(x, y)` pairs or NumPy arrays/scalars; they are
converted to JSON-friendly values automatically and stored under
`data["traces"]` in the run JSON.

Every **numeric** series (or series of `(x, y)` pairs) is plotted automatically:
one small figure per series inside **Your graphics**, and saved as PNG under
`solutions/figures/`.

### 5.2 Draw custom figures with `figures(data)`

Define a function named `figures(data)` in your solver file (there is a
template already in `student_wflo.py`). The GUI calls it after each run with
the result dictionary, shows the returned figures under **Your graphics** and
saves them as PNGs:

```python
from metalab import plots

def figures(data):
    figures = []
    traces = data.get("traces") or {}
    if "temperature" in traces:
        figures.append(("temperature", plots.convergence_figure(
            traces["temperature"], ylabel="T", color="#f59e0b")))
    if "current" in traces:
        figures.append(("candidates", plots.convergence_figure(
            traces["current"], ylabel="MW", color="#2563eb")))
    return figures   # or a single Figure, a list of Figures, or {name: Figure}
```

`data` is the same dictionary that is saved to `solutions/<instance>_<solver>.json`:

| Key | Contents |
| --- | --- |
| `solver` | solver `name` |
| `instance` | instance name (`toy` / `hard`) |
| `layout` | list of `[x, y]` turbine positions |
| `objective` | expected power in MW |
| `history` | best-so-far per iteration |
| `traces` | everything you recorded with `self.trace(...)` |
| `report` | full evaluation report (power, efficiency, feasibility, violations) |
| `runtime_s` | wall time of the solver |

`metalab.plots` provides `convergence_figure(series, ...)`,
`bar_figure(labels, first, second, ...)`, `trace_figures(traces)` and
`save_figure(fig, path)`. You can also build any matplotlib figure yourself.

### 5.3 Saving locally at the end

The run JSON (with your `traces`) is written by `run_cli` to `--out`, and the
GUI saves a copy automatically to `solutions/<instance>_<solver>.json`. Every
PNG rendered in the GUI (built-in layout/convergence, auto trace plots and
`figures(data)` outputs) goes to `solutions/figures/`. Both are git-ignored and
ready to reference in your report.

### 5.4 Editing the built-in visualiser (optional)

The problem-specific plots live in `given/app_wflo.py`:
`figure_layout(env, layout, scenario, draw_cones)` draws the terrain, exclusion
zones, turbines and wake cones; `convergence_figure(history, solver)` draws the
built-in convergence curve. The app calls
`gui.show_and_save_figure(ws, data, fig, "layout")` to show and save them. Edit
or extend these functions if you want to change the built-in view (this only
affects your local GUI; grading uses the simulator, not the app). You do not
need to touch `given/` to add your own graphics — prefer `figures(data)`.

---

## 6. Commands

### 6.1 Generate the instances

```bash
uv run python -m wind_farm_layout_optimization.given.generate_instances_wflo --name all
uv run python -m wind_farm_layout_optimization.given.generate_instances_wflo --name hard --seed 42
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name` | `all` | `toy`, `hard` or `all` |
| `--seed` | `0` | seed stored in the instance |
| `--out-dir` | `wind_farm_layout_optimization/instances` | output directory |

The committed `toy.json` and `hard.json` are the **shared instances** for the
whole class: the default `--seed 0` reproduces them exactly. If you want extra
instances for experiments, write them elsewhere (`--out-dir /tmp/wflo_extra
--seed 42`) so you keep the shared files untouched and comparable.

### 6.2 Inspect a random layout (simulator demo)

```bash
uv run python -m wind_farm_layout_optimization.given.simulator_wflo \
    --instance wind_farm_layout_optimization/instances/toy.json --seed 0
```

### 6.3 Launch the GUI

```bash
uv run streamlit run wind_farm_layout_optimization/given/app_wflo.py
```

### 6.4 Run your solver (CLI)

```bash
uv run python -m wind_farm_layout_optimization.student_wflo \
    --instance wind_farm_layout_optimization/instances/hard.json \
    --out wind_farm_layout_optimization/solutions/hard_mysolver.json --seed 0
```

---

## 7. Autograder (Codabench backend)

* **`autograder/ingestion.py`** runs the submitted solver on every instance, in
  a subprocess under a **strict CPU + wall timeout**, then verifies the physical
  constraints (*no overlapping turbines*, inside terrain, outside exclusions)
  and evaluates the expected power. It writes `predictions.json`.
* **`autograder/score.py`** reads those predictions and writes `scores.json`. An
  **infeasible** layout scores **0**; otherwise the per-instance score is
  `min(1, expected_power / reference_power)` and the final score is the mean.

Local run (from the repository root):

```bash
uv run python -m wind_farm_layout_optimization.autograder.ingestion \
    wind_farm_layout_optimization /tmp/wflo_out \
    wind_farm_layout_optimization/random_search_wflo.py --time-limit 60

uv run python -m wind_farm_layout_optimization.autograder.score /tmp/wflo_out /tmp/wflo_scores
```

On Codabench the programs are invoked positionally as
`python ingestion.py <input> <output> <submission>` and
`python score.py <input> <output>`.

### Uploading this assignment to Codabench

The repository includes a Codabench v2 bundle builder. Build this benchmark and
upload the zip once:

```bash
uv run python codabench/build_bundles.py --only wind_farm_layout_optimization
```

Upload `dist/codabench/wind_farm_layout_optimization_bundle.zip` via
**Benchmarks -> Management -> Upload**. Students then download the starting kit,
implement their solver, zip the `.py` file(s) and upload the zip under
**My Submissions**. Their results appear on the **Results** leaderboard
(`score`, `toy`, `hard`) plus a detailed results page. See
[`../codabench/README.md`](../codabench/README.md) for the full guide.

---

## 8. Deliverables

1. `student_wflo.py` implementing **one trajectory-based metaheuristic** as a
   `BaseWFLOSolver` subclass, using `WindFarmEnvironment` without modifying it.
2. Your best layouts for the `toy` and `hard` instances under `solutions/`
   (and the run JSON saved by the GUI/CLI).
3. A short report: convergence curve (built-in or from your `figures(data)`),
   best expected power/efficiency, and how your method handles the terrain,
   exclusion and spacing constraints.

> **Suite rule:** every problem folder ships with a README like this one,
> focused on the GUI, changing the solver, and implementing your own graphics.
