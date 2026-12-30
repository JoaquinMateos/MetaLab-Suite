# Multimodal Continuous Optimization (MMCO)

> **MetaLab Suite · Problem #3 · student assignment**
> A sensor swarm must triangulate the strongest rescue signal in a continuous,
> multimodal terrain full of false positives.

This folder is a **self-contained assignment**. Background theory (the
multimodal-terrain family, the hidden signal, the distance objective and the
evaluation budget) is in
[`../docs/multimodal_continuous_optimization.pdf`](../docs/multimodal_continuous_optimization.pdf);
**this README is the hands-on guide** to the GUI, your solver, your own
graphics, the environment and the autograder.

> The scarce resource here is **not time** — it is the **evaluation budget**.
> The environment counts every call to the objective and cuts (or penalises) any
> call beyond the limit.

---

## 1. The problem in one paragraph

The terrain is a classic **multimodal function** in `n` continuous dimensions,
shifted so that its single **global optimum** (the rescue signal) sits at a
random location, surrounded by many **local optima** (false positives). A
population-based metaheuristic (DE, PSO, GA, CMA-ES, ...) must locate the global
optimum while evaluating the terrain **at most** `max_evaluations` times. The
objective returned by the environment is a **cost to minimise** (the opposite of
signal strength).

---

## 2. Quick start — open the GUI

From the **repository root**:

```bash
uv run streamlit run multimodal_continuous_optimization/given/app_mmco.py
```

or from **inside this folder**:

```bash
uv run streamlit run given/app_mmco.py
```

Streamlit prints a local URL (default <http://localhost:8501>); open it in your
browser. The shared benchmark terrains (`instances/toy.json`, `instances/hard.json`,
generated with the fixed default seed 0) are committed in the repository, so
every student works on the same data. If the folder is ever empty, the GUI
regenerates them with seed 0 automatically.

### 2.1 The sidebar — what to run

1. **JSON instance** — pick `toy.json` (2-D) or `hard.json` (10-D).
2. **Python solver script** — `random_search_mmco.py`, `student_mmco.py`, any
   new `.py` file you create in this folder, or type a custom path.
3. **Seed** and **Time limit (s)** — reproducibility seed and a hard wall/CPU
   budget for the solver subprocess.
4. **Run solver** — runs the selected script, saves the result and refreshes
   the view.

### 2.2 The visualiser

After a run you get:

* **metric cards**: evaluations/budget, best value, gap, hit, valid;
* the **landscape picture**: for 2-D instances a filled contour plot of the
  terrain with the hidden signal (gold star) and the best point found (red X);
  for higher dimensions a bar chart of the best coordinates against the optimum;
* the **convergence curve** (best-so-far vs evaluations) with the optimum as a
  dashed reference line;
* **Your graphics** (collapsed by default when empty): the numeric series you
  recorded with `self.trace(...)` and every figure returned by your
  `figures(data)` hook — see §4;
* **Solver output (JSON)**: the result dictionary without the big traces.

### 2.3 Where your results are saved

| Output | File |
| --- | --- |
| Full run JSON (report, instance, `trace`, `traces`, runtime) | `solutions/<instance>_<solver>.json` |
| Every displayed figure as PNG | `solutions/figures/<instance>_<solver>_<name>.png` |

Both folders are git-ignored. A toast after each run shows the JSON path.

---

## 3. Folder structure

```
multimodal_continuous_optimization/
├── README.md                          # this guide
├── __init__.py
├── student_mmco.py                    # YOUR file: BaseSolver (black box) + MySolver + figures template
├── random_search_mmco.py              # the ONLY algorithm given (random search, uses self.trace)
├── run_local.py                       # terminal test harness
├── instances/                         # shared toy.json, hard.json (seed 0, committed)
├── solutions/                         # your run JSON + figures/ (git-ignored)
├── given/                             # provided — read, do not edit
│   ├── __init__.py
│   ├── simulator_mmco.py              # the environment engine (ground truth)
│   ├── generate_instances_mmco.py     # builds the toy/hard terrains
│   └── app_mmco.py                    # Streamlit visualiser (thin plotting layer)
└── autograder/                        # Codabench ingestion.py + score.py
```

All commands below are run **from the repository root**, after `uv sync`.

---

## 4. Changing the solver

Open `student_mmco.py`. The **only**
way your solver learns anything about the terrain is the callback
`self.evaluate(x)` / `self.query(x)`: you never see the mathematical function,
its name or its optimum.

```python
class BaseSolver(Tracer, ABC):
    def __init__(self, evaluate, dimension, lower, upper, budget, seed=0): ...
    def propose(self): ...              # a random point in [lower, upper]^dimension
    def propose_population(self, size): ...
    def clip(self, x): ...
    def query(self, x): ...             # evaluate + count one budget unit
    @abstractmethod
    def solve(self): ...

class MySolver(BaseSolver):             # <- implement this
    def solve(self):
        raise NotImplementedError
```

Every `self.query(x)` consumes one evaluation; once `self.queries == self.budget`
the environment refuses further calls (and the run is invalid), so budget your
evaluations carefully. `self.query` also updates the incumbent `self.best_x` and
`self.best_value`. Useful attributes: `self.queries`, `self.remaining`,
`self.rng`, `self.dimension`, `self.lower`, `self.upper`.

Design questions:

* single-solution (hill climbing, simulated annealing) or population-based
  (DE, PSO, GA, CMA-ES)? The budget favours methods that use it well;
* how do you keep a healthy **exploration / exploitation** balance?
* how do you handle the strict budget (never call past `self.budget`)?

Implement `solve` to return the best point found.

Run your solver from the GUI, or from the terminal with `run_local.py`:

```bash
uv run python multimodal_continuous_optimization/run_local.py --solver student
```

or directly through the shared CLI contract:

```bash
uv run python -m multimodal_continuous_optimization.student_mmco \
    --instance multimodal_continuous_optimization/instances/toy.json \
    --out multimodal_continuous_optimization/solutions/toy_mysolver.json --seed 0
```

Until you implement `solve`, the skeleton prints a friendly reminder.

### Writing a brand-new solver file

Create `my_solver.py` in this folder. Subclass `BaseSolver` and end the file
with:

```python
from multimodal_continuous_optimization.student_mmco import BaseSolver, run_cli

class MyMethod(BaseSolver):
    name = "my_method"

    def solve(self):
        ...

if __name__ == "__main__":
    run_cli(MyMethod)
```

Any `.py` file in this folder automatically appears in the sidebar's solver
list, and `run_local.py --solver my_solver.py` also accepts any file defining a
concrete `BaseSolver` subclass. Keep executable code under
`if __name__ == "__main__":` (the GUI imports your file to render your custom
figures).

### The only algorithm given: random search

`random_search_mmco.py` provides `RandomSearchSolver(BaseSolver)` — the **only**
algorithm you are given. It samples uniformly random points and keeps the best
one until the budget is spent: no memory, no neighbourhood, no learning.

```bash
uv run python multimodal_continuous_optimization/run_local.py --solver random_search
uv run python multimodal_continuous_optimization/run_local.py --solver random_search \
    --instance multimodal_continuous_optimization/instances/hard.json
```

On the multimodal terrains it barely scratches the surface (a **gap** well above
zero, `hit=False`), which is exactly the point: the population-based
metaheuristic that closes that gap is **yours to write** in `student_mmco.py`.

---

## 5. Recording data and drawing your own graphics

### 5.1 Record per-step data with `self.trace(...)`

Every solver inherits from `metalab.trace.Tracer`. Inside your algorithm, call
`self.trace(...)` with any keyword names you want:

```python
def solve(self):
    population = self.propose_population(30)
    ...
    while self.queries < self.budget:
        ...
        self.trace(best=self.best_value, queries=self.queries,
                   spread=float(population.std()))
    return self.best_x
```

Values can be numbers, lists, `(x, y)` pairs or NumPy arrays/scalars; they are
converted to JSON-friendly values and stored under `data["traces"]` in the run
JSON. Note that for the 10-D `hard` terrain the budget is 100 000 evaluations —
record with a stride or only on improvements if you want a smaller JSON.

Every **numeric** series (or series of `(x, y)` pairs) is plotted automatically:
one small figure per series inside **Your graphics**, and saved as PNG under
`solutions/figures/`.

### 5.2 Draw custom figures with `figures(data)`

Define a function named `figures(data)` in your solver file (there is a
template already in `student_mmco.py`). The GUI calls it after each run with
the result dictionary, shows the returned figures under **Your graphics** and
saves them as PNGs:

```python
from metalab import plots

def figures(data):
    traces = data.get("traces") or {}
    figures = []
    if "spread" in traces:
        figures.append(("population spread", plots.convergence_figure(
            traces["spread"], xlabel="evaluation", ylabel="std", color="#7c3aed")))
    if "best" in traces:
        figures.append(("my best trace", plots.convergence_figure(
            traces["best"], reference=data["report"].get("optimum_value"))))
    return figures   # or a single Figure, a list of Figures, or {name: Figure}
```

`data` is the same dictionary that is saved to
`solutions/<instance>_<solver>.json`:

| Key | Contents |
| --- | --- |
| `solver`, `solver_class`, `seed` | solver name, class and seed |
| `instance` | `name`, `function`, `dimension`, `bounds`, `optimum`, `max_evaluations`, ... |
| `report` | evaluations, budget, best value, `best_x`, gap, hit, valid, optimum value |
| `optimum` | hidden optimum coordinates |
| `trace` | built-in downsampled `[[evaluations, best_value], ...]` from the environment |
| `traces` | everything you recorded with `self.trace(...)` |
| `solver_history` | your solver's `history` list of `(queries, best)` |
| `error` | error message if the solver stopped abnormally |
| `runtime_s` | wall time of the solver |

`metalab.plots` provides `convergence_figure(series, ...)`,
`bar_figure(labels, first, second, ...)`, `trace_figures(traces)` and
`save_figure(fig, path)`. You can also build any matplotlib figure yourself.

### 5.3 Saving locally at the end

The run JSON (with your `traces`) is written by `run_cli` to `--out`, and both
`run_local.py` and the GUI save a copy under `solutions/<instance>_<solver>.json`.
Every PNG rendered in the GUI (the built-in landscape/convergence, auto trace
plots and `figures(data)` outputs) goes to `solutions/figures/`. Both locations
are git-ignored and ready to reference in your report.

### 5.4 Editing the built-in visualiser (optional)

The problem-specific plots live in `given/app_mmco.py`:
`landscape_figure(data)` draws the 2-D contour terrain (or the n-D bar chart),
and `convergence_figure(data)` draws the built-in convergence curve. The app
uses `gui.show_and_save_figure(ws, data, fig, "landscape")`. Edit or extend
these functions if you want to change the built-in view (this only affects your
local GUI; grading uses the environment, not the app). You do not need to touch
`given/` to add your own graphics — prefer `figures(data)`.

---

## 6. The environment

`SignalEnvironment` is the referee. It wraps the terrain and the budget.

```python
from multimodal_continuous_optimization.given.simulator_mmco import (
    Instance, SignalEnvironment, EvaluationBudgetExceeded,
)

instance = Instance.load("multimodal_continuous_optimization/instances/toy.json")
env = SignalEnvironment(instance)          # strict budget by default
cost = env.evaluate(env.random_solution())  # counts as one evaluation
report = env.report()
```

| Call | Returns / effect |
| --- | --- |
| `env.evaluate(x)` | the terrain cost at `x`; **counts one evaluation** |
| `env.evaluate_many(pop)` | the costs of a whole population (`len(pop)` calls) |
| `env.remaining` | evaluations left in the budget |
| `env.random_solution(rng=None)` | a random point inside the domain |
| `env.optimum_value` | the best achievable value (at the true signal) |
| `env.report()` | evaluations used, best value, gap, `hit`, `valid`, ... |
| `env.export()` | instance + report + downsampled convergence `trace` |

### Budget enforcement

| Mode | Behaviour past the budget |
| --- | --- |
| `strict_budget=True` (default) | **cut**: raises `EvaluationBudgetExceeded` |
| `strict_budget=False` | **penalise**: returns `penalty` (default `1e12`) |

Either way the run is flagged: `report()["budget_exceeded"] is True` and
`report()["valid"] is False`, so the autograder can invalidate it.

### Available terrains

`rastrigin`, `ackley`, `griewank`, `schwefel`, `levy`, `styblinski_tang`,
`drop_wave` (2-D), `schaffer_n2` (2-D). Each instance stores the function name,
the dimension, the bounds, the **location of the global optimum** and the
budget; `validate()` guarantees the terrain is well-posed.

---

## 7. Commands

### 7.1 Generate the terrains

```bash
uv run python -m multimodal_continuous_optimization.given.generate_instances_mmco --name all
uv run python -m multimodal_continuous_optimization.given.generate_instances_mmco --name hard --seed 42
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name` | `all` | `toy`, `hard` or `all` |
| `--seed` | `0` | seed stored in the instance (drives the optimum location) |
| `--out-dir` | `multimodal_continuous_optimization/instances` | output directory |

The committed `toy.json` and `hard.json` are the **shared terrains** for the
whole class: the default `--seed 0` reproduces the toy optimum location (the
`hard` Schwefel optimum is fixed at its domain minimum), byte-for-byte. If you
want extra terrains for experiments, write them elsewhere (`--out-dir
/tmp/mmco_extra --seed 42`) so you keep the shared files untouched and
comparable.

* **toy** — 2-D **Rastrigin**, budget **2 000** evaluations. Dense, regular
  false positives around one signal; easy to visualise.
* **hard** — 10-D **Schwefel**, budget **100 000** evaluations. *Deceptive*: the
  global optimum hides far from the nearest local optima.

### 7.2 Run the environment demo (random sampling)

```bash
uv run python -m multimodal_continuous_optimization.given.simulator_mmco \
    --instance multimodal_continuous_optimization/instances/toy.json --samples 200
```

### 7.3 Local testing — `run_local.py`

The terminal harness builds the environment, runs a solver against the black-box
callback and prints a report (evaluations used, best value, gap, validity) and
saves the run JSON under `solutions/`.

```bash
# the provided random search (default), on the toy terrain
uv run python multimodal_continuous_optimization/run_local.py

# a specific terrain and seed
uv run python multimodal_continuous_optimization/run_local.py \
    --instance multimodal_continuous_optimization/instances/hard.json --seed 7

# your skeleton, or any .py file that defines a concrete BaseSolver subclass
uv run python multimodal_continuous_optimization/run_local.py --solver student
uv run python multimodal_continuous_optimization/run_local.py --solver my_solver.py
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--instance` | `instances/toy.json` | terrain to solve |
| `--solver` | `random_search` | `random_search`, `student`, or a path to a `.py` file |
| `--seed` | `0` | random seed |
| `--penalise` | off | penalise over-budget calls instead of cutting the run |
| `--out` | `solutions/<instance>_<solver>.json` | where to save the run JSON |

### 7.4 Launch the GUI

```bash
uv run streamlit run multimodal_continuous_optimization/given/app_mmco.py
```

### 7.5 Run your solver (CLI)

```bash
uv run python -m multimodal_continuous_optimization.student_mmco \
    --instance multimodal_continuous_optimization/instances/hard.json \
    --out multimodal_continuous_optimization/solutions/hard_mysolver.json --seed 0
```

---

## 8. Autograder (Codabench backend)

* **`autograder/ingestion.py`** runs the submitted solver against each terrain
  and enforces the two hard limits: a **wall-clock timeout** and a **CPU-time
  timeout** (`--time-limit` / `--cpu-limit`, via `signal.setitimer`) plus the
  **evaluation budget** (enforced by the environment). A run that times out,
  exceeds the budget or crashes is recorded as **invalid**.
* **`autograder/score.py`** computes, for every terrain, the **normalised
  distance** between the student's best coordinates and the **hidden optimum**
  (`||best_x - optimum|| / (sqrt(n)·(upper-lower))`, lower is better) and
  charges a **severe penalty** (`1e9`) for any invalid prediction. The score is
  the mean over terrains.

```bash
uv run python -m multimodal_continuous_optimization.autograder.ingestion \
    multimodal_continuous_optimization /tmp/mmco_out \
    multimodal_continuous_optimization/random_search_mmco.py --time-limit 60

uv run python -m multimodal_continuous_optimization.autograder.score \
    /tmp/mmco_out /tmp/mmco_scores
```

On Codabench the programs are invoked positionally as
`python ingestion.py <input> <output> <submission>` and
`python score.py <input> <output>`; ingestion writes `predictions.json` and
scoring reads it (JSON, or legacy `predictions.txt`) and writes `scores.json`.

### Uploading this assignment to Codabench

The repository includes a Codabench v2 bundle builder. Build this benchmark and
upload the zip once:

```bash
uv run python codabench/build_bundles.py --only multimodal_continuous_optimization
```

Upload `dist/codabench/multimodal_continuous_optimization_bundle.zip` via
**Benchmarks -> Management -> Upload**. Students then download the starting kit,
implement their solver, zip the `.py` file(s) and upload the zip under
**My Submissions**. Their results appear on the **Results** leaderboard
(`score`, `toy`, `hard`) plus a detailed results page. See
[`../codabench/README.md`](../codabench/README.md) for the full guide.

---

## 9. Instance schema (JSON)

```json
{
  "name": "toy",
  "function": "rastrigin",
  "dimension": 2,
  "bounds": [-5.12, 5.12],
  "optimum": [0.982, -1.65],
  "max_evaluations": 2000,
  "tolerance": 1e-4,
  "seed": 0
}
```

---

## 10. Deliverables

1. `student_mmco.py` implementing **one population-based metaheuristic** that
   finds the optimum **within the budget**, using only `self.query(...)`.
2. Results for `toy` and `hard`: best value, gap to the optimum, evaluations
   used and the convergence curve (built-in or from your `figures(data)`).
3. A short discussion of how the method balances exploration and exploitation
   under a fixed evaluation budget.

> **Suite rule:** every problem folder ships with a README like this one,
> focused on the GUI, changing the solver, and implementing your own graphics.
