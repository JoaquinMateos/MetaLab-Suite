# Discrete Ternary Neural Network (BitNet) Optimization via Local Search

> **MetaLab Suite · Problem #4 · local-search assignment**
> Train a tiny BitNet b1.58-style network whose weights and biases are strictly
> ternary: `w in {-1, 0, 1}`.

This folder is a **self-contained assignment**. Because the parameters are
strictly discrete (and hidden activations may also be non-differentiable),
standard backpropagation cannot be applied directly: you must design a
**local / trajectory-based metaheuristic** (hill climbing, steepest-ascent hill
climbing, simulated annealing, variable neighborhood search, ...) to find a
ternary weight configuration that minimises classification error on a 2-D toy
dataset within a fixed evaluation budget. **This README is the hands-on guide**
to the GUI, your solver, your own graphics, the environment and the autograder.

> The scarce resource here is **not time** — it is the **evaluation budget**.
> The environment counts every call to the objective and cuts (or penalises) any
> call beyond the limit or with a non-ternary vector.

---

## 1. The problem in one paragraph

A tiny feed-forward MLP is defined by an architecture (e.g. `2 -> 4 -> 1` for
the `toy` instance, `2 -> 6 -> 4 -> 1` for `hard`) with **ternary weights and
biases** in `{-1, 0, 1}` (a weight of `0` is a pruned connection). A candidate
solution is a flat integer vector of length `D` holding the whole network
(`toy`: 17 parameters, `hard`: 51). Given a 2-D binary classification dataset
and an activation/loss configuration, your local-search algorithm must find a
ternary configuration that **minimises the scalar cost** returned by the
black-box evaluator, without exceeding `max_evaluations` calls.

---

## 2. Quick start — open the GUI

From the **repository root**:

```bash
uv run streamlit run bitnet_local_optimization/given/app_bitnet.py
```

or from **inside this folder**:

```bash
uv run streamlit run given/app_bitnet.py
```

Streamlit prints a local URL (default <http://localhost:8501>); open it in your
browser. The shared benchmark instances (`instances/toy.json`, `instances/hard.json`,
generated with the fixed default seed 0) are committed in the repository, so
every student works on the same data. If the folder is ever empty, the GUI
regenerates them with seed 0 automatically.

### 2.1 The sidebar — what to run

1. **JSON instance** — pick `toy.json` (2-D noisy XOR, 17 parameters) or
   `hard.json` (2-D Two Moons, 51 parameters).
2. **Python solver script** — `random_search_bitnet.py`, `student_bitnet.py`,
   any new `.py` file you create in this folder, or type a custom path.
3. **Seed** and **Time limit (s)** — reproducibility seed and a hard wall/CPU
   budget for the solver subprocess.
4. **Run solver** — runs the selected script, saves the result and refreshes
   the view.

### 2.2 The visualiser

After a run you get:

* **metric cards**: evaluations/budget, best cost, accuracy, sparsity, validity;
* the **decision boundary**: decision regions over the 2-D plane with the
  dataset points coloured by class and misclassified points circled in black;
* the **convergence curve**: best cost and accuracy vs evaluations used;
* the **sparse network graph**: active edges coloured by sign (blue = `+1`,
  red = `-1`), pruned `0` weights faded in the background, and bias nodes as
  diamonds;
* **Your graphics** (collapsed by default when empty): the numeric series you
  recorded with `self.trace(...)` and every figure returned by your
  `figures(data)` hook — see §5;
* **Solver output (JSON)**: the result dictionary without the dataset/traces.

### 2.3 Where your results are saved

| Output | File |
| --- | --- |
| Full run JSON (report, weights, `trace`, `traces`, runtime) | `solutions/<instance>_<solver>.json` |
| Every displayed figure as PNG (boundary, network, convergence, traces, custom) | `solutions/figures/<instance>_<solver>_<name>.png` |

Both folders are git-ignored. A toast after each run shows the JSON path.

---

## 3. Folder structure

```
bitnet_local_optimization/
├── README.md                          # this guide
├── __init__.py
├── student_bitnet.py                  # YOUR file: BaseSolver (black box) + MySolver + figures template
├── random_search_bitnet.py            # the ONLY algorithm given (random search, uses self.trace)
├── visualize_bitnet.py                # decision boundary + sparse network + convergence plots (CLI and GUI helpers)
├── run_local.py                       # terminal test harness (optional --plots)
├── instances/                         # shared toy.json, hard.json (seed 0, committed)
├── solutions/                         # your run JSON + figures/ (git-ignored)
├── given/                             # provided — read, do not edit
│   ├── __init__.py
│   ├── simulator_bitnet.py            #   environment engine (budget + ternary validation + forward pass)
│   ├── generate_instances_bitnet.py   #   deterministic datasets and toy/hard builders
│   └── app_bitnet.py                  #   Streamlit GUI (thin plotting layer)
└── autograder/                        # Codabench ingestion.py + score.py
```

All commands below are run **from the repository root**, after `uv sync`.

---

## 4. Changing the solver

Open `student_bitnet.py`. The **only**
way your solver learns anything about the network's quality is the evaluator
callback `evaluate(weights) -> float`: you never see the dataset, labels or the
loss formula inside your search.

```python
class BaseSolver(Tracer, ABC):
    def __init__(self, evaluate, n_params, arch, budget, seed=0): ...
    def propose(self): ...              # a random ternary vector in {-1, 0, 1}^D
    def propose_population(self, size): ...
    def query(self, weights): ...       # evaluate + count one budget unit
    @abstractmethod
    def solve(self): ...

class MySolver(BaseSolver):             # <- implement this
    def solve(self):
        raise NotImplementedError
```

Every `self.query(weights)` consumes one evaluation; once
`self.queries == self.budget` the environment refuses further calls (and the run
is invalid), so budget your evaluations carefully. `self.query` also updates the
incumbent `self.best_weights` and `self.best_value`. Useful attributes:
`self.queries`, `self.remaining`, `self.rng`, `self.n_params`, `self.arch`.

### 4.1 Flattened weight-vector layout

A candidate `weights` is a 1-D integer vector of length `D = n_params(arch)` with
every entry in `{-1, 0, 1}`. Layers are stored from input to output. For each
layer with `fan_in` inputs and `fan_out` outputs:

* the weight matrix `W` has shape `(fan_in, fan_out)` and is stored **row-major**
  (input neuron first): index `layer_start + i * fan_out + j` is the weight from
  input `i` to output neuron `j`;
* the bias vector `b` has shape `(fan_out,)` and is stored right after `W`:
  index `layer_start + fan_in * fan_out + j`;
* layers are concatenated in order.

For `arch = [2, 4, 1]` (`D = 17`):

| Slice | Contents |
| --- | --- |
| `0..7` | layer 0 weights (`W0` shape `2 x 4`, row-major) |
| `8..11` | layer 0 biases (`b0` length 4) |
| `12..15` | layer 1 weights (`W1` shape `4 x 1`) |
| `16` | layer 1 bias (`b1` length 1) |

Use the provided helpers (exported from `student_bitnet.py` and
`given/simulator_bitnet.py`) so you never guess indices:

| Helper | Returns |
| --- | --- |
| `parameter_layout(arch)` | per layer: `weight_slice`, `bias_slice`, `weight_shape`, and `neurons[j]` = flat indices of incoming weights + bias for output neuron `j` |
| `neuron_indices(arch)` | `per layer -> per neuron -> list of flat indices` |
| `unpack_weights(vec, arch)` | `[(W_0, b_0), ..., (W_out, b_out)]` |
| `pack_weights(layers, arch)` | inverse: rebuild the flat ternary vector |

This makes structural neighborhoods easy to implement, for example: flip a
single weight `-1 <-> 0 <-> 1`; flip/reset all parameters of a neuron
(`parameter_layout(arch)[layer]["neurons"][j]`); swap two hidden neurons of the
same layer; or perturb a whole layer.

### 4.2 Implement a local-search metaheuristic

Design questions:

* **Initial solution** — random ternary vector (`self.propose()`), all zeros or
  a sparse start?
* **Neighborhood** — single-weight flips, neuron flips/resets, neuron swaps,
  layer perturbations?
* **Strategy** — hill climbing, steepest-ascent hill climbing, simulated
  annealing, tabu search, or variable neighborhood search (VNS)?
* **Budget** — stop when `self.remaining == 0`; never call past `self.budget`.

Implement `solve` to return `self.best_weights` (the best vector found).

Run your solver from the GUI, or from the terminal with `run_local.py`:

```bash
uv run python bitnet_local_optimization/run_local.py --solver student
uv run python bitnet_local_optimization/run_local.py --solver student --plots
```

or directly through the shared CLI contract:

```bash
uv run python -m bitnet_local_optimization.student_bitnet \
    --instance bitnet_local_optimization/instances/toy.json \
    --out bitnet_local_optimization/solutions/toy_mysolver.json --seed 0
```

Until you implement `solve`, the skeleton prints a friendly reminder.

### 4.3 Writing a brand-new solver file

Create `my_solver.py` in this folder. Subclass `BaseSolver` and end the file
with:

```python
from bitnet_local_optimization.student_bitnet import BaseSolver, run_cli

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

### 4.4 The only algorithm given: random search

`random_search_bitnet.py` provides `RandomSearchSolver(BaseSolver)` — the
**only** algorithm you are given. It samples uniformly random ternary vectors
from `{-1, 0, 1}^D` and keeps the best one until the budget is spent: no memory,
no neighborhood, no learning. Improving on it is your task.

```bash
uv run python bitnet_local_optimization/run_local.py --solver random_search
uv run python bitnet_local_optimization/run_local.py --solver random_search \
    --instance bitnet_local_optimization/instances/hard.json
```

---

## 5. Recording data and drawing your own graphics

### 5.1 Record per-step data with `self.trace(...)`

Every solver inherits from `metalab.trace.Tracer`. Inside your algorithm, call
`self.trace(...)` with any keyword names you want:

```python
def solve(self):
    ...
    while self.remaining > 0:
        ...
        cost = self.query(candidate)
        self.trace(best=self.best_value, current=cost,
                   temperature=temperature, queries=self.queries)
    return self.best_weights
```

Values can be numbers, lists, `(x, y)` pairs or NumPy arrays/scalars; they are
converted to JSON-friendly values and stored under `data["traces"]` in the run
JSON. Every **numeric** series (or series of `(x, y)` pairs) is plotted
automatically: one small figure per series inside **Your graphics**, and saved
as PNG under `solutions/figures/`.

### 5.2 Draw custom figures with `figures(data)`

Define a function named `figures(data)` in your solver file (there is a
template already in `student_bitnet.py`). The GUI calls it after each run with
the result dictionary, shows the returned figures under **Your graphics** and
saves them as PNGs:

```python
from metalab import plots

def figures(data):
    traces = data.get("traces") or {}
    figures = []
    if "temperature" in traces:
        figures.append(("temperature", plots.convergence_figure(
            traces["temperature"], ylabel="T", color="#f59e0b")))
    if "current" in traces:
        figures.append(("candidate costs", plots.convergence_figure(
            traces["current"], ylabel="cost", color="#2563eb")))
    return figures   # or a single Figure, a list of Figures, or {name: Figure}
```

`data` is the same dictionary that is saved to
`solutions/<instance>_<solver>.json`:

| Key | Contents |
| --- | --- |
| `solver`, `solver_class`, `seed` | solver name, class and seed |
| `instance` | `name`, `dataset`, `arch`, `activation`, `loss`, `points`, `labels`, `max_evaluations`, `lambda_sparse`, `seed` |
| `report` | evaluations, budget, best cost/loss/accuracy/sparsity, `best_weights`, validity (see §6) |
| `trace` | built-in downsampled `[[evaluations, best_cost, best_accuracy], ...]` from the environment |
| `traces` | everything you recorded with `self.trace(...)` |
| `solver_history` | your solver's `history` list of `(queries, best_cost)` |
| `error` | error message if the solver stopped abnormally |
| `runtime_s` | wall time of the solver |

`metalab.plots` provides `convergence_figure(series, ...)`,
`bar_figure(labels, first, second, ...)`, `trace_figures(traces)` and
`save_figure(fig, path)`. You can also build any matplotlib figure yourself.

### 5.3 Built-in visualizer — `visualize_bitnet.py`

The problem ships a standalone visualizer and a set of figure builders used by
the GUI:

```bash
uv run python bitnet_local_optimization/visualize_bitnet.py \
    --instance bitnet_local_optimization/instances/toy.json \
    --solution bitnet_local_optimization/solutions/toy_random_search.json

# optional: side-by-side comparison with a second solution
uv run python bitnet_local_optimization/visualize_bitnet.py \
    --instance bitnet_local_optimization/instances/hard.json \
    --solution bitnet_local_optimization/solutions/hard_hill.json \
    --compare bitnet_local_optimization/solutions/hard_sa.json
```

It writes (by default under `solutions/figures/`):

* `<name>_decision_boundary.png` — decision regions + dataset + errors;
* `<name>_network.png` — sparse ternary network encoded in the weights;
* `<name>_convergence.png` — best cost and accuracy vs evaluations;
* `<name>_comparison.png` — with `--compare`, side-by-side boundaries.

The same functions (`decision_boundary_figure`, `network_figure`,
`convergence_figure`, `comparison_figure`, `save_visualizations`) can be
imported in your own scripts; `run_local.py --plots` saves them for the run it
just executed. The GUI's built-in figures live in `given/app_bitnet.py` and call
`gui.show_and_save_figure(ws, data, fig, "name")`.

### 5.4 Saving locally at the end

The run JSON (with your `traces`) is written by `run_cli` to `--out`, and both
`run_local.py` and the GUI save a copy under
`solutions/<instance>_<solver>.json`. Every PNG rendered in the GUI or with
`visualize_bitnet.py` goes to `solutions/figures/`. Both locations are
git-ignored and ready to reference in your report.

---

## 6. The environment

`BitNetEnvironment` is the referee. It wraps the dataset, validates ternary
vectors, computes the forward pass and loss, and enforces the evaluation budget.

```python
from bitnet_local_optimization.given.simulator_bitnet import (
    BitNetEnvironment, Instance, InvalidWeightVector, EvaluationBudgetExceeded,
)

instance = Instance.load("bitnet_local_optimization/instances/toy.json")
env = BitNetEnvironment(instance)                 # strict budget by default
weights = env.random_solution()                   # random ternary vector
cost = env.evaluate(weights)                      # counts one evaluation
report = env.report()
```

| Call | Returns / effect |
| --- | --- |
| `env.evaluate(weights)` | scalar cost to minimise; **counts one evaluation** |
| `env.evaluate_many(list_of_weights)` | costs of a list (`len` calls) |
| `env.remaining` | evaluations left in the budget |
| `env.random_solution(rng=None)` | a uniform random ternary vector |
| `env.report()` | evaluations used, budget, best cost/loss/accuracy/sparsity, `best_weights`, validity, ... |
| `env.export()` | `instance` + `report` + downsampled convergence `trace` |

### Forward pass and metrics

* **Hidden activation** — `activation` is configurable per instance:
  `tanh`, `relu`, `sign` (`+1` if pre-activation >= 0 else `-1`) or `step`
  (`0`/`1`). `sign`/`step` give strict non-differentiable, plateaued landscapes;
  `tanh`/`relu` give smoother slopes.
* **Output** — the last layer produces one raw logit; the predicted class is
  `logit >= 0` (equivalently `sigmoid(logit) >= 0.5`).
* **Loss** — `bce` (binary cross-entropy on the sigmoid, default), `mse`
  (mean squared error on the sigmoid vs 0/1 labels), or `zero_one`
  (classification error `1 - accuracy`, flat plateaus).
* **Sparsity** — fraction of parameters equal to `0`.
* **Cost** — `loss + lambda_sparse * (1 - sparsity)`, with `lambda_sparse = 0`
  by default (a tiny value like `1e-3` rewards cleaner networks).
* **Secondary metrics** — `accuracy in [0, 1]`, `error = 1 - accuracy`,
  `sparsity`; stored in `report()` and in the run JSON.

### Budget and invalid vectors

* Every call to `env.evaluate` counts as one evaluation, even repeated or
  invalid vectors. Invalid vectors are those not of length `D` or containing a
  value outside `{-1, 0, 1}`.
* `strict_budget=True` (default): over-budget calls raise
  `EvaluationBudgetExceeded`; invalid vectors raise `InvalidWeightVector` (after
  counting the call).
* `strict_budget=False` (`run_local.py --penalise`): both return `penalty`
  (default `1e12`) instead of raising.
* Either way the run is flagged: `budget_exceeded` or `invalid_calls > 0` and
  `valid = False`, so the autograder invalidates it.
* The environment tracks the best-so-far history in `trace` as
  `[[evaluations, best_cost, best_accuracy], ...]` for convergence curves.

### Available datasets

The generator provides deterministic 2-D datasets (sampled with
`numpy.random.default_rng(seed)`): `make_xor` (used by `toy`, noisy quadrant
XOR), `make_two_moons` (used by `hard`, noisy interleaving half-circles),
`make_circles` (concentric circles), and the registry `DATASETS`. Builder
options allow overriding `--activation`, `--loss` and `--lambda-sparse` for
extra experiments.

---

## 7. Commands

### 7.1 Generate the instances

```bash
uv run python -m bitnet_local_optimization.given.generate_instances_bitnet --name all
uv run python -m bitnet_local_optimization.given.generate_instances_bitnet \
    --name hard --seed 42 --out-dir /tmp/bitnet_extra
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name` | `all` | `toy`, `hard` or `all` |
| `--seed` | `0` | dataset seed |
| `--out-dir` | `bitnet_local_optimization/instances` | output directory |
| `--activation` | per instance (`tanh`) | override with `tanh`, `relu`, `sign`, `step` |
| `--loss` | per instance (`bce`) | override with `bce`, `mse`, `zero_one` |
| `--lambda-sparse` | `0.0` | optional sparsity penalty |

The committed `toy.json` and `hard.json` are the **shared instances** for the
whole class: the default `--seed 0` reproduces them exactly. Write extra
instances elsewhere (`--out-dir /tmp/bitnet_extra`) to keep the shared files
untouched and comparable.

### 7.2 Run the environment demo (random ternary sampling)

```bash
uv run python -m bitnet_local_optimization.given.simulator_bitnet \
    --instance bitnet_local_optimization/instances/toy.json --samples 200
```

### 7.3 Local testing — `run_local.py`

```bash
# the provided random search (default), on the toy instance
uv run python bitnet_local_optimization/run_local.py

# a specific instance, the student skeleton, a custom file, and plots
uv run python bitnet_local_optimization/run_local.py \
    --instance bitnet_local_optimization/instances/hard.json --seed 7
uv run python bitnet_local_optimization/run_local.py --solver student --plots
uv run python bitnet_local_optimization/run_local.py --solver my_solver.py
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--instance` | `instances/toy.json` | instance to solve |
| `--solver` | `random_search` | `random_search`, `student`, or a path to a `.py` file |
| `--seed` | `0` | random seed |
| `--penalise` | off | penalise over-budget / invalid calls instead of cutting the run |
| `--out` | `solutions/<instance>_<solver>.json` | where to save the run JSON |
| `--plots` | off | also save decision-boundary, network and convergence PNGs |

### 7.4 Launch the GUI

```bash
uv run streamlit run bitnet_local_optimization/given/app_bitnet.py
```

### 7.5 Run your solver (CLI)

```bash
uv run python -m bitnet_local_optimization.student_bitnet \
    --instance bitnet_local_optimization/instances/hard.json \
    --out bitnet_local_optimization/solutions/hard_mysolver.json --seed 0
```

---

## 8. Autograder (Codabench backend)

* **`autograder/ingestion.py`** runs the submitted solver against each instance
  under a **wall-clock timeout** and a **CPU-time timeout**
  (`--time-limit` / `--cpu-limit`, via `signal.setitimer`), enforces the
  evaluation budget and the **ternary constraint** (`w in {-1, 0, 1}^D`), and
  — by default — runs the solver **twice with the same seed** to verify
  **deterministic execution**. Use `--skip-determinism-check` to disable the
  second run. Any timeout, crash, invalid vector, over-budget call or
  non-determinism marks the instance **invalid**.
* **`autograder/score.py`** checks each prediction and scores valid runs by
  their **best cost** (lower is better), with a **severe penalty** (`1e9`) if
  any check fails:
  1. valid ternary `best_weights` of length `D`, budget respected, no invalid
     calls, deterministic;
  2. **minimum accuracy**: `toy >= 0.85`, `hard >= 0.85`;
  3. **improvement over the random-search baseline** on the shared seed-0
     instances (`toy`: cost `< 0.5790764569`, `hard`: cost `< 0.3308820718`).

  The reported score is the **mean best cost** over instances (lower is
  better). Optional reference data can override `min_accuracy` / `baseline_cost`.

Local run (from the repository root):

```bash
uv run python -m bitnet_local_optimization.autograder.ingestion \
    bitnet_local_optimization /tmp/bitnet_out \
    bitnet_local_optimization/random_search_bitnet.py --time-limit 60

uv run python -m bitnet_local_optimization.autograder.score \
    /tmp/bitnet_out /tmp/bitnet_scores
```

The provided random search is expected to fail the autograder checks (it
matches the baseline and misses the toy accuracy threshold), so you can see the
checks trigger before you implement your own local search.

On Codabench the programs are invoked positionally as
`python ingestion.py <input> <output> <submission>` and
`python score.py <input> <output>`; ingestion writes `predictions.json` and
scoring reads it (JSON, or legacy `predictions.txt`) and writes `scores.json`.

### Uploading this assignment to Codabench

The repository includes a Codabench v2 bundle builder. Build this benchmark and
upload the zip once:

```bash
uv run python codabench/build_bundles.py --only bitnet_local_optimization
```

Upload `dist/codabench/bitnet_local_optimization_bundle.zip` via
**Benchmarks -> Management -> Upload**. Students then download the starting kit,
implement their local-search solver, zip the `.py` file(s) and upload the zip
under **My Submissions**. Their results appear on the **Results** leaderboard
(`score`, `toy`, `hard`) plus a detailed results page. The provided random
search baseline triggers the validation checks (threshold/baseline) and serves
as a starting point. See [`../codabench/README.md`](../codabench/README.md) for
the full guide.

---

## 9. Instance schema (JSON)

```json
{
  "name": "toy",
  "dataset": "xor",
  "arch": [2, 4, 1],
  "activation": "tanh",
  "loss": "bce",
  "max_evaluations": 2000,
  "lambda_sparse": 0.0,
  "seed": 0,
  "points": [[-0.42, 0.71], [0.15, -0.93]],
  "labels": [0, 1]
}
```

(`points` and `labels` contain the full deterministic dataset; the snippet is
abbreviated.)

---

## 10. Deliverables

1. `student_bitnet.py` implementing **one local / trajectory-based
   metaheuristic** as a `BaseSolver` subclass, using only the black-box
   `self.query(weights)` evaluator and respecting the evaluation budget.
2. A comparison of at least **hill climbing, steepest-ascent hill climbing,
   simulated annealing and variable neighborhood search (VNS)** on the shared
   `toy` and `hard` instances, with a **neighborhood analysis** (single-flip vs
   neuron flip/reset vs neuron swap vs layer perturbation).
3. Results for `toy` and `hard`: best cost, classification accuracy, sparsity,
   evaluations used, saved run JSON, and convergence/decision-boundary/network
   figures (built-in or from `figures(data)` / `visualize_bitnet.py`).
4. A short discussion of how the neighborhood design and acceptance strategy
   deal with the flat, non-differentiable ternary search landscape and the
   fixed evaluation budget.

> **Suite rule:** every problem folder ships with a README like this one,
> focused on the GUI, changing the solver, and implementing your own graphics.
