# Dynamic Drone Routing Problem (DDRP)

> **MetaLab Suite · Problem #2 · SimPy simulation assignment**
> Dispatch a drone fleet against orders that arrive during the day.

This folder is the **DDRP assignment**. Background theory (objective, capacity
and battery constraints, the rolling-horizon idea) is in
[`../docs/dynamic_drone_routing.pdf`](../docs/dynamic_drone_routing.pdf);
**this README is the hands-on guide** to the GUI, your policy, your own
graphics, the simulator and the autograder.

> **The root of this folder contains only what you need:** your skeleton, the
> random-search example, the data and this README. Everything provided is under
> `given/`, and the autograder under `autograder/`. The random search is the
> *only* algorithm given — every other policy is yours to design.

---

## 1. The problem in one paragraph

A single **depot** operates a fleet of drones over a **480-minute workday**.
Orders appear at customer locations; each has a weight and a **release time**.
Orders with `release_time = 0` are **static** (known at the start of the day);
the rest are **dynamic** and become known *during* the day. Drones fly **line of
sight** at constant speed, spend a fixed service time at each stop, and must
**return to the depot to swap batteries instantly**. Every flight is limited by
the drone's **payload capacity `Q`** and its **battery range** (a maximum flight
distance). You must decide, again and again, **which drone serves which orders
and in what order**, minimising `Distance + 1000 x Unserved + 10 x Swaps`.

---

## 2. Quick start — open the GUI

From the **repository root**:

```bash
uv run streamlit run dynamic_drone_routing/given/app_ddrp.py
```

or from **inside this folder**:

```bash
uv run streamlit run given/app_ddrp.py
```

Streamlit prints a local URL (default <http://localhost:8501>); open it in your
browser. The shared benchmark workdays (`instances/toy.json`, `instances/hard.json`,
generated with the fixed default seed 0) are committed in the repository, so
every student works on the same data. If the folder is ever empty, the GUI
regenerates them with seed 0 automatically.

### 2.1 The sidebar — what to run

1. **JSON instance** — pick `toy.json` or `hard.json`.
2. **Python solver script** — `random_search_ddrp.py`, `student_ddrp.py`, any
   new `.py` file you create in this folder, or type a custom path.
3. **Seed** and **Time limit (s)** — reproducibility seed and a hard wall/CPU
   budget for the solver subprocess.
4. **Run simulation** — runs the policy inside the SimPy engine, saves the
   result and refreshes the view.
5. **View controls** (shown after a run):
   * **Map size** — Small / Medium / Large;
   * **Mode** — **Step-by-step** or **Bulk (final)**;
   * in step-by-step mode: **First / Prev / Next / Last**, a **Step (by event)**
     slider, and **Play** with a chosen **Play speed (s/frame)**;
   * **Show full paths** / **Also show full paths**.

### 2.2 The visualiser

After a run you get:

* **metric cards**: served/total orders, distance, swaps, validity, makespan;
* the **map**: depot, orders (static, dynamic, delivered, not yet revealed),
  drone paths up to the current time, oriented drone icons with a **battery
  ring** and label, and the depot icon. **Dynamic orders light up as they
  appear** over the timeline (grey -> orange) and turn green once delivered;
* **status at the current time**: revealed, delivered, pending, clock;
* the **event feed** (last 12 events up to `t`);
* **Your graphics** (collapsed by default when empty): the numeric series you
  recorded with `self.trace(...)` and every figure returned by your
  `figures(data)` hook — see §4;
* **Run JSON (without trajectories)**: the result dictionary without the big
  arrays.

The map draws **vector icons** by default (quadcopters, a warehouse depot,
parcels). You can drop real PNGs named `drone.png`, `depot.png` and
`package.png` into [`given/assets/`](given/assets/README.md) to use artwork
instead.

### 2.3 Where your results are saved

| Output | File |
| --- | --- |
| Full run JSON (report, orders, trajectories, events, `traces`, runtime) | `solutions/<instance>_<solver>.json` |
| Every displayed figure as PNG (map view, traces, custom figures) | `solutions/figures/<instance>_<solver>_<name>.png` |

Both folders are git-ignored. A toast after each run shows the JSON path.

---

## 3. Folder structure

```
dynamic_drone_routing/
├── README.md                     # this guide
├── student_ddrp.py               # YOUR skeleton (BaseSolver + MySolver + figures template)
├── random_search_ddrp.py         # the ONLY algorithm given (random search, uses self.trace)
├── instances/                    # shared toy.json, hard.json (seed 0, committed)
├── solutions/                    # your run JSON + figures/ (git-ignored)
├── given/                        # provided tools — read, do not edit
│   ├── simulator_ddrp.py         #   SimPy engine
│   ├── generate_instances_ddrp.py#   builds the toy/hard workdays
│   ├── assets/README.md          #   optional PNG icons (drone/depot/package)
│   └── app_ddrp.py               #   Streamlit visualiser (thin plotting layer)
└── autograder/
    ├── ingestion.py              # per-event CPU timeout + validation
    └── score.py                  # scoring
```

All commands below are run **from the repository root**, after `uv sync`.

---

## 4. Changing the solver

Open `student_ddrp.py`. It contains
the abstract interface and an empty `MySolver`:

```python
class BaseSolver(Tracer, ABC):
    def __init__(self, instance, seed=0): ...
    @abstractmethod
    def reoptimize(self, state: ReoptState) -> dict[int, list[int]]: ...

class MySolver(BaseSolver):        # <- implement this
    def reoptimize(self, state):
        raise NotImplementedError
```

Implement `reoptimize(state)` by returning `{drone_id: [order_id, ...]}` for the
currently **idle** drones (`state.idle_drones`), choosing from
`state.pending_orders`. `state.now` is the current clock time and
`state.instance` gives access to the depot, fleet and orders.

Design questions:

* how do you choose which orders to serve for each idle drone (nearest
  neighbour, insertion, clustering, look-ahead)?
* how do you decide the order **within** a route?
* how do you react when a dynamic order arrives mid-route?

Remember the hard constraints: total payload <= `state.instance.fleet.capacity`
and the whole round trip (depot -> stops -> depot) <=
`state.instance.fleet.max_range`. The simulator records any violation
(`battery`, `payload`, `range`) and the autograder rejects it.

Run your policy from the GUI, or from the terminal:

```bash
uv run python -m dynamic_drone_routing.student_ddrp \
    --instance dynamic_drone_routing/instances/toy.json \
    --out dynamic_drone_routing/solutions/toy_mysolver.json
```

Until you implement it, the command prints a friendly reminder.

### Writing a brand-new policy file

Create `my_policy.py` in this folder. Subclass `BaseSolver` and end the file
with:

```python
from dynamic_drone_routing.student_ddrp import BaseSolver, run_cli

class MyPolicy(BaseSolver):
    name = "my_policy"

    def reoptimize(self, state):
        ...

if __name__ == "__main__":
    run_cli(MyPolicy)
```

Any `.py` file in this folder automatically appears in the sidebar's solver
list. Keep executable code under `if __name__ == "__main__":` (the GUI imports
your file to render your custom figures).

To use your policy directly in a script:

```python
from dynamic_drone_routing.given.simulator_ddrp import Instance, SimulationEnvironment
from dynamic_drone_routing.student_ddrp import MySolver

instance = Instance.load("dynamic_drone_routing/instances/toy.json")
sim = SimulationEnvironment(instance, reoptimize=MySolver(instance).reoptimize)
report = sim.run()
print(report["objective"], report["valid"])
```

### The only algorithm given: random search

```bash
uv run python -m dynamic_drone_routing.random_search_ddrp \
    --instance dynamic_drone_routing/instances/toy.json \
    --out dynamic_drone_routing/solutions/toy_random.json
```

`RandomSearchPolicy` shuffles orders and idle drones and greedily appends each
order to the first drone whose round trip fits the battery range and capacity.
Read it to learn how to subclass `BaseSolver` and respect the constraints; then
beat it.

---

## 5. Recording data and drawing your own graphics

### 5.1 Record per-step data with `self.trace(...)`

Every solver inherits from `metalab.trace.Tracer`. The engine calls
`reoptimize(state)` at `t = 0` and at every dynamic order arrival; call
`self.trace(...)` there with any keyword names you want:

```python
def reoptimize(self, state):
    ...
    self.trace(
        now=float(state.now),
        pending=len(state.pending_orders),
        idle=len(state.idle_drones),
        routed=sum(len(route) for route in dispatched.values()),
    )
    return dispatched
```

Values can be numbers, lists, `(x, y)` pairs or NumPy arrays/scalars; they are
converted to JSON-friendly values and stored under `data["traces"]` in the run
JSON. Every **numeric** series (or series of `(x, y)` pairs) is plotted
automatically: one small figure per series inside **Your graphics**, and saved
as PNG under `solutions/figures/`.

### 5.2 Draw custom figures with `figures(data)`

Define a function named `figures(data)` in your solver file (there is a
template already in `student_ddrp.py`). The GUI calls it after each run with
the result dictionary, shows the returned figures under **Your graphics** and
saves them as PNGs:

```python
from metalab import plots

def figures(data):
    traces = data.get("traces") or {}
    if "pending" not in traces:
        return []
    return [
        ("pending orders over the day", plots.convergence_figure(
            traces["pending"], xlabel="re-optimisation", ylabel="pending orders")),
        ("routed per re-optimisation", plots.bar_figure(
            list(range(len(traces["routed"]))), traces["routed"],
            title="Orders dispatched", ylabel="orders")),
    ]
```

`data` is the same dictionary that is saved to
`solutions/<instance>_<solver>.json`:

| Key | Contents |
| --- | --- |
| `solver` | policy `name` |
| `instance` | workday name |
| `depot` | depot coordinates |
| `fleet` | `n_drones`, `capacity`, `max_range`, `speed`, `service_time` |
| `orders` | list of orders (id, x, y, weight, release_time, static) |
| `trajectories` | `{drone_id: [[t, x, y], ...]}` waypoint histories |
| `events` | simulation event feed (`pause`, `resume`, dispatch, ...) |
| `report` | served/unserved, distance, swaps, makespan, validity, violations |
| `traces` | everything you recorded with `self.trace(...)` |
| `runtime_s` | wall time of the simulation run |

`metalab.plots` provides `convergence_figure(series, ...)`,
`bar_figure(labels, first, second, ...)`, `trace_figures(traces)` and
`save_figure(fig, path)`. You can also build any matplotlib figure yourself.

### 5.3 Saving locally at the end

The run JSON (with your `traces`) is written by `run_cli` to `--out`, and the
GUI saves a copy automatically to `solutions/<instance>_<solver>.json`. Every
PNG rendered in the GUI (the map view, auto trace plots and `figures(data)`
outputs) goes to `solutions/figures/`. Both locations are git-ignored and ready
to reference in your report.

### 5.4 Editing the built-in visualiser (optional)

The problem-specific drawing lives in `given/app_ddrp.py`: `figure_run(data, t,
show_full_paths, workday)` renders the map at time `t`, and `data_aspect`,
`position_at`, `battery_series`, `_draw_drone`, `_draw_depot` are its helpers.
The app calls `gui.show_and_save_figure(ws, data, fig, "map", aspect=..., ...)`
for the current frame. Edit or extend these functions if you want to change the
built-in view (this only affects your local GUI; grading uses the simulator,
not the app). You do not need to touch `given/` to add your own graphics —
prefer `figures(data)`.

---

## 6. The simulation

The engine is in `given/simulator_ddrp.py` and is built on
[**SimPy**](https://simpy.readthedocs.io/), a process-based discrete-event
simulator. The dispatch policy is **pluggable**: you pass a callable
`reoptimize(state) -> {drone_id: [order_id, ...]}`.

### Entities

| Entity | Role |
| --- | --- |
| `Instance` | depot, `Fleet` specs, the list of `Order`s and the `workday` horizon |
| `Fleet` | `n_drones`, `capacity` (Q), `max_range`, `speed`, `service_time` |
| `Order` | `(x, y)`, `weight`, `release_time`, `static` |
| `Drone` | a SimPy process holding `position`, `payload`, `battery`, a route queue, and a waypoint `history` |
| `SimulationEnvironment` | owns the SimPy environment, the fleet and the metrics |
| `ReoptState` | the snapshot handed to the dispatch policy at every re-optimisation |

### The day, step by step

1. **Start.** All static orders are released and `reoptimize()` is called to
   build the initial plan. Each idle drone is given a route.
2. **Fly.** A `Drone` process flies its route leg by leg: `timeout(distance /
   speed)` -> deliver (`timeout(service_time)`) -> next stop -> return to the
   depot, where the battery is **swapped instantly** (`battery = max_range`).
   Every waypoint is timestamped for the visualiser.
3. **Dynamic arrival.** `_dynamic_order_process` waits until each dynamic
   order's `release_time`; when it fires, the order is released and the engine
   calls `reoptimize()`. Because the policy runs **synchronously inside the
   event**, SimPy time does not advance: the simulation is **paused**, the plan
   is updated, and it **resumes** (logged as `pause`/`resume`).
4. **Dispatch.** The policy returns `{drone_id: [order_id, ...]}`. Only **idle**
   drones receive new routes; in-flight drones finish their current trip first.
   Every dispatched route is checked for payload and range violations.
5. **End.** The simulation runs until the `workday` horizon and returns a report
   (served / unserved, distance, swaps, re-optimisations, makespan, validity).

### Feasibility guarantees

The generator guarantees that each order is **individually** feasible (weight
within `capacity`; a depot -> order -> depot round trip within `max_range`).
Your policy must still respect **both** limits on the **whole route**, since a
drone may carry several parcels at once.

---

## 7. Commands

### 7.1 Generate the workdays

```bash
uv run python -m dynamic_drone_routing.given.generate_instances_ddrp --name all
uv run python -m dynamic_drone_routing.given.generate_instances_ddrp --name hard --seed 42
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name` | `all` | `toy`, `hard` or `all` |
| `--seed` | `0` | seed stored in the instance |
| `--out-dir` | `dynamic_drone_routing/instances` | output directory |

The committed `toy.json` and `hard.json` are the **shared workdays** for the
whole class: the default `--seed 0` reproduces them byte-for-byte (NumPy
`default_rng(0)` is deterministic). If you want extra workdays for experiments,
write them elsewhere (`--out-dir /tmp/ddrp_extra --seed 42`) so you keep the
shared files untouched and comparable.

* **toy** — 3 drones, Q = 3 kg, range = 40, 8 static + 6 dynamic orders.
* **hard** — 6 drones, Q = 2.5 kg, range = 34, clustered demand: 20 static + 25
  dynamic orders.

### 7.2 Run the simulator demo

```bash
uv run python -m dynamic_drone_routing.given.simulator_ddrp \
    --instance dynamic_drone_routing/instances/toy.json
```

(The simulator demo uses the random-search policy; with your own policy, see
§4.)

### 7.3 Launch the GUI

```bash
uv run streamlit run dynamic_drone_routing/given/app_ddrp.py
```

### 7.4 Run your policy (CLI)

```bash
uv run python -m dynamic_drone_routing.student_ddrp \
    --instance dynamic_drone_routing/instances/hard.json \
    --out dynamic_drone_routing/solutions/hard_mysolver.json --seed 0
```

---

## 8. Autograder (Codabench backend)

* **`autograder/ingestion.py`** runs the submitted policy inside the SimPy
  engine with a **strict CPU timeout per dynamic event** (`--per-event-cpu`,
  enforced with `signal.setitimer(ITIMER_PROF)`), plus a total wall budget
  (`--total-wall`). Any timeout, crash or physical violation marks the instance
  **invalid**.
* **`autograder/score.py`** validates battery life relentlessly and scores each
  valid plan as `Distance + 1000 x Unserved + 10 x Swaps`; invalid plans are
  charged a huge penalty. The reported score is the **sum over instances**
  (lower is better).

Local run (from the repository root):

```bash
uv run python -m dynamic_drone_routing.autograder.ingestion \
    dynamic_drone_routing /tmp/ddrp_out dynamic_drone_routing/random_search_ddrp.py \
    --per-event-cpu 2 --total-wall 60

uv run python -m dynamic_drone_routing.autograder.score /tmp/ddrp_out /tmp/ddrp_scores
```

On Codabench the programs are invoked positionally as
`python ingestion.py <input> <output> <submission>` and
`python score.py <input> <output>`.

### Uploading this assignment to Codabench

The repository includes a Codabench v2 bundle builder. Build this benchmark and
upload the zip once:

```bash
uv run python codabench/build_bundles.py --only dynamic_drone_routing
```

Upload `dist/codabench/dynamic_drone_routing_bundle.zip` via
**Benchmarks -> Management -> Upload**. Students then download the starting kit,
implement their policy, zip the `.py` file(s) and upload the zip under
**My Submissions**. Their results appear on the **Results** leaderboard
(`score`, `toy`, `hard`) plus a detailed results page. See
[`../codabench/README.md`](../codabench/README.md) for the full guide.

---

## 9. Deliverables

1. `student_ddrp.py` implementing **one dispatch policy**
   `reoptimize(state) -> {drone_id: [order_id, ...]}`, using the simulator
   without modifying it.
2. A comparison of your policy against the `RandomSearchPolicy` on `toy` and
   `hard` (score, served count, makespan), with your own figures from
   `figures(data)` if you want.
3. A short explanation of how you handle dynamic arrivals (re-optimisation
   frequency, greedy vs. look-ahead, restarts).

> **Suite rule:** every problem folder ships with a README like this one,
> focused on the GUI, changing the solver, and implementing your own graphics.
