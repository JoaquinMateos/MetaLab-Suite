# Codabench integration

Each MetaLab Suite problem can be published as a **Codabench v2 benchmark**.
Students develop their metaheuristic locally in the repository, upload their
solver file as a zip on Codabench, and the results (overall score and
per-instance values) appear automatically on the benchmark leaderboard.

`build_bundles.py` generates one complete, self-contained upload bundle per
problem from the repository contents.

---

## 1. Build the bundles

From the repository root:

```bash
uv run python codabench/build_bundles.py
```

This writes, under `dist/codabench/` (git-ignored):

```
dist/codabench/
├── wind_farm_layout_optimization/
├── wind_farm_layout_optimization_bundle.zip
├── dynamic_drone_routing/
├── dynamic_drone_routing_bundle.zip
├── multimodal_continuous_optimization/
├── multimodal_continuous_optimization_bundle.zip
├── bitnet_local_optimization/
└── bitnet_local_optimization_bundle.zip
```

Upload a `*_bundle.zip` file to Codabench:

1. sign in at <https://www.codabench.org/>;
2. go to **Benchmarks -> Management -> Upload**;
3. select the bundle zip (one benchmark per problem);
4. wait for the bundle to be processed; each benchmark is ready to accept
   submissions.

Options:

```bash
# build only one problem
uv run python codabench/build_bundles.py --only bitnet_local_optimization

# use a custom Docker image (see §5)
uv run python codabench/build_bundles.py --docker-image <user>/metalab-suite:latest

# build somewhere else
uv run python codabench/build_bundles.py --out-dir /tmp/codabench_bundles
```

---

## 2. What a bundle contains

| Path | Purpose |
| --- | --- |
| `competition.yaml` | Codabench v2 definition: pages, task, phase, leaderboard, fact sheet |
| `logo.png`, `pages/*.md`, `pages/terms.md` | Benchmark pages (overview, data, evaluation, terms) |
| `input_data/instances/` | The shared seed-0 `toy.json` and `hard.json` instances |
| `reference_data/reference.json` | Optional scoring overrides (e.g. BitNet thresholds/baselines) |
| `ingestion_program/` | Codabench ingestion entry point + copied `metalab` and problem packages (+ SimPy for DDRP) |
| `scoring_program/` | Codabench scoring entry point + copied `metalab` and problem packages |
| `starting_kit/` | `solver.py` template and `sample_submission.zip` (the provided baseline) |

The bundles are self-contained: Codabench only needs the zip and a compatible
Python Docker image. The shared `metalab` package and the problem package are
copied into both the ingestion and scoring programs.

---

## 3. How students submit

Students upload a **code submission** as a zip file on the benchmark page
(**My Submissions -> upload zip**). Recommended workflow:

1. develop and test the solver locally in `student_<problem>.py` (or a new
   `.py` file that defines a concrete solver class);
2. zip the solver file(s), e.g. `zip submission.zip student_bitnet.py` or
   `zip submission.zip solver.py`;
3. upload the zip on Codabench.

The ingestion program locates the solver file inside the uploaded zip, runs it
against `toy` and `hard` under the problem's timeout and validity constraints,
and writes `predictions.json`. Uploading the complete edited
`student_<problem>.py` works for every problem (the solver finder also accepts a
submission that re-declares its own abstract base class).

For WFLO the solver file is executed as a script with the standard
`--instance/--out/--seed` CLI; for the other problems the ingestion program
imports the file and instantiates the concrete solver class.

An empty submission that implements nothing simply receives the invalid
penalty (`1e9`).

---

## 4. Results and leaderboard

The scoring program writes two files in Codabench's output directory:

* `scores.json` — scalar keys matching the leaderboard columns: `score`, `toy`
  and `hard` (e.g. `{"score": 0.995, "toy": 0.991, "hard": 0.999}`). Codabench
  reads these columns and updates the **Results** leaderboard automatically.
* `detailed_results.html` — a per-instance table shown on the submission's
  detailed results page (enabled by `enable_detailed_results: true`).

The leaderboard shows the submission's **method name** from the submission fact
sheet, the overall `score`, and both per-instance values.

Score interpretation per problem:

| Problem | `score` | Direction | Per-instance values |
| --- | --- | --- | --- |
| WFLO | mean normalised expected power | higher is better (`desc`) | `toy`, `hard` scores in `[0, 1]` |
| DDRP | sum of per-instance costs `Distance + 1000*Unserved + 10*Swaps` | lower is better (`asc`) | `toy`, `hard` costs |
| MMCO | mean normalised distance to the hidden optimum | lower is better (`asc`) | `toy`, `hard` errors |
| BitNet | mean best classification cost (valid runs only) | lower is better (`asc`) | `toy`, `hard` best costs |

Invalid runs receive the problem's penalty (`1e9` for DDRP/MMCO/BitNet; `0` for
infeasible WFLO layouts).

---

## 5. Docker image and dependencies

The generated `competition.yaml` uses the public Codabench Python 3.12 image by
default:

```yaml
docker_image: codalab/codalab-legacy:py312
```

That image already provides `numpy`, `scipy`, `pandas`, `matplotlib` and
`scikit-learn`. The only additional package the MetaLab Suite needs is **SimPy**
(for DDRP); the builder vendors the pure-Python `simpy` package into the DDRP
ingestion program, so no custom image is strictly required.

If you want a pinned environment or extra packages available to student
submissions, build the optional image in [`Dockerfile`](Dockerfile):

```bash
docker build -t <dockerhub-user>/metalab-suite:latest codabench
docker push <dockerhub-user>/metalab-suite:latest

uv run python codabench/build_bundles.py \
    --docker-image <dockerhub-user>/metalab-suite:latest
```

---

## 6. Testing a bundle locally (without uploading first)

Each bundle's ingestion and scoring programs accept the same positional
arguments as the suite's autograders, so you can simulate a Codabench run:

```bash
# 1. build
uv run python codabench/build_bundles.py --only multimodal_continuous_optimization

# 2. simulate ingestion (toy instance only for a quick check)
mkdir -p /tmp/cb/input/instances /tmp/cb/submission /tmp/cb/output
cp multimodal_continuous_optimization/instances/toy.json /tmp/cb/input/instances/
cp multimodal_continuous_optimization/random_search_mmco.py /tmp/cb/submission/solver.py
python dist/codabench/multimodal_continuous_optimization/ingestion_program/ingestion.py \
    /tmp/cb/input /tmp/cb/output /tmp/cb/submission

# 3. simulate scoring
mkdir -p /tmp/cb/score_input/res /tmp/cb/score_input/ref /tmp/cb/score_out
cp /tmp/cb/output/predictions.json /tmp/cb/score_input/res/
cp dist/codabench/multimodal_continuous_optimization/reference_data/reference.json \
   /tmp/cb/score_input/ref/
python dist/codabench/multimodal_continuous_optimization/scoring_program/score.py \
    /tmp/cb/score_input /tmp/cb/score_out
cat /tmp/cb/score_out/scores.json
```

The repository test suite (`uv run pytest`) also runs a simulated Codabench
ingestion + scoring cycle on a generated bundle, and checks the structure of all
four bundles.

---

## 7. Updating a published benchmark

After changing an instance, simulator, autograder or scoring rule in the
repository:

1. rebuild the bundles with `uv run python codabench/build_bundles.py`;
2. either re-upload the updated bundle zip, or update the ingestion/scoring
   programs and data from the Codabench organizer panel (**Resources**).

Remember that each benchmark uses the **committed seed-0 instances**; commit
updated instances to the repository so students, local autograders and
Codabench all evaluate the same data.
