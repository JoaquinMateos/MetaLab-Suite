"""Smoke tests for the MetaLab Suite problems.

Lightweight checks that instances generate, the random-search examples run, the
skeletons raise ``NotImplementedError`` until implemented, and the autograder
scoring behaves. They catch obvious breakage, not subtle algorithmic errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import wind_farm_layout_optimization
from bitnet_local_optimization import run_local as bitnet_run_local
from bitnet_local_optimization.autograder import ingestion as bitnet_ingestion
from bitnet_local_optimization.autograder.ingestion import run_solver as run_bitnet_solver
from bitnet_local_optimization.autograder.score import (
    SEVERE_PENALTY as BITNET_PENALTY,
)
from bitnet_local_optimization.autograder.score import (
    compute_scores as compute_bitnet_scores,
)
from bitnet_local_optimization.given.generate_instances_bitnet import (
    build as build_bitnet,
)
from bitnet_local_optimization.given.generate_instances_bitnet import (
    validate as validate_bitnet,
)
from bitnet_local_optimization.given.simulator_bitnet import (
    BitNetEnvironment,
    InvalidWeightVector,
    forward_logits,
    neuron_indices,
    pack_weights,
    parameter_layout,
    score_weights,
    unpack_weights,
)
from bitnet_local_optimization.given.simulator_bitnet import (
    EvaluationBudgetExceeded as BitNetBudgetExceeded,
)
from bitnet_local_optimization.given.simulator_bitnet import (
    Instance as BitNetInstance,
)
from bitnet_local_optimization.given.simulator_bitnet import (
    n_params as bitnet_n_params,
)
from bitnet_local_optimization.random_search_bitnet import (
    RandomSearchSolver as BitNetRandomSearchSolver,
)
from bitnet_local_optimization.student_bitnet import (
    BaseSolver as BitNetBaseSolver,
)
from bitnet_local_optimization.student_bitnet import (
    BudgetExhausted as BitNetBudgetExhausted,
)
from bitnet_local_optimization.student_bitnet import (
    MySolver as BitNetMySolver,
)
from bitnet_local_optimization.visualize_bitnet import (
    extract_weights,
    save_visualizations,
)
from dynamic_drone_routing import student_ddrp
from dynamic_drone_routing.autograder.ingestion import (
    EventTimeout,
    make_timed_policy,
    run_instance,
)
from dynamic_drone_routing.autograder.score import compute_scores as compute_ddrp_scores
from dynamic_drone_routing.given.generate_instances_ddrp import assert_feasible
from dynamic_drone_routing.given.generate_instances_ddrp import build as build_ddrp
from dynamic_drone_routing.given.simulator_ddrp import (
    Instance as DDRPInstance,
)
from dynamic_drone_routing.given.simulator_ddrp import (
    ReoptState,
    SimulationEnvironment,
)
from dynamic_drone_routing.random_search_ddrp import RandomSearchPolicy
from metalab import gui as gui_lib
from metalab import plots as plots_lib
from metalab import scoring as scoring_lib
from metalab.trace import Tracer
from metalab.workspace import ProblemWorkspace, run_solver_script
from multimodal_continuous_optimization import run_local
from multimodal_continuous_optimization.autograder.ingestion import run_solver
from multimodal_continuous_optimization.autograder.score import (
    SEVERE_PENALTY,
    normalized_error,
)
from multimodal_continuous_optimization.autograder.score import (
    compute_scores as compute_mmco_scores,
)
from multimodal_continuous_optimization.given.generate_instances_mmco import build as build_mmco
from multimodal_continuous_optimization.given.generate_instances_mmco import (
    validate as validate_mmco,
)
from multimodal_continuous_optimization.given.simulator_mmco import (
    EvaluationBudgetExceeded,
    SignalEnvironment,
)
from multimodal_continuous_optimization.given.simulator_mmco import (
    Instance as MMCOInstance,
)
from multimodal_continuous_optimization.random_search_mmco import (
    RandomSearchSolver as MMCORandomSearchSolver,
)
from multimodal_continuous_optimization.student_mmco import (
    BaseSolver,
    BudgetExhausted,
    MySolver,
)
from wind_farm_layout_optimization import student_wflo
from wind_farm_layout_optimization.autograder.score import compute_scores
from wind_farm_layout_optimization.given.generate_instances_wflo import build as build_wflo
from wind_farm_layout_optimization.given.simulator_wflo import (
    WindFarmEnvironment,
    WindFarmInstance,
)
from wind_farm_layout_optimization.random_search_wflo import RandomSearchSolver


# ===========================================================================
# WFLO assignment
# ===========================================================================
def test_wflo_instances_generate_and_evaluate() -> None:
    for name in ("toy", "hard"):
        env = WindFarmEnvironment(build_wflo(name, seed=0))
        layout = env.random_layout(seed=0)
        assert len(layout) == env.instance.n_turbines
        report = env.evaluate(layout)
        assert report["feasible"]
        assert report["expected_power_mw"] > 0
        assert 0.0 <= report["expected_efficiency"] <= 1.0


def test_wflo_power_is_bounded_by_wake_free_power() -> None:
    env = WindFarmEnvironment(build_wflo("toy", seed=0))
    layout = env.random_layout(seed=1)
    scenario = env.instance.wind_rose[0]
    result = env.evaluate_power_output(layout, scenario)
    assert 0.0 <= result["efficiency"] <= 1.0
    assert result["power_mw"] <= env.ideal_power_mw(scenario) + 1e-9


def test_wflo_feasibility_flags_spacing_violations() -> None:
    env = WindFarmEnvironment(build_wflo("toy", seed=0))
    stacked = [[10.0, 10.0]] * env.instance.n_turbines  # all turbines in one spot
    assert not env.is_feasible(stacked)
    assert env.feasibility_report(stacked)["spacing_violations"] > 0


def test_wflo_random_search_solver() -> None:
    env = WindFarmEnvironment(build_wflo("toy", seed=0))
    solver = RandomSearchSolver(env, seed=0, iterations=50)
    layout = solver.solve()
    assert len(layout) == env.instance.n_turbines
    assert len(solver.history) == 51  # initial + 50 iterations
    assert solver.history == sorted(solver.history)  # best-so-far is monotone
    assert env.evaluate(layout)["expected_power_mw"] == solver.history[-1]
    assert len(solver.traces["best"]) == 51 and len(solver.traces["candidate"]) == 51


def test_wflo_skeleton_raises_until_implemented() -> None:
    env = WindFarmEnvironment(build_wflo("toy", seed=0))
    try:
        student_wflo.MySolver(env, seed=0).solve()
    except NotImplementedError:
        pass
    else:  # pragma: no cover
        raise AssertionError("the WFLO skeleton should raise NotImplementedError")


def test_wflo_run_solver_script_and_scoring(tmp_path: Path) -> None:
    instance = tmp_path / "toy.json"
    build_wflo("toy", seed=0).save(instance)
    solver = Path(wind_farm_layout_optimization.__file__).parent / "random_search_wflo.py"

    outcome = run_solver_script(
        solver, instance, tmp_path / "layout.json", seed=0, wall_limit=60, cpu_limit=60
    )
    assert outcome["ok"], outcome["error"]
    assert len(outcome["result"]["layout"]) == 10

    feasible = {"instances": {"toy": {"feasible": True, "expected_power_mw": 5.0,
                                      "reference_power_mw": 10.0}}}
    assert compute_scores(feasible, {})[1]["toy"] == 0.5
    infeasible = {"instances": {"toy": {"feasible": False, "expected_power_mw": 9.0,
                                        "reference_power_mw": 10.0}}}
    assert compute_scores(infeasible, {})[1]["toy"] == 0.0


# ===========================================================================
# DDRP assignment
# ===========================================================================
def test_ddrp_instances_generate_and_are_feasible() -> None:
    for name in ("toy", "hard"):
        instance = build_ddrp(name, seed=0)
        assert_feasible(instance)
        assert instance.static_orders and instance.dynamic_orders
        assert all(o.weight <= instance.fleet.capacity + 1e-9 for o in instance.orders)


def test_ddrp_simulation_with_random_policy() -> None:
    instance = build_ddrp("toy", seed=0)
    policy = RandomSearchPolicy(instance, seed=0).reoptimize
    sim = SimulationEnvironment(instance, reoptimize=policy, seed=0)
    report = sim.run()
    assert report["served"] + report["unserved"] == report["total_orders"]
    assert report["valid"]  # the random policy only builds physically feasible routes
    assert report["distance"] > 0
    assert report["reoptimizations"] == 1 + len(instance.dynamic_orders)
    assert any(e["event"] == "pause" for e in sim.events)
    assert any(e["event"] == "resume" for e in sim.events)
    assert not sim.is_paused


def test_ddrp_custom_policy_is_invoked() -> None:
    instance = build_ddrp("toy", seed=0)
    calls = {"n": 0}

    def policy(state: ReoptState):
        calls["n"] += 1
        return {}

    sim = SimulationEnvironment(instance, reoptimize=policy, seed=0)
    report = sim.run()
    assert calls["n"] == report["reoptimizations"]


def test_ddrp_export_has_trajectories() -> None:
    instance = build_ddrp("toy", seed=0)
    policy = RandomSearchPolicy(instance, seed=0).reoptimize
    sim = SimulationEnvironment(instance, reoptimize=policy, seed=0)
    sim.run()
    export = sim.export()
    assert set(export["trajectories"]) == {str(i) for i in range(instance.fleet.n_drones)}
    assert all(len(history) >= 2 for history in export["trajectories"].values())


def test_ddrp_ingestion_run_instance_is_valid() -> None:
    instance = build_ddrp("toy", seed=0)
    policy = RandomSearchPolicy(instance, seed=0).reoptimize
    result = run_instance(instance, policy, per_event_cpu=2.0, total_wall=30.0, seed=0)
    assert result["valid"]
    assert result["served"] + result["unserved"] == len(instance.orders)


def test_ddrp_skeleton_raises_until_implemented() -> None:
    instance = build_ddrp("toy", seed=0)
    try:
        student_ddrp.MySolver(instance, seed=0).reoptimize(None)
    except NotImplementedError:
        pass
    else:  # pragma: no cover
        raise AssertionError("the DDRP skeleton should raise NotImplementedError")


def test_ddrp_per_event_cpu_timeout() -> None:
    def slow_policy(_state):  # burns CPU forever
        while True:
            pass

    timed = make_timed_policy(slow_policy, per_event_cpu=0.05)
    try:
        timed(None)
    except EventTimeout:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected the per-event CPU timeout to fire")


def test_ddrp_scoring_formula() -> None:
    valid = {"instances": {"a": {"valid": True, "distance": 100.0, "unserved": 1, "swaps": 2}}}
    total, per_instance = compute_ddrp_scores(valid)
    assert per_instance["a"] == 100.0 + 1000.0 * 1 + 10.0 * 2
    assert total == per_instance["a"]

    invalid = {"instances": {"a": {"valid": False, "distance": 0.0, "unserved": 0, "swaps": 0}}}
    assert compute_ddrp_scores(invalid)[1]["a"] >= 1e9

    battery = {"instances": {"a": {"valid": True, "distance": 10.0, "unserved": 0,
                                   "swaps": 0, "battery_violations": 1}}}
    assert compute_ddrp_scores(battery)[1]["a"] >= 1e9


# ===========================================================================
# MMCO (multimodal continuous optimization)
# ===========================================================================
def test_mmco_instances_generate_and_are_well_posed() -> None:
    for name in ("toy", "hard"):
        instance = build_mmco(name, seed=0)
        validate_mmco(instance)  # raises if ill-posed
        assert instance.dimension >= 1
        assert instance.max_evaluations > 0
        assert len(instance.optimum) == instance.dimension


def test_mmco_optimum_is_reachable() -> None:
    for name in ("toy", "hard"):
        instance = build_mmco(name, seed=0)
        env = SignalEnvironment(instance)
        value = env.evaluate(instance.optimum)
        assert abs(value - env.optimum_value) < 1e-9
        assert env.report()["hit"]


def test_mmco_budget_is_cut_strictly() -> None:
    instance = build_mmco("toy", seed=0)
    env = SignalEnvironment(instance)
    for _ in range(instance.max_evaluations):
        env.evaluate(env.random_solution())
    assert env.remaining == 0
    try:
        env.evaluate(env.random_solution())
    except EvaluationBudgetExceeded:
        pass
    else:  # pragma: no cover
        raise AssertionError("strict mode should raise past the budget")
    report = env.report()
    assert report["budget_exceeded"] and not report["valid"]
    assert report["over_budget_calls"] == 1


def test_mmco_budget_penalty_mode() -> None:
    instance = build_mmco("toy", seed=0)
    env = SignalEnvironment(instance, strict_budget=False, penalty=999.0)
    for _ in range(instance.max_evaluations):
        env.evaluate(env.random_solution())
    assert env.evaluate(env.random_solution()) == 999.0
    assert not env.report()["valid"]


def _run_solver(instance, solver_cls=MMCORandomSearchSolver):
    env = SignalEnvironment(instance)
    solver = solver_cls(
        env.evaluate, instance.dimension, instance.lower, instance.upper,
        instance.max_evaluations, seed=0,
    )
    best = solver.solve()
    return env, solver, best


def test_mmco_random_search_respects_budget_and_bounds() -> None:
    instance = build_mmco("toy", seed=0)
    env, solver, best = _run_solver(instance)
    assert solver.queries == instance.max_evaluations
    assert len(best) == instance.dimension
    assert all(instance.lower <= v <= instance.upper for v in best)
    assert solver.best_value >= env.optimum_value - 1e-9
    values = [value for _, value in solver.history]
    assert values == sorted(values, reverse=True)  # best-so-far is monotone


def test_mmco_random_search_is_weak_on_hard() -> None:
    instance = build_mmco("hard", seed=0)
    env, _solver, _best = _run_solver(instance)
    # pure random sampling cannot triangulate a 10-D signal
    assert env.report()["gap"] > instance.tolerance


def test_mmco_skeleton_and_query_guards() -> None:
    instance = build_mmco("toy", seed=0)
    env = SignalEnvironment(instance)
    try:
        MySolver(env.evaluate, instance.dimension, instance.lower, instance.upper,
                 instance.max_evaluations, seed=0).solve()
    except NotImplementedError:
        pass
    else:  # pragma: no cover
        raise AssertionError("the MMCO skeleton should raise NotImplementedError")

    env2 = SignalEnvironment(instance)
    solver = MMCORandomSearchSolver(env2.evaluate, instance.dimension, instance.lower,
                                    instance.upper, instance.max_evaluations, seed=0)
    solver.solve()
    try:
        solver.query(solver.best_x)
    except BudgetExhausted:
        pass
    else:  # pragma: no cover
        raise AssertionError("query past the budget should raise BudgetExhausted")


def test_mmco_run_local(tmp_path: Path) -> None:
    inst_path = tmp_path / "toy.json"
    build_mmco("toy", seed=0).save(inst_path)
    out = tmp_path / "run.json"
    report = run_local.main([
        "--instance", str(inst_path), "--solver", "random_search",
        "--seed", "0", "--out", str(out),
    ])
    assert report["evaluations"] == report["budget"]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["solver"] == "random_search"
    assert data["report"]["evaluations"] == report["budget"]


# ===========================================================================
# MMCO autograder
# ===========================================================================
def test_mmco_normalized_error() -> None:
    assert normalized_error([0.0, 0.0], [0.0, 0.0], 2, [-1.0, 1.0]) == 0.0
    assert normalized_error([-1.0, -1.0], [1.0, 1.0], 2, [-1.0, 1.0]) == 1.0
    assert normalized_error(None, [0.0], 1, [0.0, 1.0]) == 1.0


def test_mmco_ingestion_runs_honest_solver() -> None:
    instance = build_mmco("toy", seed=0)
    record = run_solver(instance, MMCORandomSearchSolver, wall_limit=30, cpu_limit=30, seed=0)
    assert record["valid"]
    assert record["evaluations"] == instance.max_evaluations
    assert len(record["best_x"]) == instance.dimension


def test_mmco_ingestion_flags_budget_breaker() -> None:
    class Breaker(BaseSolver):
        name = "breaker"

        def solve(self):
            while True:  # ignores the budget and keeps hammering the black box
                self.evaluate(self.propose())

    instance = build_mmco("toy", seed=0)
    record = run_solver(instance, Breaker, wall_limit=30, cpu_limit=30, seed=0)
    assert not record["valid"]
    assert record["budget_exceeded"]
    assert "budget" in record["reason"]


def test_mmco_scoring_distance_and_penalty() -> None:
    predictions = {
        "instances": {
            "exact": {"valid": True, "best_x": [0.0, 0.0], "optimum": [0.0, 0.0],
                      "dimension": 2, "bounds": [-1.0, 1.0]},
            "cheat": {"valid": False, "best_x": None, "optimum": [0.0, 0.0],
                      "dimension": 2, "bounds": [-1.0, 1.0], "reason": "timeout"},
        }
    }
    score, per_instance = compute_mmco_scores(predictions, {})
    assert per_instance["exact"] == 0.0
    assert per_instance["cheat"] == SEVERE_PENALTY
    assert score == SEVERE_PENALTY / 2


def test_mmco_shifted_functions_are_well_posed() -> None:
    # Every instance's optimum must actually evaluate to the reported minimum,
    # i.e. no function may be shifted outside its valid domain.
    for name in ("toy", "hard"):
        instance = build_mmco(name, seed=0)
        env = SignalEnvironment(instance)
        value = env.evaluate(instance.optimum)
        assert abs(value - env.optimum_value) < 1e-9


# ===========================================================================
# BitNet local-search assignment
# ===========================================================================
def test_bitnet_instances_generate_and_are_well_posed() -> None:
    expected = {
        "toy": ((2, 4, 1), 17, 2000, "xor"),
        "hard": ((2, 6, 4, 1), 51, 15000, "two_moons"),
    }
    for name, (arch, n_params, budget, dataset) in expected.items():
        instance = build_bitnet(name, seed=0)
        validate_bitnet(instance)
        assert instance.arch == arch
        assert instance.n_params == n_params
        assert bitnet_n_params(arch) == n_params
        assert instance.max_evaluations == budget
        assert instance.dataset == dataset
        assert len(instance.points) == len(instance.labels)
        assert 120 <= len(instance.points) <= 300
        assert set(instance.labels) == {0, 1}
        assert instance.activation in ("tanh", "relu", "sign", "step")
        assert instance.loss in ("bce", "mse", "zero_one")


def test_bitnet_layout_helpers_roundtrip() -> None:
    import numpy as np

    arch = (2, 4, 1)
    assert bitnet_n_params(arch) == 17
    layout = parameter_layout(arch)
    assert len(layout) == 2
    assert layout[0]["weight_slice"] == slice(0, 8)
    assert layout[0]["bias_slice"] == slice(8, 12)
    assert layout[1]["weight_slice"] == slice(12, 16)
    assert layout[1]["bias_slice"] == slice(16, 17)
    assert layout[0]["neurons"][0] == (0, 4, 8)  # incoming weights + bias

    neurons = neuron_indices(arch)
    assert neurons[0][0] == [0, 4, 8]
    flat = [index for layer in neurons for neuron in layer for index in neuron]
    assert sorted(flat) == list(range(17))

    rng = np.random.default_rng(0)
    vector = rng.integers(-1, 2, size=17)
    layers = unpack_weights(vector, arch)
    assert layers[0][0].shape == (2, 4)
    assert layers[0][1].shape == (4,)
    assert layers[1][0].shape == (4, 1)
    assert layers[1][1].shape == (1,)
    assert np.array_equal(pack_weights(layers, arch), vector)

    try:
        unpack_weights([0] * 16, arch)
    except InvalidWeightVector:
        pass
    else:  # pragma: no cover
        raise AssertionError("wrong-length weight vectors must be rejected")
    try:
        pack_weights([(np.zeros((2, 4)), np.zeros(4))], arch)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("pack_weights must reject a missing layer")


def test_bitnet_forward_metrics_and_regularization() -> None:
    import numpy as np

    instance = build_bitnet("toy", seed=0)
    zeros = np.zeros(instance.n_params, dtype=int)
    logits = forward_logits(zeros, instance.arch, instance.points, instance.activation)
    assert logits.shape == (len(instance.points),)
    metrics = score_weights(zeros, instance)
    assert {"loss", "cost", "accuracy", "sparsity"} <= set(metrics)
    assert metrics["sparsity"] == 1.0
    assert metrics["cost"] == metrics["loss"]

    ones = np.ones(instance.n_params, dtype=int)
    regularized = build_bitnet("toy", seed=0, lambda_sparse=0.1)
    base = score_weights(ones, instance)
    reg = score_weights(ones, regularized)
    assert abs(reg["cost"] - (base["loss"] + 0.1)) < 1e-12

    zero_one = build_bitnet("toy", seed=0, loss="zero_one")
    m = score_weights(ones, zero_one)
    assert abs(m["loss"] - (1.0 - m["accuracy"])) < 1e-12


def test_bitnet_environment_budget_and_invalid_vectors() -> None:
    import numpy as np

    instance = build_bitnet("toy", seed=0)
    env = BitNetEnvironment(instance)
    rng = np.random.default_rng(0)
    for _ in range(instance.max_evaluations):
        env.evaluate(env.random_solution(rng))
    assert env.remaining == 0
    try:
        env.evaluate(env.random_solution(rng))
    except BitNetBudgetExceeded:
        pass
    else:  # pragma: no cover
        raise AssertionError("strict mode should raise past the budget")
    report = env.report()
    assert report["budget_exceeded"] and not report["valid"]
    assert report["over_budget_calls"] == 1

    env2 = BitNetEnvironment(instance)
    bad = [0] * instance.n_params
    bad[0] = 2
    try:
        env2.evaluate(bad)
    except InvalidWeightVector:
        pass
    else:  # pragma: no cover
        raise AssertionError("non-ternary vectors must raise in strict mode")
    report2 = env2.report()
    assert env2.evaluations == 1 and env2.invalid_calls == 1 and not report2["valid"]

    env3 = BitNetEnvironment(instance, strict_budget=False, penalty=123.0)
    assert env3.evaluate(bad) == 123.0
    assert not env3.report()["valid"]

    env4 = BitNetEnvironment(instance)
    for _ in range(50):
        env4.evaluate(env4.random_solution(rng))
    costs = [point[1] for point in env4.trace]
    assert costs == sorted(costs, reverse=True)
    assert all(len(point) == 3 for point in env4.trace)


def test_bitnet_random_search_skeleton_and_query_guard() -> None:
    instance = build_bitnet("toy", seed=0)
    env = BitNetEnvironment(instance)
    solver = BitNetRandomSearchSolver(
        evaluate=env.evaluate,
        n_params=instance.n_params,
        arch=instance.arch,
        budget=instance.max_evaluations,
        seed=0,
    )
    best = solver.solve()
    assert solver.queries == instance.max_evaluations
    assert best is not None and len(best) == instance.n_params
    assert set(int(v) for v in best) <= {-1, 0, 1}
    assert len(solver.traces["best"]) >= 1

    env_s = BitNetEnvironment(instance)
    try:
        BitNetMySolver(
            evaluate=env_s.evaluate,
            n_params=instance.n_params,
            arch=instance.arch,
            budget=instance.max_evaluations,
            seed=0,
        ).solve()
    except NotImplementedError:
        pass
    else:  # pragma: no cover
        raise AssertionError("the BitNet skeleton should raise NotImplementedError")

    env_q = BitNetEnvironment(instance)
    small = BitNetRandomSearchSolver(
        evaluate=env_q.evaluate,
        n_params=instance.n_params,
        arch=instance.arch,
        budget=2,
        seed=0,
    )
    small.query(small.propose())
    small.query(small.propose())
    try:
        small.query(small.propose())
    except BitNetBudgetExhausted:
        pass
    else:  # pragma: no cover
        raise AssertionError("query past the budget should raise BudgetExhausted")


def test_bitnet_run_local_and_visualizations(tmp_path: Path) -> None:
    instance_path = tmp_path / "toy.json"
    build_bitnet("toy", seed=0).save(instance_path)
    out = tmp_path / "run.json"
    report = bitnet_run_local.main([
        "--instance", str(instance_path), "--solver", "random_search",
        "--seed", "0", "--out", str(out),
    ])
    assert report["evaluations"] == report["budget"]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["solver"] == "random_search"
    assert data["report"]["best_weights"] == extract_weights(data)
    assert data["traces"]

    instance = BitNetInstance.load(instance_path)
    paths = save_visualizations(instance, data, tmp_path / "figures")
    assert len(paths) == 3
    for path in paths:
        assert path.exists()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_bitnet_ingestion_checks_validity_budget_and_determinism(tmp_path: Path) -> None:
    instance = build_bitnet("toy", seed=0)
    record = run_bitnet_solver(
        instance, BitNetRandomSearchSolver, wall_limit=30, cpu_limit=30, seed=0
    )
    assert record["valid"]
    assert record["evaluations"] == instance.max_evaluations
    assert len(record["best_weights"]) == instance.n_params
    assert set(record["best_weights"]) <= {-1, 0, 1}

    class Breaker(BitNetBaseSolver):
        name = "breaker"

        def solve(self):
            while True:
                self.evaluate(self.propose())

    broken = run_bitnet_solver(instance, Breaker, wall_limit=30, cpu_limit=30, seed=0)
    assert not broken["valid"] and broken["budget_exceeded"]
    assert "budget" in broken["reason"]

    class BadVector(BitNetBaseSolver):
        name = "bad_vector"

        def solve(self):
            self.evaluate([2] * self.n_params)

    bad = run_bitnet_solver(instance, BadVector, wall_limit=30, cpu_limit=30, seed=0)
    assert not bad["valid"] and bad["invalid_calls"] == 1
    assert "invalid" in bad["reason"]

    input_dir = tmp_path / "input"
    (input_dir / "instances").mkdir(parents=True)
    instance.save(input_dir / "instances" / "toy.json")
    predictions = bitnet_ingestion.run(
        input_dir, tmp_path / "out",
        Path("bitnet_local_optimization/random_search_bitnet.py"),
        wall_limit=30, cpu_limit=30, check_determinism=True,
    )
    assert predictions["toy"]["valid"] and predictions["toy"]["deterministic"] is True


def test_bitnet_scoring_checks() -> None:
    good_toy = {
        "valid": True, "budget_exceeded": False, "invalid_calls": 0,
        "deterministic": True, "n_params": 17, "best_weights": [-1] * 17,
        "best_cost": 0.40, "accuracy": 0.90,
    }
    good_hard = {
        "valid": True, "budget_exceeded": False, "invalid_calls": 0,
        "deterministic": True, "n_params": 51, "best_weights": [1] * 51,
        "best_cost": 0.20, "accuracy": 0.90,
    }
    score, per_instance = compute_bitnet_scores(
        {"instances": {"toy": good_toy, "hard": good_hard}}, {}
    )
    assert per_instance["toy"] == 0.40
    assert per_instance["hard"] == 0.20
    assert abs(score - 0.30) < 1e-12

    def penalised(modification: dict) -> float:
        prediction = {**good_toy, **modification}
        _, per = compute_bitnet_scores({"instances": {"toy": prediction}}, {})
        return per["toy"]

    assert penalised({"best_weights": [2] * 17}) == BITNET_PENALTY
    assert penalised({"deterministic": False}) == BITNET_PENALTY
    assert penalised({"budget_exceeded": True}) == BITNET_PENALTY
    assert penalised({"accuracy": 0.50}) == BITNET_PENALTY
    assert penalised({"best_cost": 0.60}) == BITNET_PENALTY  # no baseline improvement


# ===========================================================================
# Shared layer (metalab.workspace / gui / scoring)
# ===========================================================================
def test_workspace_discovery_and_safe_io(tmp_path: Path) -> None:
    ws = ProblemWorkspace.from_app("wind_farm_layout_optimization/given/app_wflo.py")
    assert ws.folder.name == "wind_farm_layout_optimization"
    solver_names = [p.name for p in ws.solvers()]
    assert "random_search_wflo.py" in solver_names and "student_wflo.py" in solver_names
    assert "run_local.py" not in solver_names
    files = ws.project_files()
    assert "src/metalab/gui.py" in files and "README.md" in files

    try:
        ws.resolve("../../etc/passwd")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("resolve must reject paths outside the repository")

    tmp_ws = ProblemWorkspace(folder=tmp_path / "prob", repo_root=tmp_path)
    (tmp_path / "prob").mkdir()
    tmp_ws.write_text("notes/hello.txt", "hi")
    assert tmp_ws.read_text("notes/hello.txt") == "hi"
    assert "notes/hello.txt" in tmp_ws.project_files()

    nested = tmp_path / "nested_clone"
    (nested / ".git").mkdir(parents=True)
    (nested / "copy.txt").write_text("skip me", encoding="utf-8")
    assert "nested_clone/copy.txt" not in tmp_ws.project_files()

    bitnet_ws = ProblemWorkspace.from_app(
        "bitnet_local_optimization/given/app_bitnet.py",
        extra_non_solver_files={"visualize_bitnet.py"},
    )
    bitnet_solvers = [p.name for p in bitnet_ws.solvers()]
    assert "random_search_bitnet.py" in bitnet_solvers
    assert "student_bitnet.py" in bitnet_solvers
    assert "run_local.py" not in bitnet_solvers
    assert "visualize_bitnet.py" not in bitnet_solvers


def test_scoring_io_helpers(tmp_path: Path) -> None:
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    (inst_dir / "a.json").write_text(json.dumps({"name": "a", "optimum": [1.0, 2.0]}))
    assert [p.name for p in scoring_lib.find_instances(tmp_path)] == ["a.json"]
    assert scoring_lib.load_reference(tmp_path)["a"]["optimum"] == [1.0, 2.0]

    res_dir = tmp_path / "out" / "res"
    res_dir.mkdir(parents=True)
    (res_dir / "predictions.json").write_text(json.dumps({"instances": {}}))
    assert scoring_lib.load_predictions(tmp_path / "out") == {"instances": {}}


def test_shared_instances_match_seed_zero_builders() -> None:
    # The committed toy/hard files are the shared benchmark for all students:
    # rebuilding with the default seed (0) must reproduce them exactly.
    checks = [
        ("wind_farm_layout_optimization", WindFarmInstance, build_wflo),
        ("dynamic_drone_routing", DDRPInstance, build_ddrp),
        ("multimodal_continuous_optimization", MMCOInstance, build_mmco),
        ("bitnet_local_optimization", BitNetInstance, build_bitnet),
    ]
    for folder, instance_cls, builder in checks:
        for name in ("toy", "hard"):
            committed = instance_cls.load(Path(folder) / "instances" / f"{name}.json")
            rebuilt = builder(name, seed=0)
            assert committed.to_dict() == rebuilt.to_dict(), f"{folder}/{name}.json drifted"


def test_gui_figure_helpers() -> None:
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots(figsize=(4, 3))
    png = gui_lib.figure_png(fig)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert gui_lib.fit_width(2.0, max_height=500) == 1000
    assert gui_lib.fit_width(0.1, max_height=500) == 360


def test_tracer_records_numpy_and_trace_figures() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    tracer = Tracer()
    tracer.trace(best=np.float64(1.5), positions=np.array([[1.0, 2.0], [3.0, 4.0]]))
    tracer.trace(best=1.0, positions=np.array([[5.0, 6.0], [7.0, 8.0]]))
    traces = tracer.traces_dict()
    assert traces["best"] == [1.5, 1.0]
    assert traces["positions"][0] == [[1.0, 2.0], [3.0, 4.0]]

    figs = plots_lib.trace_figures({"best": traces["best"], "labels": ["a", "b"]})
    assert list(figs) == ["best"]
    assert all(fig.axes for fig in figs.values())
    for fig in figs.values():
        plt.close(fig)

    pair_fig = plots_lib.convergence_figure([(1, 2.0), (2, 1.0)])
    assert pair_fig.axes[0].lines[0].get_xdata().tolist() == [1, 2]
    plt.close(pair_fig)


def test_figures_hook_and_local_saving(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    solver_file = tmp_path / "my_solver.py"
    solver_file.write_text(
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.figure import Figure\n"
        "\n"
        "def figures(data):\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.plot(data['traces']['best'])\n"
        "    return [('recorded', fig), Figure()]\n",
        encoding="utf-8",
    )
    ws = ProblemWorkspace(folder=tmp_path / "prob", repo_root=tmp_path)
    data = {"instance": "toy", "solver": "my_solver", "solver_path": "my_solver.py",
            "traces": {"best": [3.0, 2.0, 1.0]}}

    figs = gui_lib.solver_figures(ws, data)
    assert [name for name, _ in figs] == ["recorded", "figure_2"]
    saved = gui_lib.save_figure(ws, data, figs[0][1], "recorded")
    assert saved == "prob/solutions/figures/toy_my_solver_recorded.png"
    assert (tmp_path / saved).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    plt.close(figs[1][1])

    # Each random-search example records traces for the GUI.
    instance = build_ddrp("toy", seed=0)
    policy = RandomSearchPolicy(instance, seed=0)
    SimulationEnvironment(instance, reoptimize=policy.reoptimize, seed=0).run()
    assert len(policy.traces["pending"]) >= 1
    assert len(plots_lib.trace_figures(policy.traces)) >= 1
    plt.close("all")
