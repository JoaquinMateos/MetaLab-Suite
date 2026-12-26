"""Codabench **scoring program** for the BitNet local-search assignment.

Reads the predictions produced by ``ingestion.py`` and turns them into a single
score, written to ``<output_dir>/scores.json``.

Scoring rule (lower is better)
------------------------------
For every instance the score is the solver's **best cost** (the same scalar
returned by the black-box evaluator), subject to the automated checks:

* the run must be valid: ternary weights ``w in {-1, 0, 1}^D``, evaluation
  budget respected, no invalid calls, deterministic execution;
* the final classification **accuracy** must reach the instance's minimum
  threshold (``toy >= 0.85``, ``hard >= 0.85`` by default);
* the **cost must strictly improve on the random-search baseline** on the
  shared seed-0 instances (toy ``0.579076...``, hard ``0.330882...``).

A prediction that fails any check is charged a **severe penalty** (``1e9``).
The reported score is the **mean** over instances.

Codabench invocation (positional arguments)::

    python score.py <input_dir> <output_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metalab.scoring import load_predictions, load_reference

SEVERE_PENALTY = 1e9

# Minimum classification accuracy expected on the shared seed-0 instances.
MIN_ACCURACY = {
    "toy": 0.85,
    "hard": 0.85,
}

# Cost of the provided random-search baseline on the shared seed-0 instances
# (reproduce with: run_local.py --solver random_search --seed 0).
RANDOM_SEARCH_BASELINE_COST = {
    "toy": 0.5790764569006517,
    "hard": 0.330882071782253,
}

IMPROVEMENT_EPS = 1e-9


def is_valid_ternary(weights) -> bool:
    """Check that ``weights`` is a non-empty list of values in ``{-1, 0, 1}``."""
    return (
        isinstance(weights, (list, tuple))
        and len(weights) > 0
        and all(
            not isinstance(value, bool) and value in (-1, 0, 1)
            for value in weights
        )
    )


def prediction_checks(
    name: str,
    prediction: dict,
    reference: dict,
) -> tuple[bool, str | None]:
    """Apply every automated check; return ``(ok, reason)``."""
    if not prediction.get("valid"):
        return False, prediction.get("reason") or "invalid run"
    if prediction.get("budget_exceeded"):
        return False, "evaluation budget exceeded"
    if prediction.get("invalid_calls", 0):
        return False, "invalid ternary vector(s) submitted"
    if prediction.get("deterministic") is False:
        return False, "non-deterministic execution"
    weights = prediction.get("best_weights")
    if not is_valid_ternary(weights):
        return False, "best_weights is not a ternary vector"
    expected = prediction.get("n_params")
    if expected is not None and len(weights) != int(expected):
        return False, "best_weights has the wrong length"

    cost = prediction.get("best_cost")
    accuracy = prediction.get("accuracy")
    if cost is None or accuracy is None:
        return False, "missing best_cost or accuracy"

    ref = reference.get(name, {}) if isinstance(reference, dict) else {}
    min_accuracy = float(ref.get("min_accuracy", MIN_ACCURACY.get(name, 0.0)))
    if float(accuracy) + 1e-12 < min_accuracy:
        return False, f"accuracy {float(accuracy):.3f} below threshold {min_accuracy:.3f}"

    baseline = ref.get("baseline_cost", RANDOM_SEARCH_BASELINE_COST.get(name))
    if baseline is not None and float(cost) >= float(baseline) - IMPROVEMENT_EPS:
        return False, (
            f"cost {float(cost):.6g} does not improve on random-search baseline "
            f"{float(baseline):.6g}"
        )
    return True, None


def compute_scores(predictions: dict, reference: dict) -> tuple[float, dict]:
    per_instance: dict[str, float] = {}
    for name, prediction in predictions.get("instances", {}).items():
        ok, _reason = prediction_checks(name, prediction, reference)
        if not ok:
            per_instance[name] = SEVERE_PENALTY
            continue
        per_instance[name] = float(prediction["best_cost"])
    score = (
        sum(per_instance.values()) / len(per_instance) if per_instance else SEVERE_PENALTY
    )
    return score, per_instance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Codabench scoring program (BitNet).")
    parser.add_argument("input_dir", nargs="?", type=Path, default=Path("/app/input"))
    parser.add_argument("output_dir", nargs="?", type=Path, default=Path("/app/output"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> float:
    args = parse_args(argv)
    predictions = load_predictions(args.input_dir)
    reference = load_reference(args.input_dir)

    score, per_instance = compute_scores(predictions, reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "scores.json").write_text(
        json.dumps({"score": score, "instances": per_instance}, indent=2), encoding="utf-8"
    )

    print("Per-instance score (lower is better; 1e9 = invalid / penalised):")
    for name, prediction in predictions.get("instances", {}).items():
        ok, reason = prediction_checks(name, prediction, reference)
        value = per_instance.get(name, SEVERE_PENALTY)
        label = "invalid" if value >= SEVERE_PENALTY else f"{value:.6g}"
        detail = f"  [{reason}]" if not ok and reason else ""
        print(f"  - {name}: {label}{detail}")
    print(f"Final score: {score:.6g}")
    print(f"Wrote {args.output_dir / 'scores.json'}")
    return score


if __name__ == "__main__":
    main()
