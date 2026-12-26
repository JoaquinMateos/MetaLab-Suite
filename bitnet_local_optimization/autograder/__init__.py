"""Codabench autograder backend for the BitNet assignment.

``ingestion.py`` runs a submission against the budget-enforced ternary
environment, verifies the time/evaluation/validity/determinism limits;
``score.py`` turns the predictions into a score, checking accuracy thresholds
and improvement over the random-search baseline.
"""
