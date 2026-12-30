"""Tests for the Codabench bundle builder and Codabench-formatted outputs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from codabench.build_bundles import PROBLEMS, build_bundles
from metalab import scoring as scoring_lib

ROOT = Path(__file__).resolve().parents[1]


def test_build_all_codabench_bundles(tmp_path: Path) -> None:
    zips = build_bundles(tmp_path, docker_image="example/metalab:test")
    assert len(zips) == len(PROBLEMS) == 4
    for folder in PROBLEMS:
        bundle = tmp_path / folder
        zip_path = tmp_path / f"{folder}_bundle.zip"
        assert zip_path.is_file()

        competition = (bundle / "competition.yaml").read_text(encoding="utf-8")
        assert "version: 2" in competition
        assert 'docker_image: "example/metalab:test"' in competition
        assert "ingestion_program: ingestion_program" in competition
        assert "scoring_program: scoring_program" in competition
        assert "enable_detailed_results: true" in competition
        assert "key: score" in competition

        assert (bundle / "logo.png").stat().st_size > 0
        for page in ("overview.md", "data.md", "evaluation.md", "terms.md"):
            assert (bundle / "pages" / page).is_file()
        for instance in ("toy.json", "hard.json"):
            assert (bundle / "input_data" / "instances" / instance).is_file()
        assert (bundle / "reference_data" / "reference.json").is_file()

        ingestion = bundle / "ingestion_program"
        assert (ingestion / "ingestion.py").is_file()
        assert (ingestion / "src" / "metalab" / "scoring.py").is_file()
        assert (ingestion / folder / "autograder" / "ingestion.py").is_file()
        metadata = (ingestion / "metadata.yaml").read_text(encoding="utf-8")
        assert "python3 ingestion.py /app/input_data /app/output /app/ingested_program" in metadata

        scoring = bundle / "scoring_program"
        assert (scoring / "score.py").is_file()
        assert (scoring / "src" / "metalab" / "scoring.py").is_file()
        metadata = (scoring / "metadata.yaml").read_text(encoding="utf-8")
        assert "command: python3 score.py /app/input /app/output" in metadata

        kit = bundle / "starting_kit"
        assert (kit / "solver.py").is_file()
        with zipfile.ZipFile(kit / "sample_submission.zip") as sample:
            assert "solver.py" in sample.namelist()

        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            assert "competition.yaml" in names
            assert "ingestion_program/ingestion.py" in names
            assert "scoring_program/score.py" in names
            assert not any(name.startswith(folder + "/") for name in names)

    ddrp_ingestion = tmp_path / "dynamic_drone_routing" / "ingestion_program"
    assert (ddrp_ingestion / "simpy" / "__init__.py").is_file()
    assert not (tmp_path / "wind_farm_layout_optimization" / "ingestion_program" / "simpy").exists()

    bitnet_reference = json.loads(
        (tmp_path / "bitnet_local_optimization" / "reference_data" / "reference.json")
        .read_text(encoding="utf-8")
    )
    assert bitnet_reference["toy"]["min_accuracy"] == 0.85
    assert bitnet_reference["hard"]["baseline_cost"] > 0


def test_bundle_pipeline_runs_without_the_repository(tmp_path: Path) -> None:
    """Simulate a Codabench run using only the built bundle files."""
    build_bundles(tmp_path, only=["multimodal_continuous_optimization"])
    bundle = tmp_path / "multimodal_continuous_optimization"

    input_dir = tmp_path / "input"
    (input_dir / "instances").mkdir(parents=True)
    shutil.copy2(
        ROOT / "multimodal_continuous_optimization" / "instances" / "toy.json",
        input_dir / "instances" / "toy.json",
    )
    submission = tmp_path / "submission"
    submission.mkdir()
    shutil.copy2(
        ROOT / "multimodal_continuous_optimization" / "random_search_mmco.py",
        submission / "solver.py",
    )
    output = tmp_path / "output"

    ingestion = subprocess.run(
        [
            sys.executable,
            str(bundle / "ingestion_program" / "ingestion.py"),
            str(input_dir), str(output), str(submission),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert ingestion.returncode == 0, ingestion.stderr
    predictions = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["instances"]["toy"]["valid"]

    score_input = tmp_path / "score_input"
    (score_input / "res").mkdir(parents=True)
    (score_input / "ref").mkdir()
    shutil.copy2(output / "predictions.json", score_input / "res" / "predictions.json")
    shutil.copy2(
        bundle / "reference_data" / "reference.json",
        score_input / "ref" / "reference.json",
    )
    score_output = tmp_path / "score_output"
    scoring = subprocess.run(
        [
            sys.executable,
            str(bundle / "scoring_program" / "score.py"),
            str(score_input), str(score_output),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert scoring.returncode == 0, scoring.stderr
    scores = json.loads((score_output / "scores.json").read_text(encoding="utf-8"))
    assert set(scores) == {"score", "toy"}
    assert isinstance(scores["score"], float)
    assert (score_output / "detailed_results.html").is_file()


def test_uploaded_full_student_file_is_accepted(tmp_path: Path) -> None:
    """A submission that re-declares its own abstract base class is still found."""
    solver_file = tmp_path / "solver.py"
    solver_file.write_text(
        "from abc import ABC, abstractmethod\n"
        "from metalab.trace import Tracer\n"
        "\n"
        "class BaseSolver(Tracer, ABC):\n"
        "    @abstractmethod\n"
        "    def solve(self):\n"
        "        raise NotImplementedError\n"
        "\n"
        "class MySolver(BaseSolver):\n"
        "    name = 'my_solver'\n"
        "    def solve(self):\n"
        "        return None\n",
        encoding="utf-8",
    )
    from multimodal_continuous_optimization.student_mmco import BaseSolver as PackageBase

    module = scoring_lib.load_module(solver_file)
    solver_cls = scoring_lib.find_solver_class(module, PackageBase, method_name="solve")
    assert solver_cls.__name__ == "MySolver"


def test_write_scores_codabench_format(tmp_path: Path) -> None:
    path = scoring_lib.write_scores(
        tmp_path, 0.5, {"toy": 0.4, "hard": 0.6}, title="Test results"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"score": 0.5, "toy": 0.4, "hard": 0.6}
    html = (tmp_path / "detailed_results.html").read_text(encoding="utf-8")
    assert "Test results" in html
    assert "toy" in html and "0.4" in html
