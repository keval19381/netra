"""Pytest suite for security_dashboard generator and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from run import run_pipeline
from vtf.generators import generate_task
from vtf.schema import DIFFICULTIES, Task
from vtf.validator import validate_task


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_security_dashboard_determinism(tmp_path: Path, difficulty: str) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    t1 = generate_task("security_dashboard", seed=77, difficulty=difficulty, images_dir=dir_a, task_id="sec1")
    t2 = generate_task("security_dashboard", seed=77, difficulty=difficulty, images_dir=dir_b, task_id="sec1")

    assert t1.question == t2.question
    assert t1.answer == t2.answer
    assert t1.data["rows"] == t2.data["rows"]
    assert (dir_a / "sec1.png").read_bytes() == (dir_b / "sec1.png").read_bytes()


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_security_dashboard_validation_passes(tmp_path: Path, difficulty: str) -> None:
    images_dir = tmp_path / "images"
    for seed in range(30, 40):
        task = generate_task("security_dashboard", seed=seed, difficulty=difficulty, images_dir=images_dir)
        vr = validate_task(task, output_dir=tmp_path)
        assert vr.valid, f"Validation failed for security_dashboard/{difficulty} seed={seed}: {vr.reasons}"
        assert vr.recomputed_answer == task.answer


def test_security_dashboard_rejects_corrupted_answer_and_tie(tmp_path: Path) -> None:
    task = generate_task("security_dashboard", seed=88, difficulty="easy", images_dir=tmp_path / "images")

    bad_task = Task(
        id="sec_bad",
        family="security_dashboard",
        difficulty="easy",
        seed=88,
        question=task.question,
        answer="0.0.0.0",
        data=task.data,
        image_path=task.image_path,
    )
    vr = validate_task(bad_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("Answer mismatch" in r for r in vr.reasons)

    # Inject a tie on most_failed_ip
    tie_data = dict(task.data)
    tie_data["rows"] = [
        {"timestamp": "14:10:01", "ip": "10.0.0.1", "user": "admin", "service": "ssh", "status": "FAILED", "attempts": 3},
        {"timestamp": "14:11:01", "ip": "10.0.0.2", "user": "alice", "service": "ssh", "status": "FAILED", "attempts": 3},
    ]
    tie_data["question_type"] = "most_failed_ip"
    tie_data["question_params"] = {}
    tie_task = Task(
        id="sec_tie",
        family="security_dashboard",
        difficulty="easy",
        seed=88,
        question="Which source IP address has the most FAILED login rows?",
        answer="10.0.0.1",
        data=tie_data,
        image_path=task.image_path,
    )
    vr2 = validate_task(tie_task, output_dir=tmp_path)
    assert not vr2.valid
    assert any("tie" in r.lower() for r in vr2.reasons)


def test_security_dashboard_rejects_blank_image(tmp_path: Path) -> None:
    task = generate_task("security_dashboard", seed=90, difficulty="medium", images_dir=tmp_path / "images")
    blank = Image.new("RGB", (960, 420), (255, 255, 255))
    blank.save(tmp_path / task.image_path)
    vr = validate_task(task, output_dir=tmp_path)
    assert not vr.valid
    assert any("blank" in r.lower() for r in vr.reasons)


def test_pipeline_all_four_families_mock(tmp_path: Path) -> None:
    summary = run_pipeline(
        families=["bar_chart", "shape_counting", "spatial_relations", "security_dashboard"],
        per_difficulty=2,
        base_seed=700,
        output_dir=tmp_path,
        mock=True,
        gemini_model="gemini-2.5-flash",
        openrouter_model="google/gemma-3-27b-it:free",
        use_cache=True,
    )
    assert summary["valid_tasks"] == 24
    assert summary["rejected_tasks"] == 0
    html_text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "security_dashboard" in html_text
    assert "<svg" in html_text
