"""Pytest suite for Phase 1: bar chart generation, validation, evaluation, and HTML reporting."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from run import run_pipeline
from vtf.evaluator import ResponseCache, answers_match, build_adapters, evaluate_tasks, normalize_answer
from vtf.generators import generate_task
from vtf.schema import DIFFICULTIES, Task, read_jsonl
from vtf.validator import validate_task


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_bar_chart_seed_determinism(tmp_path: Path, difficulty: str) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    t1 = generate_task("bar_chart", seed=42, difficulty=difficulty, images_dir=dir_a, task_id="t1")
    t2 = generate_task("bar_chart", seed=42, difficulty=difficulty, images_dir=dir_b, task_id="t1")

    assert t1.question == t2.question
    assert t1.answer == t2.answer
    assert t1.data["categories"] == t2.data["categories"]
    assert t1.data["values"] == t2.data["values"]
    assert (dir_a / "t1.png").read_bytes() == (dir_b / "t1.png").read_bytes()


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_bar_chart_validation_passes_generated_tasks(tmp_path: Path, difficulty: str) -> None:
    images_dir = tmp_path / "images"
    for seed in range(10, 20):
        task = generate_task("bar_chart", seed=seed, difficulty=difficulty, images_dir=images_dir)
        vr = validate_task(task, output_dir=tmp_path)
        assert vr.valid, f"Validation failed for seed={seed}, diff={difficulty}: {vr.reasons}"
        assert vr.recomputed_answer == task.answer


def test_validator_rejects_corrupted_answer(tmp_path: Path) -> None:
    task = generate_task("bar_chart", seed=77, difficulty="easy", images_dir=tmp_path / "images")
    bad_task = Task(
        id=task.id,
        family=task.family,
        difficulty=task.difficulty,
        seed=task.seed,
        question=task.question,
        answer="WRONG_ANSWER_999",
        data=task.data,
        image_path=task.image_path,
    )
    vr = validate_task(bad_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("Answer mismatch" in r for r in vr.reasons)


def test_validator_rejects_ambiguous_tie_and_threshold(tmp_path: Path) -> None:
    task = generate_task("bar_chart", seed=88, difficulty="medium", images_dir=tmp_path / "images")
    ambiguous_data = dict(task.data)
    ambiguous_data["categories"] = ["A", "B", "C", "D"]
    ambiguous_data["values"] = [50, 50, 20, 10]
    ambiguous_data["question_type"] = "argmax"
    ambiguous_data["question_params"] = {}
    ambiguous_task = Task(
        id="ambig_1",
        family="bar_chart",
        difficulty="medium",
        seed=88,
        question="Which category has the highest value?",
        answer="A",
        data=ambiguous_data,
        image_path=task.image_path,
    )
    vr = validate_task(ambiguous_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("tie" in r.lower() for r in vr.reasons)

    # Ambiguous count_above threshold within < 5 of a bar
    thresh_data = dict(task.data)
    thresh_data["categories"] = ["A", "B", "C"]
    thresh_data["values"] = [40, 50, 60]
    thresh_data["question_type"] = "count_above"
    thresh_data["question_params"] = {"threshold": 48}
    thresh_task = Task(
        id="ambig_2",
        family="bar_chart",
        difficulty="hard",
        seed=88,
        question="How many categories have a value strictly greater than 48?",
        answer="2",
        data=thresh_data,
        image_path=task.image_path,
    )
    vr2 = validate_task(thresh_task, output_dir=tmp_path)
    assert not vr2.valid
    assert any("threshold" in r.lower() for r in vr2.reasons)


def test_validator_rejects_unreadable_blank_image(tmp_path: Path) -> None:
    task = generate_task("bar_chart", seed=99, difficulty="easy", images_dir=tmp_path / "images")
    blank = Image.new("RGB", (900, 560), (255, 255, 255))
    blank.save(tmp_path / task.image_path)
    vr = validate_task(task, output_dir=tmp_path)
    assert not vr.valid
    assert any("blank" in r.lower() or "contrast" in r.lower() for r in vr.reasons)


def test_answer_normalization_and_cache(tmp_path: Path) -> None:
    assert normalize_answer("Answer: 45.0.") == "45"
    assert answers_match("45 units", "45")
    assert answers_match("  Apples. ", "apples")
    assert not answers_match("40", "45")

    task = generate_task("bar_chart", seed=123, difficulty="easy", images_dir=tmp_path / "images")
    adapters = build_adapters(mock=True)
    cache_dir = tmp_path / "cache"
    first = evaluate_tasks([task], adapters, output_dir=tmp_path, cache_dir=cache_dir, use_cache=True)
    second = evaluate_tasks([task], adapters, output_dir=tmp_path, cache_dir=cache_dir, use_cache=True)
    assert all(not r.cached for r in first)
    assert all(r.cached for r in second)
    assert [r.predicted_answer for r in first] == [r.predicted_answer for r in second]


def test_end_to_end_pipeline_mock(tmp_path: Path) -> None:
    summary = run_pipeline(
        families=["bar_chart"],
        per_difficulty=3,
        base_seed=200,
        output_dir=tmp_path,
        mock=True,
        gemini_model="gemini-2.5-flash",
        openrouter_model="google/gemma-3-27b-it:free",
        use_cache=True,
    )
    assert summary["valid_tasks"] == 9
    assert summary["rejected_tasks"] == 0
    assert (tmp_path / "tasks.jsonl").exists()
    assert (tmp_path / "eval_results.jsonl").exists()
    assert (tmp_path / "report.html").exists()

    tasks_rows = read_jsonl(tmp_path / "tasks.jsonl")
    assert len(tasks_rows) == 9
    for row in tasks_rows:
        for key in ("id", "family", "difficulty", "seed", "question", "answer", "data", "image_path"):
            assert key in row
        assert (tmp_path / row["image_path"]).exists()

    report_html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "MOCK EVALUATION MODE" in report_html
    assert "bar_chart" in report_html
