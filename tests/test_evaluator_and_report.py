"""Tests for evaluator guards, API error accounting, and HTML report chart."""

from __future__ import annotations

from pathlib import Path

import pytest

from vtf.evaluator import OpenRouterAdapter
from vtf.report import generate_html_report
from vtf.schema import EvalRecord, ValidationResult


def test_openrouter_rejects_non_free_model() -> None:
    with pytest.raises(ValueError, match=":free"):
        OpenRouterAdapter(model_id="openai/gpt-4o", api_key="dummy-key")


def test_report_separates_api_errors_from_wrong_answers(tmp_path: Path) -> None:
    records = [
        EvalRecord(
            task_id="t1",
            family="bar_chart",
            difficulty="easy",
            model="test-model",
            is_mock=False,
            question="Q1?",
            ground_truth="10",
            raw_response="10",
            predicted_answer="10",
            correct=True,
            cached=False,
            latency_ms=100.0,
            image_path="images/t1.png",
            error=None,
        ),
        EvalRecord(
            task_id="t2",
            family="bar_chart",
            difficulty="medium",
            model="test-model",
            is_mock=False,
            question="Q2?",
            ground_truth="20",
            raw_response="30",
            predicted_answer="30",
            correct=False,
            cached=False,
            latency_ms=100.0,
            image_path="images/t2.png",
            error=None,
        ),
        EvalRecord(
            task_id="t3",
            family="bar_chart",
            difficulty="hard",
            model="test-model",
            is_mock=False,
            question="Q3?",
            ground_truth="30",
            raw_response="",
            predicted_answer="",
            correct=False,
            cached=False,
            latency_ms=100.0,
            image_path="images/t3.png",
            error="HTTP 429 rate limit",
        ),
    ]
    validations = [ValidationResult(task_id=r.task_id, valid=True) for r in records]
    out = generate_html_report(records, validations, tmp_path / "report.html")
    html_text = out.read_text(encoding="utf-8")

    # 1 correct out of 2 answered (50.0% (1/2) · 1 err), NOT 1/3
    assert "50.0% (1/2)" in html_text
    assert "Correct: 1 · Wrong: 1 · API Errors: 1 · Total: 3" in html_text
    assert "<svg" in html_text
    assert "HTTP 429 rate limit" in html_text
