"""One-command runner for Visual Task Factory: generate -> validate -> evaluate -> report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from vtf.evaluator import build_adapters, evaluate_tasks
from vtf.generators import generate_task, list_families
from vtf.report import generate_html_report
from vtf.schema import DIFFICULTIES, Task, ValidationResult, write_jsonl
from vtf.validator import validate_task


def run_pipeline(
    families: List[str],
    per_difficulty: int,
    base_seed: int,
    output_dir: Path,
    mock: bool,
    gemini_model: str,
    openrouter_model: str,
    use_cache: bool,
) -> dict:
    images_dir = output_dir / "images"
    cache_dir = output_dir / "cache"
    tasks_path = output_dir / "tasks.jsonl"
    eval_path = output_dir / "eval_results.jsonl"
    report_path = output_dir / "report.html"

    valid_tasks: List[Task] = []
    validations: List[ValidationResult] = []
    seed_cursor = base_seed

    for family in families:
        for difficulty in DIFFICULTIES:
            accepted = 0
            attempts = 0
            max_attempts = per_difficulty * 5
            while accepted < per_difficulty and attempts < max_attempts:
                seed = seed_cursor
                seed_cursor += 1
                attempts += 1
                task_id = f"{family}_{difficulty}_{accepted + 1:03d}_s{seed}"
                task = generate_task(
                    family=family,
                    seed=seed,
                    difficulty=difficulty,
                    images_dir=images_dir,
                    task_id=task_id,
                )
                vr = validate_task(task, output_dir=output_dir)
                validations.append(vr)
                if vr.valid:
                    valid_tasks.append(task)
                    accepted += 1
                else:
                    # Clean up rejected image so images/ matches tasks.jsonl
                    img_file = output_dir / task.image_path
                    if img_file.exists():
                        img_file.unlink()

    write_jsonl(tasks_path, valid_tasks)

    adapters = build_adapters(
        mock=mock,
        gemini_model=gemini_model,
        openrouter_model=openrouter_model,
    )
    eval_records = evaluate_tasks(
        tasks=valid_tasks,
        adapters=adapters,
        output_dir=output_dir,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )
    write_jsonl(eval_path, eval_records)

    generate_html_report(
        records=eval_records,
        validations=validations,
        out_path=report_path,
    )

    rejected = sum(1 for v in validations if not v.valid)
    summary = {
        "families": families,
        "valid_tasks": len(valid_tasks),
        "rejected_tasks": rejected,
        "models": [a.name for a in adapters],
        "is_mock": mock,
        "tasks_path": str(tasks_path),
        "eval_path": str(eval_path),
        "report_path": str(report_path),
        "model_accuracy": {},
    }
    for a in adapters:
        sub = [r for r in eval_records if r.model == a.name]
        errors = sum(1 for r in sub if r.error is not None)
        correct = sum(1 for r in sub if r.error is None and r.correct)
        wrong = len(sub) - errors - correct
        answered = len(sub) - errors
        summary["model_accuracy"][a.name] = {
            "correct": correct,
            "wrong": wrong,
            "api_errors": errors,
            "answered": answered,
            "total": len(sub),
            "accuracy": round(correct / answered, 4) if answered else 0.0,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Netra: Visual Task Factory end-to-end runner")
    parser.add_argument(
        "--families",
        nargs="+",
        default=list_families(),
        help=f"Task families to run (available: {list_families()})",
    )
    parser.add_argument("--per-difficulty", type=int, default=2, help="Tasks per difficulty per family (default: 2 => 18 tasks for 3 families)")
    parser.add_argument("--seed", type=int, default=100, help="Starting random seed")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Run in deterministic mock evaluation mode")
    mode_group.add_argument("--live", action="store_true", help="Run live evaluation using .env API keys")
    parser.add_argument("--gemini-model", default="gemini-3.5-flash-lite", help="Google AI Studio model id")
    parser.add_argument("--openrouter-model", default="nvidia/nemotron-3.5-super-vl:free", help="OpenRouter model id")
    parser.add_argument("--no-cache", action="store_true", help="Disable evaluation response cache")

    args = parser.parse_args()
    use_mock = not args.live

    if use_mock and not args.mock:
        print("[INFO] No --live flag passed; defaulting to --mock evaluation mode.")

    summary = run_pipeline(
        families=args.families,
        per_difficulty=args.per_difficulty,
        base_seed=args.seed,
        output_dir=args.output_dir,
        mock=use_mock,
        gemini_model=args.gemini_model,
        openrouter_model=args.openrouter_model,
        use_cache=not args.no_cache,
    )

    print("\n=== Visual Task Factory Summary ===")
    print(f"Families       : {', '.join(summary['families'])}")
    print(f"Tasks validated: {summary['valid_tasks']} (rejected: {summary['rejected_tasks']})")
    print(f"Mode           : {'MOCK (simulated)' if summary['is_mock'] else 'LIVE API'}")
    for model_name, stats in summary["model_accuracy"].items():
        pct = stats["accuracy"] * 100.0
        print(
            f"  - {model_name}: {pct:.1f}% ({stats['correct']}/{stats['answered']} answered; "
            f"wrong={stats['wrong']}, api_errors={stats['api_errors']}, total={stats['total']})"
        )
    print(f"Tasks JSONL    : {summary['tasks_path']}")
    print(f"Eval JSONL     : {summary['eval_path']}")
    print(f"HTML Report    : {summary['report_path']}")


if __name__ == "__main__":
    main()
