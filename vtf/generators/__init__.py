"""Task generator registry."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

from vtf.schema import Task
from vtf.generators.bar_chart import generate_bar_chart_task
from vtf.generators.security_dashboard import generate_security_dashboard_task
from vtf.generators.shape_counting import generate_shape_counting_task
from vtf.generators.spatial_relations import generate_spatial_relations_task

GeneratorFn = Callable[[int, str, Path, str], Task]

GENERATORS: Dict[str, GeneratorFn] = {
    "bar_chart": generate_bar_chart_task,
    "shape_counting": generate_shape_counting_task,
    "spatial_relations": generate_spatial_relations_task,
    "security_dashboard": generate_security_dashboard_task,
}


def list_families() -> list[str]:
    return list(GENERATORS.keys())


def generate_task(
    family: str,
    seed: int,
    difficulty: str,
    images_dir: Path,
    task_id: str | None = None,
) -> Task:
    if family not in GENERATORS:
        raise ValueError(f"Unknown task family '{family}'. Available: {list_families()}")
    resolved_id = task_id or f"{family}_{difficulty}_{seed:04d}"
    return GENERATORS[family](seed, difficulty, images_dir, resolved_id)
