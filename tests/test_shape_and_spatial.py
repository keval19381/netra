"""Pytest suite for shape_counting and spatial_relations generators and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from run import run_pipeline
from vtf.generators import generate_task
from vtf.schema import DIFFICULTIES, Task
from vtf.validator import validate_task


@pytest.mark.parametrize("family", ["shape_counting", "spatial_relations"])
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_seed_determinism(tmp_path: Path, family: str, difficulty: str) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    t1 = generate_task(family, seed=55, difficulty=difficulty, images_dir=dir_a, task_id="t1")
    t2 = generate_task(family, seed=55, difficulty=difficulty, images_dir=dir_b, task_id="t1")

    assert t1.question == t2.question
    assert t1.answer == t2.answer
    assert t1.data["objects"] == t2.data["objects"]
    assert (dir_a / "t1.png").read_bytes() == (dir_b / "t1.png").read_bytes()


@pytest.mark.parametrize("family", ["shape_counting", "spatial_relations"])
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_validation_passes_generated_tasks(tmp_path: Path, family: str, difficulty: str) -> None:
    images_dir = tmp_path / "images"
    for seed in range(20, 30):
        task = generate_task(family, seed=seed, difficulty=difficulty, images_dir=images_dir)
        vr = validate_task(task, output_dir=tmp_path)
        assert vr.valid, f"Validation failed for {family}/{difficulty} seed={seed}: {vr.reasons}"
        assert vr.recomputed_answer == task.answer


def test_shape_counting_rejects_corrupted_answer_and_overlap(tmp_path: Path) -> None:
    task = generate_task("shape_counting", seed=31, difficulty="easy", images_dir=tmp_path / "images")

    wrong_task = Task(
        id="sc_wrong",
        family="shape_counting",
        difficulty="easy",
        seed=31,
        question=task.question,
        answer="999",
        data=task.data,
        image_path=task.image_path,
    )
    vr = validate_task(wrong_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("Answer mismatch" in r for r in vr.reasons)

    # Inject overlapping bboxes
    overlap_data = dict(task.data)
    objs = [dict(o) for o in task.data["objects"]]
    objs[1]["bbox"] = list(objs[0]["bbox"])
    overlap_data["objects"] = objs
    overlap_task = Task(
        id="sc_overlap",
        family="shape_counting",
        difficulty="easy",
        seed=31,
        question=task.question,
        answer=task.answer,
        data=overlap_data,
        image_path=task.image_path,
    )
    vr2 = validate_task(overlap_task, output_dir=tmp_path)
    assert not vr2.valid
    assert any("overlap" in r.lower() for r in vr2.reasons)


def test_shape_counting_rejects_most_common_tie(tmp_path: Path) -> None:
    task = generate_task("shape_counting", seed=41, difficulty="medium", images_dir=tmp_path / "images")
    objs = [dict(o) for o in task.data["objects"][:2]]
    objs[0]["shape"] = "circle"
    objs[1]["shape"] = "square"
    tie_data = dict(task.data)
    tie_data["objects"] = objs
    tie_data["question_type"] = "most_common_shape"
    tie_data["question_params"] = {}

    tie_task = Task(
        id="sc_tie",
        family="shape_counting",
        difficulty="medium",
        seed=41,
        question="Which shape type appears most often in the image?",
        answer="circle",
        data=tie_data,
        image_path=task.image_path,
    )
    vr = validate_task(tie_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("tie" in r.lower() for r in vr.reasons)


def test_spatial_relations_rejects_ambiguous_separation_and_duplicate_labels(tmp_path: Path) -> None:
    task = generate_task("spatial_relations", seed=61, difficulty="easy", images_dir=tmp_path / "images")

    objs = [dict(o) for o in task.data["objects"]]
    # Force nearly identical X coordinate -> ambiguous left/right
    objs[1]["cx"] = int(objs[0]["cx"]) + 5
    ambig_data = dict(task.data)
    ambig_data["objects"] = objs

    ambig_task = Task(
        id="sr_ambig",
        family="spatial_relations",
        difficulty="easy",
        seed=61,
        question=task.question,
        answer=task.answer,
        data=ambig_data,
        image_path=task.image_path,
    )
    vr = validate_task(ambig_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("ambiguous x separation" in r.lower() for r in vr.reasons)

    # Duplicate labels
    dup_objs = [dict(o) for o in task.data["objects"]]
    dup_objs[1]["label"] = dup_objs[0]["label"]
    dup_data = dict(task.data)
    dup_data["objects"] = dup_objs
    dup_task = Task(
        id="sr_dup",
        family="spatial_relations",
        difficulty="easy",
        seed=61,
        question=task.question,
        answer=task.answer,
        data=dup_data,
        image_path=task.image_path,
    )
    vr2 = validate_task(dup_task, output_dir=tmp_path)
    assert not vr2.valid
    assert any("duplicate" in r.lower() for r in vr2.reasons)


def test_spatial_relations_rejects_unreadable_blank_image(tmp_path: Path) -> None:
    task = generate_task("spatial_relations", seed=71, difficulty="medium", images_dir=tmp_path / "images")
    blank = Image.new("RGB", (840, 560), (255, 255, 255))
    blank.save(tmp_path / task.image_path)
    vr = validate_task(task, output_dir=tmp_path)
    assert not vr.valid
    assert any("blank" in r.lower() or "contrast" in r.lower() for r in vr.reasons)


@pytest.mark.parametrize("family", ["shape_counting", "spatial_relations"])
def test_validator_rejects_visually_equivalent_diamond_shape(tmp_path: Path, family: str) -> None:
    task = generate_task(family, seed=72, difficulty="easy", images_dir=tmp_path / "images")
    objs = [dict(o) for o in task.data["objects"]]
    objs[0]["shape"] = "diamond"
    if "label" in objs[0]:
        objs[0]["label"] = f"{objs[0]['color']} diamond"
    bad_data = dict(task.data)
    bad_data["objects"] = objs
    bad_task = Task(
        id=f"{family}_diamond",
        family=family,
        difficulty="easy",
        seed=72,
        question=task.question,
        answer=task.answer,
        data=bad_data,
        image_path=task.image_path,
    )
    vr = validate_task(bad_task, output_dir=tmp_path)
    assert not vr.valid
    assert any("visually equivalent" in r.lower() for r in vr.reasons)


def test_cross_process_hashseed_determinism(tmp_path: Path) -> None:
    import json
    import os
    import subprocess
    import sys

    code = (
        "import json; from pathlib import Path; "
        "from vtf.generators import generate_task; "
        "t = generate_task('shape_counting', seed=107, difficulty='easy', images_dir=Path(r'%s')); "
        "print(json.dumps({'q': t.question, 'a': t.answer}))"
    ) % str(tmp_path)

    outs = []
    for hs in ("1", "99999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hs
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outs.append(json.loads(res.stdout.strip()))
    assert outs[0] == outs[1]


def test_pipeline_three_families_18_tasks_mock(tmp_path: Path) -> None:
    summary = run_pipeline(
        families=["bar_chart", "shape_counting", "spatial_relations"],
        per_difficulty=2,
        base_seed=500,
        output_dir=tmp_path,
        mock=True,
        gemini_model="gemini-3.5-flash-lite",
        openrouter_model="nvidia/nemotron-3.5-super-vl:free",
        use_cache=True,
    )
    assert summary["valid_tasks"] == 18
    assert summary["rejected_tasks"] == 0
    assert (tmp_path / "report.html").exists()
