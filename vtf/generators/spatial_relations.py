"""Seeded synthetic spatial relations generator (easy, medium, hard)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from vtf.fonts import get_font
from vtf.generators.shape_counting import COLORS, draw_shape
from vtf.schema import DIFFICULTIES, Task

SPATIAL_SHAPES = ("circle", "square", "triangle", "star", "hexagon")


def _min_axis_margin(val: int, others: List[int]) -> int:
    if not others:
        return 999
    return min(abs(val - o) for o in others)


def _place_distinct_spatial(
    rng: random.Random,
    count: int,
    radius: int,
    width: int,
    height: int,
    min_center_dist: int,
    min_axis_sep: int,
) -> List[Tuple[int, int]]:
    margin_x = 70
    top_y = 95
    bottom_y = height - 60

    x_min = margin_x + radius
    x_max = width - margin_x - radius
    y_min = top_y + radius
    y_max = bottom_y - radius

    slot_w = (x_max - x_min) / count
    slot_h = (y_max - y_min) / count

    xs: List[int] = []
    ys: List[int] = []
    for i in range(count):
        # Place within the inner 40% of each slot so adjacent slots always have > 50% slot separation
        sx0 = x_min + i * slot_w + slot_w * 0.30
        sx1 = x_min + i * slot_w + slot_w * 0.70
        xs.append(rng.randint(int(round(sx0)), max(int(round(sx0)), int(round(sx1)))))

        sy0 = y_min + i * slot_h + slot_h * 0.30
        sy1 = y_min + i * slot_h + slot_h * 0.70
        ys.append(rng.randint(int(round(sy0)), max(int(round(sy0)), int(round(sy1)))))

    rng.shuffle(xs)
    rng.shuffle(ys)
    return list(zip(xs, ys))


def generate_spatial_relations_task(
    seed: int,
    difficulty: str,
    images_dir: Path,
    task_id: str,
) -> Task:
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unsupported difficulty '{difficulty}'")

    rng = random.Random(seed)
    width, height = 840, 560

    if difficulty == "easy":
        n_objects = rng.choice([2, 3])
        radius = 36
        min_axis_sep = 70
        min_center_dist = 130
    elif difficulty == "medium":
        n_objects = rng.choice([4, 5])
        radius = 30
        min_axis_sep = 48
        min_center_dist = 105
    else:
        n_objects = rng.choice([6, 7])
        radius = 25
        min_axis_sep = 38
        min_center_dist = 88

    # Unique (color, shape) label for every object so references are 100% unambiguous
    all_pairs = [(c, s) for c in COLORS.keys() for s in SPATIAL_SHAPES]
    chosen_pairs = rng.sample(all_pairs, n_objects)
    coords = _place_distinct_spatial(
        rng=rng,
        count=n_objects,
        radius=radius,
        width=width,
        height=height,
        min_center_dist=min_center_dist,
        min_axis_sep=min_axis_sep,
    )

    objects: List[Dict[str, object]] = []
    for idx, ((color, shape), (cx, cy)) in enumerate(zip(chosen_pairs, coords)):
        objects.append(
            {
                "id": f"obj_{idx}",
                "label": f"{color} {shape}",
                "color": color,
                "shape": shape,
                "cx": cx,
                "cy": cy,
                "radius": radius,
            }
        )

    if difficulty == "easy":
        a, b = rng.sample(objects, 2)
        q_type = rng.choice(["left_or_right", "above_or_below"])
        if q_type == "left_or_right":
            question = f"Is the {a['label']} to the left of or to the right of the {b['label']}?"
            answer = "left" if int(a["cx"]) < int(b["cx"]) else "right"
        else:
            question = f"Is the {a['label']} above or below the {b['label']}?"
            answer = "above" if int(a["cy"]) < int(b["cy"]) else "below"
        q_params = {"subject": a["label"], "anchor": b["label"]}

    elif difficulty == "medium":
        q_type = rng.choice(["farthest_left", "farthest_right", "topmost", "bottommost"])
        if q_type == "farthest_left":
            question = "Which object is farthest to the left? (Answer as '<color> <shape>')"
            best = min(objects, key=lambda o: int(o["cx"]))
        elif q_type == "farthest_right":
            question = "Which object is farthest to the right? (Answer as '<color> <shape>')"
            best = max(objects, key=lambda o: int(o["cx"]))
        elif q_type == "topmost":
            question = "Which object is highest (closest to the top)? (Answer as '<color> <shape>')"
            best = min(objects, key=lambda o: int(o["cy"]))
        else:
            question = "Which object is lowest (closest to the bottom)? (Answer as '<color> <shape>')"
            best = max(objects, key=lambda o: int(o["cy"]))
        answer = str(best["label"])
        q_params = {}

    else:  # hard
        # Pick an interior anchor when possible for quadrant questions
        ordered_x = sorted(objects, key=lambda o: int(o["cx"]))
        anchor = rng.choice(ordered_x[1:-1])
        q_type = rng.choice(["count_right_of", "count_above_and_left_of", "farthest_right_below"])
        if q_type == "farthest_right_below":
            below_cands = [o for o in objects if o["label"] != anchor["label"] and int(o["cy"]) > int(anchor["cy"])]
            if not below_cands:
                q_type = "count_right_of"
            else:
                best = max(below_cands, key=lambda o: int(o["cx"]))
                question = (
                    f"Among the objects below the {anchor['label']}, which one is farthest to the right? "
                    f"(Answer as '<color> <shape>')"
                )
                answer = str(best["label"])
                q_params = {"anchor": anchor["label"]}

        if q_type == "count_right_of":
            question = f"How many objects are to the right of the {anchor['label']}?"
            answer = str(sum(1 for o in objects if int(o["cx"]) > int(anchor["cx"])))
            q_params = {"anchor": anchor["label"]}
        elif q_type == "count_above_and_left_of":
            question = f"How many objects are both above and to the left of the {anchor['label']}?"
            answer = str(
                sum(
                    1
                    for o in objects
                    if int(o["cy"]) < int(anchor["cy"]) and int(o["cx"]) < int(anchor["cx"])
                )
            )
            q_params = {"anchor": anchor["label"]}

    # Render PNG
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_title = get_font(20, bold=True)
    title = f"Spatial Relations Scene (Seed {seed})"
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((width - (tb[2] - tb[0])) // 2, 18), title, fill=(17, 24, 39), font=font_title)
    draw.rectangle([28, 60, width - 28, height - 24], outline=(203, 213, 225), width=2)

    for obj in objects:
        bbox = draw_shape(
            draw,
            shape=str(obj["shape"]),
            cx=int(obj["cx"]),
            cy=int(obj["cy"]),
            radius=int(obj["radius"]),
            fill=COLORS[str(obj["color"])],
        )
        obj["bbox"] = list(bbox)

    out_path = images_dir / f"{task_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")

    data = {
        "title": title,
        "objects": objects,
        "question_type": q_type,
        "question_params": q_params,
        "render_meta": {
            "image_width": width,
            "image_height": height,
            "min_axis_sep_px": min_axis_sep,
        },
    }

    return Task(
        id=task_id,
        family="spatial_relations",
        difficulty=difficulty,
        seed=seed,
        question=question,
        answer=answer,
        data=data,
        image_path=f"images/{task_id}.png",
    )
