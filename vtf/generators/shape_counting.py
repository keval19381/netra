"""Seeded synthetic shape counting generator (easy, medium, hard)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from vtf.fonts import get_font
from vtf.schema import DIFFICULTIES, Task

COLORS: Dict[str, Tuple[int, int, int]] = {
    "red": (220, 38, 38),
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "orange": (234, 88, 12),
    "purple": (124, 58, 237),
}

SHAPES = ("circle", "square", "triangle", "star")


def draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    cx: int,
    cy: int,
    radius: int,
    fill: Tuple[int, int, int],
) -> Tuple[int, int, int, int]:
    outline = (17, 24, 39)
    if shape == "circle":
        bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
        draw.ellipse(bbox, fill=fill, outline=outline, width=2)
        return bbox
    if shape == "square":
        r = int(radius * 0.9)
        bbox = (cx - r, cy - r, cx + r, cy + r)
        draw.rectangle(bbox, fill=fill, outline=outline, width=2)
        return bbox
    if shape == "triangle":
        pts = [
            (cx, cy - radius),
            (cx - radius, cy + int(radius * 0.85)),
            (cx + radius, cy + int(radius * 0.85)),
        ]
        draw.polygon(pts, fill=fill, outline=outline, width=2)
        return (cx - radius, cy - radius, cx + radius, cy + int(radius * 0.85))
    if shape == "hexagon":
        pts = [
            (
                int(round(cx + radius * math.cos(i * math.pi / 3))),
                int(round(cy + radius * math.sin(i * math.pi / 3))),
            )
            for i in range(6)
        ]
        draw.polygon(pts, fill=fill, outline=outline, width=2)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))
    if shape == "star":
        pts = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = radius if i % 2 == 0 else int(radius * 0.45)
            pts.append((int(round(cx + r * math.cos(angle))), int(round(cy + r * math.sin(angle)))))
        draw.polygon(pts, fill=fill, outline=outline, width=2)
        return (cx - radius, cy - radius, cx + radius, cy + radius)
    raise ValueError(f"Unsupported shape: {shape}")


def _place_non_overlapping(
    rng: random.Random,
    count: int,
    radius_range: Tuple[int, int],
    width: int,
    height: int,
    min_gap: int = 16,
) -> List[Tuple[int, int, int]]:
    margin_x = 55
    top_y = 80
    bottom_y = height - 45
    placed: List[Tuple[int, int, int]] = []

    for _ in range(count):
        placed_one = False
        for _attempt in range(500):
            r = rng.randint(radius_range[0], radius_range[1])
            cx = rng.randint(margin_x + r, width - margin_x - r)
            cy = rng.randint(top_y + r, bottom_y - r)
            if all(
                abs(cx - ox) >= (r + orad + min_gap) or abs(cy - oy) >= (r + orad + min_gap)
                for ox, oy, orad in placed
            ):
                placed.append((cx, cy, r))
                placed_one = True
                break
        if not placed_one:
            raise RuntimeError("Failed to place non-overlapping shapes within attempt budget")
    return placed


def generate_shape_counting_task(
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
        n_objects = rng.randint(4, 6)
        shape_pool = rng.sample(SHAPES, 2)
        color_pool = rng.sample(list(COLORS.keys()), 2)
        radius_range = (34, 42)
    elif difficulty == "medium":
        n_objects = rng.randint(7, 10)
        shape_pool = rng.sample(SHAPES, 3)
        color_pool = rng.sample(list(COLORS.keys()), 3)
        radius_range = (26, 33)
    else:
        n_objects = rng.randint(11, 14)
        shape_pool = list(SHAPES)
        color_pool = rng.sample(list(COLORS.keys()), 4)
        radius_range = (21, 27)

    coords = _place_non_overlapping(rng, n_objects, radius_range, width, height, min_gap=16)

    objects: List[Dict[str, object]] = []
    for idx, (cx, cy, r) in enumerate(coords):
        shape = rng.choice(shape_pool)
        color = rng.choice(color_pool)
        objects.append(
            {
                "id": f"obj_{idx}",
                "shape": shape,
                "color": color,
                "cx": cx,
                "cy": cy,
                "radius": r,
            }
        )

    # Guarantee non-empty / unambiguous target for chosen question
    if difficulty == "easy":
        q_type = rng.choice(["count_shape", "count_color"])
        if q_type == "count_shape":
            target_shape = rng.choice(sorted({str(o["shape"]) for o in objects}))
            question = f"How many {target_shape}s are in the image?"
            answer = str(sum(1 for o in objects if o["shape"] == target_shape))
            q_params = {"shape": target_shape}
        else:
            target_color = rng.choice(sorted({str(o["color"]) for o in objects}))
            question = f"How many {target_color} shapes are in the image?"
            answer = str(sum(1 for o in objects if o["color"] == target_color))
            q_params = {"color": target_color}

    elif difficulty == "medium":
        shape_counts: Dict[str, int] = {}
        for o in objects:
            s = str(o["shape"])
            shape_counts[s] = shape_counts.get(s, 0) + 1
        sorted_counts = sorted(shape_counts.items(), key=lambda kv: kv[1], reverse=True)
        can_argmax = len(sorted_counts) >= 2 and sorted_counts[0][1] > sorted_counts[1][1]

        q_type = rng.choice(["count_color_shape", "most_common_shape"] if can_argmax else ["count_color_shape"])
        if q_type == "most_common_shape":
            question = "Which shape type appears most often in the image?"
            answer = sorted_counts[0][0]
            q_params = {}
        else:
            chosen = rng.choice(objects)
            target_color = str(chosen["color"])
            target_shape = str(chosen["shape"])
            question = f"How many {target_color} {target_shape}s are in the image?"
            answer = str(
                sum(1 for o in objects if o["color"] == target_color and o["shape"] == target_shape)
            )
            q_params = {"color": target_color, "shape": target_shape}

    else:  # hard
        shape_counts = {s: sum(1 for o in objects if o["shape"] == s) for s in shape_pool}
        pairs = [
            (s1, s2)
            for s1 in shape_pool
            for s2 in shape_pool
            if s1 != s2 and shape_counts[s1] > shape_counts[s2]
        ]
        q_type = rng.choice(["diff_shapes", "color_not_shape"] if pairs else ["color_not_shape"])
        if q_type == "diff_shapes":
            s1, s2 = rng.choice(pairs)
            question = f"How many more {s1}s are there than {s2}s?"
            answer = str(shape_counts[s1] - shape_counts[s2])
            q_params = {"shape_a": s1, "shape_b": s2}
        else:
            target_color = rng.choice(sorted({str(o["color"]) for o in objects}))
            excluded_shape = rng.choice(shape_pool)
            question = f"How many {target_color} shapes are NOT {excluded_shape}s?"
            answer = str(
                sum(1 for o in objects if o["color"] == target_color and o["shape"] != excluded_shape)
            )
            q_params = {"color": target_color, "excluded_shape": excluded_shape}

    # Render PNG
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_title = get_font(20, bold=True)
    title = f"Shape Counting Canvas (Seed {seed})"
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
            "min_gap_px": 16,
        },
    }

    return Task(
        id=task_id,
        family="shape_counting",
        difficulty=difficulty,
        seed=seed,
        question=question,
        answer=answer,
        data=data,
        image_path=f"images/{task_id}.png",
    )
