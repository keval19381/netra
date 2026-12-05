"""Seeded synthetic bar chart generator (easy, medium, hard)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from vtf.fonts import get_font
from vtf.schema import DIFFICULTIES, Task

# High-contrast palettes on white background
PALETTES: List[List[Tuple[int, int, int]]] = [
    [(37, 99, 235), (22, 163, 74), (217, 119, 6), (220, 38, 38), (124, 58, 237), (8, 145, 178), (219, 39, 119), (75, 85, 99)],
    [(15, 118, 110), (194, 65, 12), (67, 56, 202), (162, 28, 175), (21, 128, 61), (185, 28, 28), (3, 105, 161), (113, 63, 18)],
    [(30, 64, 175), (4, 120, 87), (180, 83, 9), (153, 27, 27), (91, 33, 182), (14, 116, 144), (190, 24, 93), (55, 65, 81)],
]

CATEGORY_SETS: List[Tuple[str, str, str, List[str]]] = [
    ("Quarterly Output", "Region", "Units", ["North", "South", "East", "West", "Central", "Coastal", "Highland", "Metro"]),
    ("Fruit Inventory", "Fruit", "Boxes", ["Apples", "Bananas", "Cherries", "Dates", "Figs", "Grapes", "Mango", "Pear"]),
    ("Monthly Tickets", "Team", "Tickets", ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Omega"]),
    ("Store Revenue", "Branch", "Score", ["Oak", "Pine", "Maple", "Cedar", "Birch", "Elm", "Ash", "Willow"]),
    ("Course Enrollment", "Subject", "Students", ["Math", "Physics", "Chem", "Biology", "History", "Art", "Music", "Coding"]),
]


def _bboxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _render_bar_chart(
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    categories: List[str],
    values: List[int],
    colors: List[Tuple[int, int, int]],
    y_max: int,
    y_tick_step: int,
    grid_step: int,
    show_bar_labels: bool,
) -> Dict[str, object]:
    width, height = 900, 560
    margin_left, margin_right = 95, 45
    margin_top, margin_bottom = 78, 105

    plot_x0 = margin_left
    plot_y0 = margin_top
    plot_x1 = width - margin_right
    plot_y1 = height - margin_bottom
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = get_font(22, bold=True)
    font_axis = get_font(15, bold=True)
    font_tick = get_font(13, bold=False)
    font_bar_val = get_font(14, bold=True)

    # Title centered
    tb = draw.textbbox((0, 0), title, font=font_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    title_x = (width - tw) // 2
    title_y = 22
    draw.text((title_x, title_y), title, fill=(17, 24, 39), font=font_title)

    # Horizontal gridlines and Y-axis ticks
    y_tick_boxes: List[Tuple[int, int, int, int]] = []
    for val in range(0, y_max + 1, grid_step):
        y_px = int(round(plot_y1 - (val / y_max) * plot_h))
        is_major = (val % y_tick_step == 0)
        line_color = (203, 213, 225) if is_major else (232, 237, 243)
        line_width = 2 if val == 0 else 1
        draw.line([(plot_x0, y_px), (plot_x1, y_px)], fill=line_color, width=line_width)

        if is_major:
            draw.line([(plot_x0 - 6, y_px), (plot_x0, y_px)], fill=(55, 65, 81), width=2)
            lbl = str(val)
            lb = draw.textbbox((0, 0), lbl, font=font_tick)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]
            lx = plot_x0 - 12 - lw
            ly = y_px - lh // 2 - 2
            draw.text((lx, ly), lbl, fill=(31, 41, 55), font=font_tick)
            y_tick_boxes.append((lx, ly, lx + lw, ly + lh))

    # Axes lines
    draw.line([(plot_x0, plot_y0), (plot_x0, plot_y1)], fill=(31, 41, 55), width=2)
    draw.line([(plot_x0, plot_y1), (plot_x1, plot_y1)], fill=(31, 41, 55), width=2)

    # Bars and X-axis category labels
    n = len(categories)
    slot_w = plot_w / n
    bar_w = int(min(78, slot_w * 0.56))
    x_label_boxes: List[Tuple[int, int, int, int]] = []
    bar_boxes: List[Tuple[int, int, int, int]] = []
    min_bar_height_px = plot_h

    for idx, (cat, val) in enumerate(zip(categories, values)):
        cx = plot_x0 + (idx + 0.5) * slot_w
        bx0 = int(round(cx - bar_w / 2))
        bx1 = bx0 + bar_w
        bar_h = int(round((val / y_max) * plot_h))
        by1 = plot_y1
        by0 = by1 - bar_h
        min_bar_height_px = min(min_bar_height_px, bar_h)

        color = colors[idx % len(colors)]
        draw.rectangle([bx0, by0, bx1, by1], fill=color, outline=(31, 41, 55), width=1)
        bar_boxes.append((bx0, by0, bx1, by1))

        if show_bar_labels:
            v_str = str(val)
            vb = draw.textbbox((0, 0), v_str, font=font_bar_val)
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            vx = int(round(cx - vw / 2))
            vy = by0 - vh - 7
            draw.text((vx, vy), v_str, fill=(17, 24, 39), font=font_bar_val)

        # Category label centered under bar
        cb = draw.textbbox((0, 0), cat, font=font_tick)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        cat_x = int(round(cx - cw / 2))
        cat_y = plot_y1 + 12
        draw.text((cat_x, cat_y), cat, fill=(17, 24, 39), font=font_tick)
        x_label_boxes.append((cat_x, cat_y, cat_x + cw, cat_y + ch))

    # Axis titles
    xb = draw.textbbox((0, 0), x_label, font=font_axis)
    xw = xb[2] - xb[0]
    draw.text(((plot_x0 + plot_x1 - xw) // 2, height - 38), x_label, fill=(31, 41, 55), font=font_axis)

    yb = draw.textbbox((0, 0), y_label, font=font_axis)
    yw = yb[2] - yb[0]
    draw.text((max(12, plot_x0 - yw // 2), plot_y0 - 28), y_label, fill=(31, 41, 55), font=font_axis)

    # Check label overlaps and clipping
    label_overlaps = 0
    for i in range(len(x_label_boxes)):
        box_i = x_label_boxes[i]
        if box_i[0] < 0 or box_i[2] > width or box_i[1] < 0 or box_i[3] > height:
            label_overlaps += 1
        for j in range(i + 1, len(x_label_boxes)):
            if _bboxes_overlap(box_i, x_label_boxes[j]):
                label_overlaps += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")

    return {
        "image_width": width,
        "image_height": height,
        "min_bar_height_px": min_bar_height_px,
        "label_overlaps": label_overlaps,
        "x_label_boxes": x_label_boxes,
        "y_tick_boxes": y_tick_boxes,
        "bar_boxes": bar_boxes,
    }


def generate_bar_chart_task(
    seed: int,
    difficulty: str,
    images_dir: Path,
    task_id: str,
) -> Task:
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unsupported difficulty '{difficulty}', expected one of {DIFFICULTIES}")

    rng = random.Random(seed)
    title_base, x_label, y_label, cat_pool = rng.choice(CATEGORY_SETS)
    palette = list(rng.choice(PALETTES))
    rng.shuffle(palette)

    if difficulty == "easy":
        n_bars = rng.choice([3, 4])
        categories = rng.sample(cat_pool[:6], n_bars)
        # Multiples of 10 in [10, 90], strictly distinct
        values = rng.sample(list(range(10, 95, 10)), n_bars)
        show_bar_labels = True
        y_max = 100
        y_tick_step = 10
        grid_step = 10

        q_type = rng.choice(["lookup", "argmax", "argmin"])
        if q_type == "lookup":
            idx = rng.randrange(n_bars)
            question = f"What is the value of {categories[idx]}?"
            answer = str(values[idx])
            q_params = {"target_category": categories[idx]}
        elif q_type == "argmax":
            question = "Which category has the highest value?"
            max_idx = max(range(n_bars), key=lambda i: values[i])
            answer = categories[max_idx]
            q_params = {}
        else:
            question = "Which category has the lowest value?"
            min_idx = min(range(n_bars), key=lambda i: values[i])
            answer = categories[min_idx]
            q_params = {}

    elif difficulty == "medium":
        n_bars = rng.choice([5, 6])
        categories = rng.sample(cat_pool, n_bars)
        # Multiples of 5 in [10, 95], distinct so min gap >= 5
        values = rng.sample(list(range(10, 100, 5)), n_bars)
        show_bar_labels = False
        y_max = 100
        y_tick_step = 10
        grid_step = 5

        q_type = rng.choice(["lookup", "diff_pair", "second_highest"])
        if q_type == "lookup":
            idx = rng.randrange(n_bars)
            question = f"What is the value of {categories[idx]}?"
            answer = str(values[idx])
            q_params = {"target_category": categories[idx]}
        elif q_type == "diff_pair":
            i, j = rng.sample(range(n_bars), 2)
            if values[i] < values[j]:
                i, j = j, i
            question = f"How much greater is {categories[i]} than {categories[j]}?"
            answer = str(values[i] - values[j])
            q_params = {"category_a": categories[i], "category_b": categories[j]}
        else:
            question = "Which category has the second highest value?"
            ranked = sorted(range(n_bars), key=lambda i: values[i], reverse=True)
            answer = categories[ranked[1]]
            q_params = {}

    else:  # hard
        n_bars = rng.choice([6, 7, 8])
        categories = rng.sample(cat_pool, n_bars)
        values = rng.sample(list(range(10, 100, 5)), n_bars)
        show_bar_labels = False
        y_max = 100
        y_tick_step = 10
        grid_step = 5

        # Pick question type; ensure count_above always has a clean margin >= 5
        candidate_types = ["diff_max_min", "sum_pair", "second_lowest", "count_above"]
        q_type = rng.choice(candidate_types)
        if q_type == "count_above":
            valid_thresholds = [
                t for t in range(25, 85, 5)
                if all(abs(v - t) >= 5 for v in values)
                and 1 <= sum(1 for v in values if v > t) < n_bars
            ]
            if not valid_thresholds:
                q_type = "diff_max_min"
            else:
                threshold = rng.choice(valid_thresholds)
                question = f"How many categories have a value strictly greater than {threshold}?"
                answer = str(sum(1 for v in values if v > threshold))
                q_params = {"threshold": threshold}

        if q_type == "diff_max_min":
            question = "What is the difference between the highest and lowest values?"
            answer = str(max(values) - min(values))
            q_params = {}
        elif q_type == "sum_pair":
            i, j = rng.sample(range(n_bars), 2)
            question = f"What is the sum of {categories[i]} and {categories[j]}?"
            answer = str(values[i] + values[j])
            q_params = {"category_a": categories[i], "category_b": categories[j]}
        elif q_type == "second_lowest":
            question = "Which category has the second lowest value?"
            ranked = sorted(range(n_bars), key=lambda i: values[i])
            answer = categories[ranked[1]]
            q_params = {}

    title = f"{title_base} (Seed {seed})"
    filename = f"{task_id}.png"
    out_path = images_dir / filename
    render_meta = _render_bar_chart(
        out_path=out_path,
        title=title,
        x_label=x_label,
        y_label=y_label,
        categories=categories,
        values=values,
        colors=palette,
        y_max=y_max,
        y_tick_step=y_tick_step,
        grid_step=grid_step,
        show_bar_labels=show_bar_labels,
    )

    sorted_vals = sorted(values)
    min_value_gap = min(sorted_vals[k + 1] - sorted_vals[k] for k in range(len(sorted_vals) - 1))

    data = {
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "categories": categories,
        "values": values,
        "show_bar_labels": show_bar_labels,
        "y_max": y_max,
        "y_tick_step": y_tick_step,
        "grid_step": grid_step,
        "question_type": q_type,
        "question_params": q_params,
        "min_value_gap": min_value_gap,
        "render_meta": render_meta,
    }

    return Task(
        id=task_id,
        family="bar_chart",
        difficulty=difficulty,
        seed=seed,
        question=question,
        answer=answer,
        data=data,
        image_path=f"images/{filename}",
    )
