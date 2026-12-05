"""Independent task validation: answer verification, ambiguity detection, and image readability checks."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageStat

from vtf.schema import Task, ValidationResult


def _boxes_overlap(
    a: List[int] | Tuple[int, int, int, int],
    b: List[int] | Tuple[int, int, int, int],
    pad: int = 0,
) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _check_image_readable(image_file: Path, data: dict) -> List[str]:
    reasons: List[str] = []
    if not image_file.exists():
        return [f"Image file missing: {image_file}"]

    try:
        with Image.open(image_file) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < 400 or h < 300:
                reasons.append(f"Image too small: {w}x{h}")

            gray = rgb.convert("L")
            stat = ImageStat.Stat(gray)
            if stat.stddev[0] < 5.0:
                reasons.append(f"Image appears blank or nearly uniform (stddev={stat.stddev[0]:.2f})")

            # Verify bar regions have visible non-background pixels
            render_meta = data.get("render_meta", {})
            for idx, box in enumerate(render_meta.get("bar_boxes", [])):
                bx0, by0, bx1, by1 = [int(v) for v in box]
                if bx0 < 0 or by0 < 0 or bx1 > w or by1 > h or bx1 <= bx0 or by1 <= by0:
                    reasons.append(f"Bar {idx} bounding box out of bounds: {box}")
                    continue
                cx = (bx0 + bx1) // 2
                cy = (by0 + by1) // 2
                r, g, b = rgb.getpixel((cx, cy))
                # Ensure sufficient contrast against white background (255, 255, 255)
                dist = ((255 - r) ** 2 + (255 - g) ** 2 + (255 - b) ** 2) ** 0.5
                if dist < 40:
                    reasons.append(f"Bar {idx} has insufficient contrast against background (dist={dist:.1f})")

            # Verify shape/spatial object centers have visible non-background pixels
            for idx, obj in enumerate(data.get("objects", [])):
                cx, cy = int(obj.get("cx", -1)), int(obj.get("cy", -1))
                if cx < 0 or cy < 0 or cx >= w or cy >= h:
                    reasons.append(f"Object {idx} center out of bounds: ({cx}, {cy})")
                    continue
                r, g, b = rgb.getpixel((cx, cy))
                dist = ((255 - r) ** 2 + (255 - g) ** 2 + (255 - b) ** 2) ** 0.5
                if dist < 40:
                    reasons.append(f"Object {idx} has insufficient contrast at center ({cx}, {cy}) (dist={dist:.1f})")
    except Exception as exc:
        reasons.append(f"Failed to open/read PNG image: {exc}")

    return reasons


def _validate_bar_chart(task: Task) -> Tuple[List[str], Optional[str]]:
    reasons: List[str] = []
    data = task.data
    categories = data.get("categories", [])
    values = data.get("values", [])
    q_type = data.get("question_type", "")
    q_params = data.get("question_params", {})
    show_bar_labels = bool(data.get("show_bar_labels", False))
    grid_step = int(data.get("grid_step", 5))

    if len(categories) < 2 or len(categories) != len(values):
        return ["Invalid categories/values length mismatch"], None

    if len(set(categories)) != len(categories):
        reasons.append("Duplicate category names create ambiguity")

    if any(v <= 0 for v in values):
        reasons.append("Non-positive bar value reduces readability")

    if not show_bar_labels:
        for cat, val in zip(categories, values):
            if val % grid_step != 0:
                reasons.append(f"Unlabeled bar '{cat}'={val} is not aligned to grid_step={grid_step}")

    render_meta = data.get("render_meta", {})
    if render_meta.get("label_overlaps", 0) > 0:
        reasons.append(f"Detected {render_meta['label_overlaps']} overlapping/clipped labels")
    if render_meta.get("min_bar_height_px", 999) < 20:
        reasons.append(f"Bar height too small ({render_meta.get('min_bar_height_px')} px)")

    x_boxes = render_meta.get("x_label_boxes", [])
    for i in range(len(x_boxes)):
        for j in range(i + 1, len(x_boxes)):
            if _boxes_overlap(x_boxes[i], x_boxes[j]):
                reasons.append(f"X-axis labels {i} and {j} overlap")

    cat_to_val = dict(zip(categories, values))
    recomputed: Optional[str] = None

    if q_type == "lookup":
        target = q_params.get("target_category")
        if target not in cat_to_val:
            reasons.append(f"Lookup target '{target}' missing from categories")
        else:
            recomputed = str(cat_to_val[target])

    elif q_type == "argmax":
        max_val = max(values)
        winners = [c for c, v in zip(categories, values) if v == max_val]
        if len(winners) != 1:
            reasons.append(f"Ambiguous argmax tie: {winners}")
        else:
            sorted_vals = sorted(values, reverse=True)
            if len(sorted_vals) >= 2 and (sorted_vals[0] - sorted_vals[1]) < 5:
                reasons.append("Top two bars too close to disambiguate reliably")
            recomputed = winners[0]

    elif q_type == "argmin":
        min_val = min(values)
        winners = [c for c, v in zip(categories, values) if v == min_val]
        if len(winners) != 1:
            reasons.append(f"Ambiguous argmin tie: {winners}")
        else:
            sorted_vals = sorted(values)
            if len(sorted_vals) >= 2 and (sorted_vals[1] - sorted_vals[0]) < 5:
                reasons.append("Bottom two bars too close to disambiguate reliably")
            recomputed = winners[0]

    elif q_type == "second_highest":
        sorted_pairs = sorted(zip(categories, values), key=lambda kv: kv[1], reverse=True)
        if len(sorted_pairs) < 2:
            reasons.append("Need at least 2 bars for second_highest")
        else:
            if sorted_pairs[0][1] == sorted_pairs[1][1]:
                reasons.append("Tie for highest value makes second_highest ambiguous")
            if len(sorted_pairs) >= 3 and sorted_pairs[1][1] == sorted_pairs[2][1]:
                reasons.append("Tie for second_highest value makes answer ambiguous")
            if not show_bar_labels:
                if (sorted_pairs[0][1] - sorted_pairs[1][1]) < 5 or (
                    len(sorted_pairs) >= 3 and (sorted_pairs[1][1] - sorted_pairs[2][1]) < 5
                ):
                    reasons.append("Gap around second_highest < 5 units without bar labels")
            recomputed = sorted_pairs[1][0]

    elif q_type == "second_lowest":
        sorted_pairs = sorted(zip(categories, values), key=lambda kv: kv[1])
        if len(sorted_pairs) < 2:
            reasons.append("Need at least 2 bars for second_lowest")
        else:
            if sorted_pairs[0][1] == sorted_pairs[1][1]:
                reasons.append("Tie for lowest value makes second_lowest ambiguous")
            if len(sorted_pairs) >= 3 and sorted_pairs[1][1] == sorted_pairs[2][1]:
                reasons.append("Tie for second_lowest value makes answer ambiguous")
            if not show_bar_labels:
                if (sorted_pairs[1][1] - sorted_pairs[0][1]) < 5 or (
                    len(sorted_pairs) >= 3 and (sorted_pairs[2][1] - sorted_pairs[1][1]) < 5
                ):
                    reasons.append("Gap around second_lowest < 5 units without bar labels")
            recomputed = sorted_pairs[1][0]

    elif q_type == "diff_pair":
        a = q_params.get("category_a")
        b = q_params.get("category_b")
        if a not in cat_to_val or b not in cat_to_val:
            reasons.append("Missing category in diff_pair")
        else:
            recomputed = str(cat_to_val[a] - cat_to_val[b])

    elif q_type == "diff_max_min":
        recomputed = str(max(values) - min(values))

    elif q_type == "sum_pair":
        a = q_params.get("category_a")
        b = q_params.get("category_b")
        if a not in cat_to_val or b not in cat_to_val:
            reasons.append("Missing category in sum_pair")
        else:
            recomputed = str(cat_to_val[a] + cat_to_val[b])

    elif q_type == "count_above":
        threshold = q_params.get("threshold")
        if threshold is None:
            reasons.append("Missing threshold in count_above")
        else:
            for cat, val in zip(categories, values):
                if abs(val - threshold) < 5:
                    reasons.append(f"Bar '{cat}'={val} is too close to threshold={threshold} (<5)")
            recomputed = str(sum(1 for v in values if v > threshold))

    else:
        reasons.append(f"Unknown bar_chart question_type: '{q_type}'")

    if recomputed is not None and recomputed != str(task.answer):
        reasons.append(f"Answer mismatch: stored='{task.answer}', recomputed='{recomputed}'")

    return reasons, recomputed


CANONICAL_SHAPES = {"circle", "square", "triangle", "star", "hexagon"}
AMBIGUOUS_EQUIVALENT_SHAPES = {"diamond"}  # 1:1 diamond is visually equivalent to a rotated square


def _check_distinct_shape_classes(objects: List[dict]) -> List[str]:
    reasons: List[str] = []
    for idx, obj in enumerate(objects):
        shape = str(obj.get("shape", ""))
        if shape in AMBIGUOUS_EQUIVALENT_SHAPES:
            reasons.append(
                f"Object {idx} uses visually equivalent shape class '{shape}' (ambiguous rotated square)"
            )
        elif shape not in CANONICAL_SHAPES:
            reasons.append(f"Object {idx} uses unrecognized shape class '{shape}'")
    return reasons


def _check_objects_geometry(objects: List[dict], width: int, height: int, min_pad: int = 4) -> List[str]:
    reasons: List[str] = []
    if not objects:
        return ["No objects present in task data"]

    bboxes: List[List[int]] = []
    for idx, obj in enumerate(objects):
        bbox = obj.get("bbox")
        if not bbox or len(bbox) != 4:
            reasons.append(f"Object {idx} missing valid bbox")
            continue
        x0, y0, x1, y1 = [int(v) for v in bbox]
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
            reasons.append(f"Object {idx} bbox out of canvas bounds: {bbox}")
        if (x1 - x0) < 20 or (y1 - y0) < 20:
            reasons.append(f"Object {idx} too small to read reliably: {bbox}")
        bboxes.append([x0, y0, x1, y1])

    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if _boxes_overlap(bboxes[i], bboxes[j], pad=min_pad):
                reasons.append(f"Objects {i} and {j} overlap or are too close ({bboxes[i]} vs {bboxes[j]})")
    return reasons


def _validate_shape_counting(task: Task) -> Tuple[List[str], Optional[str]]:
    reasons: List[str] = []
    data = task.data
    objects = data.get("objects", [])
    meta = data.get("render_meta", {})
    reasons.extend(_check_distinct_shape_classes(objects))
    reasons.extend(
        _check_objects_geometry(
            objects,
            int(meta.get("image_width", 840)),
            int(meta.get("image_height", 560)),
            min_pad=4,
        )
    )

    q_type = data.get("question_type", "")
    q_params = data.get("question_params", {})
    recomputed: Optional[str] = None

    if q_type == "count_shape":
        target = q_params.get("shape")
        recomputed = str(sum(1 for o in objects if o.get("shape") == target))
    elif q_type == "count_color":
        target = q_params.get("color")
        recomputed = str(sum(1 for o in objects if o.get("color") == target))
    elif q_type == "count_color_shape":
        tc = q_params.get("color")
        ts = q_params.get("shape")
        recomputed = str(sum(1 for o in objects if o.get("color") == tc and o.get("shape") == ts))
    elif q_type == "most_common_shape":
        counts: dict[str, int] = {}
        for o in objects:
            s = str(o.get("shape", ""))
            counts[s] = counts.get(s, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
            reasons.append(f"Ambiguous tie for most_common_shape: {ranked[:2]}")
        elif ranked:
            recomputed = ranked[0][0]
    elif q_type == "diff_shapes":
        sa = q_params.get("shape_a")
        sb = q_params.get("shape_b")
        ca = sum(1 for o in objects if o.get("shape") == sa)
        cb = sum(1 for o in objects if o.get("shape") == sb)
        if ca <= cb:
            reasons.append(f"Expected count({sa}) > count({sb}), got {ca} <= {cb}")
        recomputed = str(ca - cb)
    elif q_type == "color_not_shape":
        tc = q_params.get("color")
        ex = q_params.get("excluded_shape")
        recomputed = str(sum(1 for o in objects if o.get("color") == tc and o.get("shape") != ex))
    else:
        reasons.append(f"Unknown shape_counting question_type: '{q_type}'")

    if recomputed is not None and recomputed != str(task.answer):
        reasons.append(f"Answer mismatch: stored='{task.answer}', recomputed='{recomputed}'")

    return reasons, recomputed


def _validate_spatial_relations(task: Task) -> Tuple[List[str], Optional[str]]:
    reasons: List[str] = []
    data = task.data
    objects = data.get("objects", [])
    meta = data.get("render_meta", {})
    reasons.extend(_check_distinct_shape_classes(objects))
    reasons.extend(
        _check_objects_geometry(
            objects,
            int(meta.get("image_width", 840)),
            int(meta.get("image_height", 560)),
            min_pad=6,
        )
    )

    labels = [str(o.get("label", "")) for o in objects]
    if len(set(labels)) != len(labels):
        reasons.append("Duplicate object labels create ambiguous spatial references")
    by_label = {str(o.get("label", "")): o for o in objects}

    # Check pairwise axis separation to ensure unambiguous left/right/above/below
    min_sep = 25
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            dx = abs(int(objects[i]["cx"]) - int(objects[j]["cx"]))
            dy = abs(int(objects[i]["cy"]) - int(objects[j]["cy"]))
            if dx < min_sep:
                reasons.append(f"Objects '{labels[i]}' and '{labels[j]}' have ambiguous X separation ({dx}px < {min_sep}px)")
            if dy < min_sep:
                reasons.append(f"Objects '{labels[i]}' and '{labels[j]}' have ambiguous Y separation ({dy}px < {min_sep}px)")

    q_type = data.get("question_type", "")
    q_params = data.get("question_params", {})
    recomputed: Optional[str] = None

    if q_type == "left_or_right":
        subj = by_label.get(str(q_params.get("subject")))
        anch = by_label.get(str(q_params.get("anchor")))
        if not subj or not anch:
            reasons.append("Missing subject or anchor in left_or_right")
        else:
            recomputed = "left" if int(subj["cx"]) < int(anch["cx"]) else "right"
    elif q_type == "above_or_below":
        subj = by_label.get(str(q_params.get("subject")))
        anch = by_label.get(str(q_params.get("anchor")))
        if not subj or not anch:
            reasons.append("Missing subject or anchor in above_or_below")
        else:
            recomputed = "above" if int(subj["cy"]) < int(anch["cy"]) else "below"
    elif q_type == "farthest_left":
        recomputed = str(min(objects, key=lambda o: int(o["cx"]))["label"])
    elif q_type == "farthest_right":
        recomputed = str(max(objects, key=lambda o: int(o["cx"]))["label"])
    elif q_type == "topmost":
        recomputed = str(min(objects, key=lambda o: int(o["cy"]))["label"])
    elif q_type == "bottommost":
        recomputed = str(max(objects, key=lambda o: int(o["cy"]))["label"])
    elif q_type == "count_right_of":
        anch = by_label.get(str(q_params.get("anchor")))
        if not anch:
            reasons.append("Missing anchor in count_right_of")
        else:
            recomputed = str(sum(1 for o in objects if int(o["cx"]) > int(anch["cx"])))
    elif q_type == "count_above_and_left_of":
        anch = by_label.get(str(q_params.get("anchor")))
        if not anch:
            reasons.append("Missing anchor in count_above_and_left_of")
        else:
            recomputed = str(
                sum(1 for o in objects if int(o["cy"]) < int(anch["cy"]) and int(o["cx"]) < int(anch["cx"]))
            )
    elif q_type == "farthest_right_below":
        anch = by_label.get(str(q_params.get("anchor")))
        if not anch:
            reasons.append("Missing anchor in farthest_right_below")
        else:
            cands = [o for o in objects if o["label"] != anch["label"] and int(o["cy"]) > int(anch["cy"])]
            if not cands:
                reasons.append("No candidate objects below anchor in farthest_right_below")
            else:
                recomputed = str(max(cands, key=lambda o: int(o["cx"]))["label"])
    else:
        reasons.append(f"Unknown spatial_relations question_type: '{q_type}'")

    if recomputed is not None and recomputed != str(task.answer):
        reasons.append(f"Answer mismatch: stored='{task.answer}', recomputed='{recomputed}'")

    return reasons, recomputed


def _validate_security_dashboard(task: Task) -> Tuple[List[str], Optional[str]]:
    reasons: List[str] = []
    data = task.data
    rows = data.get("rows", [])
    if not rows:
        return ["No log rows present in security_dashboard task"], None

    meta = data.get("render_meta", {})
    w = int(meta.get("image_width", 960))
    h = int(meta.get("image_height", 400))
    row_boxes = meta.get("row_boxes", [])
    for idx, box in enumerate(row_boxes):
        if len(box) != 4 or box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h:
            reasons.append(f"Row {idx} bounding box out of bounds: {box}")

    q_type = data.get("question_type", "")
    q_params = data.get("question_params", {})
    recomputed: Optional[str] = None

    failed_rows = [r for r in rows if r.get("status") == "FAILED"]

    if q_type == "count_failed_rows":
        recomputed = str(len(failed_rows))
    elif q_type == "most_failed_ip":
        counts: dict[str, int] = {}
        for r in failed_rows:
            ip = str(r.get("ip", ""))
            counts[ip] = counts.get(ip, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            reasons.append("No FAILED rows found for most_failed_ip")
        elif len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
            reasons.append(f"Ambiguous tie in most_failed_ip: {ranked[:2]}")
        else:
            recomputed = ranked[0][0]
    elif q_type == "most_failed_user":
        counts = {}
        for r in failed_rows:
            u = str(r.get("user", ""))
            counts[u] = counts.get(u, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            reasons.append("No FAILED rows found for most_failed_user")
        elif len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
            reasons.append(f"Ambiguous tie in most_failed_user: {ranked[:2]}")
        else:
            recomputed = ranked[0][0]
    elif q_type == "distinct_failed_ips":
        recomputed = str(len({str(r.get("ip", "")) for r in failed_rows}))
    elif q_type == "failed_rows_for_ip":
        ip = str(q_params.get("ip", ""))
        recomputed = str(sum(1 for r in failed_rows if str(r.get("ip")) == ip))
    elif q_type == "highest_failed_attempts_ip":
        totals: dict[str, int] = {}
        for r in failed_rows:
            ip = str(r.get("ip", ""))
            totals[ip] = totals.get(ip, 0) + int(r.get("attempts", 0))
        ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            reasons.append("No FAILED rows found for highest_failed_attempts_ip")
        elif len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
            reasons.append(f"Ambiguous tie in highest_failed_attempts_ip: {ranked[:2]}")
        else:
            recomputed = ranked[0][0]
    elif q_type == "failed_attempts_for_ip":
        ip = str(q_params.get("ip", ""))
        recomputed = str(sum(int(r.get("attempts", 0)) for r in failed_rows if str(r.get("ip")) == ip))
    elif q_type == "ip_with_both_failed_and_success":
        all_ips = {str(r.get("ip", "")) for r in rows}
        matches = sorted(
            ip
            for ip in all_ips
            if any(str(r.get("ip")) == ip and r.get("status") == "FAILED" for r in rows)
            and any(str(r.get("ip")) == ip and r.get("status") == "SUCCESS" for r in rows)
        )
        if len(matches) != 1:
            reasons.append(f"Ambiguous ip_with_both_failed_and_success matches: {matches}")
        else:
            recomputed = matches[0]
    else:
        reasons.append(f"Unknown security_dashboard question_type: '{q_type}'")

    if recomputed is not None and recomputed != str(task.answer):
        reasons.append(f"Answer mismatch: stored='{task.answer}', recomputed='{recomputed}'")

    return reasons, recomputed


def validate_task(task: Task, output_dir: Path) -> ValidationResult:
    reasons: List[str] = []
    recomputed: Optional[str] = None

    if not task.question.strip():
        reasons.append("Empty question")
    if not str(task.answer).strip():
        reasons.append("Empty answer")

    image_file = output_dir / task.image_path
    reasons.extend(_check_image_readable(image_file, task.data))

    if task.family == "bar_chart":
        fam_reasons, recomputed = _validate_bar_chart(task)
        reasons.extend(fam_reasons)
    elif task.family == "shape_counting":
        fam_reasons, recomputed = _validate_shape_counting(task)
        reasons.extend(fam_reasons)
    elif task.family == "spatial_relations":
        fam_reasons, recomputed = _validate_spatial_relations(task)
        reasons.extend(fam_reasons)
    elif task.family == "security_dashboard":
        fam_reasons, recomputed = _validate_security_dashboard(task)
        reasons.extend(fam_reasons)
    else:
        reasons.append(f"No validator implemented for family '{task.family}'")

    return ValidationResult(
        task_id=task.id,
        valid=(len(reasons) == 0),
        reasons=reasons,
        recomputed_answer=recomputed,
    )
