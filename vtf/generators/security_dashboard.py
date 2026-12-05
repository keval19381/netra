"""Seeded synthetic security dashboard (auth log table) generator (easy, medium, hard)."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from vtf.fonts import get_font
from vtf.schema import DIFFICULTIES, Task

IP_POOL = [
    "192.168.1.14",
    "10.0.4.27",
    "172.16.8.91",
    "203.0.113.45",
    "198.51.100.12",
    "45.33.32.156",
    "185.220.101.9",
    "104.21.44.80",
]

USERS = ["admin", "alice", "bob", "svc_backup", "deploy", "root", "analyst"]
SERVICES = ["ssh", "vpn", "sso", "api-gateway", "rdp"]


def _render_security_table(
    out_path: Path,
    title: str,
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    width = 960
    row_h = 34
    header_h = 38
    top_pad = 72
    bottom_pad = 36
    height = max(400, top_pad + header_h + len(rows) * row_h + bottom_pad)

    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    font_title = get_font(20, bold=True)
    font_hdr = get_font(14, bold=True)
    font_cell = get_font(13, bold=False)
    font_badge = get_font(12, bold=True)

    # Top bar
    draw.rectangle([0, 0, width, 54], fill=(15, 23, 42))
    draw.text((28, 15), title, fill=(248, 250, 252), font=font_title)

    table_x0, table_x1 = 28, width - 28
    table_y0 = top_pad
    table_y1 = table_y0 + header_h + len(rows) * row_h

    draw.rectangle([table_x0, table_y0, table_x1, table_y1], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.rectangle([table_x0, table_y0, table_x1, table_y0 + header_h], fill=(226, 232, 240))

    cols = [
        ("Timestamp", 160),
        ("Source IP", 190),
        ("Username", 150),
        ("Service", 140),
        ("Status", 140),
        ("Attempts", 124),
    ]

    x_cursor = table_x0 + 14
    col_xs: List[int] = []
    for col_name, col_w in cols:
        col_xs.append(x_cursor)
        draw.text((x_cursor, table_y0 + 10), col_name, fill=(15, 23, 42), font=font_hdr)
        x_cursor += col_w

    row_boxes: List[List[int]] = []
    for idx, row in enumerate(rows):
        ry0 = table_y0 + header_h + idx * row_h
        ry1 = ry0 + row_h
        if idx % 2 == 1:
            draw.rectangle([table_x0 + 1, ry0, table_x1 - 1, ry1], fill=(248, 250, 252))
        draw.line([(table_x0, ry0), (table_x1, ry0)], fill=(226, 232, 240), width=1)

        vals = [
            str(row["timestamp"]),
            str(row["ip"]),
            str(row["user"]),
            str(row["service"]),
            str(row["status"]),
            str(row["attempts"]),
        ]
        for ci, val in enumerate(vals):
            cx = col_xs[ci]
            cy = ry0 + 9
            if ci == 4:  # Status pill
                if val == "FAILED":
                    bg, fg = (254, 226, 226), (153, 27, 27)
                elif val == "SUCCESS":
                    bg, fg = (220, 252, 231), (22, 101, 52)
                else:
                    bg, fg = (254, 243, 199), (146, 64, 14)
                draw.rounded_rectangle([cx - 4, ry0 + 5, cx + 88, ry1 - 5], radius=6, fill=bg)
                draw.text((cx + 6, ry0 + 9), val, fill=fg, font=font_badge)
            else:
                draw.text((cx, cy), val, fill=(30, 41, 59), font=font_cell)

        row_boxes.append([table_x0, ry0, table_x1, ry1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")

    return {
        "image_width": width,
        "image_height": height,
        "row_boxes": row_boxes,
    }


def _unique_argmax(counts: Dict[str, int]) -> str | None:
    if not counts:
        return None
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
        return None
    if ranked[0][1] <= 0:
        return None
    return ranked[0][0]


def generate_security_dashboard_task(
    seed: int,
    difficulty: str,
    images_dir: Path,
    task_id: str,
) -> Task:
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unsupported difficulty '{difficulty}'")

    rng = random.Random(seed)

    if difficulty == "easy":
        n_rows = rng.choice([6, 7])
        ip_pool = rng.sample(IP_POOL, 3)
        user_pool = rng.sample(USERS, 3)
        statuses = ["FAILED", "SUCCESS"]
    elif difficulty == "medium":
        n_rows = rng.choice([8, 9, 10])
        ip_pool = rng.sample(IP_POOL, 4)
        user_pool = rng.sample(USERS, 4)
        statuses = ["FAILED", "SUCCESS", "BLOCKED"]
    else:
        n_rows = rng.choice([11, 12])
        ip_pool = rng.sample(IP_POOL, 5)
        user_pool = rng.sample(USERS, 4)
        statuses = ["FAILED", "SUCCESS", "BLOCKED"]

    # Bias first IP slightly so argmax questions rarely tie, and guarantee non-zero failed events
    rows: List[Dict[str, object]] = []
    base_minute = rng.randint(10, 40)
    for idx in range(n_rows):
        ip = ip_pool[0] if idx < 2 else rng.choice(ip_pool)
        status = "FAILED" if idx < 2 else rng.choice(statuses)
        attempts = rng.randint(2, 9) if status == "FAILED" else 1
        rows.append(
            {
                "timestamp": f"14:{base_minute + idx:02d}:{rng.randint(10, 59):02d}",
                "ip": ip,
                "user": rng.choice(user_pool),
                "service": rng.choice(SERVICES),
                "status": status,
                "attempts": attempts,
            }
        )
    rng.shuffle(rows)
    # Re-sort chronologically by timestamp for realism
    for idx, r in enumerate(rows):
        r["timestamp"] = f"14:{base_minute + idx:02d}:{rng.randint(10, 59):02d}"

    failed_by_ip = Counter(str(r["ip"]) for r in rows if r["status"] == "FAILED")
    failed_by_user = Counter(str(r["user"]) for r in rows if r["status"] == "FAILED")
    failed_attempts_by_ip: Dict[str, int] = defaultdict(int)
    for r in rows:
        if r["status"] == "FAILED":
            failed_attempts_by_ip[str(r["ip"])] += int(r["attempts"])

    if difficulty == "easy":
        top_ip = _unique_argmax(dict(failed_by_ip))
        q_type = "most_failed_ip" if top_ip else "count_failed_rows"
        if q_type == "most_failed_ip":
            question = "Which source IP address has the most FAILED login rows?"
            answer = str(top_ip)
            q_params = {}
        else:
            question = "How many FAILED login rows appear in the table?"
            answer = str(sum(1 for r in rows if r["status"] == "FAILED"))
            q_params = {}

    elif difficulty == "medium":
        top_user = _unique_argmax(dict(failed_by_user))
        cands = ["distinct_failed_ips", "failed_rows_for_ip"]
        if top_user:
            cands.append("most_failed_user")
        q_type = rng.choice(cands)
        if q_type == "most_failed_user":
            question = "Which username has the most FAILED login rows?"
            answer = str(top_user)
            q_params = {}
        elif q_type == "distinct_failed_ips":
            question = "How many distinct source IP addresses have at least one FAILED row?"
            answer = str(len(failed_by_ip))
            q_params = {}
        else:
            target_ip = rng.choice(list(failed_by_ip.keys()))
            question = f"How many FAILED rows come from source IP {target_ip}?"
            answer = str(failed_by_ip[target_ip])
            q_params = {"ip": target_ip}

    else:  # hard
        top_att_ip = _unique_argmax(dict(failed_attempts_by_ip))
        both_ips = [
            ip
            for ip in ip_pool
            if any(r["ip"] == ip and r["status"] == "FAILED" for r in rows)
            and any(r["ip"] == ip and r["status"] == "SUCCESS" for r in rows)
        ]
        cands = ["failed_attempts_for_ip"]
        if top_att_ip:
            cands.append("highest_failed_attempts_ip")
        if len(both_ips) == 1:
            cands.append("ip_with_both_failed_and_success")
        q_type = rng.choice(cands)
        if q_type == "highest_failed_attempts_ip":
            question = "Which source IP has the highest total Attempts across FAILED rows?"
            answer = str(top_att_ip)
            q_params = {}
        elif q_type == "ip_with_both_failed_and_success":
            question = "Which source IP has both FAILED and SUCCESS rows in the log?"
            answer = str(both_ips[0])
            q_params = {}
        else:
            target_ip = rng.choice(list(failed_attempts_by_ip.keys()))
            question = f"What is the total sum of Attempts on FAILED rows for IP {target_ip}?"
            answer = str(failed_attempts_by_ip[target_ip])
            q_params = {"ip": target_ip}

    title = f"Netra Security Event Log (Seed {seed})"
    out_path = images_dir / f"{task_id}.png"
    render_meta = _render_security_table(out_path, title=title, rows=rows)

    data = {
        "title": title,
        "rows": rows,
        "question_type": q_type,
        "question_params": q_params,
        "render_meta": render_meta,
    }

    return Task(
        id=task_id,
        family="security_dashboard",
        difficulty=difficulty,
        seed=seed,
        question=question,
        answer=answer,
        data=data,
        image_path=f"images/{task_id}.png",
    )
