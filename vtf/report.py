"""HTML evaluation report generator with SVG accuracy chart and separate API error accounting."""

from __future__ import annotations

import html
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from vtf.schema import DIFFICULTIES, EvalRecord, ValidationResult


def _stats(sub: List[EvalRecord]) -> Tuple[int, int, int, int]:
    """Return (correct, wrong, api_errors, total)."""
    total = len(sub)
    errors = sum(1 for r in sub if r.error is not None)
    correct = sum(1 for r in sub if r.error is None and r.correct)
    wrong = total - errors - correct
    return correct, wrong, errors, total


def _fmt_cell(stats: Tuple[int, int, int, int]) -> str:
    correct, wrong, errors, total = stats
    if total == 0:
        return "—"
    answered = total - errors
    if answered == 0:
        return f"0.0% (0/0, {errors} API err)"
    pct = 100.0 * correct / answered
    base = f"{pct:.1f}% ({correct}/{answered})"
    if errors > 0:
        return f"{base} · {errors} err"
    return base


def _acc_color(stats: Tuple[int, int, int, int]) -> str:
    correct, _, errors, total = stats
    answered = total - errors
    if answered <= 0:
        return "#6b7280"
    ratio = correct / answered
    if ratio >= 0.8:
        return "#15803d"
    if ratio >= 0.5:
        return "#b45309"
    return "#b91c1c"


def _render_svg_chart(
    families: List[str],
    models: List[str],
    by_family_model: Dict[Tuple[str, str], Tuple[int, int, int, int]],
    by_model: Dict[str, Tuple[int, int, int, int]],
) -> str:
    if not models or not families:
        return ""

    palette = ["#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed"]
    groups = ["overall"] + families
    width = 860
    height = 300
    ml, mr, mt, mb = 60, 24, 46, 56
    pw = width - ml - mr
    ph = height - mt - mb

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#fff;border:1px solid #e2e8f0;border-radius:10px;display:block;margin-bottom:18px;" xmlns="http://www.w3.org/2000/svg">'
    ]
    parts.append(
        '<text x="20" y="26" font-size="14" font-weight="700" fill="#0f172a">Accuracy (%) by Family &amp; Model (excluding API errors)</text>'
    )

    # Legend
    lx = width - mr - len(models) * 185
    lx = max(360, lx)
    for mi, m in enumerate(models):
        col = palette[mi % len(palette)]
        x0 = lx + mi * 185
        parts.append(f'<rect x="{x0}" y="14" width="12" height="12" rx="2" fill="{col}" />')
        short_m = m if len(m) <= 24 else m[:22] + "…"
        parts.append(f'<text x="{x0 + 17}" y="24" font-size="11" fill="#334155">{html.escape(short_m)}</text>')

    # Gridlines 0..100
    for pct in (0, 25, 50, 75, 100):
        y = mt + ph - (pct / 100.0) * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1" />')
        parts.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="#64748b">{pct}%</text>')

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.5" />')

    slot_w = pw / len(groups)
    n_models = len(models)
    bar_w = min(38.0, (slot_w * 0.72) / max(1, n_models))
    group_bar_total = bar_w * n_models + (n_models - 1) * 4

    for gi, grp in enumerate(groups):
        gx_center = ml + (gi + 0.5) * slot_w
        start_x = gx_center - group_bar_total / 2
        for mi, m in enumerate(models):
            st = by_model[m] if grp == "overall" else by_family_model.get((grp, m), (0, 0, 0, 0))
            correct, _, errors, total = st
            answered = total - errors
            pct = (100.0 * correct / answered) if answered > 0 else 0.0
            bh = (pct / 100.0) * ph
            bx = start_x + mi * (bar_w + 4)
            by = mt + ph - bh
            col = palette[mi % len(palette)]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}" />')
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{max(mt + 10, by - 4):.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#1e293b">{pct:.0f}%</text>'
            )
        label = "Overall" if grp == "overall" else grp
        parts.append(
            f'<text x="{gx_center:.1f}" y="{mt + ph + 20}" font-size="12" font-weight="600" text-anchor="middle" fill="#1e293b">{html.escape(label)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(
    records: List[EvalRecord],
    validations: List[ValidationResult],
    out_path: Path,
    max_failures: int = 30,
) -> Path:
    models = list(dict.fromkeys(r.model for r in records))
    families = list(dict.fromkeys(r.family for r in records))
    difficulties = [d for d in DIFFICULTIES if any(r.difficulty == d for r in records)]

    has_mock = any(r.is_mock for r in records)
    all_mock = bool(records) and all(r.is_mock for r in records)

    total_validated = len(validations)
    valid_count = sum(1 for v in validations if v.valid)
    rejected_count = total_validated - valid_count

    grouped_model: Dict[str, List[EvalRecord]] = defaultdict(list)
    grouped_fam_model: Dict[Tuple[str, str], List[EvalRecord]] = defaultdict(list)
    grouped_diff_model: Dict[Tuple[str, str], List[EvalRecord]] = defaultdict(list)
    grouped_fam_diff_model: Dict[Tuple[str, str, str], List[EvalRecord]] = defaultdict(list)

    for r in records:
        grouped_model[r.model].append(r)
        grouped_fam_model[(r.family, r.model)].append(r)
        grouped_diff_model[(r.difficulty, r.model)].append(r)
        grouped_fam_diff_model[(r.family, r.difficulty, r.model)].append(r)

    by_model = {m: _stats(grouped_model[m]) for m in models}
    by_family_model = {k: _stats(v) for k, v in grouped_fam_model.items()}
    by_diff_model = {k: _stats(v) for k, v in grouped_diff_model.items()}
    by_fam_diff_model = {k: _stats(v) for k, v in grouped_fam_diff_model.items()}

    wrong_records = [r for r in records if r.error is None and not r.correct][:max_failures]
    error_records = [r for r in records if r.error is not None][:max_failures]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    mock_banner = ""
    if has_mock:
        label = "MOCK EVALUATION MODE" if all_mock else "CONTAINS MOCK RESULTS"
        mock_banner = f"""
        <div class="banner-mock">
            <strong>{label}:</strong> Simulated model predictions are included below for pipeline verification.
            These numbers do <em>not</em> represent real vision model performance.
        </div>
        """

    model_cards = []
    for m in models:
        st = by_model[m]
        correct, wrong, errors, total = st
        badge = (
            '<span class="badge badge-mock">MOCK</span>'
            if any(r.model == m and r.is_mock for r in records)
            else '<span class="badge badge-live">LIVE</span>'
        )
        model_cards.append(
            f"""
            <div class="card">
                <div class="card-label">{html.escape(m)} {badge}</div>
                <div class="card-value" style="color:{_acc_color(st)}">{_fmt_cell(st)}</div>
                <div class="card-sub">Correct: {correct} · Wrong: {wrong} · API Errors: {errors} · Total: {total}</div>
            </div>
            """
        )

    def render_matrix_rows(row_keys: List[str], lookup: dict) -> str:
        rows_html = []
        for rk in row_keys:
            cells = [f"<td><strong>{html.escape(rk)}</strong></td>"]
            for m in models:
                st = lookup.get((rk, m), (0, 0, 0, 0))
                cells.append(f'<td style="color:{_acc_color(st)};font-weight:600">{_fmt_cell(st)}</td>')
            rows_html.append(f"<tr>{''.join(cells)}</tr>")
        return "\n".join(rows_html)

    fam_diff_rows = []
    for fam in families:
        for diff in difficulties:
            cells = [f"<td>{html.escape(fam)}</td>", f"<td>{html.escape(diff)}</td>"]
            for m in models:
                st = by_fam_diff_model.get((fam, diff, m), (0, 0, 0, 0))
                cells.append(f'<td style="color:{_acc_color(st)};font-weight:600">{_fmt_cell(st)}</td>')
            fam_diff_rows.append(f"<tr>{''.join(cells)}</tr>")

    def render_example_cards(items: List[EvalRecord], kind_label: str) -> str:
        if not items:
            return f'<p class="muted">No {kind_label.lower()} recorded.</p>'
        cards = []
        for f in items:
            err_block = f'<div class="err"><strong>API Error:</strong> {html.escape(f.error)}</div>' if f.error else ""
            cards.append(
                f"""
                <div class="fail-card">
                    <div class="fail-img-wrap">
                        <img src="{html.escape(f.image_path)}" alt="{html.escape(f.task_id)}" loading="lazy" />
                    </div>
                    <div class="fail-meta">
                        <div class="fail-head">
                            <span class="tag">{html.escape(f.task_id)}</span>
                            <span class="tag">{html.escape(f.family)}</span>
                            <span class="tag">{html.escape(f.difficulty)}</span>
                            <span class="tag model-tag">{html.escape(f.model)}</span>
                        </div>
                        <p><strong>Question:</strong> {html.escape(f.question)}</p>
                        <p><strong>Expected Answer:</strong> <code>{html.escape(f.ground_truth)}</code></p>
                        <p><strong>Model Answer:</strong> <code class="bad">{html.escape(f.predicted_answer or '(empty)')}</code></p>
                        <p><strong>Raw Output:</strong> <code>{html.escape(f.raw_response[:200] or '(empty)')}</code></p>
                        {err_block}
                    </div>
                </div>
                """
            )
        return "\n".join(cards)

    svg_chart = _render_svg_chart(families, models, by_family_model, by_model)
    model_headers = "".join(f"<th>{html.escape(m)}</th>" for m in models)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Netra: Visual Task Factory — Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; }}
  h2 {{ margin-top: 28px; font-size: 20px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .subtitle {{ color: #475569; margin-bottom: 18px; font-size: 14px; }}
  .banner-mock {{ background: #fef3c7; border: 2px solid #f59e0b; color: #92400e; padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .card-label {{ font-size: 13px; color: #475569; margin-bottom: 6px; }}
  .card-value {{ font-size: 21px; font-weight: 700; }}
  .card-sub {{ font-size: 12px; color: #64748b; margin-top: 6px; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; margin-left: 4px; vertical-align: middle; }}
  .badge-mock {{ background: #fde68a; color: #92400e; }}
  .badge-live {{ background: #dcfce7; color: #166534; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; margin-bottom: 16px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; font-size: 14px; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .fail-card {{ display: flex; flex-wrap: wrap; gap: 16px; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  .fail-img-wrap {{ flex: 0 0 320px; }}
  .fail-img-wrap img {{ width: 100%; height: auto; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .fail-meta {{ flex: 1 1 360px; font-size: 14px; }}
  .fail-meta p {{ margin: 6px 0; }}
  .fail-head {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
  .tag {{ background: #e2e8f0; color: #1e293b; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .model-tag {{ background: #dbeafe; color: #1e40af; }}
  code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 13px; }}
  code.bad {{ background: #fee2e2; color: #991b1b; }}
  .err {{ color: #b91c1c; font-size: 13px; margin-top: 6px; }}
  .muted {{ color: #64748b; }}
</style>
</head>
<body>
<div class="container">
  <h1>Netra: Visual Task Factory — Evaluation Report</h1>
  <div class="subtitle">Generated {html.escape(timestamp)} · Validated tasks: {valid_count}/{total_validated} (Rejected: {rejected_count})</div>
  {mock_banner}

  <div class="grid">
    <div class="card">
      <div class="card-label">Validated Tasks</div>
      <div class="card-value">{valid_count} / {total_validated}</div>
      <div class="card-sub">Rejected during validation: {rejected_count}</div>
    </div>
    {''.join(model_cards)}
  </div>

  {svg_chart}

  <h2>Accuracy by Family</h2>
  <table>
    <thead><tr><th>Family</th>{model_headers}</tr></thead>
    <tbody>{render_matrix_rows(families, by_family_model)}</tbody>
  </table>

  <h2>Accuracy by Difficulty</h2>
  <table>
    <thead><tr><th>Difficulty</th>{model_headers}</tr></thead>
    <tbody>{render_matrix_rows(difficulties, by_diff_model)}</tbody>
  </table>

  <h2>Accuracy by Family × Difficulty</h2>
  <table>
    <thead><tr><th>Family</th><th>Difficulty</th>{model_headers}</tr></thead>
    <tbody>{''.join(fam_diff_rows)}</tbody>
  </table>

  <h2>Wrong Answer Examples (showing up to {max_failures})</h2>
  {render_example_cards(wrong_records, "Wrong answers")}

  <h2>API Error Examples (counted separately from wrong answers)</h2>
  {render_example_cards(error_records, "API errors")}
</div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
