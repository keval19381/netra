# Netra: Slide-by-Slide Presentation Content

---

## Slide 1 — Title
- **Title:** Netra: A Visual Task Factory
- **Subtitle:** Seeded, Self-Validating Visual Reasoning Benchmarks for Vision-Language Models
- **Event:** Innodata AI Hackathon — Track 2

---

## Slide 2 — The Problem
- Static VLM benchmarks suffer from data contamination, ambiguous questions, and unverified labels.
- Evaluating real API models without caching, rate-limit handling, or separate API-error accounting produces noisy, irreproducible scores.
- **Need:** A deterministic factory that *generates*, *audits*, *evaluates*, and *explains* visual failures in one command.

---

## Slide 3 — Architecture (One Command End-to-End)
1. **Generate (`vtf/generators/`):** Seeded Pillow renderers produce PNGs + structured JSONL (`id`, `family`, `difficulty`, `seed`, `question`, `answer`, `data`, `image_path`).
2. **Validate (`vtf/validator.py`):** Opens PNGs on disk, verifies contrast & non-overlap, rejects visually equivalent shapes (`diamond` vs `square`) and ambiguous ties/thresholds/separations, and independently recomputes answers.
3. **Evaluate (`vtf/evaluator.py`):** Evaluates Google AI Studio (`gemini-3.5-flash-lite`) and OpenRouter `:free` (`nvidia/nemotron-3.5-super-vl:free`) plus `--mock` mode, with SHA-256 disk caching and exponential backoff.
4. **Report (`vtf/report.py`):** Outputs standalone `report.html` with an inline SVG chart, accuracy tables, failure cards, and separate API error counts.

---

## Slide 4 — Four Task Families × Three Difficulties
- **`bar_chart`**: Labeled lookups (`easy`) → unlabeled 5-unit grid reading & `second_highest` (`medium`) → min-max difference, sums, threshold counts (`hard`).
- **`shape_counting`**: Non-overlapping distinct shapes (`circle`, `square`, `triangle`, `star`; `min_gap >= 16px`), single-attribute counts (`easy`) → conjunctions & unique argmax (`medium`) → differences & negations (`hard`).
- **`spatial_relations`**: Stratified X/Y bands (`>= 25px` separation guard) with `circle`, `square`, `triangle`, `star`, `hexagon`; pairwise relations (`easy`) → extrema (`medium`) → quadrant counts & filtered extrema (`hard`).
- **`security_dashboard`**: Synthetic SOC auth log tables (`FAILED`/`SUCCESS`/`BLOCKED`), IP/user aggregations, and failed-attempt totals.

---

## Slide 5 — Independent Validation & Ambiguity Fix
- **42 / 42 `pytest` tests passing** (`9.68s`):
  - Cross-process `PYTHONHASHSEED` determinism across all 4 families × 3 difficulties.
  - Positive validation across seeds (`24/24` accepted, `0` rejected in live run).
  - **Ambiguity caught & fixed:** Replaced 1:1 `diamond` (a rotated square) with `star`/`hexagon` across all generators and added a validator rule + tests rejecting visually equivalent shape classes.
  - Negative rejection tests for corrupted answers, argmax ties, narrow thresholds, overlapping shapes, duplicate labels, narrow axis separation, and blank PNGs.

---

## Slide 6 — Live Evaluation Results (24 Validated Tasks, 0 API Errors)
| Breakdown | `google-ai-studio/gemini-3.5-flash-lite` | `openrouter/nvidia/nemotron-3.5-super-vl:free` |
|---|---|---|
| **Overall** | **91.7% (22/24)** · 0 API err | **91.7% (22/24)** · 0 API err |
| `bar_chart` | **100.0% (6/6)** | 66.7% (4/6) |
| `shape_counting` | 83.3% (5/6) | **100.0% (6/6)** |
| `spatial_relations` | 83.3% (5/6) | **100.0% (6/6)** |
| `security_dashboard` | **100.0% (6/6)** | **100.0% (6/6)** |
| `easy / medium / hard` | 8/8 · 8/8 · 6/8 | 8/8 · 7/8 · 7/8 |

- **Real Failure Insights from `report.html`** *(6 tasks/family/model — small prototype sample)*:
  - *Nemotron* drifted by 1–2 units on unlabeled bar-chart gridlines (`16` vs `15`, `177` vs `175`).
  - *Gemini* missed 1 hard counting difference (`4` vs `5`) and 1 hard quadrant count (`1` vs `0`).

---

## Slide 7 — Takeaways & Next Steps
- **Overall score ties hide complementary weaknesses:** Netra's family×difficulty matrix exposes exact trade-offs between models.
- **Validation + error separation keep benchmarks honest:** Visual ambiguities are caught systematically, and API errors never masquerade as wrong answers.
- **Next Steps:** Scale sample size beyond 6 tasks/family/model, add OCR/noise perturbations, and expand multi-panel operational dashboards.
