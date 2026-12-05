# Netra: Visual Task Factory

**Netra** is a seeded, deterministic synthetic visual-reasoning benchmark factory built for the **Innodata AI Hackathon (Track 2)**. It generates unambiguous visual tasks with known ground-truth answers, independently validates every generated task and PNG image, evaluates vision models (with caching, rate-limit backoff, and `--mock` offline simulation), and produces a standalone HTML report.

---

## Features

- **4 Visual Task Families** (each with `easy`, `medium`, and `hard` levels):
  - `bar_chart` — vertical bar charts with labeled/unlabeled bars, gridlines, lookups, extrema, differences, sums, and threshold counts.
  - `shape_counting` — non-overlapping distinct geometric shapes (`circle`, `square`, `triangle`, `star`) across colors (counts, conjunctions, most-common shape, differences, negations).
  - `spatial_relations` — stratified non-overlapping scenes using distinct shapes (`circle`, `square`, `triangle`, `star`, `hexagon`) with strict axis separation (`left`/`right`/`above`/`below`, extrema, quadrant filtering).
  - `security_dashboard` — synthetic SOC authentication event tables (`FAILED`/`SUCCESS`/`BLOCKED`, IP/user aggregations, failed-attempt sums).
- **Independent Validation (`vtf/validator.py`)**:
  - Recomputes every answer independently from structured task metadata.
  - Rejects visually equivalent shape classes (such as 1:1 `diamond` vs rotated `square`), ties, narrow threshold margins, overlapping shapes/labels, ambiguous spatial separation, corrupted answers, and blank/low-contrast PNGs.
- **Evaluation Harness (`vtf/evaluator.py`)**:
  - `--mock` mode (`mock-vlm-baseline (MOCK)` and `mock-vlm-strong (MOCK)`), clearly labeled as simulated.
  - Live vision adapters for **Google AI Studio** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`, default `gemini-3.5-flash-lite`) and **OpenRouter** (`OPENROUTER_API_KEY`, enforcing `:free` models only, default `nvidia/nemotron-3.5-super-vl:free`).
  - SHA-256 disk response cache (`outputs/cache/`) and exponential backoff on HTTP 429/503 rate limits.
- **Standalone HTML Report (`vtf/report.py`)**:
  - Accuracy by model, family, difficulty, and family × difficulty.
  - Inline SVG grouped bar chart.
  - Separate accounting of **Wrong Answers** vs **API Errors**, with visual failure cards.

---

## Setup

1. Create and activate a Python 3.10+ virtual environment (optional, or use system Python):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. (For live model evaluation) Copy `.env.example` to `.env` in the repository root (`c:\Users\LENOVO-PC\Netra\.env`) and add your free-tier keys:
   ```powershell
   Copy-Item .env.example .env
   ```
   Set `GEMINI_API_KEY` and/or `OPENROUTER_API_KEY` in `.env`. Never commit `.env`.

---

## One-Command Run

Run live evaluation against Google AI Studio (`gemini-3.5-flash-lite`) and OpenRouter free tier (`nvidia/nemotron-3.5-super-vl:free`) across all 4 families (24 tasks):

```powershell
python run.py --live --families bar_chart shape_counting spatial_relations security_dashboard --per-difficulty 2
```

Run the fixed 18-task core benchmark (`bar_chart`, `shape_counting`, `spatial_relations`, 2 per difficulty):

```powershell
python run.py --live --families bar_chart shape_counting spatial_relations --per-difficulty 2
```

Run offline mock mode without API keys:

```powershell
python run.py --mock
```

Outputs are written to `outputs/`:
- `outputs/images/*.png`
- `outputs/tasks.jsonl`
- `outputs/eval_results.jsonl`
- `outputs/report.html`

---

## Tests

Run the full `pytest` suite (42 tests covering determinism across `PYTHONHASHSEED`, validation rejection including visually equivalent shape classes, OpenRouter `:free` guard, API error reporting, and end-to-end runs):

```powershell
python -m pytest -v
```

---

## Sample Outputs (Live Run)

Verified live evaluation outputs are stored in `samples/`:
- `samples/images/` (24 PNGs across all 4 families and 3 difficulty levels)
- `samples/tasks.jsonl`
- `samples/eval_results.jsonl` (`google-ai-studio/gemini-3.5-flash-lite`: 22/24 = 91.7%, `openrouter/nvidia/nemotron-3.5-super-vl:free`: 22/24 = 91.7%, 0 API errors)
- `samples/report.html`
- `samples/validation_and_test.log`
