# Netra: Visual Task Factory — Technical Documentation

## 1. Architecture & Approach

Netra separates **synthetic task synthesis**, **independent verification**, **model evaluation**, and **reporting** into modular components under `vtf/`:

1. **Deterministic Seeded Synthesis (`vtf/generators/`)**
   - Every task is generated from an integer `seed`, `family`, and `difficulty` (`easy`, `medium`, `hard`) using `random.Random(seed)` with sorted set iteration so outputs remain identical across Python processes regardless of `PYTHONHASHSEED`.
   - Images are rendered directly with **Pillow (`PIL`)** using TrueType system fonts (`vtf/fonts.py`), giving pixel-exact bounding-box tracking and zero external plotting-backend dependencies.
   - Each generator writes a PNG image and returns a `Task` (`id`, `family`, `difficulty`, `seed`, `question`, `answer`, `data`, `image_path`).

2. **Task Families**
   - `bar_chart` (`vtf/generators/bar_chart.py`):
     - *Easy*: 3–4 bars, multiples of 10, direct value labels above bars (`lookup`, `argmax`, `argmin`).
     - *Medium*: 5–6 unlabeled bars aligned to 5-unit minor gridlines and 10-unit major ticks (`lookup`, `diff_pair`, `second_highest`).
     - *Hard*: 6–8 unlabeled bars (`diff_max_min`, `sum_pair`, `second_lowest`, `count_above` with `>= 5`-unit threshold margin).
   - `shape_counting` (`vtf/generators/shape_counting.py`):
     - Non-overlapping geometric primitives (`circle`, `square`, `triangle`, `star`) enforced via axis-aligned bounding-box separation (`min_gap >= 16px`).
     - *Easy*: 4–6 shapes, single-attribute counts. *Medium*: 7–10 shapes, color+shape conjunctions or strict unique `most_common_shape`. *Hard*: 11–14 shapes, shape differences or negated color filters.
   - `spatial_relations` (`vtf/generators/spatial_relations.py`):
     - Stratified slot placement in both X and Y axes (`xs` and `ys` partitioned into `n` disjoint bands and shuffled independently) using 5 distinct shape classes (`circle`, `square`, `triangle`, `star`, `hexagon`), guaranteeing zero overlap and strict minimum separation across all pairs.
     - *Easy*: 2–3 objects (`left`/`right`, `above`/`below`). *Medium*: 4–5 objects (unique extrema). *Hard*: 6–7 objects (relative quadrant counts and filtered extrema).
   - `security_dashboard` (`vtf/generators/security_dashboard.py`):
     - Synthetic SOC authentication event tables (`Timestamp`, `Source IP`, `Username`, `Service`, `Status`, `Attempts`) with color-coded status pills (`FAILED`, `SUCCESS`, `BLOCKED`).
     - *Easy*: 6–7 rows (most failed IP, failed count). *Medium*: 8–10 rows (distinct failed IPs, most failed user, IP-filtered counts). *Hard*: 11–12 rows (highest total failed attempts by IP, multi-status IP lookup, IP attempt sums).

## 2. Independent Validation & Ambiguity Resolution (`vtf/validator.py`)

`validate_task()` treats the generator as untrusted and performs three independent checks:

1. **Image Readability Verification**: Opens the saved PNG from disk, verifies dimensions `>= 400x300`, checks grayscale pixel standard deviation (`stddev >= 5.0` to reject blank/uniform images), and samples object centers / bar interiors in RGB space to confirm sufficient contrast against the white background (`distance >= 40`).
2. **Layout & Ambiguity Rejection**:
   - **Visually Equivalent Shape Class Ambiguity (Found & Fixed)**: During initial live evaluation, we discovered that a 1:1-aspect `"diamond"` is geometrically a 45°-rotated `"square"`, causing both live VLMs to count diamonds as squares on `"How many squares are in the image?"`. We removed `"diamond"` from every generator (replacing it with `"star"` in `shape_counting` and `"hexagon"` in `spatial_relations`) and added `_check_distinct_shape_classes()` in `vtf/validator.py` so visually equivalent shape classes are automatically rejected.
   - Rejects duplicate categories/labels, overlapping X-axis labels, or bounding-box overlaps.
   - Rejects ties on `argmax`, `argmin`, `second_highest`, `second_lowest`, `most_common_shape`, `most_failed_ip`, `most_failed_user`, and `highest_failed_attempts_ip`.
   - Rejects unlabeled bars not aligned to `grid_step`, `count_above` thresholds within `< 5` units of any bar, and spatial scenes with `< 25px` X or Y separation between any pair.
3. **Independent Answer Recomputation**: Recomputes the answer solely from `task.data` and rejects any mismatch against `task.answer`.

## 3. Evaluation & Models (`vtf/evaluator.py`)

- **Adapters**:
  - `GoogleAIStudioAdapter`: Uses `google-generativeai` with `GEMINI_API_KEY` (or `GOOGLE_API_KEY` fallback), default `gemini-3.5-flash-lite`.
  - `OpenRouterAdapter`: Uses `requests` against `https://openrouter.ai/api/v1/chat/completions` with `OPENROUTER_API_KEY`, default `nvidia/nemotron-3.5-super-vl:free` (`max_tokens=4096` so reasoning VLMs complete their reasoning chain and emit `content`). Enforces a strict `:free` suffix check so paid OpenRouter models cannot be invoked accidentally, and raises an error if `content` is `None`.
  - `MockVisionAdapter`: Deterministic offline simulator (`mock-vlm-baseline (MOCK)` and `mock-vlm-strong (MOCK)`), flagged with `is_mock=True` and `(MOCK)` in all outputs.
- **Caching & Rate Limits**:
  - Disk cache in `outputs/cache/` keyed by SHA-256 of `(model_name, task_id, image_sha256, prompt)`.
  - Minimum per-request interval throttling plus exponential backoff with jitter on HTTP 429 / 500–504 / quota errors.
- **API Error Separation (`vtf/report.py`)**:
  - Outcomes are partitioned into **Correct**, **Wrong Answer** (`error is None and not correct`), and **API Error** (`error is not None`). Accuracy is computed over non-error responses, while API errors are reported separately.

## 4. Verified Results (Observed Runs)

### Automated Test Suite
- `python -m pytest -v`: **42 passed in 9.68s** (`tests/test_bar_chart.py`, `tests/test_shape_and_spatial.py`, `tests/test_security_dashboard.py`, `tests/test_evaluator_and_report.py`).

### Live Evaluation (`outputs/` & `samples/`)
Command: `python run.py --live --families bar_chart shape_counting spatial_relations security_dashboard --per-difficulty 2`
- Tasks validated: **24 / 24** (`rejected: 0`)
- **`google-ai-studio/gemini-3.5-flash-lite`**: **91.7%** (`22/24` answered; `wrong=2`, `api_errors=0`, `total=24`)
  - By family: `bar_chart` 6/6 (100.0%), `shape_counting` 5/6 (83.3%), `spatial_relations` 5/6 (83.3%), `security_dashboard` 6/6 (100.0%)
  - By difficulty: `easy` 8/8 (100.0%), `medium` 8/8 (100.0%), `hard` 6/8 (75.0%)
- **`openrouter/nvidia/nemotron-3.5-super-vl:free`**: **91.7%** (`22/24` answered; `wrong=2`, `api_errors=0`, `total=24`)
  - By family: `bar_chart` 4/6 (66.7%), `shape_counting` 6/6 (100.0%), `spatial_relations` 6/6 (100.0%), `security_dashboard` 6/6 (100.0%)
  - By difficulty: `easy` 8/8 (100.0%), `medium` 7/8 (87.5%), `hard` 7/8 (87.5%)

### Manual Ground-Truth Audit & Observed Failures
- Manually inspected `shape_counting_hard_002_s111.png` (`"How many more stars are there than triangles?"`, GT `5`) and `spatial_relations_hard_001_s116.png` (`"How many objects are both above and to the left of the purple circle?"`, GT `0`; purple circle is the topmost object at `cy=148` with `>= 51px` clearance above all others) — both ground truths are unambiguous and verified.
- **`gemini-3.5-flash-lite` (2 wrong)**: `shape_counting_hard_002_s111` (`4` vs `5`) and `spatial_relations_hard_001_s116` (`1` vs `0`).
- **`nvidia/nemotron-3.5-super-vl:free` (2 wrong)**: `bar_chart_medium_001_s102` (`16` vs `15`) and `bar_chart_hard_002_s105` (`177` vs `175`) — slight gridline reading drift on unlabeled bars.

## 5. Limitations & Future Work

- **Small Sample Size**: The live benchmark uses **6 tasks per family per model** (2 per difficulty × 3 difficulties = 24 tasks total), so per-family percentages reflect small-sample variance and are intended for prototype validation rather than statistical ranking.
- **Synthetic Visual Domain**: Images are clean 2D programmatic renders rather than noisy real-world photographs or scanned PDFs.
- **Reasoning Token Overhead**: Reasoning VLMs such as `nvidia/nemotron-3.5-super-vl:free` require larger `max_tokens` budgets (`4096`) before emitting the final concise answer.
