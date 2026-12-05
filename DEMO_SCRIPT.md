# Netra: 3-Minute Demo Video Script

**Target Duration:** ~3:00  
**Presenter Goal:** Show how Netra generates, independently validates, evaluates real free-tier vision models, and catches/fixes benchmark ambiguity in one command.

---

### [0:00 – 0:30] Hook & Problem Statement
- **Screen:** Slide 1 (Title) → Slide 2 (Problem).
- **Narration:**  
  "Vision-language models often fail silently on charts, object counting, spatial reasoning, and operational tables—and existing static benchmarks can hide ambiguous ground truth. For the Innodata AI Hackathon Track 2, we built **Netra**, a seeded Visual Task Factory that synthesizes visual tasks with known ground truth, independently audits every generated task before evaluation, and diagnoses real vision model failures in one command."

### [0:30 – 1:15] Live One-Command Pipeline Demo
- **Screen:** Terminal in `c:\Users\LENOVO-PC\Netra`.
- **Action:** Run:
  ```powershell
  python run.py --live --families bar_chart shape_counting spatial_relations security_dashboard --per-difficulty 2
  ```
- **Narration:**  
  "With one command, Netra runs four stages: deterministic seeded generation across four families and three difficulty tiers—`bar_chart`, `shape_counting`, `spatial_relations`, and `security_dashboard`—independent validation, live evaluation against Google AI Studio (`gemini-3.5-flash-lite`) and OpenRouter free tier (`nvidia/nemotron-3.5-super-vl:free`) with SHA-256 response caching and rate-limit backoff, and HTML reporting."

### [1:15 – 2:00] Independent Validation & Ambiguity Guardrails
- **Screen:** Open `samples/images/` showing one image from each family, then run:
  ```powershell
  python -m pytest -v
  ```
- **Narration:**  
  "Before any task enters `tasks.jsonl`, our independent validator opens the rendered PNG from disk, checks contrast and bounding-box separation, rejects ties or narrow thresholds, and recomputes the answer from scratch. During testing, we even caught a subtle ambiguity: a 1:1 diamond is visually a rotated square, causing models to count diamonds as squares. So we replaced diamonds with stars and hexagons and added a validator rule rejecting visually equivalent shape classes—backed by 42 passing pytest tests."

### [2:00 – 2:45] Live Findings in `report.html`
- **Screen:** Open `samples/report.html` in a browser. Scroll through:
  1. Top summary cards: `gemini-3.5-flash-lite` at **91.7% (22/24)** and `nvidia/nemotron-3.5-super-vl:free` at **91.7% (22/24)** with **0 API errors**.
  2. Inline SVG accuracy chart showing complementary strengths: Gemini scored **6/6** on `bar_chart` while Nemotron scored **6/6** on `spatial_relations` and `shape_counting`.
  3. Failure cards: Nemotron's off-by-1/off-by-2 unlabeled bar-chart reading (`16` vs `15`, `177` vs `175`) vs Gemini's hard counting (`4` vs `5`) and hard quadrant count (`1` vs `0`).
- **Narration:**  
  "Even when two models tie at 91.7% overall, Netra's breakdown immediately reveals *where* they fail: Nemotron aces spatial and shape tasks (6/6) but drifts by 1–2 units on unlabeled bar gridlines (4/6), while Gemini nails bar charts (6/6) and security tables (6/6) but slips on two hard reasoning items."

### [2:45 – 3:00] Closing
- **Screen:** Slide 7 / Summary.
- **Narration:**  
  "Netra turns visual evaluation into a reproducible, self-auditing pipeline—ready to extend to domain tasks like our SOC `security_dashboard`. Thank you!"
