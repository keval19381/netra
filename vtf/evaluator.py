"""Vision model evaluation harness with caching, rate-limit handling, and mock mode."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

from vtf.schema import EvalRecord, Task


EVAL_PROMPT_TEMPLATE = (
    "Look carefully at the provided image and answer the question below.\n"
    "Question: {question}\n"
    "Respond with ONLY the final answer (a single number, word, or category name), "
    "with no explanation or punctuation."
)


def normalize_answer(text: str) -> str:
    cleaned = text.strip()
    # If model returns multiple lines, take the last non-empty line
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        cleaned = lines[-1]
    # Remove common prefixes like "Answer:"
    cleaned = re.sub(r"^(final\s+answer|answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().strip("`'\".,!?;:")
    # Normalize integer-valued floats like "45.0" -> "45"
    if re.fullmatch(r"-?\d+\.0+", cleaned):
        cleaned = cleaned.split(".")[0]
    return cleaned.lower()


def answers_match(predicted: str, ground_truth: str) -> bool:
    p = normalize_answer(predicted)
    g = normalize_answer(ground_truth)
    if p == g:
        return True
    # Fallback: if ground truth is an integer and prediction contains exact token like "45 units"
    if re.fullmatch(r"-?\d+", g):
        nums = re.findall(r"-?\d+(?:\.\d+)?", p)
        if len(nums) == 1 and normalize_answer(nums[0]) == g:
            return True
    return False


class ResponseCache:
    """Simple JSON-per-key disk cache for model responses."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def make_key(self, model_name: str, task_id: str, image_path: Path, prompt: str) -> str:
        img_hash = self._file_sha256(image_path)
        raw = f"{model_name}|{task_id}|{img_hash}|{prompt}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, object]]:
        p = self.cache_dir / f"{key}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set(self, key: str, payload: Dict[str, object]) -> None:
        p = self.cache_dir / f"{key}.json"
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class VisionModelAdapter(ABC):
    name: str
    is_mock: bool = False

    @abstractmethod
    def predict(self, image_path: Path, prompt: str, task: Task) -> str:
        raise NotImplementedError


class MockVisionAdapter(VisionModelAdapter):
    """Deterministic simulated model for offline pipeline testing (clearly labeled MOCK)."""

    is_mock = True

    def __init__(self, name: str, accuracy_by_difficulty: Dict[str, float]) -> None:
        self.name = name
        self.accuracy_by_difficulty = accuracy_by_difficulty

    def predict(self, image_path: Path, prompt: str, task: Task) -> str:
        # Deterministic RNG from model name + task id so mock runs are reproducible
        seed_int = int(hashlib.sha256(f"{self.name}|{task.id}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed_int)
        target_acc = self.accuracy_by_difficulty.get(task.difficulty, 0.5)
        if rng.random() < target_acc:
            return task.answer

        # Produce a plausible wrong answer from task data
        gt = task.answer
        if re.fullmatch(r"-?\d+", gt):
            delta = rng.choice([-2, -1, 1, 2]) if task.family != "bar_chart" else rng.choice([-10, -5, 5, 10])
            val = int(gt) + delta
            if val == int(gt) or val < 0:
                val = int(gt) + 1
            return str(val)
        if gt in ("left", "right"):
            return "right" if gt == "left" else "left"
        if gt in ("above", "below"):
            return "below" if gt == "above" else "above"
        objs = task.data.get("objects", [])
        obj_labels = [str(o.get("label", "")) for o in objs if o.get("label") and str(o.get("label")) != gt]
        if obj_labels:
            return str(rng.choice(obj_labels))
        cats = task.data.get("categories", [])
        others = [c for c in cats if str(c) != gt]
        if others:
            return str(rng.choice(others))
        rows = task.data.get("rows", [])
        if rows:
            pool = [str(r.get("ip", "")) for r in rows] + [str(r.get("user", "")) for r in rows]
            others = [p for p in pool if p and p != gt]
            if others:
                return str(rng.choice(others))
        return "unknown"


class GoogleAIStudioAdapter(VisionModelAdapter):
    """Adapter for Google AI Studio (Gemini) vision models."""

    is_mock = False

    def __init__(
        self,
        model_id: str = "gemini-3.5-flash-lite",
        api_key: Optional[str] = None,
        max_retries: int = 4,
        min_interval_sec: float = 1.0,
    ) -> None:
        self.model_id = model_id
        self.name = f"google-ai-studio/{model_id}"
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in .env or environment.")
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec
        self._last_call = 0.0

        import google.generativeai as genai  # local import so mock mode needs no SDK config

        genai.configure(api_key=self.api_key)
        self._model = genai.GenerativeModel(model_id)

    def predict(self, image_path: Path, prompt: str, task: Task) -> str:
        from PIL import Image

        for attempt in range(self.max_retries + 1):
            elapsed = time.time() - self._last_call
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_call = time.time()

            try:
                with Image.open(image_path) as img:
                    resp = self._model.generate_content([prompt, img])
                text = getattr(resp, "text", None)
                if text:
                    return text.strip()
                return ""
            except Exception as exc:
                msg = str(exc).lower()
                is_rate_limit = any(k in msg for k in ("429", "quota", "rate", "resourceexhausted", "503"))
                if is_rate_limit and attempt < self.max_retries:
                    backoff = (2 ** attempt) * 2.0 + random.uniform(0.2, 1.0)
                    time.sleep(backoff)
                    continue
                raise


class OpenRouterAdapter(VisionModelAdapter):
    """Adapter for OpenRouter free-tier vision models."""

    is_mock = False
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        model_id: str = "nvidia/nemotron-3.5-super-vl:free",
        api_key: Optional[str] = None,
        max_retries: int = 4,
        min_interval_sec: float = 1.5,
    ) -> None:
        if not model_id.endswith(":free"):
            raise ValueError(
                f"OpenRouterAdapter only allows ':free' models to prevent paid usage; got '{model_id}'."
            )
        self.model_id = model_id
        self.name = f"openrouter/{model_id}"
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing. Set it in .env or environment variables.")
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec
        self._last_call = 0.0

    def predict(self, image_path: Path, prompt: str, task: Task) -> str:
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/innodata-vtf-prototype",
            "X-Title": "Visual Task Factory",
        }
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 4096,
        }

        for attempt in range(self.max_retries + 1):
            elapsed = time.time() - self._last_call
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_call = time.time()

            resp = requests.post(self.ENDPOINT, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else (2 ** attempt) * 2.5
                    time.sleep(delay + random.uniform(0.2, 0.8))
                    continue
                resp.raise_for_status()
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content")
            if content is None:
                finish_reason = choice.get("finish_reason", "unknown")
                raise RuntimeError(f"Model returned null content (finish_reason={finish_reason})")
            return str(content).strip()

        raise RuntimeError("OpenRouter max retries exceeded")


def build_adapters(
    mock: bool,
    gemini_model: str = "gemini-3.5-flash-lite",
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free",
) -> List[VisionModelAdapter]:
    load_dotenv()
    if mock:
        return [
            MockVisionAdapter(
                name="mock-vlm-baseline (MOCK)",
                accuracy_by_difficulty={"easy": 0.90, "medium": 0.65, "hard": 0.40},
            ),
            MockVisionAdapter(
                name="mock-vlm-strong (MOCK)",
                accuracy_by_difficulty={"easy": 1.00, "medium": 0.80, "hard": 0.60},
            ),
        ]

    adapters: List[VisionModelAdapter] = []
    if os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip():
        adapters.append(GoogleAIStudioAdapter(model_id=gemini_model))
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        adapters.append(OpenRouterAdapter(model_id=openrouter_model))
    if not adapters:
        raise RuntimeError(
            "No live API keys found in .env (GEMINI_API_KEY or OPENROUTER_API_KEY). "
            "Add keys to .env or run with --mock."
        )
    return adapters


def evaluate_tasks(
    tasks: List[Task],
    adapters: List[VisionModelAdapter],
    output_dir: Path,
    cache_dir: Path,
    use_cache: bool = True,
) -> List[EvalRecord]:
    cache = ResponseCache(cache_dir)
    results: List[EvalRecord] = []

    for adapter in adapters:
        for task in tasks:
            image_file = output_dir / task.image_path
            prompt = EVAL_PROMPT_TEMPLATE.format(question=task.question)
            cache_key = cache.make_key(adapter.name, task.id, image_file, prompt)

            cached_hit = cache.get(cache_key) if use_cache else None
            if cached_hit is not None:
                raw_response = str(cached_hit["raw_response"])
                latency_ms = float(cached_hit.get("latency_ms", 0.0))
                error = cached_hit.get("error")
                was_cached = True
            else:
                t0 = time.perf_counter()
                error = None
                try:
                    raw_response = adapter.predict(image_file, prompt, task)
                except Exception as exc:
                    raw_response = ""
                    error = str(exc)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                was_cached = False
                if use_cache and error is None:
                    cache.set(
                        cache_key,
                        {
                            "model": adapter.name,
                            "task_id": task.id,
                            "raw_response": raw_response,
                            "latency_ms": round(latency_ms, 2),
                            "error": error,
                        },
                    )

            predicted = normalize_answer(raw_response) if raw_response else ""
            correct = (error is None) and answers_match(raw_response, task.answer)

            results.append(
                EvalRecord(
                    task_id=task.id,
                    family=task.family,
                    difficulty=task.difficulty,
                    model=adapter.name,
                    is_mock=adapter.is_mock,
                    question=task.question,
                    ground_truth=task.answer,
                    raw_response=raw_response,
                    predicted_answer=predicted,
                    correct=correct,
                    cached=was_cached,
                    latency_ms=round(latency_ms, 2),
                    image_path=task.image_path,
                    error=error,
                )
            )

    return results
