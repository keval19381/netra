"""Core data schemas and JSONL serialization for Visual Task Factory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DIFFICULTIES = ("easy", "medium", "hard")


@dataclass
class Task:
    id: str
    family: str
    difficulty: str
    seed: int
    question: str
    answer: str
    data: Dict[str, Any]
    image_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Task":
        return cls(
            id=str(raw["id"]),
            family=str(raw["family"]),
            difficulty=str(raw["difficulty"]),
            seed=int(raw["seed"]),
            question=str(raw["question"]),
            answer=str(raw["answer"]),
            data=dict(raw["data"]),
            image_path=str(raw["image_path"]),
        )


@dataclass
class ValidationResult:
    task_id: str
    valid: bool
    reasons: List[str] = field(default_factory=list)
    recomputed_answer: Optional[str] = None


@dataclass
class EvalRecord:
    task_id: str
    family: str
    difficulty: str
    model: str
    is_mock: bool
    question: str
    ground_truth: str
    raw_response: str
    predicted_answer: str
    correct: bool
    cached: bool
    latency_ms: float
    image_path: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EvalRecord":
        return cls(**raw)


def write_jsonl(path: Path, items: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            payload = item.to_dict() if hasattr(item, "to_dict") else item
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
