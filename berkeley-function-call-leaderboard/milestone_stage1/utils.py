from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

from .schemas import dataclass_to_dict


SENSITIVE_KEYS = {
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
}


def redact(value: Any) -> Any:
    if is_dataclass(value):
        value = dataclass_to_dict(value)
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            output[str(key)] = (
                "[REDACTED]" if normalized in SENSITIVE_KEYS else redact(item)
            )
        return output
    if isinstance(value, (list, tuple, set)):
        return [redact(item) for item in value]
    return value


def json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def canonicalize(value: Any) -> Any:
    value = redact(json_safe(deepcopy(value)))
    if isinstance(value, dict):
        return {
            key: canonicalize(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, list):
        return [canonicalize(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        canonicalize(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def public_state(instances: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for class_name, instance in instances.items():
        if class_name in {
            "MathAPI",
            "MemoryAPI_kv",
            "MemoryAPI_vector",
            "MemoryAPI_rec_sum",
            "WebSearchAPI",
        }:
            continue
        output[class_name] = {
            key: json_safe(item)
            for key, item in vars(instance).items()
            if not key.startswith("_")
        }
    return canonicalize(output)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match.")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(item * item for item in left))
    right_norm = math.sqrt(sum(item * item for item in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(item * item for item in vector))
    if norm == 0:
        return vector
    return [item / norm for item in vector]


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = strip_json_fence(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")
    return parsed


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dataclass_to_dict(value), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def append_jsonl(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dataclass_to_dict(value), ensure_ascii=False) + "\n"
        )
