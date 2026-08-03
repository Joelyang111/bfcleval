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


def _require_exact_keys(
    value: dict[str, Any],
    required: set[str],
    context: str,
) -> None:
    if set(value) != required:
        raise ValueError(
            f"{context} must contain exactly: {', '.join(sorted(required))}."
        )


def _non_empty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string.")
    return value.strip()


def _string_list(value: Any, context: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be an array.")
    return [
        _non_empty_string(item, f"{context} item")
        for item in value
    ]


def _rule_fields(value: Any, context: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object.")
    required = {"condition", "action", "reason"}
    _require_exact_keys(value, required, context)
    return {
        key: _non_empty_string(value[key], f"{context} {key}")
        for key in ("condition", "action", "reason")
    }


def _operation_name(value: Any, context: str) -> str:
    operation = _non_empty_string(value, f"{context} operation").upper()
    if operation.replace("_", " ") in {"NO OPERATION", "NONE"}:
        return "NO OPERATION"
    if operation not in {"ADD", "REFINE", "EDIT", "DELETE"}:
        raise ValueError(f"Invalid {context} operation: {operation}")
    return operation


def _operation_id(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be an integer.")
    try:
        identifier = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be an integer.") from exc
    if identifier < 1:
        raise ValueError(f"{context} must be a positive integer.")
    return identifier


def parse_trajectory_summary_json(text: str) -> dict[str, Any]:
    parsed = parse_json_object(text)
    _require_exact_keys(
        parsed,
        {"analysis", "insights", "rules", "checklist"},
        "Trajectory Summary",
    )
    for key in ("insights", "rules", "checklist"):
        if not isinstance(parsed[key], list):
            raise ValueError(
                f"Trajectory Summary {key} must be an array."
            )
    rules = parsed["rules"]
    return {
        "analysis": _non_empty_string(
            parsed["analysis"], "Trajectory Summary analysis"
        ),
        "insights": _string_list(
            parsed["insights"], "Trajectory Summary insights"
        ),
        "rules": [
            _rule_fields(item, f"Trajectory rule {index}")
            for index, item in enumerate(rules, start=1)
        ],
        "checklist": _string_list(
            parsed["checklist"], "Trajectory Summary checklist"
        ),
    }


def parse_tool_summary_merge_json(text: str) -> dict[str, Any]:
    parsed = parse_json_object(text)
    _require_exact_keys(
        parsed,
        {
            "target_edge_id",
            "insight_operations",
            "rule_operations",
            "checklist_operations",
        },
        "Tool Summary update",
    )
    target_edge_id = _non_empty_string(
        parsed["target_edge_id"], "Tool Summary target_edge_id"
    )

    raw_insight_operations = parsed["insight_operations"]
    if not isinstance(raw_insight_operations, list):
        raise ValueError("Tool Summary insight_operations must be an array.")
    insight_operations: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_insight_operations, start=1):
        context = f"Tool Summary insight operation {index}"
        if not isinstance(raw_item, dict):
            raise ValueError(f"{context} must be an object.")
        operation = _operation_name(raw_item.get("operation"), context)
        if operation == "NO OPERATION":
            _require_exact_keys(raw_item, {"operation"}, context)
            continue
        if operation == "DELETE":
            _require_exact_keys(
                raw_item, {"operation", "insight_id"}, context
            )
            insight_operations.append(
                {
                    "operation": operation,
                    "insight_id": _operation_id(
                        raw_item["insight_id"], f"{context} insight_id"
                    ),
                }
            )
            continue
        required = {"operation", "content"}
        if operation != "ADD":
            required.add("insight_id")
        _require_exact_keys(raw_item, required, context)
        item: dict[str, Any] = {
            "operation": operation,
            "content": _non_empty_string(
                raw_item["content"], f"{context} content"
            ),
        }
        if operation != "ADD":
            item["insight_id"] = _operation_id(
                raw_item["insight_id"], f"{context} insight_id"
            )
        insight_operations.append(item)

    raw_rule_operations = parsed["rule_operations"]
    if not isinstance(raw_rule_operations, list):
        raise ValueError("Tool Summary rule_operations must be an array.")
    rule_operations: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_rule_operations, start=1):
        context = f"Tool Summary rule operation {index}"
        if not isinstance(raw_item, dict):
            raise ValueError(f"{context} must be an object.")
        operation = _operation_name(raw_item.get("operation"), context)
        if operation == "NO OPERATION":
            _require_exact_keys(raw_item, {"operation"}, context)
            continue
        if operation == "DELETE":
            _require_exact_keys(
                raw_item, {"operation", "rule_id"}, context
            )
            rule_operations.append(
                {
                    "operation": operation,
                    "rule_id": _operation_id(
                        raw_item["rule_id"], f"{context} rule_id"
                    ),
                }
            )
            continue
        required = {"operation", "condition", "action", "reason"}
        if operation != "ADD":
            required.add("rule_id")
        _require_exact_keys(raw_item, required, context)
        fields = _rule_fields(
            {
                "condition": raw_item["condition"],
                "action": raw_item["action"],
                "reason": raw_item["reason"],
            },
            context,
        )
        item = {"operation": operation, **fields}
        if operation != "ADD":
            item["rule_id"] = _operation_id(
                raw_item["rule_id"], f"{context} rule_id"
            )
        rule_operations.append(item)

    raw_checklist_operations = parsed["checklist_operations"]
    if not isinstance(raw_checklist_operations, list):
        raise ValueError("Tool Summary checklist_operations must be an array.")
    checklist_operations: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_checklist_operations, start=1):
        context = f"Tool Summary checklist operation {index}"
        if not isinstance(raw_item, dict):
            raise ValueError(f"{context} must be an object.")
        operation = _non_empty_string(
            raw_item.get("operation"), f"{context} operation"
        ).upper()
        if operation == "DELETE":
            _require_exact_keys(
                raw_item, {"operation", "checklist_id"}, context
            )
            checklist_operations.append(
                {
                    "operation": operation,
                    "checklist_id": _operation_id(
                        raw_item["checklist_id"],
                        f"{context} checklist_id",
                    ),
                }
            )
            continue
        if operation not in {"ADD", "REMOVE"}:
            raise ValueError(
                f"Invalid {context} operation: {operation}"
            )
        required = {"operation", "content"}
        _require_exact_keys(raw_item, required, context)
        item = {
            "operation": operation,
            "content": _non_empty_string(
                raw_item["content"], f"{context} content"
            ),
        }
        checklist_operations.append(item)

    return {
        "target_edge_id": target_edge_id,
        "insight_operations": insight_operations,
        "rule_operations": rule_operations,
        "checklist_operations": checklist_operations,
    }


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
