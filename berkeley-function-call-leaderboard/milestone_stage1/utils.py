from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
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


def _parse_xml_root(text: str, expected_tag: str) -> ET.Element:
    """Parse one XML document, tolerating an optional Markdown XML fence."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:xml)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        root = ET.fromstring(cleaned.strip())
    except ET.ParseError as exc:
        raise ValueError(f"Invalid {expected_tag} XML output: {exc}") from exc
    if root.tag != expected_tag:
        raise ValueError(
            f"Expected root <{expected_tag}>, received <{root.tag}>."
        )
    return root


def _child_text(root: ET.Element, tag: str) -> str:
    matches = root.findall(tag)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one <{tag}> element.")
    return "".join(matches[0].itertext()).strip()


def parse_situation_summary_xml(text: str) -> dict[str, str]:
    root = _parse_xml_root(text, "situation")
    fields = (
        "user_goal",
        "current_stage",
        "current_environment",
        "available_evidence",
        "pending_objective",
        "constraints",
        "notes",
    )
    actual_tags = [child.tag for child in root]
    if actual_tags != list(fields):
        raise ValueError("Situation XML must contain exactly the required fields in order.")
    return {field: _child_text(root, field) for field in fields}


def parse_tool_summary_update_xml(text: str) -> dict[str, Any]:
    root = _parse_xml_root(text, "tool_summary")
    if [child.tag for child in root] != ["operations", "checklist"]:
        raise ValueError("Tool Summary XML must contain <operations> then <checklist>.")

    operations_element = root.find("operations")
    checklist_element = root.find("checklist")
    assert operations_element is not None and checklist_element is not None
    operations: list[dict[str, Any]] = []
    for element in operations_element:
        if element.tag != "operation":
            raise ValueError("Only <operation> elements are allowed in <operations>.")
        operation = element.get("type", "").upper()
        if operation not in {"ADD", "EDIT"}:
            raise ValueError(f"Invalid Tool Summary operation: {operation}")
        content = _child_text(element, "content")
        if not content:
            raise ValueError("Tool Summary operation is missing content.")
        item: dict[str, Any] = {"operation": operation, "content": content}
        if operation == "EDIT":
            try:
                item["insight_id"] = int(element.attrib["insight_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("EDIT operation is missing an integer insight_id.") from exc
        operations.append(item)

    checklist: list[str] = []
    for element in checklist_element:
        if element.tag != "item":
            raise ValueError("Only <item> elements are allowed in <checklist>.")
        content = "".join(element.itertext()).strip()
        if content:
            checklist.append(content)
    return {"operations": operations, "checklist": checklist}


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
