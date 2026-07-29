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
        cleaned = re.sub(
            r"^```(?:xml)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        root = ET.fromstring(cleaned.strip())
    except ET.ParseError as exc:
        raise ValueError(
            f"Invalid {expected_tag} XML output: {exc}"
        ) from exc
    if root.tag != expected_tag:
        raise ValueError(
            f"Expected root <{expected_tag}>, received <{root.tag}>."
        )
    return root


def _element_text(element: ET.Element) -> str:
    return "".join(element.itertext()).strip()


def _rule_fields(element: ET.Element, context: str) -> dict[str, str]:
    if [child.tag for child in element] != [
        "condition",
        "action",
        "reason",
    ]:
        raise ValueError(
            f"{context} must contain condition, action, then reason."
        )
    fields = {
        child.tag: _element_text(child)
        for child in element
    }
    if not all(fields.values()):
        raise ValueError(
            f"{context} condition, action, and reason must not be empty."
        )
    return fields


def _item_texts(parent: ET.Element, context: str) -> list[str]:
    items = []
    for element in parent:
        if element.tag != "item":
            raise ValueError(f"Only <item> elements are allowed in {context}.")
        if content := _element_text(element):
            items.append(content)
    return items


def parse_trajectory_summary_xml(text: str) -> dict[str, Any]:
    root = _parse_xml_root(text, "trajectory_summary")
    if [child.tag for child in root] != [
        "analysis",
        "insights",
        "rules",
        "checklist",
    ]:
        raise ValueError(
            "Trajectory Summary XML must contain analysis, insights, rules, "
            "then checklist."
        )
    analysis_element, insights_element, rules_element, checklist_element = root
    analysis = _element_text(analysis_element)
    if not analysis:
        raise ValueError("Trajectory Summary analysis must not be empty.")

    insights: list[str] = []
    for element in insights_element:
        if element.tag != "insight":
            raise ValueError("Only <insight> elements are allowed in <insights>.")
        if content := _element_text(element):
            insights.append(content)

    rules: list[dict[str, str]] = []
    for element in rules_element:
        if element.tag != "rule":
            raise ValueError("Only <rule> elements are allowed in <rules>.")
        rules.append(_rule_fields(element, "Trajectory rule"))
    return {
        "analysis": analysis,
        "insights": insights,
        "rules": rules,
        "checklist": _item_texts(
            checklist_element, "trajectory checklist"
        ),
    }


def parse_tool_summary_merge_xml(text: str) -> dict[str, Any]:
    root = _parse_xml_root(text, "tool_summary_update")
    if [child.tag for child in root] != [
        "insight_operations",
        "rule_operations",
        "checklist",
    ]:
        raise ValueError(
            "Tool Summary update XML must contain insight_operations, "
            "rule_operations, then checklist."
        )
    target_edge_id = str(root.get("target_edge_id", "")).strip()
    if not target_edge_id:
        raise ValueError(
            "Tool Summary update is missing target_edge_id."
        )

    (
        insight_operations_element,
        rule_operations_element,
        checklist_element,
    ) = root

    insight_operations: list[dict[str, Any]] = []
    for element in insight_operations_element:
        if element.tag != "operation":
            raise ValueError(
                "Only <operation> elements are allowed in insight_operations."
            )
        operation = element.get("type", "").upper()
        if operation not in {"ADD", "REFINE", "EDIT"}:
            raise ValueError(
                f"Invalid Tool Summary insight operation: {operation}"
            )
        if [child.tag for child in element] != ["content"]:
            raise ValueError(
                "Each insight operation must contain exactly one content."
            )
        content = _element_text(element[0])
        if not content:
            raise ValueError(
                "Tool Summary insight operation is missing content."
            )
        item: dict[str, Any] = {
            "operation": operation,
            "content": content,
        }
        if operation != "ADD":
            try:
                item["insight_id"] = int(element.attrib["insight_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{operation} insight operation is missing an integer "
                    "insight_id."
                ) from exc
        insight_operations.append(item)

    rule_operations: list[dict[str, Any]] = []
    for element in rule_operations_element:
        if element.tag != "operation":
            raise ValueError(
                "Only <operation> elements are allowed in rule_operations."
            )
        operation = element.get("type", "").upper()
        if operation not in {"ADD", "REFINE", "EDIT"}:
            raise ValueError(
                f"Invalid Tool Summary rule operation: {operation}"
            )
        fields = _rule_fields(element, "Rule operation")
        item = {
            "operation": operation,
            **fields,
        }
        if operation != "ADD":
            try:
                item["rule_id"] = int(element.attrib["rule_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{operation} rule operation is missing an integer rule_id."
                ) from exc
        rule_operations.append(item)

    return {
        "target_edge_id": target_edge_id,
        "insight_operations": insight_operations,
        "rule_operations": rule_operations,
        "checklist": _item_texts(
            checklist_element, "Tool Summary checklist"
        ),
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
