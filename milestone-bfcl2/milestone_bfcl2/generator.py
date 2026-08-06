from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any

from .config import GeneratorConfig
from .domain import (
    KnowledgeItem,
    KnowledgeOperation,
    KnowledgePlan,
    MilestoneSummary,
    TrajectoryRecord,
)
from .llm import OpenAICompatibleChatClient, parse_json_object
from .prompts import (
    INSIGHT_OPERATIONS_PROMPT,
    MILESTONE_PROMPT,
    TOOL_SUMMARY_CHANGE_PROMPT,
    tool_summary_change_user_prompt,
    tool_summary_merger_system_prompt,
    tool_summary_merger_user_prompt,
    tool_summary_verifier_system_prompt,
    tool_summary_verifier_user_prompt,
    trajectory_writer_system_prompt,
    trajectory_writer_user_prompt,
)
from .utils import canonical_json


class MemoryGenerator(ABC):
    @abstractmethod
    def summarize_milestone(self, context: dict[str, Any]) -> MilestoneSummary:
        raise NotImplementedError

    @abstractmethod
    def write_trajectory_summary(
        self,
        *,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None,
        source_milestone: str,
        target_milestone: str,
        reference_trajectories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def merge_tool_summary(
        self, *, trajectory_summary: dict[str, Any], all_tool_summaries: list[dict[str, Any]], target_edge_id: str
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def verify_tool_summary(
        self, *, trajectory_summary: dict[str, Any], all_tool_summaries: list[dict[str, Any]], target_edge_id: str, changed_items: dict[str, list[dict[str, Any]]]
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def assess_tool_summary_change(
        self,
        *,
        target_edge_id: str,
        tool_summary_before: dict[str, Any],
        trajectory_summary: dict[str, Any],
        merge_update: dict[str, Any],
        verification_update: dict[str, Any],
        tool_summary_after: dict[str, Any],
    ) -> KnowledgePlan:
        raise NotImplementedError

    @abstractmethod
    def plan_insight(
        self,
        *,
        existing: list[KnowledgeItem],
        evidence: dict[str, Any],
    ) -> KnowledgePlan:
        raise NotImplementedError


class RuleBasedMemoryGenerator(MemoryGenerator):
    """Deterministic provider for tests and orchestration validation."""

    def summarize_milestone(self, context: dict[str, Any]) -> MilestoneSummary:
        query = str(context.get("next_query") or context.get("current_query") or "")
        terminal = bool(context.get("terminal", False))
        progress = str(context.get("confirmed_progress", ""))
        if terminal:
            stage = "task complete"
        elif context.get("previous_milestone"):
            stage = "ready for next turn"
        else:
            stage = "initial turn"
        return MilestoneSummary(
            user_query=query,
            current_stage=stage,
            current_state=canonical_json(context.get("current_state", {})),
            confirmed_progress=progress or "No progress has been confirmed yet.",
            terminal=terminal,
        )

    def write_trajectory_summary(
        self,
        *,
        trajectory: dict[str, Any], trajectory_success: bool, failure_reason: str | None,
        source_milestone: str, target_milestone: str,
        reference_trajectories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        calls = [call for step in trajectory.get("tool_calls", []) for call in step]
        if trajectory_success:
            if not calls:
                return {
                    "analysis": (
                        "The official BFCL checker accepted an empty-call "
                        "turn, so the correct action was to wait for the "
                        "missing user information or newly available function."
                    ),
                    "insights": [
                        "When required information or capability is unavailable, abstaining from tool calls preserves the environment state."
                    ],
                    "rules": [
                        {
                            "condition": "A required parameter is absent or no available function can satisfy the request.",
                            "action": "Do not guess or invoke a tool; clearly request the missing information or explain that an appropriate function is unavailable, then wait for the next turn.",
                            "reason": "A successful empty-call BFCL turn confirms that acting without the prerequisite would be speculative.",
                        }
                    ],
                    "checklist": [
                        "the required parameter or newly supplied function is available before tool execution resumes"
                    ],
                }
            return {"analysis": "Validated trajectory reached the target.", "insights": [], "rules": ([{"condition": "When this milestone transition is required.", "action": f"Use the validated sequence: {', then '.join(calls) or 'no tool call'}; verify the resulting state.", "reason": "Validation confirmed this transition."}] if calls else []), "checklist": ["required resulting environment state is confirmed"]}
        return {"analysis": failure_reason or "BFCL validation failed.", "insights": [], "rules": [{"condition": "When the required state or result is unconfirmed.", "action": "Avoid advancing; instead verify outcomes and missing prerequisites.", "reason": "Unconfirmed state caused validation failure."}], "checklist": ["required transition prerequisites are confirmed"]}

    def merge_tool_summary(self, *, trajectory_summary: dict[str, Any], all_tool_summaries: list[dict[str, Any]], target_edge_id: str) -> dict[str, Any]:
        target = next(item for item in all_tool_summaries if item["edge_id"] == target_edge_id)["tool_summary"]
        existing_insights = {item["content"] for item in target.get("key_insights", [])}
        existing_rules = {(item["condition"], item["action"], item["reason"]) for item in target.get("rules", [])}
        existing_checklist = {item["content"] for item in target.get("checklist", [])}
        return {"target_edge_id": target_edge_id,
            "insight_operations": [{"operation":"ADD","content":item} for item in trajectory_summary["insights"] if item not in existing_insights],
            "rule_operations": [{"operation":"ADD", **item} for item in trajectory_summary["rules"] if (item["condition"], item["action"], item["reason"]) not in existing_rules],
            "checklist_operations": [{"operation":"ADD","content":item} for item in trajectory_summary["checklist"] if item not in existing_checklist]}

    def verify_tool_summary(self, **_: Any) -> dict[str, Any]:
        return {"target_edge_id": _.get("target_edge_id", ""), "insight_operations": [], "rule_operations": [], "checklist_operations": []}

    def assess_tool_summary_change(self, **payload: Any) -> KnowledgePlan:
        operations = [
            item
            for key in ("insight_operations", "rule_operations", "checklist_operations")
            for item in payload["merge_update"].get(key, [])
        ]
        significant = any(
            str(item.get("operation", "")).upper() in {"EDIT", "REFINE", "REMOVE", "DELETE"}
            for item in operations
        ) or len(operations) >= 3
        return KnowledgePlan(
            significant_change=significant,
            contradiction=any(str(item.get("operation", "")).upper() in {"EDIT", "REMOVE"} for item in operations),
            reason="Rule-based materiality assessment of Tool Summary operations.",
        )

    def plan_insight(
        self,
        *,
        existing: list[KnowledgeItem],
        evidence: dict[str, Any],
    ) -> KnowledgePlan:
        summaries = [str(item) for item in evidence.get("tool_summaries", []) if item]
        if not summaries:
            return KnowledgePlan(
                operations=[KnowledgeOperation("KEEP")],
                reason="No supported tool summaries are available.",
            )
        content = (
            "Prefer tool sequences supported by successful neighboring milestones, "
            "validate state after each sequence, and use failure evidence as a caution."
        )
        if any(item.content == content for item in existing):
            operations = [KnowledgeOperation("KEEP")]
        else:
            operations = [KnowledgeOperation("ADD", content=content)]
        return KnowledgePlan(operations=operations, reason="Derived from cluster evidence.")


class PromptMemoryGenerator(MemoryGenerator):
    def __init__(self, client: OpenAICompatibleChatClient):
        self.client = client

    def summarize_milestone(self, context: dict[str, Any]) -> MilestoneSummary:
        raw = parse_json_object(
            self.client.complete(MILESTONE_PROMPT, canonical_json(context))
        )
        raw["terminal"] = bool(context.get("terminal", False))
        return MilestoneSummary.from_dict(raw)

    def write_trajectory_summary(
        self,
        *,
        trajectory: dict[str, Any], trajectory_success: bool, failure_reason: str | None,
        source_milestone: str, target_milestone: str,
        reference_trajectories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        references = reference_trajectories or []
        raw = parse_json_object(
            self.client.complete(
                trajectory_writer_system_prompt(
                    trajectory_success,
                ),
                trajectory_writer_user_prompt(
                    {
                        "source_milestone": source_milestone,
                        "target_milestone": target_milestone,
                        "success_or_failure": (
                            "success" if trajectory_success else "failure"
                        ),
                        "trajectory": trajectory,
                        "failure_reason": failure_reason,
                        "reference_trajectories": references,
                    }
                ),
            )
        )
        return _validate_trajectory_summary(raw)

    def merge_tool_summary(self, *, trajectory_summary: dict[str, Any], all_tool_summaries: list[dict[str, Any]], target_edge_id: str) -> dict[str, Any]:
        raw = parse_json_object(self.client.complete(tool_summary_merger_system_prompt(all_tool_summaries), tool_summary_merger_user_prompt({"target_edge_id": target_edge_id, "trajectory_summary": trajectory_summary})))
        return _validate_tool_summary_update(raw, target_edge_id)

    def verify_tool_summary(self, *, trajectory_summary: dict[str, Any], all_tool_summaries: list[dict[str, Any]], target_edge_id: str, changed_items: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        raw = parse_json_object(self.client.complete(tool_summary_verifier_system_prompt(all_tool_summaries), tool_summary_verifier_user_prompt({"target_edge_id": target_edge_id, "trajectory_summary": trajectory_summary, "changed_items": changed_items})))
        return _validate_tool_summary_update(raw, target_edge_id, delete_only=True)

    def assess_tool_summary_change(
        self,
        *,
        target_edge_id: str,
        tool_summary_before: dict[str, Any],
        trajectory_summary: dict[str, Any],
        merge_update: dict[str, Any],
        verification_update: dict[str, Any],
        tool_summary_after: dict[str, Any],
    ) -> KnowledgePlan:
        raw = parse_json_object(
            self.client.complete(
                TOOL_SUMMARY_CHANGE_PROMPT,
                tool_summary_change_user_prompt(
                    {
                        "target_edge_id": target_edge_id,
                        "tool_summary_before": tool_summary_before,
                        "trajectory_summary": trajectory_summary,
                        "merge_update": merge_update,
                        "verification_update": verification_update,
                        "tool_summary_after": tool_summary_after,
                    }
                ),
            )
        )
        if set(raw) != {"significant_change", "contradiction", "reason"}:
            raise ValueError("Invalid Tool Summary change assessment schema.")
        if not isinstance(raw["significant_change"], bool) or not isinstance(raw["contradiction"], bool) or not isinstance(raw["reason"], str):
            raise ValueError("Invalid Tool Summary change assessment types.")
        return KnowledgePlan(
            significant_change=raw["significant_change"],
            contradiction=raw["contradiction"],
            reason=raw["reason"].strip(),
        )

    def plan_insight(
        self,
        *,
        existing: list[KnowledgeItem],
        evidence: dict[str, Any],
    ) -> KnowledgePlan:
        raw = parse_json_object(
            self.client.complete(
                INSIGHT_OPERATIONS_PROMPT,
                canonical_json(
                    {
                        "existing_items": [item.__dict__ for item in existing],
                        "evidence": evidence,
                    }
                ),
            )
        )
        return _validate_insight_plan(raw)


def _validate_trajectory_summary(raw: dict[str, Any]) -> dict[str, Any]:
    required = {"analysis", "insights", "rules", "checklist"}
    if set(raw) != required or not isinstance(raw["analysis"], str):
        raise ValueError("Invalid trajectory summary schema.")
    if not all(isinstance(raw[key], list) for key in required - {"analysis"}):
        raise ValueError("Trajectory summary collections must be arrays.")
    if not all(isinstance(item, str) for key in ("insights", "checklist") for item in raw[key]):
        raise ValueError("Trajectory insights and checklist must contain strings.")
    if not all(isinstance(item, dict) and all(isinstance(item.get(key), str) and item[key] for key in ("condition", "action", "reason")) for item in raw["rules"]):
        raise ValueError("Trajectory rules must contain condition, action, and reason.")
    return raw


def _validate_insight_plan(raw: dict[str, Any]) -> KnowledgePlan:
    if set(raw) != {"operations", "reason"} or not isinstance(raw["operations"], list) or not isinstance(raw["reason"], str):
        raise ValueError("Invalid Insight update schema.")
    operations: list[KnowledgeOperation] = []
    for item in raw["operations"]:
        if not isinstance(item, dict):
            raise ValueError("Insight operation must be an object.")
        operation = str(item.get("operation", "")).upper()
        if operation == "KEEP":
            if set(item) != {"operation"}:
                raise ValueError("KEEP must not include additional Insight fields.")
            operations.append(KnowledgeOperation("KEEP"))
        elif operation == "ADD":
            if set(item) != {"operation", "content"} or not isinstance(item["content"], str) or not item["content"].strip():
                raise ValueError("Invalid Insight ADD operation.")
            operations.append(KnowledgeOperation("ADD", content=item["content"].strip()))
        elif operation in {"EDIT", "DELETE"}:
            required = {"operation", "item_id"} | ({"content"} if operation == "EDIT" else set())
            if set(item) != required or not isinstance(item["item_id"], str) or not item["item_id"]:
                raise ValueError(f"Invalid Insight {operation} operation.")
            if operation == "EDIT" and (not isinstance(item["content"], str) or not item["content"].strip()):
                raise ValueError("Insight EDIT content must be non-empty.")
            operations.append(KnowledgeOperation(operation, item_id=item["item_id"], content=item.get("content", "").strip()))
        else:
            raise ValueError(f"Unsupported Insight operation: {operation}")
    return KnowledgePlan(operations=operations or [KnowledgeOperation("KEEP")], reason=raw["reason"].strip())


def _validate_tool_summary_update(raw: dict[str, Any], target_edge_id: str, *, delete_only: bool = False) -> dict[str, Any]:
    required = {"target_edge_id", "insight_operations", "rule_operations", "checklist_operations"}
    if set(raw) != required or raw["target_edge_id"] != target_edge_id:
        raise ValueError("Invalid Tool Summary update target or schema.")
    if not all(isinstance(raw[key], list) for key in required - {"target_edge_id"}):
        raise ValueError("Tool Summary operations must be arrays.")
    if delete_only:
        for key in ("insight_operations", "rule_operations", "checklist_operations"):
            if any(str(item.get("operation", "")).upper() != "DELETE" for item in raw[key] if isinstance(item, dict)):
                raise ValueError("Tool Summary verifier may only return DELETE operations.")
    return raw


def build_generator(config: GeneratorConfig) -> MemoryGenerator:
    if config.provider == "rule":
        return RuleBasedMemoryGenerator()
    if config.provider == "openai_compatible":
        return PromptMemoryGenerator(
            OpenAICompatibleChatClient(
                model=config.model,
                base_url=os.getenv("OPENAI_BASE_URL", config.base_url),
                api_key=os.getenv(config.api_key_env, ""),
                temperature=config.temperature,
                timeout_seconds=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        )
    raise ValueError(f"Unknown generator provider: {config.provider}")
