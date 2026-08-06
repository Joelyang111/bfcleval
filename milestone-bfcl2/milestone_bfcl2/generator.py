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
    TOOL_SUMMARY_OPERATIONS_PROMPT,
)
from .utils import canonical_json


class MemoryGenerator(ABC):
    @abstractmethod
    def summarize_milestone(self, context: dict[str, Any]) -> MilestoneSummary:
        raise NotImplementedError

    @abstractmethod
    def plan_tool_summary(
        self,
        *,
        existing: list[KnowledgeItem],
        latest_failure: TrajectoryRecord | None,
        latest_success: TrajectoryRecord | None,
        fallback_success: TrajectoryRecord | None,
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

    def plan_tool_summary(
        self,
        *,
        existing: list[KnowledgeItem],
        latest_failure: TrajectoryRecord | None,
        latest_success: TrajectoryRecord | None,
        fallback_success: TrajectoryRecord | None,
    ) -> KnowledgePlan:
        success = latest_success or fallback_success
        operations: list[KnowledgeOperation] = []
        existing_text = "\n".join(item.content for item in existing)
        if success is not None:
            calls = [call for step in success.tool_calls for call in step]
            content = (
                "Use the validated tool sequence "
                + (", then ".join(calls) if calls else "no tool call")
                + "; verify the resulting environment before advancing."
            )
            if content not in existing_text:
                operations.append(KnowledgeOperation("ADD", content=content))
        if latest_failure is not None:
            error_type = str(latest_failure.bfcl_validation.get("error_type", "failed validation"))
            content = f"Avoid attempts that lead to {error_type}; check arguments and state before retrying."
            if content not in existing_text:
                operations.append(KnowledgeOperation("ADD", content=content))
        if not operations:
            operations.append(KnowledgeOperation("KEEP"))
        contradiction = bool(latest_failure and existing and not success)
        return KnowledgePlan(
            operations=operations,
            significant_change=contradiction,
            contradiction=contradiction,
            reason="Rule provider merged the latest validated and failed evidence.",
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
        return MilestoneSummary.from_dict(raw)

    def plan_tool_summary(
        self,
        *,
        existing: list[KnowledgeItem],
        latest_failure: TrajectoryRecord | None,
        latest_success: TrajectoryRecord | None,
        fallback_success: TrajectoryRecord | None,
    ) -> KnowledgePlan:
        payload = {
            "existing_items": [item.__dict__ for item in existing],
            "latest_failure": latest_failure.compact_text() if latest_failure else None,
            "latest_success": latest_success.compact_text() if latest_success else None,
            "fallback_similar_success": fallback_success.compact_text() if fallback_success else None,
        }
        operation_raw = parse_json_object(
            self.client.complete(TOOL_SUMMARY_OPERATIONS_PROMPT, canonical_json(payload))
        )
        operations = [
            KnowledgeOperation.from_dict(item)
            for item in operation_raw.get("operations", [])
        ] or [KnowledgeOperation("KEEP")]
        change_raw = parse_json_object(
            self.client.complete(
                TOOL_SUMMARY_CHANGE_PROMPT,
                canonical_json(
                    {
                        "old_items": payload["existing_items"],
                        "proposed_operations": [item.__dict__ for item in operations],
                        "evidence": payload,
                    }
                ),
            )
        )
        return KnowledgePlan(
            operations=operations,
            significant_change=bool(change_raw.get("significant_change", False)),
            contradiction=bool(change_raw.get("contradiction", False)),
            reason=str(change_raw.get("reason") or operation_raw.get("reason", "")),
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
        return KnowledgePlan.from_dict(raw)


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

