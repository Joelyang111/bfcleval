from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from .config import GeneratorConfig
from .llm_client import OpenAICompatibleChatClient
from .prompts import (
    MILESTONE_SYSTEM_PROMPT,
    SITUATION_SYSTEM_PROMPT,
    TOOL_SUMMARY_SYSTEM_PROMPT,
    milestone_user_prompt,
    situation_user_prompt,
    tool_summary_user_prompt,
)
from .schemas import NO_NEW_MILESTONE, SituationSummary, ToolSummary, TurnObservation
from .utils import canonical_json, parse_json_object


class MemoryGenerator(ABC):
    @abstractmethod
    def extract_milestone(self, observation: TurnObservation) -> str:
        raise NotImplementedError

    @abstractmethod
    def summarize_situation(
        self,
        observation: TurnObservation,
        existing: SituationSummary | None = None,
    ) -> SituationSummary:
        raise NotImplementedError

    @abstractmethod
    def update_tool_summary(
        self,
        source_milestone: str,
        target_milestone: str,
        existing: ToolSummary,
        successful_trajectory: dict[str, Any],
    ) -> tuple[str, ToolSummary, str]:
        raise NotImplementedError


class PromptMemoryGenerator(MemoryGenerator):
    def __init__(self, client: OpenAICompatibleChatClient):
        self.client = client

    def extract_milestone(self, observation: TurnObservation) -> str:
        response = self.client.complete(
            MILESTONE_SYSTEM_PROMPT,
            milestone_user_prompt(_observation_payload(observation)),
        )
        text = response.strip()
        if not text:
            raise ValueError("Milestone extractor returned empty output.")
        return text

    def summarize_situation(
        self,
        observation: TurnObservation,
        existing: SituationSummary | None = None,
    ) -> SituationSummary:
        payload = {
            "existing_situation_summary": (
                existing.__dict__ if existing is not None else {}
            ),
            "current_environment": observation.state_before,
            "conversation_history": observation.conversation_history,
            "previous_milestones": observation.previous_milestones,
            "current_query": observation.current_query,
            "available_functions": observation.available_functions,
        }
        raw = self.client.complete(
            SITUATION_SYSTEM_PROMPT, situation_user_prompt(payload)
        )
        return SituationSummary.from_dict(parse_json_object(raw))

    def update_tool_summary(
        self,
        source_milestone: str,
        target_milestone: str,
        existing: ToolSummary,
        successful_trajectory: dict[str, Any],
    ) -> tuple[str, ToolSummary, str]:
        payload = {
            "source_milestone": source_milestone,
            "target_milestone": target_milestone,
            "existing_tool_summary": existing.__dict__,
            "successful_trajectory": successful_trajectory,
        }
        raw = self.client.complete(
            TOOL_SUMMARY_SYSTEM_PROMPT, tool_summary_user_prompt(payload)
        )
        parsed = parse_json_object(raw)
        operation = str(parsed.get("operation", "REFINE")).upper()
        if operation not in {"KEEP", "REFINE", "ADD"}:
            raise ValueError(f"Invalid Tool Summary operation: {operation}")
        return (
            operation,
            ToolSummary.from_dict(parsed.get("tool_summary")),
            str(parsed.get("reason", "")),
        )


class RuleBasedMemoryGenerator(MemoryGenerator):
    """Deterministic fallback used to validate orchestration without API calls."""

    def extract_milestone(self, observation: TurnObservation) -> str:
        results = observation.flat_results()
        successful = [
            result
            for result in results
            if "error" not in result.lower() and "exception" not in result.lower()
        ]
        state_changed = canonical_json(observation.state_before) != canonical_json(
            observation.state_after
        )
        if not successful and not state_changed:
            return NO_NEW_MILESTONE
        previous = (
            observation.previous_milestones[-1]
            if observation.previous_milestones
            else "the initial task state"
        )
        evidence = successful[-2:] if successful else ["state change confirmed"]
        return (
            f"Building on {previous}, the current request has confirmed "
            f"{'; '.join(evidence)} and the resulting task state remains available."
        )

    def summarize_situation(
        self,
        observation: TurnObservation,
        existing: SituationSummary | None = None,
    ) -> SituationSummary:
        query_text = " ".join(
            str(item.get("content", "")) for item in observation.current_query
        ).strip()
        latest = (
            observation.previous_milestones[-1]
            if observation.previous_milestones
            else "m0: initial state"
        )
        evidence = observation.flat_results()[-3:]
        return SituationSummary(
            user_goal=query_text,
            current_stage=latest,
            current_environment=canonical_json(observation.state_before)[:1200],
            available_evidence="; ".join(evidence),
            pending_objective=query_text,
            constraints="Use only available functions and preserve confirmed state.",
            notes=(
                "Available functions: "
                + ", ".join(sorted(observation.available_functions))
            ),
        )

    def update_tool_summary(
        self,
        source_milestone: str,
        target_milestone: str,
        existing: ToolSummary,
        successful_trajectory: dict[str, Any],
    ) -> tuple[str, ToolSummary, str]:
        proposed_insight = {
            "content": (
                "Preserve confirmed context and verify every required condition "
                "before treating the milestone transition as complete."
            )
        }
        proposed_checks = [
            "required environment state matches the target milestone",
            "required result evidence has been confirmed",
        ]
        current_contents = {item["content"] for item in existing.key_insights}
        current_checks = set(existing.checklist)
        if (
            proposed_insight["content"] in current_contents
            and set(proposed_checks).issubset(current_checks)
        ):
            return "KEEP", existing, "The successful trajectory is already covered."
        summary = ToolSummary(
            key_insights=existing.key_insights
            + (
                []
                if proposed_insight["content"] in current_contents
                else [proposed_insight]
            ),
            checklist=existing.checklist
            + [item for item in proposed_checks if item not in current_checks],
        )
        operation = "ADD" if not existing.key_insights else "REFINE"
        return operation, summary, "Added missing stable success conditions."


def _observation_payload(observation: TurnObservation) -> dict[str, Any]:
    return {
        "current_query": observation.current_query,
        "previous_milestones": observation.previous_milestones,
        "state_before": observation.state_before,
        "state_after": observation.state_after,
        "tool_calls": observation.tool_calls,
        "tool_results": observation.tool_results,
        "available_functions": observation.available_functions,
    }


def build_memory_generator(config: GeneratorConfig) -> MemoryGenerator:
    if config.provider == "rule":
        return RuleBasedMemoryGenerator()
    if config.provider == "openai_compatible":
        import os

        client = OpenAICompatibleChatClient(
            model=config.model,
            base_url=os.getenv("OPENAI_BASE_URL", config.base_url),
            api_key=os.getenv(config.api_key_env, ""),
            temperature=config.temperature,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
        )
        return PromptMemoryGenerator(client)
    raise ValueError(f"Unknown memory generator provider: {config.provider}")
