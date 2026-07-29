from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .config import GeneratorConfig
from .llm_client import OpenAICompatibleChatClient
from .prompts import (
    MILESTONE_SYSTEM_PROMPT,
    SITUATION_SYSTEM_PROMPT,
    milestone_user_prompt,
    situation_user_prompt,
    tool_summary_system_prompt,
    tool_summary_user_prompt,
)
from .schemas import NO_NEW_MILESTONE, SituationSummary, ToolSummary, TurnObservation
from .utils import (
    canonical_json,
    parse_situation_summary_xml,
    parse_tool_summary_update_xml,
)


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
        existing_summary: ToolSummary,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str = "",
        target_milestone: str = "",
        ground_truth_trajectory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        return SituationSummary.from_dict(parse_situation_summary_xml(raw))

    def update_tool_summary(
        self,
        existing_summary: ToolSummary,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str = "",
        target_milestone: str = "",
        ground_truth_trajectory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not trajectory_success and ground_truth_trajectory is None:
            raise ValueError(
                "Failed trajectory updates require a same-turn ground-truth trajectory."
            )
        payload = {
            "source_milestone": source_milestone,
            "target_milestone": target_milestone,
            "existing_summary": existing_summary.__dict__,
            "success_or_failure": "success" if trajectory_success else "failure",
            "trajectory": trajectory,
            "failure_reason": failure_reason,
            "ground_truth_trajectory": ground_truth_trajectory,
        }
        raw = self.client.complete(
            tool_summary_system_prompt(trajectory_success),
            tool_summary_user_prompt(payload),
        )
        parsed = parse_tool_summary_update_xml(raw)
        operations = parsed.get("operations", [])
        checklist = parsed.get("checklist", [])
        if not isinstance(operations, list) or not isinstance(checklist, list):
            raise ValueError("Tool Summary update must contain operations and checklist lists.")
        for item in operations:
            if not isinstance(item, dict):
                raise ValueError("Tool Summary operation must be an object.")
            operation = str(item.get("operation", "")).upper()
            if operation not in {"ADD", "EDIT"}:
                raise ValueError(f"Invalid Tool Summary operation: {operation}")
            if not str(item.get("content", "")).strip():
                raise ValueError("Tool Summary operation is missing content.")
            if operation == "EDIT" and not isinstance(item.get("insight_id"), int):
                raise ValueError("EDIT operation is missing an integer insight_id.")
        return {"operations": operations, "checklist": checklist}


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
        existing_summary: ToolSummary,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str = "",
        target_milestone: str = "",
        ground_truth_trajectory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if trajectory_success:
            content = (
                "Verify that all required conditions are confirmed before "
                "treating the milestone transition as complete."
            )
            checks = [
                "required environment state matches the target milestone",
                "required result evidence confirmed",
            ]
        else:
            content = (
                "Do not advance on unsupported assumptions; verify required "
                "conditions and tool outcomes before committing the transition."
            )
            checks = list(existing_summary.checklist) + [
                "transition prerequisites verified",
            ]
        existing_contents = {
            str(item["content"]) for item in existing_summary.key_insights
        }
        operations = (
            [] if content in existing_contents else [{"operation": "ADD", "content": content}]
        )
        return {
            "operations": operations,
            "checklist": list(dict.fromkeys(checks)),
        }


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
