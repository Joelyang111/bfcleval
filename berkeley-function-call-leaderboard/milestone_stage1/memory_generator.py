from __future__ import annotations

import json
import re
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
    parse_json_object,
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
        target_milestone: str,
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
        if text == NO_NEW_MILESTONE:
            return text
        parsed = parse_json_object(text)
        required = (
            "stage",
            "progress",
            "current_state",
        )
        if set(parsed) != set(required):
            raise ValueError(
                "Milestone output must contain exactly: "
                + ", ".join(required)
            )
        stage = re.sub(
            r"[^a-z0-9]+",
            "_",
            str(parsed["stage"]).strip().lower(),
        ).strip("_")
        if not stage:
            raise ValueError("Milestone field stage must not be empty.")
        normalized: dict[str, Any] = {"stage": stage}
        for key in required[1:]:
            value = parsed[key]
            if not isinstance(value, list):
                raise ValueError(f"Milestone field {key} must be a list.")
            normalized[key] = sorted(
                {
                    str(item).strip()
                    for item in value
                    if str(item).strip()
                }
            )
        return json.dumps(
            normalized,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def summarize_situation(
        self,
        observation: TurnObservation,
        target_milestone: str,
        existing: SituationSummary | None = None,
    ) -> SituationSummary:
        payload = {
            "existing_situation_summary": (
                existing.__dict__ if existing is not None else {}
            ),
            "target_milestone": target_milestone,
            "state_before": observation.state_before,
            "conversation_history": observation.conversation_history,
            "previous_milestones": observation.previous_milestones,
            "current_query": observation.current_query,
            "available_functions": observation.available_functions,
        }
        raw = self.client.complete(
            SITUATION_SYSTEM_PROMPT, situation_user_prompt(payload)
        )
        parsed = parse_json_object(raw)
        required = (
            "user_goal",
            "current_stage",
            "current_environment",
            "pending_objective",
            "constraints",
            "available_tools",
        )
        if set(parsed) != set(required):
            raise ValueError(
                "Situation Summary output must contain exactly: "
                + ", ".join(required)
            )
        for key in ("current_environment", "constraints", "available_tools"):
            if not isinstance(parsed[key], list):
                raise ValueError(
                    f"Situation Summary field {key} must be a list."
                )
        return SituationSummary.from_dict(parsed)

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
            "success_or_failure": (
                "success" if trajectory_success else "failure"
            ),
            "trajectory": trajectory,
            "failure_reason": failure_reason,
            "ground_truth_trajectory": ground_truth_trajectory,
        }
        raw = self.client.complete(
            tool_summary_system_prompt(trajectory_success),
            tool_summary_user_prompt(payload),
        )
        parsed = parse_tool_summary_update_xml(raw)
        if set(parsed) != {"operations", "checklist"}:
            raise ValueError(
                "Tool Summary update must contain exactly: "
                "operations, checklist"
            )
        operations = parsed["operations"]
        checklist = parsed["checklist"]
        if not isinstance(operations, list) or not isinstance(checklist, list):
            raise ValueError(
                "Tool Summary operations and checklist must be lists."
            )
        normalized_operations: list[dict[str, Any]] = []
        for item in operations:
            if not isinstance(item, dict):
                raise ValueError("Tool Summary operation must be an object.")
            operation = str(item.get("operation", "")).upper()
            if operation not in {"ADD", "EDIT"}:
                raise ValueError(
                    f"Invalid Tool Summary operation: {operation}"
                )
            content = str(item.get("content", "")).strip()
            if not content:
                raise ValueError(
                    "Tool Summary operation is missing content."
                )
            normalized = {"operation": operation, "content": content}
            if operation == "EDIT":
                insight_id = item.get("insight_id")
                if not isinstance(insight_id, int):
                    raise ValueError(
                        "EDIT operation is missing an integer insight_id."
                    )
                normalized["insight_id"] = insight_id
            normalized_operations.append(normalized)
        return {
            "operations": normalized_operations,
            "checklist": [
                str(item).strip()
                for item in checklist
                if str(item).strip()
            ],
        }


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
        target_milestone: str,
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
        try:
            latest_stage = str(json.loads(latest).get("stage", latest))
        except (json.JSONDecodeError, AttributeError):
            latest_stage = latest
        return SituationSummary.from_dict(
            {
                "user_goal": query_text,
                "current_stage": latest_stage,
                "current_environment": (
                    [canonical_json(observation.state_before)[:1200]]
                    if observation.state_before
                    else []
                ),
                "pending_objective": target_milestone,
                "constraints": [],
                "available_tools": sorted(
                    observation.available_functions
                ),
            }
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
            checklist = [
                "required environment state matches the target milestone",
                "required result evidence confirmed",
            ]
        else:
            content = (
                "Do not advance on unsupported assumptions; verify required "
                "conditions and tool outcomes before committing the transition."
            )
            checklist = [
                *existing_summary.checklist,
                "transition prerequisites verified",
            ]
        existing_contents = {
            str(item["content"])
            for item in existing_summary.key_insights
        }
        operations = (
            []
            if content in existing_contents
            else [{"operation": "ADD", "content": content}]
        )
        return {
            "operations": operations,
            "checklist": list(dict.fromkeys(checklist)),
        }


def _observation_payload(observation: TurnObservation) -> dict[str, Any]:
    return {
        "current_query": observation.current_query,
        "previous_milestones": observation.previous_milestones,
        "state_before": observation.state_before,
        "state_after": observation.state_after,
        "tool_calls": observation.tool_calls,
        "tool_results": observation.tool_results,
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
