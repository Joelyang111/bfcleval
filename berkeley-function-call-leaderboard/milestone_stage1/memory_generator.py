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
    tool_summary_merger_system_prompt,
    tool_summary_merger_user_prompt,
    tool_summary_verifier_system_prompt,
    tool_summary_verifier_user_prompt,
    trajectory_writer_system_prompt,
    trajectory_writer_user_prompt,
)
from .schemas import NO_NEW_MILESTONE, SituationSummary, ToolSummary, TurnObservation
from .utils import (
    canonical_json,
    parse_json_object,
    parse_tool_summary_merge_json,
    parse_trajectory_summary_json,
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
    def write_trajectory_summary(
        self,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str,
        target_milestone: str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def merge_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def verify_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
        changed_items: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        raise NotImplementedError


class PromptMemoryGenerator(MemoryGenerator):
    def __init__(self, client: OpenAICompatibleChatClient):
        self.client = client

    def _complete_and_parse_trajectory(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        attempts = max(1, int(getattr(self.client, "max_retries", 3)))
        correction = ""
        last_error: ValueError | None = None
        for attempt in range(attempts):
            raw = self.client.complete(
                system_prompt,
                user_prompt + correction,
            )
            try:
                return parse_trajectory_summary_json(raw)
            except ValueError as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                correction = (
                    "\n\nYour previous response failed JSON validation with "
                    f"this error: {exc}\n"
                    "Return a corrected trajectory summary JSON object only. "
                    "It must contain exactly these keys: analysis, insights, "
                    "rules, and checklist. Do not include Markdown or "
                    "explanatory text outside the JSON object.\n"
                    + "Previous invalid response:\n"
                    + f"{raw}"
                )
        raise ValueError(
            "Trajectory writer returned invalid JSON after "
            f"{attempts} attempts: {last_error}"
        ) from last_error

    def _complete_and_parse_tool_summary(
        self,
        system_prompt: str,
        user_prompt: str,
        target_edge_id: str,
        *,
        delete_only: bool = False,
        allowed_delete_ids: dict[str, set[int]] | None = None,
    ) -> dict[str, Any]:
        attempts = max(1, int(getattr(self.client, "max_retries", 3)))
        correction = ""
        last_error: ValueError | None = None
        for attempt in range(attempts):
            raw = self.client.complete(
                system_prompt,
                user_prompt + correction,
            )
            try:
                parsed = parse_tool_summary_merge_json(raw)
                if parsed["target_edge_id"] != target_edge_id:
                    raise ValueError(
                        "Tool Summary merger returned the wrong "
                        "target_edge_id: "
                        f"{parsed['target_edge_id']} != {target_edge_id}"
                    )
                operations = [
                    *parsed["insight_operations"],
                    *parsed["rule_operations"],
                    *parsed["checklist_operations"],
                ]
                if delete_only:
                    if any(item["operation"] != "DELETE" for item in operations):
                        raise ValueError(
                            "Tool Summary verifier must return DELETE "
                            "operations only."
                        )
                    if allowed_delete_ids is not None:
                        for key, id_key in (
                            ("insight_operations", "insight_id"),
                            ("rule_operations", "rule_id"),
                            ("checklist_operations", "checklist_id"),
                        ):
                            unexpected = {
                                int(item[id_key])
                                for item in parsed[key]
                                if int(item[id_key])
                                not in allowed_delete_ids.get(key, set())
                            }
                            if unexpected:
                                raise ValueError(
                                    "Tool Summary verifier attempted to "
                                    f"delete unchanged item IDs: {sorted(unexpected)}"
                                )
                elif any(item["operation"] == "DELETE" for item in operations):
                    raise ValueError(
                        "Tool Summary merger must not return DELETE operations; "
                        "deletion is reserved for the verifier."
                    )
                return parsed
            except ValueError as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                correction = (
                    "\n\nYour previous response failed JSON validation with "
                    f"this error: {exc}\n"
                    "Return a corrected Tool Summary update JSON object only. "
                    "Do not repeat the invalid structure. Every item in "
                    "insight_operations must follow the exact schema. Use an "
                    "empty operation array when no operation is needed. "
                )
                correction += (
                    "Every operation must be DELETE; do not return a complete "
                    "checklist.\n"
                    if delete_only
                    else "Return checklist changes only as ADD or REMOVE items; "
                    "DELETE is reserved for the verifier. Do not return a "
                    "complete checklist.\n"
                )
                correction += f"Previous invalid response:\n{raw}"
        raise ValueError(
            "Tool Summary merger returned invalid JSON after "
            f"{attempts} attempts: {last_error}"
        ) from last_error

    def extract_milestone(self, observation: TurnObservation) -> str:
        prompt = milestone_user_prompt(_observation_payload(observation))
        attempts = max(1, int(getattr(self.client, "max_retries", 3)))
        correction = ""
        last_error: ValueError | None = None
        for attempt in range(attempts):
            response = self.client.complete(MILESTONE_SYSTEM_PROMPT, prompt + correction)
            text = response.strip()
            try:
                if not text:
                    raise ValueError("Milestone extractor returned empty output.")
                if text == NO_NEW_MILESTONE:
                    return text
                parsed = parse_json_object(text)
                required = ("stage", "progress", "current_state")
                if set(parsed) != set(required):
                    raise ValueError(
                        "Milestone output must contain exactly: "
                        + ", ".join(required)
                    )
                stage = re.sub(
                    r"[^a-z0-9]+", "_", str(parsed["stage"]).strip().lower()
                ).strip("_")
                if not stage:
                    raise ValueError("Milestone field stage must not be empty.")
                normalized: dict[str, Any] = {"stage": stage}
                for key in required[1:]:
                    value = parsed[key]
                    if not isinstance(value, list):
                        raise ValueError(
                            f"Milestone field {key} must be a list."
                        )
                    normalized[key] = sorted(
                        {
                            str(item).strip()
                            for item in value
                            if str(item).strip()
                        }
                    )
                return json.dumps(
                    normalized, ensure_ascii=False, separators=(",", ":")
                )
            except ValueError as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                correction = (
                    "\n\nYour previous response failed validation with this error: "
                    f"{exc}\nReturn only NO_NEW_MILESTONE or one valid JSON object "
                    "with exactly stage, progress, and current_state."
                )
        raise ValueError(
            "Milestone extractor returned invalid output after "
            f"{attempts} attempts: {last_error}"
        ) from last_error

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

    def write_trajectory_summary(
        self,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str,
        target_milestone: str,
    ) -> dict[str, Any]:
        payload = {
            "source_milestone": source_milestone,
            "target_milestone": target_milestone,
            "success_or_failure": (
                "success" if trajectory_success else "failure"
            ),
            "trajectory": trajectory,
            "failure_reason": failure_reason,
        }
        return self._complete_and_parse_trajectory(
            trajectory_writer_system_prompt(trajectory_success),
            trajectory_writer_user_prompt(payload),
        )

    def merge_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
    ) -> dict[str, Any]:
        return self._complete_and_parse_tool_summary(
            tool_summary_merger_system_prompt(all_tool_summaries),
            tool_summary_merger_user_prompt(
                {
                    "target_edge_id": target_edge_id,
                    "trajectory_summary": trajectory_summary,
                }
            ),
            target_edge_id,
        )

    def verify_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
        changed_items: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        update = self._complete_and_parse_tool_summary(
            tool_summary_verifier_system_prompt(all_tool_summaries),
            tool_summary_verifier_user_prompt(
                {
                    "target_edge_id": target_edge_id,
                    "trajectory_summary": trajectory_summary,
                    "changed_items": changed_items,
                }
            ),
            target_edge_id,
            delete_only=True,
            allowed_delete_ids={
                "insight_operations": {
                    int(item["insight_id"])
                    for item in changed_items["insights"]
                },
                "rule_operations": {
                    int(item["rule_id"])
                    for item in changed_items["rules"]
                },
                "checklist_operations": {
                    int(item["checklist_id"])
                    for item in changed_items["checklist"]
                },
            },
        )
        return update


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

    def write_trajectory_summary(
        self,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        failure_reason: str | None = None,
        *,
        source_milestone: str,
        target_milestone: str,
    ) -> dict[str, Any]:
        if trajectory_success:
            analysis = "The required conditions and result evidence were confirmed."
            insight = (
                "Verify that all required conditions are confirmed before "
                "treating the milestone transition as complete."
            )
            rule = {
                "condition": "When a milestone transition depends on tool effects.",
                "action": "Confirm the required result and resulting state before advancing.",
                "reason": "Observed evidence prevents unsupported completion claims.",
            }
            checklist = [
                "required environment state matches the target milestone",
                "required result evidence confirmed",
            ]
        else:
            analysis = failure_reason or "BFCL turn validation failed."
            insight = (
                "Do not advance on unsupported assumptions; verify required "
                "conditions and tool outcomes before committing the transition."
            )
            rule = {
                "condition": "When tool results or prerequisites are not confirmed.",
                "action": "Avoid advancing; instead inspect outcomes and establish missing prerequisites.",
                "reason": "Unsupported assumptions can leave the target transition incomplete.",
            }
            checklist = ["transition prerequisites verified"]
        return {
            "analysis": analysis,
            "insights": [insight],
            "rules": [rule],
            "checklist": checklist,
        }

    def merge_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
    ) -> dict[str, Any]:
        target = next(
            item
            for item in all_tool_summaries
            if item["edge_id"] == target_edge_id
        )
        existing_summary = ToolSummary.from_dict(target["tool_summary"])
        existing_insights = {
            str(item["content"]) for item in existing_summary.key_insights
        }
        insight_operations = [
            {
                "operation": "ADD",
                "content": str(item),
            }
            for item in trajectory_summary.get("insights", [])
            if str(item) not in existing_insights
        ]
        existing_rules = {
            (
                str(item["condition"]),
                str(item["action"]),
                str(item["reason"]),
            )
            for item in existing_summary.rules
        }
        rule_operations = [
            {
                "operation": "ADD",
                "condition": str(item["condition"]),
                "action": str(item["action"]),
                "reason": str(item["reason"]),
            }
            for item in trajectory_summary.get("rules", [])
            if (
                str(item["condition"]),
                str(item["action"]),
                str(item["reason"]),
            )
            not in existing_rules
        ]
        existing_checklist = {
            str(item["content"])
            for item in existing_summary.checklist
        }
        checklist_operations = [
            {
                "operation": "ADD",
                "content": str(item),
            }
            for item in trajectory_summary.get("checklist", [])
            if str(item) not in existing_checklist
        ]
        return {
            "target_edge_id": target_edge_id,
            "insight_operations": insight_operations,
            "rule_operations": rule_operations,
            "checklist_operations": checklist_operations,
        }

    def verify_tool_summary(
        self,
        trajectory_summary: dict[str, Any],
        all_tool_summaries: list[dict[str, Any]],
        target_edge_id: str,
        changed_items: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        return {
            "target_edge_id": target_edge_id,
            "insight_operations": [],
            "rule_operations": [],
            "checklist_operations": [],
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
