from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


NO_NEW_MILESTONE = "NO_NEW_MILESTONE"


@dataclass
class SituationSummary:
    user_goal: str = ""
    current_stage: str = ""
    current_environment: list[str] = field(default_factory=list)
    pending_objective: str = ""
    constraints: list[str] = field(default_factory=list)
    available_tools: list[str] = field(default_factory=list)

    def retrieval_text(self) -> str:
        return "\n".join(
            [
                f"User Goal: {self.user_goal}",
                f"Current Stage: {self.current_stage}",
                "Current Environment: "
                + "; ".join(self.current_environment),
                f"Pending Objective: {self.pending_objective}",
                "Constraints: " + "; ".join(self.constraints),
                "Available Tools: " + "; ".join(self.available_tools),
            ]
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SituationSummary":
        aliases = {
            "User Goal": "user_goal",
            "Current Stage": "current_stage",
            "Current Environment": "current_environment",
            "Pending Objective": "pending_objective",
            "Constraints": "constraints",
            "Available Tools": "available_tools",
        }
        normalized = {aliases.get(key, key): value for key, value in raw.items()}
        current_environment = _normalized_string_list(
            normalized.get("current_environment")
        )
        # Preserve useful retrieval content when loading graphs written with
        # the former seven-field Situation Summary schema.
        current_environment.extend(
            f"Available evidence: {item}"
            for item in _normalized_string_list(
                normalized.get("available_evidence")
            )
            if f"Available evidence: {item}" not in current_environment
        )
        available_tools = _normalized_string_list(
            normalized.get("available_tools")
        )
        legacy_notes = _normalized_string_list(normalized.get("notes"))
        for note in legacy_notes:
            prefix = "available functions:"
            if note.lower().startswith(prefix):
                available_tools.extend(
                    item.strip()
                    for item in note[len(prefix) :].split(",")
                    if item.strip()
                )
        return cls(
            user_goal=str(normalized.get("user_goal", "")).strip(),
            current_stage=_normalized_stage(
                normalized.get("current_stage", "")
            ),
            current_environment=sorted(set(current_environment)),
            pending_objective=str(
                normalized.get("pending_objective", "")
            ).strip(),
            constraints=_normalized_string_list(
                normalized.get("constraints")
            ),
            available_tools=sorted(set(available_tools)),
        )


def _normalized_string_list(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return sorted(
        {
            str(item).strip()
            for item in values
            if item is not None and str(item).strip()
        }
    )


def _normalized_stage(value: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")


@dataclass
class ToolSummary:
    key_insights: list[dict[str, Any]] = field(default_factory=list)
    rules: list[dict[str, Any]] = field(default_factory=list)
    checklist: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ToolSummary":
        raw = raw or {}
        insights: list[dict[str, Any]] = []
        used_ids: set[int] = set()
        next_id = 1
        for item in raw.get("key_insights", []):
            if isinstance(item, str):
                content = item
                insight_id = next_id
            elif isinstance(item, dict) and item.get("content"):
                content = str(item["content"])
                try:
                    insight_id = int(item.get("id", next_id))
                except (TypeError, ValueError):
                    insight_id = next_id
            else:
                continue
            if (
                _summary_item_score(item.get("score", 2)) < 0
                if isinstance(item, dict)
                else False
            ):
                continue
            while insight_id <= 0 or insight_id in used_ids:
                insight_id = next_id
                next_id += 1
            insights.append(
                {
                    "id": insight_id,
                    "content": content,
                    "score": _summary_item_score(item.get("score", 2))
                    if isinstance(item, dict)
                    else 2.0,
                }
            )
            used_ids.add(insight_id)
            next_id = max(next_id, insight_id + 1)
        rules: list[dict[str, Any]] = []
        used_rule_ids: set[int] = set()
        next_rule_id = 1
        for item in raw.get("rules", []):
            if not isinstance(item, dict):
                continue
            condition = str(item.get("condition", "")).strip()
            action = str(item.get("action", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if not condition or not action or not reason:
                continue
            if _summary_item_score(item.get("score", 2)) < 0:
                continue
            try:
                rule_id = int(item.get("id", next_rule_id))
            except (TypeError, ValueError):
                rule_id = next_rule_id
            while rule_id <= 0 or rule_id in used_rule_ids:
                rule_id = next_rule_id
                next_rule_id += 1
            rules.append(
                {
                    "id": rule_id,
                    "condition": condition,
                    "action": action,
                    "reason": reason,
                    "score": _summary_item_score(item.get("score", 2)),
                }
            )
            used_rule_ids.add(rule_id)
            next_rule_id = max(next_rule_id, rule_id + 1)
        checklist: list[dict[str, Any]] = []
        used_checklist_ids: set[int] = set()
        next_checklist_id = 1
        for item in raw.get("checklist", []):
            if isinstance(item, str):
                content = item.strip()
                checklist_id = next_checklist_id
                score = 2.0
            elif isinstance(item, dict) and item.get("content"):
                content = str(item["content"]).strip()
                try:
                    checklist_id = int(item.get("id", next_checklist_id))
                except (TypeError, ValueError):
                    checklist_id = next_checklist_id
                score = _summary_item_score(item.get("score", 2))
            else:
                continue
            if score < 0:
                continue
            while checklist_id <= 0 or checklist_id in used_checklist_ids:
                checklist_id = next_checklist_id
                next_checklist_id += 1
            if content and all(item["content"] != content for item in checklist):
                checklist.append(
                    {
                        "id": checklist_id,
                        "content": content,
                        "score": score,
                    }
                )
                used_checklist_ids.add(checklist_id)
                next_checklist_id = max(next_checklist_id, checklist_id + 1)
        return cls(
            key_insights=insights,
            rules=rules,
            checklist=checklist,
        )


def _summary_item_score(value: Any) -> float:
    """Normalize a persisted summary-item score."""

    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 2.0
    return score


@dataclass
class TurnObservation:
    turn_index: int
    current_query: list[dict[str, Any]]
    previous_milestones: list[str]
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    tool_calls: list[list[str]]
    tool_results: list[list[str]]
    available_functions: list[str] = field(default_factory=list)
    conversation_history: list[dict[str, Any]] = field(default_factory=list)

    def flat_calls(self) -> list[str]:
        return [call for step in self.tool_calls for call in step]

    def flat_results(self) -> list[str]:
        return [result for step in self.tool_results for result in step]


@dataclass
class SuccessTrajectory:
    trajectory_id: str
    episode_index: int
    turn_index: int
    source_node: str
    target_node: str
    observation: TurnObservation
    milestone_text: str
    match_score: float
    match_margin: float
    bfcl_validation: dict[str, Any]
    source: str = "agent"


@dataclass
class FailureTrajectory:
    trajectory_id: str
    episode_index: int
    turn_index: int
    source_node: str
    target_node: str
    current_query: list[dict[str, Any]]
    tool_calls: list[list[str]]
    tool_results: list[list[str]]
    raw_responses: list[Any]
    milestone_text: str
    match_result: str
    match_scores: dict[str, float]
    bfcl_validation: dict[str, Any]
    attempt_index: int = 0
    state_before: dict[str, Any] = field(default_factory=dict)
    state_after: dict[str, Any] = field(default_factory=dict)
    query_steps: int = 0
    step_limit_reached: bool = False


@dataclass
class MilestoneNode:
    node_id: str
    milestone_text: str
    embedding: list[float]
    source: str = "bfcl_gt"
    # Legacy load-only field; new failures are stored on edges and in
    # MilestoneGraphData.failed_trajectories.
    failures: list[FailureTrajectory] = field(default_factory=list)


@dataclass
class EdgeVersion:
    version: int
    operation: str
    tool_summary: ToolSummary
    trajectory_id: str
    reason: str = ""
    reference_trajectory_id: str = ""
    trajectory_summary: dict[str, Any] = field(default_factory=dict)
    merge_update: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeMemory:
    edge_id: str
    source: str
    target: str
    situation_summary: SituationSummary
    situation_embedding: list[float]
    tool_summary: ToolSummary
    success_trajectory_ids: list[str] = field(default_factory=list)
    failure_trajectory_ids: list[str] = field(default_factory=list)
    support_count: int = 0
    versions: list[EdgeVersion] = field(default_factory=list)


@dataclass
class TurnTimelineEntry:
    turn_index: int
    source_node: str
    target_node: str
    transition_type: str
    query: list[dict[str, Any]]


@dataclass
class MilestoneGraphData:
    case_id: str
    embedding_provider: str
    embedding_model: str
    nodes: dict[str, MilestoneNode] = field(default_factory=dict)
    edges: dict[str, EdgeMemory] = field(default_factory=dict)
    timeline: list[TurnTimelineEntry] = field(default_factory=list)
    successful_trajectories: dict[str, SuccessTrajectory] = field(default_factory=dict)
    failed_trajectories: dict[str, FailureTrajectory] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MilestoneMatch:
    result: str
    matched_node: str | None
    scores: dict[str, float]
    best_score: float
    margin: float
    update_eligible: bool = False
    gt_candidates: list[str] = field(default_factory=list)
    selection_basis: str = "situation_edge_retrieval"


@dataclass
class EpisodeTurnResult:
    turn_index: int
    source_node: str
    expected_target: str
    matched_target: str | None
    success: bool
    match: MilestoneMatch
    bfcl_validation: dict[str, Any]
    edge_id: str | None
    tool_calls: list[list[str]]
    tool_results: list[list[str]]
    raw_responses: list[Any]
    milestone_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    query_latency_seconds: float = 0.0
    attempt_count: int = 1
    query_steps: int = 0
    step_limit_reached: bool = False
    memory_retrieval: dict[str, Any] = field(default_factory=dict)
    memory_update: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    episode_index: int
    mode: str
    success: bool
    completed_turns: int
    first_failure_turn: int | None
    turns: list[EpisodeTurnResult]
    elapsed_seconds: float = 0.0


def dataclass_to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: dataclass_to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): dataclass_to_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    return value
