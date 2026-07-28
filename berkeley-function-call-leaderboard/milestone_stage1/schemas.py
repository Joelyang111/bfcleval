from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


NO_NEW_MILESTONE = "NO_NEW_MILESTONE"


@dataclass
class SituationSummary:
    user_goal: str = ""
    current_stage: str = ""
    current_environment: str = ""
    available_evidence: str = ""
    pending_objective: str = ""
    constraints: str = ""
    notes: str = ""

    def retrieval_text(self) -> str:
        return "\n".join(
            [
                f"User Goal: {self.user_goal}",
                f"Current Stage: {self.current_stage}",
                f"Current Environment: {self.current_environment}",
                f"Available Evidence: {self.available_evidence}",
                f"Pending Objective: {self.pending_objective}",
                f"Constraints: {self.constraints}",
                f"Notes: {self.notes}",
            ]
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SituationSummary":
        aliases = {
            "User Goal": "user_goal",
            "Current Stage": "current_stage",
            "Current Environment": "current_environment",
            "Available Evidence": "available_evidence",
            "Pending Objective": "pending_objective",
            "Constraints": "constraints",
            "Notes": "notes",
        }
        normalized = {aliases.get(key, key): value for key, value in raw.items()}
        return cls(
            **{
                name: str(normalized.get(name, ""))
                for name in cls.__dataclass_fields__
            }
        )


@dataclass
class ToolSummary:
    key_insights: list[dict[str, Any]] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ToolSummary":
        raw = raw or {}
        insights: list[dict[str, Any]] = []
        next_id = 1
        for item in raw.get("key_insights", []):
            if isinstance(item, str):
                insights.append({"id": next_id, "content": item})
            elif isinstance(item, dict) and item.get("content"):
                insight_id = item.get("id", next_id)
                try:
                    insight_id = int(insight_id)
                except (TypeError, ValueError):
                    insight_id = next_id
                insights.append(
                    {"id": insight_id, "content": str(item["content"])}
                )
            next_id = max(next_id, *(item["id"] + 1 for item in insights))
        return cls(
            key_insights=insights,
            checklist=[str(item) for item in raw.get("checklist", [])],
        )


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


@dataclass
class EdgeVersion:
    version: int
    operation: str
    tool_summary: ToolSummary
    trajectory_id: str
    reason: str = ""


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
    selection_basis: str = "embedding_then_bfcl_gt_state"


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
