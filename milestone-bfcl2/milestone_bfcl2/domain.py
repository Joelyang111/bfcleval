from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .utils import canonical_json


@dataclass(frozen=True)
class MilestoneSummary:
    user_query: str
    current_stage: str
    current_state: str
    confirmed_progress: str
    terminal: bool = False

    @property
    def stage(self) -> str:
        return self.current_stage

    @property
    def progress(self) -> list[str]:
        return _summary_list(self.confirmed_progress)

    @property
    def user_goal(self) -> list[str]:
        return _summary_list(self.user_query)

    def embedding_text(self) -> str:
        return "\n".join(
            [
                f"User Goal: {canonical_json(self.user_goal)}",
                f"Stage: {self.stage}",
                f"Current State: {canonical_json(_summary_list(self.current_state))}",
                f"Progress: {canonical_json(self.progress)}",
                f"Terminal: {str(self.terminal).lower()}",
            ]
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MilestoneSummary":
        # Graph snapshots created before the milestone-schema change retain the
        # former scalar fields and remain readable.
        if "stage" in raw:
            return cls(
                user_query=_summary_text(raw.get("user_goal", [])),
                current_stage=str(raw.get("stage", "")),
                current_state=_summary_text(raw.get("current_state", [])),
                confirmed_progress=_summary_text(raw.get("progress", [])),
                terminal=bool(raw.get("terminal", False)),
            )
        return cls(
            user_query=str(raw.get("user_query", "")),
            current_stage=str(raw.get("current_stage", "")),
            current_state=str(raw.get("current_state", "")),
            confirmed_progress=str(raw.get("confirmed_progress", "")),
            terminal=bool(raw.get("terminal", False)),
        )


def _summary_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _summary_list(value: str) -> list[str]:
    return [item for item in value.split("\n") if item]


@dataclass
class KnowledgeItem:
    item_id: str
    content: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KnowledgeItem":
        return cls(item_id=str(raw["item_id"]), content=str(raw["content"]))


@dataclass
class KnowledgeOperation:
    operation: str
    item_id: str = ""
    content: str = ""
    reason: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KnowledgeOperation":
        return cls(
            operation=str(raw.get("operation", "KEEP")).upper(),
            item_id=str(raw.get("item_id", "")),
            content=str(raw.get("content", "")),
            reason=str(raw.get("reason", "")),
        )


@dataclass
class KnowledgePlan:
    operations: list[KnowledgeOperation] = field(default_factory=list)
    significant_change: bool = False
    contradiction: bool = False
    reason: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KnowledgePlan":
        return cls(
            operations=[
                KnowledgeOperation.from_dict(item)
                for item in raw.get("operations", [])
                if isinstance(item, dict)
            ],
            significant_change=bool(raw.get("significant_change", False)),
            contradiction=bool(raw.get("contradiction", False)),
            reason=str(raw.get("reason", "")),
        )


@dataclass
class ToolSummary:
    """Stage1-compatible, structured procedural memory for one graph edge."""

    key_insights: list[dict[str, Any]] = field(default_factory=list)
    rules: list[dict[str, Any]] = field(default_factory=list)
    checklist: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ToolSummary":
        raw = raw or {}
        return cls(
            key_insights=_normalise_summary_items(raw.get("key_insights", []), "insight"),
            rules=_normalise_summary_items(raw.get("rules", []), "rule"),
            checklist=_normalise_summary_items(raw.get("checklist", []), "checklist"),
        )


def _normalise_summary_items(values: Any, kind: str) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    result: list[dict[str, Any]] = []
    used: set[int] = set()
    for raw in values:
        item = {"content": raw} if isinstance(raw, str) else raw
        if not isinstance(item, dict):
            continue
        if kind == "rule":
            fields = {key: str(item.get(key, "")).strip() for key in ("condition", "action", "reason")}
            if not all(fields.values()):
                continue
        else:
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            fields = {"content": content}
        try:
            item_id = int(item.get("id", len(result) + 1))
        except (TypeError, ValueError):
            item_id = len(result) + 1
        while item_id < 1 or item_id in used:
            item_id += 1
        result.append({"id": item_id, **fields})
        used.add(item_id)
    return result


def apply_tool_summary_update(summary: ToolSummary, update: dict[str, Any]) -> ToolSummary:
    result = ToolSummary.from_dict(asdict(summary))
    _apply_summary_operations(result.key_insights, update.get("insight_operations", []), "insight")
    _apply_summary_operations(result.rules, update.get("rule_operations", []), "rule")
    _apply_summary_operations(result.checklist, update.get("checklist_operations", []), "checklist")
    return result


def _apply_summary_operations(items: list[dict[str, Any]], operations: Any, kind: str) -> None:
    if not isinstance(operations, list):
        return
    id_key = f"{kind}_id"
    for operation in operations:
        if not isinstance(operation, dict):
            continue
        name = str(operation.get("operation", "")).upper()
        if kind == "checklist" and name == "REMOVE":
            items[:] = [item for item in items if item["content"] != str(operation.get("content", ""))]
            continue
        if name == "ADD":
            if kind == "rule":
                fields = {key: str(operation.get(key, "")).strip() for key in ("condition", "action", "reason")}
                if not all(fields.values()) or any(
                    all(item[key] == fields[key] for key in fields) for item in items
                ):
                    continue
            else:
                fields = {"content": str(operation.get("content", "")).strip()}
                if not fields["content"] or any(item["content"] == fields["content"] for item in items):
                    continue
            items.append({"id": max((item["id"] for item in items), default=0) + 1, **fields})
            continue
        try:
            item_id = int(operation.get(id_key, 0))
        except (TypeError, ValueError):
            continue
        index = next((i for i, item in enumerate(items) if item["id"] == item_id), None)
        if index is None:
            continue
        if name == "DELETE":
            del items[index]
        elif name in {"REFINE", "EDIT"}:
            if kind == "rule":
                fields = {key: str(operation.get(key, "")).strip() for key in ("condition", "action", "reason")}
                if all(fields.values()):
                    items[index] = {"id": item_id, **fields}
            else:
                content = str(operation.get("content", "")).strip()
                if content:
                    items[index] = {"id": item_id, "content": content}


@dataclass
class MilestoneNode:
    node_id: str
    summary: MilestoneSummary
    embedding: list[float]
    created_batch: int
    created_event_id: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MilestoneNode":
        return cls(
            node_id=str(raw["node_id"]),
            summary=MilestoneSummary.from_dict(raw["summary"]),
            embedding=[float(item) for item in raw.get("embedding", [])],
            created_batch=int(raw.get("created_batch", 0)),
            created_event_id=str(raw.get("created_event_id", "")),
        )


@dataclass
class ClusterMember:
    node_id: str
    similarity: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClusterMember":
        return cls(node_id=str(raw["node_id"]), similarity=float(raw["similarity"]))


@dataclass
class ClusterState:
    owner_node_id: str
    members: list[ClusterMember] = field(default_factory=list)
    version: int = 0
    last_changed_batch: int = 0

    def signature(self) -> tuple[tuple[str, float], ...]:
        return tuple((item.node_id, round(item.similarity, 8)) for item in self.members)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClusterState":
        return cls(
            owner_node_id=str(raw["owner_node_id"]),
            members=[ClusterMember.from_dict(item) for item in raw.get("members", [])],
            version=int(raw.get("version", 0)),
            last_changed_batch=int(raw.get("last_changed_batch", 0)),
        )


@dataclass
class SummaryVersion:
    version: int
    batch_id: int
    trajectory_id: str
    operations: list[KnowledgeOperation]
    significant_change: bool
    contradiction: bool
    reason: str
    items_after: list[KnowledgeItem]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SummaryVersion":
        return cls(
            version=int(raw["version"]),
            batch_id=int(raw.get("batch_id", 0)),
            trajectory_id=str(raw.get("trajectory_id", "")),
            operations=[KnowledgeOperation.from_dict(item) for item in raw.get("operations", [])],
            significant_change=bool(raw.get("significant_change", False)),
            contradiction=bool(raw.get("contradiction", False)),
            reason=str(raw.get("reason", "")),
            items_after=[KnowledgeItem.from_dict(item) for item in raw.get("items_after", [])],
        )


@dataclass
class ToolSummaryEdge:
    edge_id: str
    source_node_id: str
    destination_node_id: str | None
    items: list[KnowledgeItem] = field(default_factory=list)
    success_trajectory_ids: list[str] = field(default_factory=list)
    failure_trajectory_ids: list[str] = field(default_factory=list)
    supported_insight_ids: list[str] = field(default_factory=list)
    versions: list[SummaryVersion] = field(default_factory=list)
    tool_summary: ToolSummary = field(default_factory=ToolSummary)

    def text(self) -> str:
        return canonical_json(asdict(self.tool_summary))

    def refresh_legacy_items(self) -> None:
        """Keep old graph-level insight code working during the schema migration."""
        values = [
            item["content"] for item in self.tool_summary.key_insights
        ] + [
            f"When {item['condition']}: {item['action']} Because {item['reason']}"
            for item in self.tool_summary.rules
        ]
        self.items = [KnowledgeItem(f"k{index}", value) for index, value in enumerate(values, 1)]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ToolSummaryEdge":
        destination = raw.get("destination_node_id")
        summary = ToolSummary.from_dict(raw.get("tool_summary"))
        if not raw.get("tool_summary"):
            summary = ToolSummary.from_dict(
                {"key_insights": [item.get("content", "") for item in raw.get("items", []) if isinstance(item, dict)]}
            )
        edge = cls(
            edge_id=str(raw["edge_id"]),
            source_node_id=str(raw["source_node_id"]),
            destination_node_id=(
                str(destination) if destination is not None else None
            ),
            items=[KnowledgeItem.from_dict(item) for item in raw.get("items", [])],
            success_trajectory_ids=[str(item) for item in raw.get("success_trajectory_ids", [])],
            failure_trajectory_ids=[str(item) for item in raw.get("failure_trajectory_ids", [])],
            supported_insight_ids=[str(item) for item in raw.get("supported_insight_ids", [])],
            versions=[SummaryVersion.from_dict(item) for item in raw.get("versions", [])],
            tool_summary=summary,
        )
        edge.refresh_legacy_items()
        return edge


@dataclass
class InsightVersion:
    version: int
    batch_id: int
    trigger: str
    operations: list[KnowledgeOperation]
    reason: str
    evidence_edge_ids: list[str]
    items_after: list[KnowledgeItem]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "InsightVersion":
        return cls(
            version=int(raw["version"]),
            batch_id=int(raw.get("batch_id", 0)),
            trigger=str(raw.get("trigger", "")),
            operations=[KnowledgeOperation.from_dict(item) for item in raw.get("operations", [])],
            reason=str(raw.get("reason", "")),
            evidence_edge_ids=[str(item) for item in raw.get("evidence_edge_ids", [])],
            items_after=[KnowledgeItem.from_dict(item) for item in raw.get("items_after", [])],
        )


@dataclass
class InsightNode:
    insight_id: str
    owner_node_id: str
    items: list[KnowledgeItem] = field(default_factory=list)
    support_edge_ids: list[str] = field(default_factory=list)
    small_change_count: int = 0
    major_change_pending: bool = False
    versions: list[InsightVersion] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(f"- {item.content}" for item in self.items)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "InsightNode":
        return cls(
            insight_id=str(raw["insight_id"]),
            owner_node_id=str(raw["owner_node_id"]),
            items=[KnowledgeItem.from_dict(item) for item in raw.get("items", [])],
            support_edge_ids=[str(item) for item in raw.get("support_edge_ids", [])],
            small_change_count=int(raw.get("small_change_count", 0)),
            major_change_pending=bool(raw.get("major_change_pending", False)),
            versions=[InsightVersion.from_dict(item) for item in raw.get("versions", [])],
        )


@dataclass
class MemoryEvidence:
    evidence_type: str
    source_id: str
    source_node_id: str
    similarity: float
    confidence: float
    granularity: str
    content: str
    trajectory_id: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MemoryEvidence":
        return cls(
            evidence_type=str(raw.get("evidence_type", "")),
            source_id=str(raw.get("source_id", "")),
            source_node_id=str(raw.get("source_node_id", "")),
            similarity=float(raw.get("similarity", 0.0)),
            confidence=float(raw.get("confidence", 0.0)),
            granularity=str(raw.get("granularity", "summary")),
            content=str(raw.get("content", "")),
            trajectory_id=str(raw.get("trajectory_id", "")),
        )


@dataclass
class MemoryInjection:
    matched_node_id: str | None
    match_similarity: float
    candidates: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[MemoryEvidence] = field(default_factory=list)
    prompt_text: str = ""

    @classmethod
    def empty(cls) -> "MemoryInjection":
        return cls(matched_node_id=None, match_similarity=0.0)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "MemoryInjection":
        raw = raw or {}
        return cls(
            matched_node_id=raw.get("matched_node_id"),
            match_similarity=float(raw.get("match_similarity", 0.0)),
            candidates=list(raw.get("candidates", [])),
            evidence=[MemoryEvidence.from_dict(item) for item in raw.get("evidence", [])],
            prompt_text=str(raw.get("prompt_text", "")),
        )


@dataclass
class TurnExecution:
    turn_index: int
    source_summary: MilestoneSummary
    destination_summary: MilestoneSummary | None
    query_messages: list[dict[str, Any]]
    next_query_messages: list[dict[str, Any]]
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    available_functions: list[str]
    tool_calls: list[list[str]]
    tool_results: list[list[str]]
    raw_responses: list[Any]
    success: bool
    bfcl_validation: dict[str, Any]
    memory_injection: MemoryInjection
    input_tokens: int = 0
    output_tokens: int = 0
    query_latency_seconds: float = 0.0
    query_steps: int = 0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TurnExecution":
        return cls(
            turn_index=int(raw["turn_index"]),
            source_summary=MilestoneSummary.from_dict(raw["source_summary"]),
            destination_summary=(
                MilestoneSummary.from_dict(raw["destination_summary"])
                if raw.get("destination_summary")
                else None
            ),
            query_messages=list(raw.get("query_messages", [])),
            next_query_messages=list(raw.get("next_query_messages", [])),
            state_before=dict(raw.get("state_before", {})),
            state_after=dict(raw.get("state_after", {})),
            available_functions=[str(item) for item in raw.get("available_functions", [])],
            tool_calls=[list(step) for step in raw.get("tool_calls", [])],
            tool_results=[list(step) for step in raw.get("tool_results", [])],
            raw_responses=list(raw.get("raw_responses", [])),
            success=bool(raw.get("success", False)),
            bfcl_validation=dict(raw.get("bfcl_validation", {})),
            memory_injection=MemoryInjection.from_dict(raw.get("memory_injection")),
            input_tokens=int(raw.get("input_tokens", 0)),
            output_tokens=int(raw.get("output_tokens", 0)),
            query_latency_seconds=float(raw.get("query_latency_seconds", 0.0)),
            query_steps=int(raw.get("query_steps", 0)),
        )


@dataclass
class EpisodeExecution:
    episode_id: str
    batch_id: int
    worker_id: int
    case_id: str
    repetition: int
    mode: str
    success: bool
    turns: list[TurnExecution]
    elapsed_seconds: float = 0.0
    bfcl_validation: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EpisodeExecution":
        return cls(
            episode_id=str(raw["episode_id"]),
            batch_id=int(raw.get("batch_id", 0)),
            worker_id=int(raw.get("worker_id", 0)),
            case_id=str(raw["case_id"]),
            repetition=int(raw.get("repetition", 0)),
            mode=str(raw.get("mode", "stage2")),
            success=bool(raw.get("success", False)),
            turns=[TurnExecution.from_dict(item) for item in raw.get("turns", [])],
            elapsed_seconds=float(raw.get("elapsed_seconds", 0.0)),
            bfcl_validation=dict(raw.get("bfcl_validation", {})),
            error=str(raw.get("error", "")),
        )


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    episode_id: str
    batch_id: int
    case_id: str
    turn_index: int
    source_node_id: str
    destination_node_id: str | None
    success: bool
    query_messages: list[dict[str, Any]]
    next_query_messages: list[dict[str, Any]]
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    tool_calls: list[list[str]]
    tool_results: list[list[str]]
    raw_responses: list[Any]
    bfcl_validation: dict[str, Any]
    memory_injection: MemoryInjection

    def compact_text(self) -> str:
        return canonical_json(
            {
                "success": self.success,
                "query": self.query_messages,
                "calls": self.tool_calls,
                "results": self.tool_results,
                "validation": self.bfcl_validation,
            }
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrajectoryRecord":
        return cls(
            trajectory_id=str(raw["trajectory_id"]),
            episode_id=str(raw["episode_id"]),
            batch_id=int(raw.get("batch_id", 0)),
            case_id=str(raw["case_id"]),
            turn_index=int(raw["turn_index"]),
            source_node_id=str(raw["source_node_id"]),
            destination_node_id=raw.get("destination_node_id"),
            success=bool(raw.get("success", False)),
            query_messages=list(raw.get("query_messages", [])),
            next_query_messages=list(raw.get("next_query_messages", [])),
            state_before=dict(raw.get("state_before", {})),
            state_after=dict(raw.get("state_after", {})),
            tool_calls=[list(step) for step in raw.get("tool_calls", [])],
            tool_results=[list(step) for step in raw.get("tool_results", [])],
            raw_responses=list(raw.get("raw_responses", [])),
            bfcl_validation=dict(raw.get("bfcl_validation", {})),
            memory_injection=MemoryInjection.from_dict(raw.get("memory_injection")),
        )


@dataclass
class GraphUpdateEvent:
    event_id: str
    batch_id: int
    episode_id: str
    turn_index: int
    event_type: str
    target_id: str
    detail: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GraphUpdateEvent":
        return cls(
            event_id=str(raw["event_id"]),
            batch_id=int(raw.get("batch_id", 0)),
            episode_id=str(raw.get("episode_id", "")),
            turn_index=int(raw.get("turn_index", -1)),
            event_type=str(raw.get("event_type", "")),
            target_id=str(raw.get("target_id", "")),
            detail=dict(raw.get("detail", {})),
        )


@dataclass
class BatchRecord:
    batch_id: int
    mode: str
    graph_version_before: int
    graph_version_after: int
    episode_ids: list[str]
    serial_merge_order: list[str]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BatchRecord":
        return cls(
            batch_id=int(raw["batch_id"]),
            mode=str(raw.get("mode", "stage2")),
            graph_version_before=int(raw.get("graph_version_before", 0)),
            graph_version_after=int(raw.get("graph_version_after", 0)),
            episode_ids=[str(item) for item in raw.get("episode_ids", [])],
            serial_merge_order=[str(item) for item in raw.get("serial_merge_order", [])],
        )


@dataclass
class GraphData:
    schema_version: int = 3
    graph_version: int = 0
    embedding_provider: str = ""
    embedding_model: str = ""
    nodes: dict[str, MilestoneNode] = field(default_factory=dict)
    edges: dict[str, ToolSummaryEdge] = field(default_factory=dict)
    clusters: dict[str, ClusterState] = field(default_factory=dict)
    insights: dict[str, InsightNode] = field(default_factory=dict)
    trajectories: dict[str, TrajectoryRecord] = field(default_factory=dict)
    pending_failure_ids: dict[str, list[str]] = field(default_factory=dict)
    events: list[GraphUpdateEvent] = field(default_factory=list)
    batches: list[BatchRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GraphData":
        return cls(
            schema_version=int(raw.get("schema_version", 2)),
            graph_version=int(raw.get("graph_version", 0)),
            embedding_provider=str(raw.get("embedding_provider", "")),
            embedding_model=str(raw.get("embedding_model", "")),
            nodes={key: MilestoneNode.from_dict(value) for key, value in raw.get("nodes", {}).items()},
            edges={key: ToolSummaryEdge.from_dict(value) for key, value in raw.get("edges", {}).items()},
            clusters={key: ClusterState.from_dict(value) for key, value in raw.get("clusters", {}).items()},
            insights={key: InsightNode.from_dict(value) for key, value in raw.get("insights", {}).items()},
            trajectories={key: TrajectoryRecord.from_dict(value) for key, value in raw.get("trajectories", {}).items()},
            pending_failure_ids={key: [str(item) for item in value] for key, value in raw.get("pending_failure_ids", {}).items()},
            events=[GraphUpdateEvent.from_dict(item) for item in raw.get("events", [])],
            batches=[BatchRecord.from_dict(item) for item in raw.get("batches", [])],
        )


@dataclass
class MilestoneResolution:
    node_id: str | None
    similarity: float
    candidates: list[dict[str, Any]]
    created: bool = False


def apply_knowledge_operations(
    existing: list[KnowledgeItem], operations: list[KnowledgeOperation]
) -> list[KnowledgeItem]:
    output = [KnowledgeItem(item.item_id, item.content) for item in existing]
    by_id = {item.item_id: item for item in output}
    next_index = 1
    while f"k{next_index}" in by_id:
        next_index += 1

    for operation in operations:
        action = operation.operation.upper()
        if action == "KEEP":
            continue
        if action == "ADD":
            item_id = operation.item_id.strip()
            if not item_id or item_id in by_id:
                while f"k{next_index}" in by_id:
                    next_index += 1
                item_id = f"k{next_index}"
                next_index += 1
            if operation.content.strip():
                item = KnowledgeItem(item_id, operation.content.strip())
                output.append(item)
                by_id[item_id] = item
        elif action in {"EDIT", "CHANGE"}:
            if operation.item_id in by_id and operation.content.strip():
                by_id[operation.item_id].content = operation.content.strip()
        elif action == "DELETE":
            if operation.item_id in by_id:
                target = by_id.pop(operation.item_id)
                output.remove(target)
        else:
            raise ValueError(f"Unsupported knowledge operation: {operation.operation}")
    return output
