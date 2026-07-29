from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import ThresholdConfig
from .embedding import Embedder
from .schemas import (
    EdgeMemory,
    EdgeVersion,
    FailureTrajectory,
    MilestoneGraphData,
    MilestoneMatch,
    MilestoneNode,
    NO_NEW_MILESTONE,
    SituationSummary,
    SuccessTrajectory,
    ToolSummary,
    TurnObservation,
    TurnTimelineEntry,
    dataclass_to_dict,
)
from .utils import cosine_similarity


class GraphStore:
    def __init__(
        self,
        data: MilestoneGraphData,
        embedder: Embedder,
        thresholds: ThresholdConfig,
    ):
        self.data = data
        self.embedder = embedder
        self.thresholds = thresholds

    @classmethod
    def create(
        cls, case_id: str, embedder: Embedder, thresholds: ThresholdConfig
    ) -> "GraphStore":
        data = MilestoneGraphData(
            case_id=case_id,
            embedding_provider=embedder.provider_name,
            embedding_model=embedder.model_name,
        )
        return cls(data, embedder, thresholds)

    @classmethod
    def load(
        cls,
        path: str | Path,
        embedder: Embedder,
        thresholds: ThresholdConfig,
    ) -> "GraphStore":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        data = _graph_from_dict(raw)
        if data.embedding_provider != embedder.provider_name:
            raise ValueError(
                "Graph embedding provider does not match the configured provider: "
                f"{data.embedding_provider} != {embedder.provider_name}"
            )
        if data.embedding_model != embedder.model_name:
            raise ValueError(
                "Graph embedding model does not match the configured model: "
                f"{data.embedding_model} != {embedder.model_name}"
            )
        return cls(data, embedder, thresholds)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.tmp")
        temp.write_text(
            json.dumps(
                dataclass_to_dict(self.data), indent=2, ensure_ascii=False
            )
            + "\n",
            encoding="utf-8",
        )
        temp.replace(target)

    def add_node(
        self, node_id: str, milestone_text: str, source: str = "bfcl_gt"
    ) -> MilestoneNode:
        if node_id in self.data.nodes:
            raise ValueError(f"Milestone node already exists: {node_id}")
        node = MilestoneNode(
            node_id=node_id,
            milestone_text=milestone_text,
            embedding=self.embedder.embed(milestone_text),
            source=source,
        )
        self.data.nodes[node_id] = node
        return node

    def add_timeline_entry(self, entry: TurnTimelineEntry) -> None:
        if entry.turn_index != len(self.data.timeline):
            raise ValueError("Timeline entries must be added in turn order.")
        self.data.timeline.append(entry)

    def rank_milestones_by_embedding(
        self,
        current_node: str,
        milestone_text: str,
    ) -> MilestoneMatch:
        """Select the nearest milestone before any GT state validation."""

        if not self.data.nodes:
            return MilestoneMatch(
                result="NO_MILESTONE_NODES",
                matched_node=None,
                scores={},
                best_score=0.0,
                margin=0.0,
                update_eligible=False,
                gt_candidates=[],
                selection_basis="embedding",
            )

        comparison_text = (
            self.data.nodes[current_node].milestone_text
            if milestone_text.strip() == NO_NEW_MILESTONE
            else milestone_text
        )
        online_embedding = self.embedder.embed(comparison_text)
        scores = {
            node_id: cosine_similarity(
                online_embedding, self.data.nodes[node_id].embedding
            )
            for node_id in self.data.nodes
        }
        ordered = sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )
        matched, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else 0.0
        return MilestoneMatch(
            result="EMBEDDING_NEAREST",
            matched_node=matched,
            scores=scores,
            best_score=best_score,
            margin=best_score - second_score,
            update_eligible=matched != current_node,
            gt_candidates=[],
            selection_basis="embedding",
        )

    def retrieve_edge(
        self, source: str, situation: SituationSummary
    ) -> tuple[EdgeMemory | None, float]:
        candidates = [
            edge for edge in self.data.edges.values() if edge.source == source
        ]
        if not candidates:
            return None, 0.0
        query_embedding = self.embedder.embed(situation.retrieval_text())
        scored = [
            (
                edge,
                cosine_similarity(query_embedding, edge.situation_embedding),
            )
            for edge in candidates
        ]
        edge, score = max(scored, key=lambda item: item[1])
        if score < self.thresholds.situation_retrieval:
            return None, score
        return edge, score

    def find_situation_edge(
        self, source: str, target: str, situation: SituationSummary
    ) -> tuple[EdgeMemory | None, float]:
        candidates = [
            edge
            for edge in self.data.edges.values()
            if edge.source == source and edge.target == target
        ]
        if not candidates:
            return None, 0.0
        query_embedding = self.embedder.embed(situation.retrieval_text())
        scored = [
            (
                edge,
                cosine_similarity(query_embedding, edge.situation_embedding),
            )
            for edge in candidates
        ]
        return max(scored, key=lambda item: item[1])

    def create_edge(
        self,
        source: str,
        target: str,
        situation: SituationSummary,
        tool_summary: ToolSummary,
        trajectory_id: str,
        trajectory_success: bool,
        operation: str,
        reason: str,
        reference_trajectory_id: str = "",
        trajectory_summary: dict[str, Any] | None = None,
        merge_update: dict[str, Any] | None = None,
    ) -> EdgeMemory:
        edge_id = self.next_edge_id(source, target)
        version = EdgeVersion(
            version=1,
            operation=operation,
            tool_summary=deepcopy(tool_summary),
            trajectory_id=trajectory_id,
            reason=reason,
            reference_trajectory_id=reference_trajectory_id,
            trajectory_summary=deepcopy(trajectory_summary or {}),
            merge_update=deepcopy(merge_update or {}),
        )
        edge = EdgeMemory(
            edge_id=edge_id,
            source=source,
            target=target,
            situation_summary=situation,
            situation_embedding=self.embedder.embed(situation.retrieval_text()),
            tool_summary=tool_summary,
            success_trajectory_ids=(
                [trajectory_id] if trajectory_success else []
            ),
            failure_trajectory_ids=(
                [] if trajectory_success else [trajectory_id]
            ),
            support_count=1,
            versions=[version],
        )
        self.data.edges[edge_id] = edge
        return edge

    def next_edge_id(self, source: str, target: str) -> str:
        prefix = f"e_{source}_{target}_"
        index = 0
        while f"{prefix}{index}" in self.data.edges:
            index += 1
        return f"{prefix}{index}"

    def update_edge(
        self,
        edge: EdgeMemory,
        tool_summary: ToolSummary,
        trajectory_id: str,
        trajectory_success: bool,
        operation: str,
        reason: str,
        reference_trajectory_id: str = "",
        trajectory_summary: dict[str, Any] | None = None,
        merge_update: dict[str, Any] | None = None,
    ) -> EdgeMemory:
        trajectory_ids = (
            edge.success_trajectory_ids
            if trajectory_success
            else edge.failure_trajectory_ids
        )
        if trajectory_id not in trajectory_ids:
            trajectory_ids.append(trajectory_id)
            edge.support_count += 1
        edge.tool_summary = tool_summary
        edge.versions.append(
            EdgeVersion(
                version=len(edge.versions) + 1,
                operation=operation,
                tool_summary=deepcopy(tool_summary),
                trajectory_id=trajectory_id,
                reason=reason,
                reference_trajectory_id=reference_trajectory_id,
                trajectory_summary=deepcopy(trajectory_summary or {}),
                merge_update=deepcopy(merge_update or {}),
            )
        )
        return edge

    def add_failure(self, failure: FailureTrajectory) -> None:
        self.data.failed_trajectories[failure.trajectory_id] = failure

    def add_success(self, success: SuccessTrajectory) -> None:
        self.data.successful_trajectories[success.trajectory_id] = success


def _observation_from_dict(raw: dict[str, Any]) -> TurnObservation:
    return TurnObservation(**raw)


def _success_from_dict(raw: dict[str, Any]) -> SuccessTrajectory:
    values = dict(raw)
    values["observation"] = _observation_from_dict(values["observation"])
    return SuccessTrajectory(**values)


def _failure_from_dict(raw: dict[str, Any]) -> FailureTrajectory:
    values = dict(raw)
    values.setdefault("target_node", values.get("source_node", ""))
    return FailureTrajectory(**values)


def _tool_summary_from_dict(raw: dict[str, Any]) -> ToolSummary:
    return ToolSummary.from_dict(raw)


def _edge_from_dict(raw: dict[str, Any]) -> EdgeMemory:
    values = dict(raw)
    values["situation_summary"] = SituationSummary.from_dict(
        values["situation_summary"]
    )
    values["tool_summary"] = _tool_summary_from_dict(values["tool_summary"])
    values["versions"] = [
        EdgeVersion(
            version=item["version"],
            operation=item["operation"],
            tool_summary=_tool_summary_from_dict(item["tool_summary"]),
            trajectory_id=item["trajectory_id"],
            reason=item.get("reason", ""),
            reference_trajectory_id=item.get(
                "reference_trajectory_id", ""
            ),
            trajectory_summary=item.get("trajectory_summary", {}),
            merge_update=item.get("merge_update", {}),
        )
        for item in values.get("versions", [])
    ]
    return EdgeMemory(**values)


def _graph_from_dict(raw: dict[str, Any]) -> MilestoneGraphData:
    nodes = {}
    for node_id, item in raw.get("nodes", {}).items():
        values = dict(item)
        values["failures"] = [
            _failure_from_dict(failure) for failure in values.get("failures", [])
        ]
        nodes[node_id] = MilestoneNode(**values)
    edges = {
        edge_id: _edge_from_dict(item)
        for edge_id, item in raw.get("edges", {}).items()
    }
    timeline = [
        TurnTimelineEntry(**item) for item in raw.get("timeline", [])
    ]
    successes = {
        trajectory_id: _success_from_dict(item)
        for trajectory_id, item in raw.get("successful_trajectories", {}).items()
    }
    failures = {
        trajectory_id: _failure_from_dict(item)
        for trajectory_id, item in raw.get("failed_trajectories", {}).items()
    }
    for node in nodes.values():
        for failure in node.failures:
            failures.setdefault(failure.trajectory_id, failure)
        node.failures.clear()
    return MilestoneGraphData(
        case_id=raw["case_id"],
        embedding_provider=raw["embedding_provider"],
        embedding_model=raw["embedding_model"],
        nodes=nodes,
        edges=edges,
        timeline=timeline,
        successful_trajectories=successes,
        failed_trajectories=failures,
        metadata=raw.get("metadata", {}),
    )
