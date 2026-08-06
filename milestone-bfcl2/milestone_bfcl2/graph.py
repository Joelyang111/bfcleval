from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import GraphConfig
from .domain import (
    ClusterMember,
    ClusterState,
    GraphData,
    GraphUpdateEvent,
    InsightNode,
    MilestoneNode,
    MilestoneResolution,
    MilestoneSummary,
    ToolSummaryEdge,
)
from .embedding import Embedder
from .utils import atomic_write_text, cosine_similarity


class GraphStore:
    """Canonical Stage-2 graph.

    Workers only receive snapshots. Mutating methods are used exclusively by the
    serial batch merger, so no lock or concurrent writer is hidden in this class.
    """

    def __init__(self, data: GraphData, embedder: Embedder, config: GraphConfig):
        self.data = data
        self.embedder = embedder
        self.config = config

    @classmethod
    def create(cls, embedder: Embedder, config: GraphConfig) -> "GraphStore":
        return cls(
            GraphData(
                embedding_provider=embedder.provider_name,
                embedding_model=embedder.model_name,
            ),
            embedder,
            config,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        embedder: Embedder,
        config: GraphConfig,
    ) -> "GraphStore":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        data = GraphData.from_dict(raw)
        if data.embedding_provider != embedder.provider_name:
            raise ValueError(
                "Graph embedding provider differs from configuration: "
                f"{data.embedding_provider} != {embedder.provider_name}"
            )
        if data.embedding_model != embedder.model_name:
            raise ValueError(
                "Graph embedding model differs from configuration: "
                f"{data.embedding_model} != {embedder.model_name}"
            )
        return cls(data, embedder, config)

    def save(self, path: str | Path) -> None:
        self.assert_integrity()
        atomic_write_text(
            path,
            json.dumps(self.data.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )

    def snapshot(self) -> "GraphStore":
        return GraphStore(
            GraphData.from_dict(deepcopy(self.data.to_dict())),
            self.embedder,
            deepcopy(self.config),
        )

    def resolve(
        self,
        summary: MilestoneSummary,
        *,
        create: bool = False,
        batch_id: int = 0,
        event_id: str = "",
    ) -> MilestoneResolution:
        vector = self.embedder.embed(summary.embedding_text())
        scored = sorted(
            (
                (node_id, cosine_similarity(vector, node.embedding))
                for node_id, node in self.data.nodes.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        candidates = [
            {"node_id": node_id, "similarity": round(score, 8)}
            for node_id, score in scored[: max(self.config.cluster_k, 5)]
        ]
        if scored and scored[0][1] >= self.config.milestone_match_threshold:
            return MilestoneResolution(
                node_id=scored[0][0],
                similarity=scored[0][1],
                candidates=candidates,
                created=False,
            )
        if not create:
            return MilestoneResolution(
                node_id=None,
                similarity=scored[0][1] if scored else 0.0,
                candidates=candidates,
                created=False,
            )
        node_id = self._next_id("m", self.data.nodes)
        self.data.nodes[node_id] = MilestoneNode(
            node_id=node_id,
            summary=summary,
            embedding=vector,
            created_batch=batch_id,
            created_event_id=event_id,
        )
        return MilestoneResolution(
            node_id=node_id,
            similarity=scored[0][1] if scored else 0.0,
            candidates=candidates,
            created=True,
        )

    def ensure_edge(self, source_node_id: str, destination_node_id: str) -> tuple[ToolSummaryEdge, bool]:
        for edge in self.data.edges.values():
            if (
                edge.source_node_id == source_node_id
                and edge.destination_node_id == destination_node_id
            ):
                return edge, False
        edge_id = self._next_id("e", self.data.edges)
        edge = ToolSummaryEdge(
            edge_id=edge_id,
            source_node_id=source_node_id,
            destination_node_id=destination_node_id,
        )
        self.data.edges[edge_id] = edge
        return edge, True

    def find_edge(self, source_node_id: str, destination_node_id: str) -> ToolSummaryEdge | None:
        for edge in self.data.edges.values():
            if (
                edge.source_node_id == source_node_id
                and edge.destination_node_id == destination_node_id
            ):
                return edge
        return None

    def outgoing_edges(self, node_id: str) -> list[ToolSummaryEdge]:
        return sorted(
            [edge for edge in self.data.edges.values() if edge.source_node_id == node_id],
            key=lambda edge: edge.edge_id,
        )

    def incoming_edges(self, node_id: str) -> list[ToolSummaryEdge]:
        return sorted(
            [edge for edge in self.data.edges.values() if edge.destination_node_id == node_id],
            key=lambda edge: edge.edge_id,
        )

    def ensure_insight(self, owner_node_id: str) -> tuple[InsightNode, bool]:
        for insight in self.data.insights.values():
            if insight.owner_node_id == owner_node_id:
                return insight, False
        insight_id = self._next_id("i", self.data.insights)
        insight = InsightNode(insight_id=insight_id, owner_node_id=owner_node_id)
        self.data.insights[insight_id] = insight
        return insight, True

    def recompute_clusters(self, batch_id: int) -> set[str]:
        """Rebuild every cluster, capped at k members including its owner."""

        changed: set[str] = set()
        for owner_id in sorted(self.data.nodes):
            owner = self.data.nodes[owner_id]
            scored: list[tuple[str, float]] = []
            for candidate_id, candidate in self.data.nodes.items():
                similarity = (
                    1.0
                    if candidate_id == owner_id
                    else cosine_similarity(owner.embedding, candidate.embedding)
                )
                if (
                    candidate_id == owner_id
                    or similarity >= self.config.cluster_similarity_threshold
                ):
                    scored.append((candidate_id, similarity))
            scored.sort(key=lambda item: (-item[1], item[0]))
            # The owner is mandatory even when more than k nodes tie at 1.0.
            neighbors = [item for item in scored if item[0] != owner_id]
            selected = [(owner_id, 1.0)] + neighbors[: self.config.cluster_k - 1]
            members = [
                ClusterMember(node_id=node_id, similarity=score)
                for node_id, score in selected
            ]
            previous = self.data.clusters.get(owner_id)
            next_signature = tuple(
                (member.node_id, round(member.similarity, 8)) for member in members
            )
            if previous is None or previous.signature() != next_signature:
                changed.add(owner_id)
                self.data.clusters[owner_id] = ClusterState(
                    owner_node_id=owner_id,
                    members=members,
                    version=(previous.version + 1 if previous else 1),
                    last_changed_batch=batch_id,
                )
        for stale_owner in set(self.data.clusters) - set(self.data.nodes):
            del self.data.clusters[stale_owner]
        return changed

    def similar_nodes(
        self,
        summary: MilestoneSummary,
        *,
        limit: int,
        threshold: float | None = None,
    ) -> list[tuple[MilestoneNode, float]]:
        vector = self.embedder.embed(summary.embedding_text())
        minimum = (
            self.config.cluster_similarity_threshold
            if threshold is None
            else threshold
        )
        scored = [
            (node, cosine_similarity(vector, node.embedding))
            for node in self.data.nodes.values()
        ]
        scored = [item for item in scored if item[1] >= minimum]
        return sorted(scored, key=lambda item: (-item[1], item[0].node_id))[:limit]

    def add_event(
        self,
        *,
        batch_id: int,
        episode_id: str,
        turn_index: int,
        event_type: str,
        target_id: str,
        detail: dict[str, Any] | None = None,
    ) -> GraphUpdateEvent:
        event = GraphUpdateEvent(
            event_id=f"u{len(self.data.events) + 1}",
            batch_id=batch_id,
            episode_id=episode_id,
            turn_index=turn_index,
            event_type=event_type,
            target_id=target_id,
            detail=detail or {},
        )
        self.data.events.append(event)
        return event

    def integrity_errors(self) -> list[str]:
        errors: list[str] = []
        for owner_id, cluster in self.data.clusters.items():
            member_ids = [item.node_id for item in cluster.members]
            if owner_id not in self.data.nodes:
                errors.append(f"cluster owner is missing: {owner_id}")
            if owner_id not in member_ids:
                errors.append(f"cluster does not contain its owner: {owner_id}")
            if len(member_ids) > self.config.cluster_k:
                errors.append(f"cluster exceeds k={self.config.cluster_k}: {owner_id}")
            for member_id in member_ids:
                if member_id not in self.data.nodes:
                    errors.append(f"cluster member is missing: {owner_id}->{member_id}")
        for edge_id, edge in self.data.edges.items():
            if edge.source_node_id not in self.data.nodes:
                errors.append(f"edge source is missing: {edge_id}")
            if edge.destination_node_id not in self.data.nodes:
                errors.append(f"edge destination is missing: {edge_id}")
            for trajectory_id in edge.success_trajectory_ids + edge.failure_trajectory_ids:
                if trajectory_id not in self.data.trajectories:
                    errors.append(f"edge trajectory is missing: {edge_id}->{trajectory_id}")
            for insight_id in edge.supported_insight_ids:
                insight = self.data.insights.get(insight_id)
                if insight is None:
                    errors.append(f"edge insight is missing: {edge_id}->{insight_id}")
                elif edge_id not in insight.support_edge_ids:
                    errors.append(f"edge/insight support is not reciprocal: {edge_id}->{insight_id}")
        for insight_id, insight in self.data.insights.items():
            if insight.owner_node_id not in self.data.nodes:
                errors.append(f"insight owner is missing: {insight_id}")
            for edge_id in insight.support_edge_ids:
                edge = self.data.edges.get(edge_id)
                if edge is None:
                    errors.append(f"insight support edge is missing: {insight_id}->{edge_id}")
                elif insight_id not in edge.supported_insight_ids:
                    errors.append(f"insight/edge support is not reciprocal: {insight_id}->{edge_id}")
        for trajectory_id, trajectory in self.data.trajectories.items():
            if trajectory.source_node_id not in self.data.nodes:
                errors.append(f"trajectory source is missing: {trajectory_id}")
            if (
                trajectory.destination_node_id is not None
                and trajectory.destination_node_id not in self.data.nodes
            ):
                errors.append(f"trajectory destination is missing: {trajectory_id}")
        for node_id, trajectory_ids in self.data.pending_failure_ids.items():
            if node_id not in self.data.nodes:
                errors.append(f"pending failure owner is missing: {node_id}")
            for trajectory_id in trajectory_ids:
                trajectory = self.data.trajectories.get(trajectory_id)
                if trajectory is None or trajectory.success:
                    errors.append(f"pending failure is invalid: {node_id}->{trajectory_id}")
        return errors

    def assert_integrity(self) -> None:
        errors = self.integrity_errors()
        if errors:
            raise ValueError("Invalid Stage-2 graph:\n- " + "\n- ".join(errors))

    @staticmethod
    def _next_id(prefix: str, values: dict[str, Any]) -> str:
        index = 0
        while f"{prefix}{index}" in values:
            index += 1
        return f"{prefix}{index}"
