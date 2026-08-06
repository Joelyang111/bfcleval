from __future__ import annotations

from .domain import MemoryEvidence, MemoryInjection, MilestoneSummary
from .graph import GraphStore
from .prompts import MEMORY_INJECTION_HEADER


class MemoryRetriever:
    def __init__(self, graph: GraphStore):
        self.graph = graph

    def retrieve(self, summary: MilestoneSummary) -> MemoryInjection:
        resolution = self.graph.resolve(summary, create=False)
        evidence: list[MemoryEvidence] = []
        matched_id = resolution.node_id
        seen_trajectory_ids: set[str] = set()

        if matched_id is not None:
            self._tool_summary_evidence(
                node_id=matched_id,
                similarity=resolution.similarity,
                direct=True,
                output=evidence,
            )
            self._direct_trajectory_evidence(
                node_id=matched_id,
                similarity=resolution.similarity,
                output=evidence,
                seen_trajectory_ids=seen_trajectory_ids,
            )

        ranked = self.graph.similar_nodes(
            summary,
            limit=len(self.graph.data.nodes),
            threshold=min(
                self.graph.config.cluster_similarity_threshold,
                self.graph.config.tool_summary_injection_threshold,
                self.graph.config.trajectory_injection_threshold,
            ),
        )
        related = [item for item in ranked if item[0].node_id != matched_id]

        tool_summary_nodes = [
            item
            for item in related
            if item[1] >= self.graph.config.tool_summary_injection_threshold
        ][
            : self.graph.config.similar_memory_k
        ]
        for node, similarity in tool_summary_nodes:
            self._tool_summary_evidence(
                node_id=node.node_id,
                similarity=similarity,
                direct=False,
                output=evidence,
            )

        self._similar_trajectory_evidence(
            related=related,
            output=evidence,
            seen_trajectory_ids=seen_trajectory_ids,
        )

        insight_candidates: dict[str, tuple[str, float]] = {}
        # Insight eligibility is determined only by the current matched
        # milestone.  A merely similar milestone must not make its cluster's
        # Insight eligible for injection into this task.
        if matched_id is not None:
            for insight in self.graph.data.insights.values():
                if not insight.items:
                    continue
                is_owner = insight.owner_node_id == matched_id
                cluster = self.graph.data.clusters.get(insight.owner_node_id)
                is_cluster_member = cluster is not None and matched_id in {
                    member.node_id for member in cluster.members
                }
                if not (is_owner or is_cluster_member):
                    continue
                insight_candidates[insight.insight_id] = (
                    matched_id,
                    resolution.similarity,
                )
        for insight_id, (associated_node_id, similarity) in sorted(
            insight_candidates.items(),
            key=lambda item: (-item[1][1], item[0]),
        ):
            insight = self.graph.data.insights.get(insight_id)
            if insight is None or not insight.items:
                continue
            evidence.append(
                MemoryEvidence(
                    evidence_type="insight",
                    source_id=insight.insight_id,
                    source_node_id=associated_node_id,
                    similarity=similarity,
                    confidence=max(0.0, min(1.0, similarity * 0.85)),
                    granularity="high_level_rule",
                    content=insight.text(),
                )
            )

        prompt = self._format_prompt(summary, evidence)
        return MemoryInjection(
            matched_node_id=matched_id,
            match_similarity=resolution.similarity,
            candidates=resolution.candidates,
            evidence=evidence,
            prompt_text=prompt,
        )

    def _tool_summary_evidence(
        self,
        *,
        node_id: str,
        similarity: float,
        direct: bool,
        output: list[MemoryEvidence],
    ) -> None:
        seen_summaries: set[str] = set()
        for edge in self.graph.outgoing_edges(node_id):
            if (
                edge.tool_summary.key_insights
                or edge.tool_summary.rules
                or edge.tool_summary.checklist
            ):
                content = edge.text()
                if content in seen_summaries:
                    continue
                seen_summaries.add(content)
                output.append(
                    MemoryEvidence(
                        evidence_type="direct_tool_summary" if direct else "similar_tool_summary",
                        source_id=edge.edge_id,
                        source_node_id=node_id,
                        similarity=similarity,
                        confidence=(1.0 if direct else max(0.0, min(1.0, similarity))),
                        granularity="tool_summary",
                        content=content,
                    )
                )

    def _direct_trajectory_evidence(
        self,
        *,
        node_id: str,
        similarity: float,
        output: list[MemoryEvidence],
        seen_trajectory_ids: set[str],
    ) -> None:
        remaining = self.graph.config.direct_trajectory_limit
        if remaining <= 0:
            return
        for edge in self.graph.outgoing_edges(node_id):
            for trajectory_id in reversed(edge.success_trajectory_ids):
                if trajectory_id in seen_trajectory_ids:
                    continue
                trajectory = self.graph.data.trajectories.get(trajectory_id)
                if trajectory is None:
                    continue
                seen_trajectory_ids.add(trajectory_id)
                output.append(
                    MemoryEvidence(
                        evidence_type="direct_success_trajectory",
                        source_id=edge.edge_id,
                        source_node_id=node_id,
                        similarity=similarity,
                        confidence=1.0,
                        granularity="raw_trajectory",
                        content=trajectory.compact_text(),
                        trajectory_id=trajectory.trajectory_id,
                    )
                )
                remaining -= 1
                if remaining <= 0:
                    return

    def _similar_trajectory_evidence(
        self,
        *,
        related,
        output: list[MemoryEvidence],
        seen_trajectory_ids: set[str],
    ) -> None:
        target_count = self.graph.config.similar_memory_k
        if target_count <= 0:
            return
        added = 0
        for node, similarity in related:
            if similarity < self.graph.config.trajectory_injection_threshold:
                break
            selected: tuple[str, str] | None = None
            for edge in self.graph.outgoing_edges(node.node_id):
                for trajectory_id in reversed(edge.success_trajectory_ids):
                    if trajectory_id in seen_trajectory_ids:
                        continue
                    if trajectory_id in self.graph.data.trajectories:
                        selected = (edge.edge_id, trajectory_id)
                        break
                if selected is not None:
                    break
            if selected is None:
                continue
            edge_id, trajectory_id = selected
            trajectory = self.graph.data.trajectories[trajectory_id]
            seen_trajectory_ids.add(trajectory_id)
            output.append(
                MemoryEvidence(
                    evidence_type="similar_success_trajectory",
                    source_id=edge_id,
                    source_node_id=node.node_id,
                    similarity=similarity,
                    confidence=max(0.0, min(1.0, similarity)),
                    granularity="raw_trajectory",
                    content=trajectory.compact_text(),
                    trajectory_id=trajectory.trajectory_id,
                )
            )
            added += 1
            if added >= target_count:
                return

    @staticmethod
    def _format_prompt(
        summary: MilestoneSummary, evidence: list[MemoryEvidence]
    ) -> str:
        if not evidence:
            return ""
        lines = [
            MEMORY_INJECTION_HEADER,
            "",
            "CURRENT MILESTONE",
            summary.embedding_text(),
        ]
        for index, item in enumerate(evidence, 1):
            lines.extend(
                [
                    "",
                    f"EVIDENCE {index}",
                    f"type={item.evidence_type}",
                    f"source={item.source_id}",
                    f"similarity={item.similarity:.4f}",
                    f"confidence={item.confidence:.4f}",
                    f"granularity={item.granularity}",
                    item.content,
                ]
            )
        return "\n".join(lines)
