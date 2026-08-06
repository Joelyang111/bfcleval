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

        if matched_id is not None:
            self._edge_evidence(
                node_id=matched_id,
                similarity=resolution.similarity,
                direct=True,
                output=evidence,
            )

        similar = self.graph.similar_nodes(
            summary,
            limit=self.graph.config.similar_memory_k + (1 if matched_id else 0),
        )
        similar = [item for item in similar if item[0].node_id != matched_id][
            : self.graph.config.similar_memory_k
        ]
        for node, similarity in similar:
            self._edge_evidence(
                node_id=node.node_id,
                similarity=similarity,
                direct=False,
                output=evidence,
            )

        insight_nodes = self.graph.similar_nodes(
            summary,
            limit=self.graph.config.insight_search_k,
        )
        seen_insights: set[str] = set()
        for node, similarity in insight_nodes:
            candidate_ids = {
                insight.insight_id
                for insight in self.graph.data.insights.values()
                if insight.owner_node_id == node.node_id
            }
            for edge in self.graph.outgoing_edges(node.node_id):
                candidate_ids.update(edge.supported_insight_ids)
            for insight_id in sorted(candidate_ids):
                if insight_id in seen_insights:
                    continue
                insight = self.graph.data.insights.get(insight_id)
                if insight is None or not insight.items:
                    continue
                seen_insights.add(insight_id)
                evidence.append(
                    MemoryEvidence(
                        evidence_type="insight",
                        source_id=insight.insight_id,
                        source_node_id=node.node_id,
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

    def _edge_evidence(
        self,
        *,
        node_id: str,
        similarity: float,
        direct: bool,
        output: list[MemoryEvidence],
    ) -> None:
        for edge in self.graph.outgoing_edges(node_id):
            if edge.items:
                output.append(
                    MemoryEvidence(
                        evidence_type="direct_tool_summary" if direct else "similar_tool_summary",
                        source_id=edge.edge_id,
                        source_node_id=node_id,
                        similarity=similarity,
                        confidence=(1.0 if direct else max(0.0, min(1.0, similarity))),
                        granularity="tool_summary",
                        content=edge.text(),
                    )
                )
            allow_raw = direct or similarity >= self.graph.config.trajectory_injection_threshold
            if not allow_raw:
                continue
            limit = self.graph.config.direct_trajectory_limit if direct else 1
            trajectory_ids = edge.success_trajectory_ids[-limit:]
            for trajectory_id in trajectory_ids:
                trajectory = self.graph.data.trajectories.get(trajectory_id)
                if trajectory is None:
                    continue
                output.append(
                    MemoryEvidence(
                        evidence_type="direct_success_trajectory" if direct else "similar_success_trajectory",
                        source_id=edge.edge_id,
                        source_node_id=node_id,
                        similarity=similarity,
                        confidence=(1.0 if direct else max(0.0, min(1.0, similarity))),
                        granularity="raw_trajectory",
                        content=trajectory.compact_text(),
                        trajectory_id=trajectory.trajectory_id,
                    )
                )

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

