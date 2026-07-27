from __future__ import annotations

from dataclasses import dataclass

from .graph_store import GraphStore
from .memory_generator import MemoryGenerator
from .schemas import (
    EdgeMemory,
    SituationSummary,
    SuccessTrajectory,
    ToolSummary,
    dataclass_to_dict,
)


@dataclass
class EdgeUpdateResult:
    edge: EdgeMemory
    graph_operation: str
    summary_operation: str
    situation_similarity: float


class EdgeMemoryManager:
    def __init__(self, graph: GraphStore, generator: MemoryGenerator):
        self.graph = graph
        self.generator = generator

    def record_success(
        self,
        success: SuccessTrajectory,
        situation: SituationSummary,
    ) -> EdgeUpdateResult:
        existing, similarity = self.graph.find_situation_edge(
            success.source_node, success.target_node, situation
        )
        source_text = self.graph.data.nodes[
            success.source_node
        ].milestone_text
        target_text = self.graph.data.nodes[
            success.target_node
        ].milestone_text

        if (
            existing is None
            or similarity < self.graph.thresholds.situation_merge
        ):
            operation, summary, reason = self.generator.update_tool_summary(
                source_text,
                target_text,
                ToolSummary(),
                dataclass_to_dict(success),
            )
            edge = self.graph.create_edge(
                source=success.source_node,
                target=success.target_node,
                situation=situation,
                tool_summary=summary,
                trajectory_id=success.trajectory_id,
                operation=operation,
                reason=reason,
            )
            graph_operation = "CREATE_PARALLEL_EDGE" if existing else "CREATE_EDGE"
        else:
            operation, summary, reason = self.generator.update_tool_summary(
                source_text,
                target_text,
                existing.tool_summary,
                dataclass_to_dict(success),
            )
            edge = self.graph.update_edge(
                existing,
                tool_summary=summary,
                trajectory_id=success.trajectory_id,
                operation=operation,
                reason=reason,
            )
            graph_operation = "UPDATE_EDGE"

        self.graph.add_success(success)
        return EdgeUpdateResult(
            edge=edge,
            graph_operation=graph_operation,
            summary_operation=operation,
            situation_similarity=similarity,
        )
