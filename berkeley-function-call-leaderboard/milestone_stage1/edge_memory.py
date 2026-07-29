from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph_store import GraphStore
from .memory_generator import MemoryGenerator
from .schemas import (
    EdgeMemory,
    FailureTrajectory,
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
        result = self._record_trajectory(
            source=success.source_node,
            target=success.target_node,
            trajectory_id=success.trajectory_id,
            trajectory=dataclass_to_dict(success),
            trajectory_success=True,
            situation=situation,
        )
        self.graph.add_success(success)
        return result

    def record_failure(
        self,
        failure: FailureTrajectory,
        situation: SituationSummary,
        ground_truth_trajectory: dict[str, Any],
    ) -> EdgeUpdateResult:
        result = self._record_trajectory(
            source=failure.source_node,
            target=failure.target_node,
            trajectory_id=failure.trajectory_id,
            trajectory=dataclass_to_dict(failure),
            trajectory_success=False,
            failure_reason=_failure_reason(failure),
            situation=situation,
            ground_truth_trajectory=ground_truth_trajectory,
        )
        self.graph.add_failure(failure)
        return result

    def _record_trajectory(
        self,
        *,
        source: str,
        target: str,
        trajectory_id: str,
        trajectory: dict[str, Any],
        trajectory_success: bool,
        situation: SituationSummary,
        failure_reason: str | None = None,
        ground_truth_trajectory: dict[str, Any] | None = None,
    ) -> EdgeUpdateResult:
        existing, similarity = self.graph.find_situation_edge(
            source, target, situation
        )
        source_text = self.graph.data.nodes[source].milestone_text
        target_text = self.graph.data.nodes[target].milestone_text
        edge_is_new = (
            existing is None
            or similarity < self.graph.thresholds.situation_merge
        )
        prior_summary = ToolSummary() if edge_is_new else existing.tool_summary
        update = self.generator.update_tool_summary(
            prior_summary,
            trajectory,
            trajectory_success,
            failure_reason,
            source_milestone=source_text,
            target_milestone=target_text,
            ground_truth_trajectory=ground_truth_trajectory,
        )
        summary = apply_tool_summary_update(prior_summary, update)
        operations = update["operations"]
        summary_operation = (
            "+".join(
                sorted(
                    {
                        str(item["operation"]).upper()
                        for item in operations
                    }
                )
            )
            or "KEEP"
        )
        reason = (
            f"{'successful' if trajectory_success else 'failed'} trajectory; "
            f"{len(operations)} insight update(s) applied"
        )
        if edge_is_new:
            edge = self.graph.create_edge(
                source=source,
                target=target,
                situation=situation,
                tool_summary=summary,
                trajectory_id=trajectory_id,
                trajectory_success=trajectory_success,
                operation=summary_operation,
                reason=reason,
            )
            graph_operation = "CREATE_PARALLEL_EDGE" if existing else "CREATE_EDGE"
        else:
            edge = self.graph.update_edge(
                existing,
                tool_summary=summary,
                trajectory_id=trajectory_id,
                trajectory_success=trajectory_success,
                operation=summary_operation,
                reason=reason,
            )
            graph_operation = "UPDATE_EDGE"

        return EdgeUpdateResult(
            edge=edge,
            graph_operation=graph_operation,
            summary_operation=summary_operation,
            situation_similarity=similarity,
        )


def apply_tool_summary_update(
    existing_summary: ToolSummary,
    update: dict[str, Any],
) -> ToolSummary:
    """Apply ADD/EDIT operations while retaining untouched insights."""

    insights = [dict(item) for item in existing_summary.key_insights]
    by_id = {int(item["id"]): item for item in insights}
    next_id = max(by_id, default=0) + 1
    for raw_item in update["operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        content = str(item["content"]).strip()
        if operation == "ADD":
            if content and all(old["content"] != content for old in insights):
                insight = {"id": next_id, "content": content}
                insights.append(insight)
                by_id[next_id] = insight
                next_id += 1
        elif operation == "EDIT":
            insight_id = int(item["insight_id"])
            if insight_id in by_id and content:
                by_id[insight_id]["content"] = content
    checklist = [
        str(item).strip()
        for item in update["checklist"]
        if str(item).strip()
    ]
    return ToolSummary(
        key_insights=insights,
        checklist=list(dict.fromkeys(checklist)),
    )


def _failure_reason(failure: FailureTrajectory) -> str:
    validation = failure.bfcl_validation
    for key in (
        "failure_reason",
        "reason",
        "error",
        "error_message",
        "message",
    ):
        if validation.get(key):
            return str(validation[key])
    return "BFCL turn validation failed."
