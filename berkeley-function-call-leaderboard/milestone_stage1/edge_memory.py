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
        reference_successful_trajectory: dict[str, Any] | None = None,
    ) -> EdgeUpdateResult:
        success = self.graph.data.successful_trajectories.get(
            f"gt_turn_{failure.turn_index}"
        )
        if reference_successful_trajectory is None:
            reference = (
                dataclass_to_dict(success)
                if success is not None
                else {}
            )
        else:
            reference = dict(reference_successful_trajectory)
        if success is not None and reference:
            reference.setdefault("trajectory_id", success.trajectory_id)
        result = self._record_trajectory(
            source=failure.source_node,
            target=failure.target_node,
            trajectory_id=failure.trajectory_id,
            trajectory=dataclass_to_dict(failure),
            trajectory_success=False,
            failure_reason=_failure_reason(failure),
            reference_successful_trajectory=reference,
            situation=situation,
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
        reference_successful_trajectory: dict[str, Any] | None = None,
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
        target_edge_id = (
            self.graph.next_edge_id(source, target)
            if edge_is_new
            else existing.edge_id
        )
        trajectory_summary = self.generator.write_trajectory_summary(
            trajectory,
            trajectory_success,
            failure_reason,
            reference_successful_trajectory,
            source_milestone=source_text,
            target_milestone=target_text,
        )
        reference_trajectory_id = str(
            (reference_successful_trajectory or {}).get(
                "trajectory_id", ""
            )
        )
        all_tool_summaries = self._all_tool_summaries(
            target_edge_id=target_edge_id,
            source=source,
            target=target,
        )
        update = self.generator.merge_tool_summary(
            trajectory_summary=trajectory_summary,
            all_tool_summaries=all_tool_summaries,
            target_edge_id=target_edge_id,
        )
        summary = apply_tool_summary_update(prior_summary, update)
        operations = [
            *update["insight_operations"],
            *update["rule_operations"],
        ]
        operation_names = {
            str(item["operation"]).upper() for item in operations
        }
        checklist_changed = summary.checklist != prior_summary.checklist
        if checklist_changed and not operation_names:
            operation_names.add("REFINE")
        summary_operation = (
            "+".join(sorted(operation_names))
            or "KEEP"
        )
        reason = (
            f"{'successful' if trajectory_success else 'failed'} trajectory; "
            f"{len(operations)} item operation(s) applied; "
            f"checklist {'changed' if checklist_changed else 'unchanged'}"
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
                reference_trajectory_id=reference_trajectory_id,
                trajectory_summary=trajectory_summary,
                merge_update=update,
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
                reference_trajectory_id=reference_trajectory_id,
                trajectory_summary=trajectory_summary,
                merge_update=update,
            )
            graph_operation = "UPDATE_EDGE"

        return EdgeUpdateResult(
            edge=edge,
            graph_operation=graph_operation,
            summary_operation=summary_operation,
            situation_similarity=similarity,
        )

    def _all_tool_summaries(
        self,
        *,
        target_edge_id: str,
        source: str,
        target: str,
    ) -> list[dict[str, Any]]:
        summaries = [
            {
                "edge_id": edge.edge_id,
                "source_node": edge.source,
                "target_node": edge.target,
                "target": edge.edge_id == target_edge_id,
                "tool_summary": dataclass_to_dict(edge.tool_summary),
            }
            for edge in self.graph.data.edges.values()
        ]
        if not any(item["target"] for item in summaries):
            summaries.append(
                {
                    "edge_id": target_edge_id,
                    "source_node": source,
                    "target_node": target,
                    "target": True,
                    "tool_summary": dataclass_to_dict(ToolSummary()),
                }
            )
        return summaries


def apply_tool_summary_update(
    existing_summary: ToolSummary,
    update: dict[str, Any],
) -> ToolSummary:
    """Apply ADD/REFINE/EDIT operations to insights and rules."""

    insights = [dict(item) for item in existing_summary.key_insights]
    by_id = {int(item["id"]): item for item in insights}
    next_id = max(by_id, default=0) + 1
    for raw_item in update["insight_operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        content = str(item["content"]).strip()
        if operation == "ADD":
            if content and all(old["content"] != content for old in insights):
                insight = {"id": next_id, "content": content}
                insights.append(insight)
                by_id[next_id] = insight
                next_id += 1
        elif operation in {"REFINE", "EDIT"}:
            insight_id = int(item["insight_id"])
            if insight_id in by_id and content:
                by_id[insight_id]["content"] = content
    rules = [dict(item) for item in existing_summary.rules]
    rules_by_id = {int(item["id"]): item for item in rules}
    next_rule_id = max(rules_by_id, default=0) + 1
    for raw_item in update["rule_operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        condition = str(item["condition"]).strip()
        action = str(item["action"]).strip()
        reason = str(item["reason"]).strip()
        if operation == "ADD":
            signature = (condition, action, reason)
            if all(
                (
                    old["condition"],
                    old["action"],
                    old["reason"],
                )
                != signature
                for old in rules
            ):
                rule = {
                    "id": next_rule_id,
                    "condition": condition,
                    "action": action,
                    "reason": reason,
                }
                rules.append(rule)
                rules_by_id[next_rule_id] = rule
                next_rule_id += 1
        elif operation in {"REFINE", "EDIT"}:
            rule_id = int(item["rule_id"])
            if rule_id in rules_by_id and condition and action and reason:
                rules_by_id[rule_id].update(
                    {
                        "condition": condition,
                        "action": action,
                        "reason": reason,
                    }
                )
    checklist = [
        str(item).strip()
        for item in update["checklist"]
        if str(item).strip()
    ]
    return ToolSummary(
        key_insights=insights,
        rules=rules,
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
