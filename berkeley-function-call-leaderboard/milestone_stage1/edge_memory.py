from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .config import ThresholdConfig
from .embedding import Embedder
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
from .utils import cosine_similarity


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
        *,
        injected_edge_id: str | None = None,
    ) -> EdgeUpdateResult:
        trajectory = dataclass_to_dict(success)
        result = self._record_trajectory(
            source=success.source_node,
            target=success.target_node,
            trajectory_id=success.trajectory_id,
            trajectory=_success_trajectory_for_writer(trajectory),
            trajectory_success=True,
            situation=situation,
            injected_edge_id=injected_edge_id,
        )
        self.graph.add_success(success)
        return result

    def record_failure(
        self,
        failure: FailureTrajectory,
        situation: SituationSummary,
        *,
        injected_edge_id: str | None = None,
    ) -> EdgeUpdateResult:
        trajectory = dataclass_to_dict(failure)
        trajectory["bfcl_validation"] = _failure_validation_for_writer(
            failure.bfcl_validation
        )
        result = self._record_trajectory(
            source=failure.source_node,
            target=failure.target_node,
            trajectory_id=failure.trajectory_id,
            trajectory=trajectory,
            trajectory_success=False,
            failure_reason=_failure_reason(failure),
            situation=situation,
            injected_edge_id=injected_edge_id,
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
        injected_edge_id: str | None = None,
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
        rollback_previous_success = (
            not trajectory_success
            and not edge_is_new
            and existing is not None
            and existing.edge_id == injected_edge_id
            and _latest_success_is_immediately_before(
                existing,
                trajectory,
                self.graph,
            )
        )
        if rollback_previous_success and existing is not None:
            prior_summary = _summary_before_latest_version(existing)
        elif edge_is_new:
            prior_summary = ToolSummary()
        else:
            prior_summary = existing.tool_summary
        target_edge_id = (
            self.graph.next_edge_id(source, target)
            if edge_is_new
            else existing.edge_id
        )
        trajectory_summary = self.generator.write_trajectory_summary(
            trajectory,
            trajectory_success,
            failure_reason,
            source_milestone=source_text,
            target_milestone=target_text,
        )
        reference_trajectory_id = ""
        all_tool_summaries = self._all_tool_summaries(
            target_edge_id=target_edge_id,
            source=source,
            target=target,
            target_summary=prior_summary,
        )
        update = self.generator.merge_tool_summary(
            trajectory_summary=trajectory_summary,
            all_tool_summaries=all_tool_summaries,
            target_edge_id=target_edge_id,
        )
        summary = apply_tool_summary_update(prior_summary, update)
        changed_items = changed_tool_summary_items(
            prior_summary,
            summary,
            update,
        )
        verification_update = _empty_tool_summary_update(target_edge_id)
        if any(changed_items.values()):
            verification_update = self.generator.verify_tool_summary(
                trajectory_summary=trajectory_summary,
                all_tool_summaries=self._all_tool_summaries(
                    target_edge_id=target_edge_id,
                    source=source,
                    target=target,
                    target_summary=summary,
                ),
                target_edge_id=target_edge_id,
                changed_items=changed_items,
            )
            summary = apply_tool_summary_update(summary, verification_update)
        summary, deduplication = deduplicate_tool_summary(
            summary,
            self.graph.embedder,
            self.graph.thresholds,
        )
        rollback = _rollback_report(
            existing if rollback_previous_success else None
        )
        update = {
            **update,
            "changed_items": changed_items,
            "verification_update": verification_update,
            "local_deduplication": deduplication,
            "rollback": rollback,
        }
        operations = [
            *update["insight_operations"],
            *update["rule_operations"],
            *update["checklist_operations"],
            *verification_update["insight_operations"],
            *verification_update["rule_operations"],
            *verification_update["checklist_operations"],
        ]
        operation_names = {
            str(item["operation"]).upper() for item in operations
        }
        if deduplication["removed_count"]:
            operation_names.add("DEDUP")
        if rollback["applied"]:
            operation_names.add("ROLLBACK")
        checklist_changed = summary.checklist != prior_summary.checklist
        summary_operation = (
            "+".join(sorted(operation_names))
            or "KEEP"
        )
        reason = (
            f"{'successful' if trajectory_success else 'failed'} trajectory; "
            f"previous successful update "
            f"{'rolled back' if rollback['applied'] else 'kept'}; "
            f"{len(operations)} item operation(s) applied; "
            f"{_operation_count(verification_update)} changed item(s) deleted by verification; "
            f"{deduplication['removed_count']} duplicate(s) removed; "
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
        target_summary: ToolSummary,
    ) -> list[dict[str, Any]]:
        summaries = [
            {
                "edge_id": edge.edge_id,
                "source_node": edge.source,
                "target_node": edge.target,
                "target": edge.edge_id == target_edge_id,
                "tool_summary": dataclass_to_dict(
                    target_summary
                    if edge.edge_id == target_edge_id
                    else edge.tool_summary
                ),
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
                    "tool_summary": dataclass_to_dict(target_summary),
                }
            )
        return summaries


def apply_tool_summary_update(
    existing_summary: ToolSummary,
    update: dict[str, Any],
) -> ToolSummary:
    """Apply LLM-selected operations to a Tool Summary deterministically."""

    insights = [
        {
            "id": int(item["id"]),
            "content": str(item["content"]).strip(),
        }
        for item in existing_summary.key_insights
        if str(item.get("content", "")).strip()
    ]
    by_id = {int(item["id"]): item for item in insights}
    next_id = max(by_id, default=0) + 1
    for raw_item in update["insight_operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        if operation == "ADD":
            content = str(item["content"]).strip()
            if content and all(old["content"] != content for old in insights):
                insight = {
                    "id": next_id,
                    "content": content,
                }
                insights.append(insight)
                by_id[next_id] = insight
                next_id += 1
        elif operation in {"REFINE", "EDIT"}:
            content = str(item["content"]).strip()
            insight_id = int(item["insight_id"])
            if insight_id in by_id and content:
                by_id[insight_id].update({"content": content})
        elif operation == "DELETE":
            insight_id = int(item["insight_id"])
            if insight_id in by_id:
                insight = by_id.pop(insight_id)
                insights.remove(insight)
    rules = [
        {
            "id": int(item["id"]),
            "condition": str(item["condition"]).strip(),
            "action": str(item["action"]).strip(),
            "reason": str(item["reason"]).strip(),
        }
        for item in existing_summary.rules
        if all(
            str(item.get(key, "")).strip()
            for key in ("condition", "action", "reason")
        )
    ]
    rules_by_id = {int(item["id"]): item for item in rules}
    next_rule_id = max(rules_by_id, default=0) + 1
    for raw_item in update["rule_operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        if operation == "ADD":
            condition = str(item["condition"]).strip()
            action = str(item["action"]).strip()
            reason = str(item["reason"]).strip()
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
            condition = str(item["condition"]).strip()
            action = str(item["action"]).strip()
            reason = str(item["reason"]).strip()
            rule_id = int(item["rule_id"])
            if rule_id in rules_by_id and condition and action and reason:
                rules_by_id[rule_id].update(
                    {
                        "condition": condition,
                        "action": action,
                        "reason": reason,
                    }
                )
        elif operation == "DELETE":
            rule_id = int(item["rule_id"])
            if rule_id in rules_by_id:
                rule = rules_by_id.pop(rule_id)
                rules.remove(rule)
    checklist: list[dict[str, Any]] = []
    checklist_contents: set[str] = set()
    next_checklist_id = 1
    for raw_item in existing_summary.checklist:
        if isinstance(raw_item, dict):
            content = str(raw_item.get("content", "")).strip()
            item_id = int(raw_item.get("id", next_checklist_id))
        else:
            content = str(raw_item).strip()
            item_id = next_checklist_id
        if not content or content in checklist_contents:
            continue
        item = {"id": item_id, "content": content}
        checklist.append(item)
        checklist_contents.add(content)
        next_checklist_id = max(next_checklist_id, item_id + 1)
    for raw_item in update["checklist_operations"]:
        item = dict(raw_item)
        operation = str(item["operation"]).upper()
        if operation == "ADD":
            content = str(item["content"]).strip()
            if content and content not in checklist_contents:
                item = {
                    "id": next_checklist_id,
                    "content": content,
                }
                checklist.append(item)
                checklist_contents.add(content)
                next_checklist_id += 1
        elif operation == "REMOVE":
            content = str(item["content"]).strip()
            if not content:
                continue
            checklist = [
                existing
                for existing in checklist
                if existing["content"] != content
            ]
            checklist_contents.discard(content)
        elif operation == "DELETE":
            checklist_id = int(item["checklist_id"])
            removed_contents = {
                existing["content"]
                for existing in checklist
                if int(existing["id"]) == checklist_id
            }
            checklist = [
                existing
                for existing in checklist
                if int(existing["id"]) != checklist_id
            ]
            checklist_contents.difference_update(removed_contents)
    return ToolSummary(
        key_insights=insights,
        rules=rules,
        checklist=checklist,
    )


def _empty_tool_summary_update(target_edge_id: str) -> dict[str, Any]:
    return {
        "target_edge_id": target_edge_id,
        "insight_operations": [],
        "rule_operations": [],
        "checklist_operations": [],
    }


def _operation_count(update: dict[str, Any]) -> int:
    return sum(
        len(update[key])
        for key in (
            "insight_operations",
            "rule_operations",
            "checklist_operations",
        )
    )


def changed_tool_summary_items(
    before: ToolSummary,
    after: ToolSummary,
    update: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Return only items whose contents actually changed after a merge."""

    insight_operations = {
        int(item["insight_id"]): str(item["operation"])
        for item in update.get("insight_operations", [])
        if str(item["operation"]).upper() in {"REFINE", "EDIT"}
    }
    rule_operations = {
        int(item["rule_id"]): str(item["operation"])
        for item in update.get("rule_operations", [])
        if str(item["operation"]).upper() in {"REFINE", "EDIT"}
    }
    before_insights = {
        int(item["id"]): str(item["content"])
        for item in before.key_insights
    }
    before_rules = {
        int(item["id"]): _rule_signature(item)
        for item in before.rules
    }
    before_checklist = {
        int(item["id"]): str(item["content"])
        for item in before.checklist
    }
    changed_insights = [
        {
            "operation": (
                "ADD" if int(item["id"]) not in before_insights
                else insight_operations.get(int(item["id"]), "UPDATE")
            ),
            "insight_id": int(item["id"]),
            "content": str(item["content"]),
        }
        for item in after.key_insights
        if (
            int(item["id"]) not in before_insights
            or before_insights[int(item["id"])] != str(item["content"])
        )
    ]
    changed_rules = [
        {
            "operation": (
                "ADD" if int(item["id"]) not in before_rules
                else rule_operations.get(int(item["id"]), "UPDATE")
            ),
            "rule_id": int(item["id"]),
            "condition": str(item["condition"]),
            "action": str(item["action"]),
            "reason": str(item["reason"]),
        }
        for item in after.rules
        if (
            int(item["id"]) not in before_rules
            or before_rules[int(item["id"])] != _rule_signature(item)
        )
    ]
    changed_checklist = [
        {
            "operation": "ADD",
            "checklist_id": int(item["id"]),
            "content": str(item["content"]),
        }
        for item in after.checklist
        if (
            int(item["id"]) not in before_checklist
            or before_checklist[int(item["id"])] != str(item["content"])
        )
    ]
    return {
        "insights": changed_insights,
        "rules": changed_rules,
        "checklist": changed_checklist,
    }


def _rule_signature(item: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(
        str(item[key]) for key in ("condition", "action", "reason")
    )


def _checklist_item(value: Any, fallback_id: int) -> dict[str, Any]:
    if isinstance(value, dict):
        return {
            "id": int(value.get("id", fallback_id)),
            "content": str(value.get("content", "")).strip(),
        }
    return {"id": fallback_id, "content": str(value).strip()}


def _latest_success_is_immediately_before(
    edge: EdgeMemory,
    current_trajectory: dict[str, Any],
    graph: GraphStore,
) -> bool:
    if not edge.versions:
        return False
    trajectory_id = edge.versions[-1].trajectory_id
    previous = graph.data.successful_trajectories.get(trajectory_id)
    if previous is None:
        return False
    try:
        current_episode = int(current_trajectory["episode_index"])
        current_turn = int(current_trajectory["turn_index"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        current_episode == previous.episode_index + 1
        and current_turn == previous.turn_index
    )


def _summary_before_latest_version(edge: EdgeMemory) -> ToolSummary:
    if len(edge.versions) < 2:
        return ToolSummary()
    return ToolSummary.from_dict(
        dataclass_to_dict(edge.versions[-2].tool_summary)
    )


def _rollback_report(edge: EdgeMemory | None) -> dict[str, Any]:
    if edge is None or not edge.versions:
        return {"applied": False}
    reverted = edge.versions[-1]
    return {
        "applied": True,
        "reverted_version": reverted.version,
        "reverted_trajectory_id": reverted.trajectory_id,
        "restored_version": (
            edge.versions[-2].version
            if len(edge.versions) >= 2
            else 0
        ),
        "reason": (
            "The Tool Summary update from the immediately preceding "
            "successful episode was injected and the same turn failed."
        ),
    }


def deduplicate_tool_summary(
    summary: ToolSummary,
    embedder: Embedder,
    thresholds: ThresholdConfig,
) -> tuple[ToolSummary, dict[str, Any]]:
    """Remove exact and semantically near-duplicate Tool Summary items."""

    embedding_cache: dict[str, list[float]] = {}

    def embedding(text: str) -> list[float]:
        normalized = _normalized_dedup_text(text)
        if normalized not in embedding_cache:
            embedding_cache[normalized] = embedder.embed(text)
        return embedding_cache[normalized]

    insight_removals: list[dict[str, Any]] = []
    kept_insights: list[dict[str, Any]] = []
    for item in sorted(
        (
            {
                "id": int(value["id"]),
                "content": str(value["content"]).strip(),
            }
            for value in summary.key_insights
        ),
        key=lambda value: int(value["id"]),
    ):
        content = str(item["content"]).strip()
        duplicate = _find_text_duplicate(
            content,
            kept_insights,
            lambda value: str(value["content"]),
            embedding,
            thresholds.insight_dedup,
        )
        if duplicate is None:
            kept_insights.append(item)
            continue
        kept, similarity = duplicate
        insight_removals.append(
            {
                "removed_id": int(item["id"]),
                "kept_id": int(kept["id"]),
                "similarity": round(similarity, 6),
            }
        )

    checklist_removals: list[dict[str, Any]] = []
    kept_checklist: list[dict[str, Any]] = []
    checklist_items = (
        _checklist_item(value, index)
        for index, value in enumerate(summary.checklist, 1)
    )
    for item in sorted(
        checklist_items,
        key=lambda value: int(value["id"]),
    ):
        content = item["content"]
        duplicate = _find_text_duplicate(
            content,
            kept_checklist,
            lambda value: str(value["content"]),
            embedding,
            thresholds.checklist_dedup,
        )
        if duplicate is None:
            kept_checklist.append(item)
            continue
        kept, similarity = duplicate
        checklist_removals.append(
            {
                "removed_id": int(item["id"]),
                "kept_id": int(kept["id"]),
                "removed_content": content,
                "kept_content": kept["content"],
                "similarity": round(similarity, 6),
            }
        )

    rule_removals: list[dict[str, Any]] = []
    kept_rules: list[dict[str, Any]] = []
    for item in sorted(
        (
            {
                "id": int(value["id"]),
                "condition": str(value["condition"]).strip(),
                "action": str(value["action"]).strip(),
                "reason": str(value["reason"]).strip(),
            }
            for value in summary.rules
        ),
        key=lambda value: int(value["id"]),
    ):
        duplicates = _find_rule_duplicates(
            item,
            kept_rules,
            embedding,
            action_threshold=thresholds.rule_action_dedup,
            combined_threshold=thresholds.rule_dedup,
        )
        if not duplicates:
            kept_rules.append(item)
            continue
        winner = min(
            [item, *(kept for kept, _ in duplicates)],
            key=lambda value: int(value["id"]),
        )
        similarity_by_id = {
            int(kept["id"]): similarity
            for kept, similarity in duplicates
        }
        for kept, _ in duplicates:
            kept_rules.remove(kept)
        kept_rules.append(winner)
        for loser in [item, *(kept for kept, _ in duplicates)]:
            if loser is winner:
                continue
            similarity = (
                similarity_by_id.get(int(loser["id"]))
                or similarity_by_id.get(int(winner["id"]))
                or 1.0
            )
            rule_removals.append(
                {
                    "removed_id": int(loser["id"]),
                    "kept_id": int(winner["id"]),
                    "similarity": round(similarity, 6),
                }
            )

    report = {
        "insights": insight_removals,
        "rules": rule_removals,
        "checklist": checklist_removals,
        "removed_count": (
            len(insight_removals)
            + len(rule_removals)
            + len(checklist_removals)
        ),
    }
    return (
        ToolSummary(
            key_insights=kept_insights,
            rules=sorted(kept_rules, key=lambda item: int(item["id"])),
            checklist=kept_checklist,
        ),
        report,
    )


def _normalized_dedup_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _find_text_duplicate(
    candidate: str,
    kept_items: list[Any],
    text_of: Callable[[Any], str],
    embedding: Callable[[str], list[float]],
    threshold: float,
) -> tuple[Any, float] | None:
    normalized = _normalized_dedup_text(candidate)
    candidate_embedding: list[float] | None = None
    for kept in kept_items:
        kept_text = text_of(kept)
        if normalized == _normalized_dedup_text(kept_text):
            return kept, 1.0
        if candidate_embedding is None:
            candidate_embedding = embedding(candidate)
        similarity = cosine_similarity(
            candidate_embedding,
            embedding(kept_text),
        )
        if similarity >= threshold:
            return kept, similarity
    return None


def _find_rule_duplicates(
    candidate: dict[str, Any],
    kept_rules: list[dict[str, Any]],
    embedding: Callable[[str], list[float]],
    *,
    action_threshold: float,
    combined_threshold: float,
) -> list[tuple[dict[str, Any], float]]:
    candidate_condition = str(candidate["condition"])
    candidate_action = str(candidate["action"])
    candidate_text = _rule_dedup_text(candidate)
    duplicates: list[tuple[dict[str, Any], float]] = []
    for kept in kept_rules:
        kept_condition = str(kept["condition"])
        kept_action = str(kept["action"])
        kept_text = _rule_dedup_text(kept)
        if (
            _normalized_dedup_text(candidate_condition)
            == _normalized_dedup_text(kept_condition)
            and _normalized_dedup_text(candidate_action)
            == _normalized_dedup_text(kept_action)
        ):
            duplicates.append((kept, 1.0))
            continue
        action_similarity = cosine_similarity(
            embedding(candidate_action),
            embedding(kept_action),
        )
        combined_similarity = cosine_similarity(
            embedding(candidate_text),
            embedding(kept_text),
        )
        if (
            action_similarity >= action_threshold
            and combined_similarity >= combined_threshold
        ):
            duplicates.append((kept, combined_similarity))
    return duplicates


def _rule_dedup_text(rule: dict[str, Any]) -> str:
    return (
        f"condition: {rule['condition']}\n"
        f"action: {rule['action']}\n"
        f"reason: {rule['reason']}"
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


def _failure_validation_for_writer(
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Expose failure diagnostics without leaking ground-truth evidence."""

    allowed_keys = (
        "valid",
        "error_type",
        "error_message",
        "failure_reason",
        "reason",
        "error",
        "message",
    )
    return {
        key: validation[key]
        for key in allowed_keys
        if validation.get(key) is not None
    }


def _success_trajectory_for_writer(
    trajectory: dict[str, Any],
) -> dict[str, Any]:
    """Build a minimal successful-trajectory Writer view.

    The graph retains the original trajectory. This projection intentionally
    omits raw responses, conversation history, and the generated milestone
    because each can repeat or summarize a failed function call.
    """

    evidence = trajectory.get("observation", {})
    tool_calls, tool_results = _filter_execution_error_calls(
        evidence.get("tool_calls", []),
        evidence.get("tool_results", []),
    )
    return {
        "turn_index": evidence.get(
            "turn_index",
            trajectory.get("turn_index"),
        ),
        "current_query": evidence.get("current_query", []),
        "state_before": evidence.get("state_before", {}),
        "state_after": evidence.get("state_after", {}),
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "available_functions": evidence.get("available_functions", []),
        "bfcl_validation": _failure_validation_for_writer(
            trajectory.get("bfcl_validation", {})
        ),
    }


def _filter_execution_error_calls(
    tool_calls: list[list[str]],
    tool_results: list[list[str]],
) -> tuple[list[list[str]], list[list[str]]]:
    """Drop only call/result pairs with an explicit execution failure."""

    filtered_calls: list[list[str]] = []
    filtered_results: list[list[str]] = []
    for step_index, call_step in enumerate(tool_calls):
        result_step = (
            tool_results[step_index]
            if step_index < len(tool_results)
            else []
        )
        kept_calls: list[str] = []
        kept_results: list[str] = []
        for call_index, call in enumerate(call_step):
            has_result = call_index < len(result_step)
            result = result_step[call_index] if has_result else None
            if has_result and _is_execution_error_result(result):
                continue
            kept_calls.append(call)
            if has_result:
                kept_results.append(result)
        if kept_calls:
            filtered_calls.append(kept_calls)
            filtered_results.append(kept_results)
    return filtered_calls, filtered_results


def _is_execution_error_result(result: Any) -> bool:
    """Recognize explicit call-level errors without matching business text."""

    if isinstance(result, dict):
        payload = result
    else:
        text = str(result).strip()
        if text.lower().startswith("error during execution:"):
            return True
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return False
    if not isinstance(payload, dict):
        return False

    error_value = payload.get("error")
    if error_value not in (None, "", False, 0, [], {}):
        return True
    status = str(payload.get("status", "")).strip().lower()
    if status in {"error", "failed", "failure"}:
        return True
    return any(
        key in payload and payload[key] is False
        for key in ("success", "ok")
    )
