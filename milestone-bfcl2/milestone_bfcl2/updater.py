from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from .domain import (
    BatchRecord,
    EpisodeExecution,
    InsightVersion,
    KnowledgeOperation,
    SummaryVersion,
    ToolSummary,
    ToolSummaryEdge,
    TrajectoryRecord,
    apply_knowledge_operations,
    apply_tool_summary_update,
)
from .generator import MemoryGenerator, RuleBasedMemoryGenerator
from .graph import GraphStore
from .utils import ceil_ratio, cosine_similarity


class SerialGraphUpdater:
    """Deterministically applies a completed episode batch to one graph writer."""

    def __init__(self, graph: GraphStore, generator: MemoryGenerator):
        self.graph = graph
        self.generator = generator
        self.fallback_generator = RuleBasedMemoryGenerator()

    def apply_batch(
        self, episodes: Iterable[EpisodeExecution], *, batch_id: int
    ) -> BatchRecord:
        materialized = list(episodes)
        ordered = sorted(
            materialized,
            key=lambda item: (
                item.case_id,
                item.repetition,
                item.worker_id,
                item.episode_id,
            ),
        )
        version_before = self.graph.data.graph_version
        dirty_insights: set[str] = set()

        for episode in ordered:
            for turn in sorted(episode.turns, key=lambda item: item.turn_index):
                self._apply_turn(episode, turn, batch_id, dirty_insights)

        self._prune_orphaned_failures()
        cluster_changes = self.graph.recompute_clusters(batch_id)
        for owner_node_id in sorted(cluster_changes):
            self._refresh_insight(
                owner_node_id=owner_node_id,
                batch_id=batch_id,
                trigger="cluster_change",
                reset_change_signal=False,
            )

        trigger_count = ceil_ratio(
            self.graph.config.cluster_k,
            self.graph.config.small_change_trigger_ratio,
        )
        for insight_id in sorted(dirty_insights):
            insight = self.graph.data.insights.get(insight_id)
            if insight is None:
                continue
            if insight.major_change_pending or insight.small_change_count >= trigger_count:
                self._refresh_insight(
                    owner_node_id=insight.owner_node_id,
                    batch_id=batch_id,
                    trigger="tool_summary_change",
                    reset_change_signal=True,
                )

        self.graph.data.graph_version += 1
        record = BatchRecord(
            batch_id=batch_id,
            mode="stage2",
            graph_version_before=version_before,
            graph_version_after=self.graph.data.graph_version,
            episode_ids=[item.episode_id for item in materialized],
            serial_merge_order=[item.episode_id for item in ordered],
        )
        self.graph.data.batches.append(record)
        return record

    def _apply_turn(
        self,
        episode: EpisodeExecution,
        turn,
        batch_id: int,
        dirty_insights: set[str],
    ) -> None:
        source = self.graph.resolve(
            turn.source_summary,
            create=True,
            batch_id=batch_id,
            event_id=f"{episode.episode_id}:{turn.turn_index}:source",
        )
        assert source.node_id is not None
        if source.created:
            self.graph.add_event(
                batch_id=batch_id,
                episode_id=episode.episode_id,
                turn_index=turn.turn_index,
                event_type="MILESTONE_CREATED",
                target_id=source.node_id,
                detail={
                    "role": "source",
                    "summary": asdict(turn.source_summary),
                    "previous_best_similarity": source.similarity,
                },
            )

        destination_node_id: str | None = None
        if turn.success and turn.destination_summary is not None:
            destination = self.graph.resolve(
                turn.destination_summary,
                create=True,
                batch_id=batch_id,
                event_id=f"{episode.episode_id}:{turn.turn_index}:destination",
            )
            destination_node_id = destination.node_id
            assert destination_node_id is not None
            if destination.created:
                self.graph.add_event(
                    batch_id=batch_id,
                    episode_id=episode.episode_id,
                    turn_index=turn.turn_index,
                    event_type="MILESTONE_CREATED",
                    target_id=destination_node_id,
                    detail={
                        "role": "destination",
                        "summary": asdict(turn.destination_summary),
                        "previous_best_similarity": destination.similarity,
                    },
                )

        trajectory_id = self._next_trajectory_id()
        trajectory = TrajectoryRecord(
            trajectory_id=trajectory_id,
            episode_id=episode.episode_id,
            batch_id=batch_id,
            case_id=episode.case_id,
            turn_index=turn.turn_index,
            source_node_id=source.node_id,
            destination_node_id=destination_node_id,
            success=turn.success,
            query_messages=turn.query_messages,
            next_query_messages=turn.next_query_messages,
            state_before=turn.state_before,
            state_after=turn.state_after,
            tool_calls=turn.tool_calls,
            tool_results=turn.tool_results,
            raw_responses=turn.raw_responses,
            bfcl_validation=turn.bfcl_validation,
            memory_injection=turn.memory_injection,
        )
        self.graph.data.trajectories[trajectory_id] = trajectory
        self.graph.add_event(
            batch_id=batch_id,
            episode_id=episode.episode_id,
            turn_index=turn.turn_index,
            event_type=("SUCCESS_TRAJECTORY_STORED" if turn.success else "FAILURE_TRAJECTORY_STORED"),
            target_id=trajectory_id,
            detail={
                "source_node_id": source.node_id,
                "destination_node_id": destination_node_id,
            },
        )

        if turn.success and destination_node_id is not None:
            edge, created = self.graph.ensure_edge(source.node_id, destination_node_id)
            if created:
                self.graph.add_event(
                    batch_id=batch_id,
                    episode_id=episode.episode_id,
                    turn_index=turn.turn_index,
                    event_type="TOOL_SUMMARY_EDGE_CREATED",
                    target_id=edge.edge_id,
                    detail={
                        "source_node_id": source.node_id,
                        "destination_node_id": destination_node_id,
                    },
                )
            if trajectory_id not in edge.success_trajectory_ids:
                edge.success_trajectory_ids.append(trajectory_id)
            pending = self.graph.data.pending_failure_ids.pop(source.node_id, [])
            for failure_id in pending[-self.graph.config.failure_retention :]:
                if failure_id not in edge.failure_trajectory_ids:
                    edge.failure_trajectory_ids.append(failure_id)
            self._trim_failures(edge)
            self._update_edge_summary(edge, trajectory, batch_id, dirty_insights)
            return

        selected_edge = self._selected_memory_edge(turn.memory_injection)
        if selected_edge is None:
            failures = self.graph.data.pending_failure_ids.setdefault(source.node_id, [])
            failures.append(trajectory_id)
            self.graph.data.pending_failure_ids[source.node_id] = failures[
                -self.graph.config.failure_retention :
            ]
            return
        if trajectory_id not in selected_edge.failure_trajectory_ids:
            selected_edge.failure_trajectory_ids.append(trajectory_id)
        self._trim_failures(selected_edge)
        self._update_edge_summary(selected_edge, trajectory, batch_id, dirty_insights)

    def _selected_memory_edge(self, injection) -> ToolSummaryEdge | None:
        for evidence in injection.evidence:
            if "tool_summary" not in evidence.evidence_type:
                continue
            edge = self.graph.data.edges.get(evidence.source_id)
            if edge is not None:
                return edge
        return None

    def _trim_failures(self, edge: ToolSummaryEdge) -> None:
        edge.failure_trajectory_ids = edge.failure_trajectory_ids[
            -self.graph.config.failure_retention :
        ]

    def _prune_orphaned_failures(self) -> None:
        retained = {
            trajectory_id
            for edge in self.graph.data.edges.values()
            for trajectory_id in edge.failure_trajectory_ids
        }
        retained.update(
            trajectory_id
            for ids in self.graph.data.pending_failure_ids.values()
            for trajectory_id in ids
        )
        for trajectory_id, trajectory in list(
            self.graph.data.trajectories.items()
        ):
            if not trajectory.success and trajectory_id not in retained:
                del self.graph.data.trajectories[trajectory_id]

    def _update_edge_summary(
        self,
        edge: ToolSummaryEdge,
        current: TrajectoryRecord,
        batch_id: int,
        dirty_insights: set[str],
    ) -> None:
        source = self.graph.data.nodes[edge.source_node_id].summary.embedding_text()
        target = self.graph.data.nodes[edge.destination_node_id].summary.embedding_text()
        trajectory = asdict(current)
        failure_reason = None if current.success else str(
            current.bfcl_validation.get("error_type") or current.bfcl_validation.get("message") or "BFCL validation failed."
        )
        try:
            candidate = self.generator.write_trajectory_summary(
                trajectory=trajectory,
                trajectory_success=current.success,
                failure_reason=failure_reason,
                source_milestone=source,
                target_milestone=target,
            )
            update = self.generator.merge_tool_summary(
                trajectory_summary=candidate,
                all_tool_summaries=self._all_tool_summaries(edge),
                target_edge_id=edge.edge_id,
            )
        except Exception as exc:
            # A malformed or transient extraction response must not discard an
            # otherwise completed serial batch.  Preserve the evidence with a
            # deterministic local plan and make the fallback visible in the
            # version/event reason.
            candidate = self.fallback_generator.write_trajectory_summary(
                trajectory=trajectory,
                trajectory_success=current.success,
                failure_reason=failure_reason,
                source_milestone=source,
                target_milestone=target,
            )
            update = self.fallback_generator.merge_tool_summary(
                trajectory_summary=candidate,
                all_tool_summaries=self._all_tool_summaries(edge),
                target_edge_id=edge.edge_id,
            )
            fallback_reason = f"Fallback after generator error: {type(exc).__name__}: {exc}"
        else:
            fallback_reason = ""
        before = ToolSummary.from_dict(asdict(edge.tool_summary))
        edge.tool_summary = apply_tool_summary_update(before, update)
        changed_items = self._changed_items(before, edge.tool_summary)
        verification_update = {"target_edge_id": edge.edge_id, "insight_operations": [], "rule_operations": [], "checklist_operations": []}
        if any(changed_items.values()):
            try:
                verification_update = self.generator.verify_tool_summary(
                    trajectory_summary=candidate,
                    all_tool_summaries=self._all_tool_summaries(edge),
                    target_edge_id=edge.edge_id,
                    changed_items=changed_items,
                )
                edge.tool_summary = apply_tool_summary_update(edge.tool_summary, verification_update)
            except Exception as exc:
                fallback_reason = (fallback_reason + "; " if fallback_reason else "") + f"Verifier fallback: {type(exc).__name__}: {exc}"
        edge.refresh_legacy_items()
        try:
            change_plan = self.generator.assess_tool_summary_change(
                target_edge_id=edge.edge_id,
                tool_summary_before=asdict(before),
                trajectory_summary=candidate,
                merge_update=update,
                verification_update=verification_update,
                tool_summary_after=asdict(edge.tool_summary),
            )
        except Exception as exc:
            change_plan = self.fallback_generator.assess_tool_summary_change(
                target_edge_id=edge.edge_id,
                tool_summary_before=asdict(before),
                trajectory_summary=candidate,
                merge_update=update,
                verification_update=verification_update,
                tool_summary_after=asdict(edge.tool_summary),
            )
            fallback_reason = (fallback_reason + "; " if fallback_reason else "") + f"Change assessment fallback: {type(exc).__name__}: {exc}"
        significant_change = change_plan.significant_change
        edge.versions.append(
            SummaryVersion(
                version=len(edge.versions) + 1,
                batch_id=batch_id,
                trajectory_id=current.trajectory_id,
                operations=[],
                significant_change=significant_change,
                contradiction=change_plan.contradiction,
                reason=(fallback_reason + "; " if fallback_reason else "") + change_plan.reason,
                items_after=[type(item)(item.item_id, item.content) for item in edge.items],
            )
        )
        self.graph.add_event(
            batch_id=batch_id,
            episode_id=current.episode_id,
            turn_index=current.turn_index,
            event_type="TOOL_SUMMARY_UPDATED",
            target_id=edge.edge_id,
            detail={
                "trajectory_summary": candidate,
                "merge_update": update,
                "verification_update": verification_update,
                "changed_items": changed_items,
                "significant_change": significant_change,
                "contradiction": change_plan.contradiction,
                "reason": change_plan.reason,
            },
        )
        for insight_id in edge.supported_insight_ids:
            insight = self.graph.data.insights.get(insight_id)
            if insight is None:
                continue
            if change_plan.significant_change or change_plan.contradiction:
                insight.major_change_pending = True
            else:
                insight.small_change_count += 1
            dirty_insights.add(insight_id)

    def _all_tool_summaries(self, target: ToolSummaryEdge) -> list[dict]:
        return [
            {
                "edge_id": edge.edge_id,
                "tool_summary": asdict(
                    target.tool_summary if edge.edge_id == target.edge_id else edge.tool_summary
                ),
            }
            for edge in sorted(self.graph.data.edges.values(), key=lambda item: item.edge_id)
        ]

    @staticmethod
    def _changed_items(before: ToolSummary, after: ToolSummary) -> dict[str, list[dict]]:
        def changed(old: list[dict], new: list[dict], id_key: str) -> list[dict]:
            old_by_id = {item["id"]: item for item in old}
            return [{id_key: item["id"], **item} for item in new if old_by_id.get(item["id"]) != item]
        return {
            "insights": changed(before.key_insights, after.key_insights, "insight_id"),
            "rules": changed(before.rules, after.rules, "rule_id"),
            "checklist": changed(before.checklist, after.checklist, "checklist_id"),
        }

    def _latest_trajectory(self, ids: list[str]) -> TrajectoryRecord | None:
        for trajectory_id in reversed(ids):
            trajectory = self.graph.data.trajectories.get(trajectory_id)
            if trajectory is not None:
                return trajectory
        return None

    def _next_trajectory_id(self) -> str:
        indexes = []
        for value in self.graph.data.trajectories:
            if value.startswith("t") and value[1:].isdigit():
                indexes.append(int(value[1:]))
        for event in self.graph.data.events:
            value = event.target_id
            if value.startswith("t") and value[1:].isdigit():
                indexes.append(int(value[1:]))
        return f"t{max(indexes, default=-1) + 1}"

    def _fallback_success(self, edge: ToolSummaryEdge) -> TrajectoryRecord | None:
        source = self.graph.data.nodes[edge.source_node_id]
        candidates: list[tuple[float, str, TrajectoryRecord]] = []
        for candidate_edge in self.graph.data.edges.values():
            if not candidate_edge.success_trajectory_ids:
                continue
            candidate_source = self.graph.data.nodes[candidate_edge.source_node_id]
            similarity = cosine_similarity(source.embedding, candidate_source.embedding)
            if similarity < self.graph.config.cluster_similarity_threshold:
                continue
            trajectory = self._latest_trajectory(candidate_edge.success_trajectory_ids)
            if trajectory is not None:
                candidates.append((similarity, candidate_edge.edge_id, trajectory))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[0][2]

    def _refresh_insight(
        self,
        *,
        owner_node_id: str,
        batch_id: int,
        trigger: str,
        reset_change_signal: bool,
    ) -> None:
        cluster = self.graph.data.clusters.get(owner_node_id)
        if cluster is None:
            return
        member_ids = [
            item.node_id
            for item in cluster.members[: self.graph.config.insight_evidence_milestones]
        ]
        edges = []
        for member_id in member_ids:
            edges.extend(self.graph.outgoing_edges(member_id))
        edges = sorted({edge.edge_id: edge for edge in edges}.values(), key=lambda edge: edge.edge_id)
        supported_edges = [edge for edge in edges if edge.items]
        if not supported_edges:
            return

        insight, created = self.graph.ensure_insight(owner_node_id)
        success_ids: list[str] = []
        failure_ids: list[str] = []
        for edge in supported_edges:
            success_ids.extend(reversed(edge.success_trajectory_ids))
            failure_ids.extend(reversed(edge.failure_trajectory_ids))
        selected_ids = success_ids[: self.graph.config.insight_trajectory_k]
        if len(selected_ids) < self.graph.config.insight_trajectory_k:
            selected_ids.extend(
                failure_ids[
                    : self.graph.config.insight_trajectory_k - len(selected_ids)
                ]
            )
        trajectories = [
            self.graph.data.trajectories[trajectory_id].compact_text()
            for trajectory_id in selected_ids
            if trajectory_id in self.graph.data.trajectories
        ]
        evidence = {
            "owner_node_id": owner_node_id,
            "cluster": [asdict(item) for item in cluster.members],
            "tool_summaries": [
                {
                    "edge_id": edge.edge_id,
                    "tool_summary": asdict(edge.tool_summary),
                }
                for edge in supported_edges
            ],
            "trajectories": trajectories,
        }
        try:
            plan = self.generator.plan_insight(existing=insight.items, evidence=evidence)
        except Exception as exc:
            plan = self.fallback_generator.plan_insight(
                existing=insight.items,
                evidence=evidence,
            )
            plan.reason = f"Fallback after generator error: {type(exc).__name__}: {exc}"
        old_support = set(insight.support_edge_ids)
        new_support = {edge.edge_id for edge in supported_edges}
        insight.items = apply_knowledge_operations(insight.items, plan.operations)
        insight.support_edge_ids = sorted(new_support)
        insight.versions.append(
            InsightVersion(
                version=len(insight.versions) + 1,
                batch_id=batch_id,
                trigger=trigger,
                operations=plan.operations,
                reason=plan.reason,
                evidence_edge_ids=sorted(new_support),
                items_after=[type(item)(item.item_id, item.content) for item in insight.items],
            )
        )
        for edge_id in old_support - new_support:
            edge = self.graph.data.edges.get(edge_id)
            if edge and insight.insight_id in edge.supported_insight_ids:
                edge.supported_insight_ids.remove(insight.insight_id)
        for edge_id in new_support:
            edge = self.graph.data.edges[edge_id]
            if insight.insight_id not in edge.supported_insight_ids:
                edge.supported_insight_ids.append(insight.insight_id)
                edge.supported_insight_ids.sort()
        if reset_change_signal:
            insight.small_change_count = 0
            insight.major_change_pending = False
        self.graph.add_event(
            batch_id=batch_id,
            episode_id="",
            turn_index=-1,
            event_type=("INSIGHT_CREATED" if created else "INSIGHT_UPDATED"),
            target_id=insight.insight_id,
            detail={
                "owner_node_id": owner_node_id,
                "trigger": trigger,
                "operations": [asdict(item) for item in plan.operations],
                "support_edge_ids": sorted(new_support),
                "change_signal_reset": reset_change_signal,
            },
        )
