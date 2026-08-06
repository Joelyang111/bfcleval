from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from threading import RLock
from typing import Any, Iterable

from .domain import (
    BatchRecord,
    EpisodeExecution,
    InsightVersion,
    KnowledgeItem,
    KnowledgeOperation,
    KnowledgePlan,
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


@dataclass(frozen=True)
class _InsightRefreshRequest:
    triggers: tuple[str, ...]
    reset_change_signal: bool


@dataclass(frozen=True)
class _PreparedInsightRefresh:
    owner_node_id: str
    trigger: str
    reset_change_signal: bool
    support_edge_ids: tuple[str, ...]
    plan: KnowledgePlan


@dataclass(frozen=True)
class _PreparedToolSummary:
    source_node_id: str
    current_trajectory_id: str
    evidence_trajectory_ids: tuple[str, ...]
    trajectory_summary: dict[str, Any]
    merge_update: dict[str, Any]
    verification_update: dict[str, Any]
    changed_items: dict[str, list[dict[str, Any]]]
    tool_summary_after: ToolSummary
    change_plan: KnowledgePlan
    fallback_reason: str


class SerialGraphUpdater:
    """Online base-graph writer with parallel batch-end memory extraction."""

    def __init__(
        self,
        graph: GraphStore,
        generator: MemoryGenerator,
        *,
        max_workers: int = 1,
    ):
        self.graph = graph
        self.generator = generator
        self.fallback_generator = RuleBasedMemoryGenerator()
        self.max_workers = max(1, int(max_workers))
        self._lock = RLock()
        self._dirty_sources_by_batch: dict[int, set[str]] = {}
        self._dirty_trajectory_ids_by_batch: dict[int, dict[str, list[str]]] = {}

    def snapshot(self) -> GraphStore:
        """Return a consistent live graph view for one running turn."""

        with self._lock:
            return self.graph.snapshot()

    def ensure_source_milestone(
        self,
        *,
        summary,
        batch_id: int,
        episode_id: str,
        turn_index: int,
    ) -> str:
        """Create/reuse the source milestone before the turn is executed."""

        with self._lock:
            return self._resolve_milestone(
                summary=summary,
                batch_id=batch_id,
                episode_id=episode_id,
                turn_index=turn_index,
                role="source",
            )

    def record_episode(self, episode: EpisodeExecution, *, batch_id: int) -> None:
        """Immediately attach every not-yet-recorded turn to the live graph."""

        with self._lock:
            for turn in sorted(episode.turns, key=lambda item: item.turn_index):
                if self._existing_trajectory(episode.episode_id, turn.turn_index):
                    continue
                self._apply_turn(episode, turn, batch_id)

    def apply_batch(
        self, episodes: Iterable[EpisodeExecution], *, batch_id: int
    ) -> BatchRecord:
        """Compatibility path: record turns, then run the batch-end phase."""

        materialized = list(episodes)
        for episode in self._ordered_episodes(materialized):
            self.record_episode(episode, batch_id=batch_id)
        return self.finalize_batch(materialized, batch_id=batch_id)

    def finalize_batch(
        self,
        episodes: Iterable[EpisodeExecution],
        *,
        batch_id: int,
    ) -> BatchRecord:
        """Parallelize Tool Summary/cluster/Insight after online base writes."""

        materialized = list(episodes)
        ordered = self._ordered_episodes(materialized)
        for episode in ordered:
            self.record_episode(episode, batch_id=batch_id)

        version_before = self.graph.data.graph_version
        episode_ids = {item.episode_id for item in materialized}
        dirty_sources = set(self._dirty_sources_by_batch.get(batch_id, set()))
        dirty_trajectory_ids = self._dirty_trajectory_ids_by_batch.setdefault(
            batch_id,
            {},
        )
        for trajectory in self.graph.data.trajectories.values():
            if trajectory.batch_id != batch_id or trajectory.episode_id not in episode_ids:
                continue
            dirty_sources.add(trajectory.source_node_id)
            ids = dirty_trajectory_ids.setdefault(trajectory.source_node_id, [])
            if trajectory.trajectory_id not in ids:
                ids.append(trajectory.trajectory_id)

        for source_node_id in sorted(dirty_sources):
            self._synchronize_outgoing_edges(source_node_id)

        dirty_insights: set[str] = set()
        unlinked_summary_sources: set[str] = set()
        self._refresh_tool_summaries_parallel(
            dirty_sources,
            dirty_trajectory_ids=dirty_trajectory_ids,
            batch_id=batch_id,
            dirty_insights=dirty_insights,
            unlinked_summary_sources=unlinked_summary_sources,
        )
        self._prune_orphaned_failures()
        cluster_changes = self.graph.recompute_clusters(
            batch_id,
            max_workers=self.max_workers,
        )
        refresh_requests: dict[str, _InsightRefreshRequest] = {}
        for owner_node_id in sorted(cluster_changes):
            self._schedule_insight_refresh(
                refresh_requests,
                owner_node_id,
                trigger="cluster_change",
                reset_change_signal=False,
            )
        for source_node_id in sorted(unlinked_summary_sources):
            for owner_node_id, cluster in sorted(self.graph.data.clusters.items()):
                if source_node_id not in {item.node_id for item in cluster.members}:
                    continue
                self._schedule_insight_refresh(
                    refresh_requests,
                    owner_node_id,
                    trigger="tool_summary_change",
                    reset_change_signal=True,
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
                self._schedule_insight_refresh(
                    refresh_requests,
                    insight.owner_node_id,
                    trigger="tool_summary_change",
                    reset_change_signal=True,
                )
        self._refresh_insights_parallel(refresh_requests, batch_id=batch_id)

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
        self._dirty_sources_by_batch.pop(batch_id, None)
        self._dirty_trajectory_ids_by_batch.pop(batch_id, None)
        return record

    @staticmethod
    def _ordered_episodes(
        episodes: Iterable[EpisodeExecution],
    ) -> list[EpisodeExecution]:
        return sorted(
            episodes,
            key=lambda item: (
                item.case_id,
                item.repetition,
                item.worker_id,
                item.episode_id,
            ),
        )

    def _apply_turn(
        self,
        episode: EpisodeExecution,
        turn,
        batch_id: int,
    ) -> None:
        source_node_id = self._resolve_milestone(
            summary=turn.source_summary,
            batch_id=batch_id,
            episode_id=episode.episode_id,
            turn_index=turn.turn_index,
            role="source",
        )

        destination_node_id: str | None = None
        if turn.success and turn.destination_summary is not None:
            destination_node_id = self._resolve_milestone(
                summary=turn.destination_summary,
                batch_id=batch_id,
                episode_id=episode.episode_id,
                turn_index=turn.turn_index,
                role="destination",
            )

        trajectory_id = self._next_trajectory_id()
        trajectory = TrajectoryRecord(
            trajectory_id=trajectory_id,
            episode_id=episode.episode_id,
            batch_id=batch_id,
            case_id=episode.case_id,
            turn_index=turn.turn_index,
            source_node_id=source_node_id,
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

        if turn.success and destination_node_id is not None:
            edge, created = self._resolve_success_edge(
                source_node_id=source_node_id,
                destination_node_id=destination_node_id,
                batch_id=batch_id,
                episode_id=episode.episode_id,
                turn_index=turn.turn_index,
            )
            if created:
                self.graph.add_event(
                    batch_id=batch_id,
                    episode_id=episode.episode_id,
                    turn_index=turn.turn_index,
                    event_type="TOOL_SUMMARY_EDGE_CREATED",
                    target_id=edge.edge_id,
                    detail={
                        "source_node_id": source_node_id,
                        "destination_node_id": destination_node_id,
                    },
                )
            self._synchronize_outgoing_edges(source_node_id)
            target_edges = self.graph.outgoing_edges(source_node_id)
            for target_edge in target_edges:
                if trajectory_id not in target_edge.success_trajectory_ids:
                    target_edge.success_trajectory_ids.append(trajectory_id)
        else:
            outgoing = self.graph.outgoing_edges(source_node_id)
            target_edges = [edge for edge in outgoing if edge.success_trajectory_ids]
            if target_edges:
                created = False
            else:
                pending, created = self.graph.ensure_edge(source_node_id, None)
                target_edges = [pending]
            if created:
                self.graph.add_event(
                    batch_id=batch_id,
                    episode_id=episode.episode_id,
                    turn_index=turn.turn_index,
                    event_type="TOOL_SUMMARY_EDGE_CREATED",
                    target_id=target_edges[0].edge_id,
                    detail={
                        "source_node_id": source_node_id,
                        "destination_node_id": None,
                        "pending_destination": True,
                    },
                )
            for target_edge in target_edges:
                if trajectory_id not in target_edge.failure_trajectory_ids:
                    target_edge.failure_trajectory_ids.append(trajectory_id)

        self._synchronize_outgoing_edges(source_node_id)
        attached_edge_ids = [
            edge.edge_id for edge in self.graph.outgoing_edges(source_node_id)
        ]
        self.graph.add_event(
            batch_id=batch_id,
            episode_id=episode.episode_id,
            turn_index=turn.turn_index,
            event_type=(
                "SUCCESS_TRAJECTORY_STORED"
                if turn.success
                else "FAILURE_TRAJECTORY_STORED"
            ),
            target_id=trajectory_id,
            detail={
                "source_node_id": source_node_id,
                "destination_node_id": destination_node_id,
                "attached_edge_ids": attached_edge_ids,
                "online": True,
            },
        )
        self._dirty_sources_by_batch.setdefault(batch_id, set()).add(source_node_id)
        self._dirty_trajectory_ids_by_batch.setdefault(batch_id, {}).setdefault(
            source_node_id,
            [],
        ).append(trajectory_id)

    def _resolve_milestone(
        self,
        *,
        summary,
        batch_id: int,
        episode_id: str,
        turn_index: int,
        role: str,
    ) -> str:
        resolution = self.graph.resolve(
            summary,
            create=True,
            batch_id=batch_id,
            event_id=f"{episode_id}:{turn_index}:{role}",
        )
        assert resolution.node_id is not None
        if resolution.created:
            self.graph.add_event(
                batch_id=batch_id,
                episode_id=episode_id,
                turn_index=turn_index,
                event_type="MILESTONE_CREATED",
                target_id=resolution.node_id,
                detail={
                    "role": role,
                    "summary": asdict(summary),
                    "previous_best_similarity": resolution.similarity,
                    "online": True,
                },
            )
        return resolution.node_id

    def _existing_trajectory(
        self,
        episode_id: str,
        turn_index: int,
    ) -> TrajectoryRecord | None:
        return next(
            (
                trajectory
                for trajectory in self.graph.data.trajectories.values()
                if trajectory.episode_id == episode_id
                and trajectory.turn_index == turn_index
            ),
            None,
        )

    def _resolve_success_edge(
        self,
        *,
        source_node_id: str,
        destination_node_id: str,
        batch_id: int,
        episode_id: str,
        turn_index: int,
    ) -> tuple[ToolSummaryEdge, bool]:
        pending = self.graph.find_edge(source_node_id, None)
        resolved = self.graph.find_edge(source_node_id, destination_node_id)
        if pending is None:
            return self.graph.ensure_edge(source_node_id, destination_node_id)
        if resolved is None:
            pending.destination_node_id = destination_node_id
            self.graph.add_event(
                batch_id=batch_id,
                episode_id=episode_id,
                turn_index=turn_index,
                event_type="TOOL_SUMMARY_EDGE_DESTINATION_SET",
                target_id=pending.edge_id,
                detail={
                    "source_node_id": source_node_id,
                    "destination_node_id": destination_node_id,
                },
            )
            return pending, False

        self._merge_pending_edge(pending, resolved)
        self.graph.add_event(
            batch_id=batch_id,
            episode_id=episode_id,
            turn_index=turn_index,
            event_type="TOOL_SUMMARY_EDGE_MERGED",
            target_id=resolved.edge_id,
            detail={
                "pending_edge_id": pending.edge_id,
                "source_node_id": source_node_id,
                "destination_node_id": destination_node_id,
            },
        )
        return resolved, False

    def _merge_pending_edge(
        self,
        pending: ToolSummaryEdge,
        resolved: ToolSummaryEdge,
    ) -> None:
        resolved.success_trajectory_ids = list(
            dict.fromkeys(
                [*resolved.success_trajectory_ids, *pending.success_trajectory_ids]
            )
        )
        resolved.failure_trajectory_ids = list(
            dict.fromkeys(
                [*resolved.failure_trajectory_ids, *pending.failure_trajectory_ids]
            )
        )
        self._trim_failures(resolved)

        resolved.tool_summary = self._merge_tool_summary_values(
            resolved.tool_summary,
            pending.tool_summary,
        )
        resolved.refresh_legacy_items()
        for version in pending.versions:
            resolved.versions.append(
                SummaryVersion(
                    version=len(resolved.versions) + 1,
                    batch_id=version.batch_id,
                    trajectory_id=version.trajectory_id,
                    operations=version.operations,
                    significant_change=version.significant_change,
                    contradiction=version.contradiction,
                    reason=f"Migrated from pending edge {pending.edge_id}: {version.reason}",
                    items_after=[
                        KnowledgeItem(item.item_id, item.content)
                        for item in version.items_after
                    ],
                )
            )

        for insight_id in pending.supported_insight_ids:
            insight = self.graph.data.insights.get(insight_id)
            if insight is None:
                continue
            insight.support_edge_ids = sorted(
                {
                    resolved.edge_id if edge_id == pending.edge_id else edge_id
                    for edge_id in insight.support_edge_ids
                }
            )
            if insight_id not in resolved.supported_insight_ids:
                resolved.supported_insight_ids.append(insight_id)
        resolved.supported_insight_ids.sort()
        del self.graph.data.edges[pending.edge_id]

    def _synchronize_outgoing_edges(self, source_node_id: str) -> None:
        """Keep the rare multi-edge source's evidence and memory identical."""

        edges = self.graph.outgoing_edges(source_node_id)
        if not edges:
            return
        success_ids = list(
            dict.fromkeys(
                trajectory_id
                for edge in edges
                for trajectory_id in edge.success_trajectory_ids
            )
        )
        failure_ids = list(
            dict.fromkeys(
                trajectory_id
                for edge in edges
                for trajectory_id in edge.failure_trajectory_ids
            )
        )[-self.graph.config.failure_retention :]
        canonical = sorted(
            edges,
            key=lambda edge: (-len(edge.versions), -len(edge.items), edge.edge_id),
        )[0]
        canonical_summary = self._copy_tool_summary(canonical.tool_summary)
        canonical_versions = self._copy_summary_versions(canonical.versions)
        insight_ids = sorted(
            {
                insight_id
                for edge in edges
                for insight_id in edge.supported_insight_ids
            }
        )
        edge_ids = {edge.edge_id for edge in edges}
        for edge in edges:
            edge.success_trajectory_ids = list(success_ids)
            edge.failure_trajectory_ids = list(failure_ids)
            edge.tool_summary = self._copy_tool_summary(canonical_summary)
            edge.refresh_legacy_items()
            edge.versions = self._copy_summary_versions(canonical_versions)
            edge.supported_insight_ids = list(insight_ids)
        for insight_id in insight_ids:
            insight = self.graph.data.insights.get(insight_id)
            if insight is not None:
                insight.support_edge_ids = sorted(
                    set(insight.support_edge_ids) | edge_ids
                )

    @staticmethod
    def _copy_items(items: list[KnowledgeItem]) -> list[KnowledgeItem]:
        return [KnowledgeItem(item.item_id, item.content) for item in items]

    @staticmethod
    def _copy_tool_summary(summary: ToolSummary) -> ToolSummary:
        return ToolSummary.from_dict(asdict(summary))

    @staticmethod
    def _merge_tool_summary_values(
        primary: ToolSummary,
        secondary: ToolSummary,
    ) -> ToolSummary:
        merged = ToolSummary.from_dict(asdict(primary))
        known_insights = {item["content"] for item in merged.key_insights}
        for item in secondary.key_insights:
            if item["content"] not in known_insights:
                merged.key_insights.append(
                    {
                        "id": max(
                            (value["id"] for value in merged.key_insights),
                            default=0,
                        )
                        + 1,
                        "content": item["content"],
                    }
                )
                known_insights.add(item["content"])

        known_rules = {
            (item["condition"], item["action"], item["reason"])
            for item in merged.rules
        }
        for item in secondary.rules:
            key = (item["condition"], item["action"], item["reason"])
            if key not in known_rules:
                merged.rules.append(
                    {
                        "id": max(
                            (value["id"] for value in merged.rules),
                            default=0,
                        )
                        + 1,
                        "condition": item["condition"],
                        "action": item["action"],
                        "reason": item["reason"],
                    }
                )
                known_rules.add(key)

        known_checklist = {item["content"] for item in merged.checklist}
        for item in secondary.checklist:
            if item["content"] not in known_checklist:
                merged.checklist.append(
                    {
                        "id": max(
                            (value["id"] for value in merged.checklist),
                            default=0,
                        )
                        + 1,
                        "content": item["content"],
                    }
                )
                known_checklist.add(item["content"])
        return merged

    def _copy_summary_versions(
        self,
        versions: list[SummaryVersion],
    ) -> list[SummaryVersion]:
        return [
            SummaryVersion(
                version=version.version,
                batch_id=version.batch_id,
                trajectory_id=version.trajectory_id,
                operations=list(version.operations),
                significant_change=version.significant_change,
                contradiction=version.contradiction,
                reason=version.reason,
                items_after=self._copy_items(version.items_after),
            )
            for version in versions
        ]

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
        for trajectory_id, trajectory in list(
            self.graph.data.trajectories.items()
        ):
            if not trajectory.success and trajectory_id not in retained:
                del self.graph.data.trajectories[trajectory_id]

    def _refresh_tool_summaries_parallel(
        self,
        dirty_sources: set[str],
        *,
        dirty_trajectory_ids: dict[str, list[str]],
        batch_id: int,
        dirty_insights: set[str],
        unlinked_summary_sources: set[str],
    ) -> None:
        source_ids = sorted(dirty_sources)
        if not source_ids:
            return

        def prepare(source_node_id: str) -> _PreparedToolSummary | None:
            edges = self.graph.outgoing_edges(source_node_id)
            if not edges:
                return None
            edge = edges[0]
            current = self._latest_trajectory(
                dirty_trajectory_ids.get(source_node_id, [])
            )
            if current is None:
                current = self._latest_trajectory(
                    [*edge.success_trajectory_ids, *edge.failure_trajectory_ids]
                )
            if current is None:
                return None
            return self._prepare_tool_summary(edge, current)

        worker_count = max(1, min(self.max_workers, len(source_ids)))
        if worker_count == 1:
            prepared = [prepare(source_node_id) for source_node_id in source_ids]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                prepared = list(executor.map(prepare, source_ids))
        for result in prepared:
            if result is not None:
                self._apply_prepared_tool_summary(
                    result,
                    batch_id=batch_id,
                    dirty_insights=dirty_insights,
                    unlinked_summary_sources=unlinked_summary_sources,
                )

    def _prepare_tool_summary(
        self,
        edge: ToolSummaryEdge,
        current: TrajectoryRecord,
    ) -> _PreparedToolSummary:
        if current.success:
            # A successful update is explained by the current task's own
            # successful trajectory only.  Older successes on the same edge
            # are deliberately not mixed into this Writer call.
            evidence = [current]
            reference_trajectories: list[TrajectoryRecord] = []
        else:
            # A failure is interpreted against up to two successful examples
            # from similar milestones.  The failed trajectory remains the
            # primary/current-task evidence and the successes are explicitly
            # marked as reference-task evidence in the Writer prompt.
            reference_trajectories = self._fallback_successes(
                edge,
                limit=2,
                exclude_source_node_id=edge.source_node_id,
            )
            evidence = [current, *reference_trajectories]
        before = self._copy_tool_summary(edge.tool_summary)
        fallback_reason = ""
        try:
            candidate = self._write_trajectory_candidates(
                self.generator,
                edge,
                current,
                reference_trajectories=reference_trajectories,
            )
            merge_update = self.generator.merge_tool_summary(
                trajectory_summary=candidate,
                all_tool_summaries=self._all_tool_summaries(
                    edge,
                    target_summary=before,
                ),
                target_edge_id=edge.edge_id,
            )
        except Exception as exc:
            candidate = self._write_trajectory_candidates(
                self.fallback_generator,
                edge,
                current,
                reference_trajectories=reference_trajectories,
            )
            merge_update = self.fallback_generator.merge_tool_summary(
                trajectory_summary=candidate,
                all_tool_summaries=self._all_tool_summaries(
                    edge,
                    target_summary=before,
                ),
                target_edge_id=edge.edge_id,
            )
            fallback_reason = (
                f"Fallback after generator error: {type(exc).__name__}: {exc}"
            )

        after_merge = apply_tool_summary_update(before, merge_update)
        changed_items = self._changed_items(before, after_merge)
        verification_update = self._empty_tool_summary_update(edge.edge_id)
        if any(changed_items.values()):
            try:
                verification_update = self.generator.verify_tool_summary(
                    trajectory_summary=candidate,
                    all_tool_summaries=self._all_tool_summaries(
                        edge,
                        target_summary=after_merge,
                    ),
                    target_edge_id=edge.edge_id,
                    changed_items=changed_items,
                )
            except Exception as exc:
                fallback_reason = (
                    f"{fallback_reason}; " if fallback_reason else ""
                ) + f"Verifier fallback: {type(exc).__name__}: {exc}"
        after_verification = apply_tool_summary_update(
            after_merge,
            verification_update,
        )
        try:
            change_plan = self.generator.assess_tool_summary_change(
                target_edge_id=edge.edge_id,
                tool_summary_before=asdict(before),
                trajectory_summary=candidate,
                merge_update=merge_update,
                verification_update=verification_update,
                tool_summary_after=asdict(after_verification),
            )
        except Exception as exc:
            change_plan = self.fallback_generator.assess_tool_summary_change(
                target_edge_id=edge.edge_id,
                tool_summary_before=asdict(before),
                trajectory_summary=candidate,
                merge_update=merge_update,
                verification_update=verification_update,
                tool_summary_after=asdict(after_verification),
            )
            fallback_reason = (
                f"{fallback_reason}; " if fallback_reason else ""
            ) + f"Change assessment fallback: {type(exc).__name__}: {exc}"
        return _PreparedToolSummary(
            source_node_id=edge.source_node_id,
            current_trajectory_id=current.trajectory_id,
            evidence_trajectory_ids=tuple(
                trajectory.trajectory_id for trajectory in evidence
            ),
            trajectory_summary=candidate,
            merge_update=merge_update,
            verification_update=verification_update,
            changed_items=changed_items,
            tool_summary_after=after_verification,
            change_plan=change_plan,
            fallback_reason=fallback_reason,
        )

    def _tool_summary_trajectories(
        self,
        edge: ToolSummaryEdge,
    ) -> list[TrajectoryRecord]:
        latest_failure = self._latest_trajectory(edge.failure_trajectory_ids)
        latest_successes = self._latest_trajectories(
            edge.success_trajectory_ids,
            limit=2,
        )
        fallback_successes = (
            [] if latest_successes else self._fallback_successes(edge, limit=2)
        )
        selected = [*latest_successes, *fallback_successes]
        if latest_failure is not None:
            selected.append(latest_failure)
        deduplicated: list[TrajectoryRecord] = []
        seen: set[str] = set()
        for trajectory in selected:
            if trajectory.trajectory_id in seen:
                continue
            seen.add(trajectory.trajectory_id)
            deduplicated.append(trajectory)
        return deduplicated

    def _write_trajectory_candidates(
        self,
        generator: MemoryGenerator,
        edge: ToolSummaryEdge,
        trajectory: TrajectoryRecord,
        *,
        reference_trajectories: list[TrajectoryRecord] | None = None,
    ) -> dict[str, Any]:
        source, target = self._trajectory_milestones(edge, trajectory)
        failure_reason = self._trajectory_failure_reason(trajectory)
        references = []
        for reference in reference_trajectories or []:
            reference_source, reference_target = self._trajectory_milestones(
                self._edge_for_trajectory(reference) or edge,
                reference,
            )
            references.append(
                {
                    "source_milestone": reference_source,
                    "target_milestone": reference_target,
                    "trajectory": asdict(reference),
                }
            )
        return generator.write_trajectory_summary(
            trajectory=asdict(trajectory),
            trajectory_success=trajectory.success,
            failure_reason=failure_reason,
            source_milestone=source,
            target_milestone=target,
            reference_trajectories=references,
        )

    def _trajectory_milestones(
        self,
        edge: ToolSummaryEdge,
        trajectory: TrajectoryRecord,
    ) -> tuple[str, str]:
        source = self.graph.data.nodes[
            trajectory.source_node_id
        ].summary.embedding_text()
        destination_node_id = (
            trajectory.destination_node_id or edge.destination_node_id
        )
        target = (
            self.graph.data.nodes[destination_node_id].summary.embedding_text()
            if destination_node_id is not None
            else (
                "No confirmed destination milestone. The attempt failed "
                "before a validated transition was established."
            )
        )
        return source, target

    @staticmethod
    def _trajectory_failure_reason(
        trajectory: TrajectoryRecord,
    ) -> str | None:
        if trajectory.success:
            return None
        return str(
            trajectory.bfcl_validation.get("error_type")
            or trajectory.bfcl_validation.get("message")
            or "BFCL validation failed."
        )

    def _edge_for_trajectory(
        self,
        trajectory: TrajectoryRecord,
    ) -> ToolSummaryEdge | None:
        for edge in self.graph.data.edges.values():
            if trajectory.trajectory_id in (
                edge.success_trajectory_ids + edge.failure_trajectory_ids
            ):
                return edge
        return None

    @staticmethod
    def _combine_trajectory_summaries(
        summaries: list[tuple[TrajectoryRecord, dict[str, Any]]],
    ) -> dict[str, Any]:
        analyses: list[str] = []
        insights: list[str] = []
        rules: list[dict[str, str]] = []
        checklist: list[str] = []
        seen_insights: set[str] = set()
        seen_rules: set[tuple[str, str, str]] = set()
        seen_checklist: set[str] = set()
        for trajectory, summary in summaries:
            outcome = "success" if trajectory.success else "failure"
            analyses.append(
                f"{trajectory.trajectory_id} ({outcome}): "
                f"{str(summary.get('analysis', '')).strip()}"
            )
            for insight in summary.get("insights", []):
                text = str(insight).strip()
                if text and text not in seen_insights:
                    seen_insights.add(text)
                    insights.append(text)
            for raw_rule in summary.get("rules", []):
                rule = {
                    key: str(raw_rule.get(key, "")).strip()
                    for key in ("condition", "action", "reason")
                }
                key = (rule["condition"], rule["action"], rule["reason"])
                if all(key) and key not in seen_rules:
                    seen_rules.add(key)
                    rules.append(rule)
            for item in summary.get("checklist", []):
                text = str(item).strip()
                if text and text not in seen_checklist:
                    seen_checklist.add(text)
                    checklist.append(text)
        return {
            "analysis": "\n".join(analyses),
            "insights": insights,
            "rules": rules,
            "checklist": checklist,
        }

    def _apply_prepared_tool_summary(
        self,
        prepared: _PreparedToolSummary,
        *,
        batch_id: int,
        dirty_insights: set[str],
        unlinked_summary_sources: set[str],
    ) -> None:
        edges = self.graph.outgoing_edges(prepared.source_node_id)
        current = self.graph.data.trajectories[prepared.current_trajectory_id]
        next_version = len(edges[0].versions) + 1
        for edge in edges:
            edge.tool_summary = self._copy_tool_summary(
                prepared.tool_summary_after
            )
            edge.refresh_legacy_items()
            edge.versions.append(
                SummaryVersion(
                    version=next_version,
                    batch_id=batch_id,
                    trajectory_id=current.trajectory_id,
                    operations=[],
                    significant_change=prepared.change_plan.significant_change,
                    contradiction=prepared.change_plan.contradiction,
                    reason=(
                        f"{prepared.fallback_reason}; "
                        if prepared.fallback_reason
                        else ""
                    )
                    + prepared.change_plan.reason,
                    items_after=self._copy_items(edge.items),
                )
            )
            self.graph.add_event(
                batch_id=batch_id,
                episode_id=current.episode_id,
                turn_index=current.turn_index,
                event_type="TOOL_SUMMARY_UPDATED",
                target_id=edge.edge_id,
                detail={
                    "evidence_trajectory_ids": list(
                        prepared.evidence_trajectory_ids
                    ),
                    "trajectory_summary": prepared.trajectory_summary,
                    "merge_update": prepared.merge_update,
                    "verification_update": prepared.verification_update,
                    "changed_items": prepared.changed_items,
                    "significant_change": (
                        prepared.change_plan.significant_change
                    ),
                    "contradiction": prepared.change_plan.contradiction,
                    "reason": prepared.change_plan.reason,
                    "parallel_batch_end": True,
                    "source_node_id": prepared.source_node_id,
                },
            )

        linked = False
        insight_ids = sorted(
            {
                insight_id
                for edge in edges
                for insight_id in edge.supported_insight_ids
            }
        )
        for insight_id in insight_ids:
            insight = self.graph.data.insights.get(insight_id)
            if insight is None:
                continue
            linked = True
            if (
                prepared.change_plan.significant_change
                or prepared.change_plan.contradiction
            ):
                insight.major_change_pending = True
            else:
                insight.small_change_count += 1
            dirty_insights.add(insight_id)
        if not linked:
            unlinked_summary_sources.add(prepared.source_node_id)
        self._synchronize_outgoing_edges(prepared.source_node_id)

    def _all_tool_summaries(
        self,
        target: ToolSummaryEdge,
        *,
        target_summary: ToolSummary,
    ) -> list[dict[str, Any]]:
        return [
            {
                "edge_id": edge.edge_id,
                "tool_summary": asdict(
                    target_summary
                    if edge.edge_id == target.edge_id
                    else edge.tool_summary
                ),
            }
            for edge in sorted(
                self.graph.data.edges.values(),
                key=lambda item: item.edge_id,
            )
        ]

    @staticmethod
    def _changed_items(
        before: ToolSummary,
        after: ToolSummary,
    ) -> dict[str, list[dict[str, Any]]]:
        def changed(
            old: list[dict[str, Any]],
            new: list[dict[str, Any]],
            id_key: str,
        ) -> list[dict[str, Any]]:
            old_by_id = {item["id"]: item for item in old}
            return [
                {id_key: item["id"], **item}
                for item in new
                if old_by_id.get(item["id"]) != item
            ]

        return {
            "insights": changed(
                before.key_insights,
                after.key_insights,
                "insight_id",
            ),
            "rules": changed(before.rules, after.rules, "rule_id"),
            "checklist": changed(
                before.checklist,
                after.checklist,
                "checklist_id",
            ),
        }

    @staticmethod
    def _empty_tool_summary_update(
        edge_id: str,
    ) -> dict[str, Any]:
        return {
            "target_edge_id": edge_id,
            "insight_operations": [],
            "rule_operations": [],
            "checklist_operations": [],
        }

    def _latest_trajectory(self, ids: list[str]) -> TrajectoryRecord | None:
        for trajectory_id in reversed(ids):
            trajectory = self.graph.data.trajectories.get(trajectory_id)
            if trajectory is not None:
                return trajectory
        return None

    def _latest_trajectories(
        self,
        ids: list[str],
        *,
        limit: int,
    ) -> list[TrajectoryRecord]:
        if limit <= 0:
            return []
        output: list[TrajectoryRecord] = []
        seen: set[str] = set()
        for trajectory_id in reversed(ids):
            if trajectory_id in seen:
                continue
            trajectory = self.graph.data.trajectories.get(trajectory_id)
            if trajectory is None:
                continue
            seen.add(trajectory_id)
            output.append(trajectory)
            if len(output) >= limit:
                break
        return output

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

    def _fallback_successes(
        self,
        edge: ToolSummaryEdge,
        *,
        limit: int,
        exclude_source_node_id: str | None = None,
    ) -> list[TrajectoryRecord]:
        if limit <= 0:
            return []
        source = self.graph.data.nodes[edge.source_node_id]
        candidates: list[tuple[float, int, str, str, TrajectoryRecord]] = []
        for candidate_edge in self.graph.data.edges.values():
            if not candidate_edge.success_trajectory_ids:
                continue
            if (
                exclude_source_node_id is not None
                and candidate_edge.source_node_id == exclude_source_node_id
            ):
                continue
            candidate_source = self.graph.data.nodes[candidate_edge.source_node_id]
            similarity = cosine_similarity(source.embedding, candidate_source.embedding)
            if similarity < self.graph.config.tool_summary_injection_threshold:
                continue
            for recency_rank, trajectory_id in enumerate(
                reversed(candidate_edge.success_trajectory_ids)
            ):
                trajectory = self.graph.data.trajectories.get(trajectory_id)
                if trajectory is not None:
                    candidates.append(
                        (
                            similarity,
                            recency_rank,
                            candidate_edge.edge_id,
                            trajectory_id,
                            trajectory,
                        )
                    )
        candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        output: list[TrajectoryRecord] = []
        seen: set[str] = set()
        for _, _, _, trajectory_id, trajectory in candidates:
            if trajectory_id in seen:
                continue
            seen.add(trajectory_id)
            output.append(trajectory)
            if len(output) >= limit:
                break
        return output

    @staticmethod
    def _schedule_insight_refresh(
        requests: dict[str, _InsightRefreshRequest],
        owner_node_id: str,
        *,
        trigger: str,
        reset_change_signal: bool,
    ) -> None:
        previous = requests.get(owner_node_id)
        triggers = set(previous.triggers if previous else ())
        triggers.add(trigger)
        ordered_triggers = tuple(
            item
            for item in ("cluster_change", "tool_summary_change")
            if item in triggers
        )
        requests[owner_node_id] = _InsightRefreshRequest(
            triggers=ordered_triggers,
            reset_change_signal=(
                reset_change_signal
                or (previous.reset_change_signal if previous else False)
            ),
        )

    def _refresh_insights_parallel(
        self,
        requests: dict[str, _InsightRefreshRequest],
        *,
        batch_id: int,
    ) -> None:
        owner_ids = sorted(requests)
        if not owner_ids:
            return

        def prepare(owner_node_id: str) -> _PreparedInsightRefresh | None:
            return self._prepare_insight_refresh(
                owner_node_id=owner_node_id,
                request=requests[owner_node_id],
            )

        worker_count = max(1, min(self.max_workers, len(owner_ids)))
        if worker_count == 1:
            prepared = [prepare(owner_node_id) for owner_node_id in owner_ids]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                prepared = list(executor.map(prepare, owner_ids))
        for result in prepared:
            if result is not None:
                self._apply_insight_refresh(result, batch_id=batch_id)

    def _prepare_insight_refresh(
        self,
        *,
        owner_node_id: str,
        request: _InsightRefreshRequest,
    ) -> _PreparedInsightRefresh | None:
        cluster = self.graph.data.clusters.get(owner_node_id)
        if cluster is None:
            return None
        member_ids = [
            item.node_id
            for item in cluster.members[: self.graph.config.insight_evidence_milestones]
        ]
        edges = []
        for member_id in member_ids:
            edges.extend(self.graph.outgoing_edges(member_id))
        edges = sorted({edge.edge_id: edge for edge in edges}.values(), key=lambda edge: edge.edge_id)
        supported_edges = [
            edge
            for edge in edges
            if (
                edge.tool_summary.key_insights
                or edge.tool_summary.rules
                or edge.tool_summary.checklist
            )
        ]
        if not supported_edges:
            return None

        insight = next(
            (
                item
                for item in self.graph.data.insights.values()
                if item.owner_node_id == owner_node_id
            ),
            None,
        )
        existing_items = (
            [KnowledgeItem(item.item_id, item.content) for item in insight.items]
            if insight is not None
            else []
        )
        success_ids: list[str] = []
        failure_ids: list[str] = []
        for edge in supported_edges:
            success_ids.extend(reversed(edge.success_trajectory_ids))
            failure_ids.extend(reversed(edge.failure_trajectory_ids))
        success_ids = list(dict.fromkeys(success_ids))
        failure_ids = list(dict.fromkeys(failure_ids))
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
            plan = self.generator.plan_insight(
                existing=existing_items,
                evidence=evidence,
            )
        except Exception as exc:
            plan = self.fallback_generator.plan_insight(
                existing=existing_items,
                evidence=evidence,
            )
            plan.reason = f"Fallback after generator error: {type(exc).__name__}: {exc}"
        return _PreparedInsightRefresh(
            owner_node_id=owner_node_id,
            trigger="+".join(request.triggers),
            reset_change_signal=request.reset_change_signal,
            support_edge_ids=tuple(edge.edge_id for edge in supported_edges),
            plan=plan,
        )

    def _apply_insight_refresh(
        self,
        prepared: _PreparedInsightRefresh,
        *,
        batch_id: int,
    ) -> None:
        insight, created = self.graph.ensure_insight(prepared.owner_node_id)
        old_support = set(insight.support_edge_ids)
        new_support = set(prepared.support_edge_ids)
        insight.items = apply_knowledge_operations(
            insight.items,
            prepared.plan.operations,
        )
        insight.support_edge_ids = sorted(new_support)
        insight.versions.append(
            InsightVersion(
                version=len(insight.versions) + 1,
                batch_id=batch_id,
                trigger=prepared.trigger,
                operations=prepared.plan.operations,
                reason=prepared.plan.reason,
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
        if prepared.reset_change_signal:
            insight.small_change_count = 0
            insight.major_change_pending = False
        self.graph.add_event(
            batch_id=batch_id,
            episode_id="",
            turn_index=-1,
            event_type=("INSIGHT_CREATED" if created else "INSIGHT_UPDATED"),
            target_id=insight.insight_id,
            detail={
                "owner_node_id": prepared.owner_node_id,
                "trigger": prepared.trigger,
                "operations": [asdict(item) for item in prepared.plan.operations],
                "support_edge_ids": sorted(new_support),
                "change_signal_reset": prepared.reset_change_signal,
            },
        )
