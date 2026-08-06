from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from milestone_bfcl2.config import GraphConfig
from milestone_bfcl2.domain import (
    EpisodeExecution,
    KnowledgeItem,
    MemoryEvidence,
    MemoryInjection,
    MilestoneSummary,
    ToolSummaryEdge,
    TurnExecution,
)
from milestone_bfcl2.generator import RuleBasedMemoryGenerator
from milestone_bfcl2.graph import GraphStore
from milestone_bfcl2.retrieval import MemoryRetriever
from milestone_bfcl2.updater import SerialGraphUpdater
from milestone_bfcl2.utils import cosine_similarity

from helpers import QueryEmbedder, RankedEmbedder


def summary(query: str, state: str = "state") -> MilestoneSummary:
    return MilestoneSummary(query, "stage", state, "confirmed")


def episode(
    episode_id: str,
    worker_id: int,
    query: str = "alpha",
    destination_query: str = "gamma",
) -> EpisodeExecution:
    turn = TurnExecution(
        turn_index=0,
        source_summary=summary(query, "before"),
        destination_summary=summary(destination_query, "after"),
        query_messages=[{"role": "user", "content": query}],
        next_query_messages=[{"role": "user", "content": destination_query}],
        state_before={"done": False},
        state_after={"done": True},
        available_functions=["work"],
        tool_calls=[["work()"]],
        tool_results=[["ok"]],
        raw_responses=[["work()"]],
        success=True,
        bfcl_validation={"valid": True},
        memory_injection=MemoryInjection.empty(),
    )
    return EpisodeExecution(
        episode_id=episode_id,
        batch_id=1,
        worker_id=worker_id,
        case_id=f"case_{worker_id}",
        repetition=0,
        mode="stage2",
        success=True,
        turns=[turn],
    )


def failure_episode(
    episode_id: str,
    worker_id: int,
    query: str = "alpha",
) -> EpisodeExecution:
    turn = TurnExecution(
        turn_index=0,
        source_summary=summary(query, "before"),
        destination_summary=None,
        query_messages=[{"role": "user", "content": query}],
        next_query_messages=[],
        state_before={"done": False},
        state_after={"done": False},
        available_functions=["work"],
        tool_calls=[["bad_work()"]],
        tool_results=[["error"]],
        raw_responses=[["bad_work()"]],
        success=False,
        bfcl_validation={"valid": False, "error_type": "failure"},
        memory_injection=MemoryInjection.empty(),
    )
    return EpisodeExecution(
        episode_id=episode_id,
        batch_id=1,
        worker_id=worker_id,
        case_id=f"case_{worker_id}",
        repetition=0,
        mode="stage2",
        success=False,
        turns=[turn],
    )


class ParallelTrackingGenerator(RuleBasedMemoryGenerator):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_insights = 0
        self.max_active_insights = 0
        self.active_tool_summaries = 0
        self.max_active_tool_summaries = 0

    def write_trajectory_summary(self, **kwargs):
        with self._lock:
            self.active_tool_summaries += 1
            self.max_active_tool_summaries = max(
                self.max_active_tool_summaries,
                self.active_tool_summaries,
            )
        try:
            time.sleep(0.03)
            return super().write_trajectory_summary(**kwargs)
        finally:
            with self._lock:
                self.active_tool_summaries -= 1

    def plan_insight(self, *, existing, evidence):
        with self._lock:
            self.active_insights += 1
            self.max_active_insights = max(
                self.max_active_insights,
                self.active_insights,
            )
        try:
            time.sleep(0.03)
            return super().plan_insight(existing=existing, evidence=evidence)
        finally:
            with self._lock:
                self.active_insights -= 1


class CapturingToolSummaryGenerator(RuleBasedMemoryGenerator):
    def __init__(self) -> None:
        self.writer_calls = []
        self.pipeline_stages = []

    def write_trajectory_summary(self, **kwargs):
        self.pipeline_stages.append("writer")
        self.writer_calls.append(kwargs)
        return super().write_trajectory_summary(**kwargs)

    def merge_tool_summary(self, **kwargs):
        self.pipeline_stages.append("merger")
        return super().merge_tool_summary(**kwargs)

    def verify_tool_summary(self, **kwargs):
        self.pipeline_stages.append("verifier")
        return super().verify_tool_summary(**kwargs)

    def assess_tool_summary_change(self, **kwargs):
        self.pipeline_stages.append("change_assessment")
        return super().assess_tool_summary_change(**kwargs)


class GraphUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GraphConfig(
            milestone_identity_threshold=0.98,
            cluster_similarity_threshold=0.70,
            cluster_k=5,
        )
        self.graph = GraphStore.create(QueryEmbedder(), self.config)
        self.generator = RuleBasedMemoryGenerator()

    def test_identity_match_does_not_merge_merely_similar_milestones(self) -> None:
        alpha = self.graph.resolve(summary("alpha"), create=True, batch_id=1)
        beta = self.graph.resolve(summary("beta"), create=True, batch_id=1)
        alpha_again = self.graph.resolve(summary("alpha"), create=True, batch_id=1)

        self.assertTrue(alpha.created)
        self.assertTrue(beta.created)
        self.assertNotEqual(alpha.node_id, beta.node_id)
        self.assertEqual(alpha_again.node_id, alpha.node_id)
        self.assertFalse(alpha_again.created)

        self.graph.recompute_clusters(1, max_workers=2)
        alpha_members = {
            item.node_id for item in self.graph.data.clusters[alpha.node_id].members
        }
        self.assertIn(beta.node_id, alpha_members)

    def test_legacy_tool_summary_migrates_with_targetless_destination(self) -> None:
        edge = ToolSummaryEdge.from_dict(
            {
                "edge_id": "e0",
                "source_node_id": "m0",
                "destination_node_id": None,
                "items": [
                    {
                        "item_id": "k1",
                        "content": "Verify the resulting state.",
                    }
                ],
            }
        )

        self.assertIsNone(edge.destination_node_id)
        self.assertEqual(
            edge.tool_summary.key_insights[0]["content"],
            "Verify the resulting state.",
        )
        self.assertIn('"key_insights"', edge.text())

    def test_cluster_is_capped_at_five_including_owner(self) -> None:
        for index, query in enumerate(
            ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        ):
            self.graph.resolve(
                summary(query),
                create=True,
                batch_id=1,
                event_id=f"x{index}",
            )
        self.graph.recompute_clusters(1)
        self.assertEqual(len(self.graph.data.nodes), 6)
        self.assertTrue(
            all(len(cluster.members) <= 5 for cluster in self.graph.data.clusters.values())
        )
        self.assertTrue(
            all(
                owner_id in {member.node_id for member in cluster.members}
                for owner_id, cluster in self.graph.data.clusters.items()
            )
        )

    def test_batch_finalize_creates_edge_trajectory_insight_and_roundtrips(self) -> None:
        updater = SerialGraphUpdater(self.graph, self.generator)
        record = updater.apply_batch(
            [episode("later", 9), episode("earlier", 1)], batch_id=1
        )
        self.assertEqual(record.serial_merge_order, ["earlier", "later"])
        self.assertEqual(len(self.graph.data.edges), 1)
        edge = next(iter(self.graph.data.edges.values()))
        self.assertEqual(len(edge.success_trajectory_ids), 2)
        self.assertTrue(edge.items)
        self.assertTrue(self.graph.data.insights)
        insight = next(iter(self.graph.data.insights.values()))
        self.assertIn(edge.edge_id, insight.support_edge_ids)
        self.assertIn(insight.insight_id, edge.supported_insight_ids)
        self.assertEqual(self.graph.integrity_errors(), [])

        source = next(
            node for node in self.graph.data.nodes.values() if "alpha" in node.summary.user_query
        )
        injection = MemoryRetriever(self.graph).retrieve(source.summary)
        self.assertEqual(injection.matched_node_id, source.node_id)
        self.assertTrue(any(item.granularity == "tool_summary" for item in injection.evidence))
        self.assertTrue(any(item.granularity == "raw_trajectory" for item in injection.evidence))
        tool_summary_evidence = next(
            item
            for item in injection.evidence
            if item.granularity == "tool_summary"
        )
        self.assertIn('"key_insights"', tool_summary_evidence.content)
        self.assertIn('"rules"', tool_summary_evidence.content)
        self.assertIn('"checklist"', tool_summary_evidence.content)
        self.assertIn("structured JSON", injection.prompt_text)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "graph.json"
            self.graph.save(path)
            loaded = GraphStore.load(path, self.graph.embedder, self.config)
            self.assertEqual(loaded.data.to_dict(), self.graph.data.to_dict())

    def test_failure_memory_retains_only_latest_two_without_reusing_ids(self) -> None:
        updater = SerialGraphUpdater(self.graph, self.generator)
        updater.apply_batch([episode("success", 0)], batch_id=1)
        edge = next(iter(self.graph.data.edges.values()))
        failures = []
        for index in range(4):
            turn = TurnExecution(
                turn_index=0,
                source_summary=summary("alpha", "before"),
                destination_summary=None,
                query_messages=[{"role": "user", "content": "alpha"}],
                next_query_messages=[],
                state_before={"done": False},
                state_after={"done": False},
                available_functions=["work"],
                tool_calls=[["bad_work()"]],
                tool_results=[["error"]],
                raw_responses=[["bad_work()"]],
                success=False,
                bfcl_validation={"valid": False, "error_type": f"failure-{index}"},
                memory_injection=MemoryInjection(
                    matched_node_id=edge.source_node_id,
                    match_similarity=1.0,
                    evidence=[
                        MemoryEvidence(
                            evidence_type="direct_tool_summary",
                            source_id=edge.edge_id,
                            source_node_id=edge.source_node_id,
                            similarity=1.0,
                            confidence=1.0,
                            granularity="tool_summary",
                            content=edge.text(),
                        )
                    ],
                ),
            )
            failures.append(
                EpisodeExecution(
                    episode_id=f"failure-{index}",
                    batch_id=2,
                    worker_id=index,
                    case_id=f"case_{index}",
                    repetition=1,
                    mode="stage2",
                    success=False,
                    turns=[turn],
                )
            )
        updater.apply_batch(failures, batch_id=2)
        self.assertEqual(len(edge.failure_trajectory_ids), 2)
        retained_failures = [
            item for item in self.graph.data.trajectories.values() if not item.success
        ]
        self.assertEqual(len(retained_failures), 2)
        old_ids = set(self.graph.data.trajectories)
        historical_ids = {
            event.target_id
            for event in self.graph.data.events
            if event.target_id.startswith("t")
        }
        updater.apply_batch([episode("new-success", 10)], batch_id=3)
        new_ids = set(self.graph.data.trajectories) - old_ids
        self.assertTrue(new_ids)
        self.assertTrue(all(item not in historical_ids for item in new_ids))

    def test_first_failure_creates_targetless_edge_then_success_sets_destination(self) -> None:
        updater = SerialGraphUpdater(self.graph, self.generator, max_workers=2)
        updater.apply_batch([failure_episode("failed-first", 0)], batch_id=1)

        self.assertEqual(len(self.graph.data.edges), 1)
        edge = next(iter(self.graph.data.edges.values()))
        edge_id = edge.edge_id
        self.assertIsNone(edge.destination_node_id)
        self.assertEqual(len(edge.failure_trajectory_ids), 1)
        self.assertTrue(edge.items)
        self.assertTrue(edge.supported_insight_ids)

        updater.apply_batch([episode("succeeded-later", 1)], batch_id=2)
        self.assertEqual(len(self.graph.data.edges), 1)
        edge = self.graph.data.edges[edge_id]
        self.assertIsNotNone(edge.destination_node_id)
        self.assertEqual(len(edge.failure_trajectory_ids), 1)
        self.assertEqual(len(edge.success_trajectory_ids), 1)
        self.assertTrue(
            any(
                event.event_type == "TOOL_SUMMARY_EDGE_DESTINATION_SET"
                and event.target_id == edge_id
                for event in self.graph.data.events
            )
        )
        self.assertEqual(self.graph.integrity_errors(), [])

    def test_online_base_updates_precede_summary_and_multi_edges_stay_identical(self) -> None:
        updater = SerialGraphUpdater(self.graph, self.generator, max_workers=5)
        succeeded = episode("online-success", 0)
        failed = failure_episode("online-failure", 1)

        updater.record_episode(succeeded, batch_id=1)
        edge = next(iter(self.graph.data.edges.values()))
        self.assertEqual(len(edge.success_trajectory_ids), 1)
        self.assertEqual(edge.items, [])

        updater.record_episode(failed, batch_id=1)
        self.assertEqual(len(self.graph.data.edges), 1)
        self.assertEqual(len(edge.failure_trajectory_ids), 1)
        self.assertIsNotNone(edge.destination_node_id)
        self.assertEqual(edge.items, [])

        updater.finalize_batch([succeeded, failed], batch_id=1)
        self.assertTrue(edge.items)
        first_summary = [item.content for item in edge.items]

        second_destination = episode(
            "second-destination",
            2,
            destination_query="delta",
        )
        updater.record_episode(second_destination, batch_id=2)
        outgoing = self.graph.outgoing_edges(edge.source_node_id)
        self.assertEqual(len(outgoing), 2)
        self.assertEqual(
            outgoing[0].success_trajectory_ids,
            outgoing[1].success_trajectory_ids,
        )
        self.assertEqual(
            [item.content for item in outgoing[0].items],
            first_summary,
        )
        self.assertEqual(
            [item.content for item in outgoing[0].items],
            [item.content for item in outgoing[1].items],
        )

        updater.finalize_batch([second_destination], batch_id=2)
        outgoing = self.graph.outgoing_edges(edge.source_node_id)
        self.assertEqual(
            outgoing[0].failure_trajectory_ids,
            outgoing[1].failure_trajectory_ids,
        )
        self.assertEqual(
            outgoing[0].success_trajectory_ids,
            outgoing[1].success_trajectory_ids,
        )
        self.assertEqual(outgoing[0].items, outgoing[1].items)
        self.assertEqual(outgoing[0].versions, outgoing[1].versions)
        self.assertEqual(
            outgoing[0].supported_insight_ids,
            outgoing[1].supported_insight_ids,
        )

        later_failure = failure_episode("failure-with-two-edges", 3)
        updater.record_episode(later_failure, batch_id=3)
        outgoing = self.graph.outgoing_edges(edge.source_node_id)
        self.assertEqual(
            outgoing[0].failure_trajectory_ids,
            outgoing[1].failure_trajectory_ids,
        )
        self.assertEqual(len(outgoing[0].failure_trajectory_ids), 2)
        updater.finalize_batch([later_failure], batch_id=3)
        outgoing = self.graph.outgoing_edges(edge.source_node_id)
        self.assertEqual(outgoing[0].items, outgoing[1].items)
        self.assertEqual(self.graph.integrity_errors(), [])

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "multi-edge-graph.json"
            self.graph.save(path)
            loaded = GraphStore.load(path, self.graph.embedder, self.config)
            self.assertEqual(loaded.data.to_dict(), self.graph.data.to_dict())

    def test_cluster_and_insight_work_use_configured_parallelism(self) -> None:
        for query in ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]:
            self.graph.resolve(summary(query), create=True, batch_id=1)

        lock = threading.Lock()
        active = 0
        max_active = 0

        def tracked_similarity(left, right):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.005)
                return cosine_similarity(left, right)
            finally:
                with lock:
                    active -= 1

        with patch(
            "milestone_bfcl2.graph.cosine_similarity",
            side_effect=tracked_similarity,
        ):
            self.graph.recompute_clusters(1, max_workers=5)
        self.assertGreater(max_active, 1)

        parallel_graph = GraphStore.create(
            QueryEmbedder(),
            GraphConfig(
                milestone_identity_threshold=0.98,
                cluster_similarity_threshold=0.0,
                cluster_k=5,
            ),
        )
        generator = ParallelTrackingGenerator()
        updater = SerialGraphUpdater(parallel_graph, generator, max_workers=5)
        updater.apply_batch(
            [
                episode(f"parallel-{index}", index, query)
                for index, query in enumerate(
                    ["alpha", "beta", "delta", "epsilon", "zeta"]
                )
            ],
            batch_id=1,
        )
        self.assertGreater(generator.max_active_tool_summaries, 1)
        self.assertGreater(generator.max_active_insights, 1)
        self.assertGreaterEqual(len(parallel_graph.data.insights), 5)
        self.assertEqual(parallel_graph.integrity_errors(), [])

    def test_similar_success_search_skips_empty_nodes_until_two_or_threshold(self) -> None:
        config = GraphConfig(
            milestone_identity_threshold=0.9999,
            cluster_similarity_threshold=0.70,
            tool_summary_injection_threshold=0.97,
            trajectory_injection_threshold=0.90,
            similar_memory_k=2,
        )
        graph = GraphStore.create(RankedEmbedder(), config)
        updater = SerialGraphUpdater(graph, self.generator, max_workers=5)
        sources = [
            failure_episode("empty-one", 0, "rank_empty_one"),
            failure_episode("empty-two", 1, "rank_empty_two"),
            episode(
                "success-one",
                2,
                "rank_success_one",
                "rank_destination",
            ),
            episode(
                "success-two",
                3,
                "rank_success_two",
                "rank_destination",
            ),
            episode(
                "below-threshold",
                4,
                "rank_below",
                "rank_destination",
            ),
        ]
        updater.apply_batch(sources, batch_id=1)

        injection = MemoryRetriever(graph).retrieve(summary("rank_target"))
        trajectories = [
            item
            for item in injection.evidence
            if item.evidence_type == "similar_success_trajectory"
        ]
        self.assertEqual(len(trajectories), 2)
        source_queries = {
            graph.data.nodes[item.source_node_id].summary.user_query
            for item in trajectories
        }
        self.assertEqual(
            source_queries,
            {"rank_success_one", "rank_success_two"},
        )
        self.assertEqual(
            len({item.trajectory_id for item in trajectories}),
            2,
        )
        self.assertTrue(
            all(item.similarity >= config.trajectory_injection_threshold for item in trajectories)
        )

    def test_similar_tool_summary_uses_its_stricter_threshold(self) -> None:
        config = GraphConfig(
            milestone_identity_threshold=0.9999,
            cluster_similarity_threshold=0.72,
            tool_summary_injection_threshold=0.85,
            trajectory_injection_threshold=0.90,
        )
        graph = GraphStore.create(RankedEmbedder(), config)
        source = episode(
            "low-summary",
            0,
            "rank_low_summary",
            "rank_destination",
        )
        SerialGraphUpdater(graph, self.generator).apply_batch([source], batch_id=1)

        injection = MemoryRetriever(graph).retrieve(summary("rank_target"))
        self.assertFalse(
            any(
                item.evidence_type == "similar_tool_summary"
                for item in injection.evidence
            )
        )

    def test_tool_summary_uses_only_current_success(self) -> None:
        generator = CapturingToolSummaryGenerator()
        updater = SerialGraphUpdater(self.graph, generator)
        updater.record_episode(episode("success-a", 0, "alpha", "gamma"), batch_id=1)
        updater.record_episode(episode("success-b", 1, "alpha", "gamma"), batch_id=1)

        source = next(
            node for node in self.graph.data.nodes.values() if node.summary.user_query == "alpha"
        )
        edge = self.graph.outgoing_edges(source.node_id)[0]
        current = updater._latest_trajectory(edge.success_trajectory_ids)
        updater._prepare_tool_summary(edge, current)

        self.assertEqual(len(generator.writer_calls), 1)
        self.assertTrue(generator.writer_calls[0]["trajectory_success"])
        self.assertEqual(
            generator.writer_calls[0]["trajectory"]["episode_id"],
            "success-b",
        )
        self.assertEqual(generator.writer_calls[0]["reference_trajectories"], [])
        self.assertEqual(
            generator.pipeline_stages,
            ["writer", "merger", "verifier", "change_assessment"],
        )

    def test_failed_tool_summary_compares_two_similar_successes(self) -> None:
        config = GraphConfig(
            milestone_identity_threshold=0.9999,
            cluster_similarity_threshold=0.70,
            tool_summary_injection_threshold=0.85,
        )
        graph = GraphStore.create(RankedEmbedder(), config)
        generator = CapturingToolSummaryGenerator()
        updater = SerialGraphUpdater(graph, generator)
        updater.record_episode(
            failure_episode("target-failure", 0, "rank_target"),
            batch_id=1,
        )
        updater.record_episode(
            episode("similar-success-one", 1, "rank_success_one", "rank_destination"),
            batch_id=1,
        )
        updater.record_episode(
            episode("similar-success-two", 2, "rank_success_two", "rank_destination"),
            batch_id=1,
        )
        updater.record_episode(
            episode("below-summary-threshold", 3, "rank_below", "rank_destination"),
            batch_id=1,
        )

        source = next(
            node for node in graph.data.nodes.values() if node.summary.user_query == "rank_target"
        )
        edge = graph.outgoing_edges(source.node_id)[0]
        current = updater._latest_trajectory(edge.failure_trajectory_ids)
        updater._prepare_tool_summary(edge, current)

        self.assertEqual(len(generator.writer_calls), 1)
        failure_call = generator.writer_calls[0]
        self.assertFalse(failure_call["trajectory_success"])
        self.assertEqual(
            len(failure_call["reference_trajectories"]),
            2,
        )
        fallback_queries = {
            reference["trajectory"]["query_messages"][0]["content"]
            for reference in failure_call["reference_trajectories"]
        }
        self.assertEqual(
            fallback_queries,
            {"rank_success_one", "rank_success_two"},
        )
        self.assertEqual(
            generator.pipeline_stages,
            [
                "writer",
                "merger",
                "verifier",
                "change_assessment",
            ],
        )

    def test_failed_tool_summary_prefers_latest_similar_successes(self) -> None:
        config = GraphConfig(
            milestone_identity_threshold=0.9999,
            cluster_similarity_threshold=0.70,
            tool_summary_injection_threshold=0.85,
        )
        graph = GraphStore.create(RankedEmbedder(), config)
        updater = SerialGraphUpdater(graph, self.generator)
        for index in range(12):
            updater.record_episode(
                episode(
                    f"similar-success-{index}",
                    index,
                    "rank_success_one",
                    "rank_destination",
                ),
                batch_id=1,
            )
        updater.record_episode(
            failure_episode("target-failure", 12, "rank_target"),
            batch_id=1,
        )

        source = next(
            node
            for node in graph.data.nodes.values()
            if node.summary.user_query == "rank_target"
        )
        edge = graph.outgoing_edges(source.node_id)[0]
        references = updater._fallback_successes(
            edge,
            limit=2,
            exclude_source_node_id=edge.source_node_id,
        )

        self.assertEqual(
            [item.episode_id for item in references],
            ["similar-success-11", "similar-success-10"],
        )

    def test_insight_lookup_uses_reverse_cluster_membership_and_deduplicates(self) -> None:
        config = GraphConfig(
            milestone_identity_threshold=0.9999,
            cluster_similarity_threshold=0.85,
            insight_search_k=2,
        )
        graph = GraphStore.create(RankedEmbedder(), config)
        owner = graph.resolve(summary("insight_owner"), create=True, batch_id=1)
        member_one = graph.resolve(
            summary("insight_member_one"),
            create=True,
            batch_id=1,
        )
        member_two = graph.resolve(
            summary("insight_member_two"),
            create=True,
            batch_id=1,
        )
        graph.recompute_clusters(1, max_workers=3)
        insight, _ = graph.ensure_insight(owner.node_id)
        insight.items = [KnowledgeItem("k1", "Use the owner cluster rule.")]

        owner_members = {
            item.node_id for item in graph.data.clusters[owner.node_id].members
        }
        self.assertIn(member_one.node_id, owner_members)
        self.assertIn(member_two.node_id, owner_members)

        injection = MemoryRetriever(graph).retrieve(summary("insight_target"))
        insights = [
            item for item in injection.evidence if item.evidence_type == "insight"
        ]
        self.assertEqual(len(insights), 1)
        self.assertEqual(insights[0].source_id, insight.insight_id)
        self.assertIn(
            insights[0].source_node_id,
            {member_one.node_id, member_two.node_id},
        )

if __name__ == "__main__":
    unittest.main()
