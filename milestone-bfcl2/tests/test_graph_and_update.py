from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from milestone_bfcl2.config import GraphConfig
from milestone_bfcl2.domain import (
    EpisodeExecution,
    MemoryEvidence,
    MemoryInjection,
    MilestoneSummary,
    TurnExecution,
)
from milestone_bfcl2.generator import RuleBasedMemoryGenerator
from milestone_bfcl2.graph import GraphStore
from milestone_bfcl2.retrieval import MemoryRetriever
from milestone_bfcl2.updater import SerialGraphUpdater

from helpers import QueryEmbedder


def summary(query: str, state: str = "state") -> MilestoneSummary:
    return MilestoneSummary(query, "stage", state, "confirmed")


def episode(episode_id: str, worker_id: int, query: str = "alpha") -> EpisodeExecution:
    turn = TurnExecution(
        turn_index=0,
        source_summary=summary(query, "before"),
        destination_summary=summary("gamma", "after"),
        query_messages=[{"role": "user", "content": query}],
        next_query_messages=[{"role": "user", "content": "gamma"}],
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


class GraphUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GraphConfig(
            milestone_match_threshold=0.995,
            cluster_similarity_threshold=0.70,
            cluster_k=5,
        )
        self.graph = GraphStore.create(QueryEmbedder(), self.config)
        self.generator = RuleBasedMemoryGenerator()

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

    def test_serial_merge_creates_edge_trajectory_insight_and_roundtrips(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
