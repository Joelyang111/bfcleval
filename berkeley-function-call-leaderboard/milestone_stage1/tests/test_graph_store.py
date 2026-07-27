from __future__ import annotations

import unittest

from milestone_stage1.config import ThresholdConfig
from milestone_stage1.edge_memory import EdgeMemoryManager
from milestone_stage1.embedding import Embedder
from milestone_stage1.graph_store import GraphStore
from milestone_stage1.memory_generator import RuleBasedMemoryGenerator
from milestone_stage1.schemas import (
    NO_NEW_MILESTONE,
    SituationSummary,
    SuccessTrajectory,
    TurnObservation,
    TurnTimelineEntry,
)


class KeywordEmbedder(Embedder):
    provider_name = "test"
    model_name = "keyword-v1"

    def embed(self, text: str) -> list[float]:
        if "near-m1" in text or text == "m1-text":
            return [0.05, 0.998, 0.0]
        if "near-m2" in text or text == "m2-text":
            return [0.0, 0.03, 0.999]
        if "beta" in text:
            return [0.0, 0.0, 1.0]
        if "alpha" in text:
            return [1.0, 0.0, 0.0]
        return [1.0, 0.0, 0.0]


def observation() -> TurnObservation:
    return TurnObservation(
        turn_index=0,
        current_query=[{"role": "user", "content": "alpha"}],
        previous_milestones=["m0-text"],
        state_before={},
        state_after={"done": True},
        tool_calls=[["do_work()"]],
        tool_results=[["ok"]],
        available_functions=["do_work"],
    )


class GraphStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.embedder = KeywordEmbedder()
        self.graph = GraphStore.create(
            "case", self.embedder, ThresholdConfig()
        )
        self.graph.add_node("m0", "m0-text")
        self.graph.add_node("m1", "m1-text")
        self.graph.add_node("m2", "m2-text")
        self.graph.add_timeline_entry(
            TurnTimelineEntry(0, "m0", "m1", "advance", [])
        )
        self.graph.add_timeline_entry(
            TurnTimelineEntry(1, "m1", "m2", "advance", [])
        )

    def test_gt_first_filters_before_embedding_and_disambiguates_ties(
        self,
    ) -> None:
        single = self.graph.match_milestone_gt_first(
            "m0", "text unlike every node", ["m1"]
        )
        self.assertEqual(single.matched_node, "m1")
        self.assertEqual(single.selection_basis, "bfcl_gt_state")

        multiple = self.graph.match_milestone_gt_first(
            "m0", "near-m2", ["m1", "m2"]
        )
        self.assertEqual(multiple.matched_node, "m2")
        self.assertEqual(
            multiple.selection_basis,
            "bfcl_gt_state_then_embedding",
        )

        none = self.graph.match_milestone_gt_first(
            "m0", "near-m1", []
        )
        self.assertEqual(none.result, "NO_GT_STATE_MATCH")
        self.assertIsNone(none.matched_node)

        no_new = self.graph.match_milestone_gt_first(
            "m0", NO_NEW_MILESTONE, ["m0", "m1"]
        )
        self.assertEqual(no_new.matched_node, "m0")

    def test_same_situation_updates_and_different_situation_creates_edge(self) -> None:
        manager = EdgeMemoryManager(
            self.graph, RuleBasedMemoryGenerator()
        )
        success_a = SuccessTrajectory(
            trajectory_id="a1",
            episode_index=0,
            turn_index=0,
            source_node="m0",
            target_node="m1",
            observation=observation(),
            milestone_text="m1-text",
            match_score=1.0,
            match_margin=1.0,
            bfcl_validation={"valid": True},
        )
        situation_a = SituationSummary(user_goal="alpha")
        first = manager.record_success(success_a, situation_a)
        self.assertEqual(first.graph_operation, "CREATE_EDGE")

        success_a2 = SuccessTrajectory(
            **{
                **success_a.__dict__,
                "trajectory_id": "a2",
                "episode_index": 1,
            }
        )
        second = manager.record_success(success_a2, situation_a)
        self.assertEqual(second.graph_operation, "UPDATE_EDGE")
        self.assertEqual(len(self.graph.data.edges), 1)

        success_b = SuccessTrajectory(
            **{
                **success_a.__dict__,
                "trajectory_id": "b1",
                "episode_index": 2,
            }
        )
        different = manager.record_success(
            success_b, SituationSummary(user_goal="beta")
        )
        self.assertEqual(
            different.graph_operation, "CREATE_PARALLEL_EDGE"
        )
        self.assertEqual(len(self.graph.data.edges), 2)


if __name__ == "__main__":
    unittest.main()
