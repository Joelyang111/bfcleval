from __future__ import annotations

import unittest

from milestone_stage1.config import ThresholdConfig
from milestone_stage1.edge_memory import (
    EdgeMemoryManager,
    apply_tool_summary_update,
)
from milestone_stage1.embedding import Embedder
from milestone_stage1.graph_store import GraphStore
from milestone_stage1.memory_generator import RuleBasedMemoryGenerator
from milestone_stage1.schemas import (
    NO_NEW_MILESTONE,
    SituationSummary,
    SuccessTrajectory,
    ToolSummary,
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

    def test_embedding_ranks_all_nodes_before_state_validation(
        self,
    ) -> None:
        near_m2 = self.graph.rank_milestones_by_embedding(
            "m0", "near-m2"
        )
        self.assertEqual(near_m2.matched_node, "m2")
        self.assertEqual(near_m2.result, "EMBEDDING_NEAREST")
        self.assertEqual(near_m2.selection_basis, "embedding")
        self.assertGreater(
            near_m2.scores["m2"],
            near_m2.scores["m1"],
        )

        no_new = self.graph.rank_milestones_by_embedding(
            "m0", NO_NEW_MILESTONE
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

    def test_summary_update_preserves_insights_and_applies_add_edit(self) -> None:
        existing = ToolSummary(
            key_insights=[
                {"id": 1, "content": "Verify identity before changes."},
                {"id": 2, "content": "Confirm authorization."},
            ],
            checklist=["identity verified"],
        )
        updated = apply_tool_summary_update(
            existing,
            {
                "operations": [
                    {
                        "operation": "EDIT",
                        "insight_id": 1,
                        "content": "Verify identity and account scope before changes.",
                    },
                    {
                        "operation": "ADD",
                        "content": "Avoid committing a transition on unsupported assumptions.",
                    },
                ],
                "checklist": ["identity verified", "authorization confirmed"],
            },
        )
        self.assertEqual(len(updated.key_insights), 3)
        self.assertEqual(
            updated.key_insights[0]["content"],
            "Verify identity and account scope before changes.",
        )
        self.assertEqual(updated.key_insights[1]["content"], "Confirm authorization.")
        self.assertEqual(updated.key_insights[2]["id"], 3)
        self.assertEqual(
            updated.checklist, ["identity verified", "authorization confirmed"]
        )


if __name__ == "__main__":
    unittest.main()
