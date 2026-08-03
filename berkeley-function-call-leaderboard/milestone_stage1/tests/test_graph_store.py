from __future__ import annotations

import unittest

from milestone_stage1.config import ThresholdConfig
from milestone_stage1.edge_memory import (
    EdgeMemoryManager,
    _latest_success_is_immediately_before,
    apply_tool_summary_update,
    changed_tool_summary_items,
    deduplicate_tool_summary,
)
from milestone_stage1.embedding import Embedder
from milestone_stage1.graph_store import GraphStore
from milestone_stage1.memory_generator import RuleBasedMemoryGenerator
from milestone_stage1.schemas import (
    FailureTrajectory,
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


class SemanticDedupEmbedder(Embedder):
    provider_name = "test"
    model_name = "semantic-dedup-v1"

    def embed(self, text: str) -> list[float]:
        normalized = " ".join(text.lower().split())
        groups = [
            {
                "verify exact account identity.",
                "confirm the correct account identity.",
            },
            {
                "confirm authorization before mutation.",
            },
            {
                "account identity confirmed",
                "correct account was confirmed",
            },
            {
                "authorization confirmed",
            },
            {
                "when changing an account.",
                "before modifying an account.",
            },
            {
                "inspect the account first.",
                "verify the account before changing it.",
            },
            {
                "when authorization is missing.",
                "request authorization.",
            },
        ]
        for index, group in enumerate(groups):
            if normalized in group:
                vector = [0.0] * 9
                vector[index] = 1.0
                return vector
        if normalized.startswith("condition:"):
            vector = [0.0] * 9
            vector[7 if "account" in normalized else 8] = 1.0
            return vector
        return [0.0] * 8 + [1.0]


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

    def test_legacy_situation_summary_is_normalized(self) -> None:
        situation = SituationSummary.from_dict(
            {
                "user_goal": "inspect record",
                "current_stage": "Record Located",
                "current_environment": "workspace",
                "available_evidence": "record id 7",
                "pending_objective": "read record",
                "constraints": "preserve state",
                "notes": "Available functions: lookup, search",
            }
        )

        self.assertEqual(situation.current_stage, "record_located")
        self.assertEqual(
            situation.current_environment,
            ["Available evidence: record id 7", "workspace"],
        )
        self.assertEqual(situation.constraints, ["preserve state"])
        self.assertEqual(situation.available_tools, ["lookup", "search"])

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
        self.assertTrue(first.edge.tool_summary.rules)
        version = first.edge.versions[-1]
        self.assertTrue(version.trajectory_summary["analysis"])
        self.assertEqual(
            version.merge_update["target_edge_id"],
            first.edge.edge_id,
        )
        self.assertIn("local_deduplication", version.merge_update)

        success_a2 = SuccessTrajectory(
            **{
                **success_a.__dict__,
                "trajectory_id": "a2",
                "episode_index": 1,
            }
        )
        second = manager.record_success(
            success_a2,
            situation_a,
            injected_edge_id=first.edge.edge_id,
        )
        self.assertEqual(second.graph_operation, "UPDATE_EDGE")
        self.assertEqual(len(self.graph.data.edges), 1)
        self.assertFalse(
            second.edge.versions[-1].merge_update["rollback"]["applied"]
        )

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

    def test_retrieval_selects_the_most_similar_of_all_outgoing_edges(
        self,
    ) -> None:
        manager = EdgeMemoryManager(
            self.graph, RuleBasedMemoryGenerator()
        )
        base_success = SuccessTrajectory(
            trajectory_id="alpha-edge",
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
        alpha = manager.record_success(
            base_success, SituationSummary(user_goal="alpha")
        ).edge
        beta = manager.record_success(
            SuccessTrajectory(
                **{
                    **base_success.__dict__,
                    "trajectory_id": "beta-edge",
                    "target_node": "m2",
                    "milestone_text": "m2-text",
                }
            ),
            SituationSummary(user_goal="beta"),
        ).edge

        selected_alpha, _ = self.graph.retrieve_edge(
            "m0", SituationSummary(user_goal="alpha")
        )
        selected_beta, _ = self.graph.retrieve_edge(
            "m0", SituationSummary(user_goal="beta")
        )

        self.assertEqual(selected_alpha.edge_id, alpha.edge_id)
        self.assertEqual(selected_beta.edge_id, beta.edge_id)

    def test_summary_update_applies_insight_and_rule_operations(
        self,
    ) -> None:
        existing = ToolSummary(
            key_insights=[
                {
                    "id": 1,
                    "content": "Verify identity before changes.",
                },
                {
                    "id": 2,
                    "content": "Confirm authorization.",
                },
            ],
            rules=[
                {
                    "id": 1,
                    "condition": "When changing an account.",
                    "action": "Inspect the account first.",
                    "reason": "The target identity must be confirmed.",
                }
            ],
            checklist=["identity verified", "obsolete condition"],
        )
        updated = apply_tool_summary_update(
            existing,
            {
                "target_edge_id": "e_m0_m1_0",
                "insight_operations": [
                    {
                        "operation": "REFINE",
                        "insight_id": 1,
                        "content": (
                            "Verify identity and account scope before changes."
                        ),
                    },
                    {
                        "operation": "ADD",
                        "content": (
                            "Avoid committing a transition on unsupported "
                            "assumptions."
                        ),
                    },
                ],
                "rule_operations": [
                    {
                        "operation": "EDIT",
                        "rule_id": 1,
                        "condition": "When changing an account.",
                        "action": (
                            "Inspect the account and confirm its scope first."
                        ),
                        "reason": (
                            "An unverified scope can modify the wrong account."
                        ),
                    },
                    {
                        "operation": "ADD",
                        "condition": "When authorization is not confirmed.",
                        "action": "Avoid mutation; obtain authorization first.",
                        "reason": "Unauthorized changes cannot be committed.",
                    },
                ],
                "checklist_operations": [
                    {
                        "operation": "ADD",
                        "content": "authorization confirmed",
                    },
                    {
                        "operation": "REMOVE",
                        "content": "obsolete condition",
                    },
                ],
            },
        )

        self.assertEqual(len(updated.key_insights), 3)
        self.assertEqual(len(updated.rules), 2)
        self.assertEqual(
            updated.key_insights[0]["content"],
            "Verify identity and account scope before changes.",
        )
        self.assertEqual(
            updated.key_insights[1]["content"],
            "Confirm authorization.",
        )
        self.assertEqual(updated.key_insights[2]["id"], 3)
        self.assertEqual(
            updated.rules[0]["action"],
            "Inspect the account and confirm its scope first.",
        )
        self.assertEqual(updated.rules[1]["id"], 2)
        self.assertEqual(
            updated.checklist,
            [
                {"id": 1, "content": "identity verified"},
                {
                    "id": 3,
                    "content": "authorization confirmed",
                },
            ],
        )
        self.assertTrue(
            all("score" not in item for item in updated.key_insights)
        )
        self.assertTrue(all("score" not in item for item in updated.rules))

    def test_summary_verification_deletes_only_changed_items(self) -> None:
        before = ToolSummary.from_dict(
            {
                "key_insights": [
                    {"id": 1, "content": "Keep this existing insight."}
                ],
                "rules": [
                    {
                        "id": 1,
                        "condition": "When a record exists.",
                        "action": "Read it.",
                        "reason": "It is needed.",
                    }
                ],
                "checklist": [
                    {"id": 1, "content": "existing check"}
                ],
            }
        )
        merged = apply_tool_summary_update(
            before,
            {
                "target_edge_id": "e_verify",
                "insight_operations": [
                    {
                        "operation": "REFINE",
                        "insight_id": 1,
                        "content": "Weak refined insight.",
                    },
                    {"operation": "ADD", "content": "Weak new insight."},
                ],
                "rule_operations": [
                    {
                        "operation": "ADD",
                        "condition": "When a record exists.",
                        "action": "Read its exact fields.",
                        "reason": "The fields determine the next step.",
                    }
                ],
                "checklist_operations": [
                    {"operation": "ADD", "content": "weak new check"}
                ],
            },
        )
        changed = changed_tool_summary_items(before, merged, {})
        self.assertEqual(
            [item["insight_id"] for item in changed["insights"]], [1, 2]
        )
        self.assertEqual(changed["rules"][0]["rule_id"], 2)
        self.assertEqual(changed["checklist"][0]["checklist_id"], 2)

        verified = apply_tool_summary_update(
            merged,
            {
                "target_edge_id": "e_verify",
                "insight_operations": [
                    {"operation": "DELETE", "insight_id": 2}
                ],
                "rule_operations": [
                    {"operation": "DELETE", "rule_id": 2}
                ],
                "checklist_operations": [
                    {"operation": "DELETE", "checklist_id": 2}
                ],
            },
        )

        self.assertEqual(
            [item["id"] for item in verified.key_insights], [1]
        )
        self.assertEqual([item["id"] for item in verified.rules], [1])
        self.assertEqual([item["id"] for item in verified.checklist], [1])

    def test_tool_summary_semantic_deduplication(self) -> None:
        summary = ToolSummary(
            key_insights=[
                {
                    "id": 1,
                    "content": "Verify exact account identity.",
                },
                {
                    "id": 2,
                    "content": "Confirm the correct account identity.",
                },
                {
                    "id": 3,
                    "content": "Confirm authorization before mutation.",
                },
            ],
            rules=[
                {
                    "id": 1,
                    "condition": "When changing an account.",
                    "action": "Inspect the account first.",
                    "reason": "This confirms the intended target.",
                },
                {
                    "id": 2,
                    "condition": "Before modifying an account.",
                    "action": "Verify the account before changing it.",
                    "reason": "This avoids changing the wrong target.",
                },
                {
                    "id": 3,
                    "condition": "When authorization is missing.",
                    "action": "Request authorization.",
                    "reason": "Unauthorized changes must not proceed.",
                },
            ],
            checklist=[
                "account identity confirmed",
                "correct account was confirmed",
                "authorization confirmed",
            ],
        )

        deduplicated, report = deduplicate_tool_summary(
            summary,
            SemanticDedupEmbedder(),
            ThresholdConfig(),
        )

        self.assertEqual(
            [item["id"] for item in deduplicated.key_insights],
            [1, 3],
        )
        self.assertEqual(
            [item["id"] for item in deduplicated.rules],
            [1, 3],
        )
        self.assertEqual(
            [item["id"] for item in deduplicated.checklist],
            [1, 3],
        )
        self.assertEqual(report["removed_count"], 3)
        self.assertEqual(report["insights"][0]["kept_id"], 1)
        self.assertEqual(report["rules"][0]["kept_id"], 1)

    def test_rule_dedup_keeps_smaller_id_without_scores(self) -> None:
        class SameEmbedder(Embedder):
            provider_name = "test"
            model_name = "same-v1"

            def embed(self, text: str) -> list[float]:
                return [1.0, 0.0]

        summary = ToolSummary(
            rules=[
                {
                    "id": 1,
                    "condition": "When archiving a file.",
                    "action": "Archive and rename it.",
                    "reason": "The target requires an archived copy.",
                    "score": 1.5,
                },
                {
                    "id": 2,
                    "condition": (
                        "When project_summary.txt must be archived and "
                        "renamed inside the archive directory."
                    ),
                    "action": (
                        "First call cp(source='project_summary.txt', "
                        "destination='archive'), then cd(folder='archive'), "
                        "and finally call mv(source='project_summary.txt', "
                        "destination='summary_2024.txt')."
                    ),
                    "reason": "The copy must exist in the target directory.",
                    "score": 9.0,
                },
            ]
        )

        deduplicated, report = deduplicate_tool_summary(
            summary,
            SameEmbedder(),
            ThresholdConfig(),
        )

        self.assertEqual([item["id"] for item in deduplicated.rules], [1])
        self.assertNotIn("score", deduplicated.rules[0])
        self.assertEqual(report["rules"][0]["removed_id"], 2)
        self.assertEqual(report["rules"][0]["kept_id"], 1)

    def test_old_confidence_and_score_fields_are_ignored_when_loading(
        self,
    ) -> None:
        summary = ToolSummary.from_dict(
            {
                "key_insights": [
                    {
                        "id": 1,
                        "content": "Verify identity.",
                        "confidence": 0.9,
                        "score": -10,
                    }
                ],
                "rules": [
                    {
                        "id": 1,
                        "condition": "When changing data.",
                        "action": "Verify the target.",
                        "reason": "Identity matters.",
                        "confidence": 0.8,
                        "score": 3.5,
                    }
                ],
                "checklist": [
                    {
                        "content": "identity verified",
                        "confidence": 0.7,
                        "score": 0,
                    }
                ],
            }
        )

        self.assertEqual(
            summary.key_insights,
            [{"id": 1, "content": "Verify identity."}],
        )
        self.assertNotIn("confidence", summary.rules[0])
        self.assertNotIn("score", summary.rules[0])
        self.assertEqual(
            summary.checklist,
            [{"id": 1, "content": "identity verified"}],
        )

    def test_failure_rolls_back_all_changes_from_latest_success(
        self,
    ) -> None:
        class SequencedGenerator(RuleBasedMemoryGenerator):
            def __init__(self) -> None:
                self.markers = iter(("base", "latest_success", "failure"))
                self.target_summaries: list[dict] = []

            def write_trajectory_summary(
                self,
                trajectory,
                trajectory_success,
                failure_reason=None,
                *,
                source_milestone,
                target_milestone,
            ):
                marker = next(self.markers)
                return {
                    "analysis": marker,
                    "insights": [f"{marker} insight"],
                    "rules": [
                        {
                            "condition": f"{marker} condition",
                            "action": f"{marker} action",
                            "reason": f"{marker} reason",
                        }
                    ],
                    "checklist": [f"{marker} checklist"],
                }

            def merge_tool_summary(
                self,
                trajectory_summary,
                all_tool_summaries,
                target_edge_id,
            ):
                target = next(
                    item for item in all_tool_summaries if item["target"]
                )
                self.target_summaries.append(target["tool_summary"])
                rule = trajectory_summary["rules"][0]
                return {
                    "target_edge_id": target_edge_id,
                    "insight_operations": [
                        {
                            "operation": "ADD",
                            "content": trajectory_summary["insights"][0],
                        }
                    ],
                    "rule_operations": [
                        {
                            "operation": "ADD",
                            "condition": rule["condition"],
                            "action": rule["action"],
                            "reason": rule["reason"],
                        }
                    ],
                    "checklist_operations": [
                        {
                            "operation": "ADD",
                            "content": trajectory_summary["checklist"][0],
                        }
                    ],
                }

        thresholds = ThresholdConfig(
            insight_dedup=1.01,
            checklist_dedup=1.01,
            rule_dedup=1.01,
            rule_action_dedup=1.01,
        )
        graph = GraphStore.create("rollback", self.embedder, thresholds)
        graph.add_node("m0", "m0-text")
        graph.add_node("m1", "m1-text")
        generator = SequencedGenerator()
        manager = EdgeMemoryManager(graph, generator)
        situation = SituationSummary(user_goal="alpha")

        base = SuccessTrajectory(
            trajectory_id="base",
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
        first = manager.record_success(base, situation)
        edge_id = first.edge.edge_id
        latest = SuccessTrajectory(
            **{
                **base.__dict__,
                "trajectory_id": "latest_success",
                "episode_index": 1,
            }
        )
        manager.record_success(
            latest,
            situation,
            injected_edge_id=edge_id,
        )
        self.assertTrue(
            _latest_success_is_immediately_before(
                first.edge,
                {"episode_index": 2, "turn_index": 0},
                graph,
            )
        )
        self.assertFalse(
            _latest_success_is_immediately_before(
                first.edge,
                {"episode_index": 3, "turn_index": 0},
                graph,
            )
        )
        failure = FailureTrajectory(
            trajectory_id="following_failure",
            episode_index=2,
            turn_index=0,
            source_node="m0",
            target_node="m1",
            current_query=observation().current_query,
            tool_calls=[["do_work()"]],
            tool_results=[["failed"]],
            raw_responses=[],
            milestone_text=NO_NEW_MILESTONE,
            match_result="SITUATION_EDGE_SELECTED",
            match_scores={edge_id: 1.0},
            bfcl_validation={
                "valid": False,
                "error_message": "turn failed",
            },
        )
        result = manager.record_failure(
            failure,
            situation,
            injected_edge_id=edge_id,
        )

        summary = result.edge.tool_summary
        self.assertEqual(
            [item["content"] for item in summary.key_insights],
            ["base insight", "failure insight"],
        )
        self.assertEqual(
            [item["action"] for item in summary.rules],
            ["base action", "failure action"],
        )
        self.assertEqual(
            [item["content"] for item in summary.checklist],
            ["base checklist", "failure checklist"],
        )
        self.assertNotIn(
            "latest_success",
            str(summary),
        )
        rollback = result.edge.versions[-1].merge_update["rollback"]
        self.assertTrue(rollback["applied"])
        self.assertEqual(
            rollback["reverted_trajectory_id"],
            "latest_success",
        )
        self.assertIn("ROLLBACK", result.summary_operation)
        self.assertNotIn(
            "latest_success",
            str(generator.target_summaries[-1]),
        )


if __name__ == "__main__":
    unittest.main()
