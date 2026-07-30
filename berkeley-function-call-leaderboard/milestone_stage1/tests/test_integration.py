from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from milestone_stage1.agents import (
    AgentPolicy,
    AgentTurnOutput,
    ScriptedAgent,
)
from milestone_stage1.bfcl_adapter import BFCLSession, load_case
from milestone_stage1.config import ExperimentConfig
from milestone_stage1.embedding import HashingEmbedder
from milestone_stage1.episode_runner import EpisodeRunner
from milestone_stage1.graph_store import GraphStore
from milestone_stage1.gt_builder import GroundTruthGraphBuilder
from milestone_stage1.memory_generator import RuleBasedMemoryGenerator
from milestone_stage1.utils import redact


class FailOnceThenGroundTruthAgent(AgentPolicy):
    def __init__(self, case) -> None:
        self.case = case
        self.seen_attempts: dict[int, int] = {}
        self.memory_texts: list[str | None] = []

    def run_turn(
        self,
        prepared,
        memory_text,
        executor,
        *,
        max_query_steps=None,
        continuation=False,
    ) -> AgentTurnOutput:
        self.memory_texts.append(memory_text)
        attempt = self.seen_attempts.get(prepared.turn_index, 0)
        self.seen_attempts[prepared.turn_index] = attempt + 1
        if prepared.turn_index == 0 and attempt == 0:
            return AgentTurnOutput(raw_responses=[[]], query_steps=1)
        calls = list(
            self.case.answer["ground_truth"][prepared.turn_index]
        )
        if not calls:
            return AgentTurnOutput(raw_responses=[[]], query_steps=1)
        outputs = executor(calls)
        return AgentTurnOutput(
            call_steps=[calls],
            result_steps=[outputs],
            raw_responses=[calls, []],
            query_steps=2,
        )


class CapturingRuleBasedMemoryGenerator(RuleBasedMemoryGenerator):
    def __init__(self) -> None:
        self.failure_references: list[dict | None] = []
        self.merge_contexts: list[list[dict]] = []

    def write_trajectory_summary(
        self,
        trajectory,
        trajectory_success,
        failure_reason=None,
        reference_successful_trajectory=None,
        *,
        source_milestone,
        target_milestone,
    ):
        if not trajectory_success:
            self.failure_references.append(reference_successful_trajectory)
        return super().write_trajectory_summary(
            trajectory,
            trajectory_success,
            failure_reason,
            reference_successful_trajectory,
            source_milestone=source_milestone,
            target_milestone=target_milestone,
        )

    def merge_tool_summary(
        self,
        trajectory_summary,
        all_tool_summaries,
        target_edge_id,
    ):
        self.merge_contexts.append(all_tool_summaries)
        return super().merge_tool_summary(
            trajectory_summary,
            all_tool_summaries,
            target_edge_id,
        )


class BFCLIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = load_case(
            "multi_turn_base:multi_turn_base_0"
        )

    def build_graph(self) -> tuple[GraphStore, ExperimentConfig]:
        config = ExperimentConfig(
            case_id="multi_turn_base:multi_turn_base_0",
            episodes=2,
            mode="full",
        )
        embedder = HashingEmbedder(config.embedding.dimensions)
        graph = GraphStore.create(
            self.case.case_id, embedder, config.thresholds
        )
        GroundTruthGraphBuilder(
            self.case, graph, RuleBasedMemoryGenerator()
        ).build()
        return graph, config

    def test_gt_build_and_repeated_episode_updates(self) -> None:
        graph, config = self.build_graph()
        self.assertEqual(len(graph.data.timeline), 4)
        self.assertEqual(len(graph.data.nodes), 5)
        initial_edges = len(graph.data.edges)
        self.assertEqual(initial_edges, 0)
        runner = EpisodeRunner(
            self.case, graph, RuleBasedMemoryGenerator(), config
        )
        episodes = runner.run_many(2)
        self.assertTrue(all(item.success for item in episodes))
        self.assertEqual(len(graph.data.nodes), 5)
        self.assertEqual(len(graph.data.edges), len(graph.data.timeline))
        self.assertGreater(
            sum(len(edge.versions) for edge in graph.data.edges.values()),
            len(graph.data.edges),
        )
        self.assertTrue(episodes[0].turns[0].memory_retrieval["enabled"])
        self.assertEqual(
            episodes[0].turns[0].memory_update["status"],
            "updated",
        )
        self.assertFalse(
            graph.data.failed_trajectories
        )
        self.assertTrue(
            all(
                turn.match.selection_basis == "situation_edge_retrieval"
                for episode in episodes
                for turn in episode.turns
            )
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            graph_path = Path(temp_dir) / "graph.json"
            graph.save(graph_path)
            loaded = GraphStore.load(
                graph_path, graph.embedder, config.thresholds
            )
            self.assertEqual(len(loaded.data.edges), len(graph.data.edges))

    def test_failed_turn_updates_the_selected_edge(self) -> None:
        graph, config = self.build_graph()
        generator = CapturingRuleBasedMemoryGenerator()
        EpisodeRunner(
            self.case, graph, generator, config
        ).run_episode(0)
        selected_edge = next(
            edge
            for edge in graph.data.edges.values()
            if edge.source == "m0"
        )
        selected_edge.target = "m2"
        runner = EpisodeRunner(
            self.case,
            graph,
            generator,
            config,
            agent_factory=lambda _: ScriptedAgent({}),
        )
        episode = runner.run_episode(1)
        self.assertFalse(episode.success)
        self.assertEqual(episode.first_failure_turn, 0)
        self.assertEqual(len(graph.data.failed_trajectories), 1)
        failure = graph.data.failed_trajectories[
            "failure_1_0_attempt_0"
        ]
        self.assertEqual(failure.source_node, "m0")
        self.assertEqual(failure.target_node, "m2")
        edge = graph.data.edges[episode.turns[0].edge_id]
        self.assertIn(
            failure.trajectory_id,
            edge.failure_trajectory_ids,
        )
        self.assertEqual(episode.turns[0].attempt_count, 1)
        self.assertFalse(episode.turns[0].step_limit_reached)
        self.assertEqual(
            episode.turns[0].memory_update["status"],
            "updated",
        )
        self.assertEqual(
            episode.turns[0].memory_update["trajectory_outcome"],
            "failure",
        )
        reference = generator.failure_references[0]
        self.assertEqual(reference["trajectory_id"], "gt_turn_0")
        self.assertEqual(
            episode.turns[0].memory_update["reference_trajectory_id"],
            "gt_turn_0",
        )
        self.assertEqual(
            sum(
                int(item["target"])
                for item in generator.merge_contexts[-1]
            ),
            1,
        )
        self.assertTrue(
            all(
                "tool_summary" in item
                for item in generator.merge_contexts[-1]
            )
        )
        self.assertIn(
            "trajectory_summary",
            episode.turns[0].memory_update,
        )
        self.assertIn("merge_update", episode.turns[0].memory_update)
        with tempfile.TemporaryDirectory() as temp_dir:
            graph_path = Path(temp_dir) / "graph.json"
            graph.save(graph_path)
            loaded = GraphStore.load(
                graph_path, graph.embedder, config.thresholds
            )
            self.assertEqual(
                loaded.data.failed_trajectories[
                    failure.trajectory_id
                ].target_node,
                "m2",
            )
            self.assertIn(
                failure.trajectory_id,
                loaded.data.edges[edge.edge_id].failure_trajectory_ids,
            )
        self.assertIn(
            "failure_1_0_attempt_0",
            episode.turns[0].memory_update[
                "failure_trajectory_ids"
            ],
        )
        self.assertEqual(reference["turn_index"], 0)
        self.assertEqual(
            reference["tool_calls"],
            [self.case.answer["ground_truth"][0]],
        )

    def test_failed_attempt_updates_edge_and_same_turn_can_recover(
        self,
    ) -> None:
        graph, config = self.build_graph()
        config.terminate_on_first_failure = False
        agent = FailOnceThenGroundTruthAgent(self.case)
        runner = EpisodeRunner(
            self.case,
            graph,
            RuleBasedMemoryGenerator(),
            config,
            agent_factory=lambda _: agent,
        )
        episode = runner.run_episode(0)

        self.assertTrue(episode.success)
        self.assertIsNone(episode.first_failure_turn)
        self.assertEqual(episode.turns[0].attempt_count, 2)
        self.assertEqual(len(graph.data.failed_trajectories), 1)
        self.assertIn(
            "Do not advance on unsupported assumptions",
            agent.memory_texts[1] or "",
        )
        self.assertIn(
            "failure_0_0_attempt_0",
            episode.turns[0].memory_retrieval[
                "failure_trajectory_ids"
            ],
        )

    def test_sensitive_state_is_redacted(self) -> None:
        value = redact(
            {"username": "u", "password": "p", "nested": {"token": "t"}}
        )
        self.assertEqual(value["password"], "[REDACTED]")
        self.assertEqual(value["nested"]["token"], "[REDACTED]")

    def test_missing_function_case_builds_and_executes_self_loop(self) -> None:
        case = load_case(
            "multi_turn_miss_func:multi_turn_miss_func_0"
        )
        config = ExperimentConfig(
            case_id="multi_turn_miss_func:multi_turn_miss_func_0",
            episodes=1,
            mode="full",
        )
        graph = GraphStore.create(
            case.case_id,
            HashingEmbedder(config.embedding.dimensions),
            config.thresholds,
        )
        GroundTruthGraphBuilder(
            case, graph, RuleBasedMemoryGenerator()
        ).build()
        self.assertTrue(
            any(
                item.transition_type == "self_loop"
                for item in graph.data.timeline
            )
        )
        result = EpisodeRunner(
            case, graph, RuleBasedMemoryGenerator(), config
        ).run_episode(0)
        self.assertTrue(result.success)

    def test_successful_turn_follows_the_situation_selected_edge(self) -> None:
        graph, config = self.build_graph()
        EpisodeRunner(
            self.case, graph, RuleBasedMemoryGenerator(), config
        ).run_episode(0)
        config.mode = "baseline"
        graph.thresholds.situation_retrieval = -1.0
        first_edge = next(
            edge
            for edge in graph.data.edges.values()
            if edge.source == "m0"
        )
        first_edge.target = "m2"

        def milestone_ranking_must_not_run(*_args, **_kwargs):
            raise AssertionError(
                "Online milestone ranking must not control navigation."
            )

        graph.rank_milestones_by_embedding = milestone_ranking_must_not_run
        with patch.object(
            BFCLSession,
            "gt_node_state_matches",
            side_effect=AssertionError(
                "BFCL must validate the active turn, not a milestone node."
            ),
        ):
            episode = EpisodeRunner(
                self.case,
                graph,
                RuleBasedMemoryGenerator(),
                config,
            ).run_episode(0)

        self.assertTrue(episode.turns[0].success)
        self.assertEqual(episode.turns[0].expected_target, "m1")
        self.assertEqual(episode.turns[0].matched_target, "m2")
        self.assertEqual(
            episode.turns[0].match.selection_basis,
            "situation_edge_retrieval",
        )
        self.assertEqual(episode.first_failure_turn, 1)


if __name__ == "__main__":
    unittest.main()
