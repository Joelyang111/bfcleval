from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from milestone_stage1.agents import (
    AgentPolicy,
    AgentTurnOutput,
    ScriptedAgent,
)
from milestone_stage1.bfcl_adapter import load_case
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


class CapturingMemoryGenerator(RuleBasedMemoryGenerator):
    def __init__(self) -> None:
        self.failure_ground_truth: list[dict] = []

    def update_tool_summary(self, *args, **kwargs):
        if len(args) >= 3 and not args[2]:
            reference = kwargs.get("ground_truth_trajectory")
            if reference is not None:
                self.failure_ground_truth.append(reference)
        return super().update_tool_summary(*args, **kwargs)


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
        initial_versions = sum(
            len(edge.versions) for edge in graph.data.edges.values()
        )
        runner = EpisodeRunner(
            self.case, graph, RuleBasedMemoryGenerator(), config
        )
        episodes = runner.run_many(2)
        self.assertTrue(all(item.success for item in episodes))
        self.assertEqual(len(graph.data.nodes), 5)
        self.assertEqual(len(graph.data.edges), initial_edges)
        self.assertGreater(
            sum(len(edge.versions) for edge in graph.data.edges.values()),
            initial_versions,
        )
        self.assertTrue(episodes[0].turns[0].memory_retrieval["enabled"])
        self.assertEqual(
            episodes[0].turns[0].memory_update["status"],
            "updated",
        )
        self.assertFalse(graph.data.failed_trajectories)

        with tempfile.TemporaryDirectory() as temp_dir:
            graph_path = Path(temp_dir) / "graph.json"
            graph.save(graph_path)
            loaded = GraphStore.load(
                graph_path, graph.embedder, config.thresholds
            )
            self.assertEqual(len(loaded.data.edges), len(graph.data.edges))

    def test_failed_turn_updates_the_expected_transition_edge(self) -> None:
        graph, config = self.build_graph()
        generator = CapturingMemoryGenerator()
        runner = EpisodeRunner(
            self.case,
            graph,
            generator,
            config,
            agent_factory=lambda _: ScriptedAgent({}),
        )
        episode = runner.run_episode(0)
        self.assertFalse(episode.success)
        self.assertEqual(episode.first_failure_turn, 0)
        self.assertEqual(len(graph.data.failed_trajectories), 1)
        edge = next(
            item
            for item in graph.data.edges.values()
            if item.source == "m0" and item.target == "m1"
        )
        self.assertIn("failure_0_0_attempt_0", edge.failure_trajectory_ids)
        self.assertEqual(episode.turns[0].attempt_count, 1)
        self.assertFalse(episode.turns[0].step_limit_reached)
        self.assertEqual(
            episode.turns[0].memory_update["trajectory_outcome"],
            "failure",
        )
        self.assertIn(
            "failure_0_0_attempt_0",
            episode.turns[0].memory_update[
                "failure_trajectory_ids"
            ],
        )
        self.assertEqual(len(generator.failure_ground_truth), 1)
        reference = generator.failure_ground_truth[0]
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
        self.assertIn("transition prerequisites verified", agent.memory_texts[1] or "")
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


if __name__ == "__main__":
    unittest.main()
