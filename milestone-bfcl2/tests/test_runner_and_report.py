from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from milestone_bfcl2.config import ExperimentConfig, GraphConfig
from milestone_bfcl2.generator import RuleBasedMemoryGenerator
from milestone_bfcl2.graph import GraphStore
from milestone_bfcl2.report import write_run_outputs
from milestone_bfcl2.runner import ExperimentRunner

from helpers import FakeRuntime, QueryEmbedder


class RunnerAndReportTests(unittest.TestCase):
    def test_episode_batch_uses_frozen_snapshot_and_current_turn_goal(self) -> None:
        config = ExperimentConfig(
            case_ids=["fake:case_a", "fake:case_b"],
            repetitions_per_case=2,
            concurrency=2,
            graph=GraphConfig(
                milestone_match_threshold=0.995,
                cluster_similarity_threshold=0.70,
                cluster_k=5,
            ),
        )
        graph = GraphStore.create(QueryEmbedder(), config.graph)
        result = ExperimentRunner(
            runtime=FakeRuntime(turn_count=2),
            graph=graph,
            generator=RuleBasedMemoryGenerator(),
            config=config,
        ).run()

        self.assertEqual(len(result.baseline_episodes), 4)
        self.assertEqual(len(result.stage2_episodes), 4)
        self.assertTrue(all(item.success for item in result.baseline_episodes))
        self.assertTrue(all(item.success for item in result.stage2_episodes))
        self.assertEqual(result.graph.data.graph_version, 2)

        first_batch = [item for item in result.stage2_episodes if item.repetition == 0]
        second_batch = [item for item in result.stage2_episodes if item.repetition == 1]
        self.assertTrue(
            all(not turn.memory_injection.evidence for item in first_batch for turn in item.turns)
        )
        self.assertTrue(
            any(turn.memory_injection.evidence for item in second_batch for turn in item.turns)
        )
        self.assertTrue(
            all(not turn.memory_injection.evidence for item in result.baseline_episodes for turn in item.turns)
        )

        for item in result.stage2_episodes:
            self.assertEqual(
                item.turns[0].destination_summary.user_goal,
                [f"user: {item.case_id} alpha turn 0"],
            )
            self.assertEqual(
                item.turns[-1].destination_summary.user_goal,
                [f"user: {item.case_id} alpha turn 1"],
            )
            self.assertTrue(item.turns[-1].destination_summary.terminal)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            summary = write_run_outputs(output, result, config)
            dashboard = (output / "dashboard.html").read_text(encoding="utf-8")
            self.assertEqual(summary["baseline_accuracy"], 1.0)
            self.assertEqual(summary["stage2_accuracy"], 1.0)
            self.assertIn("并发批次与串行合并顺序", dashboard)
            self.assertIn("Tool Summary Edge", dashboard)
            self.assertIn("Insight / Skill", dashboard)
            self.assertIn("Baseline", dashboard)
            self.assertIn("Stage2", dashboard)
            self.assertTrue((output / "graph.json").exists())
            self.assertTrue((output / "graph_update_events.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
