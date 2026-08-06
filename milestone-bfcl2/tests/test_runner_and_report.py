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
    def test_episode_batch_uses_live_online_graph_and_next_query_destination(self) -> None:
        config = ExperimentConfig(
            case_ids=["fake:case_a", "fake:case_b"],
            repetitions_per_case=2,
            concurrency=2,
            graph=GraphConfig(
                milestone_identity_threshold=0.98,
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
            all(item.turns[1].memory_injection.evidence for item in first_batch)
        )
        self.assertTrue(
            any(turn.memory_injection.evidence for item in second_batch for turn in item.turns)
        )
        self.assertTrue(
            all(not turn.memory_injection.evidence for item in result.baseline_episodes for turn in item.turns)
        )

        first_batch_events = [
            event for event in result.graph.data.events if event.batch_id == 1
        ]
        trajectory_positions = [
            index
            for index, event in enumerate(first_batch_events)
            if event.event_type.endswith("TRAJECTORY_STORED")
        ]
        summary_positions = [
            index
            for index, event in enumerate(first_batch_events)
            if event.event_type == "TOOL_SUMMARY_UPDATED"
        ]
        self.assertTrue(trajectory_positions)
        self.assertTrue(summary_positions)
        self.assertLess(max(trajectory_positions), min(summary_positions))
        self.assertTrue(
            all(
                event.detail.get("online") is True
                for event in first_batch_events
                if event.event_type.endswith("TRAJECTORY_STORED")
            )
        )

        for item in result.stage2_episodes:
            self.assertEqual(item.turns[0].destination_summary.user_query, f"user: {item.case_id} alpha turn 1")
            self.assertEqual(item.turns[-1].destination_summary.user_query, "<END_OF_TASK>")
            self.assertTrue(item.turns[-1].destination_summary.terminal)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            summary = write_run_outputs(output, result, config)
            dashboard = (output / "dashboard.html").read_text(encoding="utf-8")
            self.assertEqual(summary["baseline_accuracy"], 1.0)
            self.assertEqual(summary["stage2_accuracy"], 1.0)
            self.assertIn("并发批次与批末派生更新", dashboard)
            self.assertIn("Tool Summary Edge", dashboard)
            self.assertIn("Insight / Skill", dashboard)
            self.assertIn("Baseline", dashboard)
            self.assertIn("Stage2", dashboard)
            self.assertTrue((output / "graph.json").exists())
            self.assertTrue((output / "graph_update_events.jsonl").exists())

    def test_default_embedding_is_minilm_and_legacy_threshold_is_readable(self) -> None:
        config = ExperimentConfig()
        self.assertEqual(config.embedding.provider, "sentence_transformers")
        self.assertEqual(config.embedding.model, "all-MiniLM-L6-v2")
        self.assertEqual(config.embedding.dimensions, 384)
        self.assertEqual(config.graph.tool_summary_injection_threshold, 0.85)

        migrated = ExperimentConfig.from_dict(
            {"graph": {"milestone_match_threshold": 0.97}}
        )
        self.assertEqual(migrated.graph.milestone_identity_threshold, 0.97)


if __name__ == "__main__":
    unittest.main()
