from __future__ import annotations

import unittest
from pathlib import Path

from milestone_stage1.log_to_html import (
    CaseData,
    RunData,
    overall_metrics,
    render_html,
)
from milestone_stage1.log_to_html.log_to_html import (
    _inferred_memory_retrieval,
    _inferred_memory_update,
)


def run(mode: str, successes: list[bool]) -> RunData:
    episodes = []
    for episode_index, success in enumerate(successes):
        episodes.append(
            {
                "episode_index": episode_index,
                "mode": mode,
                "success": success,
                "completed_turns": 1 if success else 0,
                "first_failure_turn": None if success else 0,
                "elapsed_seconds": 2.0,
                "turns": [
                    {
                        "turn_index": 0,
                        "source_node": "m0",
                        "expected_target": "m1",
                        "matched_target": "m1" if success else None,
                        "success": success,
                        "match": {
                            "best_score": 0.9,
                            "margin": 0.2,
                        },
                        "bfcl_validation": {"valid": success},
                        "edge_id": "e_m0_m1_0",
                        "tool_calls": [["do_work()"]],
                        "tool_results": [["ok" if success else "error"]],
                        "milestone_text": "work completed",
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "attempt_count": 2 if success else 1,
                        "step_limit_reached": False,
                        "memory_retrieval": {
                            "enabled": mode == "full",
                            "source_node": "m0",
                            "current_milestone": "initial state",
                            "edge_id": "e_m0_m1_0",
                            "similarity": 0.8,
                            "tool_summary": {"checklist": ["do work"]},
                            "failure_trajectory_ids": [],
                        },
                        "memory_update": {
                            "status": (
                                "updated"
                                if mode == "full" and success
                                else "not_applicable"
                            ),
                            "eligible": mode == "full" and success,
                            "edge_id": "e_m0_m1_0",
                            "trajectory_summary": (
                                {
                                    "analysis": "The operation succeeded.",
                                    "insights": [],
                                    "rules": [],
                                    "checklist": [],
                                }
                                if mode == "full" and success
                                else {}
                            ),
                            "merge_update": (
                                {
                                    "target_edge_id": "e_m0_m1_0",
                                    "insight_operations": [],
                                    "rule_operations": [],
                                    "checklist_operations": [],
                                }
                                if mode == "full" and success
                                else {}
                            ),
                        },
                    }
                ],
            }
        )
    return RunData(
        result_dir=Path("/tmp/result"),
        config={
            "case_id": "multi_turn_base:multi_turn_base_0",
            "mode": mode,
        },
        summary={},
        episodes=episodes,
        graph={
            "nodes": {
                "m0": {"milestone_text": "initial state"},
                "m1": {"milestone_text": "work completed"},
            },
            "timeline": [
                {
                    "turn_index": 0,
                    "source_node": "m0",
                    "target_node": "m1",
                }
            ],
        },
        failures=[],
    )


class LogToHtmlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = CaseData(
            selector="multi_turn_base:multi_turn_base_0",
            baseline=run("baseline", [True, False]),
            full=run("full", [False, True]),
            case_entry={
                "question": [
                    [{"role": "user", "content": "Complete the work."}]
                ]
            },
            answer={"ground_truth": [["do_work()"]]},
            reference_graph={
                "nodes": {
                    "m0": {"milestone_text": "initial state"},
                    "m1": {"milestone_text": "work completed"},
                },
                "timeline": [
                    {
                        "turn_index": 0,
                        "source_node": "m0",
                        "target_node": "m1",
                    }
                ],
            },
        )

    def test_overall_metrics_use_required_labels(self) -> None:
        labels = [label for label, _ in overall_metrics([self.case])]
        self.assertEqual(len(labels), 16)
        self.assertEqual(labels[0], "总题目数")
        self.assertIn("Situation 出边路由准确率", labels)
        self.assertIn("失败后恢复成功率", labels)
        self.assertEqual(labels[-1], "步数上限终止率")

    def test_html_contains_summary_and_turn_log(self) -> None:
        output = render_html(
            [self.case],
            Path("/tmp/input.log"),
            "Test Dashboard",
        )
        self.assertIn("Baseline 1/2", output)
        self.assertIn("Episode 1：Turn 0/1", output)
        self.assertIn("总体方案效果", output)
        self.assertIn("标准答案", output)
        self.assertIn("执行后 Milestone（仅轨迹证据）", output)
        self.assertIn("记忆检索所得", output)
        self.assertIn("记忆更新状态", output)
        self.assertIn("轨迹知识提取", output)
        self.assertIn("Summary 合并操作", output)
        self.assertIn("do_work()", output)

    def test_reconstructs_edge_level_failure_memory(self) -> None:
        data = run("full", [False, True])
        failure_id = "failure_0_0_attempt_0"
        data.failures = [
            {
                "trajectory_id": failure_id,
                "episode_index": 0,
                "turn_index": 0,
                "source_node": "m0",
                "target_node": "m1",
            }
        ]
        data.graph["edges"] = {
            "e_m0_m1_0": {
                "failure_trajectory_ids": [failure_id],
                "tool_summary": {
                    "key_insights": [
                        {
                            "id": 1,
                            "content": "Verify authorization.",
                        }
                    ],
                    "checklist": ["authorization confirmed"],
                },
                "versions": [
                    {
                        "version": 1,
                        "trajectory_id": failure_id,
                        "operation": "ADD",
                        "reason": "failed trajectory",
                        "tool_summary": {
                            "key_insights": [
                                {
                                    "id": 1,
                                    "content": "Verify authorization.",
                                }
                            ],
                            "checklist": ["authorization confirmed"],
                        },
                    }
                ],
            }
        }
        failed_turn = data.episodes[0]["turns"][0]
        failed_turn.pop("memory_update")
        update = _inferred_memory_update(data, failed_turn, 0, 0)

        self.assertEqual(update["status"], "updated")
        self.assertEqual(update["trajectory_outcome"], "failure")
        self.assertEqual(update["edge_id"], "e_m0_m1_0")
        self.assertEqual(update["failure_trajectory_ids"], [failure_id])

        later_turn = data.episodes[1]["turns"][0]
        later_turn.pop("memory_retrieval")
        retrieval = _inferred_memory_retrieval(data, later_turn, 1)
        self.assertEqual(
            retrieval["failure_trajectory_ids"],
            [failure_id],
        )
        self.assertEqual(
            retrieval["tool_summary"]["key_insights"][0]["id"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
