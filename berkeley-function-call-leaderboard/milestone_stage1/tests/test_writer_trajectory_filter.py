from __future__ import annotations

import unittest

from milestone_stage1.edge_memory import (
    _filter_execution_error_calls,
    _success_trajectory_for_writer,
)


class WriterTrajectoryFilterTests(unittest.TestCase):
    def test_mixed_step_drops_only_explicit_execution_error(self) -> None:
        calls, results = _filter_execution_error_calls(
            [[
                "cd(folder='Lectures')",
                "touch(file_name='Notes2023.txt')",
            ]],
            [[
                '{"error": "cd: Lectures: No such file or directory"}',
                "None",
            ]],
        )

        self.assertEqual(
            calls,
            [["touch(file_name='Notes2023.txt')"]],
        )
        self.assertEqual(results, [["None"]])

    def test_runtime_and_structured_errors_are_removed(self) -> None:
        calls, results = _filter_execution_error_calls(
            [
                ["unknown_tool()"],
                ["first()", "second()", "third()"],
            ],
            [
                ["Error during execution: Unknown function unknown_tool"],
                [
                    '{"status": "failed"}',
                    '{"success": false}',
                    '{"ok": false}',
                ],
            ],
        )

        self.assertEqual(calls, [])
        self.assertEqual(results, [])

    def test_business_error_evidence_is_not_removed(self) -> None:
        calls, results = _filter_execution_error_calls(
            [[
                "touch(file_name='wrong.txt')",
                "grep(file_name='log.txt', pattern='error')",
            ]],
            [[
                "None",
                "A server error was detected in the final testing phase.",
            ]],
        )

        self.assertEqual(
            calls,
            [[
                "touch(file_name='wrong.txt')",
                "grep(file_name='log.txt', pattern='error')",
            ]],
        )
        self.assertEqual(
            results,
            [[
                "None",
                "A server error was detected in the final testing phase.",
            ]],
        )

    def test_success_writer_view_uses_allowlist_and_safe_validation(
        self,
    ) -> None:
        trajectory = {
            "turn_index": 2,
            "observation": {
                "turn_index": 2,
                "current_query": [{
                    "role": "user",
                    "content": "Create the file.",
                }],
                "state_before": {"cwd": "/"},
                "state_after": {"files": ["wrong.txt"]},
                "tool_calls": [["touch(file_name='wrong.txt')"]],
                "tool_results": [["None"]],
                "available_functions": ["touch"],
                "conversation_history": [{
                    "role": "assistant",
                    "content": "old",
                }],
            },
            "bfcl_validation": {
                "valid": True,
                "details": {"missing_items": ["secret GT item"]},
            },
            "raw_responses": [["touch(file_name='wrong.txt')"]],
            "milestone_text": "Incorrect generated milestone.",
        }

        writer_view = _success_trajectory_for_writer(trajectory)

        self.assertEqual(
            writer_view["tool_calls"],
            [["touch(file_name='wrong.txt')"]],
        )
        self.assertEqual(writer_view["available_functions"], ["touch"])
        self.assertNotIn("raw_responses", writer_view)
        self.assertNotIn("conversation_history", writer_view)
        self.assertNotIn("milestone_text", writer_view)
        self.assertNotIn("details", writer_view["bfcl_validation"])
        self.assertTrue(writer_view["bfcl_validation"]["valid"])


if __name__ == "__main__":
    unittest.main()
