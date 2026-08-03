from __future__ import annotations

import json
import unittest

from milestone_stage1.memory_generator import PromptMemoryGenerator
from milestone_stage1.prompts import memory_injection_text
from milestone_stage1.schemas import (
    NO_NEW_MILESTONE,
    ToolSummary,
    TurnObservation,
)


class QueueClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.requests: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.requests.append((system_prompt, user_prompt))
        return self.responses.pop(0)


class PromptGeneratorTests(unittest.TestCase):
    def test_memory_injects_all_items_without_a_limit(self) -> None:
        memory = memory_injection_text(
            "workspace prepared",
            {
                "key_insights": [
                    {"id": index, "content": f"insight-{index}"}
                    for index in range(1, 6)
                ],
                "rules": [
                    {
                        "id": index,
                        "condition": f"rule-{index}-condition",
                        "action": f"rule-{index}-action",
                        "reason": f"rule-{index}-reason",
                    }
                    for index in range(1, 6)
                ],
                "checklist": [f"check-{index}" for index in range(1, 6)],
            },
        )

        self.assertIn("insight-5", memory)
        self.assertIn("rule-5-condition", memory)
        self.assertIn("check-5", memory)
        self.assertIn(
            "not claims that they have already been completed",
            memory,
        )
        self.assertIn("state-sensitive call", memory)
        self.assertIn("smallest useful read-only check", memory)
        self.assertIn("does not require a call on a turn", memory)

    def test_trajectory_writer_retries_invalid_json_structure(self) -> None:
        client = QueueClient(
            [
                """{
                  "analysis": "Inspect the exact record.",
                  "insights": ["Confirm identity."],
                  "checklist": ["identity confirmed"]
                }""",
                """{
                  "analysis": "Inspect the exact record.",
                  "insights": ["Confirm identity."],
                  "rules": [],
                  "checklist": ["identity confirmed"]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        summary = generator.write_trajectory_summary(
            {"tool_calls": [["lookup(record_id=7)"]]},
            True,
            source_milestone="initial",
            target_milestone="record inspected",
        )

        self.assertEqual(len(client.requests), 2)
        self.assertEqual(
            summary["insights"],
            ["Confirm identity."],
        )
        self.assertIn(
            "exactly these keys",
            client.requests[1][1],
        )

    def test_tool_summary_merge_retries_invalid_insight_json(self) -> None:
        client = QueueClient(
            [
                """{
                  "target_edge_id": "e_retry",
                  "insight_operations": [{
                    "operation": "ADD",
                    "content": "Keep the exact object identity.",
                    "reason": "This extra field is invalid here."
                  }],
                  "rule_operations": [],
                  "checklist_operations": [{
                    "operation": "ADD",
                    "content": "identity confirmed"
                  }]
                }""",
                """{
                  "target_edge_id": "e_retry",
                  "insight_operations": [{
                    "operation": "ADD",
                    "content": "Keep the exact object identity."
                  }],
                  "rule_operations": [],
                  "checklist_operations": [{
                    "operation": "ADD",
                    "content": "identity confirmed"
                  }]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        update = generator.merge_tool_summary(
            {
                "insights": ["Keep the exact object identity."]
            },
            [
                {
                    "edge_id": "e_retry",
                    "target": True,
                    "tool_summary": ToolSummary().__dict__,
                }
            ],
            "e_retry",
        )

        self.assertEqual(len(client.requests), 2)
        self.assertEqual(
            update["insight_operations"][0]["content"],
            "Keep the exact object identity.",
        )
        self.assertIn(
            "must contain exactly",
            client.requests[1][1],
        )
        self.assertIn(
            "Previous invalid response",
            client.requests[1][1],
        )

    def test_tool_summary_merge_accepts_explicit_no_operation(self) -> None:
        client = QueueClient(
            [
                """{
                  "target_edge_id": "e_noop",
                  "insight_operations": [
                    {"operation": "NO OPERATION"}
                  ],
                  "rule_operations": [
                    {"operation": "NO_OPERATION"}
                  ],
                  "checklist_operations": [{
                    "operation": "ADD",
                    "content": "identity confirmed"
                  }]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        update = generator.merge_tool_summary(
            {"insights": []},
            [
                {
                    "edge_id": "e_noop",
                    "target": True,
                    "tool_summary": ToolSummary().__dict__,
                }
            ],
            "e_noop",
        )

        self.assertEqual(update["insight_operations"], [])
        self.assertEqual(update["rule_operations"], [])
        self.assertEqual(
            update["checklist_operations"],
            [
                {
                    "operation": "ADD",
                    "content": "identity confirmed",
                }
            ],
        )

    def test_tool_summary_verifier_retries_non_delete_operation(self) -> None:
        client = QueueClient(
            [
                """{
                  "target_edge_id": "e_verify",
                  "insight_operations": [{
                    "operation": "ADD",
                    "content": "This is not a verifier operation."
                  }],
                  "rule_operations": [],
                  "checklist_operations": []
                }""",
                """{
                  "target_edge_id": "e_verify",
                  "insight_operations": [{
                    "operation": "DELETE",
                    "insight_id": 2
                  }],
                  "rule_operations": [],
                  "checklist_operations": [{
                    "operation": "DELETE",
                    "checklist_id": 3
                  }]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        update = generator.verify_tool_summary(
            trajectory_summary={"analysis": "weak evidence"},
            all_tool_summaries=[
                {
                    "edge_id": "e_verify",
                    "target": True,
                    "tool_summary": ToolSummary().__dict__,
                }
            ],
            target_edge_id="e_verify",
            changed_items={
                "insights": [
                    {
                        "operation": "ADD",
                        "insight_id": 2,
                        "content": "Weak advice.",
                    }
                ],
                "rules": [],
                "checklist": [
                    {
                        "operation": "ADD",
                        "checklist_id": 3,
                        "content": "Weak completion condition.",
                    }
                ],
            },
        )

        self.assertEqual(len(client.requests), 2)
        self.assertEqual(
            update["insight_operations"],
            [{"operation": "DELETE", "insight_id": 2}],
        )
        self.assertIn("DELETE operations only", client.requests[1][1])

    def test_prompts_parse_all_memory_outputs(self) -> None:
        client = QueueClient(
            [
                """{
                  "stage": "Record Verified",
                  "progress": [
                    "workspace is ready",
                    "record 7 was confirmed"
                  ],
                  "current_state": ["record 7 is available"]
                }""",
                """{
                  "user_goal": "inspect record",
                  "current_stage": "Record Located",
                  "current_environment": [
                    "record id 7 exists",
                    "workspace is available"
                  ],
                  "pending_objective": "read record",
                  "constraints": ["preserve state"],
                  "available_tools": [
                    "lookup: retrieve a record"
                  ]
                }""",
                """{
                  "analysis": "The exact record was successfully inspected.",
                  "insights": ["Verify exact object identity."],
                  "rules": [{
                    "condition": "When inspecting a record by identifier.",
                    "action": "Use the exact identifier and inspect the result.",
                    "reason": "This prevents reading the wrong record."
                  }],
                  "checklist": ["record identity confirmed"]
                }""",
                """{
                  "target_edge_id": "e_m0_m1_0",
                  "insight_operations": [{
                    "operation": "REFINE",
                    "insight_id": 1,
                    "content": "Verify the exact record identity."
                  }],
                  "rule_operations": [{
                    "operation": "ADD",
                    "condition": "When inspecting a record by identifier.",
                    "action": "Use the exact identifier and inspect the result.",
                    "reason": "This prevents reading the wrong record."
                  }],
                  "checklist_operations": [{
                    "operation": "ADD",
                    "content": "record identity confirmed"
                  }]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]
        observation = TurnObservation(
            turn_index=0,
            current_query=[{"role": "user", "content": "inspect"}],
            previous_milestones=["initial"],
            state_before={},
            state_after={"record": 7},
            tool_calls=[["lookup(record_id=7)"]],
            tool_results=[['{"record_id": 7}']],
            available_functions=["lookup"],
        )
        milestone = generator.extract_milestone(observation)
        situation = generator.summarize_situation(
            observation,
            "record 7 has been read",
        )
        existing = ToolSummary.from_dict(
            {
                "key_insights": [
                    {
                        "id": 1,
                        "content": "Verify the record identity.",
                    }
                ]
            }
        )
        summary_context = [
            {
                "edge_id": "e_m0_m1_0",
                "target": True,
                "tool_summary": existing.__dict__,
            }
        ]
        trajectory_summary = generator.write_trajectory_summary(
            {"tool_calls": observation.tool_calls},
            True,
            source_milestone="initial",
            target_milestone=milestone,
        )
        update = generator.merge_tool_summary(
            trajectory_summary=trajectory_summary,
            all_tool_summaries=summary_context,
            target_edge_id="e_m0_m1_0",
        )

        parsed_milestone = json.loads(milestone)
        self.assertEqual(parsed_milestone["stage"], "record_verified")
        self.assertEqual(
            parsed_milestone["progress"],
            ["record 7 was confirmed", "workspace is ready"],
        )
        self.assertEqual(situation.pending_objective, "read record")
        self.assertEqual(situation.current_stage, "record_located")
        self.assertEqual(
            situation.available_tools,
            ["lookup: retrieve a record"],
        )
        self.assertEqual(
            update["insight_operations"],
            [
                {
                    "operation": "REFINE",
                    "insight_id": 1,
                    "content": "Verify the exact record identity.",
                }
            ],
        )
        self.assertEqual(
            update["rule_operations"][0]["action"],
            "Use the exact identifier and inspect the result.",
        )
        self.assertEqual(
            update["checklist_operations"],
            [
                {
                    "operation": "ADD",
                    "content": "record identity confirmed",
                }
            ],
        )
        self.assertIn("lookup(record_id=7)", client.requests[0][1])
        self.assertNotIn("Available Functions", client.requests[0][1])
        self.assertNotIn('"lookup"', client.requests[0][1])
        self.assertIn(
            "【Target Milestone】\nrecord 7 has been read",
            client.requests[1][1],
        )
        self.assertIn("【Available Functions】", client.requests[1][1])
        self.assertIn("Return JSON only", client.requests[2][0])
        self.assertIn('"analysis"', client.requests[2][0])
        self.assertNotIn("Existing Tool Summary", client.requests[2][0])
        self.assertIn("All Tool Summaries", client.requests[3][0])
        self.assertIn("e_m0_m1_0", client.requests[3][0])
        self.assertIn('"target_edge_id"', client.requests[3][0])

    def test_no_new_milestone_marker_is_preserved(
        self,
    ) -> None:
        client = QueueClient([NO_NEW_MILESTONE])
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]
        observation = TurnObservation(
            turn_index=0,
            current_query=[{"role": "user", "content": "inspect"}],
            previous_milestones=["initial"],
            state_before={"record": 7},
            state_after={"record": 7},
            tool_calls=[],
            tool_results=[],
            available_functions=["lookup"],
        )

        self.assertEqual(
            generator.extract_milestone(observation),
            NO_NEW_MILESTONE,
        )

    def test_failure_is_sent_to_tool_summary_evolution(self) -> None:
        client = QueueClient(
            [
                """```json
                {
                  "analysis": "Authorization was not confirmed.",
                  "insights": [],
                  "rules": [{
                    "condition": "When authorization is unconfirmed.",
                    "action": "Avoid mutation; instead confirm authorization.",
                    "reason": "Unauthorized mutation fails validation."
                  }],
                  "checklist": ["authorization & scope confirmed"]
                }
                ```""",
                """{
                  "target_edge_id": "e_account",
                  "insight_operations": [],
                  "rule_operations": [{
                    "operation": "ADD",
                    "condition": "When authorization is unconfirmed.",
                    "action": "Avoid mutation; instead confirm authorization.",
                    "reason": "Unauthorized mutation fails validation."
                  }],
                  "checklist_operations": [{
                    "operation": "ADD",
                    "content": "authorization & scope confirmed"
                  }]
                }""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        summary = generator.write_trajectory_summary(
            {"tool_results": [["authorization error"]]},
            False,
            "authorization was not confirmed",
            source_milestone="account selected",
            target_milestone="account updated",
        )
        update = generator.merge_tool_summary(
            summary,
            [
                {
                    "edge_id": "e_account",
                    "target": True,
                    "tool_summary": ToolSummary().__dict__,
                }
            ],
            "e_account",
        )

        self.assertEqual(update["insight_operations"], [])
        self.assertEqual(
            update["checklist_operations"],
            [
                {
                    "operation": "ADD",
                    "content": "authorization & scope confirmed",
                }
            ],
        )
        self.assertIn("failure", client.requests[0][1])
        self.assertIn("authorization was not confirmed", client.requests[0][1])
        self.assertIn("【Trajectory Outcome】\nfailure", client.requests[0][1])
        self.assertIn(
            "The supplied trajectory failed",
            client.requests[0][0],
        )
        self.assertNotIn(
            "Ground-Truth Successful Trajectory",
            client.requests[0][1],
        )
        self.assertNotIn("ground truth", client.requests[0][0].lower())
        self.assertIn("Locate the Breakpoint", client.requests[0][0])
        self.assertIn("All Tool Summaries", client.requests[1][0])


if __name__ == "__main__":
    unittest.main()
