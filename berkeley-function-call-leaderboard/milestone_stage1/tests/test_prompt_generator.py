from __future__ import annotations

import json
import unittest

from milestone_stage1.memory_generator import PromptMemoryGenerator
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
    def test_prompts_parse_all_three_memory_outputs(self) -> None:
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
                """<tool_summary>
                  <operations>
                    <operation type="EDIT" insight_id="1">
                      <content>Verify the exact record identity.</content>
                    </operation>
                  </operations>
                  <checklist>
                    <item>record identity confirmed</item>
                  </checklist>
                </tool_summary>""",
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
        update = generator.update_tool_summary(
            ToolSummary.from_dict(
                {
                    "key_insights": [
                        {
                            "id": 1,
                            "content": "Verify the record identity.",
                        }
                    ]
                }
            ),
            {"tool_calls": observation.tool_calls},
            True,
            source_milestone="initial",
            target_milestone=milestone,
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
            update["operations"],
            [
                {
                    "operation": "EDIT",
                    "insight_id": 1,
                    "content": "Verify the exact record identity.",
                }
            ],
        )
        self.assertEqual(update["checklist"], ["record identity confirmed"])
        self.assertIn("lookup(record_id=7)", client.requests[0][1])
        self.assertNotIn("Available Functions", client.requests[0][1])
        self.assertNotIn('"lookup"', client.requests[0][1])
        self.assertIn(
            "【Target Milestone】\nrecord 7 has been read",
            client.requests[1][1],
        )
        self.assertIn("【Available Functions】", client.requests[1][1])
        self.assertIn("Return XML only", client.requests[2][0])
        self.assertIn("<tool_summary>", client.requests[2][0])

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
                """```xml
                <tool_summary>
                  <operations />
                  <checklist>
                    <item>authorization &amp; scope confirmed</item>
                  </checklist>
                </tool_summary>
                ```"""
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        update = generator.update_tool_summary(
            ToolSummary(),
            {"tool_results": [["authorization error"]]},
            False,
            "authorization was not confirmed",
            source_milestone="account selected",
            target_milestone="account updated",
            ground_truth_trajectory={
                "tool_calls": [["authorize(account_id='7')"]],
                "tool_results": [["authorization confirmed"]],
                "state_before": {"authorized": False},
                "state_after": {"authorized": True},
            },
        )

        self.assertEqual(update["operations"], [])
        self.assertEqual(
            update["checklist"],
            ["authorization & scope confirmed"],
        )
        self.assertIn("failure", client.requests[0][1])
        self.assertIn("authorization was not confirmed", client.requests[0][1])
        self.assertIn(
            "Ground-Truth Successful Trajectory for the Same Turn",
            client.requests[0][1],
        )
        self.assertIn("authorize(account_id='7')", client.requests[0][1])
        self.assertIn("execution trajectory failed", client.requests[0][0])
        self.assertIn("earliest causal divergence", client.requests[0][0])
        self.assertIn("not a mandatory tool sequence", client.requests[0][0])
        self.assertIn("【Trajectory Outcome】\nfailure", client.requests[0][1])


if __name__ == "__main__":
    unittest.main()
