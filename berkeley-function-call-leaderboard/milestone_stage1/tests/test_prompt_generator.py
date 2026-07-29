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
                """<trajectory_summary>
                  <analysis>The exact record was successfully inspected.</analysis>
                  <insights>
                    <insight>Verify exact object identity.</insight>
                  </insights>
                  <rules>
                    <rule>
                      <condition>When inspecting a record by identifier.</condition>
                      <action>Use the exact identifier and inspect the result.</action>
                      <reason>This prevents reading the wrong record.</reason>
                    </rule>
                  </rules>
                  <checklist>
                    <item>record identity confirmed</item>
                  </checklist>
                </trajectory_summary>""",
                """<tool_summary_update target_edge_id="e_m0_m1_0">
                  <insight_operations>
                    <operation type="REFINE" insight_id="1">
                      <content>Verify the exact record identity.</content>
                    </operation>
                  </insight_operations>
                  <rule_operations>
                    <operation type="ADD">
                      <condition>When inspecting a record by identifier.</condition>
                      <action>Use the exact identifier and inspect the result.</action>
                      <reason>This prevents reading the wrong record.</reason>
                    </operation>
                  </rule_operations>
                  <checklist>
                    <item>record identity confirmed</item>
                  </checklist>
                </tool_summary_update>""",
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
        trajectory_summary = generator.write_trajectory_summary(
            {"tool_calls": observation.tool_calls},
            True,
            source_milestone="initial",
            target_milestone=milestone,
        )
        update = generator.merge_tool_summary(
            trajectory_summary=trajectory_summary,
            all_tool_summaries=[
                {
                    "edge_id": "e_m0_m1_0",
                    "target": True,
                    "tool_summary": existing.__dict__,
                }
            ],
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
        self.assertIn("<trajectory_summary>", client.requests[2][0])
        self.assertNotIn("Existing Tool Summary", client.requests[2][0])
        self.assertIn("All Tool Summaries", client.requests[3][0])
        self.assertIn("e_m0_m1_0", client.requests[3][0])
        self.assertIn("<tool_summary_update", client.requests[3][0])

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
                <trajectory_summary>
                  <analysis>Authorization was not confirmed.</analysis>
                  <insights />
                  <rules>
                    <rule>
                      <condition>When authorization is unconfirmed.</condition>
                      <action>Avoid mutation; instead confirm authorization.</action>
                      <reason>Unauthorized mutation fails validation.</reason>
                    </rule>
                  </rules>
                  <checklist>
                    <item>authorization &amp; scope confirmed</item>
                  </checklist>
                </trajectory_summary>
                ```""",
                """<tool_summary_update target_edge_id="e_account">
                  <insight_operations />
                  <rule_operations>
                    <operation type="ADD">
                      <condition>When authorization is unconfirmed.</condition>
                      <action>Avoid mutation; instead confirm authorization.</action>
                      <reason>Unauthorized mutation fails validation.</reason>
                    </operation>
                  </rule_operations>
                  <checklist>
                    <item>authorization &amp; scope confirmed</item>
                  </checklist>
                </tool_summary_update>""",
            ]
        )
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]

        summary = generator.write_trajectory_summary(
            {"tool_results": [["authorization error"]]},
            False,
            "authorization was not confirmed",
            {
                "trajectory_id": "gt_turn_0",
                "tool_calls": [["authorize(account_id='7')"]],
                "tool_results": [["authorization confirmed"]],
                "state_before": {"authorized": False},
                "state_after": {"authorized": True},
            },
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
            update["checklist"],
            ["authorization & scope confirmed"],
        )
        self.assertIn("failure", client.requests[0][1])
        self.assertIn("authorization was not confirmed", client.requests[0][1])
        self.assertIn("authorize(account_id='7')", client.requests[0][1])
        self.assertIn("【Trajectory Outcome】\nfailure", client.requests[0][1])
        self.assertIn(
            "The supplied trajectory failed",
            client.requests[0][0],
        )
        self.assertIn("Ground-Truth Successful Trajectory", client.requests[0][1])
        self.assertIn("gt_turn_0", client.requests[0][1])
        self.assertIn("Locate the Breakpoint", client.requests[0][0])
        self.assertIn("All Tool Summaries", client.requests[1][0])


if __name__ == "__main__":
    unittest.main()
