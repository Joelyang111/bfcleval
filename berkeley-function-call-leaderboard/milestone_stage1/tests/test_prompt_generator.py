from __future__ import annotations

import unittest

from milestone_stage1.memory_generator import PromptMemoryGenerator
from milestone_stage1.schemas import ToolSummary, TurnObservation


class QueueClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.requests: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.requests.append((system_prompt, user_prompt))
        return self.responses.pop(0)


class PromptGeneratorTests(unittest.TestCase):
    def test_prompts_parse_edge_summary_evolution_output(self) -> None:
        client = QueueClient(
            [
                "The requested record has been confirmed and remains available.",
                """<situation>
                  <user_goal>inspect record</user_goal>
                  <current_stage>record located</current_stage>
                  <current_environment>workspace</current_environment>
                  <available_evidence>record id 7</available_evidence>
                  <pending_objective>read record</pending_objective>
                  <constraints>preserve state</constraints>
                  <notes>none</notes>
                </situation>""",
                """<tool_summary>
                  <operations>
                    <operation type="ADD"><content>Verify record identity before changing a record.</content></operation>
                    <operation type="EDIT" insight_id="1"><content>Confirm the record identity and authorization before changes.</content></operation>
                  </operations>
                  <checklist><item>record identity confirmed</item></checklist>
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
        situation = generator.summarize_situation(observation)
        update = generator.update_tool_summary(
            ToolSummary(),
            {"tool_calls": observation.tool_calls},
            True,
            source_milestone="initial",
            target_milestone=milestone,
        )

        self.assertIn("confirmed", milestone)
        self.assertEqual(situation.pending_objective, "read record")
        self.assertEqual(update["checklist"], ["record identity confirmed"])
        self.assertEqual(update["operations"][1]["operation"], "EDIT")
        self.assertIn("lookup(record_id=7)", client.requests[0][1])
        self.assertIn("Available Functions", client.requests[0][1])
        self.assertIn("Trajectory Result", client.requests[2][1])
        self.assertIn("supplied trajectory succeeded", client.requests[2][0])
        self.assertNotIn("Failure Reason", client.requests[2][1])
        self.assertIn("Return XML only", client.requests[1][0])
        self.assertIn("<tool_summary>", client.requests[2][0])

    def test_failure_is_sent_to_edge_summary_evolution(self) -> None:
        client = QueueClient(["""<tool_summary>
          <operations />
          <checklist><item>authorization confirmed</item></checklist>
        </tool_summary>"""])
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

    def test_xml_fences_and_escaped_text_are_parsed(self) -> None:
        client = QueueClient(["""```xml
<situation>
  <user_goal>compare A &amp; B</user_goal>
  <current_stage>review</current_stage>
  <current_environment>workspace</current_environment>
  <available_evidence>two records</available_evidence>
  <pending_objective>select one</pending_objective>
  <constraints>preserve state</constraints>
  <notes>none</notes>
</situation>
```"""])
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]
        observation = TurnObservation(
            turn_index=0,
            current_query=[],
            previous_milestones=[],
            state_before={},
            state_after={},
            tool_calls=[],
            tool_results=[],
        )

        situation = generator.summarize_situation(observation)

        self.assertEqual(situation.user_goal, "compare A & B")


if __name__ == "__main__":
    unittest.main()
