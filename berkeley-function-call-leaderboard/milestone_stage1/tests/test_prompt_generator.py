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
                """{
                  "user_goal": "inspect record",
                  "current_stage": "record located",
                  "current_environment": "workspace",
                  "available_evidence": "record id 7",
                  "pending_objective": "read record",
                  "constraints": "preserve state",
                  "notes": "none"
                }""",
                """{
                  "operations": [
                    {"operation": "ADD", "content": "Verify record identity before changing a record."},
                    {"operation": "EDIT", "insight_id": 1, "content": "Confirm the record identity and authorization before changes."}
                  ],
                  "checklist": ["record identity confirmed"]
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

    def test_failure_is_sent_to_edge_summary_evolution(self) -> None:
        client = QueueClient(['{"operations": [], "checklist": ["authorization confirmed"]}'])
        generator = PromptMemoryGenerator(client)  # type: ignore[arg-type]
        update = generator.update_tool_summary(
            ToolSummary(),
            {"tool_results": [["authorization error"]]},
            False,
            "authorization was not confirmed",
            source_milestone="account selected",
            target_milestone="account updated",
        )

        self.assertEqual(update["operations"], [])
        self.assertIn("failure", client.requests[0][1])
        self.assertIn("authorization was not confirmed", client.requests[0][1])
        self.assertIn("supplied trajectory failed", client.requests[0][0])
        self.assertIn("positive baseline", client.requests[0][0])


if __name__ == "__main__":
    unittest.main()
