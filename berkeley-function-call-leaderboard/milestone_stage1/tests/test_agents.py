from __future__ import annotations

import unittest
from types import SimpleNamespace

from milestone_stage1.agents import CustomBFCLModelAgent
from milestone_stage1.bfcl_adapter import PreparedTurn
from milestone_stage1.config import AgentConfig


class FailingClient:
    spec = SimpleNamespace(backend="openai-chat-prompt")

    def update_functions(self, context, functions) -> None:
        pass

    def add_user_messages(self, context, messages) -> None:
        pass

    def query(self, context):
        raise RuntimeError("HTTP 400 content_filter")


class ModelAgentTests(unittest.TestCase):
    def test_permanent_model_request_error_becomes_failed_turn_output(
        self,
    ) -> None:
        agent = object.__new__(CustomBFCLModelAgent)
        agent.config = AgentConfig(provider="model")
        agent.client = FailingClient()
        agent.context = {}
        prepared = PreparedTurn(
            turn_index=0,
            messages=[{"role": "user", "content": "test"}],
            functions=[],
            available_function_names=[],
        )

        output = agent.run_turn(
            prepared,
            None,
            lambda calls: [],
            max_query_steps=3,
        )

        self.assertEqual(output.query_steps, 1)
        self.assertTrue(output.force_quit)
        self.assertEqual(output.call_steps, [])
        self.assertEqual(
            output.raw_responses[0]["error"],
            "model_request_failed",
        )


if __name__ == "__main__":
    unittest.main()
