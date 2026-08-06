from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from milestone_bfcl2.embedding import Embedder


class QueryEmbedder(Embedder):
    provider_name = "test"
    model_name = "query-v1"

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "alpha" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        if "beta" in lowered:
            return [0.98, 0.2, 0.0, 0.0]
        if "gamma" in lowered:
            return [0.0, 1.0, 0.0, 0.0]
        if "delta" in lowered:
            return [0.0, 0.0, 1.0, 0.0]
        if "epsilon" in lowered:
            return [0.0, 0.0, 0.0, 1.0]
        if "zeta" in lowered:
            return [0.5, 0.5, 0.5, 0.5]
        if "<end_of_task>" in lowered:
            return [0.0, 0.0, 0.0, 1.0]
        return [0.25, 0.25, 0.25, 0.25]


class FakeCase:
    def __init__(self, selector: str, turn_count: int = 2):
        self.case_id = selector.split(":", 1)[-1]
        self.turn_count = turn_count
        self.entry = {
            "question": [
                [{"role": "user", "content": f"{self.case_id} alpha turn {index}"}]
                for index in range(turn_count)
            ]
        }


class FakeSession:
    def __init__(self, case: FakeCase):
        self.case = case
        self.state = {"completed": 0}

    def model_state(self) -> dict[str, Any]:
        return dict(self.state)

    def prepare_turn(self, turn_index: int):
        return SimpleNamespace(
            turn_index=turn_index,
            messages=self.case.entry["question"][turn_index],
            available_function_names=["advance"],
            functions=[{"name": "advance"}],
        )

    def execute_gt_turn(self, turn_index: int) -> list[str]:
        return [f"ok-{turn_index}"]

    def execute_model_step(self, calls: list[str]) -> list[str]:
        self.state["completed"] += 1
        return [f"ok-{self.state['completed'] - 1}"]

    def validate_turn(self, turn_index, call_steps, result_steps, gt_outputs):
        return {"valid": bool(call_steps), "turn_index": turn_index}

    def commit_model_turn(self, result_steps):
        return None


class FakeRuntime:
    def __init__(self, turn_count: int = 2):
        self.fake_turn_count = turn_count

    def load_case(self, selector: str) -> FakeCase:
        return FakeCase(selector, self.fake_turn_count)

    def create_session(self, case: FakeCase) -> FakeSession:
        return FakeSession(case)

    def build_agent(self, case, config):
        return FakeAgent()

    @staticmethod
    def case_id(case: FakeCase) -> str:
        return case.case_id

    @staticmethod
    def turn_count(case: FakeCase) -> int:
        return case.turn_count

    @staticmethod
    def turn_messages(case: FakeCase, turn_index: int):
        return case.entry["question"][turn_index]


class FakeAgent:
    def run_turn(
        self,
        prepared,
        memory_text,
        executor,
        *,
        max_query_steps=None,
        continuation=False,
    ):
        calls = [f"advance(turn={prepared.turn_index})"]
        results = executor(calls)
        return SimpleNamespace(
            call_steps=[calls],
            result_steps=[results],
            raw_responses=[calls, []],
            input_tokens=10,
            output_tokens=2,
            query_latency_seconds=0.01,
            query_steps=2,
        )

