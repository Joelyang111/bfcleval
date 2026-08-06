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


class RankedEmbedder(Embedder):
    provider_name = "test"
    model_name = "ranked-v1"

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vectors = (
            ("rank_empty_one", [0.999, 0.045, 0.0]),
            ("rank_empty_two", [0.995, 0.1, 0.0]),
            ("rank_success_one", [0.96, 0.28, 0.0]),
            ("rank_success_two", [0.92, 0.392, 0.0]),
            ("rank_below", [0.85, 0.527, 0.0]),
            ("rank_low_summary", [0.8, 0.6, 0.0]),
            ("rank_target", [1.0, 0.0, 0.0]),
            ("insight_member_one", [1.0, 0.0, 0.0]),
            ("insight_member_two", [0.995, 0.1, 0.0]),
            ("insight_owner", [0.9, 0.435, 0.0]),
            ("insight_target", [1.0, 0.0, 0.0]),
            ("rank_destination", [0.0, 0.0, 1.0]),
        )
        for marker, vector in vectors:
            if marker in lowered:
                return vector
        return [0.0, 1.0, 0.0]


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
    def __init__(
        self,
        case: FakeCase,
        *,
        prefix_failure_turn: int | None = None,
        allow_empty_calls: bool = False,
    ):
        self.case = case
        self.state = {"completed": 0}
        self.prefix_failure_turn = prefix_failure_turn
        self.allow_empty_calls = allow_empty_calls
        self.prefix_trajectories: list[list[list[list[str]]]] = []
        self.final_trajectory: list[list[list[str]]] | None = None

    def model_state(self) -> dict[str, Any]:
        return dict(self.state)

    def prepare_turn(self, turn_index: int):
        return SimpleNamespace(
            turn_index=turn_index,
            messages=self.case.entry["question"][turn_index],
            available_function_names=["advance"],
            functions=[{"name": "advance"}],
        )

    def execute_model_step(self, calls: list[str]) -> list[str]:
        self.state["completed"] += 1
        return [f"ok-{self.state['completed'] - 1}"]

    def official_validate_prefix(self, trajectory, model_name):
        del model_name
        self.prefix_trajectories.append(trajectory)
        current_turn = len(trajectory) - 1
        return {
            "valid": (bool(trajectory[-1]) or self.allow_empty_calls)
            and current_turn != self.prefix_failure_turn,
            "turn_index": current_turn,
        }

    def official_validate_episode(self, trajectory, model_name, *, force_terminated=False):
        del model_name
        self.final_trajectory = trajectory
        return {
            "valid": not force_terminated
            and len(trajectory) == self.case.turn_count
            and (self.allow_empty_calls or all(turn for turn in trajectory)),
        }


class FakeRuntime:
    def __init__(
        self,
        turn_count: int = 2,
        *,
        prefix_failure_turn: int | None = None,
        allow_empty_calls: bool = False,
    ):
        self.fake_turn_count = turn_count
        self.prefix_failure_turn = prefix_failure_turn
        self.allow_empty_calls = allow_empty_calls
        self.sessions: list[FakeSession] = []

    def load_case(self, selector: str) -> FakeCase:
        return FakeCase(selector, self.fake_turn_count)

    def create_session(self, case: FakeCase) -> FakeSession:
        session = FakeSession(
            case,
            prefix_failure_turn=self.prefix_failure_turn,
            allow_empty_calls=self.allow_empty_calls,
        )
        self.sessions.append(session)
        return session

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
