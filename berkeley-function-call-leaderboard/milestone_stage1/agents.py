from __future__ import annotations

import urllib.error
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from .bfcl_adapter import BFCLCase, PreparedTurn
from .config import AgentConfig


@dataclass
class AgentTurnOutput:
    call_steps: list[list[str]] = field(default_factory=list)
    result_steps: list[list[str]] = field(default_factory=list)
    raw_responses: list[Any] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    query_latency_seconds: float = 0.0
    query_steps: int = 0
    force_quit: bool = False


class AgentPolicy(ABC):
    @abstractmethod
    def run_turn(
        self,
        prepared: PreparedTurn,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        raise NotImplementedError


class GroundTruthAgent(AgentPolicy):
    def __init__(self, case: BFCLCase):
        self.case = case

    def run_turn(
        self,
        prepared: PreparedTurn,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        query_limit = (
            21
            if max_query_steps is None
            else max(1, max_query_steps)
        )
        calls = list(
            self.case.answer["ground_truth"][prepared.turn_index]
        )
        if not calls:
            return AgentTurnOutput(raw_responses=["[]"], query_steps=1)
        outputs = executor(calls)
        return AgentTurnOutput(
            call_steps=[calls],
            result_steps=[outputs],
            raw_responses=[calls] + ([[]] if query_limit > 1 else []),
            query_steps=min(2, query_limit),
            force_quit=query_limit == 1,
        )


class ScriptedAgent(AgentPolicy):
    """Agent used by tests to replay arbitrary per-turn call steps."""

    def __init__(self, scripted_turns: dict[int, list[list[str]]]):
        self.scripted_turns = scripted_turns

    def run_turn(
        self,
        prepared: PreparedTurn,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        query_limit = (
            21 if max_query_steps is None else max(1, max_query_steps)
        )
        scripted = self.scripted_turns.get(prepared.turn_index, [])
        call_steps = scripted[:query_limit]
        result_steps = [executor(step) for step in call_steps]
        has_stop_response = len(call_steps) < query_limit
        raw_responses: list[Any] = list(call_steps)
        if has_stop_response:
            raw_responses.append([])
        return AgentTurnOutput(
            call_steps=call_steps,
            result_steps=result_steps,
            raw_responses=raw_responses,
            query_steps=len(raw_responses),
            force_quit=not has_stop_response,
        )


class CustomBFCLModelAgent(AgentPolicy):
    """Uses the existing custom model client while preserving BFCL tool execution."""

    def __init__(self, config: AgentConfig, initial_functions: list[dict[str, Any]]):
        from scripts.evaluate_bfcl_multi_turn import CustomModelClient

        self.config = config
        self.client = CustomModelClient(
            model_id=config.model,
            temperature=config.temperature,
            ollama_base_url=config.ollama_base_url,
            ollama_num_ctx=config.ollama_num_ctx,
        )
        self.context = self.client.initial_context(initial_functions)

    def run_turn(
        self,
        prepared: PreparedTurn,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        from scripts.evaluate_bfcl_multi_turn import format_messages_for_prompt

        self.client.update_functions(self.context, prepared.functions)
        if memory_text:
            self.client.add_user_messages(
                self.context, [{"role": "system", "content": memory_text}]
            )
        if continuation:
            self.client.add_user_messages(
                self.context,
                [
                    {
                        "role": "user",
                        "content": (
                            "Continue the same BFCL user turn. The current "
                            "environment has not yet passed validation. Use the "
                            "updated failure memory and tool results to correct "
                            "the unfinished work without repeating actions that "
                            "are already complete."
                        ),
                    }
                ],
            )
        else:
            if self.client.spec.backend == "ollama-prompt":
                self.client.add_user_messages(
                    self.context,
                    [
                        {
                            "role": "user",
                            "content": format_messages_for_prompt(
                                prepared.messages
                            ),
                        }
                    ],
                )
            else:
                self.client.add_user_messages(self.context, prepared.messages)

        output = AgentTurnOutput()
        query_limit = (
            self.config.max_steps_per_turn + 1
            if max_query_steps is None
            else max(1, max_query_steps)
        )
        for _ in range(query_limit):
            try:
                step = self.client.query(self.context)
            except (RuntimeError, urllib.error.URLError) as exc:
                output.query_steps += 1
                output.raw_responses.append(
                    {
                        "error": "model_request_failed",
                        "detail": str(exc),
                    }
                )
                output.force_quit = True
                break
            output.query_steps += 1
            output.raw_responses.append(step.raw)
            output.input_tokens += int(step.input_tokens)
            output.output_tokens += int(step.output_tokens)
            output.query_latency_seconds += float(step.latency)
            if not step.calls:
                break
            call_strings = [call.to_execution_string() for call in step.calls]
            results = executor(call_strings)
            output.call_steps.append(call_strings)
            output.result_steps.append(results)
            self.client.add_assistant_and_tools(self.context, step, results)
        else:
            output.force_quit = True
        return output


def build_agent(case: BFCLCase, config: AgentConfig) -> AgentPolicy:
    if config.provider == "gt":
        return GroundTruthAgent(case)
    if config.provider == "model":
        return CustomBFCLModelAgent(config, case.entry["function"])
    raise ValueError(f"Unknown agent provider: {config.provider}")
