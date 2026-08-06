from __future__ import annotations

import ast
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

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


class OpenAICompatibleToolAgent:
    """Chat Completions tool-calling agent for a BFCL episode.

    It intentionally uses the same wire contract as ``OpenAI(...).chat.completions``
    while relying on the standard library HTTP client, so the BFCL virtualenv does
    not need a separately installed SDK. The endpoint and key are configurable.
    """

    def __init__(self, case: Any, config: AgentConfig):
        self.case = case
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.api_key = os.getenv(config.api_key_env, "")
        if not self.api_key:
            raise ValueError(f"Environment variable {config.api_key_env} is empty")
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are the execution agent in a BFCL multi-turn function-calling "
                    "evaluation. Use the provided tools to satisfy the current user "
                    "request. Call tools with valid JSON arguments. When the turn is "
                    "complete, return a concise final response. Do not invent tool "
                    "results."
                ),
            }
        ]

    def run_turn(
        self,
        prepared: Any,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        del continuation  # retries are handled by the model's tool loop per turn
        if memory_text:
            self.messages.append(
                {
                    "role": "system",
                    "content": memory_text,
                }
            )
        self.messages.extend(
            {
                "role": message.get("role", "user"),
                "content": message.get("content", ""),
            }
            for message in prepared.messages
        )
        tools, name_map = _chat_tools(prepared.functions)
        output = AgentTurnOutput()
        limit = max(1, max_query_steps or self.config.max_steps_per_turn + 1)
        for _ in range(limit):
            output.query_steps += 1
            try:
                response, latency = self._complete(self.messages, tools)
            except Exception as exc:
                output.raw_responses.append(
                    {"error": "model_request_failed", "detail": str(exc)}
                )
                output.query_latency_seconds += 0.0
                output.force_quit = True
                break
            output.query_latency_seconds += latency
            message = response.get("choices", [{}])[0].get("message", {})
            usage = response.get("usage", {}) or {}
            output.input_tokens += int(
                usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
            )
            output.output_tokens += int(
                usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
            )
            output.raw_responses.append(message)
            calls, tool_call_payloads = _parse_tool_calls(message, name_map)
            assistant_message = {
                "role": "assistant",
                "content": message.get("content"),
            }
            if tool_call_payloads:
                assistant_message["tool_calls"] = tool_call_payloads
            self.messages.append(assistant_message)
            if not calls:
                break
            call_strings = [item.to_execution_string() for item in calls]
            results = executor(call_strings)
            output.call_steps.append(call_strings)
            output.result_steps.append(results)
            for item, result in zip(calls, results):
                tool_call_id = item.call_id
                if tool_call_id:
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": result,
                        }
                    )
                else:
                    self.messages.append(
                        {"role": "user", "content": f"Tool result: {result}"}
                    )
        else:
            output.force_quit = True
        return output

    def _complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], float]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        # Some GPT-5 deployments reject the legacy temperature parameter.
        # Keep it for 4o-compatible execution, but let GPT-5 use its service
        # default so the same config works across OpenAI-compatible gateways.
        if not self.config.model.lower().startswith("gpt-5"):
            payload["temperature"] = self.config.temperature
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            started = time.monotonic()
            try:
                with urllib.request.urlopen(
                    request, timeout=self.config.timeout_seconds
                ) as response:
                    result = json.loads(response.read().decode("utf-8"))
                return result, time.monotonic() - started
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt + 1 >= self.config.max_retries:
                    raise last_error from exc
            except urllib.error.URLError as exc:
                last_error = exc
                if attempt + 1 >= self.config.max_retries:
                    raise
            time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Chat request failed: {last_error}")


@dataclass
class _ToolCall:
    name: str
    kwargs: dict[str, Any]
    args: list[Any] = field(default_factory=list)
    call_id: str | None = None

    def to_execution_string(self) -> str:
        positional = [repr(value) for value in self.args]
        named = [f"{key}={value!r}" for key, value in self.kwargs.items()]
        return f"{self.name}({','.join([*positional, *named])})"


def _chat_tools(functions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    tools = []
    name_map: dict[str, str] = {}
    for function in functions:
        original = str(function["name"])
        sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", original)
        name_map[sanitized] = original
        parameters = _normalize_schema(
            function.get("parameters", {"type": "dict", "properties": {}})
        )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": sanitized,
                    "description": function.get("description", ""),
                    "parameters": parameters,
                },
            }
        )
    return tools, name_map


def _normalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    output = dict(schema)
    mapping = {
        "dict": "object",
        "object": "object",
        "array": "array",
        "list": "array",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "bool": "boolean",
        "boolean": "boolean",
        "str": "string",
        "string": "string",
    }
    output["type"] = mapping.get(str(output.get("type", "object")), "string")
    if output["type"] == "object":
        output["properties"] = {
            str(key): _normalize_schema(value)
            for key, value in output.get("properties", {}).items()
        }
        if not output["properties"]:
            output.setdefault("additionalProperties", True)
    elif output["type"] == "array":
        output["items"] = _normalize_schema(output.get("items", {"type": "string"}))
    return output


def _parse_tool_calls(
    message: dict[str, Any], name_map: dict[str, str]
) -> tuple[list[_ToolCall], list[dict[str, Any]]]:
    calls: list[_ToolCall] = []
    payloads = []
    for raw in message.get("tool_calls") or []:
        function = raw.get("function", {})
        name = str(function.get("name", ""))
        try:
            kwargs = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            kwargs = {}
        if not isinstance(kwargs, dict):
            kwargs = {}
        calls.append(
            _ToolCall(
                name=name_map.get(name, name),
                kwargs=kwargs,
                call_id=raw.get("id"),
            )
        )
        payloads.append(raw)
    if calls:
        return calls, payloads
    content = message.get("content") or ""
    return _parse_text_calls(str(content), name_map), []


def _parse_text_calls(content: str, name_map: dict[str, str]) -> list[_ToolCall]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[\w-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[(.*)\]", text, flags=re.DOTALL)
    candidates = [match.group(0)] if match else [text]
    for candidate in candidates:
        try:
            parsed = ast.parse(candidate, mode="eval").body
        except (SyntaxError, ValueError):
            continue
        items = parsed.elts if isinstance(parsed, (ast.List, ast.Tuple)) else [parsed]
        output: list[_ToolCall] = []
        for item in items:
            if not isinstance(item, ast.Call) or not isinstance(item.func, ast.Name):
                continue
            try:
                args = [ast.literal_eval(arg) for arg in item.args]
                kwargs = {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in item.keywords
                    if keyword.arg is not None
                }
            except (SyntaxError, ValueError, TypeError):
                continue
            output.append(
                _ToolCall(
                    name=name_map.get(item.func.id, item.func.id),
                    args=args,
                    kwargs=kwargs,
                )
            )
        if output:
            return output
    return []


def build_agent(case: Any, config: AgentConfig) -> Any:
    return OpenAICompatibleToolAgent(case, config)
