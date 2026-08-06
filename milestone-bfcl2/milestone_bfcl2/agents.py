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
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> tuple[dict[str, Any], float]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "store": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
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


class OpenAICompatiblePromptAgent(OpenAICompatibleToolAgent):
    """Prompt-mode agent that follows BFCL's OpenAI prompting path exactly.

    BFCL's prompt evaluator embeds the default function-calling instructions
    and function JSON documents in the first system message.  A model signals
    that it must wait for a missing parameter/function by returning ordinary
    text, which fails to decode into a call and therefore becomes an empty
    call step.  This distinction is essential for ``miss_param`` and
    ``miss_func``.
    """

    def __init__(self, case: Any, config: AgentConfig):
        self.case = case
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.api_key = os.getenv(config.api_key_env, "")
        if not self.api_key:
            raise ValueError(f"Environment variable {config.api_key_env} is empty")
        self.messages: list[dict[str, Any]] = []
        self._initialized = False

    @staticmethod
    def _official_prompting_components():
        from bfcl_eval.constants.default_prompts import (
            DEFAULT_SYSTEM_PROMPT_FORMAT,
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING,
            OUTPUT_FORMAT_MAPPING,
            PARAM_TYPE_MAPPING,
            PROMPT_STYLE_TEMPLATES,
            PROMPT_TEMPLATE_MAPPING,
        )

        # The upstream helper module imports optional Java tree-sitter
        # dependencies even though this Python multi-turn path does not use
        # them. Keep the following two helpers byte-for-byte equivalent in
        # behavior to its default Python prompting path, while depending only
        # on BFCL's prompt constants.
        def formulate_system_prompt(
            format_sensitivity_config: str, functions: list[dict[str, Any]]
        ) -> str:
            del format_sensitivity_config  # Stage-2 uses BFCL's default format.
            style = PROMPT_STYLE_TEMPLATES["classic"]
            tool_call_format = style["tool_call_no_tag"].format(
                output_format=OUTPUT_FORMAT_MAPPING["python"],
                param_types=PARAM_TYPE_MAPPING["python"],
            )
            return PROMPT_TEMPLATE_MAPPING["plaintext"].format(
                persona=style["persona"],
                task=style["task"],
                tool_call_format=tool_call_format,
                multiturn_behavior=style["multiturn_behavior"],
                available_tools=style["available_tools"].format(
                    format="json",
                    functions=json.dumps(functions, indent=4),
                ),
            )

        def literal(node: ast.AST) -> Any:
            if isinstance(node, ast.Name) and node.id in {"True", "False", "None"}:
                return {"True": True, "False": False, "None": None}[node.id]
            return ast.literal_eval(node)

        def call_name(node: ast.AST) -> str:
            parts = []
            while isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            if not isinstance(node, ast.Name):
                raise ValueError("Unsupported function expression")
            parts.append(node.id)
            return ".".join(reversed(parts))

        def default_decode_execute_prompting(
            result: str, has_tool_call_tag: bool = False
        ) -> list[str]:
            if has_tool_call_tag:
                raise ValueError("The default BFCL prompt format has no tool-call tag.")
            text = result.strip("`\n ")
            if not text.startswith("["):
                text = "[" + text
            if not text.endswith("]"):
                text = text + "]"
            body = ast.parse(text, mode="eval").body
            nodes = [body] if isinstance(body, ast.Call) else body.elts
            output = []
            for node in nodes:
                if not isinstance(node, ast.Call):
                    raise ValueError("Prompt output contains a non-call item")
                kwargs = {
                    keyword.arg: literal(keyword.value)
                    for keyword in node.keywords
                    if keyword.arg is not None
                }
                args = ", ".join(
                    f"{key}={value!r}" for key, value in kwargs.items()
                )
                output.append(f"{call_name(node.func)}({args})")
            return output

        def format_execution_results_prompting(
            _inference_data: dict[str, Any],
            execution_results: list[str],
            model_response_data: dict[str, Any],
        ) -> str:
            tool_results = []
            for execution_result, decoded_response in zip(
                execution_results,
                model_response_data["model_responses_decoded"],
            ):
                tool_results.append(
                    {
                        "role": "tool",
                        "name": decoded_response,
                        "content": execution_result,
                    }
                )
            return repr(tool_results)

        return (
            DEFAULT_SYSTEM_PROMPT_FORMAT,
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING,
            default_decode_execute_prompting,
            format_execution_results_prompting,
            formulate_system_prompt,
        )

    def _add_first_turn(
        self,
        prepared: Any,
        formulate_system_prompt: Callable[[str, list[dict[str, Any]]], str],
        prompt_format: str,
    ) -> None:
        system_prompt = formulate_system_prompt(prompt_format, prepared.functions)
        messages = list(prepared.messages)
        if messages and messages[0].get("role") == "system":
            self.messages.append(
                {
                    "role": "system",
                    "content": system_prompt + "\n\n" + str(messages[0].get("content", "")),
                }
            )
            self.messages.extend(messages[1:])
        else:
            self.messages.append({"role": "system", "content": system_prompt})
            self.messages.extend(messages)
        self._initialized = True

    def run_turn(
        self,
        prepared: Any,
        memory_text: str | None,
        executor: Callable[[list[str]], list[str]],
        *,
        max_query_steps: int | None = None,
        continuation: bool = False,
    ) -> AgentTurnOutput:
        del continuation
        (
            prompt_format,
            additional_function_prompt,
            decode_execute,
            format_execution_results,
            formulate_system_prompt,
        ) = self._official_prompting_components()
        if not self._initialized:
            self._add_first_turn(prepared, formulate_system_prompt, prompt_format)
        else:
            supplemented_functions = list(
                getattr(prepared, "supplemented_functions", []) or []
            )
            if supplemented_functions:
                # This is BFCL's prompt-mode miss-function behavior. The
                # original system prompt cannot be replaced mid-conversation,
                # so the held-out docs are delivered in a user message.
                self.messages.append(
                    {
                        "role": "user",
                        "content": additional_function_prompt.format(
                            functions=supplemented_functions
                        ),
                    }
                )
            else:
                self.messages.extend(prepared.messages)
        if memory_text:
            self.messages.append({"role": "system", "content": memory_text})

        output = AgentTurnOutput()
        limit = max(1, max_query_steps or self.config.max_steps_per_turn + 1)
        for _ in range(limit):
            output.query_steps += 1
            try:
                response, latency = self._complete(self.messages, None)
            except Exception as exc:
                output.raw_responses.append(
                    {"error": "model_request_failed", "detail": str(exc)}
                )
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
            text = str(message.get("content") or "")
            output.raw_responses.append(text)
            # BFCL first records the assistant text. A natural-language
            # clarification consequently becomes a legal empty-call turn.
            self.messages.append({"role": "assistant", "content": text})
            try:
                call_strings = decode_execute(text, has_tool_call_tag=False)
            except Exception:
                break
            if not call_strings:
                break
            results = executor(call_strings)
            output.call_steps.append(call_strings)
            output.result_steps.append(results)
            self.messages.append(
                {
                    "role": "user",
                    "content": format_execution_results(
                        {},
                        results,
                        {"model_responses_decoded": call_strings},
                    ),
                }
            )
        else:
            output.force_quit = True
        return output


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
    if config.provider == "openai_chat_prompt":
        return OpenAICompatiblePromptAgent(case, config)
    return OpenAICompatibleToolAgent(case, config)
