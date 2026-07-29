#!/usr/bin/env python3
"""
Custom BFCL v4 multi-turn evaluator.

This script follows the BFCL multi-turn source flow, but it does not call the
official BFCL generate/evaluate scripts or import their model handlers/checkers.
It implements its own:

  - dataset and function-doc loading
  - missed-function holdout handling
  - multi-turn model loop
  - function-call parsing
  - backend tool execution
  - state and response checks
  - CSV/Markdown/SVG/optional PNG summary rendering

Examples:
  # Free local smoke test if Ollama has qwen2.5:3b.
  python3 scripts/evaluate_bfcl_multi_turn.py

  # Full GPT-4o-mini function-calling evaluation after setting OPENAI_API_KEY.
  OPENAI_API_KEY=... python3 scripts/evaluate_bfcl_multi_turn.py \
    --model gpt-4o-mini-FC \
    --sample-size 0
"""

from __future__ import annotations

import argparse
import ast
import csv
import html
import importlib
import inspect
import json
import os
import re
import ssl
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "bfcl_eval" / "data"
FUNC_DOC_DIR = DATA_DIR / "multi_turn_func_doc"
ANSWER_DIR = DATA_DIR / "possible_answer"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "bfcl_multi_turn_runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VERSION_PREFIX = "BFCL_v4"
MAX_STEPS_PER_TURN = 20
PRINT_LOCK = threading.Lock()

MULTI_TURN_CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]

CATEGORY_LABELS = {
    "multi_turn_base": "Base",
    "multi_turn_miss_func": "Miss Func",
    "multi_turn_miss_param": "Miss Param",
    "multi_turn_long_context": "Long Context",
}

SUMMARY_COLUMNS = [
    "Model",
    "Overall Acc",
    "Base",
    "Miss Func",
    "Miss Param",
    "Long Context",
]

FUNC_DOC_FILE_BY_CLASS = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
    "WebSearchAPI": "web_search.json",
    "MemoryAPI_kv": "memory_kv.json",
    "MemoryAPI_vector": "memory_vector.json",
    "MemoryAPI_rec_sum": "memory_rec_sum.json",
}

BACKEND_MODULE_BY_CLASS = {
    "GorillaFileSystem": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system",
    "MathAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.math_api",
    "MessageAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.message_api",
    "TwitterAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.posting_api",
    "TicketAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.ticket_api",
    "TradingBot": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.trading_bot",
    "TravelAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.travel_booking",
    "VehicleControlAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.vehicle_control",
    "WebSearchAPI": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.web_search",
    "MemoryAPI_kv": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.memory_kv",
    "MemoryAPI_vector": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.memory_vector",
    "MemoryAPI_rec_sum": "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.memory_rec_sum",
}

STATELESS_CLASSES = {"MathAPI"}
OMIT_STATE_LOG_CLASSES = {
    "MemoryAPI_kv",
    "MemoryAPI_vector",
    "MemoryAPI_rec_sum",
    "WebSearchAPI",
}

ADDITIONAL_FUNCTION_PROMPT = (
    "You now have access to additional function(s) that were previously hidden. "
    "Continue solving the user's request using the newly available function(s)."
)


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    display_name: str
    backend: str
    is_fc: bool


@dataclass
class ToolCall:
    name: str
    args: list[Any]
    kwargs: dict[str, Any]
    call_id: str | None = None

    def to_execution_string(self) -> str:
        values = [repr(arg) for arg in self.args]
        values.extend(f"{key}={repr(value)}" for key, value in self.kwargs.items())
        return f"{self.name}({','.join(values)})"


@dataclass
class ModelStep:
    raw: Any
    calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    latency: float = 0.0
    assistant_history: Any = None


MODEL_SPECS = {
    "ollama:qwen2.5:3b": ModelSpec(
        model_name="qwen2.5:3b",
        display_name="Ollama qwen2.5:3b (Prompt)",
        backend="ollama-prompt",
        is_fc=False,
    ),
    "ollama:qwen2.5:14b": ModelSpec(
        model_name="qwen2.5:14b",
        display_name="Ollama qwen2.5:14b (Prompt)",
        backend="ollama-prompt",
        is_fc=False,
    ),
    "gorilla-openfunctions-v2": ModelSpec(
        model_name="gorilla-openfunctions-v2",
        display_name="Gorilla-OpenFunctions-v2 (FC)",
        backend="gorilla",
        is_fc=True,
    ),
    "gpt-4o-mini-FC": ModelSpec(
        model_name="gpt-4o-mini",
        display_name="GPT-4o-mini (FC)",
        backend="openai-chat-fc",
        is_fc=True,
    ),
    "gpt-4o-mini": ModelSpec(
        model_name="gpt-4o-mini",
        display_name="GPT-4o-mini (Prompt)",
        backend="openai-chat-prompt",
        is_fc=False,
    ),
    "gpt-4o-mini-2024-07-18-FC": ModelSpec(
        model_name="gpt-4o-mini-2024-07-18",
        display_name="GPT-4o-mini-2024-07-18 (FC)",
        backend="openai-chat-fc",
        is_fc=True,
    ),
    "gpt-4o-mini-2024-07-18": ModelSpec(
        model_name="gpt-4o-mini-2024-07-18",
        display_name="GPT-4o-mini-2024-07-18 (Prompt)",
        backend="openai-chat-prompt",
        is_fc=False,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Custom BFCL v4 multi-turn evaluator for Overall/Base/Miss Func/Miss Param/Long Context."
    )
    parser.add_argument(
        "--model",
        default="ollama:qwen2.5:3b",
        choices=sorted(MODEL_SPECS),
        help="Model id. Suffix -FC means native function-calling mode; no -FC means prompt mode when registered.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1,
        help="Cases per category. Use 0 for the full multi-turn suite.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        metavar="CATEGORY:ID",
        help="Run an exact id, e.g. multi_turn_base:multi_turn_base_0. Can be repeated.",
    )
    parser.add_argument("--temperature", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--include-input-log", action="store_true")
    parser.add_argument("--exclude-state-log", action="store_true")
    parser.add_argument(
        "--parallel",
        type=int,
        default=int(os.getenv("BFCL_PARALLEL", "1")),
        help="Number of cases to run concurrently. Use 3-5 for API runs if rate limits allow.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Write raw results and checkpoint summaries every N completed cases. Use 0 to disable mid-run checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing run directory by loading completed raw_results and skipping those cases.",
    )
    parser.add_argument(
        "--show-steps",
        action="store_true",
        help="Print every turn/step. By default parallel runs only print case-level progress.",
    )
    parser.add_argument("--ollama-base-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--ollama-num-ctx", type=int, default=8192)
    return parser.parse_args()


def load_env_file(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        pass

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return str(value)


def log(message: str = "") -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(json_safe(entry), ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def load_existing_results(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    results = {}
    for category in MULTI_TURN_CATEGORIES:
        path = run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json"
        if path.exists():
            results[category] = read_jsonl(path)
        else:
            results[category] = []
    return results


def count_completed_results(results_by_category: dict[str, list[dict[str, Any]]]) -> int:
    return sum(len(results_by_category.get(category, [])) for category in MULTI_TURN_CATEGORIES)


def validate_existing_run(run_dir: Path, args: argparse.Namespace, mode: str) -> tuple[dict[str, list[dict[str, Any]]], int]:
    checkpoint = read_json_file(run_dir / "checkpoint.json")
    if checkpoint:
        existing_model = checkpoint.get("model")
        existing_mode = checkpoint.get("mode")
        if existing_model and existing_model != args.model:
            raise SystemExit(
                f"Run directory already belongs to model `{existing_model}`. "
                "Use a new --run-name for a different model."
            )
        if existing_mode and existing_mode != mode:
            raise SystemExit(
                f"Run directory already has mode `{existing_mode}`, but this command is `{mode}`. "
                "Use a new --run-name for a different selection."
            )

    results_by_category = load_existing_results(run_dir)
    completed = count_completed_results(results_by_category)
    has_final_summary = (run_dir / "summary.json").exists()
    if completed == 0 and not has_final_summary:
        log(f"Reusing existing empty run directory: {run_dir}")
        return results_by_category, completed
    if args.resume:
        log(f"Resuming existing run directory: {run_dir} ({completed} completed case(s))")
        return results_by_category, completed
    raise SystemExit(
        f"Run directory already exists and has {completed} completed case(s): {run_dir}\n"
        "Use --resume to continue it, or choose a new --run-name."
    )


def load_function_docs(class_names: list[str]) -> list[dict[str, Any]]:
    docs = []
    for class_name in class_names:
        doc_file = FUNC_DOC_FILE_BY_CLASS[class_name]
        docs.extend(read_jsonl(FUNC_DOC_DIR / doc_file))
    return docs


def add_python_hint(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hinted = deepcopy(functions)
    suffix = " Note that the provided function is in Python 3 syntax."
    for func in hinted:
        if suffix not in func.get("description", ""):
            func["description"] = func.get("description", "") + suffix
    return hinted


def attach_function_docs(entry: dict[str, Any]) -> dict[str, Any]:
    entry = deepcopy(entry)
    functions = add_python_hint(load_function_docs(entry["involved_classes"]))
    if "missed_function" not in entry:
        entry["function"] = functions
        return entry

    remaining = []
    holdouts: dict[str, list[dict[str, Any]]] = {
        str(turn): [] for turn in entry["missed_function"]
    }
    for func_doc in functions:
        held = False
        for turn, names in entry["missed_function"].items():
            if func_doc["name"] in names:
                holdouts[str(turn)].append(func_doc)
                held = True
                break
        if not held:
            remaining.append(func_doc)

    entry["function"] = remaining
    entry["missed_function"] = holdouts
    return entry


def load_category_entries(category: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{VERSION_PREFIX}_{category}.json"
    return [attach_function_docs(entry) for entry in read_jsonl(path)]


def load_category_answers(category: str) -> dict[str, dict[str, Any]]:
    path = ANSWER_DIR / f"{VERSION_PREFIX}_{category}.json"
    return {entry["id"]: entry for entry in read_jsonl(path)}


def parse_case_ids(raw_case_ids: list[str]) -> dict[str, set[str]]:
    selected: dict[str, set[str]] = {}
    for raw in raw_case_ids:
        if ":" not in raw:
            raise SystemExit(f"Invalid --case-id `{raw}`. Expected CATEGORY:ID.")
        category, case_id = raw.split(":", 1)
        if category not in MULTI_TURN_CATEGORIES:
            raise SystemExit(
                f"Invalid category `{category}`. Use one of {', '.join(MULTI_TURN_CATEGORIES)}."
            )
        selected.setdefault(category, set()).add(case_id)
    return selected


def select_entries(sample_size: int, case_ids: dict[str, set[str]]) -> dict[str, list[dict[str, Any]]]:
    selected = {}
    for category in MULTI_TURN_CATEGORIES:
        entries = load_category_entries(category)
        if case_ids:
            wanted = case_ids.get(category, set())
            chosen = [entry for entry in entries if entry["id"] in wanted]
            missing = wanted - {entry["id"] for entry in chosen}
            if missing:
                raise SystemExit(f"{category} missing requested ids: {', '.join(sorted(missing))}")
        elif sample_size > 0:
            chosen = entries[:sample_size]
        else:
            chosen = entries
        selected[category] = chosen
    return selected


def http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: int = 600,
    max_retries: int = 3,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    context = ssl.create_default_context()
    last_error: Exception | None = None
    for attempt in range(max(1, max_retries)):
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout, context=context
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(
                f"HTTP {exc.code} from {url}: {body}"
            )
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt + 1 >= max_retries:
                raise last_error from exc
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt + 1 >= max_retries:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(
        f"Request failed after {max_retries} attempts: {last_error}"
    ) from last_error


def openai_schema_type(type_name: str) -> str:
    mapping = {
        "dict": "object",
        "object": "object",
        "array": "array",
        "list": "array",
        "Array": "array",
        "integer": "integer",
        "int": "integer",
        "float": "number",
        "number": "number",
        "boolean": "boolean",
        "bool": "boolean",
        "string": "string",
        "str": "string",
    }
    return mapping.get(type_name, "string")


def normalize_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    schema = deepcopy(schema)
    schema["type"] = openai_schema_type(schema.get("type", "object"))
    if schema["type"] == "object":
        props = schema.get("properties", {})
        schema["properties"] = {
            key: normalize_json_schema(value) for key, value in props.items()
        }
        if not schema["properties"]:
            schema.setdefault("additionalProperties", True)
    if schema["type"] == "array":
        items = schema.get("items")
        schema["items"] = normalize_json_schema(items if isinstance(items, dict) else {"type": "string"})
    return schema


def to_openai_tools(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = []
    for func in functions:
        parameters = normalize_json_schema(func.get("parameters", {"type": "dict", "properties": {}}))
        tools.append(
            {
                "type": "function",
                "name": re.sub(r"[^a-zA-Z0-9_-]", "_", func["name"]),
                "description": func.get("description", ""),
                "parameters": parameters,
            }
        )
    return tools


def to_openai_chat_tools(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = []
    for func in functions:
        parameters = normalize_json_schema(func.get("parameters", {"type": "dict", "properties": {}}))
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": re.sub(r"[^a-zA-Z0-9_-]", "_", func["name"]),
                    "description": func.get("description", ""),
                    "parameters": parameters,
                },
            }
        )
    return tools


def prompt_for_functions(functions: list[dict[str, Any]]) -> str:
    docs = []
    for func in functions:
        docs.append(
            {
                "name": func["name"],
                "description": func.get("description", ""),
                "parameters": func.get("parameters", {}),
            }
        )
    return (
        "You are evaluating BFCL multi-turn function calling.\n"
        "When a tool call is needed, output only a Python list of function calls.\n"
        "Example: [cd(folder='document'), mkdir(dir_name='temp')]\n"
        "If no tool call is needed, output exactly []. Do not explain.\n\n"
        "Available functions:\n"
        f"{json.dumps(docs, ensure_ascii=False)}"
    )


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    tag_match = re.search(r"<TOOLCALL>(.*?)</TOOLCALL>", text, flags=re.DOTALL)
    if tag_match:
        return tag_match.group(1).strip()
    return text.strip()


def literal_from_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [literal_from_ast(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(literal_from_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return {
            literal_from_ast(k): literal_from_ast(v)
            for k, v in zip(node.keys, node.values)
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = literal_from_ast(node.operand)
        return -value
    if isinstance(node, ast.Name) and node.id in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[node.id]
    return ast.literal_eval(node)


def call_name_from_ast(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    raise ValueError(f"Unsupported function node: {ast.dump(node)}")


def tool_call_from_ast(node: ast.AST) -> ToolCall:
    if not isinstance(node, ast.Call):
        raise ValueError("Expected ast.Call")
    args = [literal_from_ast(arg) for arg in node.args]
    kwargs = {kw.arg: literal_from_ast(kw.value) for kw in node.keywords if kw.arg}
    return ToolCall(name=call_name_from_ast(node.func), args=args, kwargs=kwargs)


def parse_tool_calls_from_text(text: str) -> list[ToolCall]:
    text = strip_code_fences(text)
    candidates = [text]

    bracket_match = re.search(r"\[(.*)\]", text, flags=re.DOTALL)
    if bracket_match:
        candidates.insert(0, "[" + bracket_match.group(1) + "]")

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            parsed = ast.parse(candidate, mode="eval").body
            if isinstance(parsed, ast.List):
                return [tool_call_from_ast(elt) for elt in parsed.elts if isinstance(elt, ast.Call)]
            if isinstance(parsed, ast.Call):
                return [tool_call_from_ast(parsed)]
        except Exception:
            continue
    return []


def parse_ground_truth_call(call_text: str) -> ToolCall:
    node = ast.parse(call_text, mode="eval").body
    return tool_call_from_ast(node)


def is_empty_call_list(calls: list[ToolCall]) -> bool:
    return len(calls) == 0


class CustomModelClient:
    def __init__(self, model_id: str, temperature: float, ollama_base_url: str, ollama_num_ctx: int):
        self.model_id = model_id
        self.spec = MODEL_SPECS[model_id]
        self.temperature = temperature
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_num_ctx = ollama_num_ctx
        self._openai_client = None

    def initial_context(self, functions: list[dict[str, Any]]) -> dict[str, Any]:
        if self.spec.backend == "openai-responses":
            return {"input": [], "tools": to_openai_tools(functions)}
        if self.spec.backend == "openai-chat-fc":
            return {"messages": [], "tools": to_openai_chat_tools(functions)}
        if self.spec.backend == "openai-prompt":
            return {
                "input": [
                    {
                        "role": "developer",
                        "content": prompt_for_functions(functions),
                    }
                ]
            }
        if self.spec.backend == "openai-chat-prompt":
            return {"messages": [{"role": "system", "content": prompt_for_functions(functions)}]}
        if self.spec.backend == "gorilla":
            return {"messages": [], "functions": functions}
        return {"messages": [{"role": "system", "content": prompt_for_functions(functions)}]}

    def update_functions(self, context: dict[str, Any], functions: list[dict[str, Any]]) -> None:
        if self.spec.backend == "openai-responses":
            context["tools"] = to_openai_tools(functions)
        elif self.spec.backend == "openai-chat-fc":
            context["tools"] = to_openai_chat_tools(functions)
        elif self.spec.backend == "openai-prompt":
            context["input"][0] = {
                "role": "developer",
                "content": prompt_for_functions(functions),
            }
        elif self.spec.backend == "openai-chat-prompt":
            context["messages"][0] = {"role": "system", "content": prompt_for_functions(functions)}
        elif self.spec.backend == "gorilla":
            context["functions"] = functions
        else:
            context["messages"][0] = {"role": "system", "content": prompt_for_functions(functions)}

    def add_user_messages(self, context: dict[str, Any], messages: list[dict[str, str]]) -> None:
        if self.spec.backend in {"openai-responses", "openai-prompt"}:
            for message in messages:
                role = "developer" if message["role"] == "system" else message["role"]
                context["input"].append({"role": role, "content": message["content"]})
        elif self.spec.backend in {"openai-chat-fc", "openai-chat-prompt"}:
            for message in messages:
                role = "system" if message["role"] == "system" else message["role"]
                context["messages"].append({"role": role, "content": message["content"]})
        else:
            context["messages"].extend(messages)

    def add_assistant_and_tools(self, context: dict[str, Any], step: ModelStep, outputs: list[str]) -> None:
        if self.spec.backend == "openai-responses":
            if step.assistant_history:
                context["input"].extend(step.assistant_history)
            for call, output in zip(step.calls, outputs):
                if call.call_id:
                    context["input"].append(
                        {
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": output,
                        }
            )
            return

        if self.spec.backend == "openai-chat-fc":
            assistant_message = {"role": "assistant", "content": step.assistant_history.get("content")}
            if step.assistant_history.get("tool_calls"):
                assistant_message["tool_calls"] = step.assistant_history["tool_calls"]
            context["messages"].append(assistant_message)
            for call, output in zip(step.calls, outputs):
                if call.call_id:
                    context["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": output,
                        }
                    )
            return

        if self.spec.backend == "openai-prompt":
            context["input"].append({"role": "assistant", "content": str(step.raw)})
            context["input"].append(
                {
                    "role": "user",
                    "content": "Tool execution results:\n"
                    + json.dumps(outputs, ensure_ascii=False)
                    + "\nContinue. Output only the next Python list of function calls, or [] if done.",
                }
            )
            return

        if self.spec.backend == "openai-chat-prompt":
            context["messages"].append({"role": "assistant", "content": str(step.raw)})
            context["messages"].append(
                {
                    "role": "user",
                    "content": "Tool execution results:\n"
                    + json.dumps(outputs, ensure_ascii=False)
                    + "\nContinue. Output only the next Python list of function calls, or [] if done.",
                }
            )
            return

        if self.spec.backend == "gorilla":
            context["messages"].append({"role": "assistant", "content": step.raw})
            for output in outputs:
                context["messages"].append({"role": "tool", "content": output})
            return

        context["messages"].append({"role": "assistant", "content": step.raw})
        context["messages"].append(
            {
                "role": "user",
                "content": "Tool execution results:\n"
                + json.dumps(outputs, ensure_ascii=False)
                + "\nContinue. Output only the next Python list of function calls, or [] if done.",
            }
        )

    def query(self, context: dict[str, Any]) -> ModelStep:
        if self.spec.backend == "openai-responses":
            return self._query_openai_responses(context)
        if self.spec.backend == "openai-chat-fc":
            return self._query_openai_chat_fc(context)
        if self.spec.backend == "openai-prompt":
            return self._query_openai_prompt(context)
        if self.spec.backend == "openai-chat-prompt":
            return self._query_openai_chat_prompt(context)
        if self.spec.backend == "gorilla":
            return self._query_gorilla(context)
        return self._query_ollama(context)

    def _query_openai_responses(self, context: dict[str, Any]) -> ModelStep:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set.")
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise SystemExit("Install the OpenAI SDK: python3 -m pip install openai>=1.86.0") from exc

        if self._openai_client is None:
            kwargs = {"api_key": os.getenv("OPENAI_API_KEY")}
            if os.getenv("OPENAI_BASE_URL"):
                kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
            self._openai_client = OpenAI(**kwargs)

        request = {
            "model": self.spec.model_name,
            "input": context["input"],
            "tools": context["tools"],
            "temperature": self.temperature,
            "store": False,
        }
        start = time.time()
        response = self._openai_client.responses.create(**request)
        latency = time.time() - start

        calls = []
        for item in response.output:
            if getattr(item, "type", None) == "function_call":
                try:
                    kwargs = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    kwargs = {}
                calls.append(ToolCall(name=item.name, args=[], kwargs=kwargs, call_id=item.call_id))

        raw = []
        for item in response.output:
            if hasattr(item, "model_dump"):
                raw.append(item.model_dump())
            else:
                raw.append(str(item))

        return ModelStep(
            raw=raw,
            calls=calls,
            input_tokens=getattr(response.usage, "input_tokens", 0),
            output_tokens=getattr(response.usage, "output_tokens", 0),
            latency=latency,
            assistant_history=list(response.output),
        )

    def _openai_chat_completion(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set.")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        start = time.time()
        response = http_post_json(
            f"{base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
            timeout=600,
        )
        return response, time.time() - start

    def _query_openai_chat_fc(self, context: dict[str, Any]) -> ModelStep:
        payload = {
            "model": self.spec.model_name,
            "messages": context["messages"],
            "tools": context["tools"],
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        response, latency = self._openai_chat_completion(payload)
        message = response.get("choices", [{}])[0].get("message", {})
        calls = []
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function", {})
            try:
                kwargs = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                kwargs = {}
            calls.append(
                ToolCall(
                    name=function.get("name", ""),
                    args=[],
                    kwargs=kwargs,
                    call_id=tool_call.get("id"),
                )
            )
        usage = response.get("usage", {})
        return ModelStep(
            raw=message,
            calls=calls,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency=latency,
            assistant_history=message,
        )

    def _query_openai_chat_prompt(self, context: dict[str, Any]) -> ModelStep:
        payload = {
            "model": self.spec.model_name,
            "messages": context["messages"],
            "temperature": self.temperature,
        }
        response, latency = self._openai_chat_completion(payload)
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content") or ""
        usage = response.get("usage", {})
        return ModelStep(
            raw=content,
            calls=parse_tool_calls_from_text(content),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency=latency,
        )

    def _query_openai_prompt(self, context: dict[str, Any]) -> ModelStep:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set.")
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise SystemExit("Install the OpenAI SDK: python3 -m pip install openai>=1.86.0") from exc

        if self._openai_client is None:
            kwargs = {"api_key": os.getenv("OPENAI_API_KEY")}
            if os.getenv("OPENAI_BASE_URL"):
                kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
            self._openai_client = OpenAI(**kwargs)

        request = {
            "model": self.spec.model_name,
            "input": context["input"],
            "temperature": self.temperature,
            "store": False,
        }
        start = time.time()
        response = self._openai_client.responses.create(**request)
        latency = time.time() - start
        content = response.output_text
        return ModelStep(
            raw=content,
            calls=parse_tool_calls_from_text(content),
            input_tokens=getattr(response.usage, "input_tokens", 0),
            output_tokens=getattr(response.usage, "output_tokens", 0),
            latency=latency,
        )

    def _query_gorilla(self, context: dict[str, Any]) -> ModelStep:
        payload = {
            "model": self.spec.model_name,
            "messages": context["messages"],
            "functions": context["functions"],
            "temperature": self.temperature,
        }
        start = time.time()
        response = http_post_json(
            "https://luigi.millennium.berkeley.edu:443/v1/chat/completions",
            payload,
            headers={"Authorization": "EMPTY"},
            timeout=120,
        )
        latency = time.time() - start
        content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = response.get("usage", {})
        return ModelStep(
            raw=content,
            calls=parse_tool_calls_from_text(content),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency=latency,
        )

    def _query_ollama(self, context: dict[str, Any]) -> ModelStep:
        payload = {
            "model": self.spec.model_name,
            "messages": context["messages"],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.ollama_num_ctx,
            },
        }
        start = time.time()
        response = http_post_json(f"{self.ollama_base_url}/api/chat", payload, timeout=600)
        latency = time.time() - start
        content = response.get("message", {}).get("content", "")
        return ModelStep(
            raw=content,
            calls=parse_tool_calls_from_text(content),
            input_tokens=response.get("prompt_eval_count", 0),
            output_tokens=response.get("eval_count", 0),
            latency=latency,
        )


def make_instances(entry: dict[str, Any]) -> dict[str, Any]:
    instances = {}
    long_context = "long_context" in entry["id"]
    initial_config = entry.get("initial_config", {})
    for class_name in entry["involved_classes"]:
        module_name = BACKEND_MODULE_BY_CLASS[class_name]
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"Cannot import backend class {class_name}: {exc}") from exc
        class_ = getattr(module, class_name)
        instance = class_()
        if class_name not in STATELESS_CLASSES:
            instance._load_scenario(deepcopy(initial_config.get(class_name, {})), long_context=long_context)
        instances[class_name] = instance
    return instances


def method_map(instances: dict[str, Any]) -> dict[str, Any]:
    mapping = {}
    for instance in instances.values():
        for name, method in inspect.getmembers(instance, predicate=inspect.ismethod):
            if not name.startswith("_"):
                mapping[name] = method
    return mapping


def execute_calls(calls: list[ToolCall], instances: dict[str, Any]) -> list[str]:
    mapping = method_map(instances)
    outputs = []
    for call in calls:
        method_name = call.name.split(".")[-1]
        method = mapping.get(method_name)
        if method is None:
            outputs.append(f"Error during execution: Unknown function {call.name}")
            continue
        try:
            value = method(*call.args, **call.kwargs)
            if isinstance(value, str):
                outputs.append(value)
            elif isinstance(value, dict):
                outputs.append(json.dumps(json_safe(value), ensure_ascii=False))
            else:
                outputs.append(str(json_safe(value)))
        except Exception as exc:
            outputs.append(f"Error during execution: {exc}")
    return outputs


def public_state(instance: Any) -> dict[str, Any]:
    return {
        key: json_safe(value)
        for key, value in vars(instance).items()
        if not key.startswith("_")
    }


def state_diff(model_instances: dict[str, Any], gt_instances: dict[str, Any]) -> dict[str, Any]:
    differences = {}
    for class_name, gt_instance in gt_instances.items():
        model_instance = model_instances[class_name]
        class_diff = {}
        for attr_name in vars(gt_instance):
            if attr_name.startswith("_"):
                continue
            model_value = getattr(model_instance, attr_name)
            gt_value = getattr(gt_instance, attr_name)
            if model_value != gt_value:
                class_diff[attr_name] = {
                    "model": json_safe(model_value),
                    "ground_truth": json_safe(gt_value),
                }
        if class_diff:
            differences[class_name] = class_diff
    return differences


def missing_unordered(required: list[str], observed: list[str]) -> list[str]:
    remaining = list(observed)
    missing = []
    for item in required:
        try:
            remaining.remove(item)
        except ValueError:
            missing.append(item)
    return missing


def format_messages_for_prompt(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages if m.get("content"))


def run_case(
    entry: dict[str, Any],
    client: CustomModelClient,
    include_input_log: bool,
    exclude_state_log: bool,
    show_steps: bool = True,
) -> dict[str, Any]:
    instances = make_instances(entry)
    functions = deepcopy(entry["function"])
    context = client.initial_context(functions)
    all_turns: list[list[list[str]]] = []
    raw_turns: list[list[Any]] = []
    token_in: list[list[int]] = []
    token_out: list[list[int]] = []
    latencies: list[list[float]] = []
    log: list[Any] = []

    if not exclude_state_log:
        log.append(
            {
                "role": "state_info",
                "content": {
                    cls: public_state(inst)
                    for cls, inst in instances.items()
                    if cls not in STATELESS_CLASSES and cls not in OMIT_STATE_LOG_CLASSES
                },
            }
        )

    for turn_idx, original_messages in enumerate(entry["question"]):
        messages = deepcopy(original_messages)
        if str(turn_idx) in entry.get("missed_function", {}):
            functions.extend(deepcopy(entry["missed_function"][str(turn_idx)]))
            client.update_functions(context, functions)
            if not messages:
                messages = [{"role": "user", "content": ADDITIONAL_FUNCTION_PROMPT}]

        if client.spec.backend == "ollama-prompt":
            client.add_user_messages(context, [{"role": "user", "content": format_messages_for_prompt(messages)}])
        else:
            client.add_user_messages(context, messages)

        turn_decoded: list[list[str]] = []
        turn_raw: list[Any] = []
        turn_in: list[int] = []
        turn_out: list[int] = []
        turn_latency: list[float] = []
        turn_log: dict[str, Any] = {"begin_of_turn_query": messages}

        for step_idx in range(MAX_STEPS_PER_TURN + 1):
            if show_steps:
                log("-" * 100)
                log(f"ID: {entry['id'].replace('multi_turn_', '')}, Turn: {turn_idx}, Step: {step_idx}")
            step = client.query(context)
            turn_raw.append(step.raw)
            turn_in.append(step.input_tokens)
            turn_out.append(step.output_tokens)
            turn_latency.append(step.latency)
            turn_log[f"step_{step_idx}"] = {
                "raw": json_safe(step.raw),
                "decoded": [call.to_execution_string() for call in step.calls],
            }
            if include_input_log:
                turn_log[f"step_{step_idx}"]["model_input"] = json_safe(context)

            if is_empty_call_list(step.calls):
                break

            outputs = execute_calls(step.calls, instances)
            turn_decoded.append([call.to_execution_string() for call in step.calls])
            turn_log[f"step_{step_idx}"]["tool_outputs"] = outputs
            client.add_assistant_and_tools(context, step, outputs)
        else:
            turn_log["force_quit"] = f"Exceeded {MAX_STEPS_PER_TURN} steps"

        all_turns.append(turn_decoded)
        raw_turns.append(turn_raw)
        token_in.append(turn_in)
        token_out.append(turn_out)
        latencies.append(turn_latency)
        log.append(turn_log)

        if not exclude_state_log:
            log.append(
                {
                    "role": "state_info",
                    "content": {
                        cls: public_state(inst)
                        for cls, inst in instances.items()
                        if cls not in STATELESS_CLASSES and cls not in OMIT_STATE_LOG_CLASSES
                    },
                }
            )

    return {
        "id": entry["id"],
        "result": all_turns,
        "raw_result": raw_turns,
        "input_token_count": token_in,
        "output_token_count": token_out,
        "latency": latencies,
        "inference_log": log,
    }


def calls_from_execution_strings(call_strings: list[str]) -> list[ToolCall]:
    return [parse_ground_truth_call(call_string) for call_string in call_strings]


def evaluate_case(entry: dict[str, Any], answer: dict[str, Any], result: dict[str, Any], model_id: str) -> dict[str, Any]:
    model_turns = result["result"]
    gt_turns = answer["ground_truth"]
    if not isinstance(model_turns, list):
        return {"valid": False, "error_type": "inference_error", "error_message": "Result is not a list."}
    if len(model_turns) != len(gt_turns):
        return {
            "valid": False,
            "error_type": "force_terminated",
            "error_message": f"Model has {len(model_turns)} turns; ground truth has {len(gt_turns)} turns.",
        }

    model_instances = make_instances(entry)
    gt_instances = make_instances(entry)
    all_model_outputs: list[str] = []
    execution_log = []

    for turn_idx, gt_call_strings in enumerate(gt_turns):
        turn_model_steps = model_turns[turn_idx]
        turn_model_outputs_uncombined = []
        turn_model_outputs = []

        for step_call_strings in turn_model_steps:
            calls = calls_from_execution_strings(step_call_strings)
            outputs = execute_calls(calls, model_instances)
            turn_model_outputs.extend(outputs)
            turn_model_outputs_uncombined.append(outputs)

        gt_calls = calls_from_execution_strings(gt_call_strings)
        gt_outputs = execute_calls(gt_calls, gt_instances)
        all_model_outputs.extend(turn_model_outputs)
        execution_log.append({"model": turn_model_outputs_uncombined, "ground_truth": gt_outputs})

        if gt_call_strings and not turn_model_steps:
            return {
                "valid": False,
                "error_type": "multi_turn:empty_turn_model_response",
                "error_message": f"Model response list is empty for turn {turn_idx}",
                "details": {"execution_result": execution_log},
            }

        if not gt_call_strings:
            continue

        diffs = state_diff(model_instances, gt_instances)
        if diffs:
            return {
                "valid": False,
                "error_type": "multi_turn:instance_state_mismatch",
                "error_message": "Model backend state does not match ground truth.",
                "details": {
                    "differences": diffs,
                    "execution_result": execution_log,
                },
            }

        missing = missing_unordered(gt_outputs, all_model_outputs)
        if missing:
            return {
                "valid": False,
                "error_type": "multi_turn:execution_response_mismatch",
                "error_message": f"Missing ground truth execution outputs for turn {turn_idx}.",
                "details": {
                    "missing_items": missing,
                    "model_response_including_previous_turns": all_model_outputs,
                    "ground_truth_response_current_turn": gt_outputs,
                    "execution_result": execution_log,
                },
            }

    return {"valid": True}


def evaluate_category(
    entries: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    model_id: str,
) -> dict[str, Any]:
    result_by_id = {entry["id"]: entry for entry in results}
    correct = 0
    failures = []
    for entry in entries:
        case_id = entry["id"]
        eval_result = evaluate_case(entry, answers[case_id], result_by_id[case_id], model_id)
        if eval_result["valid"]:
            correct += 1
        else:
            failures.append(
                {
                    "id": case_id,
                    **eval_result,
                    "model_result": result_by_id[case_id]["result"],
                    "raw_result": result_by_id[case_id].get("raw_result"),
                    "possible_answer": answers[case_id]["ground_truth"],
                }
            )
    total = len(entries)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else None,
        "failures": failures,
    }


def format_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def report_mode(sample_size: int, case_ids: dict[str, set[str]]) -> str:
    if case_ids:
        total = sum(len(ids) for ids in case_ids.values())
        return f"case_id={total} explicit case(s)"
    if sample_size == 0:
        return "full"
    return f"sample_size={sample_size} per category"


def chart_mode(mode: str) -> str:
    if mode == "full":
        return "Full BFCL multi-turn suite"
    if mode.startswith("sample_size="):
        count = mode.split("=", 1)[1].split(" ", 1)[0]
        return f"Smoke sample: {count} case(s) per category"
    return mode


def summary_rows(model_id: str, scores: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    overall = statistics.mean([(scores[cat]["accuracy"] or 0.0) for cat in MULTI_TURN_CATEGORIES])
    row = {
        "Model": MODEL_SPECS[model_id].display_name,
        "Overall Acc": format_pct(overall),
    }
    for category in MULTI_TURN_CATEGORIES:
        row[CATEGORY_LABELS[category]] = format_pct(scores[category]["accuracy"])
    return [row]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, str]], scores: dict[str, dict[str, Any]], model_id: str, mode: str) -> None:
    lines = [
        f"# BFCL Multi-turn Evaluation: {MODEL_SPECS[model_id].display_name}",
        "",
        f"- Model id: `{model_id}`",
        f"- Mode: `{mode}`",
        "- Evaluator: custom script, no official BFCL generate/evaluate script",
        "",
        "| " + " | ".join(SUMMARY_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(SUMMARY_COLUMNS)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[col] for col in SUMMARY_COLUMNS) + " |")
    lines.extend(["", "## Counts", "", "| Category | Correct | Total |", "| --- | ---: | ---: |"])
    for category in MULTI_TURN_CATEGORIES:
        lines.append(f"| {CATEGORY_LABELS[category]} | {scores[category]['correct']} | {scores[category]['total']} |")
    atomic_write_text(path, "\n".join(lines) + "\n")


def write_svg(path: Path, rows: list[dict[str, str]], scores: dict[str, dict[str, Any]], model_id: str, mode: str) -> None:
    width = 1280
    height = 502
    col_widths = [390, 150, 130, 150, 150, 170]
    x0 = 40
    y0 = 92
    table_w = sum(col_widths)
    header_h = 48
    row_h = 56
    mode = chart_mode(mode)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def text(x, y, content, size=18, weight=400, fill="#111827", anchor="start"):
        return (
            f'<text x="{x}" y="{y}" font-family="Inter, Segoe UI, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
            f"{html.escape(str(content))}</text>"
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        text(40, 44, "BFCL Multi-turn Evaluation", size=30, weight=700),
        text(40, 74, f"{MODEL_SPECS[model_id].display_name} · {mode} · {generated_at}", size=18, fill="#475569"),
        f'<rect x="{x0}" y="{y0}" width="{table_w}" height="{header_h + row_h * len(rows)}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>',
        f'<rect x="{x0}" y="{y0}" width="{table_w}" height="{header_h}" rx="10" fill="#0f172a"/>',
        f'<rect x="{x0}" y="{y0 + 24}" width="{table_w}" height="24" fill="#0f172a"/>',
    ]
    x = x0
    for idx, col in enumerate(SUMMARY_COLUMNS):
        parts.append(text(x + 16, y0 + 31, col, size=17, weight=700, fill="#ffffff"))
        if idx > 0:
            parts.append(f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{y0 + header_h + row_h * len(rows)}" stroke="#e2e8f0"/>')
        x += col_widths[idx]

    y = y0 + header_h
    for row in rows:
        parts.append(f'<rect x="{x0}" y="{y}" width="{table_w}" height="{row_h}" fill="#ffffff"/>')
        x = x0
        for idx, col in enumerate(SUMMARY_COLUMNS):
            parts.append(text(x + 16, y + 36, row[col], size=18, weight=600 if idx == 0 else 500))
            x += col_widths[idx]
        y += row_h

    y += 44
    parts.append(text(40, y, "Case Counts", size=24, weight=700))
    y += 20
    counts_x, counts_w = 40, 520
    counts_header_h, count_row_h = 40, 38
    parts.append(f'<rect x="{counts_x}" y="{y}" width="{counts_w}" height="{counts_header_h + count_row_h * 4}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'<rect x="{counts_x}" y="{y}" width="{counts_w}" height="{counts_header_h}" rx="10" fill="#e2e8f0"/>')
    parts.append(text(counts_x + 16, y + 27, "Category", size=16, weight=700))
    parts.append(text(counts_x + 330, y + 27, "Correct", size=16, weight=700))
    parts.append(text(counts_x + 430, y + 27, "Total", size=16, weight=700))
    y += counts_header_h
    for category in MULTI_TURN_CATEGORIES:
        parts.append(text(counts_x + 16, y + 25, CATEGORY_LABELS[category], size=16))
        parts.append(text(counts_x + 350, y + 25, scores[category]["correct"], size=16, anchor="middle"))
        parts.append(text(counts_x + 448, y + 25, scores[category]["total"], size=16, anchor="middle"))
        parts.append(f'<line x1="{counts_x}" y1="{y + count_row_h}" x2="{counts_x + counts_w}" y2="{y + count_row_h}" stroke="#e2e8f0"/>')
        y += count_row_h
    parts.append("</svg>")
    atomic_write_text(path, "\n".join(parts))


def write_png_if_possible(path: Path, rows: list[dict[str, str]], scores: dict[str, dict[str, Any]], model_id: str, mode: str) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ModuleNotFoundError:
        return False

    width, height = 1280, 520
    image = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    bold_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

    def font(size: int, bold: bool = False):
        candidate = bold_path if bold else font_path
        return ImageFont.truetype(str(candidate), size) if candidate.exists() else ImageFont.load_default()

    draw.text((40, 20), "BFCL Multi-turn Evaluation", fill="#111827", font=font(30, True))
    mode = chart_mode(mode)
    draw.text((40, 56), f"{MODEL_SPECS[model_id].display_name} · {mode} · {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fill="#475569", font=font(18))

    x0, y0 = 40, 92
    col_widths = [390, 150, 130, 150, 150, 170]
    header_h, row_h = 48, 56
    table_w = sum(col_widths)
    draw.rounded_rectangle((x0, y0, x0 + table_w, y0 + header_h + row_h * len(rows)), radius=10, fill="#ffffff", outline="#cbd5e1")
    draw.rounded_rectangle((x0, y0, x0 + table_w, y0 + header_h), radius=10, fill="#0f172a")
    draw.rectangle((x0, y0 + 24, x0 + table_w, y0 + header_h), fill="#0f172a")
    x = x0
    for idx, col in enumerate(SUMMARY_COLUMNS):
        draw.text((x + 16, y0 + 14), col, fill="#ffffff", font=font(17, True))
        if idx > 0:
            draw.line((x, y0, x, y0 + header_h + row_h * len(rows)), fill="#e2e8f0")
        x += col_widths[idx]
    y = y0 + header_h
    for row in rows:
        x = x0
        for idx, col in enumerate(SUMMARY_COLUMNS):
            draw.text((x + 16, y + 17), row[col], fill="#111827", font=font(18, idx == 0))
            x += col_widths[idx]
        y += row_h

    y += 44
    draw.text((40, y), "Case Counts", fill="#111827", font=font(24, True))
    y += 36
    counts_x, counts_w = 40, 520
    counts_header_h, count_row_h = 40, 38
    draw.rounded_rectangle((counts_x, y, counts_x + counts_w, y + counts_header_h + count_row_h * 4), radius=10, fill="#ffffff", outline="#cbd5e1")
    draw.rounded_rectangle((counts_x, y, counts_x + counts_w, y + counts_header_h), radius=10, fill="#e2e8f0")
    draw.text((counts_x + 16, y + 10), "Category", fill="#111827", font=font(16, True))
    draw.text((counts_x + 330, y + 10), "Correct", fill="#111827", font=font(16, True))
    draw.text((counts_x + 430, y + 10), "Total", fill="#111827", font=font(16, True))
    y += counts_header_h
    for category in MULTI_TURN_CATEGORIES:
        draw.text((counts_x + 16, y + 10), CATEGORY_LABELS[category], fill="#111827", font=font(16))
        draw.text((counts_x + 348, y + 10), str(scores[category]["correct"]), fill="#111827", font=font(16))
        draw.text((counts_x + 448, y + 10), str(scores[category]["total"]), fill="#111827", font=font(16))
        draw.line((counts_x, y + count_row_h, counts_x + counts_w, y + count_row_h), fill="#e2e8f0")
        y += count_row_h
    image.save(path)
    return True


def sum_nested_numbers(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return sum(sum_nested_numbers(item) for item in value)
    return 0.0


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def make_error_result(entry: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    return {
        "id": entry["id"],
        "result": f"Error during inference: {exc}",
        "raw_result": [],
        "inference_error": repr(exc),
    }


def run_case_worker(entry: dict[str, Any], args: argparse.Namespace, show_steps: bool) -> dict[str, Any]:
    client = CustomModelClient(args.model, args.temperature, args.ollama_base_url, args.ollama_num_ctx)
    return run_case(entry, client, args.include_input_log, args.exclude_state_log, show_steps=show_steps)


def ordered_results(entries: list[dict[str, Any]], results_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [results_by_id[entry["id"]] for entry in entries if entry["id"] in results_by_id]


def compute_scores(
    selected: dict[str, list[dict[str, Any]]],
    answers: dict[str, dict[str, dict[str, Any]]],
    results_by_category: dict[str, list[dict[str, Any]]],
    model_id: str,
) -> dict[str, dict[str, Any]]:
    scores = {}
    for category in MULTI_TURN_CATEGORIES:
        results = results_by_category.get(category, [])
        completed_ids = {result["id"] for result in results}
        completed_entries = [entry for entry in selected[category] if entry["id"] in completed_ids]
        scores[category] = evaluate_category(completed_entries, answers[category], results, model_id)
    return scores


def write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    atomic_write_text(path, json.dumps(json_safe(failures), indent=2, ensure_ascii=False) + "\n")


def write_checkpoint_files(
    run_dir: Path,
    selected: dict[str, list[dict[str, Any]]],
    answers: dict[str, dict[str, dict[str, Any]]],
    results_by_category: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    mode: str,
    started_at: datetime,
    started_time: float,
    status: str,
    active_category: str | None = None,
) -> dict[str, dict[str, Any]]:
    for category, results in results_by_category.items():
        write_jsonl(run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json", results)

    scores = compute_scores(selected, answers, results_by_category, args.model)
    (run_dir / "failures").mkdir(exist_ok=True)
    for category, score in scores.items():
        write_failures(run_dir / "failures" / f"{category}_failures.json", score["failures"])

    completed = sum(len(results_by_category.get(category, [])) for category in MULTI_TURN_CATEGORIES)
    total = sum(len(selected[category]) for category in MULTI_TURN_CATEGORIES)
    elapsed = time.time() - started_time
    checkpoint_mode = f"{mode}; checkpoint {completed}/{total} completed"
    rows = summary_rows(args.model, scores)
    write_csv(run_dir / "checkpoint_summary.csv", rows)
    write_markdown(run_dir / "checkpoint_summary.md", rows, scores, args.model, checkpoint_mode)
    write_svg(run_dir / "checkpoint_summary.svg", rows, scores, args.model, checkpoint_mode)
    write_png_if_possible(run_dir / "checkpoint_summary.png", rows, scores, args.model, checkpoint_mode)

    categories = {}
    for category in MULTI_TURN_CATEGORIES:
        category_completed = len(results_by_category.get(category, []))
        category_total = len(selected[category])
        if category_total == 0:
            category_status = "skipped"
        elif category_completed >= category_total:
            category_status = "done"
        elif category == active_category:
            category_status = "running"
        elif category_completed:
            category_status = "partial"
        else:
            category_status = "pending"
        categories[category] = {
            "label": CATEGORY_LABELS[category],
            "status": category_status,
            "completed": category_completed,
            "total": category_total,
            "correct": scores[category]["correct"],
            "accuracy": scores[category]["accuracy"],
            "raw_results_file": str(run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json"),
            "failures_file": str(run_dir / "failures" / f"{category}_failures.json"),
        }

    payload = {
        "status": status,
        "model": args.model,
        "model_display_name": MODEL_SPECS[args.model].display_name,
        "mode": mode,
        "parallel": args.parallel,
        "checkpoint_every": args.checkpoint_every,
        "started_at": started_at.isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 2),
        "elapsed": format_duration(elapsed),
        "completed": completed,
        "total": total,
        "categories": categories,
        "summary": rows[0],
    }
    atomic_write_text(run_dir / "checkpoint.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return scores


def run_category(
    category: str,
    entries: list[dict[str, Any]],
    selected: dict[str, list[dict[str, Any]]],
    answers: dict[str, dict[str, dict[str, Any]]],
    results_by_category: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    run_dir: Path,
    mode: str,
    started_at: datetime,
    started_time: float,
) -> dict[str, Any]:
    total = len(entries)
    existing_results = results_by_category.get(category, [])
    wanted_ids = {entry["id"] for entry in entries}
    results_by_id: dict[str, dict[str, Any]] = {
        result["id"]: result
        for result in existing_results
        if result.get("id") in wanted_ids
    }
    results_by_category[category] = ordered_results(entries, results_by_id)
    pending_entries = [entry for entry in entries if entry["id"] not in results_by_id]
    worker_count = min(args.parallel, len(pending_entries)) if pending_entries else 0
    log(
        f"\n== {category} ({total} case(s), pending={len(pending_entries)}, "
        f"parallel={worker_count or args.parallel}) =="
    )
    show_steps = args.show_steps or args.parallel == 1

    def record_completed(entry: dict[str, Any], result: dict[str, Any]) -> None:
        results_by_id[entry["id"]] = result
        results_by_category[category] = ordered_results(entries, results_by_id)
        completed = len(results_by_id)
        try:
            eval_result = evaluate_case(entry, answers[category][entry["id"]], result, args.model)
            status = "OK" if eval_result["valid"] else eval_result["error_type"]
        except Exception as exc:
            status = f"eval_error:{exc}"
        latency = sum_nested_numbers(result.get("latency", []))
        input_tokens = int(sum_nested_numbers(result.get("input_token_count", [])))
        output_tokens = int(sum_nested_numbers(result.get("output_token_count", [])))
        elapsed = time.time() - started_time
        total_completed = sum(len(results_by_category.get(cat, [])) for cat in MULTI_TURN_CATEGORIES)
        total_cases = sum(len(selected[cat]) for cat in MULTI_TURN_CATEGORIES)
        rate = elapsed / total_completed if total_completed else 0.0
        eta = format_duration(rate * (total_cases - total_completed)) if rate else "N/A"
        log(
            f"[{category} {completed}/{total}] {entry['id']} {status} "
            f"latency={format_duration(latency)} tokens={input_tokens + output_tokens} "
            f"overall={total_completed}/{total_cases} eta={eta}"
        )
        should_checkpoint = args.checkpoint_every > 0 and (
            completed % args.checkpoint_every == 0 or completed == total
        )
        if should_checkpoint:
            write_checkpoint_files(
                run_dir,
                selected,
                answers,
                results_by_category,
                args,
                mode,
                started_at,
                started_time,
                status=f"running:{category}",
                active_category=category,
            )
            log(f"Checkpoint saved at {run_dir / 'checkpoint.json'}")

    if not entries:
        results_by_category[category] = []
        write_jsonl(run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json", [])
        return evaluate_category(entries, answers[category], [], args.model)

    if not pending_entries:
        results = ordered_results(entries, results_by_id)
        results_by_category[category] = results
        write_jsonl(run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json", results)
        category_score = evaluate_category(entries, answers[category], results, args.model)
        write_failures(run_dir / "failures" / f"{category}_failures.json", category_score["failures"])
        log(f"{CATEGORY_LABELS[category]} already complete: {category_score['correct']}/{category_score['total']} = {format_pct(category_score['accuracy'])}")
        return category_score

    if args.parallel == 1:
        for idx, entry in enumerate(pending_entries, len(results_by_id) + 1):
            log(f"[{category} {idx}/{total}] start {entry['id']}")
            try:
                result = run_case_worker(entry, args, show_steps=show_steps)
            except Exception as exc:
                result = make_error_result(entry, exc)
                log(f"Inference error for {entry['id']}: {exc}")
            record_completed(entry, result)
    else:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            future_to_entry = {
                executor.submit(run_case_worker, entry, args, show_steps): entry
                for entry in pending_entries
            }
            for future in as_completed(future_to_entry):
                entry = future_to_entry[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = make_error_result(entry, exc)
                    log(f"Inference error for {entry['id']}: {exc}")
                record_completed(entry, result)

    results = ordered_results(entries, results_by_id)
    results_by_category[category] = results
    write_jsonl(run_dir / "raw_results" / f"{VERSION_PREFIX}_{category}_result.json", results)
    category_score = evaluate_category(entries, answers[category], results, args.model)
    write_failures(run_dir / "failures" / f"{category}_failures.json", category_score["failures"])
    log(f"{CATEGORY_LABELS[category]}: {category_score['correct']}/{category_score['total']} = {format_pct(category_score['accuracy'])}")
    return category_score


def run(args: argparse.Namespace) -> Path:
    if args.sample_size < 0:
        raise SystemExit("--sample-size must be >= 0.")
    if args.parallel < 1:
        raise SystemExit("--parallel must be >= 1.")
    if args.checkpoint_every < 0:
        raise SystemExit("--checkpoint-every must be >= 0.")

    case_ids = parse_case_ids(args.case_id)
    selected = select_entries(args.sample_size, case_ids)
    answers = {category: load_category_answers(category) for category in MULTI_TURN_CATEGORIES}
    mode = report_mode(args.sample_size, case_ids)

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + args.model.replace("/", "_").replace(":", "_")
    run_dir = args.output_dir / run_name
    if run_dir.exists():
        results_by_category, completed_at_start = validate_existing_run(run_dir, args, mode)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        results_by_category = {}
        completed_at_start = 0

    started_at = datetime.now()
    started_time = time.time()
    scores = {}
    for category in MULTI_TURN_CATEGORIES:
        results_by_category.setdefault(category, [])
    write_checkpoint_files(
        run_dir,
        selected,
        answers,
        results_by_category,
        args,
        mode,
        started_at,
        started_time,
        status="resuming" if completed_at_start else "starting",
    )
    for category in MULTI_TURN_CATEGORIES:
        scores[category] = run_category(
            category,
            selected[category],
            selected,
            answers,
            results_by_category,
            args,
            run_dir,
            mode,
            started_at,
            started_time,
        )
        write_checkpoint_files(
            run_dir,
            selected,
            answers,
            results_by_category,
            args,
            mode,
            started_at,
            started_time,
            status=f"finished:{category}",
        )

    rows = summary_rows(args.model, scores)
    write_csv(run_dir / "summary.csv", rows)
    write_markdown(run_dir / "summary.md", rows, scores, args.model, mode)
    write_svg(run_dir / "summary.svg", rows, scores, args.model, mode)
    write_png_if_possible(run_dir / "summary.png", rows, scores, args.model, mode)
    atomic_write_text(
        run_dir / "summary.json",
        json.dumps(
            {
                "model": args.model,
                "model_display_name": MODEL_SPECS[args.model].display_name,
                "sample_size": args.sample_size,
                "mode": mode,
                "parallel": args.parallel,
                "checkpoint_every": args.checkpoint_every,
                "summary": rows[0],
                "categories": {
                    category: {key: value for key, value in score.items() if key != "failures"}
                    for category, score in scores.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    write_checkpoint_files(
        run_dir,
        selected,
        answers,
        results_by_category,
        args,
        mode,
        started_at,
        started_time,
        status="done",
    )
    return run_dir


def main() -> None:
    load_env_file()
    args = parse_args()
    try:
        run_dir = run(args)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted.")
    print("\nDone.")
    print(f"Run directory: {run_dir}")
    print(f"Summary CSV:   {run_dir / 'summary.csv'}")
    if (run_dir / "summary.png").exists():
        print(f"Summary image: {run_dir / 'summary.png'}")
    print(f"Summary SVG:   {run_dir / 'summary.svg'}")


if __name__ == "__main__":
    main()
