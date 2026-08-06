from __future__ import annotations

import ast
import importlib
import inspect
import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfcl_eval.constants.default_prompts import (
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
)
from bfcl_eval.constants.executable_backend_config import (
    CLASS_FILE_PATH_MAPPING,
    MULTI_TURN_FUNC_DOC_FILE_MAPPING,
    STATELESS_CLASSES,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
    multi_turn_checker,
    response_checker,
    state_checker,
)

from .utils import canonicalize, public_state


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "bfcl_eval" / "data"
ANSWER_DIR = DATA_DIR / "possible_answer"
FUNC_DOC_DIR = DATA_DIR / "multi_turn_func_doc"
VERSION_PREFIX = "BFCL_v4"


@dataclass
class ParsedCall:
    name: str
    args: list[Any]
    kwargs: dict[str, Any]

    def execution_string(self) -> str:
        values = [repr(item) for item in self.args]
        values.extend(f"{key}={repr(value)}" for key, value in self.kwargs.items())
        return f"{self.name}({','.join(values)})"


@dataclass
class BFCLCase:
    category: str
    entry: dict[str, Any]
    answer: dict[str, Any]

    @property
    def case_id(self) -> str:
        return str(self.entry["id"])

    @property
    def turn_count(self) -> int:
        return len(self.entry["question"])


@dataclass
class PreparedTurn:
    turn_index: int
    messages: list[dict[str, Any]]
    functions: list[dict[str, Any]]
    available_function_names: list[str]
    supplemented_functions: list[dict[str, Any]] = field(default_factory=list)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_case_selector(selector: str) -> tuple[str, str]:
    if ":" not in selector:
        raise ValueError(
            "Case selector must be CATEGORY:CASE_ID, for example "
            "multi_turn_base:multi_turn_base_0."
        )
    category, case_id = selector.split(":", 1)
    return category, case_id


def _load_function_docs(class_names: list[str]) -> list[dict[str, Any]]:
    output = []
    for class_name in class_names:
        file_name = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        output.extend(read_jsonl(FUNC_DOC_DIR / file_name))
    suffix = " Note that the provided function is in Python 3 syntax."
    for item in output:
        if suffix not in item.get("description", ""):
            item["description"] = item.get("description", "") + suffix
    return output


def _attach_function_docs(entry: dict[str, Any]) -> dict[str, Any]:
    entry = deepcopy(entry)
    docs = _load_function_docs(entry["involved_classes"])
    raw_holdouts = entry.get("missed_function")
    if not raw_holdouts:
        entry["function"] = docs
        return entry
    holdouts = {str(turn): [] for turn in raw_holdouts}
    remaining = []
    for function in docs:
        held = False
        for turn, function_names in raw_holdouts.items():
            if function["name"] in function_names:
                holdouts[str(turn)].append(function)
                held = True
                break
        if not held:
            remaining.append(function)
    entry["function"] = remaining
    entry["missed_function"] = holdouts
    return entry


def load_case(selector: str) -> BFCLCase:
    category, case_id = parse_case_selector(selector)
    prompt_path = DATA_DIR / f"{VERSION_PREFIX}_{category}.json"
    answer_path = ANSWER_DIR / f"{VERSION_PREFIX}_{category}.json"
    if not prompt_path.exists() or not answer_path.exists():
        raise FileNotFoundError(f"Unknown BFCL category: {category}")
    entries = {
        item["id"]: _attach_function_docs(item) for item in read_jsonl(prompt_path)
    }
    answers = {item["id"]: item for item in read_jsonl(answer_path)}
    if case_id not in entries:
        raise KeyError(f"Case {case_id!r} was not found in {category}.")
    return BFCLCase(category=category, entry=entries[case_id], answer=answers[case_id])


def make_instances(entry: dict[str, Any]) -> dict[str, Any]:
    output = {}
    initial_config = entry.get("initial_config", {})
    long_context = "long_context" in entry["id"]
    for class_name in entry["involved_classes"]:
        module = importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name])
        class_ = getattr(module, class_name)
        instance = class_()
        if class_name not in STATELESS_CLASSES:
            instance._load_scenario(
                deepcopy(initial_config.get(class_name, {})),
                long_context=long_context,
            )
        output[class_name] = instance
    return output


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Name) and node.id in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[node.id]
    return ast.literal_eval(node)


def parse_call(call_text: str) -> ParsedCall:
    node = ast.parse(call_text, mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError(f"Not a function call: {call_text}")
    if isinstance(node.func, ast.Attribute):
        name = node.func.attr
    elif isinstance(node.func, ast.Name):
        name = node.func.id
    else:
        raise ValueError(f"Unsupported function expression: {call_text}")
    return ParsedCall(
        name=name,
        args=[_literal(item) for item in node.args],
        kwargs={
            item.arg: _literal(item.value)
            for item in node.keywords
            if item.arg is not None
        },
    )


def _method_mapping(instances: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for instance in instances.values():
        for name, method in inspect.getmembers(instance, predicate=inspect.ismethod):
            if not name.startswith("_"):
                output[name] = method
    return output


def execute_call_strings(
    call_strings: list[str], instances: dict[str, Any]
) -> list[str]:
    methods = _method_mapping(instances)
    outputs = []
    for call_text in call_strings:
        try:
            call = parse_call(call_text)
            method = methods.get(call.name)
            if method is None:
                raise ValueError(f"Unknown function {call.name}")
            value = method(*call.args, **call.kwargs)
            if isinstance(value, str):
                outputs.append(value)
            elif isinstance(value, dict):
                try:
                    outputs.append(json.dumps(value))
                except (TypeError, ValueError):
                    outputs.append(str(value))
            else:
                outputs.append(str(value))
        except Exception as exc:
            outputs.append(f"Error during execution: {exc}")
    return outputs


class BFCLSession:
    """One isolated execution of a BFCL case."""

    def __init__(self, case: BFCLCase):
        self.case = case
        self.model_instances = make_instances(case.entry)
        self.gt_instances = make_instances(case.entry)
        self.functions = deepcopy(case.entry["function"])
        self.all_model_outputs: list[str] = []
        self._prepared_turns: set[int] = set()
        self._gt_state_checkpoints = self._build_gt_state_checkpoints()

    def _build_gt_state_checkpoints(
        self,
    ) -> dict[int, dict[str, Any]]:
        """Replay all GT turns once to index every milestone state."""

        checkpoint_instances = make_instances(self.case.entry)
        checkpoints = {-1: deepcopy(checkpoint_instances)}
        for turn_index, calls in enumerate(
            self.case.answer["ground_truth"]
        ):
            execute_call_strings(calls, checkpoint_instances)
            checkpoints[turn_index] = deepcopy(checkpoint_instances)
        return checkpoints

    def model_state(self) -> dict[str, Any]:
        return public_state(self.model_instances)

    def gt_state(self) -> dict[str, Any]:
        return public_state(self.gt_instances)

    def prepare_turn(self, turn_index: int) -> PreparedTurn:
        if turn_index in self._prepared_turns:
            raise RuntimeError(f"Turn {turn_index} was already prepared.")
        self._prepared_turns.add(turn_index)
        messages = deepcopy(self.case.entry["question"][turn_index])
        holdouts = self.case.entry.get("missed_function", {})
        supplemented_functions: list[dict[str, Any]] = []
        if str(turn_index) in holdouts:
            supplemented_functions = deepcopy(holdouts[str(turn_index)])
            self.functions.extend(supplemented_functions)
            if not messages:
                messages = [
                    {
                        "role": "user",
                        "content": DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
                    }
                ]
        return PreparedTurn(
            turn_index=turn_index,
            messages=messages,
            functions=deepcopy(self.functions),
            available_function_names=sorted(
                str(item["name"]) for item in self.functions
            ),
            supplemented_functions=supplemented_functions,
        )

    def execute_model_step(self, calls: list[str]) -> list[str]:
        return execute_call_strings(calls, self.model_instances)

    def execute_gt_turn(self, turn_index: int) -> list[str]:
        calls = self.case.answer["ground_truth"][turn_index]
        return execute_call_strings(calls, self.gt_instances)

    def ground_truth_turn_trajectory(
        self,
        turn_index: int,
        current_query: list[dict[str, Any]],
        available_functions: list[str],
        tool_results: list[str],
    ) -> dict[str, Any]:
        """Return the successful reference trajectory for one GT turn only."""

        before_instances = self._gt_state_checkpoints.get(turn_index - 1)
        after_instances = self._gt_state_checkpoints.get(turn_index)
        if before_instances is None or after_instances is None:
            raise IndexError(f"No GT state checkpoint for turn {turn_index}.")
        calls = list(self.case.answer["ground_truth"][turn_index])
        return {
            "turn_index": turn_index,
            "current_query": deepcopy(current_query),
            "state_before": public_state(before_instances),
            "state_after": public_state(after_instances),
            "tool_calls": [calls] if calls else [],
            "tool_results": [list(tool_results)] if calls else [],
            "available_functions": list(available_functions),
        }

    def gt_node_state_matches(
        self,
        node_id: str,
        checkpoint_nodes: dict[int, str],
    ) -> bool:
        """Check the embedding-selected node with the official state checker."""

        for checkpoint_index, checkpoint_node_id in checkpoint_nodes.items():
            if checkpoint_node_id != node_id:
                continue
            gt_instances = self._gt_state_checkpoints.get(checkpoint_index)
            if gt_instances is None:
                continue
            result = state_checker(self.model_instances, gt_instances)
            if result.get("valid"):
                return True
        return False

    def commit_model_turn(
        self, model_result_steps: list[list[str]]
    ) -> None:
        self.all_model_outputs.extend(
            item for step in model_result_steps for item in step
        )

    def validate_turn(
        self,
        turn_index: int,
        model_call_steps: list[list[str]],
        model_result_steps: list[list[str]],
        gt_outputs: list[str],
    ) -> dict[str, Any]:
        gt_calls = self.case.answer["ground_truth"][turn_index]
        flat_calls = [call for step in model_call_steps for call in step]
        flat_results = [item for step in model_result_steps for item in step]

        if not gt_calls:
            if flat_calls:
                return {
                    "valid": False,
                    "error_type": "multi_turn:irrelevance_error:decoder_success",
                    "error_message": (
                        f"Model emitted function calls on empty-GT turn {turn_index}."
                    ),
                }
            return {"valid": True, "expected_self_loop": True}

        if not flat_calls:
            return {
                "valid": False,
                "error_type": "multi_turn:empty_turn_model_response",
                "error_message": f"Model emitted no calls on turn {turn_index}.",
            }

        state_result = state_checker(self.model_instances, self.gt_instances)
        if not state_result["valid"]:
            return canonicalize(state_result)

        response_result = response_checker(
            self.all_model_outputs + flat_results, gt_outputs, turn_index
        )
        return canonicalize(response_result)

    def official_validate_prefix(
        self,
        model_call_steps_by_turn: list[list[list[str]]],
        model_name: str,
    ) -> dict[str, Any]:
        """Replay a generated prefix through BFCL's upstream checker.

        This is for Stage-2's online graph diagnostics only.  It intentionally
        uses the original checker rather than the Stage-1 ``validate_turn``
        helper, whose empty-turn rule is not part of the upstream evaluation
        path.
        """

        turn_count = len(model_call_steps_by_turn)
        if turn_count > self.case.turn_count:
            raise ValueError("Model trajectory has more turns than the BFCL case.")
        return canonicalize(
            multi_turn_checker(
                model_call_steps_by_turn,
                self.case.answer["ground_truth"][:turn_count],
                self.case.entry,
                self.case.category,
                model_name,
            )
        )

    def official_validate_episode(
        self,
        model_call_steps_by_turn: list[list[list[str]]],
        model_name: str,
        *,
        force_terminated: bool = False,
    ) -> dict[str, Any]:
        """Mirror ``eval_runner`` and delegate final scoring to BFCL itself."""

        expected_turns = self.case.turn_count
        if force_terminated or len(model_call_steps_by_turn) != expected_turns:
            return {
                "valid": False,
                "error_message": [
                    "Model was force-terminated during inference phase. The "
                    f"length of the model result turns ({len(model_call_steps_by_turn)}) "
                    f"does not match the length of the ground truth turns ({expected_turns})."
                ],
                "error_type": "multi_turn:force_terminated",
            }
        return canonicalize(
            multi_turn_checker(
                model_call_steps_by_turn,
                self.case.answer["ground_truth"],
                self.case.entry,
                self.case.category,
                model_name,
            )
        )


def observation_query_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}"
        for item in messages
        if item.get("content")
    )
