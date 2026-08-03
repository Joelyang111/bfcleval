"""Convert Milestone logs into a self-contained HTML dashboard."""

from __future__ import annotations

import argparse
import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


RUN_NAME_RE = re.compile(
    r"^(?P<case>multi_turn_(?:base|miss_func|miss_param|long_context)_\d+)"
    r"_(?P<mode>baseline|milestone_only|full)(?:_\d+)?(?:_retry\d+)?$"
)
SHORT_RUN_NAME_RE = re.compile(
    r"^base_?(?P<number>\d+)_(?P<mode>baseline|milestone_only|full)"
    r"(?:_\d+)?(?:_attempt\d+)?$"
)
EPISODE_LINE_RE = re.compile(
    r"episode=(?P<episode>\d+)\s+success=(?P<success>True|False)\s+"
    r"completed_turns=(?P<completed>\d+)\s+"
    r"first_failure=(?P<failure>None|\d+)"
)


@dataclass
class RunData:
    result_dir: Path
    config: dict[str, Any]
    summary: dict[str, Any]
    episodes: list[dict[str, Any]]
    graph: dict[str, Any]
    failures: list[dict[str, Any]]
    log_path: Path | None = None

    @property
    def selector(self) -> str:
        value = str(self.config.get("case_id", ""))
        if ":" in value:
            return value
        category = _category_from_case(value)
        return f"{category}:{value}" if category else value

    @property
    def case_id(self) -> str:
        return self.selector.split(":", 1)[-1]

    @property
    def mode(self) -> str:
        return str(self.config.get("mode", "unknown"))

    @property
    def turn_count(self) -> int:
        timeline = self.graph.get("timeline", [])
        if timeline:
            return len(timeline)
        return max(
            (
                len(episode.get("turns", []))
                for episode in self.episodes
            ),
            default=0,
        )


@dataclass
class CaseData:
    selector: str
    baseline: RunData | None = None
    full: RunData | None = None
    case_entry: dict[str, Any] = field(default_factory=dict)
    answer: dict[str, Any] = field(default_factory=dict)
    reference_graph: dict[str, Any] = field(default_factory=dict)

    @property
    def case_id(self) -> str:
        return self.selector.split(":", 1)[-1]

    @property
    def category(self) -> str:
        return self.selector.split(":", 1)[0] if ":" in self.selector else ""

    @property
    def turn_count(self) -> int:
        questions = self.case_entry.get("question", [])
        if questions:
            return len(questions)
        timeline = self.reference_graph.get("timeline", [])
        if timeline:
            return len(timeline)
        runs = [run for run in (self.full, self.baseline) if run is not None]
        return max((run.turn_count for run in runs), default=0)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    output = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            output.append(value)
    return output


def _category_from_case(case_id: str) -> str:
    for category in (
        "multi_turn_long_context",
        "multi_turn_miss_param",
        "multi_turn_miss_func",
        "multi_turn_base",
    ):
        if case_id.startswith(category + "_"):
            return category
    return ""


def _case_from_name(name: str) -> str:
    values = _run_name_parts(name)
    return values[0] if values else ""


def _run_name_parts(name: str) -> tuple[str, str] | None:
    match = RUN_NAME_RE.match(name)
    if match is not None:
        return match.group("case"), match.group("mode")
    short_match = SHORT_RUN_NAME_RE.match(name)
    if short_match is not None:
        return (
            f"multi_turn_base_{short_match.group('number')}",
            short_match.group("mode"),
        )
    return None


def _load_structured_run(result_dir: Path) -> RunData | None:
    config = _read_json(result_dir / "config.json")
    summary_path = result_dir / "summary.json"
    # A crashed run has config/traces but no completed report.  Excluding it
    # prevents an incomplete later retry from hiding an earlier successful one.
    if not config or not summary_path.exists():
        return None
    return RunData(
        result_dir=result_dir,
        config=config,
        summary=_read_json(summary_path),
        episodes=_read_jsonl(result_dir / "episode_traces.jsonl"),
        graph=_read_json(result_dir / "graph.json"),
        failures=_read_jsonl(result_dir / "failure_trajectories.jsonl"),
    )


def _parse_summary_from_log(text: str) -> dict[str, Any]:
    marker = text.rfind("\n{")
    decoder = json.JSONDecoder()
    while marker >= 0:
        try:
            value, _ = decoder.raw_decode(text[marker + 1 :])
        except json.JSONDecodeError:
            marker = text.rfind("\n{", 0, marker)
            continue
        if isinstance(value, dict) and "episodes" in value:
            return value
        marker = text.rfind("\n{", 0, marker)
    return {}


def _load_log_only(log_path: Path) -> RunData | None:
    values = _run_name_parts(log_path.stem)
    if values is None:
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    case_id, mode = values
    episodes = []
    for episode_match in EPISODE_LINE_RE.finditer(text):
        completed = int(episode_match.group("completed"))
        episodes.append(
            {
                "episode_index": int(episode_match.group("episode")),
                "mode": mode,
                "success": episode_match.group("success") == "True",
                "completed_turns": completed,
                "first_failure_turn": (
                    None
                    if episode_match.group("failure") == "None"
                    else int(episode_match.group("failure"))
                ),
                "turns": [],
            }
        )
    return RunData(
        result_dir=log_path.parent,
        config={
            "case_id": f"{_category_from_case(case_id)}:{case_id}",
            "mode": mode,
            "episodes": len(episodes),
        },
        summary=_parse_summary_from_log(text),
        episodes=episodes,
        graph={},
        failures=[],
        log_path=log_path,
    )


def _candidate_result_dirs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        roots = []
        if input_path.parent.name == "logs":
            batch_root = input_path.parent.parent
            results = batch_root / "results"
            if results.exists():
                case_id = _case_from_name(input_path.stem)
                roots.extend(
                    path
                    for path in results.iterdir()
                    if path.is_dir()
                    and (
                        not case_id
                        or _case_from_name(path.name) == case_id
                    )
                )
        try:
            text = input_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            text = ""
        for raw_path in re.findall(r"Run written to (.+)", text):
            path = Path(raw_path.strip())
            if path.is_dir():
                roots.append(path)
        return roots

    if (input_path / "config.json").exists():
        return [input_path]
    if (input_path / "results").is_dir():
        return [
            path
            for path in (input_path / "results").iterdir()
            if path.is_dir()
        ]
    if input_path.name == "logs" and (input_path.parent / "results").is_dir():
        return [
            path
            for path in (input_path.parent / "results").iterdir()
            if path.is_dir()
        ]
    return [
        path.parent
        for path in input_path.rglob("config.json")
        if path.parent.is_dir()
    ]


def discover_runs(input_path: Path) -> list[RunData]:
    selected: dict[tuple[str, str], RunData] = {}
    for result_dir in _candidate_result_dirs(input_path):
        run = _load_structured_run(result_dir)
        if run is None:
            continue
        key = (run.selector, run.mode)
        previous = selected.get(key)
        if previous is None or result_dir.stat().st_mtime > (
            previous.result_dir.stat().st_mtime
        ):
            selected[key] = run

    if input_path.is_file():
        log_run = _load_log_only(input_path)
        if log_run is not None:
            key = (log_run.selector, log_run.mode)
            selected.setdefault(key, log_run)
    elif not selected:
        for log_path in sorted(input_path.rglob("*.log")):
            log_run = _load_log_only(log_path)
            if log_run is not None:
                selected[(log_run.selector, log_run.mode)] = log_run
    return sorted(
        selected.values(), key=lambda run: (run.selector, run.mode)
    )


def _find_reference_graph(run: RunData | None) -> dict[str, Any]:
    if run is None:
        return {}
    result_dir = run.result_dir
    if result_dir.parent.name == "results":
        path = result_dir.parent.parent / "graphs" / f"{run.case_id}.json"
        graph = _read_json(path)
        if graph:
            return graph
    return run.graph


def _load_bfcl_case(selector: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from ..bfcl_adapter import load_case

        case = load_case(selector)
    except (ImportError, FileNotFoundError, KeyError, ValueError):
        return {}, {}
    return case.entry, case.answer


def build_cases(runs: Iterable[RunData]) -> list[CaseData]:
    grouped: dict[str, CaseData] = {}
    for run in runs:
        case = grouped.setdefault(run.selector, CaseData(run.selector))
        if run.mode == "baseline":
            case.baseline = run
        elif run.mode == "full":
            case.full = run
    for case in grouped.values():
        case.case_entry, case.answer = _load_bfcl_case(case.selector)
        case.reference_graph = _find_reference_graph(
            case.full or case.baseline
        )
    return sorted(grouped.values(), key=lambda item: _natural_key(item.case_id))


def _natural_key(value: str) -> list[Any]:
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", value)
    ]


def _question_number(case_id: str) -> str:
    match = re.search(r"_(\d+)$", case_id)
    return match.group(1) if match else case_id


def _success_count(run: RunData | None) -> int:
    if run is None:
        return 0
    if run.episodes:
        return sum(bool(item.get("success")) for item in run.episodes)
    return int(run.summary.get("successful_episodes", 0) or 0)


def _episode_count(run: RunData | None) -> int:
    if run is None:
        return 0
    if run.episodes:
        return len(run.episodes)
    return int(run.summary.get("episodes", 0) or 0)


def _all_turns(run: RunData | None) -> list[dict[str, Any]]:
    if run is None:
        return []
    return [
        turn
        for episode in run.episodes
        for turn in episode.get("turns", [])
        if isinstance(turn, dict)
    ]


def _average(values: Iterable[float]) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return sum(materialized) / len(materialized)


def _percentage(numerator: float, denominator: float) -> float | None:
    if not denominator:
        return None
    return numerator / denominator


def _episode_halves(cases: list[CaseData]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    front: list[dict[str, Any]] = []
    back: list[dict[str, Any]] = []
    for case in cases:
        episodes = case.full.episodes if case.full else []
        if not episodes:
            continue
        split = (len(episodes) + 1) // 2
        front.extend(episodes[:split])
        back.extend(episodes[split:])
    return front, back


def overall_metrics(cases: list[CaseData]) -> list[tuple[str, str]]:
    baseline_success = sum(_success_count(case.baseline) for case in cases)
    baseline_total = sum(_episode_count(case.baseline) for case in cases)
    full_success = sum(_success_count(case.full) for case in cases)
    full_total = sum(_episode_count(case.full) for case in cases)
    baseline_right_full_wrong = [
        _question_number(case.case_id)
        for case in cases
        if _success_count(case.baseline) > 0
        and _success_count(case.full) == 0
    ]
    both_right = [
        _question_number(case.case_id)
        for case in cases
        if _success_count(case.baseline) > 0
        and _success_count(case.full) > 0
    ]
    front, back = _episode_halves(cases)
    front_rate = _percentage(
        sum(bool(item.get("success")) for item in front), len(front)
    )
    back_rate = _percentage(
        sum(bool(item.get("success")) for item in back), len(back)
    )
    learning_gain = (
        back_rate - front_rate
        if front_rate is not None and back_rate is not None
        else None
    )
    full_episodes = [
        episode
        for case in cases
        if case.full is not None
        for episode in case.full.episodes
    ]
    full_turns = [
        turn
        for case in cases
        for turn in _all_turns(case.full)
    ]
    matchable = [
        turn
        for turn in full_turns
        if turn.get("expected_target") is not None
    ]
    recoverable = [
        turn
        for turn in full_turns
        if int(turn.get("attempt_count", 1) or 1) > 1
        or (
            turn.get("memory_update", {})
            .get("failure_trajectory_ids", [])
        )
    ]
    episode_input_tokens = [
        sum(int(turn.get("input_tokens", 0) or 0) for turn in episode.get("turns", []))
        for episode in full_episodes
    ]
    episode_output_tokens = [
        sum(int(turn.get("output_tokens", 0) or 0) for turn in episode.get("turns", []))
        for episode in full_episodes
    ]
    step_limited = sum(
        any(bool(turn.get("step_limit_reached")) for turn in episode.get("turns", []))
        for episode in full_episodes
    )
    return [
        ("总题目数", str(len(cases))),
        (
            "Baseline 总正确率",
            _fmt_pct(_percentage(baseline_success, baseline_total)),
        ),
        (
            "Full 总正确率",
            _fmt_pct(_percentage(full_success, full_total)),
        ),
        (
            "Baseline 正确、Full 错误题目号",
            "、".join(baseline_right_full_wrong) or "无",
        ),
        (
            "Full 正确、Baseline 正确题目号",
            "、".join(both_right) or "无",
        ),
        ("前半程正确率", _fmt_pct(front_rate)),
        ("后半程正确率", _fmt_pct(back_rate)),
        ("总体学习增益", _fmt_delta(learning_gain)),
        (
            "平均完成 Turn 数",
            _fmt_number(
                _average(
                    float(item.get("completed_turns", 0) or 0)
                    for item in full_episodes
                )
            ),
        ),
        (
            "Situation 出边路由准确率",
            _fmt_pct(
                _percentage(
                    sum(
                        turn.get("matched_target")
                        == turn.get("expected_target")
                        for turn in matchable
                    ),
                    len(matchable),
                )
            ),
        ),
        (
            "失败后恢复成功率",
            _fmt_pct(
                _percentage(
                    sum(bool(turn.get("success")) for turn in recoverable),
                    len(recoverable),
                )
            ),
        ),
        (
            "平均尝试次数",
            _fmt_number(
                _average(
                    sum(
                        int(turn.get("attempt_count", 0) or 0)
                        for turn in episode.get("turns", [])
                    )
                    for episode in full_episodes
                )
            ),
        ),
        ("平均输入 Token", _fmt_number(_average(episode_input_tokens), 0)),
        ("平均输出 Token", _fmt_number(_average(episode_output_tokens), 0)),
        (
            "平均 Episode 耗时",
            _fmt_seconds(
                _average(
                    float(item.get("elapsed_seconds", 0) or 0)
                    for item in full_episodes
                )
            ),
        ),
        (
            "步数上限终止率",
            _fmt_pct(_percentage(step_limited, len(full_episodes))),
        ),
    ]


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:+.1f} 个百分点"


def _fmt_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def _fmt_seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}s"


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _messages_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return str(messages or "")
    values = []
    for item in messages:
        if isinstance(item, dict):
            content = item.get("content")
            if content:
                values.append(str(content))
        elif item:
            values.append(str(item))
    return "\n".join(values)


def _flatten_steps(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    output = []
    for step in value:
        if isinstance(step, list):
            output.extend(str(item) for item in step)
        else:
            output.append(str(step))
    return output


def _node_text(graph: dict[str, Any], node_id: Any) -> str:
    if not node_id:
        return "未匹配"
    node = graph.get("nodes", {}).get(str(node_id), {})
    return str(node.get("milestone_text", "未记录"))


def _question_messages(case: CaseData, turn_index: int) -> Any:
    questions = case.case_entry.get("question", [])
    if turn_index < len(questions):
        return questions[turn_index]
    timeline = case.reference_graph.get("timeline", [])
    if turn_index < len(timeline):
        return timeline[turn_index].get("query", [])
    return []


def _ground_truth(case: CaseData, turn_index: int) -> list[str]:
    answers = case.answer.get("ground_truth", [])
    if turn_index < len(answers):
        return [str(item) for item in answers[turn_index]]
    graph = case.reference_graph
    trajectory = graph.get("successful_trajectories", {}).get(
        f"gt_turn_{turn_index}", {}
    )
    return _flatten_steps(
        trajectory.get("observation", {}).get("tool_calls", [])
    )


def _inferred_memory_retrieval(
    run: RunData,
    turn: dict[str, Any],
    episode_index: int,
) -> dict[str, Any]:
    payload = turn.get("memory_retrieval")
    if isinstance(payload, dict) and payload:
        return payload
    edge_id = turn.get("edge_id")
    edge = run.graph.get("edges", {}).get(str(edge_id), {}) if edge_id else {}
    source_node = str(turn.get("source_node", ""))
    failures_by_id = {
        str(item.get("trajectory_id")): item
        for item in run.failures
    }
    edge_failure_ids = [
        str(item)
        for item in edge.get("failure_trajectory_ids", [])
    ]
    if edge_failure_ids:
        failure_ids = [
            trajectory_id
            for trajectory_id in edge_failure_ids
            if trajectory_id in failures_by_id
            and int(
                failures_by_id[trajectory_id].get("episode_index", -1)
            )
            < episode_index
        ]
    else:
        # Compatibility with old node-scoped failure logs.
        failure_ids = [
            str(item.get("trajectory_id"))
            for item in run.failures
            if int(item.get("episode_index", -1)) < episode_index
            and str(item.get("source_node", "")) == source_node
        ]
    return {
        "enabled": run.mode != "baseline",
        "source_node": source_node,
        "current_milestone": _node_text(run.graph, source_node),
        "edge_id": edge_id,
        "similarity": None,
        "situation_summary": edge.get("situation_summary", {}),
        "tool_summary": edge.get("tool_summary", {}),
        "failure_trajectory_ids": failure_ids,
        "reconstructed": True,
    }


def _inferred_memory_update(
    run: RunData,
    turn: dict[str, Any],
    episode_index: int,
    turn_index: int,
) -> dict[str, Any]:
    payload = turn.get("memory_update")
    if isinstance(payload, dict) and payload:
        return payload

    def update_from_versions(
        trajectory_ids: list[str],
        outcome: str,
    ) -> dict[str, Any] | None:
        matches = []
        trajectory_id_set = set(trajectory_ids)
        for edge_id, edge in run.graph.get("edges", {}).items():
            versions = edge.get("versions", [])
            for index, version in enumerate(versions):
                if str(version.get("trajectory_id")) in trajectory_id_set:
                    matches.append(
                        (
                            int(version.get("version", index + 1) or 0),
                            str(edge_id),
                            versions,
                            index,
                            version,
                        )
                    )
        if not matches:
            return None
        _, edge_id, versions, index, version = max(
            matches,
            key=lambda item: item[0],
        )
        before = (
            versions[index - 1].get("tool_summary", {})
            if index > 0
            else {}
        )
        return {
            "status": "updated",
            "eligible": True,
            "edge_id": edge_id,
            "summary_operation": version.get("operation"),
            "trajectory_id": version.get("trajectory_id"),
            "trajectory_outcome": outcome,
            "reason": version.get("reason", ""),
            "reference_trajectory_id": version.get(
                "reference_trajectory_id", ""
            ),
            "tool_summary_before": before,
            "tool_summary_after": version.get("tool_summary", {}),
            "trajectory_summary": version.get("trajectory_summary", {}),
            "merge_update": version.get("merge_update", {}),
            "failure_trajectory_ids": (
                trajectory_ids if outcome == "failure" else []
            ),
            "reconstructed": True,
        }

    trajectory_id = f"episode_{episode_index}_turn_{turn_index}"
    success_update = update_from_versions([trajectory_id], "success")
    if success_update is not None:
        return success_update

    failure_ids = [
        str(item.get("trajectory_id"))
        for item in run.failures
        if int(item.get("episode_index", -1)) == episode_index
        and int(item.get("turn_index", -1)) == turn_index
    ]
    if failure_ids:
        failure_update = update_from_versions(failure_ids, "failure")
        if failure_update is not None:
            return failure_update
        return {
            "status": "failure_recorded",
            "eligible": False,
            "failure_trajectory_ids": failure_ids,
            "reconstructed": True,
        }
    return {
        "status": "not_applicable" if run.mode == "baseline" else "not_updated",
        "eligible": False,
        "reconstructed": True,
    }


def _render_question_overview(cases: list[CaseData]) -> str:
    rows = []
    for case in cases:
        baseline = (
            f"Baseline {_success_count(case.baseline)}/"
            f"{_episode_count(case.baseline)}"
        )
        episode_parts = []
        episodes = case.full.episodes if case.full else []
        for position, episode in enumerate(episodes, start=1):
            completed = int(episode.get("completed_turns", 0) or 0)
            total = case.turn_count
            css = "is-success" if total and completed == total else "is-failure"
            episode_parts.append(
                f'<span class="episode-chip {css}">'
                f"Episode {position}：Turn {completed}/{total}</span>"
            )
        rows.append(
            f'<a class="question-overview" href="#{_e(case.case_id)}">'
            f'<strong>题目 {_e(_question_number(case.case_id))}</strong>'
            f'<span class="baseline-chip">{_e(baseline)}</span>'
            f'{"".join(episode_parts) or "<span>无 Full Episode</span>"}'
            "</a>"
        )
    return "\n".join(rows)


def _render_overall(cases: list[CaseData]) -> str:
    cards = []
    for label, value in overall_metrics(cases):
        cards.append(
            '<article class="metric-card">'
            f'<span class="metric-label">{_e(label)}</span>'
            f'<strong class="metric-value">{_e(value)}</strong>'
            "</article>"
        )
    return "\n".join(cards)


def _render_standard_answer(case: CaseData) -> str:
    turns = []
    for turn_index in range(case.turn_count):
        calls = _ground_truth(case, turn_index)
        call_text = "\n".join(calls) if calls else "无工具调用"
        turns.append(
            '<div class="answer-turn">'
            f'<div class="turn-label">Turn {turn_index + 1}</div>'
            f'<p>{_e(_messages_text(_question_messages(case, turn_index)))}</p>'
            f'<pre>{_e(call_text)}</pre>'
            "</div>"
        )
    return "\n".join(turns)


def _render_memory_retrieval(payload: dict[str, Any]) -> str:
    if not payload.get("enabled", False):
        return '<p class="empty">Baseline 未启用记忆检索</p>'
    similarity = payload.get("similarity")
    similarity_text = (
        "旧日志未记录"
        if similarity is None
        else f"{float(similarity):.4f}"
    )
    tool_summary = payload.get("tool_summary", {})
    failures = payload.get("failure_trajectory_ids", [])
    return (
        '<dl class="compact-dl">'
        f'<dt>检索节点</dt><dd>{_e(payload.get("source_node") or "—")}</dd>'
        f'<dt>检索 Edge</dt><dd>{_e(payload.get("edge_id") or "未检索到")}</dd>'
        f'<dt>检索相似度</dt><dd>{_e(similarity_text)}</dd>'
        f'<dt>边上失败轨迹</dt><dd>{_e("、".join(map(str, failures)) or "无")}</dd>'
        "</dl>"
        '<div class="subblock"><span>当前 Milestone</span>'
        f'<p>{_e(payload.get("current_milestone") or "—")}</p></div>'
        '<div class="subblock"><span>Tool Summary</span>'
        f'<pre>{_e(_json_text(tool_summary))}</pre></div>'
    )


def _render_memory_update(payload: dict[str, Any]) -> str:
    status_names = {
        "updated": "已更新",
        "failure_recorded": "已写入失败记忆",
        "not_updated": "未更新",
        "not_applicable": "不适用",
    }
    fields = [
        ("状态", status_names.get(str(payload.get("status")), payload.get("status", "—"))),
        ("允许更新", "是" if payload.get("eligible") else "否"),
        ("更新 Edge", payload.get("edge_id") or "—"),
        ("图操作", payload.get("graph_operation") or "—"),
        ("摘要操作", payload.get("summary_operation") or "—"),
        (
            "轨迹结果",
            {
                "success": "成功",
                "failure": "失败",
            }.get(
                str(payload.get("trajectory_outcome")),
                payload.get("trajectory_outcome") or "—",
            ),
        ),
        ("更新原因", payload.get("reason") or "—"),
        (
            "对照成功轨迹",
            payload.get("reference_trajectory_id") or "无",
        ),
        (
            "边上失败轨迹",
            "、".join(map(str, payload.get("failure_trajectory_ids", []))) or "无",
        ),
    ]
    content = '<dl class="compact-dl">' + "".join(
        f"<dt>{_e(label)}</dt><dd>{_e(value)}</dd>"
        for label, value in fields
    ) + "</dl>"
    if "tool_summary_before" in payload:
        content += (
            '<div class="summary-diff"><div><span>更新前</span>'
            f'<pre>{_e(_json_text(payload.get("tool_summary_before", {})))}</pre>'
            '</div><div><span>更新后</span>'
            f'<pre>{_e(_json_text(payload.get("tool_summary_after", {})))}</pre>'
            "</div></div>"
        )
    elif "tool_summary_after" in payload:
        content += (
            '<div class="subblock"><span>更新后</span>'
            f'<pre>{_e(_json_text(payload.get("tool_summary_after", {})))}</pre>'
            "</div>"
        )
    if payload.get("trajectory_summary"):
        content += (
            '<div class="subblock"><span>轨迹知识提取</span>'
            f'<pre>{_e(_json_text(payload["trajectory_summary"]))}</pre>'
            "</div>"
        )
    if payload.get("merge_update"):
        content += (
            '<div class="subblock"><span>Summary 合并操作</span>'
            f'<pre>{_e(_json_text(payload["merge_update"]))}</pre>'
            "</div>"
        )
    return content


def _render_turn(
    case: CaseData,
    run: RunData,
    episode_index: int,
    turn: dict[str, Any],
) -> str:
    turn_index = int(turn.get("turn_index", 0) or 0)
    graph = run.graph or case.reference_graph
    expected = turn.get("expected_target")
    matched = turn.get("matched_target")
    validation = turn.get("bfcl_validation", {})
    retrieval = _inferred_memory_retrieval(run, turn, episode_index)
    update = _inferred_memory_update(
        run, turn, episode_index, turn_index
    )
    calls = _flatten_steps(turn.get("tool_calls", []))
    results = _flatten_steps(turn.get("tool_results", []))
    standard = _ground_truth(case, turn_index)
    error = validation.get("error_message") or validation.get("error_type") or "无"
    success_class = "success" if turn.get("success") else "failure"
    return f"""
    <article class="turn-card {success_class}">
      <header>
        <div>
          <span class="turn-label">Turn {turn_index + 1}</span>
          <strong>{'通过' if turn.get('success') else '失败'}</strong>
        </div>
        <span>尝试 {_e(turn.get('attempt_count', 0))} 次 ·
        输入 {_e(turn.get('input_tokens', 0))} ·
        输出 {_e(turn.get('output_tokens', 0))}</span>
      </header>
      <div class="turn-grid">
        <section>
          <h5>用户要求</h5>
          <p>{_e(_messages_text(_question_messages(case, turn_index)))}</p>
        </section>
        <section>
          <h5>标准答案</h5>
          <pre>{_e(chr(10).join(standard) if standard else '无工具调用')}</pre>
        </section>
        <section>
          <h5>期望节点</h5>
          <p class="node-id">{_e(expected or '—')}</p>
          <p>{_e(_node_text(graph, expected))}</p>
        </section>
        <section>
          <h5>执行后 Milestone（仅轨迹证据）</h5>
          <p>{_e(turn.get('milestone_text') or '未记录')}</p>
          <p class="muted">所选边目标：{_e(matched or '未匹配')}</p>
          <p>{_e(_node_text(graph, matched))}</p>
          <p class="muted">Situation Score：
          {_e(turn.get('match', {}).get('best_score', '—'))}</p>
        </section>
        <section class="wide">
          <h5>记忆检索所得</h5>
          {_render_memory_retrieval(retrieval)}
        </section>
        <section>
          <h5>模型工具调用</h5>
          <pre>{_e(chr(10).join(calls) if calls else '无工具调用')}</pre>
        </section>
        <section>
          <h5>工具返回</h5>
          <pre>{_e(chr(10).join(results) if results else '无返回')}</pre>
        </section>
        <section>
          <h5>BFCL 验证</h5>
          <p>{'通过' if validation.get('valid') else '失败'}</p>
          <pre>{_e(error)}</pre>
        </section>
        <section class="wide">
          <h5>记忆更新状态</h5>
          {_render_memory_update(update)}
        </section>
      </div>
    </article>
    """


def _render_run(case: CaseData, run: RunData | None, label: str) -> str:
    if run is None:
        return f'<section class="run-column"><h3>{_e(label)}</h3><p>无运行数据</p></section>'
    episodes = []
    for position, episode in enumerate(run.episodes, start=1):
        episode_index = int(
            episode.get("episode_index", position - 1) or 0
        )
        completed = int(episode.get("completed_turns", 0) or 0)
        total = case.turn_count
        status = "成功" if episode.get("success") else "失败"
        turns = "".join(
            _render_turn(case, run, episode_index, turn)
            for turn in episode.get("turns", [])
            if isinstance(turn, dict)
        )
        if not turns:
            turns = '<p class="empty">原始日志只有 Episode 摘要，没有逐 Turn 结构化记录。</p>'
        episodes.append(
            f"""
            <details class="episode" {'open' if position == 1 else ''}>
              <summary>
                <strong>Episode {position}</strong>
                <span class="{'ok' if episode.get('success') else 'bad'}">
                  {status} · Turn {completed}/{total}
                </span>
              </summary>
              <div class="episode-meta">
                首次失败 Turn：{_e(episode.get('first_failure_turn') if episode.get('first_failure_turn') is not None else '无')}
                · Episode 耗时：{_e(episode.get('elapsed_seconds', '—'))}s
              </div>
              {turns}
            </details>
            """
        )
    return (
        f'<section class="run-column"><h3>{_e(label)} '
        f'<span>{_success_count(run)}/{_episode_count(run)}</span></h3>'
        f'{"".join(episodes) or "<p>无 Episode 数据</p>"}</section>'
    )


def _render_case(case: CaseData) -> str:
    return f"""
    <section class="case-section" id="{_e(case.case_id)}">
      <header class="case-header">
        <div>
          <span class="eyebrow">{_e(case.category)}</span>
          <h2>{_e(case.case_id)}</h2>
        </div>
        <a href="#top">返回顶部</a>
      </header>
      <details class="standard-answer">
        <summary>题目与标准答案</summary>
        {_render_standard_answer(case)}
      </details>
      <div class="run-grid">
        {_render_run(case, case.baseline, "Baseline")}
        {_render_run(case, case.full, "Full")}
      </div>
    </section>
    """


def render_html(
    cases: list[CaseData],
    source: Path,
    title: str = "Milestone 实验分析",
) -> str:
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_e(title)}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #09111f;
      --panel: #111c2e;
      --panel-2: #16243a;
      --line: #263854;
      --text: #edf4ff;
      --muted: #91a4c1;
      --blue: #5ba7ff;
      --green: #43d6a2;
      --red: #ff7080;
      --amber: #ffc768;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background:
        radial-gradient(circle at 15% 0, #18365f 0, transparent 32rem),
        var(--bg);
      color: var(--text);
      font: 14px/1.6 Inter, ui-sans-serif, system-ui, -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    a {{ color: var(--blue); text-decoration: none; }}
    .shell {{ width: min(1540px, calc(100% - 32px)); margin: 0 auto; }}
    .hero {{ padding: 42px 0 24px; }}
    .hero h1 {{ margin: 6px 0; font-size: clamp(28px, 5vw, 48px); }}
    .hero p, .muted {{ color: var(--muted); }}
    .eyebrow {{
      color: var(--green);
      font-size: 12px;
      font-weight: 800;
      letter-spacing: .12em;
      text-transform: uppercase;
    }}
    .question-list {{
      display: grid;
      gap: 10px;
      margin: 12px 0 34px;
    }}
    .question-overview {{
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
      overflow-x: auto;
      padding: 13px 15px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: rgba(17, 28, 46, .92);
      color: var(--text);
      white-space: nowrap;
    }}
    .question-overview strong {{ position: sticky; left: 0; color: var(--blue); }}
    .baseline-chip, .episode-chip {{
      padding: 3px 9px;
      border-radius: 999px;
      background: #22334e;
    }}
    .episode-chip.is-success {{ color: var(--green); }}
    .episode-chip.is-failure {{ color: var(--red); }}
    .section-title {{ margin: 34px 0 14px; font-size: 22px; }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
    }}
    .metric-card {{
      min-height: 112px;
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: linear-gradient(145deg, var(--panel), var(--panel-2));
    }}
    .metric-label {{ display: block; color: var(--muted); }}
    .metric-value {{
      display: block;
      margin-top: 12px;
      font-size: 20px;
      line-height: 1.35;
      overflow-wrap: anywhere;
    }}
    .case-section {{
      margin: 54px 0;
      padding-top: 10px;
      border-top: 1px solid var(--line);
    }}
    .case-header {{
      display: flex;
      justify-content: space-between;
      align-items: end;
      margin: 20px 0;
    }}
    .case-header h2 {{ margin: 2px 0 0; font-size: 28px; }}
    details {{
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--panel);
    }}
    summary {{ cursor: pointer; user-select: none; }}
    .standard-answer {{ margin-bottom: 18px; }}
    .standard-answer > summary {{
      padding: 14px 16px;
      font-weight: 800;
    }}
    .answer-turn {{ padding: 14px 16px; border-top: 1px solid var(--line); }}
    .answer-turn p {{ white-space: pre-wrap; }}
    .turn-label {{ color: var(--blue); font-weight: 800; }}
    .run-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      align-items: start;
    }}
    .run-column > h3 {{
      display: flex;
      justify-content: space-between;
      margin: 0 0 10px;
    }}
    .run-column > h3 span {{ color: var(--muted); font-size: 14px; }}
    .episode {{ margin-bottom: 10px; }}
    .episode > summary {{
      display: flex;
      justify-content: space-between;
      padding: 13px 15px;
    }}
    .episode-meta {{
      padding: 10px 15px;
      border-top: 1px solid var(--line);
      color: var(--muted);
    }}
    .ok {{ color: var(--green); }}
    .bad {{ color: var(--red); }}
    .turn-card {{
      margin: 10px;
      overflow: hidden;
      border: 1px solid var(--line);
      border-left: 3px solid var(--red);
      border-radius: 10px;
      background: #0c1626;
    }}
    .turn-card.success {{ border-left-color: var(--green); }}
    .turn-card > header {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
    }}
    .turn-card > header strong {{ margin-left: 8px; color: var(--text); }}
    .turn-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .turn-grid > section {{
      min-width: 0;
      padding: 13px 14px;
      border-right: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
    }}
    .turn-grid > section.wide {{ grid-column: 1 / -1; }}
    h5 {{ margin: 0 0 8px; color: var(--amber); font-size: 13px; }}
    p {{ margin: 6px 0; white-space: pre-wrap; overflow-wrap: anywhere; }}
    pre {{
      max-height: 320px;
      margin: 8px 0 0;
      overflow: auto;
      padding: 10px;
      border-radius: 8px;
      background: #07101d;
      color: #d7e7ff;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font: 12px/1.55 ui-monospace, SFMono-Regular, Consolas, monospace;
    }}
    .node-id {{ color: var(--blue); font-weight: 800; }}
    .compact-dl {{
      display: grid;
      grid-template-columns: 120px minmax(0, 1fr);
      margin: 0;
    }}
    .compact-dl dt {{ color: var(--muted); }}
    .compact-dl dd {{ margin: 0; overflow-wrap: anywhere; }}
    .subblock {{ margin-top: 10px; }}
    .subblock > span, .summary-diff span {{
      color: var(--muted);
      font-size: 12px;
    }}
    .summary-diff {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-top: 10px;
    }}
    .empty {{ padding: 14px; color: var(--muted); }}
    footer {{ padding: 30px 0 54px; color: var(--muted); }}
    @media (max-width: 980px) {{
      .run-grid {{ grid-template-columns: 1fr; }}
      .turn-grid {{ grid-template-columns: 1fr; }}
      .turn-grid > section.wide {{ grid-column: auto; }}
    }}
    @media (max-width: 620px) {{
      .shell {{ width: min(100% - 20px, 1540px); }}
      .metric-grid {{ grid-template-columns: 1fr 1fr; }}
      .metric-card {{ min-height: 96px; padding: 12px; }}
      .metric-value {{ font-size: 17px; }}
      .turn-card > header {{ display: block; }}
      .summary-diff {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="shell" id="top">
    <header class="hero">
      <span class="eyebrow">BFCL · Milestone Stage 1</span>
      <h1>{_e(title)}</h1>
      <p>来源：{_e(source)} · 生成时间：{_e(generated_at)}</p>
    </header>

    <section aria-labelledby="question-summary-title">
      <h2 class="section-title" id="question-summary-title">每题概要</h2>
      <div class="question-list">
        {_render_question_overview(cases)}
      </div>
    </section>

    <section aria-labelledby="overall-title">
      <h2 class="section-title" id="overall-title">总体方案效果</h2>
      <div class="metric-grid">
        {_render_overall(cases)}
      </div>
    </section>

    <section aria-labelledby="case-title">
      <h2 class="section-title" id="case-title">逐题分析</h2>
      {''.join(_render_case(case) for case in cases)}
    </section>

    <footer>此文件不依赖网络，可直接在浏览器中打开。</footer>
  </main>
</body>
</html>
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Milestone experiment log or batch directory into "
            "one self-contained HTML dashboard."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="A run .log file, logs directory, result directory, or batch directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output HTML path. Defaults next to the input.",
    )
    parser.add_argument(
        "--title",
        default="Milestone 实验分析",
        help="Dashboard title.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input does not exist: {input_path}")
    runs = discover_runs(input_path)
    cases = build_cases(runs)
    if not cases:
        raise SystemExit(
            "No Baseline or Full run was found in the supplied log/path."
        )
    output = args.output
    if output is None:
        if input_path.is_file():
            output = input_path.with_name(
                f"{input_path.stem}_dashboard.html"
            )
        else:
            output = input_path / "milestone_dashboard.html"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_html(cases, input_path, args.title),
        encoding="utf-8",
    )
    print(f"HTML written to {output}")
    print(f"cases={len(cases)} runs={len(runs)}")


if __name__ == "__main__":
    main()
