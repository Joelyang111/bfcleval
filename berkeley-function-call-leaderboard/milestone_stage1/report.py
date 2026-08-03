from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from .graph_store import GraphStore
from .schemas import EpisodeResult, dataclass_to_dict


def write_reports(
    output_dir: str | Path,
    episodes: list[EpisodeResult],
    graph: GraphStore,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = _episode_rows(episodes)
    with (output / "episode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    edge_rows = []
    edge_outcomes: dict[str, dict[str, int]] = {}
    for episode in episodes:
        for turn in episode.turns:
            if turn.edge_id is None:
                continue
            outcome = edge_outcomes.setdefault(
                turn.edge_id, {"successful_turns": 0, "failed_turns": 0}
            )
            outcome[
                "successful_turns" if turn.success else "failed_turns"
            ] += 1
    for edge in graph.data.edges.values():
        outcome = edge_outcomes.get(
            edge.edge_id, {"successful_turns": 0, "failed_turns": 0}
        )
        edge_rows.append(
            {
                "edge_id": edge.edge_id,
                "source": edge.source,
                "target": edge.target,
                "support_count": edge.support_count,
                "version_count": len(edge.versions),
                "last_operation": (
                    edge.versions[-1].operation if edge.versions else ""
                ),
                **outcome,
            }
        )
    with (output / "edge_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = [
            "edge_id",
            "source",
            "target",
            "support_count",
            "version_count",
            "last_operation",
            "successful_turns",
            "failed_turns",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(edge_rows)

    successful = sum(item.success for item in episodes)
    summary = {
        "episodes": len(episodes),
        "successful_episodes": successful,
        "accuracy": successful / len(episodes) if episodes else None,
        "nodes": len(graph.data.nodes),
        "edges": len(graph.data.edges),
        "parallel_edges": _parallel_edge_count(graph),
        "stored_failures": len(graph.data.failed_trajectories),
        "edge_versions": sum(
            len(edge.versions) for edge in graph.data.edges.values()
        ),
        "operations": _operation_counts(graph),
        "total_input_tokens": sum(
            sum(turn.input_tokens for turn in episode.turns)
            for episode in episodes
        ),
        "total_output_tokens": sum(
            sum(turn.output_tokens for turn in episode.turns)
            for episode in episodes
        ),
        "total_tool_calls": sum(
            sum(
                len(step)
                for turn in episode.turns
                for step in turn.tool_calls
            )
            for episode in episodes
        ),
        "total_query_latency_seconds": round(
            sum(
                sum(turn.query_latency_seconds for turn in episode.turns)
                for episode in episodes
            ),
            6,
        ),
        "total_attempts": sum(
            sum(turn.attempt_count for turn in episode.turns)
            for episode in episodes
        ),
        "step_limit_terminations": sum(
            int(turn.step_limit_reached)
            for episode in episodes
            for turn in episode.turns
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(
        output / "success_trajectories.jsonl",
        list(graph.data.successful_trajectories.values()),
    )
    _write_jsonl(
        output / "failure_trajectories.jsonl",
        list(graph.data.failed_trajectories.values()),
    )
    _write_learning_curve(output / "learning_curve.svg", rows)
    return summary


def _episode_rows(episodes: list[EpisodeResult]) -> list[dict[str, Any]]:
    rows = []
    window: list[int] = []
    for episode in episodes:
        window.append(int(episode.success))
        window = window[-10:]
        rows.append(
            {
                "episode": episode.episode_index,
                "mode": episode.mode,
                "success": int(episode.success),
                "rolling_accuracy_10": round(sum(window) / len(window), 4),
                "completed_turns": episode.completed_turns,
                "first_failure_turn": (
                    "" if episode.first_failure_turn is None else episode.first_failure_turn
                ),
                "elapsed_seconds": episode.elapsed_seconds,
                "input_tokens": sum(
                    turn.input_tokens for turn in episode.turns
                ),
                "output_tokens": sum(
                    turn.output_tokens for turn in episode.turns
                ),
                "tool_calls": sum(
                    len(step)
                    for turn in episode.turns
                    for step in turn.tool_calls
                ),
                "query_latency_seconds": round(
                    sum(
                        turn.query_latency_seconds
                        for turn in episode.turns
                    ),
                    6,
                ),
                "attempts": sum(
                    turn.attempt_count for turn in episode.turns
                ),
                "query_steps": sum(
                    turn.query_steps for turn in episode.turns
                ),
                "step_limit_reached": int(
                    any(
                        turn.step_limit_reached
                        for turn in episode.turns
                    )
                ),
            }
        )
    return rows


def _parallel_edge_count(graph: GraphStore) -> int:
    pairs: dict[tuple[str, str], int] = {}
    for edge in graph.data.edges.values():
        pair = (edge.source, edge.target)
        pairs[pair] = pairs.get(pair, 0) + 1
    return sum(max(0, count - 1) for count in pairs.values())


def _operation_counts(graph: GraphStore) -> dict[str, int]:
    counts = {
        "KEEP": 0,
        "ADD": 0,
        "REFINE": 0,
        "EDIT": 0,
        "DELETE": 0,
    }
    for edge in graph.data.edges.values():
        for version in edge.versions:
            operations = [
                item
                for item in version.operation.upper().split("+")
                if item
            ]
            for operation in operations or ["KEEP"]:
                counts[operation] = counts.get(operation, 0) + 1
    return counts


def _write_learning_curve(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 900, 420
    left, top, chart_w, chart_h = 70, 50, 780, 300
    points = []
    if rows:
        denominator = max(1, len(rows) - 1)
        for index, row in enumerate(rows):
            x = left + index / denominator * chart_w
            y = top + (1 - float(row["rolling_accuracy_10"])) * chart_h
            points.append(f"{x:.2f},{y:.2f}")
    polyline = " ".join(points)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="#f8fafc"/>
<text x="32" y="30" font-family="sans-serif" font-size="20" font-weight="700">Milestone Stage-1 Learning Curve</text>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#334155"/>
<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#334155"/>
<line x1="{left}" y1="{top}" x2="{left + chart_w}" y2="{top}" stroke="#cbd5e1"/>
<line x1="{left}" y1="{top + chart_h / 2}" x2="{left + chart_w}" y2="{top + chart_h / 2}" stroke="#cbd5e1"/>
<text x="25" y="{top + 5}" font-family="sans-serif" font-size="13">1.0</text>
<text x="25" y="{top + chart_h / 2 + 5}" font-family="sans-serif" font-size="13">0.5</text>
<text x="25" y="{top + chart_h + 5}" font-family="sans-serif" font-size="13">0.0</text>
<text x="{left + chart_w / 2}" y="{height - 25}" text-anchor="middle" font-family="sans-serif" font-size="14">Episode</text>
<polyline points="{html.escape(polyline)}" fill="none" stroke="#2563eb" stroke-width="3"/>
</svg>"""
    path.write_text(svg, encoding="utf-8")


def _write_jsonl(path: Path, values: list[Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(
                json.dumps(
                    dataclass_to_dict(value), ensure_ascii=False
                )
                + "\n"
            )
