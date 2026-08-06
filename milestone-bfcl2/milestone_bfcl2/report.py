from __future__ import annotations

import html
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .config import ExperimentConfig
from .domain import EpisodeExecution
from .runner import ExperimentResult
from .utils import atomic_write_text


def write_run_outputs(
    output_dir: str | Path,
    result: ExperimentResult,
    config: ExperimentConfig,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config.save(output / "config.json")
    result.graph.save(output / "graph.json")
    _write_jsonl(output / "baseline_episode_traces.jsonl", result.baseline_episodes)
    _write_jsonl(output / "stage2_episode_traces.jsonl", result.stage2_episodes)
    _write_jsonl(
        output / "trajectories.jsonl",
        result.graph.data.trajectories.values(),
    )
    _write_jsonl(output / "graph_update_events.jsonl", result.graph.data.events)
    summary = build_summary(result)
    atomic_write_text(
        output / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    atomic_write_text(output / "dashboard.html", render_dashboard(result, summary))
    return summary


def build_summary(result: ExperimentResult) -> dict[str, Any]:
    graph = result.graph.data
    baseline_total = len(result.baseline_episodes)
    stage2_total = len(result.stage2_episodes)
    baseline_success = sum(item.success for item in result.baseline_episodes)
    stage2_success = sum(item.success for item in result.stage2_episodes)
    baseline_accuracy = baseline_success / baseline_total if baseline_total else None
    stage2_accuracy = stage2_success / stage2_total if stage2_total else None
    return {
        "baseline_episodes": baseline_total,
        "baseline_successes": baseline_success,
        "baseline_accuracy": baseline_accuracy,
        "stage2_episodes": stage2_total,
        "stage2_successes": stage2_success,
        "stage2_accuracy": stage2_accuracy,
        "accuracy_delta": (
            stage2_accuracy - baseline_accuracy
            if stage2_accuracy is not None and baseline_accuracy is not None
            else None
        ),
        "graph_version": graph.graph_version,
        "milestone_nodes": len(graph.nodes),
        "tool_summary_edges": len(graph.edges),
        "clusters": len(graph.clusters),
        "insights": len(graph.insights),
        "success_trajectories": sum(item.success for item in graph.trajectories.values()),
        "failure_trajectories": sum(not item.success for item in graph.trajectories.values()),
        "tool_summary_versions": sum(len(edge.versions) for edge in graph.edges.values()),
        "insight_versions": sum(len(insight.versions) for insight in graph.insights.values()),
        "graph_update_events": len(graph.events),
        "batches": len(graph.batches),
        "average_baseline_seconds": _average(item.elapsed_seconds for item in result.baseline_episodes),
        "average_stage2_seconds": _average(item.elapsed_seconds for item in result.stage2_episodes),
        "baseline_input_tokens": sum(
            turn.input_tokens for episode in result.baseline_episodes for turn in episode.turns
        ),
        "stage2_input_tokens": sum(
            turn.input_tokens for episode in result.stage2_episodes for turn in episode.turns
        ),
    }


def render_dashboard(result: ExperimentResult, summary: dict[str, Any]) -> str:
    graph = result.graph.data
    cases: dict[str, dict[str, list[EpisodeExecution]]] = defaultdict(
        lambda: {"baseline": [], "stage2": []}
    )
    for episode in result.baseline_episodes + result.stage2_episodes:
        cases[episode.case_id][episode.mode].append(episode)

    metrics = [
        ("Baseline 正确率", _percent(summary["baseline_accuracy"])),
        ("Stage 2 正确率", _percent(summary["stage2_accuracy"])),
        ("准确率变化", _delta(summary["accuracy_delta"])),
        ("Milestone 节点", str(summary["milestone_nodes"])),
        ("Tool-summary 边", str(summary["tool_summary_edges"])),
        ("Insight 节点", str(summary["insights"])),
        ("成功 / 失败轨迹", f"{summary['success_trajectories']} / {summary['failure_trajectories']}"),
        ("图版本 / 批次数", f"{summary['graph_version']} / {summary['batches']}"),
    ]
    metric_html = "".join(
        f'<article class="metric"><span>{_h(label)}</span><strong>{_h(value)}</strong></article>'
        for label, value in metrics
    )

    case_overview = "".join(
        _case_overview(case_id, groups) for case_id, groups in sorted(cases.items())
    ) or '<p class="empty">没有 episode 数据。</p>'
    case_sections = "".join(
        _case_section(case_id, groups) for case_id, groups in sorted(cases.items())
    )
    batches = "".join(
        f"<tr><td>{batch.batch_id}</td><td>{_h(batch.mode)}</td>"
        f"<td>{batch.graph_version_before} → {batch.graph_version_after}</td>"
        f"<td>{_h(' → '.join(batch.serial_merge_order))}</td></tr>"
        for batch in graph.batches
    ) or '<tr><td colspan="4" class="empty">没有 Stage 2 合并批次。</td></tr>'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Milestone BFCL2 实验分析</title>
<style>{_CSS}</style>
</head>
<body>
<main class="shell">
  <header class="hero">
    <span class="eyebrow">BFCL · MILESTONE STAGE 2</span>
    <h1>Milestone BFCL2 实验分析</h1>
    <p>Episode 并发执行 · 逐 Turn 在线建图 · 批末 Tool Summary/Cluster/Insight 并行提取 · Baseline 对照</p>
  </header>
  <section>
    <h2>每题概要</h2>
    <div class="case-list">{case_overview}</div>
  </section>
  <section>
    <h2>总体效果</h2>
    <div class="metrics">{metric_html}</div>
  </section>
  <section>
    <h2>Stage 2 图结构</h2>
    <div class="graph-panel">{_graph_svg(result)}</div>
    <div class="graph-grid">
      <details open><summary>Milestone 与 Cluster</summary>{_clusters_html(result)}</details>
      <details open><summary>Tool Summary Edge</summary>{_edges_html(result)}</details>
      <details open><summary>Insight / Skill</summary>{_insights_html(result)}</details>
    </div>
  </section>
  <section>
    <h2>并发批次与批末派生更新</h2>
    <div class="table-wrap"><table><thead><tr><th>批次</th><th>模式</th><th>图版本</th><th>Episode（排序展示）</th></tr></thead><tbody>{batches}</tbody></table></div>
  </section>
  <section>
    <h2>逐题分析</h2>
    {case_sections}
  </section>
  <section>
    <h2>图更新事件</h2>
    {_events_html(result)}
  </section>
</main>
</body>
</html>"""


def _case_overview(case_id: str, groups: dict[str, list[EpisodeExecution]]) -> str:
    chips = []
    for mode in ("baseline", "stage2"):
        episodes = sorted(groups[mode], key=lambda item: item.repetition)
        success = sum(item.success for item in episodes)
        chips.append(f'<span class="chip">{mode}: {success}/{len(episodes)}</span>')
        chips.extend(
            f'<span class="chip {"ok" if item.success else "bad"}">R{item.repetition + 1}: '
            f'{sum(turn.success for turn in item.turns)}/{len(item.turns)}</span>'
            for item in episodes
        )
    return f'<a class="case-overview" href="#{_id(case_id)}"><strong>{_h(case_id)}</strong>{"".join(chips)}</a>'


def _case_section(case_id: str, groups: dict[str, list[EpisodeExecution]]) -> str:
    columns = []
    for mode in ("baseline", "stage2"):
        episodes = sorted(groups[mode], key=lambda item: item.repetition)
        cards = "".join(_episode_html(item) for item in episodes)
        columns.append(
            f'<div class="run-column"><h3>{mode.title()} <span>{sum(item.success for item in episodes)}/{len(episodes)}</span></h3>{cards or "<p class=empty>未运行</p>"}</div>'
        )
    return f'<article class="case" id="{_id(case_id)}"><h2>{_h(case_id)}</h2><div class="run-grid">{"".join(columns)}</div></article>'


def _episode_html(episode: EpisodeExecution) -> str:
    turns = "".join(_turn_html(turn) for turn in episode.turns)
    error = f'<pre>{_h(episode.error)}</pre>' if episode.error else ""
    official_validation = (
        f'<details><summary>官方 BFCL 最终判分</summary><pre>{_j(episode.bfcl_validation)}</pre></details>'
        if episode.bfcl_validation
        else ""
    )
    return (
        f'<details class="episode"><summary><strong>Episode {episode.repetition + 1}</strong>'
        f'<span class="{"ok" if episode.success else "bad"}">{"成功" if episode.success else "失败"}</span></summary>'
        f'<div class="episode-meta">batch={episode.batch_id} · worker={episode.worker_id} · '
        f'{episode.elapsed_seconds:.3f}s · turns={len(episode.turns)}</div>{official_validation}{error}{turns}</details>'
    )


def _turn_html(turn) -> str:
    injection = turn.memory_injection
    evidence = "".join(
        f'<details class="evidence"><summary>{_h(item.evidence_type)} · {item.source_id} · '
        f'sim={item.similarity:.4f} · confidence={item.confidence:.4f} · {_h(item.granularity)}</summary>'
        f'<pre>{_h(item.content)}</pre></details>'
        for item in injection.evidence
    ) or '<p class="empty">未注入图记忆。</p>'
    destination = (
        f'<pre>{_h(json.dumps(asdict(turn.destination_summary), ensure_ascii=False, indent=2))}</pre>'
        if turn.destination_summary
        else '<p class="empty">执行失败，没有 destination milestone。</p>'
    )
    return f"""<article class="turn {"success" if turn.success else "failure"}">
<header><strong>Turn {turn.turn_index}</strong><span class="{"ok" if turn.success else "bad"}">{"通过" if turn.success else "失败"}</span></header>
<div class="turn-grid">
  <section><h4>用户 Query</h4><pre>{_j(turn.query_messages)}</pre></section>
  <section><h4>BFCL Checker</h4><pre>{_j(turn.bfcl_validation)}</pre></section>
  <section><h4>Source Milestone</h4><pre>{_h(json.dumps(asdict(turn.source_summary), ensure_ascii=False, indent=2))}</pre></section>
  <section><h4>Destination Milestone</h4>{destination}</section>
  <section><h4>工具调用</h4><pre>{_j(turn.tool_calls)}</pre></section>
  <section><h4>工具结果</h4><pre>{_j(turn.tool_results)}</pre></section>
  <section class="wide"><h4>Milestone 检索</h4><p>matched={_h(injection.matched_node_id or 'none')} · similarity={injection.match_similarity:.4f}</p><pre>{_j(injection.candidates)}</pre></section>
  <section class="wide"><h4>注入证据</h4>{evidence}</section>
  <section class="wide"><h4>最终注入 Prompt</h4><pre>{_h(injection.prompt_text)}</pre></section>
  <section class="wide"><h4>模型原始响应</h4><pre>{_j(turn.raw_responses)}</pre></section>
</div></article>"""


def _clusters_html(result: ExperimentResult) -> str:
    graph = result.graph.data
    cards = []
    for node_id, node in sorted(graph.nodes.items()):
        cluster = graph.clusters.get(node_id)
        members = "、".join(
            f"{item.node_id} ({item.similarity:.3f})" for item in (cluster.members if cluster else [])
        )
        cards.append(
            f'<article class="compact"><strong>{node_id}</strong><span>{_h(node.summary.user_query)}</span>'
            f'<p>stage: {_h(node.summary.current_stage)}</p><p>cluster: {_h(members or "未建立")}</p>'
            f'<pre>{_h(node.summary.embedding_text())}</pre></article>'
        )
    return '<div class="compact-grid">' + "".join(cards) + "</div>"


def _edges_html(result: ExperimentResult) -> str:
    cards = []
    for edge in sorted(result.graph.data.edges.values(), key=lambda item: item.edge_id):
        destination = edge.destination_node_id or "待成功后确定"
        versions = "".join(
            f'<details><summary>v{version.version} · batch {version.batch_id} · '
            f'{_h("/".join(item.operation for item in version.operations))}</summary>'
            f'<pre>{_j(asdict(version))}</pre></details>'
            for version in edge.versions
        )
        cards.append(
            f'<article class="compact"><strong>{edge.edge_id}: {edge.source_node_id} → {_h(destination)}</strong>'
            f'<p>success={len(edge.success_trajectory_ids)} · failure={len(edge.failure_trajectory_ids)} · support insight={_h(", ".join(edge.supported_insight_ids) or "none")}</p>'
            f'<pre>{_h(edge.text())}</pre>{versions}</article>'
        )
    return '<div class="compact-grid">' + ("".join(cards) or '<p class="empty">没有边。</p>') + "</div>"


def _insights_html(result: ExperimentResult) -> str:
    cards = []
    for insight in sorted(result.graph.data.insights.values(), key=lambda item: item.insight_id):
        versions = "".join(
            f'<details><summary>v{version.version} · {_h(version.trigger)} · batch {version.batch_id}</summary><pre>{_j(asdict(version))}</pre></details>'
            for version in insight.versions
        )
        cards.append(
            f'<article class="compact"><strong>{insight.insight_id} · owner {insight.owner_node_id}</strong>'
            f'<p>support: {_h(", ".join(insight.support_edge_ids))}</p>'
            f'<p>small-change={insight.small_change_count} · major-pending={str(insight.major_change_pending).lower()}</p>'
            f'<pre>{_h(insight.text())}</pre>{versions}</article>'
        )
    return '<div class="compact-grid">' + ("".join(cards) or '<p class="empty">尚无 insight。</p>') + "</div>"


def _events_html(result: ExperimentResult) -> str:
    rows = "".join(
        f'<tr><td>{event.event_id}</td><td>{event.batch_id}</td><td>{_h(event.episode_id)}</td>'
        f'<td>{event.turn_index}</td><td>{_h(event.event_type)}</td><td>{_h(event.target_id)}</td>'
        f'<td><details><summary>detail</summary><pre>{_j(event.detail)}</pre></details></td></tr>'
        for event in result.graph.data.events
    ) or '<tr><td colspan="7" class="empty">没有更新事件。</td></tr>'
    return f'<div class="table-wrap"><table><thead><tr><th>ID</th><th>批次</th><th>Episode</th><th>Turn</th><th>事件</th><th>目标</th><th>详情</th></tr></thead><tbody>{rows}</tbody></table></div>'


def _graph_svg(result: ExperimentResult) -> str:
    graph = result.graph.data
    nodes = sorted(graph.nodes.values(), key=lambda item: item.node_id)
    if not nodes:
        return '<p class="empty">图尚未产生节点。</p>'
    width = max(900, min(1800, 220 * max(4, len(nodes))))
    height = 430
    positions: dict[str, tuple[float, float]] = {}
    gap = width / (len(nodes) + 1)
    for index, node in enumerate(nodes, 1):
        positions[node.node_id] = (gap * index, 120)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Stage 2 graph">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#5ba7ff"/></marker></defs>',
    ]
    for edge in graph.edges.values():
        if edge.source_node_id not in positions:
            continue
        sx, sy = positions[edge.source_node_id]
        if edge.destination_node_id is None:
            direction = -1 if sx > width - 140 else 1
            dx, dy = sx + direction * 90, sy + 78
            parts.append(
                f'<line x1="{sx+direction*30}" y1="{sy+22}" x2="{dx}" y2="{dy}" '
                f'stroke="#ffc768" stroke-dasharray="6 5" marker-end="url(#arrow)"/>'
                f'<text x="{(sx+dx)/2}" y="{(sy+dy)/2-8}" text-anchor="middle">{_h(edge.edge_id)} · pending</text>'
            )
            continue
        if edge.destination_node_id not in positions:
            continue
        dx, dy = positions[edge.destination_node_id]
        if edge.source_node_id == edge.destination_node_id:
            parts.append(f'<path d="M {sx-22} {sy-28} C {sx-65} {sy-95}, {sx+65} {sy-95}, {sx+22} {sy-28}" fill="none" stroke="#5ba7ff" marker-end="url(#arrow)"/><text x="{sx}" y="{sy-82}" text-anchor="middle">{_h(edge.edge_id)}</text>')
        else:
            parts.append(f'<line x1="{sx+32}" y1="{sy}" x2="{dx-32}" y2="{dy}" stroke="#5ba7ff" marker-end="url(#arrow)"/><text x="{(sx+dx)/2}" y="{sy-10}" text-anchor="middle">{_h(edge.edge_id)}</text>')
    for node in nodes:
        x, y = positions[node.node_id]
        parts.append(f'<circle cx="{x}" cy="{y}" r="36" fill="#33285f" stroke="#a996ff" stroke-width="2"/><text x="{x}" y="{y+5}" text-anchor="middle" class="svg-label">{_h(node.node_id)}</text>')
    for insight in graph.insights.values():
        if insight.owner_node_id not in positions:
            continue
        x, _ = positions[insight.owner_node_id]
        iy = 310
        parts.append(f'<line x1="{x}" y1="156" x2="{x}" y2="{iy-35}" stroke="#43d6a2" stroke-dasharray="6 5"/><rect x="{x-55}" y="{iy-30}" width="110" height="60" rx="8" fill="#173b38" stroke="#43d6a2"/><text x="{x}" y="{iy+5}" text-anchor="middle" class="svg-label">{_h(insight.insight_id)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _write_jsonl(path: Path, values: Iterable[Any]) -> None:
    lines = [json.dumps(asdict(value), ensure_ascii=False) for value in values]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _average(values: Iterable[float]) -> float | None:
    items = list(values)
    return round(sum(items) / len(items), 6) if items else None


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _delta(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.1f} pp"


def _h(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _j(value: Any) -> str:
    return _h(json.dumps(value, ensure_ascii=False, indent=2))


def _id(value: str) -> str:
    return "case-" + "".join(character if character.isalnum() else "-" for character in value)


_CSS = r"""
:root{color-scheme:dark;--bg:#09111f;--panel:#111c2e;--panel2:#16243a;--line:#2b3d59;--text:#edf4ff;--muted:#91a4c1;--blue:#5ba7ff;--green:#43d6a2;--red:#ff7080;--amber:#ffc768}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:radial-gradient(circle at 12% 0,#18365f 0,transparent 34rem),var(--bg);color:var(--text);font:14px/1.6 Inter,ui-sans-serif,system-ui,sans-serif}.shell{width:min(1580px,calc(100% - 32px));margin:auto}.hero{padding:42px 0 20px}.hero h1{margin:6px 0;font-size:clamp(30px,5vw,50px)}.hero p,.empty{color:var(--muted)}.eyebrow{color:var(--green);font-size:12px;font-weight:800;letter-spacing:.12em}h2{margin:38px 0 15px}h3{display:flex;justify-content:space-between}h4{margin:0 0 8px;color:var(--amber)}a{color:inherit;text-decoration:none}.case-list{display:grid;gap:9px}.case-overview{display:flex;gap:9px;align-items:center;overflow:auto;white-space:nowrap;padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:var(--panel)}.case-overview strong{color:var(--blue);position:sticky;left:0;background:var(--panel)}.chip{padding:3px 9px;border-radius:999px;background:#22334e}.ok{color:var(--green)}.bad{color:var(--red)}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}.metric{padding:16px;min-height:105px;border:1px solid var(--line);border-radius:14px;background:linear-gradient(145deg,var(--panel),var(--panel2))}.metric span{color:var(--muted);display:block}.metric strong{font-size:22px;display:block;margin-top:13px}.graph-panel{overflow:auto;padding:14px;border:1px solid var(--line);border-radius:14px;background:#0b1524}.graph-panel svg{width:100%;min-width:850px;max-height:440px}.graph-panel text{fill:var(--muted);font-size:12px}.graph-panel .svg-label{fill:var(--text);font-size:14px;font-weight:800}.graph-grid,.compact-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px;margin-top:12px}.graph-grid>details,.compact{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:12px}.graph-grid>details>summary{font-weight:800;color:var(--blue)}.compact{min-width:0}.compact>strong{color:var(--blue)}.compact>span{display:block;color:var(--muted);overflow-wrap:anywhere}.compact p{margin:5px 0}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:760px}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--muted);background:#0c1728}.case{margin:50px 0;border-top:1px solid var(--line)}.run-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.episode,.evidence{border:1px solid var(--line);border-radius:11px;background:var(--panel);margin-bottom:10px}.episode>summary,.evidence>summary{display:flex;justify-content:space-between;gap:10px;padding:12px 14px;cursor:pointer}.episode-meta{padding:8px 14px;border-top:1px solid var(--line);color:var(--muted)}.turn{margin:10px;border:1px solid var(--line);border-left:3px solid var(--red);border-radius:10px;overflow:hidden;background:#0b1524}.turn.success{border-left-color:var(--green)}.turn>header{display:flex;justify-content:space-between;padding:11px 13px;border-bottom:1px solid var(--line)}.turn-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}.turn-grid>section{min-width:0;padding:12px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}.turn-grid>.wide{grid-column:1/-1}pre{max-height:360px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;padding:10px;border-radius:8px;background:#07101d;color:#d7e7ff;font:12px/1.55 ui-monospace,Consolas,monospace}summary{cursor:pointer}@media(max-width:980px){.run-grid,.turn-grid{grid-template-columns:1fr}.turn-grid>.wide{grid-column:auto}}@media(max-width:620px){.shell{width:min(100% - 18px,1580px)}.metrics{grid-template-columns:1fr 1fr}.graph-grid,.compact-grid{grid-template-columns:1fr}}
"""
