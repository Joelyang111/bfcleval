from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from .bfcl_adapter import REPO_ROOT, load_case
from .config import ExperimentConfig
from .embedding import build_embedder
from .episode_runner import EpisodeRunner
from .graph_store import GraphStore
from .gt_builder import GroundTruthGraphBuilder
from .memory_generator import build_memory_generator
from .report import write_reports
from .schemas import dataclass_to_dict
from .utils import append_jsonl


def load_env_file(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(
            key.strip(), value.strip().strip('"').strip("'")
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Turn-level milestone graph experiment for BFCL multi-turn."
    )
    parser.add_argument("--config", default=None, help="Optional JSON config.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-gt", help="Build a graph from BFCL GT.")
    build.add_argument("--case-id", default=None)
    build.add_argument("--output", type=Path, required=True)

    run = subparsers.add_parser("run", help="Run repeated episodes.")
    run.add_argument("--graph", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--case-id", default=None)
    run.add_argument("--episodes", type=int, default=None)
    run.add_argument(
        "--mode",
        choices=["baseline", "milestone_only", "full"],
        default=None,
    )
    run.add_argument("--agent", choices=["gt", "model"], default=None)
    run.add_argument("--agent-model", default=None)

    inspect = subparsers.add_parser("inspect", help="Print graph statistics.")
    inspect.add_argument("--graph", type=Path, required=True)
    return parser


def main() -> None:
    load_env_file()
    args = _parser().parse_args()
    config = ExperimentConfig.load(args.config)
    if getattr(args, "case_id", None):
        config.case_id = args.case_id
    if getattr(args, "episodes", None) is not None:
        config.episodes = args.episodes
    if getattr(args, "mode", None):
        config.mode = args.mode
    if getattr(args, "agent", None):
        config.agent.provider = args.agent
    if getattr(args, "agent_model", None):
        config.agent.model = args.agent_model

    embedder = build_embedder(config.embedding)
    if args.command == "inspect":
        graph = GraphStore.load(args.graph, embedder, config.thresholds)
        print(
            json.dumps(
                {
                    "case_id": graph.data.case_id,
                    "nodes": len(graph.data.nodes),
                    "edges": len(graph.data.edges),
                    "turns": len(graph.data.timeline),
                    "success_trajectories": len(
                        graph.data.successful_trajectories
                    ),
                    "failures": sum(
                        len(node.failures)
                        for node in graph.data.nodes.values()
                    ),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    generator = build_memory_generator(config.generator)
    case = load_case(config.case_id)
    if args.command == "build-gt":
        graph = GraphStore.create(case.case_id, embedder, config.thresholds)
        GroundTruthGraphBuilder(case, graph, generator).build()
        graph.save(args.output)
        print(f"Graph written to {args.output}")
        print(
            f"nodes={len(graph.data.nodes)} edges={len(graph.data.edges)} "
            f"turns={len(graph.data.timeline)}"
        )
        return

    graph = GraphStore.load(args.graph, embedder, config.thresholds)
    if graph.data.case_id != case.case_id:
        raise SystemExit(
            f"Graph belongs to {graph.data.case_id}, not {case.case_id}."
        )
    output_dir = args.output_dir or Path(config.output_root) / (
        datetime.now().strftime("%Y%m%d-%H%M%S")
        + f"_{case.case_id}_{config.mode}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    config.save(output_dir / "config.json")
    runner = EpisodeRunner(case, graph, generator, config)
    episodes = []
    for episode_index in range(config.episodes):
        result = runner.run_episode(episode_index)
        episodes.append(result)
        append_jsonl(output_dir / "episode_traces.jsonl", result)
        graph.save(output_dir / "graph.json")
        print(
            f"episode={episode_index} success={result.success} "
            f"completed_turns={result.completed_turns} "
            f"first_failure={result.first_failure_turn}"
        )
    summary = write_reports(output_dir, episodes, graph)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Run written to {output_dir}")


if __name__ == "__main__":
    main()
