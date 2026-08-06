from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .bfcl_runtime import BFCLRuntime
from .config import ExperimentConfig
from .embedding import build_embedder
from .generator import build_generator
from .graph import GraphStore
from .domain import EpisodeExecution
from .report import write_run_outputs
from .runner import ExperimentRunner


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online Stage-2 milestone/trajectory/insight graph for BFCL"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run Baseline and Stage-2 experiments")
    run.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.example.json")
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--graph", type=Path, default=None, help="Optional existing graph.json")
    run.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Resume from a checkpoint directory produced by a prior run",
    )

    inspect = subparsers.add_parser("inspect", help="Print graph statistics")
    inspect.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.example.json")
    inspect.add_argument("--graph", type=Path, required=True)

    validate = subparsers.add_parser("validate-config", help="Validate configuration and BFCL path")
    validate.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.example.json")
    return parser


def _resolve_repo_path(config: ExperimentConfig, config_path: Path) -> Path:
    candidate = Path(config.bfcl_repo_path).expanduser()
    if not candidate.is_absolute():
        candidate = config_path.resolve().parent / candidate
    return candidate.resolve()


def _load_episode_traces(path: Path) -> list[EpisodeExecution]:
    if not path.exists():
        return []
    episodes: list[EpisodeExecution] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            episodes.append(EpisodeExecution.from_dict(json.loads(line)))
    return episodes


def main() -> None:
    args = _parser().parse_args()
    config = ExperimentConfig.load(args.config)
    repo_path = _resolve_repo_path(config, args.config)
    if args.command == "validate-config":
        runtime = BFCLRuntime(repo_path)
        cases = [
            runtime.load_case(selector)
            for selector in config.resolved_case_ids()
        ]
        print(
            json.dumps(
                {
                    "valid": True,
                    "bfcl_repo_path": str(repo_path),
                    "cases": [runtime.case_id(case) for case in cases],
                    "cluster_k": config.graph.cluster_k,
                    "milestone_identity_threshold": (
                        config.graph.milestone_identity_threshold
                    ),
                    "tool_summary_injection_threshold": (
                        config.graph.tool_summary_injection_threshold
                    ),
                    "trajectory_injection_threshold": (
                        config.graph.trajectory_injection_threshold
                    ),
                    "embedding_provider": config.embedding.provider,
                    "embedding_model": config.embedding.model,
                    "concurrency": config.concurrency,
                    "graph_rebuild_interval": config.resolved_graph_rebuild_interval(),
                    "repetitions_per_case": config.repetitions_per_case,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    embedder = build_embedder(config.embedding)
    resume_arg = getattr(args, "resume_dir", None)
    resume_dir = resume_arg.resolve() if resume_arg else None
    if resume_dir is not None and args.graph is None:
        args.graph = resume_dir / "graph.json"
    graph = (
        GraphStore.load(args.graph, embedder, config.graph)
        if args.graph
        else GraphStore.create(embedder, config.graph)
    )
    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "schema_version": graph.data.schema_version,
                    "graph_version": graph.data.graph_version,
                    "nodes": len(graph.data.nodes),
                    "edges": len(graph.data.edges),
                    "clusters": len(graph.data.clusters),
                    "insights": len(graph.data.insights),
                    "trajectories": len(graph.data.trajectories),
                    "batches": len(graph.data.batches),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    runtime = BFCLRuntime(repo_path)
    generator = build_generator(config.generator)
    output_dir = resume_dir or args.output_dir or PROJECT_ROOT / config.output_root / datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    initial_baseline = (
        _load_episode_traces(output_dir / "baseline_episode_traces.jsonl")
        if resume_dir is not None
        else []
    )
    initial_stage2 = (
        _load_episode_traces(output_dir / "stage2_episode_traces.jsonl")
        if resume_dir is not None
        else []
    )

    def checkpoint(partial_result):
        write_run_outputs(output_dir, partial_result, config)

    runner = ExperimentRunner(
        runtime=runtime,
        graph=graph,
        generator=generator,
        config=config,
        progress=print,
        checkpoint=checkpoint,
    )
    result = runner.run(
        initial_baseline=initial_baseline,
        initial_stage2=initial_stage2,
    )
    summary = write_run_outputs(output_dir, result, config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Run written to {output_dir.resolve()}")
    print(f"Dashboard: {(output_dir / 'dashboard.html').resolve()}")


if __name__ == "__main__":
    main()
