from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .utils import atomic_write_text


@dataclass
class GraphConfig:
    # Identity lookup is deliberately much stricter than cluster/retrieval
    # similarity.  A miss creates a new milestone instead of collapsing two
    # merely related states into one canonical node.
    milestone_identity_threshold: float = 0.98
    cluster_similarity_threshold: float = 0.80
    cluster_k: int = 5
    similar_memory_k: int = 2
    # Retained for config compatibility. Insight retrieval now uses only the
    # current matched milestone's membership in each Insight's recorded
    # cluster (or owner identity), so this legacy search-k is not consulted.
    insight_search_k: int = 5
    insight_evidence_milestones: int = 5
    insight_trajectory_k: int = 3
    tool_summary_injection_threshold: float = 0.85
    trajectory_injection_threshold: float = 0.90
    direct_trajectory_limit: int = 1
    failure_retention: int = 2
    small_change_trigger_ratio: float = 0.60

    def validate(self) -> None:
        if self.cluster_k < 1:
            raise ValueError("graph.cluster_k must be at least 1")
        for name in (
            "milestone_identity_threshold",
            "cluster_similarity_threshold",
            "tool_summary_injection_threshold",
            "trajectory_injection_threshold",
            "small_change_trigger_ratio",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"graph.{name} must be between 0 and 1")


@dataclass
class EmbeddingConfig:
    provider: str = "sentence_transformers"
    model: str = "all-MiniLM-L6-v2"
    dimensions: int = 384
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: int = 120


@dataclass
class GeneratorConfig:
    provider: str = "rule"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    timeout_seconds: int = 120
    max_retries: int = 3


@dataclass
class AgentConfig:
    provider: str = "gt"
    model: str = "gpt-4o-mini-2024-07-18"
    temperature: float = 0.001
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: int = 600
    max_retries: int = 3
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_num_ctx: int = 8192
    max_steps_per_turn: int = 20


@dataclass
class ExperimentConfig:
    bfcl_repo_path: str = (
        "../berkeley-function-call-leaderboard/"
        "berkeley-function-call-leaderboard"
    )
    case_ids: list[str] = field(
        default_factory=lambda: ["multi_turn_base:multi_turn_base_0"]
    )
    case_categories: list[str] = field(default_factory=list)
    case_index_start: int = 0
    case_index_end: int = 49
    repetitions_per_case: int = 3
    concurrency: int = 10
    # None means one graph update per completed concurrency wave.
    graph_rebuild_interval: int | None = None
    run_baseline: bool = True
    run_stage2: bool = True
    # Kept only so old config files remain readable.  Stage-2 follows BFCL's
    # generate-first, score-afterward workflow and does not stop on an online
    # checker diagnostic.
    terminate_episode_on_failure: bool = True
    terminal_query: str = "<END_OF_TASK>"
    output_root: str = "artifacts"
    graph: GraphConfig = field(default_factory=GraphConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        values = dict(raw)
        graph_values = dict(values.get("graph", {}))
        # Read old experiment configs without keeping the ambiguous name in
        # newly written configs.  Its value now has identity-match semantics.
        legacy_threshold = graph_values.pop("milestone_match_threshold", None)
        if (
            "milestone_identity_threshold" not in graph_values
            and legacy_threshold is not None
        ):
            graph_values["milestone_identity_threshold"] = legacy_threshold
        values["graph"] = GraphConfig(**graph_values)
        values["embedding"] = EmbeddingConfig(**values.get("embedding", {}))
        values["generator"] = GeneratorConfig(**values.get("generator", {}))
        values["agent"] = AgentConfig(**values.get("agent", {}))
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path | None) -> "ExperimentConfig":
        if path is None:
            config = cls()
            config.validate()
            return config
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        self.graph.validate()
        if not self.case_ids and not self.case_categories:
            raise ValueError("case_ids must contain at least one BFCL case")
        if self.case_categories and self.case_index_end < self.case_index_start:
            raise ValueError("case_index_end must not be less than case_index_start")
        if self.repetitions_per_case < 1:
            raise ValueError("repetitions_per_case must be at least 1")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.graph_rebuild_interval is not None and self.graph_rebuild_interval < 1:
            raise ValueError("graph_rebuild_interval must be at least 1")
        if not self.run_baseline and not self.run_stage2:
            raise ValueError("At least one of run_baseline or run_stage2 must be true")

    def resolved_graph_rebuild_interval(self) -> int:
        return self.graph_rebuild_interval or self.concurrency

    def resolved_case_ids(self) -> list[str]:
        if not self.case_categories:
            return list(self.case_ids)
        generated = [
            f"{category}:{category}_{index}"
            for category in self.case_categories
            for index in range(self.case_index_start, self.case_index_end + 1)
        ]
        return list(dict.fromkeys([*self.case_ids, *generated]))

    def save(self, path: str | Path) -> None:
        atomic_write_text(
            path,
            json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n",
        )
