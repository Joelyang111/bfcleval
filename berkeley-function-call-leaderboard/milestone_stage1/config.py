from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ThresholdConfig:
    """All semantic matching thresholds used by the experiment."""

    situation_merge: float = 0.90
    situation_retrieval: float = 0.0
    insight_dedup: float = 0.92
    checklist_dedup: float = 0.92
    rule_dedup: float = 0.86
    rule_action_dedup: float = 0.88


@dataclass
class GeneratorConfig:
    provider: str = "openai_compatible"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    timeout_seconds: int = 120
    max_retries: int = 3


@dataclass
class EmbeddingConfig:
    provider: str = "sentence_transformers"
    model: str = "all-MiniLM-L6-v2"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    dimensions: int = 384
    timeout_seconds: int = 120


@dataclass
class AgentConfig:
    provider: str = "gt"
    model: str = "gpt-4o-mini-2024-07-18"
    temperature: float = 0.001
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_num_ctx: int = 8192
    max_steps_per_turn: int = 20


@dataclass
class ExperimentConfig:
    case_id: str = "multi_turn_base:multi_turn_base_0"
    output_root: str = "milestone_stage1/artifacts"
    episodes: int = 30
    mode: str = "full"
    terminate_on_first_failure: bool = True
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        values = dict(raw)
        if "thresholds" in values:
            values["thresholds"] = ThresholdConfig(**values["thresholds"])
        if "generator" in values:
            values["generator"] = GeneratorConfig(**values["generator"])
        if "embedding" in values:
            values["embedding"] = EmbeddingConfig(**values["embedding"])
        if "agent" in values:
            values["agent"] = AgentConfig(**values["agent"])
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path | None) -> "ExperimentConfig":
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def generator_api_key(self) -> str:
        return os.getenv(self.generator.api_key_env, "")

    def embedding_api_key(self) -> str:
        return os.getenv(self.embedding.api_key_env, "")
