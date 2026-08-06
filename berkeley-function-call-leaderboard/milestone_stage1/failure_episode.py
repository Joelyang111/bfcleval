"""Failure Episode validation and promotion eligibility policy."""

from __future__ import annotations

from typing import Any

from .memory_generator import MemoryGenerator
from .schemas import FailureEpisodeMemory, dataclass_to_dict


class FailureEpisodeValidator:
    """Classifies later trajectories without turning episodes into rules."""

    def __init__(self, generator: MemoryGenerator):
        self.generator = generator

    def validate(
        self,
        episode: FailureEpisodeMemory,
        trajectory: dict[str, Any],
        trajectory_success: bool,
    ) -> dict[str, str]:
        relation = self.generator.validate_failure_episode(
            dataclass_to_dict(episode), trajectory, trajectory_success
        )
        if relation["relation"] == "SUPPORT":
            episode.support_count += 1
        elif relation["relation"] == "CONTRADICT":
            episode.contradiction_count += 1
        return relation

    @staticmethod
    def eligible_for_promotion(episode: FailureEpisodeMemory) -> bool:
        return (
            episode.status == "episode"
            and episode.evidence_level == "HIGH"
            and episode.support_count >= 2
            and episode.contradiction_count == 0
        )
