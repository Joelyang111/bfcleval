from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any

from .config import AgentConfig


class BFCLRuntime:
    """Thin integration boundary around the existing BFCL execution stack.

    Stage-2 deliberately owns none of Stage-1's graph, memory, or runner code.
    Only the proven BFCL case/session and model execution adapters are reused.
    """

    def __init__(self, repo_path: str | Path):
        requested_path = Path(repo_path).expanduser().resolve()
        nested_path = requested_path / "berkeley-function-call-leaderboard"
        if not self._is_compatible_repo(requested_path) and self._is_compatible_repo(
            nested_path
        ):
            requested_path = nested_path
        self.repo_path = requested_path
        if not self._is_compatible_repo(self.repo_path):
            raise FileNotFoundError(
                f"BFCL repository was not found at {self.repo_path}"
            )
        path_text = str(self.repo_path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)
        self._load_env_file()

        try:
            from milestone_stage1 import agents as stage1_agents
            from milestone_stage1 import bfcl_adapter as stage1_bfcl
            from milestone_stage1.config import AgentConfig as Stage1AgentConfig
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "BFCL integration imports failed. Run with the BFCL virtual "
                "environment Python or install the BFCL project dependencies."
            ) from exc
        self._agents = stage1_agents
        self._bfcl = stage1_bfcl
        self._agent_config_type = Stage1AgentConfig

    @staticmethod
    def _is_compatible_repo(path: Path) -> bool:
        return (path / "bfcl_eval").is_dir() and (
            path / "milestone_stage1" / "agents.py"
        ).is_file()

    def _load_env_file(self) -> None:
        for candidate in (self.repo_path / ".env", self.repo_path.parent / ".env"):
            if not candidate.exists():
                continue
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(
                    key.strip(), value.strip().strip('"').strip("'")
                )
            break

    def load_case(self, selector: str) -> Any:
        return self._bfcl.load_case(selector)

    def create_session(self, case: Any) -> Any:
        return self._bfcl.BFCLSession(case)

    def build_agent(self, case: Any, config: AgentConfig) -> Any:
        if config.provider in {
            "openai_chat_fc",
            "openai_chat_prompt",
            "openai_compatible",
        }:
            from .agents import build_agent

            return build_agent(case, config)
        adapter_config = self._agent_config_type(
            provider=config.provider,
            model=config.model,
            temperature=config.temperature,
            ollama_base_url=config.ollama_base_url,
            ollama_num_ctx=config.ollama_num_ctx,
            max_steps_per_turn=config.max_steps_per_turn,
        )
        return self._agents.build_agent(case, adapter_config)

    @staticmethod
    def case_id(case: Any) -> str:
        return str(case.case_id)

    @staticmethod
    def turn_count(case: Any) -> int:
        return int(case.turn_count)

    @staticmethod
    def turn_messages(case: Any, turn_index: int) -> list[dict[str, Any]]:
        return list(case.entry["question"][turn_index])
