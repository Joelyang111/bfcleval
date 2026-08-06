from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

from .config import ExperimentConfig
from .domain import (
    EpisodeExecution,
    MemoryInjection,
    MilestoneSummary,
    TurnExecution,
)
from .generator import MemoryGenerator, RuleBasedMemoryGenerator
from .graph import GraphStore
from .retrieval import MemoryRetriever
from .updater import SerialGraphUpdater
from .utils import canonical_json, flatten_query, redact


@dataclass(frozen=True)
class EpisodeJob:
    batch_id: int
    worker_id: int
    case_selector: str
    repetition: int
    mode: str

    @property
    def episode_id(self) -> str:
        case = self.case_selector.split(":", 1)[-1]
        return f"{self.mode}-b{self.batch_id}-w{self.worker_id}-{case}-r{self.repetition}"


@dataclass
class ExperimentResult:
    baseline_episodes: list[EpisodeExecution]
    stage2_episodes: list[EpisodeExecution]
    graph: GraphStore


class EpisodeWorker:
    def __init__(
        self,
        *,
        runtime: Any,
        generator: MemoryGenerator,
        config: ExperimentConfig,
        graph_snapshot: GraphStore,
        online_updater: SerialGraphUpdater | None = None,
        agent_factory: Callable[[Any], Any] | None = None,
    ):
        self.runtime = runtime
        self.generator = generator
        self.config = config
        self.graph_snapshot = graph_snapshot
        self.online_updater = online_updater
        self.agent_factory = agent_factory
        self.boundary_generator = RuleBasedMemoryGenerator()

    def _summarize_boundary(self, mode: str, context: dict[str, Any]) -> MilestoneSummary:
        generator = self.generator if mode == "stage2" else self.boundary_generator
        return generator.summarize_milestone(context)

    def run(self, job: EpisodeJob) -> EpisodeExecution:
        started = time.monotonic()
        case = self.runtime.load_case(job.case_selector)
        case_id = self.runtime.case_id(case)
        session = self.runtime.create_session(case)
        agent = (
            self.agent_factory(case)
            if self.agent_factory is not None
            else self.runtime.build_agent(case, self.config.agent)
        )
        turns: list[TurnExecution] = []
        model_call_steps_by_turn: list[list[list[str]]] = []
        force_terminated = False
        current_summary: MilestoneSummary | None = None
        confirmed_progress: list[str] = []

        for turn_index in range(self.runtime.turn_count(case)):
            prepared = session.prepare_turn(turn_index)
            state_before = redact(session.model_state())
            current_query = flatten_query(prepared.messages)
            if current_summary is None:
                current_summary = self._summarize_boundary(
                    job.mode,
                    {
                        "current_query": current_query,
                        "next_query": current_query,
                        "current_state": state_before,
                        "confirmed_progress": "No progress has been confirmed yet.",
                        "previous_milestone": None,
                        "terminal": False,
                    }
                )

            if job.mode == "stage2" and self.online_updater is not None:
                self.online_updater.ensure_source_milestone(
                    summary=current_summary,
                    batch_id=job.batch_id,
                    episode_id=job.episode_id,
                    turn_index=turn_index,
                )
                retrieval_graph = self.online_updater.snapshot()
            else:
                retrieval_graph = self.graph_snapshot
            injection = (
                MemoryRetriever(retrieval_graph).retrieve(current_summary)
                if job.mode == "stage2"
                else MemoryInjection.empty()
            )
            memory_text = injection.prompt_text or None
            output = agent.run_turn(
                prepared,
                memory_text,
                session.execute_model_step,
                max_query_steps=self.config.agent.max_steps_per_turn + 1,
                continuation=False,
            )
            model_call_steps_by_turn.append(output.call_steps)
            # Do not score with Stage-1's custom validator.  The diagnostic
            # itself is a replay through BFCL's original multi_turn_checker;
            # final accuracy below uses the same checker over every turn.
            validation = session.official_validate_prefix(
                model_call_steps_by_turn,
                self.config.agent.model,
            )
            success = bool(validation.get("valid"))
            state_after = redact(session.model_state())
            if success:
                confirmed_progress.append(
                    self._progress_text(
                        current_query=current_query,
                        tool_calls=output.call_steps,
                        tool_results=output.result_steps,
                    )
                )

            terminal = turn_index + 1 >= self.runtime.turn_count(case)
            next_messages = (
                []
                if terminal
                else self.runtime.turn_messages(case, turn_index + 1)
            )
            next_query = (
                self.config.terminal_query
                if terminal
                else flatten_query(next_messages)
            )
            destination = None
            # In prompt mode, an undecodable natural-language clarification is
            # BFCL's representation of "no function call this turn".  When
            # that empty trajectory passes the official checker, preserve it
            # as a successful wait self-loop instead of inventing a failed or
            # state-changing transition.
            is_wait_transition = success and not any(output.call_steps)
            if success:
                if is_wait_transition and not terminal:
                    destination = current_summary
                else:
                    destination = self._summarize_boundary(
                        job.mode,
                        {
                            "current_query": current_query,
                            "next_query": next_query,
                            "current_state": state_after,
                            "confirmed_progress": "\n".join(confirmed_progress),
                            "previous_milestone": current_summary.embedding_text(),
                            "completed_tool_calls": output.call_steps,
                            "completed_tool_results": output.result_steps,
                            "bfcl_validation": validation,
                            "terminal": terminal,
                        }
                    )
                if (
                    not is_wait_transition
                    and (destination.user_query != next_query or destination.terminal != terminal)
                ):
                    # The boundary contract is enforced even for a misbehaving LLM.
                    destination = MilestoneSummary(
                        user_query=next_query,
                        current_stage=destination.current_stage,
                        current_state=destination.current_state,
                        confirmed_progress=destination.confirmed_progress,
                        terminal=terminal,
                    )

            turn_execution = TurnExecution(
                turn_index=turn_index,
                source_summary=current_summary,
                destination_summary=destination,
                query_messages=prepared.messages,
                next_query_messages=next_messages,
                state_before=state_before,
                state_after=state_after,
                available_functions=prepared.available_function_names,
                tool_calls=output.call_steps,
                tool_results=output.result_steps,
                raw_responses=output.raw_responses,
                success=success,
                bfcl_validation=redact(validation),
                memory_injection=injection,
                input_tokens=int(output.input_tokens),
                output_tokens=int(output.output_tokens),
                query_latency_seconds=float(output.query_latency_seconds),
                query_steps=int(output.query_steps),
            )
            turns.append(turn_execution)
            if job.mode == "stage2" and self.online_updater is not None:
                self.online_updater.record_episode(
                    EpisodeExecution(
                        episode_id=job.episode_id,
                        batch_id=job.batch_id,
                        worker_id=job.worker_id,
                        case_id=case_id,
                        repetition=job.repetition,
                        mode=job.mode,
                        success=success,
                        turns=[turn_execution],
                    ),
                    batch_id=job.batch_id,
                )
            # Upstream BFCL generates the whole multi-turn trajectory before
            # invoking its checker.  A failed prefix is therefore not a reason
            # to truncate Stage-2 inference; only an inference force-quit is.
            if bool(getattr(output, "force_quit", False)):
                force_terminated = True
                break
            if is_wait_transition and not terminal:
                # The self-loop records the successful abstention. The next
                # user clarification is a new source boundary over the same
                # environment state, not an artificial tool transition.
                current_summary = self._summarize_boundary(
                    job.mode,
                    {
                        "current_query": next_query,
                        "next_query": next_query,
                        "current_state": state_after,
                        "confirmed_progress": "\n".join(confirmed_progress),
                        "previous_milestone": current_summary.embedding_text(),
                        "terminal": False,
                    },
                )
            elif destination is not None:
                current_summary = destination

        official_validation = session.official_validate_episode(
            model_call_steps_by_turn,
            self.config.agent.model,
            force_terminated=force_terminated,
        )
        episode_success = bool(official_validation.get("valid"))
        error = ""
        if not episode_success:
            error = str(
                official_validation.get("error_message")
                or official_validation.get("error_type")
                or "Official BFCL evaluation failed."
            )
        return EpisodeExecution(
            episode_id=job.episode_id,
            batch_id=job.batch_id,
            worker_id=job.worker_id,
            case_id=case_id,
            repetition=job.repetition,
            mode=job.mode,
            success=episode_success,
            turns=turns,
            elapsed_seconds=round(time.monotonic() - started, 6),
            bfcl_validation=redact(official_validation),
            error=error,
        )

    @staticmethod
    def _progress_text(
        *,
        current_query: str,
        tool_calls: list[list[str]],
        tool_results: list[list[str]],
    ) -> str:
        return canonical_json(
            {
                "completed_query": current_query,
                "validated_tool_calls": tool_calls,
                "observed_results": tool_results,
            }
        )


class ExperimentRunner:
    def __init__(
        self,
        *,
        runtime: Any,
        graph: GraphStore,
        generator: MemoryGenerator,
        config: ExperimentConfig,
        agent_factory: Callable[[Any], Any] | None = None,
        progress: Callable[[str], None] | None = None,
        checkpoint: Callable[[ExperimentResult], None] | None = None,
    ):
        self.runtime = runtime
        self.graph = graph
        self.generator = generator
        self.config = config
        self.agent_factory = agent_factory
        self.progress = progress or (lambda _: None)
        self.checkpoint = checkpoint or (lambda _: None)

    def run(
        self,
        *,
        initial_baseline: list[EpisodeExecution] | None = None,
        initial_stage2: list[EpisodeExecution] | None = None,
    ) -> ExperimentResult:
        baseline: list[EpisodeExecution] = list(initial_baseline or [])
        stage2: list[EpisodeExecution] = list(initial_stage2 or [])

        if self.config.run_baseline:
            empty_graph = GraphStore.create(self.graph.embedder, self.graph.config)
            for repetition in range(self.config.repetitions_per_case):
                selector_chunks = self._selector_chunks()
                for chunk_index, selectors in enumerate(selector_chunks):
                    batch_id = repetition * len(selector_chunks) + chunk_index + 1
                    jobs = self._jobs(
                        repetition,
                        mode="baseline",
                        batch_id=batch_id,
                        selectors=selectors,
                    )
                    self.progress(
                        f"baseline batch {batch_id} "
                        f"(rep {repetition + 1}, chunk {chunk_index + 1}/"
                        f"{len(selector_chunks)}): running {len(jobs)} episodes"
                    )
                    baseline.extend(self._run_batch(jobs, empty_graph.snapshot()))
                    self.checkpoint(
                        ExperimentResult(
                            baseline_episodes=baseline,
                            stage2_episodes=stage2,
                            graph=self.graph,
                        )
                    )

        if self.config.run_stage2:
            updater = SerialGraphUpdater(
                self.graph,
                self.generator,
                max_workers=self.config.concurrency,
            )
            for repetition in range(self.config.repetitions_per_case):
                selector_chunks = self._selector_chunks()
                for chunk_index, selectors in enumerate(selector_chunks):
                    batch_id = repetition * len(selector_chunks) + chunk_index + 1
                    jobs = self._jobs(
                        repetition,
                        mode="stage2",
                        batch_id=batch_id,
                        selectors=selectors,
                    )
                    # A checkpoint may contain a complete episode wave whose
                    # batch-end extraction was interrupted. Reuse those outcomes
                    # and replay only missing online base updates.
                    if any(
                        batch.batch_id == batch_id
                        for batch in self.graph.data.batches
                    ):
                        continue
                    existing_by_id = {
                        episode.episode_id: episode
                        for episode in stage2
                        if episode.batch_id == batch_id
                    }
                    pending_jobs = [
                        job
                        for job in jobs
                        if job.episode_id not in existing_by_id
                    ]
                    version = self.graph.data.graph_version
                    self.progress(
                        f"stage2 batch {batch_id} "
                        f"(rep {repetition + 1}, chunk {chunk_index + 1}/"
                        f"{len(selector_chunks)}): running {len(jobs)} episodes "
                        f"against graph version {version}"
                    )
                    outcomes = list(existing_by_id.values())
                    for existing in outcomes:
                        updater.record_episode(existing, batch_id=batch_id)
                    if pending_jobs:
                        outcomes.extend(
                            self._run_batch(
                                pending_jobs,
                                updater.snapshot(),
                                online_updater=updater,
                            )
                        )
                    outcomes = sorted(
                        outcomes,
                        key=lambda item: (item.case_id, item.repetition, item.worker_id),
                    )
                    existing_episode_ids = {item.episode_id for item in stage2}
                    stage2.extend(
                        item for item in outcomes if item.episode_id not in existing_episode_ids
                    )
                    # Persist episode evidence and the already-built base graph
                    # before batch-end Tool Summary/Insight extraction starts.
                    self.checkpoint(
                        ExperimentResult(
                            baseline_episodes=baseline,
                            stage2_episodes=stage2,
                            graph=self.graph,
                        )
                    )
                    record = updater.finalize_batch(outcomes, batch_id=batch_id)
                    self.checkpoint(
                        ExperimentResult(
                            baseline_episodes=baseline,
                            stage2_episodes=stage2,
                            graph=self.graph,
                        )
                    )
                    self.progress(
                        f"stage2 batch {batch_id}: online graph committed + "
                        f"parallel tool-summary/cluster/insight refresh "
                        f"({self.config.concurrency} workers) "
                        f"{record.graph_version_before}->{record.graph_version_after}"
                    )

        return ExperimentResult(
            baseline_episodes=baseline,
            stage2_episodes=stage2,
            graph=self.graph,
        )

    def _selector_chunks(self) -> list[list[str]]:
        selectors = self.config.resolved_case_ids()
        size = self.config.resolved_graph_rebuild_interval()
        return [selectors[index : index + size] for index in range(0, len(selectors), size)]

    def _jobs(
        self,
        repetition: int,
        *,
        mode: str,
        batch_id: int,
        selectors: list[str],
    ) -> list[EpisodeJob]:
        return [
            EpisodeJob(
                batch_id=batch_id,
                worker_id=index,
                case_selector=selector,
                repetition=repetition,
                mode=mode,
            )
            for index, selector in enumerate(selectors)
        ]

    def _run_batch(
        self,
        jobs: list[EpisodeJob],
        snapshot: GraphStore,
        *,
        online_updater: SerialGraphUpdater | None = None,
    ) -> list[EpisodeExecution]:
        if not jobs:
            return []
        worker = EpisodeWorker(
            runtime=self.runtime,
            generator=self.generator,
            config=self.config,
            graph_snapshot=snapshot,
            online_updater=online_updater,
            agent_factory=self.agent_factory,
        )
        outcomes: list[EpisodeExecution] = []
        with ThreadPoolExecutor(
            max_workers=min(self.config.concurrency, len(jobs)),
            thread_name_prefix="milestone-bfcl2",
        ) as executor:
            futures = {executor.submit(worker.run, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = EpisodeExecution(
                        episode_id=job.episode_id,
                        batch_id=job.batch_id,
                        worker_id=job.worker_id,
                        case_id=job.case_selector.split(":", 1)[-1],
                        repetition=job.repetition,
                        mode=job.mode,
                        success=False,
                        turns=[],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                outcomes.append(outcome)
                self.progress(
                    f"{job.mode} {job.episode_id}: success={outcome.success} "
                    f"turns={len(outcome.turns)}"
                )
        return sorted(
            outcomes,
            key=lambda item: (item.case_id, item.repetition, item.worker_id),
        )
