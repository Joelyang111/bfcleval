from __future__ import annotations

import time
from copy import deepcopy
from typing import Any, Callable

from bfcl_eval.constants.default_prompts import MAXIMUM_STEP_LIMIT

from .agents import AgentPolicy, build_agent
from .bfcl_adapter import BFCLCase, BFCLSession
from .config import ExperimentConfig
from .edge_memory import EdgeMemoryManager
from .graph_store import GraphStore
from .memory_generator import MemoryGenerator
from .prompts import memory_injection_text
from .schemas import (
    EpisodeResult,
    EpisodeTurnResult,
    FailureTrajectory,
    NO_NEW_MILESTONE,
    SuccessTrajectory,
    ToolSummary,
    TurnObservation,
    dataclass_to_dict,
)


class EpisodeRunner:
    def __init__(
        self,
        case: BFCLCase,
        graph: GraphStore,
        generator: MemoryGenerator,
        config: ExperimentConfig,
        agent_factory: Callable[[BFCLCase], AgentPolicy] | None = None,
    ):
        if config.mode not in {"baseline", "milestone_only", "full"}:
            raise ValueError(
                "Experiment mode must be baseline, milestone_only, or full."
            )
        self.case = case
        self.graph = graph
        self.generator = generator
        self.config = config
        self.edge_manager = EdgeMemoryManager(graph, generator)
        self.agent_factory = agent_factory or (
            lambda case: build_agent(case, config.agent)
        )

    def run_many(self, episodes: int | None = None) -> list[EpisodeResult]:
        count = self.config.episodes if episodes is None else episodes
        return [self.run_episode(index) for index in range(count)]

    def run_episode(self, episode_index: int) -> EpisodeResult:
        started = time.time()
        session = BFCLSession(self.case)
        agent = self.agent_factory(self.case)
        current_node = "m0"
        milestone_texts = [self.graph.data.nodes[current_node].milestone_text]
        conversation_history: list[dict[str, Any]] = []
        turn_results: list[EpisodeTurnResult] = []
        first_failure: int | None = None

        for turn_index, timeline in enumerate(self.graph.data.timeline):
            if timeline.source_node != current_node:
                first_failure = turn_index
                break
            prepared = session.prepare_turn(turn_index)
            turn_state_before = session.model_state()
            pre_observation = TurnObservation(
                turn_index=turn_index,
                current_query=prepared.messages,
                previous_milestones=list(milestone_texts),
                state_before=turn_state_before,
                state_after=turn_state_before,
                tool_calls=[],
                tool_results=[],
                available_functions=prepared.available_function_names,
                conversation_history=list(conversation_history),
            )
            situation = self.generator.summarize_situation(pre_observation)
            edge, retrieval_similarity = self.graph.retrieve_edge(
                current_node, situation
            )
            gt_outputs = session.execute_gt_turn(turn_index)
            ground_truth_trajectory = session.ground_truth_turn_trajectory(
                turn_index,
                prepared.messages,
                prepared.available_function_names,
                gt_outputs,
            )
            expected_target = timeline.target_node
            selected_edge_id = edge.edge_id if edge is not None else None
            memory_retrieval = {
                "enabled": self.config.mode != "baseline",
                "source_node": current_node,
                "current_milestone": self.graph.data.nodes[
                    current_node
                ].milestone_text,
                "edge_id": selected_edge_id,
                "similarity": round(retrieval_similarity, 6),
                "situation_summary": dataclass_to_dict(situation),
                "tool_summary": (
                    dataclass_to_dict(edge.tool_summary)
                    if edge is not None
                    else dataclass_to_dict(ToolSummary())
                ),
                "failure_trajectory_ids": (
                    list(edge.failure_trajectory_ids)
                    if edge is not None
                    else []
                ),
            }
            memory_update = {
                "status": (
                    "not_applicable"
                    if self.config.mode == "baseline"
                    else "not_updated"
                ),
                "eligible": False,
                "edge_id": selected_edge_id,
                "failure_trajectory_ids": [],
            }
            checkpoint_nodes = {-1: "m0"}
            checkpoint_nodes.update(
                {
                    item.turn_index: item.target_node
                    for item in self.graph.data.timeline
                }
            )
            total_query_budget = (
                min(
                    max(0, self.config.agent.max_steps_per_turn),
                    MAXIMUM_STEP_LIMIT,
                )
                + 1
            )
            remaining_query_budget = total_query_budget
            cumulative_calls: list[list[str]] = []
            cumulative_results: list[list[str]] = []
            cumulative_raw: list[Any] = []
            total_input_tokens = 0
            total_output_tokens = 0
            total_latency = 0.0
            attempt_index = 0
            turn_success = False
            step_limit_reached = False

            while remaining_query_budget > 0:
                attempt_state_before = session.model_state()
                if edge is not None:
                    memory_retrieval["tool_summary"] = dataclass_to_dict(
                        edge.tool_summary
                    )
                    memory_retrieval["failure_trajectory_ids"] = list(
                        edge.failure_trajectory_ids
                    )
                memory_text = self._build_memory_text(current_node, edge)
                agent_output = agent.run_turn(
                    prepared,
                    memory_text,
                    session.execute_model_step,
                    max_query_steps=remaining_query_budget,
                    continuation=attempt_index > 0,
                )
                used_query_steps = max(
                    1,
                    agent_output.query_steps
                    or len(agent_output.raw_responses),
                )
                used_query_steps = min(
                    remaining_query_budget, used_query_steps
                )
                remaining_query_budget -= used_query_steps
                cumulative_calls.extend(agent_output.call_steps)
                cumulative_results.extend(agent_output.result_steps)
                cumulative_raw.extend(agent_output.raw_responses)
                total_input_tokens += agent_output.input_tokens
                total_output_tokens += agent_output.output_tokens
                total_latency += agent_output.query_latency_seconds

                validation = session.validate_turn(
                    turn_index,
                    cumulative_calls,
                    cumulative_results,
                    gt_outputs,
                )
                state_after = session.model_state()
                attempt_observation = TurnObservation(
                    turn_index=turn_index,
                    current_query=prepared.messages,
                    previous_milestones=list(milestone_texts),
                    state_before=attempt_state_before,
                    state_after=state_after,
                    tool_calls=agent_output.call_steps,
                    tool_results=agent_output.result_steps,
                    available_functions=prepared.available_function_names,
                    conversation_history=list(conversation_history),
                )
                milestone_text = self.generator.extract_milestone(
                    attempt_observation
                ).strip()

                match = self.graph.rank_milestones_by_embedding(
                    current_node,
                    milestone_text,
                )
                embedding_match = match.matched_node
                state_matches = bool(
                    embedding_match
                    and session.gt_node_state_matches(
                        embedding_match,
                        checkpoint_nodes,
                    )
                )
                match.selection_basis = "embedding_then_bfcl_gt_state"
                if state_matches:
                    match.result = "EMBEDDING_NEAREST_STATE_MATCH"
                    match.gt_candidates = [embedding_match]
                else:
                    match.result = "EMBEDDING_NEAREST_STATE_MISMATCH"
                    match.matched_node = None
                    match.update_eligible = False
                    match.gt_candidates = []
                matched_expected = (
                    match.matched_node == expected_target
                )
                turn_success = bool(validation.get("valid"))

                if turn_success:
                    session.commit_model_turn(cumulative_results)
                    cumulative_observation = TurnObservation(
                        turn_index=turn_index,
                        current_query=prepared.messages,
                        previous_milestones=list(milestone_texts),
                        state_before=turn_state_before,
                        state_after=state_after,
                        tool_calls=list(cumulative_calls),
                        tool_results=list(cumulative_results),
                        available_functions=(
                            prepared.available_function_names
                        ),
                        conversation_history=list(conversation_history),
                    )
                    if (
                        self.config.mode == "full"
                        and matched_expected
                        and (
                            timeline.transition_type == "self_loop"
                            or match.update_eligible
                        )
                    ):
                        success = SuccessTrajectory(
                            trajectory_id=(
                                f"episode_{episode_index}_turn_{turn_index}"
                            ),
                            episode_index=episode_index,
                            turn_index=turn_index,
                            source_node=current_node,
                            target_node=expected_target,
                            observation=cumulative_observation,
                            milestone_text=milestone_text,
                            match_score=match.best_score,
                            match_margin=match.margin,
                            bfcl_validation=validation,
                            source="agent",
                        )
                        prior_edge, prior_similarity = (
                            self.graph.find_situation_edge(
                                current_node,
                                expected_target,
                                situation,
                            )
                        )
                        previous_summary = (
                            dataclass_to_dict(
                                deepcopy(prior_edge.tool_summary)
                            )
                            if prior_edge is not None
                            else dataclass_to_dict(ToolSummary())
                        )
                        updated = self.edge_manager.record_success(
                            success, situation
                        )
                        selected_edge_id = updated.edge.edge_id
                        latest_version = (
                            updated.edge.versions[-1]
                            if updated.edge.versions
                            else None
                        )
                        memory_update.update(
                            {
                                "status": "updated",
                                "eligible": True,
                                "edge_id": updated.edge.edge_id,
                                "graph_operation": (
                                    updated.graph_operation
                                ),
                                "summary_operation": (
                                    updated.summary_operation
                                ),
                                "situation_similarity": round(
                                    prior_similarity, 6
                                ),
                                "trajectory_id": success.trajectory_id,
                                "trajectory_outcome": "success",
                                "reason": (
                                    latest_version.reason
                                    if latest_version is not None
                                    else ""
                                ),
                                "tool_summary_before": previous_summary,
                                "tool_summary_after": dataclass_to_dict(
                                    updated.edge.tool_summary
                                ),
                            }
                        )
                    break

                step_limit_reached = remaining_query_budget == 0
                failure = FailureTrajectory(
                    trajectory_id=(
                        f"failure_{episode_index}_{turn_index}_"
                        f"attempt_{attempt_index}"
                    ),
                    episode_index=episode_index,
                    turn_index=turn_index,
                    source_node=current_node,
                    target_node=expected_target,
                    current_query=prepared.messages,
                    tool_calls=agent_output.call_steps,
                    tool_results=agent_output.result_steps,
                    raw_responses=agent_output.raw_responses,
                    milestone_text=milestone_text,
                    match_result=match.result,
                    match_scores=match.scores,
                    bfcl_validation=validation,
                    attempt_index=attempt_index,
                    state_before=attempt_state_before,
                    state_after=state_after,
                    query_steps=used_query_steps,
                    step_limit_reached=step_limit_reached,
                )
                if self.config.mode == "full":
                    prior_edge, prior_similarity = (
                        self.graph.find_situation_edge(
                            current_node,
                            expected_target,
                            situation,
                        )
                    )
                    previous_summary = (
                        dataclass_to_dict(
                            deepcopy(prior_edge.tool_summary)
                        )
                        if prior_edge is not None
                        else dataclass_to_dict(ToolSummary())
                    )
                    updated = self.edge_manager.record_failure(
                        failure,
                        situation,
                        ground_truth_trajectory,
                    )
                    selected_edge_id = updated.edge.edge_id
                    latest_version = (
                        updated.edge.versions[-1]
                        if updated.edge.versions
                        else None
                    )
                    memory_update.update(
                        {
                            "status": "updated",
                            "eligible": True,
                            "edge_id": updated.edge.edge_id,
                            "graph_operation": updated.graph_operation,
                            "summary_operation": (
                                updated.summary_operation
                            ),
                            "situation_similarity": round(
                                prior_similarity, 6
                            ),
                            "trajectory_id": failure.trajectory_id,
                            "trajectory_outcome": "failure",
                            "reason": (
                                latest_version.reason
                                if latest_version is not None
                                else ""
                            ),
                            "tool_summary_before": previous_summary,
                            "tool_summary_after": dataclass_to_dict(
                                updated.edge.tool_summary
                            ),
                            "failure_trajectory_ids": [
                                *memory_update[
                                    "failure_trajectory_ids"
                                ],
                                failure.trajectory_id,
                            ],
                        }
                    )

                attempt_index += 1
                if (
                    self.config.terminate_on_first_failure
                    or step_limit_reached
                ):
                    break

            turn_results.append(
                EpisodeTurnResult(
                    turn_index=turn_index,
                    source_node=current_node,
                    expected_target=expected_target,
                    matched_target=match.matched_node,
                    success=turn_success,
                    match=match,
                    bfcl_validation=validation,
                    edge_id=selected_edge_id,
                    tool_calls=cumulative_calls,
                    tool_results=cumulative_results,
                    raw_responses=cumulative_raw,
                    milestone_text=milestone_text,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    query_latency_seconds=round(total_latency, 6),
                    attempt_count=attempt_index + int(turn_success),
                    query_steps=total_query_budget
                    - remaining_query_budget,
                    step_limit_reached=step_limit_reached,
                    memory_retrieval=memory_retrieval,
                    memory_update=memory_update,
                )
            )
            conversation_history.extend(prepared.messages)
            conversation_history.append(
                {
                    "role": "assistant",
                    "tool_calls": cumulative_calls,
                    "tool_results": cumulative_results,
                }
            )

            if not turn_success:
                first_failure = turn_index
                break
            else:
                # BFCL is authoritative for task success and graph position.
                # A milestone mismatch only blocks edge learning.
                current_node = expected_target
                if milestone_text != NO_NEW_MILESTONE:
                    milestone_texts.append(
                        self.graph.data.nodes[current_node].milestone_text
                    )

        success = (
            first_failure is None
            and len(turn_results) == len(self.graph.data.timeline)
            and all(item.success for item in turn_results)
        )
        return EpisodeResult(
            episode_index=episode_index,
            mode=self.config.mode,
            success=success,
            completed_turns=sum(item.success for item in turn_results),
            first_failure_turn=first_failure,
            turns=turn_results,
            elapsed_seconds=round(time.time() - started, 6),
        )

    def _build_memory_text(self, current_node: str, edge: Any) -> str | None:
        if self.config.mode == "baseline":
            return None
        node = self.graph.data.nodes[current_node]
        if self.config.mode == "milestone_only":
            return memory_injection_text(
                current_milestone=node.milestone_text,
                tool_summary=dataclass_to_dict(ToolSummary()),
            )
        summary = edge.tool_summary if edge is not None else ToolSummary()
        return memory_injection_text(
            current_milestone=node.milestone_text,
            tool_summary=dataclass_to_dict(summary),
        )
