from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .bfcl_adapter import BFCLCase, BFCLSession
from .edge_memory import EdgeMemoryManager
from .graph_store import GraphStore
from .memory_generator import MemoryGenerator
from .schemas import (
    NO_NEW_MILESTONE,
    SuccessTrajectory,
    TurnObservation,
    TurnTimelineEntry,
)


class GroundTruthGraphBuilder:
    def __init__(
        self,
        case: BFCLCase,
        graph: GraphStore,
        generator: MemoryGenerator,
    ):
        self.case = case
        self.graph = graph
        self.generator = generator
        self.edge_manager = EdgeMemoryManager(graph, generator)

    def build(self) -> GraphStore:
        if self.graph.data.nodes or self.graph.data.timeline:
            raise ValueError("Ground-truth graph must be built into an empty graph.")
        self.graph.add_node(
            "m0",
            "The task is at its initial environment state with no requested progress completed.",
            source="bfcl_gt",
        )
        session = BFCLSession(self.case)
        current_node = "m0"
        milestone_texts = [self.graph.data.nodes[current_node].milestone_text]
        conversation_history: list[dict[str, Any]] = []
        existing_situation = None
        next_node_index = 1

        for turn_index in range(self.case.turn_count):
            prepared = session.prepare_turn(turn_index)
            state_before = session.model_state()
            gt_calls = list(self.case.answer["ground_truth"][turn_index])
            call_steps = [gt_calls] if gt_calls else []
            outputs = session.execute_model_step(gt_calls) if gt_calls else []
            result_steps = [outputs] if gt_calls else []
            gt_outputs = session.execute_gt_turn(turn_index)
            validation = session.validate_turn(
                turn_index, call_steps, result_steps, gt_outputs
            )
            if not validation.get("valid"):
                raise RuntimeError(
                    f"BFCL GT failed its own validation on turn {turn_index}: "
                    f"{validation}"
                )
            session.commit_model_turn(result_steps)
            state_after = session.model_state()
            observation = TurnObservation(
                turn_index=turn_index,
                current_query=prepared.messages,
                previous_milestones=list(milestone_texts),
                state_before=state_before,
                state_after=state_after,
                tool_calls=call_steps,
                tool_results=result_steps,
                available_functions=prepared.available_function_names,
                conversation_history=list(conversation_history),
            )
            situation_observation = TurnObservation(
                turn_index=turn_index,
                current_query=prepared.messages,
                previous_milestones=list(milestone_texts),
                state_before=state_before,
                state_after=state_before,
                tool_calls=[],
                tool_results=[],
                available_functions=prepared.available_function_names,
                conversation_history=list(conversation_history),
            )
            milestone_text = self.generator.extract_milestone(observation).strip()
            source_node = current_node
            if milestone_text == NO_NEW_MILESTONE:
                target_node = current_node
                transition_type = "self_loop"
            else:
                target_node = f"m{next_node_index}"
                next_node_index += 1
                self.graph.add_node(
                    target_node, milestone_text, source="bfcl_gt"
                )
                current_node = target_node
                milestone_texts.append(milestone_text)
                transition_type = "advance"

            situation = self.generator.summarize_situation(
                situation_observation,
                self.graph.data.nodes[target_node].milestone_text,
                existing=existing_situation,
            )
            existing_situation = situation
            success = SuccessTrajectory(
                trajectory_id=f"gt_turn_{turn_index}",
                episode_index=-1,
                turn_index=turn_index,
                source_node=source_node,
                target_node=target_node,
                observation=observation,
                milestone_text=milestone_text,
                match_score=1.0,
                match_margin=1.0,
                bfcl_validation=validation,
                source="bfcl_gt",
            )
            self.edge_manager.record_success(success, situation)
            self.graph.add_timeline_entry(
                TurnTimelineEntry(
                    turn_index=turn_index,
                    source_node=source_node,
                    target_node=target_node,
                    transition_type=transition_type,
                    query=prepared.messages,
                )
            )
            conversation_history.extend(prepared.messages)
            conversation_history.append(
                {
                    "role": "assistant",
                    "tool_calls": call_steps,
                    "tool_results": result_steps,
                }
            )

        self.graph.data.metadata.update(
            {
                "built_at": datetime.now(timezone.utc).isoformat(),
                "turn_count": self.case.turn_count,
                "node_count": len(self.graph.data.nodes),
                "edge_count": len(self.graph.data.edges),
                "builder": "bfcl_ground_truth",
            }
        )
        return self.graph
