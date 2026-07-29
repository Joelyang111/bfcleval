from __future__ import annotations

from .utils import canonical_json


MILESTONE_SYSTEM_PROMPT = """Summarize the achieved state of one tool-use turn.
Return JSON only with exactly these keys:
{
  "stage": "...",
  "progress": ["..."],
  "current_state": ["..."]
}

- stage: a short lowercase snake_case name for the task stage after execution.
- progress: completed prerequisites that remain valid plus progress newly completed or confirmed in this turn. Derive it from previous milestones, both environment states, the current user request, tool calls, and tool results.
- current_state: the resulting environment state after execution, derived only from the environment state after execution.

Use a stable stage name such as file_located, directory_created, content_verified, or partial_progress. Use short, self-contained facts. Preserve exact names, paths, identifiers, and values. Include only confirmed facts. Do not include future work, reasoning, tool names, or execution details. Do not repeat the same fact across fields unless needed to make current_state self-contained.
If this turn adds no confirmed progress and causes no relevant state change, output exactly NO_NEW_MILESTONE."""


def milestone_user_prompt(payload: dict) -> str:
    return f"""【Previous Milestones】
{canonical_json(payload["previous_milestones"])}
【Environment State Before Execution】
{canonical_json(payload["state_before"])}
【Current User Request】
{canonical_json(payload["current_query"])}
【Tool Calls】
{canonical_json(payload["tool_calls"])}
【Tool Results】
{canonical_json(payload["tool_results"])}
【Environment State After Execution】
{canonical_json(payload["state_after"])}
Return the milestone JSON."""


SITUATION_SYSTEM_PROMPT = """Summarize the situation before tool execution for outgoing-edge retrieval.
Return JSON only with exactly these keys:
{
  "user_goal": "...",
  "current_stage": "...",
  "current_environment": ["..."],
  "pending_objective": "...",
  "constraints": ["..."],
  "available_tools": ["..."]
}

- user_goal: the concrete goal of the current turn, derived from the current user request and conversation context.
- current_stage: the broad task stage before execution. Use a short, stable lowercase snake_case name.
- current_environment: confirmed environment facts relevant to the current turn.
- pending_objective: the immediate objective for this edge, derived primarily from the target milestone and expressed in the context of the current request and environment.
- constraints: explicit requirements and restrictions affecting the current turn.
- available_tools: tools relevant to completing the pending objective, using tool names and short capability descriptions.

Use previous milestones and the environment state before execution to determine the current stage and environment.
Use the current user request and conversation history to determine the current-turn goal and constraints.
Use the target milestone to determine the pending objective.
Use the available functions to determine relevant available tools.

Keep values short, concrete, and self-contained. Preserve exact paths, filenames, identifiers, values, and tool names. Do not include reasoning, tool results, predicted outcomes, or unrelated future work."""


def situation_user_prompt(payload: dict) -> str:
    return f"""【Existing Situation Summary】
{canonical_json(payload.get("existing_situation_summary", {}))}
【Previous Milestones】
{canonical_json(payload.get("previous_milestones", []))}
【Target Milestone】
{payload["target_milestone"]}
【Environment State Before Execution】
{canonical_json(payload.get("state_before", {}))}
【Conversation History】
{canonical_json(payload.get("conversation_history", []))}
【Current User Request】
{canonical_json(payload.get("current_query", []))}
【Available Functions】
{canonical_json(payload.get("available_functions", []))}
Return the situation summary JSON."""


TOOL_SUMMARY_COMMON_PROMPT = """You are an agent memory evolution module.
Update the Tool Summary stored on one milestone-transition edge.

The Tool Summary contains reusable procedural knowledge for moving from the source milestone to the target milestone:
{
  "key_insights": [{"id": 1, "content": "A stable decision principle."}],
  "checklist": ["An observable condition required before transition."]
}

Do not summarize the supplied trajectory. Extract knowledge that remains useful across different tools and execution orders.
For failed updates, a successful Ground-Truth Trajectory for the same turn is also provided as diagnostic evidence.

Key Insights:
- explain high-level principles that make the transition reliable;
- must not be individual tool calls or trajectory-specific descriptions;
- should not duplicate knowledge already covered by another insight.

Checklist items:
- describe observable verification conditions, not actions or tool sequences;
- preserve useful existing conditions;
- add missing conditions and remove redundant ones when necessary.

Use EDIT when an existing insight is incomplete, too specific, missing a condition, or insufficiently robust. Preserve its core meaning, include its integer insight_id, and do not merge unrelated principles.
Use ADD only for a genuinely new, reusable transition principle.
Return an empty operations list only when the trajectory provides no additional insight.

The updated knowledge should become more general, robust, reusable, and effective at preventing future failures.

Return XML only with exactly this structure:
<tool_summary>
  <operations>
    <operation type="ADD"><content>...</content></operation>
    <operation type="EDIT" insight_id="1"><content>...</content></operation>
  </operations>
  <checklist>
    <item>...</item>
  </checklist>
</tool_summary>

Use only ADD or EDIT. EDIT must include an integer insight_id. Return an empty <operations /> element when no insight needs to change. Always return the complete checklist. Do not include Markdown fences or text outside <tool_summary>. Escape XML-reserved characters in text values."""


TOOL_SUMMARY_SUCCESS_PROMPT = """The supplied trajectory succeeded.

Use it as positive evidence for this milestone transition. Identify:
- effective decision principles that made the transition reliable;
- necessary verification conditions satisfied before the target milestone;
- patterns that remain valid across different tools or execution orders.

Use EDIT when the trajectory exposes a missing condition or makes an existing insight more general. Use ADD only for a new reusable principle. Do not infer a condition merely because an action was attempted; it must be supported by tool results or state changes."""


TOOL_SUMMARY_FAILURE_PROMPT = """The supplied execution trajectory failed. A successful Ground-Truth Trajectory for the same turn is also supplied as diagnostic evidence.

Compare the two trajectories before updating the Tool Summary:
1. Infer the intended transition from the request, source milestone, and target milestone.
2. Preserve any prefix of the failed trajectory whose tool results or observable state changes are consistent with the intended transition.
3. Find the earliest causal divergence that explains the failure. Check for a wrong or missing function, argument name/value/type/destination, prerequisite, ordering constraint, unnecessary action, unsupported assumption, output transformation, or missing verification.
4. Contrast the observable effects of that divergence with the successful reference: tool results and state before/after are stronger evidence than surface-level call similarity.
5. Convert only the causal difference into a concise, reusable decision principle and observable checklist condition.

The Ground-Truth Trajectory is a diagnostic reference, not a mandatory tool sequence. Different calls or ordering are valid when they satisfy the same request and observable postconditions. Do not add an insight when the difference is merely stylistic or both approaches are observably valid.

Use EDIT when an existing insight is related but missing the condition needed to prevent this failure. Use ADD only for a distinct reusable principle not already represented. Preserve supported existing knowledge. Do not copy either trajectory's call sequence, invent unavailable evidence, or overfit to task-specific names and values.

The resulting Tool Summary must be usable by an execution-time agent. Never mention ground truth, golden answers, validators, checkers, hidden state, trajectory comparison, or the fact that a previous attempt failed. State the insight directly as an actionable principle. When exact output content or format is required, explicitly preserve tool output unchanged unless the request requires a transformation.

Return at most 3 ADD/EDIT operations. Keep the complete checklist concise, deduplicated, and limited to observable transition conditions."""


def tool_summary_system_prompt(trajectory_success: bool) -> str:
    outcome_prompt = (
        TOOL_SUMMARY_SUCCESS_PROMPT
        if trajectory_success
        else TOOL_SUMMARY_FAILURE_PROMPT
    )
    return f"{TOOL_SUMMARY_COMMON_PROMPT}\n\n{outcome_prompt}"


def tool_summary_user_prompt(payload: dict) -> str:
    outcome = payload["success_or_failure"]
    trajectory_label = (
        "Successful Trajectory"
        if outcome == "success"
        else "Failed Trajectory"
    )
    failure_section = ""
    if outcome == "failure":
        failure_section = f"""
【Failure Reason】
{payload.get("failure_reason") or "Not available; use only observable evidence."}
【Ground-Truth Successful Trajectory for the Same Turn】
{canonical_json(payload.get("ground_truth_trajectory", {}))}
"""
    return f"""【Source Milestone】
{payload["source_milestone"]}
【Target Milestone】
{payload["target_milestone"]}
【Existing Tool Summary】
{canonical_json(payload.get("existing_summary", {}))}
【Trajectory Outcome】
{outcome}
【{trajectory_label}】
{canonical_json(payload["trajectory"])}
{failure_section}Return the Tool Summary update XML."""


MEMORY_INJECTION_SYSTEM_PROMPT = """You are currently executing a tool-use task.
Retrieved memories are guidance, not a mandatory tool sequence.
Use the Tool Summary to understand the critical objectives and verification conditions.
If a memory does not match the current situation, ignore it and reason from current evidence."""

def memory_injection_text(
    current_milestone: str,
    tool_summary: dict,
) -> str:
    return f"""{MEMORY_INJECTION_SYSTEM_PROMPT}

Current confirmed milestone:
{current_milestone}

Retrieved Tool Summary:
{canonical_json(tool_summary)}"""
