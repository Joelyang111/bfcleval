from __future__ import annotations

from .utils import canonical_json


MILESTONE_SYSTEM_PROMPT = """You are a milestone extractor for tool-use trajectories.
A milestone represents the critical task state that has been genuinely achieved, remains valid at the current moment, and may affect subsequent decisions.
You will receive:
1. The current user request;
2. Previous milestones;
3. The environment state before execution;
4. The environment state after execution;
5. The tool calls made in the current turn and their results;
6. The functions available in the current turn.
Combine the previous milestone, the newly completed progress in the current turn, and the post-execution environment state to generate a concise, self-contained current milestone suitable for semantic embedding and retrieval.
The current milestone should capture:
- Important previously achieved states that still remain valid;
- New progress completed or confirmed in the current turn;
- The resulting critical task state after execution.
Requirements:
- Describe only facts that have been completed, confirmed, and are still valid.
- Do not mention future steps, remaining goals, tool names, or execution details.
- Do not simply restate the user request.
- Do not mechanically concatenate previous milestones.
- Preserve key objects, locations, states, and results that may affect later tool calls.
- For state-changing operations, rely primarily on the post-execution environment state.
- For read-only operations, rely primarily on the tool results.
- If the current turn produces no new critical progress, output NO_NEW_MILESTONE.
- Output exactly one concise sentence of no more than 100 words.
- Output only the milestone text, without explanation."""


def milestone_user_prompt(payload: dict) -> str:
    return f"""【Current User Request】
{canonical_json(payload["current_query"])}
【Previous Milestones】
{canonical_json(payload["previous_milestones"])}
【Environment State Before Execution】
{canonical_json(payload["state_before"])}
【Environment State After Execution】
{canonical_json(payload["state_after"])}
【Tool Calls in the Current Turn】
{canonical_json(payload["tool_calls"])}
【Tool Results】
{canonical_json(payload["tool_results"])}
【Available Functions】
{canonical_json(payload.get("available_functions", []))}
Generate the milestone representing the task progress achieved up to the current point."""


SITUATION_SYSTEM_PROMPT = """You are summarizing the current decision context of a tool-use agent.
Your summary will be stored as memory and later retrieved through semantic similarity.
The goal is not to summarize the conversation. Compress the execution state into the information required for choosing the next action.
Depend on the existing situation summary, current environment state, conversation history, previously completed milestones, current request, and available functions.
Preserve stable context, generalize trajectory-specific descriptions, and do not infer unsupported facts.
Return XML only, using exactly this structure:
<situation>
  <user_goal>...</user_goal>
  <current_stage>...</current_stage>
  <current_environment>...</current_environment>
  <available_evidence>...</available_evidence>
  <pending_objective>...</pending_objective>
  <constraints>...</constraints>
  <notes>...</notes>
</situation>
Do not include Markdown fences or text outside the root <situation> element.
Escape XML-reserved characters in text values when necessary."""


def situation_user_prompt(payload: dict) -> str:
    return f"""【Existing Situation Summary】
{canonical_json(payload.get("existing_situation_summary", {}))}
【Current Environment】
{canonical_json(payload.get("current_environment", {}))}
【Conversation History】
{canonical_json(payload.get("conversation_history", []))}
【Previously Completed Milestones】
{canonical_json(payload.get("previous_milestones", []))}
【Current Request】
{canonical_json(payload.get("current_query", []))}
【Available Functions】
{canonical_json(payload.get("available_functions", []))}
Generate the retrieval-oriented Situation Summary."""


TOOL_SUMMARY_COMMON_PROMPT = """You are an agent memory evolution module.

Your task is to update the Tool Summary stored on a milestone transition edge.

The Tool Summary represents reusable procedural knowledge that helps an agent successfully transition from a source milestone to a target milestone.

You will receive:
- Existing Tool Summary
- A new execution trajectory
- For a failed trajectory, the successful Ground-Truth Trajectory for the same turn

Your goal is NOT to summarize the trajectory.
Instead, extract general transition knowledge that improves future decision making.(key insight and check list)

{
  "key_insights": [{"id": 1, "content": "High-level procedural principle explaining why successful trajectories reach the next milestone."}],
  "checklist": ["Critical conditions that should be satisfied before transitioning to the next milestone."]
}
Key Insight is a high-level procedural principle that explains why a transition can reach the target milestone.
A Key Insight should capture stable decision knowledge rather than a specific tool sequence.
A good Key Insight should remain valid even if successful trajectories use different tools or different execution orders.
Examples of good Key Insights include:
- Always retrieve the customer profile before operating on an account.
- Verify that all required information has been collected before invoking the final action.
- Avoid repeatedly querying information that has already been confirmed.
Do NOT write Key Insights as individual tool calls or trajectory summaries.
Checklist is a set of critical conditions that should be satisfied before transitioning to the next milestone.
Each checklist item should describe a verification condition instead of an action.
Good examples include: customer identity verified; customer_id obtained; eligibility confirmed; required information collected.
Avoid writing tool sequences in the checklist.
Key Insights explain the reasoning principles behind successful transitions.
Checklist items describe the observable conditions that indicate those principles have been satisfied.

You can perform two types of updates:

1. EDIT existing insight

Modify an existing insight when the new trajectory shows that:

- the existing insight is incomplete;
- the existing insight misses an important condition;
- the existing insight is too specific and should be generalized;
- new evidence reveals that the existing insight is not robust enough.

When editing:
- preserve the original core meaning;
- only add necessary missing information;
- do not merge unrelated principles into one insight.

2. ADD new insight

Create a new insight only when:

- the trajectory reveals a genuinely new transition principle;
- no existing insight covers this knowledge;
- the insight is reusable across similar tasks.

Do NOT add:
- specific tool call sequences;
- task-specific details;
- descriptions of one trajectory;
- duplicate knowledge already covered by existing insights.

Checklist rules:

Checklist items should describe verification conditions before reaching the target milestone.

Good examples:

- customer identity verified
- required information collected
- authorization confirmed

Bad examples:

- call get_customer_info
- execute transfer API

When updating checklist:
- preserve useful existing conditions;
- add missing verification conditions;
- remove redundant conditions if necessary.

Do not prefer keeping existing insights unchanged.

Only keep an insight unchanged when the new trajectory provides no additional information.

The updated Tool Summary should become:
- more general
- more robust
- more reusable
- better at preventing future failures
Return XML only, using this structure:
<tool_summary>
  <operations>
    <operation type="ADD"><content>...</content></operation>
    <operation type="EDIT" insight_id="1"><content>...</content></operation>
  </operations>
  <checklist>
    <item>...</item>
  </checklist>
</tool_summary>
Use only ADD or EDIT for the operation type. EDIT operations must include an integer insight_id.
Do not include Markdown fences or text outside the root <tool_summary> element.
Escape XML-reserved characters in text values when necessary."""


TOOL_SUMMARY_SUCCESS_PROMPT = """The supplied trajectory succeeded.

Use it as positive evidence for this milestone transition. Identify:
- effective decision principles that made the transition reliable;
- necessary verification conditions that were satisfied before the target milestone;
- reliable patterns that should remain valid across different tools or execution orders.

Use EDIT when the successful trajectory exposes a missing condition or makes an existing insight more general. Use ADD only for a new reusable principle not covered by the existing summary. Do not infer a condition merely because an action was attempted; it must be supported by the trajectory's results or state."""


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
    trajectory_prompt = (
        TOOL_SUMMARY_SUCCESS_PROMPT
        if trajectory_success
        else TOOL_SUMMARY_FAILURE_PROMPT
    )
    return f"{TOOL_SUMMARY_COMMON_PROMPT}\n\n{trajectory_prompt}"


def tool_summary_user_prompt(payload: dict) -> str:
    result = payload["success_or_failure"]
    trajectory_label = (
        "Successful Execution Trajectory"
        if result == "success"
        else "Failed Execution Trajectory"
    )
    failure_section = ""
    if result == "failure":
        failure_section = f"""

Failure Reason:

{payload.get("failure_reason") or "Not available; infer only from observable evidence."}


Ground-Truth Successful Trajectory for the Same Turn:

{canonical_json(payload.get("ground_truth_trajectory", {}))}
"""
    return f"""Existing Tool Summary:

{canonical_json(payload.get("existing_summary", {}))}


Source Milestone:

{payload["source_milestone"]}


Target Milestone:

{payload["target_milestone"]}


Trajectory Result:

{result}


{trajectory_label}:

{canonical_json(payload["trajectory"])}{failure_section}


Update the Tool Summary.

Output format:

<tool_summary>
  <operations>
    <operation type="ADD"><content>...</content></operation>
    <operation type="EDIT" insight_id="1"><content>...</content></operation>
  </operations>
  <checklist>
    <item>...</item>
  </checklist>
</tool_summary>"""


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
