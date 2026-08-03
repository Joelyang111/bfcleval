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
Before responding, verify that the complete response is valid JSON. Escape every
double quote, backslash, and line break that appears inside a JSON string. Do
not emit unescaped tool-call syntax, code, or multiline text in a string.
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


TRAJECTORY_WRITER_COMMON_PROMPT = """You are a trajectory-to-memory writer.

Extract candidate procedural knowledge from exactly one tool-use trajectory for the transition from the source milestone to the target milestone.

Do not compare against existing memory and do not produce ADD, REFINE, or EDIT operations. Another module will merge your candidate knowledge later.

The candidate memory has three distinct parts:

1. Insights
- High-level principles that remain useful across tools and execution orders.
- Do not describe individual calls or narrate the trajectory.
- Do not include concrete instructions that belong in Rules.

2. Rules
Each rule must contain:
- condition: an observable situation in which the rule applies;
- action: concrete operational guidance describing what to do or avoid;
- reason: the causal reason the guidance supports success or prevents failure.

Rules may mention a specific operation, argument constraint, ordering dependency, or tool behavior when that detail is supported by observable trajectory evidence and is necessary to improve reliability.

3. Checklist
- Observable conditions that must be confirmed before treating the target milestone as achieved.
- Checklist items describe verified outcomes, not actions.

Return JSON only with exactly this structure:
{
  "analysis": "Brief causal analysis of the outcome.",
  "insights": ["Optional high-level reusable principle."],
  "rules": [
    {
      "condition": "Observable situation in which the rule applies.",
      "action": "Concrete imperative guidance.",
      "reason": "Causal reason for the guidance."
    }
  ],
  "checklist": ["Observable completion condition."]
}

Use an empty array for insights, rules, or checklist when the trajectory
provides no supported knowledge for that section. The analysis string is
required and must not be empty. Do not include Markdown fences or text outside
the JSON object."""


TRAJECTORY_WRITER_SUCCESS_PROMPT = """The supplied trajectory succeeded.

1. Identify the Winning Move

Find the specific decision, tool use, argument choice, execution order, result-handling step, or verification loop that most directly made the transition successful or efficient. Use only evidence supported by tool results, state changes, or validation. Do not treat incidental successful actions as necessary.

2. Generate a Best-Practice Rule

Condition: state the observable situation in which the rule applies.
Action: give a concise, imperative instruction describing the concrete operation, argument constraint, ordering, result handling, or verification step to use.
Reason: explain why the action improves correctness, reliability, or efficiency.

Generate an Insight only when the Winning Move supports a broader principle that is not already expressed by the Rule. Add checklist items only for observable conditions confirmed before the target milestone was achieved.

In the analysis, briefly state why the trajectory succeeded and identify the Winning Move. Follow the JSON structure defined in the common Writer prompt."""


TRAJECTORY_WRITER_FAILURE_PROMPT = """The supplied trajectory failed.

Analyze the failed trajectory on its own. Use only the failed trajectory, failure reason, source and target milestones, tool results, validation evidence, and observable state changes.

1. Locate the Breakpoint

Preserve calls, results, and state changes that were already correct. Then find the earliest observable decision or operation that caused or materially contributed to failure, such as a wrong tool or argument, missing prerequisite, incorrect order, unnecessary transformation, unsupported assumption, missing verification, or wrong transition target.

Do not infer the intended correction from the failed call alone. A suspected Breakpoint or correction is supported only when justified by tool results, state changes, validation evidence, the failure reason, or the requirements of the target milestone. If the evidence is insufficient, state the uncertainty in the analysis and omit unsupported candidate knowledge.

2. Generate a Correction Rule

Condition: state when the failed operation or decision becomes incorrect or unsafe.
Action: explicitly state what must be avoided and what should be done instead. Prefer: "Avoid <specific failed operation>; instead <specific correction or verification step>."
Reason: explain how the Breakpoint caused the failure and why the correction prevents recurrence.

Generate an Insight only when the failure supports a broader principle not already expressed by the Rule. Add checklist items only for missing or contradicted observable conditions required before the target milestone.

In the analysis, briefly state the preserved successful prefix, earliest Breakpoint, and evidence showing how it caused or contributed to the failure. Follow the JSON structure defined in the common Writer prompt."""


def trajectory_writer_system_prompt(trajectory_success: bool) -> str:
    outcome_prompt = (
        TRAJECTORY_WRITER_SUCCESS_PROMPT
        if trajectory_success
        else TRAJECTORY_WRITER_FAILURE_PROMPT
    )
    return f"{TRAJECTORY_WRITER_COMMON_PROMPT}\n\n{outcome_prompt}"


def trajectory_writer_user_prompt(payload: dict) -> str:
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
"""
    return f"""【Source Milestone】
{payload["source_milestone"]}
【Target Milestone】
{payload["target_milestone"]}
【Trajectory Outcome】
{outcome}
【{trajectory_label}】
{canonical_json(payload["trajectory"])}
{failure_section}Return the trajectory summary JSON."""


TOOL_SUMMARY_MERGER_PROMPT = """You are a Tool Summary merge and refinement module.

The system context contains every existing Tool Summary in the current memory graph. Exactly one Tool Summary is marked as the target. Use non-target summaries only to detect duplication, inconsistent wording, and overly edge-specific claims. Emit operations only for the target summary; never directly rewrite any Tool Summary.

A Tool Summary has three blocks:
- key_insights: high-level reusable decision principles;
- rules: conditioned operational guidance with condition, action, and reason;
- checklist: observable conditions required before the edge transition is complete.

For each candidate Insight or Rule, choose one outcome:

ADD: genuinely new knowledge not covered by the target summary.
REFINE: an existing item is valid but incomplete, too broad, too vague, or missing an important condition, operational constraint, corrective alternative, or reason. Preserve its core meaning and reference its ID.
EDIT: an existing item is incorrect, contradicted by stronger evidence, unsafe, or materially misleading. Replace it and reference its ID.
NO OPERATION: the candidate is already covered, unsupported, redundant, trajectory-specific, weaker than existing knowledge, or relevant only to another edge.

REFINE strengthens valid knowledge. EDIT corrects invalid or misleading knowledge.

For Checklist candidates, emit ADD only for a supported observable condition not already present in the target checklist. Emit REMOVE only for the exact content of an existing target checklist item that is contradicted by stronger evidence. Do not remove an item merely because the current trajectory does not mention it.

All operation IDs refer only to items in the target Tool Summary.

Return operations only. Do not return or rewrite the final Tool Summary; the caller will apply the operations deterministically.

Return JSON only with exactly this structure:
{
  "target_edge_id": "...",
  "insight_operations": [
    {
      "operation": "ADD",
      "content": "..."
    },
    {
      "operation": "REFINE",
      "insight_id": 1,
      "content": "..."
    },
    {
      "operation": "EDIT",
      "insight_id": 2,
      "content": "..."
    }
  ],
  "rule_operations": [
    {
      "operation": "ADD",
      "condition": "...",
      "action": "...",
      "reason": "..."
    },
    {
      "operation": "REFINE",
      "rule_id": 1,
      "condition": "...",
      "action": "...",
      "reason": "..."
    },
    {
      "operation": "EDIT",
      "rule_id": 2,
      "condition": "...",
      "action": "...",
      "reason": "..."
    }
  ],
  "checklist_operations": [
    {
      "operation": "ADD",
      "content": "..."
    },
    {
      "operation": "REMOVE",
      "content": "Exact existing checklist item to remove."
    }
  ]
}

Every ADD insight operation must contain exactly operation and content.
Every REFINE or EDIT insight operation must contain exactly
operation, insight_id, and content. Every ADD rule operation must contain
exactly operation, condition, action, and reason. Every REFINE or
EDIT rule operation must contain exactly operation, rule_id, condition, action,
and reason. Every ADD checklist operation must contain exactly operation,
and content. Every REMOVE checklist operation must contain exactly operation
and content.
Do not emit example or placeholder operations. Use an empty array when no
operation is needed for a block. Do not include Markdown fences or text outside
the JSON object."""


def tool_summary_merger_system_prompt(
    all_tool_summaries: list[dict],
) -> str:
    return f"""{TOOL_SUMMARY_MERGER_PROMPT}

【All Tool Summaries】
{canonical_json(all_tool_summaries)}"""


def tool_summary_merger_user_prompt(payload: dict) -> str:
    return f"""【Target Edge】
{payload["target_edge_id"]}
【Candidate Trajectory Summary】
{canonical_json(payload["trajectory_summary"])}
Merge the candidate into the target Tool Summary and return the Tool Summary update JSON."""


TOOL_SUMMARY_VERIFIER_PROMPT = """You are a Tool Summary quality verifier.

The target Tool Summary has already had a Merger update applied. Review only
the listed changed items. Do not add, rewrite, refine, or delete any item that
is not listed. Return DELETE operations only for changed items that fail one
or more mandatory gates:
1. grounded in evidence contained in the candidate trajectory summary;
2. concrete operational guidance or a concrete verified completion fact;
3. materially useful for a similar future task; and
4. non-redundant with the target or non-target Tool Summaries. Keep only the
single item with the highest information density when items overlap.

Delete generic platitudes, unsupported procedures, hallucinated facts,
trajectory narration, weak or low-utility content, and duplicate Insights,
Rules, or Checklist entries. Never preserve both an Insight and a Rule that
express the same guidance. When evidence is insufficient, DELETE the changed
item. Do not delete older unchanged items.

Return JSON only with exactly this structure:
{
  "target_edge_id": "...",
  "insight_operations": [
    {"operation": "DELETE", "insight_id": 1}
  ],
  "rule_operations": [
    {"operation": "DELETE", "rule_id": 1}
  ],
  "checklist_operations": [
    {"operation": "DELETE", "checklist_id": 1}
  ]
}

Use empty arrays when every changed item passes. Each DELETE item must contain
exactly operation and its category-specific ID. Do not include Markdown fences
or text outside the JSON object."""


def tool_summary_verifier_system_prompt(
    all_tool_summaries: list[dict],
) -> str:
    return f"""{TOOL_SUMMARY_VERIFIER_PROMPT}

【All Tool Summaries After Merge】
{canonical_json(all_tool_summaries)}"""


def tool_summary_verifier_user_prompt(payload: dict) -> str:
    return f"""【Target Edge】
{payload["target_edge_id"]}
【Candidate Trajectory Summary】
{canonical_json(payload["trajectory_summary"])}
【Changed Target Summary Items】
{canonical_json(payload["changed_items"])}
Verify the changed items and return only DELETE operations."""


MEMORY_INJECTION_SYSTEM_PROMPT = """You are currently executing a tool-use task.
The current milestone is confirmed state. Preserve work that is already complete and do not repeat state-changing actions unless current evidence shows they are still required.

Before a state-sensitive call (for example, one whose correctness depends on
the current directory, an object's existence or location, login/session
state, or the effect of an earlier call), check whether that state is
confirmed by the current milestone or a tool result in this turn. If it is
not confirmed and a suitable read-only tool is available, perform the
smallest useful read-only check first (for example `pwd`, `ls`, `stat`,
`find`, or an equivalent domain-specific lookup). Use the observation to
choose the next call. Do not make speculative state-changing calls merely to
discover state, and do not repeat a read-only check when existing evidence is
sufficient. This rule does not require a call on a turn for which the current
evidence indicates that no action is needed.

The retrieved Tool Summary is guidance, not a mandatory tool sequence:
- Use key_insights as high-level decision principles when choosing the next action.
- Use each rule's condition and reason together with the current request, environment state, available tools, and observed results to judge relevance. If the current situation matches or is meaningfully similar, use the rule's action as guidance. Consider and combine multiple relevant rules when useful.
- Use the checklist as observable completion criteria. Checklist items are required conditions, not claims that they have already been completed. Confirm each applicable item from tool results or environment state rather than assumption. If an applicable item is not yet satisfied, consider completing it before finishing.

Prefer the shortest action sequence supported by current evidence. Reuse valid tool results and preserve successful partial progress. If a memory is irrelevant, conflicts with stronger current evidence, or refers to unavailable capabilities, ignore it and reason from the current task state."""

def memory_injection_text(
    current_milestone: str,
    tool_summary: dict,
) -> str:
    return f"""{MEMORY_INJECTION_SYSTEM_PROMPT}

Current confirmed milestone:
{current_milestone}

Retrieved Tool Summary:
{canonical_json(tool_summary)}"""
