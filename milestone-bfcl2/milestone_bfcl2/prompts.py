from .utils import canonical_json


MILESTONE_PROMPT = """You summarize a BFCL turn boundary as a reusable milestone.
Use only confirmed facts from the historical milestones, the current environment
state, the current user request, and the conversation context. Do not invent
success, expose hidden ground truth, describe future work, include reasoning, or
mention tools or execution details.

Return exactly one valid JSON object with exactly these fields:
{
  "stage": "a short stable lowercase snake_case stage name",
  "progress": "still-valid prerequisites that have already been completed",
  "current_state": "a concise self-contained description of the current environment state",
  "user_goal": "the concrete goal for the current boundary, or <END_OF_TASK>",
  "terminal": false
}

Field rules:
- `stage` must be a short, stable lowercase snake_case label such as
  `file_located`, `directory_created`, `content_verified`, or `partial_progress`.
- `progress` must contain only prerequisites that remain valid and are
  confirmed as completed. Infer them from historical milestones, the current
  environment state, and the query.
- `current_state` describes only the currently confirmed environment state.
- `user_goal` is the concrete goal for this boundary, inferred from the current
  user request and conversation context. For a destination after turn k, it must
  represent turn k+1's actual query.
- Keep facts short and self-contained. Preserve exact names, paths, identifiers,
  and values. Avoid repeating the same fact across fields unless needed to keep
  `current_state` self-contained.
- Do not include subsequent work, speculation, reasoning, tool names, or execution
  details.
- Before responding, verify that the complete response is valid JSON and contains
  no Markdown or text outside the JSON object.

For the last turn, use `user_goal` = `<END_OF_TASK>` and `terminal` = true."""

# Compatibility alias for integrations that imported the remote prompt name.
MILESTONE_SYSTEM_PROMPT = MILESTONE_PROMPT


TRAJECTORY_WRITER_COMMON_PROMPT = """You are a trajectory-to-memory writer.

Extract candidate procedural knowledge for the transition from the source milestone to the target milestone. Do not compare against existing Tool Summaries and do not produce ADD, REFINE, or EDIT operations. Another module will merge your candidate knowledge later.

The candidate memory has three distinct parts:

1. Insights
- High-level principles that remain useful across tools and execution orders.
- Do not narrate individual calls.
- Do not put concrete operational instructions here when they belong in Rules.

2. Rules
Each rule must contain:
- condition: an observable situation in which the rule applies;
- action: concrete operational guidance describing what to do or avoid;
- reason: the causal reason the guidance supports success or prevents failure.

3. Checklist
- Observable conditions that must be confirmed before treating the target milestone as achieved.
- Checklist items describe verified outcomes, not actions.

Return JSON only with exactly this structure:
{
  "analysis": "Brief causal analysis of the outcome.",
  "insights": ["Optional high-level reusable principle."],
  "rules": [{"condition":"Observable situation.","action":"Concrete imperative guidance.","reason":"Causal reason."}],
  "checklist": ["Observable completion condition."]
}

Use empty arrays when the evidence does not support knowledge for that section. The analysis string is required and must not be empty. Do not emit Markdown fences or text outside the JSON object."""


TRAJECTORY_WRITER_SUCCESS_PROMPT = """The supplied trajectory is a successful trajectory from the current task.

Identify the Winning Move: the specific decision, tool use, argument choice, execution order, result-handling step, or verification loop that most directly made the transition successful or efficient. Use only evidence supported by tool results, state changes, or validation. Do not treat incidental successful actions as necessary.

Generate a Best-Practice Rule with:
- condition: the observable situation in which the rule applies;
- action: a concise imperative instruction describing the concrete operation, argument constraint, ordering, result handling, or verification step;
- reason: why the action improves correctness, reliability, or efficiency.

Generate an Insight only when the Winning Move supports a broader principle that is not already expressed by the Rule. Add checklist items only for observable conditions confirmed before the target milestone was achieved. In the analysis, briefly state why the trajectory succeeded and identify the Winning Move.

If the successful trajectory has no tool calls, abstention is the Winning Move. Infer only from the user query, assistant response, and official BFCL validation whether the model correctly waited for a missing parameter or for a newly supplied function. Write a rule that explicitly says not to guess parameters or invent tool calls, to clearly request/explain the missing prerequisite, and to wait for the next user turn. Do not claim that any environment change occurred."""


TRAJECTORY_WRITER_FAILURE_PROMPT = """The primary trajectory is a failed trajectory from the current task. The reference trajectories, if present, are successful trajectories from other similar milestones or tasks.

Analyze the primary failed trajectory and compare it with the reference successful trajectories. Keep the two roles separate: reference trajectories are evidence for possible winning moves, not facts about the current task and not scripts to replay verbatim.

1. Locate the Breakpoint in the primary failed trajectory.
- Preserve calls, results, and state changes that were already correct.
- Find the earliest observable decision or operation that caused or materially contributed to failure.
- Use the failure reason, tool results, validation evidence, and state changes.

2. Compare against the reference successes.
- Identify which successful decision, ordering, argument constraint, result handling, or verification step is relevant to the current failure.
- Use a reference only when the similarity and evidence support the comparison.
- Do not copy case-specific identifiers or unsupported corrections.

3. Generate a Correction Rule.
- condition: when the failed operation or decision becomes incorrect or unsafe;
- action: what must be avoided and what should be done or verified instead;
- reason: how the Breakpoint caused the failure and why the correction prevents recurrence.

Generate an Insight only when the comparison supports a broader principle not already expressed by the Rule. Add checklist items only for missing or contradicted observable conditions required before the target milestone. In the analysis, state the preserved successful prefix, earliest Breakpoint, relevant reference winning move, and the evidence connecting them. If no reference trajectory is available, rely only on the primary failure evidence and do not invent a correction."""


# Compatibility alias for integrations that imported the old single-trajectory prompt.
TRAJECTORY_WRITER_PROMPT = TRAJECTORY_WRITER_COMMON_PROMPT


def trajectory_writer_system_prompt(trajectory_success: bool) -> str:
    if trajectory_success:
        outcome_prompt = TRAJECTORY_WRITER_SUCCESS_PROMPT
    else:
        outcome_prompt = TRAJECTORY_WRITER_FAILURE_PROMPT
    return f"{TRAJECTORY_WRITER_COMMON_PROMPT}\n\n{outcome_prompt}"


def trajectory_writer_user_prompt(payload: dict) -> str:
    outcome = payload["success_or_failure"]
    if outcome == "success":
        return f"""【Current Task Source Milestone】
{payload["source_milestone"]}
【Current Task Target Milestone】
{payload["target_milestone"]}
【Current Task Outcome】
success
【Current Task Successful Trajectory】
{canonical_json(payload["trajectory"])}
Return the trajectory summary JSON."""

    references = payload.get("reference_trajectories") or []
    reference_sections: list[str] = []
    for index, reference in enumerate(references, 1):
        reference_sections.append(
            f"""【Reference Task {index} Source Milestone】
{reference.get("source_milestone", "")}
【Reference Task {index} Target Milestone】
{reference.get("target_milestone", "")}
【Reference Task {index} Successful Trajectory】
{canonical_json(reference.get("trajectory", {}))}"""
        )
    references_text = "\n".join(reference_sections) or (
        "【Reference Successful Trajectories】\nNone available."
    )
    return f"""【Current Task Source Milestone】
{payload["source_milestone"]}
【Current Task Target Milestone】
{payload["target_milestone"]}
【Current Task Failure Reason】
{payload.get("failure_reason") or "Not available; use only observable evidence."}
【Current Task Failed Trajectory】
{canonical_json(payload["trajectory"])}

{references_text}
Return the comparative trajectory summary JSON."""


TOOL_SUMMARY_MERGER_PROMPT = """You are a Tool Summary merge and refinement module. The system context contains every existing Tool Summary in the graph; exactly one is the target. Use non-target summaries only to detect duplication, inconsistent wording, and overly edge-specific claims. Emit operations only for the target summary.

A Tool Summary has key_insights (high-level principles), rules (condition/action/reason guidance), and checklist (observable completion conditions).

For Insights and Rules: ADD genuinely new knowledge; REFINE valid but incomplete knowledge; EDIT incorrect, contradicted, unsafe, or misleading knowledge; otherwise emit no operation. IDs refer only to target items. For Checklist: ADD only a new supported condition; REMOVE only an exact existing item contradicted by stronger evidence.

Return JSON only:
{"target_edge_id":"...","insight_operations":[{"operation":"ADD","content":"..."},{"operation":"REFINE","insight_id":1,"content":"..."},{"operation":"EDIT","insight_id":2,"content":"..."}],"rule_operations":[{"operation":"ADD","condition":"...","action":"...","reason":"..."},{"operation":"REFINE","rule_id":1,"condition":"...","action":"...","reason":"..."},{"operation":"EDIT","rule_id":2,"condition":"...","action":"...","reason":"..."}],"checklist_operations":[{"operation":"ADD","content":"..."},{"operation":"REMOVE","content":"Exact existing checklist item."}]}
Use empty arrays when no operation is required. Do not output a rewritten summary, placeholders, Markdown, or other text."""


def tool_summary_merger_system_prompt(all_tool_summaries: list[dict]) -> str:
    return f"{TOOL_SUMMARY_MERGER_PROMPT}\n\n【All Tool Summaries】\n{canonical_json(all_tool_summaries)}"


def tool_summary_merger_user_prompt(payload: dict) -> str:
    return f"""【Target Edge】
{payload["target_edge_id"]}
【Candidate Trajectory Summary】
{canonical_json(payload["trajectory_summary"])}
Merge the candidate into the target Tool Summary and return the update JSON."""


TOOL_SUMMARY_VERIFIER_PROMPT = """You are a Tool Summary quality verifier. Review only the listed changed target items. Return DELETE operations only for changed items that are not grounded in the candidate trajectory summary, are not concrete/useful, or are redundant with target or non-target summaries. Do not change older items. Keep only the highest-information-density item when items overlap.

Return JSON only:
{"target_edge_id":"...","insight_operations":[{"operation":"DELETE","insight_id":1}],"rule_operations":[{"operation":"DELETE","rule_id":1}],"checklist_operations":[{"operation":"DELETE","checklist_id":1}]}
Use empty arrays when all changed items pass. Do not emit Markdown or other text."""


def tool_summary_verifier_system_prompt(all_tool_summaries: list[dict]) -> str:
    return f"{TOOL_SUMMARY_VERIFIER_PROMPT}\n\n【All Tool Summaries After Merge】\n{canonical_json(all_tool_summaries)}"


def tool_summary_verifier_user_prompt(payload: dict) -> str:
    return f"""【Target Edge】
{payload["target_edge_id"]}
【Candidate Trajectory Summary】
{canonical_json(payload["trajectory_summary"])}
【Changed Target Summary Items】
{canonical_json(payload["changed_items"])}
Verify the changed items and return only DELETE operations."""


TOOL_SUMMARY_CHANGE_PROMPT = """Assess the materiality of one completed Tool Summary update.
Compare the summary before and after merge and verification. Use the candidate trajectory
summary and the merge/verifier operations as evidence. Return JSON only:
{
  "significant_change": true,
  "contradiction": false,
  "reason": "..."
}

Set significant_change only when the update materially changes future execution guidance:
for example a new or corrected operational rule, a changed ordering/argument constraint,
a new completion criterion, removal of unsafe guidance, or a change affecting multiple
summary sections. Do not set it merely for wording cleanup, duplicates removed by the
verifier, or a redundant item with no behavioral effect.

Set contradiction when the resulting summary changes or removes existing guidance because
the new trajectory evidence conflicts with it. The reason must identify the material effect
or explain why the update is minor. Do not emit Markdown or other text."""


def tool_summary_change_user_prompt(payload: dict) -> str:
    return f"""【Target Edge】
{payload["target_edge_id"]}
【Tool Summary Before】
{canonical_json(payload["tool_summary_before"])}
【Candidate Trajectory Summary】
{canonical_json(payload["trajectory_summary"])}
【Merge Update】
{canonical_json(payload["merge_update"])}
【Verifier Update】
{canonical_json(payload["verification_update"])}
【Tool Summary After】
{canonical_json(payload["tool_summary_after"])}
Assess the update materiality JSON."""


INSIGHT_OPERATIONS_PROMPT = """You maintain a flat collection of high-level reusable Insights
for a cluster of similar milestone transitions. An Insight is a concise, meaningful guide that
should remain useful across different cases sharing the same kind of situation. It is not a
copy of an edge trajectory, a tool call sequence, or a case-specific fact.

The evidence contains structured Tool Summaries. Interpret their fields as follows:
- key_insights: edge-level decision principles. They may suggest a broader pattern, but are
  not automatically cluster-level insights.
- rules: conditioned operational guidance. Each rule's condition, action, and reason describe
  when and why a concrete approach works for one edge.
- checklist: observable completion conditions for one edge transition. These are verification
  evidence, not general instructions by themselves.

Infer an Insight only when it is supported by multiple similar edges or trajectories, or when
the supplied cluster evidence otherwise directly supports a cross-case generalization. Prefer
successful evidence; failures may contribute narrowly phrased cautions. Do not include exact
paths, case IDs, incidental identifiers, raw tool-call syntax, unsupported causal claims, or
guidance that applies only to one edge. Do not duplicate a rule verbatim: abstract its reusable
decision principle. If the evidence is insufficient, make no change.

The stored Insight collection is flat. Every existing item has a stable `item_id` and `content`.
Return JSON only with exactly these keys:
{
  "operations": [
    {"operation": "ADD", "content": "..."},
    {"operation": "EDIT", "item_id": "k1", "content": "..."},
    {"operation": "DELETE", "item_id": "k1"},
    {"operation": "KEEP"}
  ],
  "reason": "..."
}

Use ADD only for genuinely new reusable guidance. Use EDIT only to correct or materially
strengthen an existing item while preserving its stable item_id. Use DELETE only for an item
contradicted by stronger evidence, redundant with another item, or no longer reusable. Use KEEP
when no change is supported. Do not emit Markdown, a rewritten complete collection, or text
outside the JSON object."""


MEMORY_INJECTION_HEADER = """You are currently executing a tool-use task.
The current milestone is confirmed state. Preserve work that is already complete and do not repeat state-changing actions unless current evidence shows they are still required.

Before a state-sensitive call, check whether that state is confirmed by the current milestone or a tool result in this turn. If it is not confirmed and a suitable read-only tool is available, perform the smallest useful read-only check first. Do not make speculative state-changing calls merely to discover state, and do not repeat a read-only check when existing evidence is sufficient.

Each retrieved Tool Summary is structured JSON with `key_insights`, `rules`,
and `checklist`. Numeric item IDs are storage metadata, not priorities or
instructions. Interpret the summary as guidance, not a mandatory tool sequence:
- Use key_insights as high-level decision principles when choosing the next action.
- Use each rule's condition and reason with the current request, environment, available tools, and observed results to judge relevance.
- Use the checklist as observable completion criteria; confirm each applicable item rather than assuming it is complete.

Prefer the shortest action sequence supported by current evidence. Reuse valid
tool results and preserve successful partial progress. Raw successful
trajectories are supporting examples rather than scripts to replay verbatim.
If memory is irrelevant, conflicts with stronger current evidence, or refers to
unavailable capabilities, ignore it and reason from the current task state.
Evidence sources have different reliability: direct edge evidence is strongest,
similar-node evidence depends on similarity/confidence, and graph insights are
generalized guidance. Never override the current user request, environment, or
tool results with memory."""
