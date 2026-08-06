from .utils import canonical_json


MILESTONE_SYSTEM_PROMPT = """Summarize the current milestone achieved at the end of this turn.
Return JSON only with exactly these keys:
{
  "stage": "...",
  "progress": ["..."],
  "current_state": ["..."],
  "user_goal": ["..."]
}

- stage: A short, stable lowercase snake_case name representing the task stage reached at this milestone (e.g., file_located, directory_created, content_verified, or partial_progress).
- progress: A list of confirmed prerequisites and accomplishments achieved up to this turn that remain valid. Derive this from historical milestones, the current environment state, and user queries.
- current_state: A list of short, self-contained facts describing the actual environment state at the current milestone, derived from the current environment state.
- user_goal: A list of concrete objectives and user intents for the current turn, derived from the current user request and conversation history.

Requirements:
- Use short, concrete, and self-contained facts.
- Preserve exact names, paths, identifiers, parameters, and values.
- Include only confirmed facts. Do not include future work, reasoning steps, internal tool names, or execution details.
- Avoid repeating the same fact across fields unless required to keep a field self-contained.
- Before responding, verify that the complete output is valid JSON. Properly escape all double quotes, backslashes, and line breaks within JSON strings."""

# Backward-compatible import name for integrations using the original prompt.
MILESTONE_PROMPT = MILESTONE_SYSTEM_PROMPT

# The caller supplies `historical_milestones`, `current_state`,
# `current_query`, and bounded `previous_queries` in the user message.


TRAJECTORY_WRITER_PROMPT = """You are a trajectory-to-memory writer. Extract candidate procedural knowledge from exactly one tool-use trajectory for the transition from the source milestone to the target milestone. Do not compare against existing memory and do not produce operations.

Return JSON only with exactly this structure:
{
  "analysis": "Brief causal analysis of the outcome.",
  "insights": ["High-level reusable principle."],
  "rules": [{"condition":"Observable situation.","action":"Concrete imperative guidance.","reason":"Causal reason."}],
  "checklist": ["Observable completion condition."]
}

Insights are general principles, not call narration. Rules must be evidence-supported and contain condition, action, and reason. Checklist items are verified outcomes, not actions. Use empty arrays when no supported knowledge exists. For success, identify the specific Winning Move. For failure, preserve the successful prefix, locate the earliest evidence-supported Breakpoint, and state an evidence-supported correction; omit unsupported corrections. Do not emit Markdown or text outside JSON."""


def trajectory_writer_user_prompt(payload: dict) -> str:
    return f"""【Source Milestone】
{payload["source_milestone"]}
【Target Milestone】
{payload["target_milestone"]}
【Trajectory Outcome】
{payload["success_or_failure"]}
【Trajectory】
{canonical_json(payload["trajectory"])}
【Failure Reason】
{payload.get("failure_reason") or "Not available; use only observable evidence."}
Return the trajectory summary JSON."""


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

The retrieved Tool Summary is guidance, not a mandatory tool sequence:
- Use key_insights as high-level decision principles when choosing the next action.
- Use each rule's condition and reason with the current request, environment, available tools, and observed results to judge relevance.
- Use the checklist as observable completion criteria; confirm each applicable item rather than assuming it is complete.

Prefer the shortest action sequence supported by current evidence. Reuse valid tool results and preserve successful partial progress. If memory is irrelevant, conflicts with stronger current evidence, or refers to unavailable capabilities, ignore it and reason from the current task state. Evidence sources have different reliability: direct edge evidence is strongest, similar-node evidence depends on similarity/confidence, and graph insights are generalized guidance. Never override the current user request, environment, or tool results with memory."""
