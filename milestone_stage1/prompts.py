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
Return JSON only with exactly these keys:
{
  "user_goal": "...",
  "current_stage": "...",
  "current_environment": "...",
  "available_evidence": "...",
  "pending_objective": "...",
  "constraints": "...",
  "notes": "..."
}"""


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


TOOL_SUMMARY_SYSTEM_PROMPT = """You update procedural knowledge for successful transitions between the same milestone pair.
You will receive an existing Tool Summary (empty at first) and one successful trajectory.
Do not summarize the specific trajectory. Identify decision patterns that remain valid across successful executions.
Key Insights explain why a transition succeeds. Checklist items are observable conditions, not tool sequences.
When updating:
1. KEEP if the trajectory is already covered.
2. REFINE if it clarifies a condition in an existing insight.
3. ADD if it reveals a genuinely new procedural principle.
Preserve necessary content and do not remove an insight based on one trajectory.
Return JSON only:
{
  "operation": "KEEP|REFINE|ADD",
  "reason": "...",
  "tool_summary": {
    "key_insights": [{"content": "..."}],
    "checklist": ["..."]
  }
}"""


def tool_summary_user_prompt(payload: dict) -> str:
    return f"""【Source Milestone】
{payload["source_milestone"]}
【Target Milestone】
{payload["target_milestone"]}
【Existing Tool Summary】
{canonical_json(payload.get("existing_tool_summary", {}))}
【Successful Trajectory】
{canonical_json(payload["successful_trajectory"])}
Update the shared Tool Summary."""


MEMORY_INJECTION_SYSTEM_PROMPT = """You are currently executing a tool-use task.
Retrieved memories are guidance, not a mandatory tool sequence.
Use the Tool Summary to understand the critical objectives and verification conditions.
If a memory does not match the current situation, ignore it and reason from current evidence."""

FAILURE_TRAJECTORY_ANALYSIS_PROMPT = """Before acting, analyze up to the two most recent Failure Trajectories using only information observable to the agent at execution time: the user request, current milestone, Tool Summary, tool calls and results, and observable state changes.

For each failure:

1. Preserve the parts supported by successful tool results.
2. Infer the most likely cause from errors, missing effects, unsupported assumptions, incorrect arguments or ordering, or unnecessary transformations.
3. Specify what to preserve, what not to repeat, and what must change.

Then create a corrected plan:

* Preserve the successful prefix and revise the earliest failed or unsupported action.
* Do not copy failed calls. If the same failure appears twice, materially change the action or arguments.
* Prefer the shortest action sequence directly supported by the request and tool results.
* Pass tool outputs unchanged unless transformation or formatting is explicitly requested.
* Verify every function, argument, value, and ordering constraint before execution.

Use Failure Trajectories only as negative evidence. Ignore unrelated failures. If fewer than two are available, analyze those available."""


def memory_injection_text(
    current_milestone: str,
    tool_summary: dict,
    failures: list[dict],
) -> str:
    return f"""{MEMORY_INJECTION_SYSTEM_PROMPT}

Current confirmed milestone:
{current_milestone}

Retrieved Tool Summary:
{canonical_json(tool_summary)}

{FAILURE_TRAJECTORY_ANALYSIS_PROMPT}

Relevant Failure Trajectories:
{canonical_json(failures)}"""
