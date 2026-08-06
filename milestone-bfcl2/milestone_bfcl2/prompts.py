MILESTONE_PROMPT = """You summarize a BFCL turn boundary as a reusable milestone.
The milestone must describe the environment and the query that will be executed next.
Use only confirmed state. Do not invent success or expose hidden ground truth.
Return one JSON object with exactly these fields:
{
  "user_query": "the next user goal, or <END_OF_TASK>",
  "current_stage": "the current execution stage",
  "current_state": "a compact self-contained description of the current environment",
  "confirmed_progress": "progress confirmed by tool results and validation",
  "terminal": false
}
The destination after turn k must use the post-turn environment and turn k+1 query."""


TOOL_SUMMARY_OPERATIONS_PROMPT = """You maintain tool-use knowledge on one directed milestone edge.
Use the latest failure when present and the latest correct trajectory. If the edge has no
correct trajectory, a semantically similar correct trajectory may be supplied as fallback.
Return JSON with `operations` and `reason`. Each operation is one of:
- {"operation":"ADD","content":"..."}
- {"operation":"EDIT","item_id":"k1","content":"..."}
- {"operation":"DELETE","item_id":"k1"}
- {"operation":"KEEP"}
Keep durable, actionable rules: tool choice/order, important arguments, state checks, and
mistakes to avoid. Do not copy incidental identifiers unless they are part of the rule."""


TOOL_SUMMARY_CHANGE_PROMPT = """Assess how much the proposed tool summary differs from the old one.
Return JSON only:
{
  "significant_change": true,
  "contradiction": false,
  "reason": "..."
}
Set significant_change when behavior, ordering, validation, or constraints materially change.
Set contradiction when the new evidence conflicts with an existing rule."""


INSIGHT_OPERATIONS_PROMPT = """You maintain high-level reusable insights supported by a cluster
of similar milestones. Infer rules from the supplied tool summaries and trajectories. Prefer
successful evidence; failures may add cautions. Every rule must be supported by evidence above
the similarity threshold. Return JSON with `operations` and `reason`, using ADD/EDIT/DELETE/KEEP
operations with stable item IDs exactly like the tool-summary operation format. Insights must be
more general than a single tool summary and must not include unsupported details."""


MEMORY_INJECTION_HEADER = """Stage-2 graph memory follows. Evidence sources have different
reliability. Treat direct edge evidence as strongest, similar-node evidence according to its
similarity/confidence, and insight rules as generalized guidance. Never override the current
user request, current environment, or tool results with memory."""

