# Prompt JSON format

`berkeley-function-call-leaderboard/milestone_stage1` requests JSON for all
structured LLM outputs:

- Milestone and Situation Summary outputs.
- Trajectory Summary with analysis, insights, rules, and checklist.
- Tool Summary updates with insight operations, rule operations, and checklist.

`NO_NEW_MILESTONE` remains a plain-text sentinel. Memory injection also remains
JSON input context.

The JSON parsers in `milestone_stage1/utils.py` remove optional JSON code
fences, validate exact keys and nested structures, and normalize the results
into the existing Python dictionaries. Graph storage, retrieval, reports, and
downstream ToolSummary logic continue to use the same JSON-serializable
internal data structures.
