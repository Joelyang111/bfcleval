# Prompt XML migration

`berkeley-function-call-leaderboard/milestone_stage1` now requests XML for the two structured LLM outputs:

- Situation Summary: `<situation>` with its seven fixed fields.
- Tool Summary updates: `<tool_summary>` with operation and checklist elements.

`MILESTONE_SYSTEM_PROMPT` remains a one-sentence plain-text output because it is embedded for semantic retrieval. Memory injection also remains JSON input context.

The new XML parsers in `milestone_stage1/utils.py` remove optional XML code fences, validate the expected root and structure, and convert the results back to the existing Python dictionaries. Therefore graph storage, retrieval, reports, and downstream ToolSummary logic continue to use their original JSON-serializable internal data structures.
