---
name: add-agent-tool
description: Add a new tool function to agent/tools.py that wraps part of the training pipeline for the agent to call. Use when adding capabilities like new metrics, new config parameters, or new MLflow queries.
---

## Before writing any code

1. Read the current `agent/tools.py` to see existing tools and their patterns
2. Read whichever training module the new tool will wrap (e.g., `training/evaluate.py`, `training/patchcore.py`)
3. Identify whether this is a read-only tool (safe) or a write tool (needs guardrails)

## Tool function pattern

Every tool in agent/tools.py follows this structure:

```python
def tool_name(param1: type, param2: type) -> dict:
    """One-line description of what this tool does.

    Args:
        param1: What this parameter controls.
        param2: What this parameter controls.

    Returns:
        Dict with keys: key1 (type), key2 (type).
    """
    # Implementation here
    return {"key1": value1, "key2": value2}
```

Requirements:
- Type hints on all parameters and return type
- Docstring is mandatory — Claude API uses it as the tool description
- Return a dict, not a raw value — makes it easier to extend later
- Read-only tools should never modify files or state
- Write tools must go through guardrails.validate() before applying changes

## After writing the tool

1. Add a smoke test at the bottom of tools.py under `if __name__ == "__main__":`
2. Run it: `uv run python agent/tools.py`
3. If the tool will be called by the analyst or ideator, update the relevant prompt in `agent/prompts/` to mention the new tool's availability
4. If the tool modifies config.yaml or source files, add validation rules to `agent/guardrails.py`

## Don't

- Don't create a separate file for one tool. All tools live in tools.py.
- Don't add tools speculatively. Only add a tool when a specific agent (analyst/ideator/implementor) needs it for a concrete experiment.
- Don't duplicate functionality — check if an existing tool already covers the use case.