---
name: run-experiment
description: Run one experiment iteration through the full agent loop. Use when the user says "run an experiment", "try the next idea", "iterate", or "improve the model". Do NOT auto-invoke — training costs compute and modifies files.
disable-model-invocation: true
allowed-tools: Bash(uv run *) Read Write
---

## Pre-flight checks

Before running anything:

1. Verify config.yaml exists and is valid YAML: `uv run python -c "import yaml; yaml.safe_load(open('training/config.yaml'))"`
2. Verify dataset is present: `uv run python training/verify_data.py`
3. Check disk space: at least 500MB free
4. Check .env has ANTHROPIC_API_KEY set: `uv run python -c "from dotenv import load_dotenv; import os; load_dotenv(); assert os.getenv('ANTHROPIC_API_KEY'), 'Missing API key'"`

## Current state

!`uv run python -c "
import json
from pathlib import Path
log = Path('experiments/experiment_log.json')
if log.exists():
    entries = json.loads(log.read_text())
    print(f'Experiments run so far: {len(entries)}')
    if entries:
        last = entries[-1]
        print(f'Last experiment: {last.get(\"idea\", {}).get(\"short_name\", \"baseline\")}')
        print(f'Last avg_image_auroc: {last.get(\"metrics\", {}).get(\"avg_image_auroc\", \"N/A\")}')
else:
    print('No experiments yet — this will be the first run after baseline.')
"`

## Experiment loop (one iteration)

Execute these steps in order. Stop and report if any step fails.

### Step 1: Analyst
Run `agent/analyst.py` to read the latest MLflow run and identify failure patterns.
- Input: MLflow metrics from the most recent run
- Output: structured analysis string identifying top 3 weaknesses
- Verify: output is non-empty and mentions specific categories + metrics

### Step 2: Ideator
Run `agent/ideator.py` with the analyst output.
- Input: analyst output + experiment_log.json history
- Output: 2-3 ranked hypotheses, each with idea/expected_impact/risk/config_changes
- Verify: no hypothesis duplicates a previously tried experiment (check experiment_log.json)

### Step 3: Present to user
Print the top hypothesis clearly. Ask: "Apply this and run training? (y/n)"
Do NOT proceed without explicit user confirmation.

### Step 4: Guardrails
Run `agent/guardrails.py` on the proposed changes.
- Validate config values are within sane ranges
- If code changes: verify syntax with py_compile
- If guardrails fail: report the reason, do not proceed

### Step 5: Implement
Run `agent/implementor.py` to apply changes.
- For config changes: modify specific keys in config.yaml via tools.modify_config()
- For code changes: edit the target file surgically
- Verify: `git diff` shows only intended changes

### Step 6: Train
Run `uv run python training/train.py`
- Expected runtime: 3-5 minutes on CPU
- Verify: MLflow logs a new run, results table prints

### Step 7: Log
Append the experiment entry to experiments/experiment_log.json:
```json
{
  "iteration": <next_number>,
  "idea": <hypothesis_dict>,
  "changes": <list_of_changes>,
  "metrics": <training_output_metrics>,
  "improvement": <delta_vs_previous_best>
}
```

### Step 8: Git checkpoint
`git add -A && git commit -m "Experiment <N>: <hypothesis_short_name>"`

Report the results: which categories improved, which didn't, and what the new avg_image_auroc is.