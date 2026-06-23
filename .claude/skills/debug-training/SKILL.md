---
name: debug-training
description: Debug a failed or broken training run. Use when training crashes, produces NaN metrics, MLflow logging fails, or results look wrong. Also use when the user says "training broke", "got an error", or "something's wrong with the run".
---

## Diagnostic sequence

Run these checks in order. Stop at the first failure you find — fix it before continuing.

### 1. Config validity
```bash
uv run python -c "import yaml; c = yaml.safe_load(open('training/config.yaml')); print('Config OK'); print(c)"
```
Common issues: malformed YAML after a bad agent edit, missing required keys, values of wrong type (string where int expected).

### 2. Dataset integrity
```bash
uv run python training/verify_data.py
```
Common issues: missing category folders, corrupted images, path issues on Windows.

### 3. Last MLflow run status
```bash
uv run python -c "
import mlflow
client = mlflow.tracking.MlflowClient()
runs = client.search_runs('0', order_by=['start_time DESC'], max_results=1)
if runs:
    r = runs[0]
    print(f'Status: {r.info.status}')
    print(f'Start: {r.info.start_time}')
    print(f'End: {r.info.end_time}')
    print(f'Metrics: {r.data.metrics}')
    print(f'Params: {r.data.params}')
else:
    print('No MLflow runs found')
"
```
Common issues: run stuck in RUNNING state (previous crash didn't clean up), no metrics logged (crash before evaluation).

### 4. Guardrails log
Check if the last guardrail validation passed:
```bash
uv run python -c "
import json
from pathlib import Path
log = Path('experiments/experiment_log.json')
if log.exists():
    entries = json.loads(log.read_text())
    if entries:
        last = entries[-1]
        print(f'Last experiment: {last.get(\"idea\", {}).get(\"short_name\", \"unknown\")}')
        print(f'Changes applied: {json.dumps(last.get(\"changes\", []), indent=2)}')
"
```

### 5. Git diff
```bash
git diff HEAD~1 training/ agent/
```
Check what changed since the last known-good state. If the agent made a bad edit, `git checkout HEAD~1 -- <file>` to revert just that file.

### 6. Reproduce in isolation
```bash
uv run python training/train.py
```
Run training standalone. If it fails here, the issue is in training code or config, not the agent layer.

## Common fixes

**NaN metrics:** Usually caused by learning rate too high or corrupt feature extraction. Reset config.yaml to last known-good values from experiment_log.json.

**MLflow "run already active" error:** A previous run didn't end cleanly. Run:
```python
import mlflow
mlflow.end_run()
```

**Import errors after agent code change:** Check that the agent didn't add a dependency not in pyproject.toml. If so: `uv add <package>`.

**Out of memory:** Reduce batch_size or coreset_sampling_ratio in config.yaml. This is a CPU machine — large memory banks will swap.

## After fixing

1. Run `uv run python training/train.py` to confirm it works
2. Check MLflow UI shows the new run with valid metrics
3. Commit the fix: `git add -A && git commit -m "Fix: <what broke and why>"`