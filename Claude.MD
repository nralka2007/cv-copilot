# CV-Copilot

Autonomous agent that iteratively improves a PatchCore anomaly detection model on MVTec AD. Claude analyzes MLflow metrics, proposes improvements, implements config/code changes, validates via guardrails, trains, and loops until target KPI is hit.

## Commands

```
uv run python training/train.py          # Run baseline training (faster with GPU)
uv run python agent/orchestrator.py      # Run the full agent loop
uv run mlflow ui                         # Launch MLflow dashboard at localhost:5000
uv run pytest                            # Run tests
uv run python training/verify_data.py    # Check dataset integrity
```

## Architecture

```
training/config.yaml  ← single source of truth for all hyperparams
training/train.py     ← PatchCore training + MLflow logging
training/patchcore.py ← core algorithm (feature extraction, memory bank, scoring)
training/evaluate.py  ← per-category AUROC, pixel AUROC, F1, precision, recall
training/dataset.py   ← MVTec AD loader

agent/orchestrator.py ← main loop: analyst → ideator → implementor → guardrails → trainer
agent/analyst.py      ← reads MLflow, identifies failure patterns via Claude API
agent/ideator.py      ← proposes ranked improvement hypotheses via Claude API
agent/implementor.py  ← applies config.yaml changes or code modifications
agent/guardrails.py   ← validates changes before training runs
agent/tools.py        ← tool functions wrapping the training pipeline
agent/prompts/        ← system prompts for each sub-agent
```

## Key Design Rules

- **config.yaml is king.** All hyperparameters live there. Agent code modifies config through `tools.modify_config()`, never by editing train.py directly.
- **Read before write.** Always read current config.yaml before modifying it. Don't generate a fresh config from scratch — load existing, change specific keys, write back.
- **One idea per experiment.** The ideator proposes multiple hypotheses but the orchestrator applies only one per training run. Compound changes make it impossible to attribute improvements.
- **Raw metrics to analyst.** Pass MLflow metric dicts directly to the analyst agent. Don't pre-interpret or summarize — let the analyst do the reasoning.
- **Guardrails are not optional.** Every change goes through `guardrails.validate()` before training. No exceptions, even for "simple" config tweaks.

## Conventions

- API key in `.env` via python-dotenv. Never hardcode. Never commit.
- All Claude API calls use `claude-sonnet-4-6` model.
- Experiment history stored in `experiments/experiment_log.json` — append-only, never overwrite.
- Use `rich` for terminal output (tables, progress bars, status).
- Use `pathlib.Path` everywhere. No string path concatenation.
- Type hints on all function signatures.

## Known Constraints

- **GPU available.** Training runs on GPU. Keep training fast: 3 categories (bottle, hazelnut, metal_nut), feature extraction with ResNet-18, epochs ≤ 15.
- **faiss-cpu won't install.** sklearn's NearestNeighbors is the fallback — already wired into patchcore.py.
- **Windows dev machine.** Use `Path` not `/` string joins. Test subprocess calls work with PowerShell.
- **API budget ~$5.** Each agent iteration costs ~$0.01-0.05. Don't waste calls on retries without changing the prompt.

## Anti-patterns (things that have gone wrong before)

- Don't add try/except around every MLflow call. Only handle failures that have actually occurred.
- Don't refactor training/patchcore.py "for readability" when making config changes. Touch only what the experiment requires.
- Don't create new Python files for one-off utility functions. Add them to the relevant existing module.
- When the ideator suggests an idea similar to a previous experiment, reject it. Check experiment_log.json for novelty.
- Don't add "flexibility" to the config schema (dynamic keys, plugin architectures). The config is intentionally flat and simple.

---

**These guidelines are working if:** diffs are small and traceable to a specific experiment hypothesis, config.yaml stays the single source of truth, and no training run starts without passing guardrails.