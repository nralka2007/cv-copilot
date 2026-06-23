"""Tool functions for the CV-Copilot agent pipeline."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "training" / "config.yaml"
EXPERIMENT_LOG = PROJECT_ROOT / "experiments" / "experiment_log.json"
MLFLOW_EXPERIMENT = "cv-copilot-mvtec-baseline"


def read_config() -> dict:
    """Read the current training configuration from training/config.yaml.

    Returns the full contents as a nested dict. Always call this before
    modify_config to understand current state before making changes.

    Returns:
        {"status": "ok", "config": <nested dict of all hyperparameters>}
    """
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    return {"status": "ok", "config": config}


def _deep_merge(base: dict, updates: dict) -> dict:
    """Recursively merge updates into base without touching unrelated keys."""
    result = dict(base)
    for key, value in updates.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def modify_config(updates: dict) -> dict:
    """Apply targeted changes to training/config.yaml.

    Reads the current config, deep-merges the provided updates, and writes
    back. Preserves all keys not mentioned in updates — never regenerates
    the file from scratch. Safe to call multiple times.

    Args:
        updates: Nested dict matching the config structure, e.g.
                 {"patchcore": {"num_neighbors": 15}} or
                 {"scoring": {"method": "top_k", "top_k": 10}}

    Returns:
        {"status": "ok", "updated_config": <full merged config>, "changes": <updates applied>}
    """
    with open(CONFIG_PATH) as f:
        current = yaml.safe_load(f)
    unknown = set(updates.keys()) - set(current.keys())
    if unknown:
        return {"status": "error", "message": f"Unknown config sections: {sorted(unknown)}"}
    merged = _deep_merge(current, updates)
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(merged, f, default_flow_style=False, sort_keys=False)
    return {"status": "ok", "updated_config": merged, "changes": updates}


def run_training() -> dict:
    """Execute training/train.py and capture all output.

    Runs the full training + evaluation pipeline using the current
    config.yaml. Results are logged to MLflow automatically. Typically
    completes in 2-8 minutes with GPU.

    Returns:
        {"status": "ok"|"error", "exit_code": int, "stdout": str, "stderr": str}
    """
    db_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "training" / "train.py")],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={**os.environ, "MLFLOW_TRACKING_URI": db_uri},
    )
    return {
        "status": "ok" if result.returncode == 0 else "error",
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _mlflow_client() -> tuple[MlflowClient, str | None]:
    """Return (client, experiment_id), or (client, None) if experiment missing."""
    db_path = (PROJECT_ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    return client, (experiment.experiment_id if experiment else None)


def read_mlflow_results(n: int = 5) -> dict:
    """Fetch the last n MLflow runs with their params and metrics.

    Queries the MLflow tracking server ordered newest-first. Use this to
    compare how metrics have changed across experiments and identify trends.

    Args:
        n: Number of most recent runs to return (default 5)

    Returns:
        {"status": "ok", "runs": [
            {"run_id", "run_name", "start_time", "status",
             "params": {...}, "metrics": {...}},
            ...
        ]}
    """
    client, experiment_id = _mlflow_client()
    if experiment_id is None:
        return {
            "status": "error",
            "message": f"Experiment '{MLFLOW_EXPERIMENT}' not found",
            "runs": [],
        }

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        max_results=n,
        order_by=["start_time DESC"],
    )
    return {
        "status": "ok",
        "runs": [
            {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name,
                "start_time": datetime.fromtimestamp(
                    run.info.start_time / 1000, tz=timezone.utc
                ).isoformat(),
                "status": run.info.status,
                "params": dict(run.data.params),
                "metrics": dict(run.data.metrics),
            }
            for run in runs
        ],
    }


def get_failure_analysis() -> dict:
    """Return per-category image AUROC from the latest run, worst-to-best.

    Identifies which categories the model struggles with most. Use this
    to focus improvement hypotheses on the weakest categories first.

    Returns:
        {"status": "ok", "run_id": str, "run_name": str,
         "categories": [{"category": str, "image_auroc": float, "pixel_auroc": float}, ...],
         "weakest_category": str}
        Categories are sorted from worst to best image AUROC.
    """
    client, experiment_id = _mlflow_client()
    if experiment_id is None:
        return {"status": "error", "message": f"Experiment '{MLFLOW_EXPERIMENT}' not found"}

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        max_results=1,
        order_by=["start_time DESC"],
        filter_string="attributes.status = 'FINISHED'",
    )
    if not runs:
        return {"status": "error", "message": "No FINISHED runs found"}

    run = runs[0]
    metrics = run.data.metrics

    # Metric keys are "{category}_auroc" and "{category}_pixel_auroc"
    # Exclude aggregate keys like "avg_image_auroc" and "avg_pixel_auroc"
    categories = []
    for key, value in metrics.items():
        if key.endswith("_auroc") and not key.startswith("avg_") and "_pixel_" not in key:
            cat = key[: -len("_auroc")]
            categories.append({
                "category": cat,
                "image_auroc": value,
                "pixel_auroc": metrics.get(f"{cat}_pixel_auroc"),
            })

    categories.sort(key=lambda x: x["image_auroc"])
    return {
        "status": "ok",
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "categories": categories,
        "weakest_category": categories[0]["category"] if categories else None,
    }


def list_previous_experiments() -> dict:
    """Return a summary of all experiments recorded in experiment_log.json.

    Each entry captures the hypothesis tested, config changes applied, and
    resulting metrics. Use this to avoid re-testing failed ideas and to
    identify patterns in what has improved performance.

    Returns:
        {"status": "ok", "count": int, "experiments": [
            {"id", "hypothesis", "config_changes", "avg_auroc", "timestamp"}, ...
        ]}
    """
    if not EXPERIMENT_LOG.exists():
        return {"status": "ok", "count": 0, "experiments": []}

    with open(EXPERIMENT_LOG) as f:
        try:
            experiments = json.load(f)
        except json.JSONDecodeError as e:
            return {"status": "error", "message": f"experiment_log.json is corrupt: {e}", "experiments": []}

    summaries = [
        {
            "id": e.get("id"),
            "hypothesis": e.get("hypothesis"),
            "config_changes": e.get("config_changes"),
            "avg_auroc": e.get("metrics", {}).get("avg_image_auroc"),
            "timestamp": e.get("timestamp"),
        }
        for e in experiments
    ]
    return {"status": "ok", "count": len(summaries), "experiments": summaries}


if __name__ == "__main__":
    from rich.console import Console
    from rich.pretty import pprint

    console = Console()

    console.print("[bold blue]--- read_config() ---[/bold blue]")
    cfg = read_config()
    pprint(cfg)

    console.print("\n[bold blue]--- read_mlflow_results(5) ---[/bold blue]")
    results = read_mlflow_results(5)
    pprint(results)
