"""Main training and evaluation script for MVTec AD anomaly detection."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
import mlflow
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Windows
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.dataset import MVTecDataset
from training.feature_extractor import FeatureExtractor
from training.patchcore import PatchCoreLite
from training.evaluate import compute_metrics, compute_pixel_auroc


console = Console()


def load_config(config_path: str = "training/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def extract_features(
    dataloader: DataLoader,
    feature_extractor: FeatureExtractor,
    layer_name: str,
) -> tuple:
    """Extract features from all images in a dataloader."""
    all_features = []
    all_labels = []
    all_gt_masks = []
    all_defect_types = []

    for batch in dataloader:
        images = batch["image"]
        with torch.no_grad():
            features = feature_extractor(images)
        all_features.append(features[layer_name])
        all_labels.append(batch["label"].numpy())
        all_gt_masks.append(batch["gt_mask"].numpy())
        all_defect_types.extend(batch["defect_type"])

    return (
        all_features,
        np.concatenate(all_labels),
        np.concatenate(all_gt_masks),
        all_defect_types,
    )


def visualize_results(
    category: str,
    test_dataset: MVTecDataset,
    anomaly_maps: np.ndarray,
    image_scores: np.ndarray,
    labels: np.ndarray,
    save_dir: Path,
    n_show: int = 8,
):
    """Save visualization of top anomalous and normal predictions."""
    save_dir.mkdir(parents=True, exist_ok=True)

    # Denormalization transform
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Show top defective detections
    defect_indices = np.where(labels == 1)[0]
    if len(defect_indices) > 0:
        sorted_defect = defect_indices[np.argsort(image_scores[defect_indices])[::-1]]
        show_indices = sorted_defect[:n_show]

        fig, axes = plt.subplots(2, min(n_show, len(show_indices)), figsize=(3 * n_show, 6))
        if len(show_indices) == 1:
            axes = axes.reshape(-1, 1)

        for i, idx in enumerate(show_indices):
            sample = test_dataset[idx]
            img = sample["image"].permute(1, 2, 0).numpy()
            img = (img * std + mean).clip(0, 1)

            axes[0, i].imshow(img)
            axes[0, i].set_title(f"Score: {image_scores[idx]:.2f}")
            axes[0, i].axis("off")

            axes[1, i].imshow(anomaly_maps[idx], cmap="hot")
            axes[1, i].set_title(sample["defect_type"])
            axes[1, i].axis("off")

        fig.suptitle(f"{category} — Top Anomaly Detections")
        plt.tight_layout()
        plt.savefig(save_dir / f"{category}_detections.png", dpi=100)
        plt.close()


def run_single_category(config: dict, category: str) -> dict:
    """Train and evaluate on a single MVTec AD category."""
    console.print(f"\n[bold blue]Processing: {category}[/bold blue]")

    # Load data
    train_dataset = MVTecDataset(
        root=config["data"]["root"],
        category=category,
        split="train",
        image_size=config["data"]["image_size"],
        center_crop=config["data"]["center_crop"],
    )
    test_dataset = MVTecDataset(
        root=config["data"]["root"],
        category=category,
        split="test",
        image_size=config["data"]["image_size"],
        center_crop=config["data"]["center_crop"],
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    console.print(f"  Train: {len(train_dataset)} images | Test: {len(test_dataset)} images")

    # Initialize feature extractor (auto-detects GPU)
    layer = config["feature_extractor"]["layers_to_extract"][0]
    feature_extractor = FeatureExtractor(
        backbone=config["feature_extractor"]["backbone"],
        layers=[layer],
    )
    console.print(f"  Using device: [bold]{feature_extractor.device}[/bold]")

    # Extract training features
    console.print(f"  Extracting training features ({layer})...")
    start = time.time()
    train_features, _, _, _ = extract_features(train_loader, feature_extractor, layer)
    feat_time = time.time() - start
    console.print(f"  Feature extraction took {feat_time:.1f}s")

    # Fit PatchCore
    console.print("  Fitting PatchCore memory bank...")
    model = PatchCoreLite(
        num_neighbors=config["patchcore"]["num_neighbors"],
        coreset_sampling_ratio=config["patchcore"]["coreset_sampling_ratio"],
        distance_metric=config["patchcore"]["distance_metric"],
        scoring_method=config["scoring"]["method"],
        top_k=config["scoring"]["top_k"],
        gaussian_blur_sigma=config["scoring"]["gaussian_blur_sigma"],
    )
    model.fit(train_features)

    # Extract test features and predict
    console.print("  Evaluating on test set...")
    test_features, test_labels, test_gt_masks, test_defect_types = extract_features(
        test_loader, feature_extractor, layer
    )

    # Predict on each batch
    all_image_scores = []
    all_anomaly_maps = []
    for feat_batch in test_features:
        result = model.predict(feat_batch)
        all_image_scores.append(result["image_scores"])
        all_anomaly_maps.append(result["anomaly_maps"])

    image_scores = np.concatenate(all_image_scores)
    anomaly_maps = np.concatenate(all_anomaly_maps)

    # Compute metrics
    metrics = compute_metrics(test_labels, image_scores)

    # Pixel-level AUROC (resize anomaly maps to match gt masks)
    gt_masks_squeezed = test_gt_masks.squeeze(1)  # [N, H, W]
    if anomaly_maps.shape[1:] != gt_masks_squeezed.shape[1:]:
        from skimage.transform import resize as sk_resize
        resized_maps = np.zeros_like(gt_masks_squeezed)
        for i in range(len(anomaly_maps)):
            resized_maps[i] = sk_resize(
                anomaly_maps[i],
                gt_masks_squeezed.shape[1:],
                order=1,
                preserve_range=True,
            )
        pixel_auroc = compute_pixel_auroc(gt_masks_squeezed, resized_maps)
    else:
        pixel_auroc = compute_pixel_auroc(gt_masks_squeezed, anomaly_maps)

    metrics["pixel_auroc"] = pixel_auroc

    # Visualize
    visualize_results(
        category=category,
        test_dataset=test_dataset,
        anomaly_maps=anomaly_maps,
        image_scores=image_scores,
        labels=test_labels,
        save_dir=Path("experiments") / "visualizations",
    )

    return metrics


def main():
    config = load_config()
    all_metrics = {}

    # Print device info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        console.print(f"\n[bold green]GPU detected: {gpu_name} ({gpu_mem:.1f} GB)[/bold green]")
    else:
        console.print("\n[yellow]No GPU detected — running on CPU[/yellow]")

    # Set up MLflow
    mlflow.set_experiment("cv-copilot-mvtec-baseline")

    with mlflow.start_run(run_name="baseline"):
        # Log config
        mlflow.log_params({
            "backbone": config["feature_extractor"]["backbone"],
            "layers": str(config["feature_extractor"]["layers_to_extract"]),
            "coreset_ratio": config["patchcore"]["coreset_sampling_ratio"],
            "num_neighbors": config["patchcore"]["num_neighbors"],
            "distance_metric": config["patchcore"]["distance_metric"],
            "scoring_method": config["scoring"]["method"],
            "image_size": config["data"]["image_size"],
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        })

        for category in config["data"]["categories"]:
            metrics = run_single_category(config, category)
            all_metrics[category] = metrics

            # Log per-category metrics
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{category}_{metric_name}", value)

        # Compute and log average metrics
        avg_auroc = np.mean([m["auroc"] for m in all_metrics.values()])
        avg_pixel_auroc = np.mean([m["pixel_auroc"] for m in all_metrics.values()])
        mlflow.log_metric("avg_image_auroc", avg_auroc)
        mlflow.log_metric("avg_pixel_auroc", avg_pixel_auroc)

        # Log visualizations
        viz_dir = Path("experiments") / "visualizations"
        if viz_dir.exists():
            for img_path in viz_dir.glob("*.png"):
                mlflow.log_artifact(str(img_path))

    # Print results table
    table = Table(title="MVTec AD Baseline Results")
    table.add_column("Category", style="cyan")
    table.add_column("Image AUROC", style="green")
    table.add_column("Pixel AUROC", style="green")
    table.add_column("F1", style="yellow")
    table.add_column("Precision", style="white")
    table.add_column("Recall", style="white")

    for cat, m in all_metrics.items():
        table.add_row(
            cat,
            f"{m['auroc']:.4f}",
            f"{m['pixel_auroc']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
        )

    table.add_row(
        "[bold]AVERAGE[/bold]",
        f"[bold]{avg_auroc:.4f}[/bold]",
        f"[bold]{avg_pixel_auroc:.4f}[/bold]",
        "", "", "",
    )

    console.print(table)
    console.print(f"\n[green]Results logged to MLflow. Run 'uv run mlflow ui' to view.[/green]")


if __name__ == "__main__":
    main()
