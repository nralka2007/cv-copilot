"""Evaluation metrics for anomaly detection."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Compute image-level anomaly detection metrics.

    Args:
        labels: Ground truth labels (0=normal, 1=anomaly) [N]
        scores: Anomaly scores [N]

    Returns:
        Dict of metrics
    """
    # Image-level AUROC
    auroc = roc_auc_score(labels, scores)

    # Find optimal threshold (Youden's J statistic)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds[best_idx]

    # Compute accuracy, precision, recall at best threshold
    predictions = (scores >= best_threshold).astype(int)
    accuracy = (predictions == labels).mean()
    tp = ((predictions == 1) & (labels == 1)).sum()
    fp = ((predictions == 1) & (labels == 0)).sum()
    fn = ((predictions == 0) & (labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "auroc": float(auroc),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "best_threshold": float(best_threshold),
    }


def compute_pixel_auroc(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Compute pixel-level AUROC.

    Args:
        gt_masks: Ground truth masks [N, H, W] (binary)
        anomaly_maps: Predicted anomaly maps [N, H, W] (continuous)

    Returns:
        Pixel-level AUROC score
    """
    # Only compute on images that have ground truth defects
    has_defect = gt_masks.max(axis=(1, 2)) > 0

    if has_defect.sum() == 0:
        return 0.0

    gt_flat = gt_masks[has_defect].flatten()
    pred_flat = anomaly_maps[has_defect].flatten()

    return float(roc_auc_score(gt_flat, pred_flat))
