"""PatchCore-lite anomaly detection model."""
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter


class PatchCoreLite:
    """Simplified PatchCore for anomaly detection.

    1. Extract patch-level features from pretrained backbone
    2. Build memory bank from normal training features
    3. Score test images by nearest-neighbor distance to memory bank
    """

    def __init__(
        self,
        num_neighbors: int = 9,
        coreset_sampling_ratio: float = 0.1,
        distance_metric: str = "euclidean",
        scoring_method: str = "max",
        top_k: int = 5,
        gaussian_blur_sigma: float = 4.0,
    ):
        self.num_neighbors = num_neighbors
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.distance_metric = distance_metric
        self.scoring_method = scoring_method
        self.top_k = top_k
        self.gaussian_blur_sigma = gaussian_blur_sigma

        self.memory_bank = None
        self.nn_model = None
        self.feature_dim = None
        self.spatial_dims = None

    def fit(self, features_list: list):
        """Build memory bank from normal training features.

        Args:
            features_list: List of feature tensors [B, C, H, W]
        """
        # Reshape all features to [N_patches, C]
        all_patches = []
        for feat in features_list:
            # feat shape: [B, C, H, W]
            B, C, H, W = feat.shape
            self.feature_dim = C
            self.spatial_dims = (H, W)

            # Reshape to [B*H*W, C]
            patches = feat.permute(0, 2, 3, 1).reshape(-1, C)
            all_patches.append(patches.numpy())

        all_patches = np.concatenate(all_patches, axis=0)
        print(f"    Total patches before sampling: {len(all_patches)}")

        # Coreset subsampling (random for simplicity)
        n_samples = max(1, int(len(all_patches) * self.coreset_sampling_ratio))
        indices = np.random.choice(len(all_patches), n_samples, replace=False)
        self.memory_bank = all_patches[indices]
        print(f"    Memory bank size after sampling: {len(self.memory_bank)}")

        # Build nearest neighbor index
        metric = "euclidean" if self.distance_metric == "euclidean" else "cosine"
        self.nn_model = NearestNeighbors(
            n_neighbors=self.num_neighbors,
            metric=metric,
            algorithm="ball_tree" if metric == "euclidean" else "brute",
        )
        self.nn_model.fit(self.memory_bank)
        print(f"    NN model fitted.")

    def predict(self, features: torch.Tensor) -> dict:
        """Score a batch of test images.

        Args:
            features: Feature tensor [B, C, H, W]

        Returns:
            Dict with 'image_scores' [B] and 'anomaly_maps' [B, H, W]
        """
        B, C, H, W = features.shape
        patches = features.permute(0, 2, 3, 1).reshape(-1, C).numpy()

        # Query nearest neighbors
        distances, _ = self.nn_model.kneighbors(patches)

        # Average distance across k neighbors
        patch_scores = distances.mean(axis=1)

        # Reshape to spatial maps [B, H, W]
        anomaly_maps = patch_scores.reshape(B, H, W)

        # Compute image-level scores
        image_scores = np.zeros(B)
        for i in range(B):
            if self.scoring_method == "max":
                image_scores[i] = anomaly_maps[i].max()
            elif self.scoring_method == "mean":
                image_scores[i] = anomaly_maps[i].mean()
            elif self.scoring_method == "top_k":
                flat = anomaly_maps[i].flatten()
                top_k_vals = np.partition(flat, -self.top_k)[-self.top_k:]
                image_scores[i] = top_k_vals.mean()

        # Apply Gaussian blur to anomaly maps for visualization
        smoothed_maps = np.zeros_like(anomaly_maps)
        for i in range(B):
            smoothed_maps[i] = gaussian_filter(
                anomaly_maps[i], sigma=self.gaussian_blur_sigma
            )

        return {
            "image_scores": image_scores,
            "anomaly_maps": smoothed_maps,
        }
