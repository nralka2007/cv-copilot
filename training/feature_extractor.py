"""Feature extraction from pretrained models."""
import torch
import torch.nn as nn
import timm


class FeatureExtractor(nn.Module):
    """Extract intermediate features from a pretrained backbone."""

    def __init__(self, backbone: str = "resnet18", layers: list = None):
        super().__init__()
        self.layers = layers or ["layer2"]

        # Load pretrained model
        self.model = timm.create_model(backbone, pretrained=True, features_only=True)
        self.model.eval()

        # Get layer name to index mapping
        # timm's features_only returns features at different stages
        # For ResNet: [layer0/stem, layer1, layer2, layer3, layer4]
        self.layer_map = {
            "layer1": 1,
            "layer2": 2,
            "layer3": 3,
            "layer4": 4,
        }

        # Auto-detect and use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        """Extract features at specified layers.

        Args:
            x: Input tensor [B, 3, H, W] (ImageNet-normalized)

        Returns:
            Dict mapping layer names to feature tensors [B, C, H', W']
        """
        x = x.to(self.device)
        features = self.model(x)
        result = {}
        for layer_name in self.layers:
            idx = self.layer_map[layer_name]
            # Move features back to CPU for sklearn compatibility
            result[layer_name] = features[idx].cpu()
        return result
