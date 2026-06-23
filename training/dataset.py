"""MVTec AD dataset loader."""
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class MVTecDataset(Dataset):
    """Load MVTec AD images for a single category."""

    def __init__(
        self,
        root: str,
        category: str,
        split: str = "train",
        image_size: int = 224,
        center_crop: int = 224,
    ):
        self.root = Path(root) / category
        self.split = split
        self.image_size = image_size

        # Build transforms
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(center_crop),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.gt_transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.CenterCrop(center_crop),
            transforms.ToTensor(),
        ])

        # Collect image paths
        self.image_paths = []
        self.labels = []       # 0 = good, 1 = defective
        self.defect_types = []
        self.gt_paths = []

        if split == "train":
            good_dir = self.root / "train" / "good"
            for img_path in sorted(good_dir.glob("*.png")):
                self.image_paths.append(img_path)
                self.labels.append(0)
                self.defect_types.append("good")
                self.gt_paths.append(None)
        else:
            test_dir = self.root / "test"
            gt_dir = self.root / "ground_truth"
            for defect_dir in sorted(test_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                defect_type = defect_dir.name
                is_defective = defect_type != "good"

                for img_path in sorted(defect_dir.glob("*.png")):
                    self.image_paths.append(img_path)
                    self.labels.append(1 if is_defective else 0)
                    self.defect_types.append(defect_type)

                    if is_defective:
                        gt_name = img_path.stem + "_mask.png"
                        gt_path = gt_dir / defect_type / gt_name
                        self.gt_paths.append(gt_path if gt_path.exists() else None)
                    else:
                        self.gt_paths.append(None)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = self.transform(image)
        label = self.labels[idx]

        # Load ground truth mask if available
        if self.gt_paths[idx] is not None:
            gt_mask = Image.open(self.gt_paths[idx]).convert("L")
            gt_mask = self.gt_transform(gt_mask)
            gt_mask = (gt_mask > 0.5).float()
        else:
            gt_mask = torch.zeros(1, self.image_size, self.image_size)

        return {
            "image": image,
            "label": label,
            "gt_mask": gt_mask,
            "defect_type": self.defect_types[idx],
            "image_path": str(self.image_paths[idx]),
        }
