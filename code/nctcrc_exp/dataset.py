"""Datasets for NCT-CRC manifests (CSV with columns: path,label[,label_name])."""
from __future__ import annotations

import random

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class CRCDataset(Dataset):
    """Returns already-processed tensors (pixel_values [, pixel_attention_mask]) + labels.

    Used for feature extraction, zero-shot (actually see CRCImageDataset), and fine-tuning.
    """

    def __init__(self, df, processor, augment: bool = False):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.processor = processor
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def _augment(img: Image.Image) -> Image.Image:
        # 轻量增广：镜像/翻转 + 90° 旋转，不做颜色抖动（H&E 染色颜色有语义）
        if random.random() < 0.5:
            img = ImageOps.mirror(img)
        if random.random() < 0.5:
            img = ImageOps.flip(img)
        k = random.randint(0, 3)
        if k:
            img = img.rotate(90 * k, expand=False)
        return img

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.augment:
            img = self._augment(img)
        inputs = self.processor(images=[img], return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in inputs.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class CRCImageDataset(Dataset):
    """Returns raw PIL images, for zero-shot where processor(text=..., images=...) is called per batch."""

    def __init__(self, df):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return img, self.labels[idx]


def pil_collate(batch):
    imgs, labels = zip(*batch)
    return list(imgs), torch.tensor(labels, dtype=torch.long)
