from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.utils.io_utils import read_json


class MelFiles(Dataset):
    """Inference inputs saved as individual [n_mels, frames] tensors."""

    def __init__(self, root, manifest=None):
        root = Path(root)
        self.paths = sorted(root.glob("*.pt"))
        if not self.paths:
            raise ValueError(f"No .pt mel tensors found in {root}")
        self.texts = None
        if manifest is not None:
            self.texts = {
                row["utterance_id"]: row["model_text"] for row in read_json(root / manifest)
            }

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        mel = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(mel, torch.Tensor) or mel.ndim != 2:
            raise ValueError(f"{path}: expected a [n_mels, frames] tensor")
        item = {"real_mel": mel, "utterance_id": path.stem}
        if self.texts is not None:
            item["text"] = self.texts[path.stem]
        return item
