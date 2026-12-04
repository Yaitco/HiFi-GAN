from pathlib import Path

import torch
from torch.utils.data import Dataset


class MelFiles(Dataset):
    """Inference inputs saved as individual [n_mels, frames] tensors."""

    def __init__(self, root):
        self.paths = sorted(Path(root).glob("*.pt"))
        if not self.paths:
            raise ValueError(f"No .pt mel tensors found in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        mel = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(mel, torch.Tensor) or mel.ndim != 2:
            raise ValueError(f"{path}: expected a [n_mels, frames] tensor")
        return {"real_mel": mel, "utterance_id": path.stem}
