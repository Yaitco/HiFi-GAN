import torch
from torch.utils.data import Dataset

from src.utils.io_utils import ROOT_PATH


class CustomDirDataset(Dataset):
    def __init__(self, root: str):
        self.root = ROOT_PATH / root
        
        trans_dir = self.root / "transcriptions"
        assert trans_dir.is_dir()
        
        self.index = sorted(trans_dir.glob("*.txt"))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, ind: int) -> dict:
        path = self.index[ind]
        name = path.stem
        
        text = path.read_text(encoding="utf-8").strip()
        assert text
        
        return {"utterance_id": name, "text": text}
    