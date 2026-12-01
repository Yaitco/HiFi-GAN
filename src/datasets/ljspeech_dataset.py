import csv
import random

import soundfile as sf
from tqdm.auto import tqdm

from src.datasets.base_audio_dataset import BaseAudioDataset
from src.utils.io_utils import ROOT_PATH, read_json, write_json


class LJSpeechDataset(BaseAudioDataset):
    def __init__(
        self,
        root,
        split="train",
        val_size=100,
        test_size=300,
        seed=42,
        **kwargs,
    ):
        assert split in ("train", "val", "test")

        self.root = (ROOT_PATH / root).resolve()
        self.split = split
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

        index = self._get_index()
        index = self._split_index(index)

        super().__init__(index, **kwargs)
    

    def _create_index(self):
        index = []
        metadata_path = self.root / "metadata.csv"

        with open(metadata_path, "r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file, delimiter="|", quoting=csv.QUOTE_NONE)
            
            for row in tqdm(reader, desc="Building LJSpeech index"):
                path = self.root / 'wavs' / f'{row[0]}.wav'
                length = sf.info(path).frames

                entry = {
                    "utterance_id": row[0],
                    "path": str(path),
                    "text": row[2],
                    "length": length,
                }

                index.append(entry)

        write_json(index, str(self.root / "index.json"))
        return index


    def _get_index(self):
        index_path = self.root / "index.json"

        if index_path.exists():
            index = read_json(str(index_path))
        else:
            index = self._create_index()
        return index
    
    def _split_index(self, index):
        assert self.val_size >= 0
        assert self.test_size >= 0
        assert self.val_size + self.test_size < len(index)

        index = sorted(index, key=lambda d : d['utterance_id'])

        rng = random.Random(self.seed)
        rng.shuffle(index)

        if self.split == "val":
            index = index[:self.val_size]
        elif self.split == "test":
            index = index[self.val_size:self.val_size + self.test_size]
        else:
            index = index[self.val_size + self.test_size:]

        return index