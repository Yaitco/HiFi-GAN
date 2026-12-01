import soundfile as sf
import numpy as np
import torch

from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH, read_json, write_json


class BaseAudioDataset(BaseDataset):
    def __init__(
        self,
        index,
        sample_rate=22050,
        segment_size=8192,
        **kwargs,
    ):
        super().__init__(index=index, **kwargs)
        self.sample_rate = sample_rate
        self.segment_size = segment_size

    def load_object(self, path):
        data_object, sample_rate = sf.read(path, dtype=np.float32)
        assert len(data_object.shape) == 1
        assert sample_rate == self.sample_rate
        return torch.from_numpy(data_object)

    def get_sample_weights(self):
        assert self.segment_size is not None

        calc_weight = lambda l : max(1, l - self.segment_size + 1)
        weights = [calc_weight(d['length']) for d in self._index]
        return weights

    def _crop_and_pad(self, audio):
        L = len(audio)
        if self.segment_size is None or L == self.segment_size:
            return audio
        
        if L > self.segment_size:
            start = torch.randint(0, L - self.segment_size + 1, (1,)).item()
            audio = audio[start:start + self.segment_size]
        else:
            paded = torch.zeros(self.segment_size)
            paded[:L] = audio
            audio = paded

        return audio 

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        data_path = data_dict['path']
    
        data_object = self.load_object(data_path)
        data_object = self._crop_and_pad(data_object)
    
        instance_data = {"audio": data_object}
        instance_data.update(data_dict) 

        instance_data = self.preprocess_data(instance_data)
        
        instance_data = {**data_dict, "audio": data_object}

        return instance_data

    @staticmethod
    def _assert_index_is_valid(index):
        for entry in index:
            assert "path" in entry, (
                "Each dataset item should include field 'path'" " - path to audio file."
            )
            assert "length" in entry
            assert entry["length"] > 0
