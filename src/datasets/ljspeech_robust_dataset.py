import torch
import soundfile as sf
import numpy as np
import torch.nn.functional as F

from src.datasets.ljspeech_dataset import LJSpeechDataset
from src.utils.io_utils import ROOT_PATH

class LJSpeechRobustDataset(LJSpeechDataset):
    def __init__(
        self,
        root,
        mel_dir,
        segment_size=None,
        hop_length=256,
        **kwargs,
    ):

        super().__init__(root, segment_size=None, **kwargs)

        self.mel_dir = ROOT_PATH / mel_dir
        self.segment_size = segment_size
        self.hop_length = hop_length

    def _aligned_crop_and_pad(self, audio, mel):
        L = len(audio)
        if self.segment_size is None or L == self.segment_size:
            return audio, mel
        
        num_frames = self.segment_size // self.hop_length + 1
        if L > self.segment_size:
            start = torch.randint(0, (L - self.segment_size) // self.hop_length + 1, (1,)).item()
            start_sample = start * self.hop_length

            audio = audio[start_sample : start_sample + self.segment_size]
            mel = mel[:, start : start + num_frames]

        else:
            audio = F.pad(audio, (0, self.segment_size - L))
            mel = F.pad(mel, (0, num_frames - mel.shape[-1]), value=-11.512925)

        return audio, mel

    def load_objects(self, audio_path, mel_path):
        audio, sample_rate = sf.read(audio_path, dtype=np.float32)
        assert len(audio.shape) == 1
        assert sample_rate == self.sample_rate
        mel = torch.load(mel_path)
        return torch.from_numpy(audio), mel

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        data_path = data_dict['path']
        mel_path = self.mel_dir / (data_dict['utterance_id'] + '.pt')

        audio, mel = self.load_objects(data_path, mel_path)
        audio, mel = self._aligned_crop_and_pad(audio, mel)

        instance_data = {**data_dict, "audio": audio, "mel": mel}

        instance_data = self.preprocess_data(instance_data)

        return instance_data

    def get_sample_weights(self):
        assert self.segment_size is not None

        calc_weight = lambda l : max(1, (l - self.segment_size) // self.hop_length + 1)
        weights = [calc_weight(d['length']) for d in self._index]
        return weights