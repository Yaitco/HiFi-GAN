import torch
from torch import nn
import torchaudio

class MelSpectrogram(nn.Module):
    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        win_length: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        power: float = 1,
        normalized: bool = False,
        norm: str = "slaney",
        mel_scale: str = "slaney",
        center: bool = True,
        pad_mode: str = "reflect",
        clamp_min: float = 1e-5,
    ):
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=power,
            normalized=normalized,
            norm=norm,
            mel_scale=mel_scale,
            center=center,
            pad_mode=pad_mode,
        )
        self.clamp_min = clamp_min

    def forward(self, audio):
        mel = self.mel_transform(audio)
        mel = torch.clamp_min(mel, self.clamp_min)
        log_mel = torch.log(mel)
        return log_mel
