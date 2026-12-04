import torch
from torchaudio.transforms import Resample
from torchmetrics.functional.audio.pesq import (
    perceptual_evaluation_speech_quality,
)

from src.metrics.base_metric import BaseMetric, InvalidAudio


class PESQMetric(BaseMetric):
    def __init__(
        self,
        sample_rate: int = 22050,
        name: str = "pesq",
    ):
        super().__init__(name=name)
        self.sample_rate = sample_rate

        self.target_sample_rate = 16000
        self.resampler = Resample(
            orig_freq=sample_rate,
            new_freq=self.target_sample_rate,
            dtype=torch.float32,
        )

    @torch.no_grad()
    def __call__(self, audio, fake_audio, **batch):
        from pesq import BufferTooShortError, NoUtterancesError

        if audio.shape != fake_audio.shape:
            raise InvalidAudio("PESQ requires aligned signals")
        if audio.size(-1) == 0:
            raise InvalidAudio("PESQ requires at least 0.25 seconds")
        
        with torch.autocast("cpu", enabled=False):
            audio = self.resampler(audio.float().cpu())
            fake_audio = self.resampler(fake_audio.float().cpu())
        
            if audio.size(-1) < self.target_sample_rate // 4:
                raise InvalidAudio("PESQ requires at least 0.25 seconds")
        
            scores = []
            for pred, target in zip(fake_audio, audio, strict=True):
                if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
                    raise InvalidAudio("PESQ requires finite audio")
                if not pred.any() or not target.any():
                    raise InvalidAudio("PESQ cannot level-align silence")
                try:
                    scores.append(
                        perceptual_evaluation_speech_quality(
                            preds=pred,
                            target=target,
                            fs=self.target_sample_rate,
                            mode="wb",
                        )
                    )
                except (BufferTooShortError, NoUtterancesError) as error:
                    raise InvalidAudio(str(error)) from error
        return torch.stack(scores).float().mean().item()
