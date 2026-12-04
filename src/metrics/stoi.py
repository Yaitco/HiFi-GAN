import warnings

import torch

from torchmetrics.functional.audio.stoi import (
    short_time_objective_intelligibility,
)

from src.metrics.base_metric import BaseMetric, InvalidAudio


class STOIMetric(BaseMetric):
    def __init__(
        self,
        sample_rate: int = 22050,
        extended: bool = False,
        name: str = "stoi",
    ):
        super().__init__(name=name)
        self.sample_rate = sample_rate
        self.extended = extended

    @torch.no_grad()
    def __call__(self, audio, fake_audio, **batch):
        if fake_audio.size(-1) * 10000 <= 256 * self.sample_rate:
            raise InvalidAudio("too short for STOI frames")
        with torch.autocast("cpu", enabled=False), warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="Not enough STFT frames.*", category=RuntimeWarning
            )
            try:
                scores = short_time_objective_intelligibility(
                    preds=fake_audio.float().cpu(),
                    target=audio.float().cpu(),
                    fs=self.sample_rate,
                    extended=self.extended,
                )
            except RuntimeWarning as error:
                raise InvalidAudio(str(error)) from error
        return scores.float().mean().item()
