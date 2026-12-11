import torch

from src.metrics.base_metric import BaseMetric, InvalidAudio


class UTMOSMetric(BaseMetric):
    requires_reference = False

    def __init__(
        self,
        sample_rate: int = 22050,
        device: str = "auto",
        name: str = "utmos",
    ):
        super().__init__(name=name)
        self.sample_rate = sample_rate

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Initializing the CPU predictor must not change the GAN sampler seed.
        with torch.random.fork_rng(devices=[]):
            self.predictor = torch.hub.load(
                "tarepan/SpeechMOS:ed25eacbfa42b99156c36ebec67a733b5dbb9b79",
                "utmos22_strong",
                trust_repo=True,
                skip_validation=True,  # The repository revision is pinned above.
                pretrained=True,
            )

        self.predictor.to(self.device, dtype=torch.float32)
        self.predictor.eval()
        self.predictor.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, fake_audio, **batch):
        # Wav2Vec2's convolutional frontend needs 400 samples at 16 kHz.
        if (
            fake_audio.size(-1) * 16000 + self.sample_rate - 1
        ) // self.sample_rate < 400:
            raise InvalidAudio("too short for the Wav2Vec2 frontend")
        fake_audio = fake_audio.to(
            device=self.device,
            dtype=torch.float32,
        )

        with torch.autocast(
            device_type=self.device.type,
            enabled=False,
        ):
            scores = self.predictor(fake_audio, sr=self.sample_rate)
        return scores.mean().item()
