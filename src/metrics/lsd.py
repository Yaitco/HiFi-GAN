import torch

from src.metrics.base_metric import BaseMetric, InvalidAudio


class LSDMetric(BaseMetric):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        eps: float = 1e-5,
        name: str = "lsd",
    ):
        super().__init__(name=name)

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.eps = eps

        self.window = torch.hann_window(win_length, dtype=torch.float32)

    def _log_spectrogram(self, audio):
        spectrum = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(audio.device),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        magnitude = spectrum.abs().clamp_min(self.eps)
        log_spectrum = 20 * torch.log10(magnitude)
        return log_spectrum

    @torch.no_grad()
    def __call__(self, audio, fake_audio, **batch):
        if audio.size(-1) <= self.n_fft // 2:
            raise InvalidAudio("too short for reflected STFT padding")
        audio = audio.to(device=fake_audio.device, dtype=torch.float32)
        fake_audio = fake_audio.float()
        
        with torch.autocast(
            device_type=fake_audio.device.type,
            enabled=False,
        ):
            real_log_spec = self._log_spectrogram(audio)
            fake_log_spec = self._log_spectrogram(fake_audio)

            diff: torch.Tensor = real_log_spec - fake_log_spec
            scores = diff.square().mean(dim=1).sqrt().mean(dim=-1)

        return scores.mean().item()
