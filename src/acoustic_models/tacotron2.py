import torch
from speechbrain.inference.TTS import Tacotron2


class TacotronDecodeLimitError(RuntimeError):
    """Raised when Tacotron2 reaches its maximum decoder length."""

class Tacotron2AcousticModel:
    def __init__(
        self,
        source: str,
        savedir: str,
        device: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": str(self.device)},
        )

        self.model.eval()
        self.model.requires_grad_(False)

        decoder = self.model.hparams.model.decoder

        self.max_decoder_steps = decoder.max_decoder_steps

        if not decoder.early_stopping:
            raise RuntimeError(
                "Tacotron2 must use early_stopping to detect truncation"
            )

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        mel, mel_lengths, _ = self.model.encode_text(text)
        mel_length = int(mel_lengths[0].item())

        if mel_length >= self.max_decoder_steps:
            raise TacotronDecodeLimitError(
                f"Tacotron2 reached max_decoder_steps="
                f"{self.max_decoder_steps} for text: {text[:100]!r}"
            )

        if mel_length <= 0:
            raise RuntimeError("Tacotron2 generated an empty mel")
        
        mel = mel[..., : mel_length]
        return mel.float()
