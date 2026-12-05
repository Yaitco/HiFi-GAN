import torch
from speechbrain.inference.TTS import Tacotron2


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

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        mel, mel_lengths, _ = self.model.encode_text(text)
        return mel[..., : mel_lengths.item()]
