import torch
from torch.nn.utils.rnn import pad_sequence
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

    @torch.inference_mode()
    def teacher_force(
        self,
        texts: list[str],
        gt_mels: list[torch.Tensor],
    ) -> list[torch.Tensor]:

        sequences, lengths = [], []

        for text in texts:
            sequence, length = self.model.text_to_seq(text)
            sequences.append(torch.as_tensor(sequence, dtype=torch.long))
            lengths.append(length)

        order = sorted(
            range(len(texts)),
            key=lambda i: lengths[i],
            reverse=True,
        )

        text_tensor = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=0,
        )[order].to(self.device)

        input_lengths = torch.tensor(
            lengths,
            dtype=torch.long,
        )[order].to(self.device)

        gt_mels = [gt_mels[i] for i in order]

        output_lengths = torch.tensor(
            [mel.shape[-1] for mel in gt_mels],
            dtype=torch.long,
            device=self.device,
        )

        mel_tensor = pad_sequence(
            [mel.transpose(0, 1) for mel in gt_mels],
            batch_first=True,
        ).transpose(1, 2).to(
            device=self.device,
            dtype=torch.float32,
        )

        tacotron = self.model.hparams.model

        inputs = (
            text_tensor,
            input_lengths,
            mel_tensor,
            max(lengths),
            output_lengths,
        )

        _, predicted_mel, _, alignments = tacotron(inputs)

        results = [None] * len(texts)

        for batch_idx, original_idx in enumerate(order):
            num_frames = gt_mels[batch_idx].shape[-1]

            results[original_idx] = predicted_mel[batch_idx, :, :num_frames].float().cpu().clone()

        return results
