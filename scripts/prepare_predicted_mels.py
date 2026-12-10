import sys
from pathlib import Path

import hydra
import torch

from hydra.utils import instantiate
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH


def collate_fn(items):
    return items

@torch.inference_mode()
def predict_batch(
    batch,
    acoustic_model,
    mel_transform,
    device,
):
    texts = []
    gt_mels = []

    for item in batch:
        audio = item["audio"].unsqueeze(0).to(device)
        text = item["text"]

        gt_mel = mel_transform(audio).squeeze(0)

        texts.append(text)
        gt_mels.append(gt_mel)

    predicted_mels = acoustic_model.teacher_force(
        texts,
        gt_mels,
    )

    for gt, pred in zip(
        gt_mels, predicted_mels, strict=True
    ):
        if gt.shape != pred.shape:
            raise RuntimeError(
                f"Mel shape mismatch: {gt.shape} != {pred.shape}"
            )

        if not torch.isfinite(pred).all():
            raise RuntimeError("Non-finite predicted mel")

    return predicted_mels

def prepare_split(
    dataset,
    acoustic_model,
    mel_transform,
    device,
    output_dir,
    batch_size=16,
    num_workers=0,
    overwrite=False,
    limit=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if limit is not None:
        dataset = Subset(
            dataset,
            range(min(limit, len(dataset))),
        )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    for batch in tqdm(dataloader):

        if not overwrite:
            batch = [
                item for item in batch
                if not (output_dir / f"{item['utterance_id']}.pt").exists()
            ]

        if not batch:
            continue

        predicted_mels = predict_batch(
            batch,
            acoustic_model,
            mel_transform,
            device,
        )

        for item, mel in zip(batch, predicted_mels):
            output_path = output_dir / (item["utterance_id"] + ".pt")

            temporary_path = output_path.with_suffix(".pt.tmp")

            torch.save(mel.cpu().float(), temporary_path)
            temporary_path.replace(output_path)

@hydra.main(
    version_base=None,
    config_path="../src/configs",
    config_name="prepare_predicted_mels",
)
def main(config):
    set_random_seed(config.seed)

    if config.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.device

    output_dir = ROOT_PATH / config.output_dir

    acoustic_model = instantiate(config.acoustic_model, device=device)

    mel_transform = instantiate(config.mel_spectrogram).to(device).eval()

    for split in config.splits:
        dataset = instantiate(config.datasets[split])

        prepare_split(
            dataset=dataset,
            acoustic_model=acoustic_model,
            mel_transform=mel_transform,
            device=device,
            output_dir=output_dir / split,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            overwrite=config.overwrite,
            limit=config.limit,
        )


if __name__ == "__main__":
    main()
