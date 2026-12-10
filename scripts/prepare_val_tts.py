import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import torch
from hydra.utils import instantiate
from tqdm.auto import tqdm

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH, write_json
from synthesize import load_text_normalizer


@hydra.main(version_base=None, config_path="../src/configs", config_name="prepare_val_tts")
@torch.inference_mode()
def main(config):
    set_random_seed(config.seed)
    output_dir = ROOT_PATH / config.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Cache already exists: {output_dir}")
    if config.text_processing.split_sentences:
        raise ValueError("This cache stores one autoregressive mel per utterance")

    dataset = instantiate(config.datasets.val)
    acoustic_model = instantiate(config.acoustic_model, device=config.device)
    normalizer = load_text_normalizer(config)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        cache_dir = Path(temp_dir) / "mels"
        cache_dir.mkdir()
        records = []
        for item in tqdm(dataset, total=len(dataset), desc="Preparing val_tts"):
            utterance_id = item["utterance_id"]
            text = item["text"]
            model_text = normalizer.normalize(text).strip() if normalizer else text
            mel = acoustic_model(model_text).squeeze(0).float().cpu()
            if mel.ndim != 2 or mel.shape[0] != config.mel_spectrogram.n_mels:
                raise ValueError(f"{utterance_id}: unexpected mel shape {mel.shape}")
            if mel.size(1) == 0 or not torch.isfinite(mel).all():
                raise ValueError(f"{utterance_id}: empty or non-finite mel")

            torch.save(mel.contiguous(), cache_dir / f"{utterance_id}.pt")
            records.append(
                {
                    "utterance_id": utterance_id,
                    "text": text,
                    "model_text": model_text,
                    "frames": mel.size(1),
                }
            )
        write_json(records, cache_dir / "manifest.json")
        cache_dir.rename(output_dir)


if __name__ == "__main__":
    main()
