import logging
import math
import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
import soundfile as sf
from tqdm import tqdm

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH
from src.utils.text_utils import split_sentences


def load_generator(config, device):
    model = instantiate(config.model).to(device)
    path = config.checkpoint_path

    checkpoint = torch.load(path, map_location='cpu')
    state_dict = checkpoint.get("state_dict", checkpoint)

    model.load_state_dict(state_dict, strict=True)

    generator = model.generator.to(device)
    generator.eval()
    generator.requires_grad_(False)

    return generator

def get_utterances(config):
    if config.get('text') is not None:
        return [
            {
            "utterance_id": config.utterance_id,
            "text": config.text,
            }
        ]
    return instantiate(config.datasets)


@torch.inference_mode()
def synthesize_sentence(text, acoustic_model, generator, device):
    mel = acoustic_model(text)
    mel = mel.to(device)

    audio = generator(mel)

    return audio.squeeze(0).cpu()

@torch.inference_mode()
def synthesize(
    text,
    acoustic_model,
    generator,
    device,
    sample_rate=22050,
    pause_duration=0.2,
):
    sentences = split_sentences(text)
    chunks = [synthesize_sentence(s, acoustic_model, generator, device) for s in sentences]
    
    silence = torch.zeros(1, round(sample_rate * pause_duration))
    for i in range(len(chunks)):
        chunks[i] = torch.cat([chunks[i], silence], dim=-1)

    audio = torch.cat(chunks, dim=-1)
    return audio


@hydra.main(
    version_base=None,
    config_path="src/configs",
    config_name="synthesize",
)
def main(config):
    set_random_seed(config.seed)

    if config.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.device

    output_dir = ROOT_PATH / config.output_dir
    output_dir.mkdir(exist_ok=True, parents=True)

    acoustic_model = instantiate(config.acoustic_model, device=device)
    generator = load_generator(config, device)

    utterances = get_utterances(config)

    split_sentences = config.text_processing.get('split_sentences', False)
    if split_sentences:
        pause_duration = config.text_processing.get('pause_duration', 0.2)
        sample_rate = config.sample_rate
        synthesize_func = lambda text, acoustic_model, generator, device : \
            synthesize(
                text, 
                acoustic_model, 
                generator, 
                device, 
                sample_rate=sample_rate, 
                pause_duration=pause_duration
            )
    else:
        synthesize_func = synthesize_sentence


    for item in tqdm(utterances):
        
        audio = synthesize_func(
            text=item["text"],
            acoustic_model=acoustic_model,
            generator=generator,
            device=device,
        )

        output_path = output_dir / (
            item["utterance_id"] + ".wav"
        )

        sf.write(
            str(output_path),
            audio.cpu().squeeze().numpy(),
            config.sample_rate,
        )


if __name__ == "__main__":
    main()