import hydra
import torch
from hydra.utils import instantiate
import soundfile as sf
from tqdm import tqdm

from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH
from src.utils.text_utils import split_sentences
from src.acoustic_models.tacotron2 import (
    TacotronDecodeLimitError,
)
from src.utils.text_utils import split_long_sentence
from nemo_text_processing.text_normalization.normalize import Normalizer

def load_generator(config, device):
    """Load a generator export or extract the generator from a training checkpoint."""
    checkpoint = torch.load(
        config.checkpoint_path, map_location="cpu", weights_only=True
    )
    state = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("generator.") for key in state):
        state = {
            key.removeprefix("generator."): value
            for key, value in state.items()
            if key.startswith("generator.")
        }

    generator = instantiate(config.model.generator)
    generator.load_state_dict(state, strict=True)
    generator.to(device)
    generator.eval()
    generator.requires_grad_(False)

    return generator

def load_text_normalizer(config):
    if not config.text_normalization.enabled:
        return None

    return Normalizer(
        input_case=config.text_normalization.input_case,
        lang=config.text_normalization.language,
        deterministic=config.text_normalization.deterministic,
        cache_dir=str(ROOT_PATH / config.text_normalization.cache_dir),
    )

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
def synthesize_chunk(text, acoustic_model, generator, device):
    mel = acoustic_model(text).to(device)
    audio = generator(mel)

    if not torch.isfinite(audio).all():
        raise RuntimeError("Non-finite generated audio")

    return audio.squeeze(0).cpu()


def synthesize_sentence(
    text,
    acoustic_model,
    generator,
    device,
    sample_rate=22050,
    pause_duration=0.12,
    depth=0,
):
    try:
        return synthesize_chunk(
            text,
            acoustic_model,
            generator,
            device,
        )

    except TacotronDecodeLimitError:
        if depth >= 10:
            raise RuntimeError(
                "Maximum text splitting depth exceeded"
            )

        left, right = split_long_sentence(text)

        left_audio = synthesize_sentence(
            left,
            acoustic_model,
            generator,
            device,
            sample_rate,
            pause_duration,
            depth + 1,
        )

        right_audio = synthesize_sentence(
            right,
            acoustic_model,
            generator,
            device,
            sample_rate,
            pause_duration,
            depth + 1,
        )

        silence = torch.zeros(
            1,
            round(sample_rate * pause_duration),
        )

        return torch.cat(
            [left_audio, silence, right_audio],
            dim=-1,
        )
    
@torch.inference_mode()
def synthesize(
    text,
    acoustic_model,
    generator,
    device,
    sample_rate=22050,
    sentence_pause_duration=0.2,
    split_pause_duration=0.12,
):
    sentences = split_sentences(text)

    if not sentences:
        raise ValueError("No sentences to synthesize")
    
    chunks = [synthesize_sentence(s, acoustic_model, generator, device, sample_rate, split_pause_duration) for s in sentences]
    silence = torch.zeros(1, round(sample_rate * sentence_pause_duration))
    
    audio_chunks = []

    for i, chunk in enumerate(chunks):
        audio_chunks.append(chunk)

        if i < len(chunks) - 1:
            audio_chunks.append(silence)

    audio = torch.cat(audio_chunks, dim=-1)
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
    text_normalizer = load_text_normalizer(config)

    utterances = get_utterances(config)

    enable_sentence_splitting = config.text_processing.get('split_sentences', False)
    split_pause_duration = config.text_processing.get('split_pause_duration', 0.12)
    sample_rate = config.sample_rate

    if enable_sentence_splitting:
        sentence_pause_duration = config.text_processing.get('sentence_pause_duration', 0.2)
        kwargs = {
            "sample_rate": sample_rate, 
            "sentence_pause_duration": sentence_pause_duration,
            "split_pause_duration": split_pause_duration,
        }
        synthesize_func = synthesize
    else:
        kwargs = {
            "sample_rate": sample_rate, 
            "pause_duration": split_pause_duration,
        }
        synthesize_func = synthesize_sentence


    for item in tqdm(utterances):
        text = item["text"]

        if text_normalizer is not None:
            text = text_normalizer.normalize(text).strip()


        
        audio = synthesize_func(
            text=text,
            acoustic_model=acoustic_model,
            generator=generator,
            device=device,
            **kwargs,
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