"""Export and verify the last three generators. Pass --publish to update the public Hub repo."""

import argparse
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import HfApi
from hydra.utils import instantiate
from omegaconf import OmegaConf

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_resources import REPO_ID
from src.utils.io_utils import ROOT_PATH
from synthesize import load_generator

RUNS = {
    "baseline": ("final", 200),
    "control": ("control", 50),
    "robust": ("robust", 50),
}
CARD = """---
language: en
datasets:
- keithito/lj_speech
tags:
- vocoder
- hifigan
---
# HiFi-GAN on LJSpeech

Three FP32 generator state dicts exported from the last training epochs.
Baseline trained for 200 epochs on LJSpeech ground-truth mels. Control continued
from baseline for 50 epochs using ground-truth mels. Robust continued from the
same baseline for 50 epochs using teacher-forced Tacotron2 mels. Each continuation
inherited the two AdamW optimizers and their learning-rate schedules.

Input: natural-log Slaney mel magnitude, shape (batch, 80, frames), 0–8000 Hz.
Training uses a 1024-sample Hann window and FFT, hop 256, centered STFT,
reflect padding and magnitude floor 1e-5. Output: mono waveform at 22050 Hz.

From the HW3 project root, run:

```bash
python scripts/download_resources.py --model robust
python synthesize.py 'text="Hello from HiFi-GAN."'
```

For another variant set `checkpoint_path=pretrained_models/baseline/generator.pth`
or `checkpoint_path=pretrained_models/control/generator.pth` in the synthesis command.
See `configs/{variant}.yaml` and `logs/{variant}.log` for the training records.
"""


def public_text(text):
    text = text.replace(str(ROOT_PATH) + "/", "")
    if re.search(
        r"/(?:home|Users|mnt)/|[\w.+-]+@[\w.-]+\.\w+|(?:hf_|gh[pousr]_)[A-Za-z0-9]{12,}|-----BEGIN .*PRIVATE KEY|\b(?:token|secret|password|api[_-]?key|authorization)\s*[:=]\s*\S+|https?://",
        text,
        re.I,
    ):
        raise ValueError(
            "Unexpected private path, URL or credential in publication text"
        )
    return text


@torch.inference_mode()
def export(out):
    probe = torch.randn(1, 80, 31, generator=torch.Generator().manual_seed(42))
    for variant, (suffix, epoch) in RUNS.items():
        run = ROOT_PATH / "saved" / f"hifigan-v1-{suffix}"
        source = run / f"checkpoint-epoch{epoch}.pth"
        ckpt = torch.load(source, mmap=True, map_location="cpu", weights_only=True)
        final = torch.load(
            run / "checkpoint-final.pth",
            mmap=True,
            map_location="cpu",
            weights_only=True,
        )
        cfg = OmegaConf.create(ckpt["config"])
        if (
            ckpt["epoch"] != epoch
            or final["epoch"] != epoch
            or ckpt["global_step"] != final["global_step"]
            or cfg.trainer.n_epochs != epoch
            or cfg.writer.run_name != run.name
        ):
            raise ValueError(f"{variant}: checkpoint metadata mismatch")
        if (
            variant != "baseline"
            and cfg.trainer.init_training_state_from
            != "saved/hifigan-v1-final/checkpoint-final.pth"
        ):
            raise ValueError("Unexpected continuation source")
        reference = instantiate(cfg.model).eval()
        reference.load_state_dict(ckpt["state_dict"], strict=True)
        state = reference.generator.state_dict()
        for key, value in state.items():
            if value.dtype != torch.float32 or not torch.equal(
                value, final["state_dict"]["generator." + key]
            ):
                raise ValueError(f"{variant}: unexpected dtype or final weight: {key}")
        target = out / variant / "generator.pth"
        target.parent.mkdir(parents=True)
        torch.save(state, target)
        cfg.checkpoint_path = str(target)
        replica = load_generator(cfg, "cpu")
        torch.testing.assert_close(
            reference.generator(probe), replica(probe), rtol=0, atol=0
        )
        config = OmegaConf.load(run / "config.yaml")
        config.writer.run_id = None
        log = public_text((run / "info.log").read_text())
        if list(map(int, re.findall(r"\bepoch\s*:\s*(\d+)\b", log))) != list(
            range(1, epoch + 1)
        ):
            raise ValueError(f"{variant}: incomplete epoch log")
        for folder, ext, content in [
            ("configs", "yaml", public_text(OmegaConf.to_yaml(config))),
            ("logs", "log", log),
        ]:
            (out / folder).mkdir(exist_ok=True)
            (out / folder / f"{variant}.{ext}").write_text(content)
        print(
            f"{variant}: {source.name}, epoch {epoch}, step {ckpt['global_step']}; exact waveform match",
            flush=True,
        )
    (out / "README.md").write_text(CARD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        export(folder)
        if args.publish:
            api = HfApi()
            if api.whoami()["name"].lower() != REPO_ID.split("/")[0].lower():
                raise RuntimeError("Run hf auth login with the model repository owner")
            api.create_repo(REPO_ID, private=False, exist_ok=True)
            print(
                api.upload_folder(
                    repo_id=REPO_ID,
                    folder_path=folder,
                    commit_message="Publish verified HW3 generators, configs and complete epoch logs",
                )
            )
