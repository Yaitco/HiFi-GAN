"""Download one public HW3 generator, optionally including all training records."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "YaItco/hifigan-ljspeech"
MODELS = ("baseline", "control", "robust")
RESOURCE_DIR = Path(__file__).resolve().parents[1] / "pretrained_models"


def download(model, directory, logs=False):
    files = [f"{model}/generator.pth"]
    if logs:
        files += [
            f"{folder}/{name}.{ext}"
            for name in MODELS
            for folder, ext in (("logs", "log"), ("configs", "yaml"))
        ]
    for filename in files:
        print(hf_hub_download(REPO_ID, filename, local_dir=directory, token=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="robust")
    parser.add_argument("--output-dir", type=Path, default=RESOURCE_DIR)
    parser.add_argument(
        "--logs",
        action="store_true",
        help="Also download all training logs and configs",
    )
    args = parser.parse_args()
    download(args.model, args.output_dir, args.logs)
