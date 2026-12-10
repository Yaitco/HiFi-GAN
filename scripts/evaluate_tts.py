"""Score synthesized mono 22.05 kHz WAVs with UTMOS and save per-file and summary CSVs."""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.base_metric import InvalidAudio
from src.metrics.utmos import UTMOSMetric


def evaluate(directory, out):
    paths = sorted(directory.glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files in {directory}")
    metric = UTMOSMetric(sample_rate=22050)
    rows = []
    for path in paths:
        wave, rate = sf.read(path, dtype="float32")
        audio = torch.from_numpy(wave)
        if (
            rate != 22050
            or audio.ndim != 1
            or not audio.numel()
            or not torch.isfinite(audio).all()
            or not audio.any()
        ):
            raise ValueError(f"Expected non-empty, finite mono 22050 Hz speech: {path}")
        try:
            score = metric(fake_audio=audio[None])
            if not math.isfinite(score):
                raise InvalidAudio("non-finite UTMOS")
            rows.append((path.stem, score, ""))
        except InvalidAudio as exc:
            rows.append((path.stem, float("nan"), str(exc)))
    scores = pd.DataFrame(rows, columns=["utterance_id", "utmos", "error"])
    n = scores.utmos.count()
    summary = pd.DataFrame(
        [
            {
                "valid": n,
                "total": len(rows),
                "mean": scores.utmos.mean(),
                "std": scores.utmos.std(ddof=1),
            }
        ]
    )
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "utmos.csv", index=False)
    summary.to_csv(out / "utmos_summary.csv", index=False)
    print(scores.to_string(index=False))
    print(
        f"UTMOS {summary['mean'][0]:.4f} ± {summary['std'][0]:.4f} (sample SD, {n}/{len(rows)} scored)"
    )
    if n != len(rows):
        raise ValueError("Incomplete UTMOS evaluation; see utmos.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.audio_dir, args.output_dir)
