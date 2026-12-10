"""Resynthesize the five HW3 recordings from GT mel and compare with the Inner run."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchaudio.functional import resample

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_inner import (
    BANDS,
    CUTOFF,
    frequency_bands,
    mean_spectrum,
    render_analysis,
)
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH, read_json

RECORDINGS = ("dla", "shostakovich", "theremin", "pupin", "bernstein")
QUALITY = [
    "original_utmos",
    "hifigan_utmos",
    "utmos_drop",
    "hifigan_stoi",
    "hifigan_pesq",
    "hifigan_lsd",
]


def load_recording(path, target_rate):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(data).mean(dim=1)
    if rate != target_rate:
        audio = resample(audio, rate, target_rate)
    if not torch.isfinite(audio).all():
        raise ValueError(f"{path}: non-finite samples")
    return audio, {
        "source_file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rate_hz": rate,
        "source_channels": data.shape[1],
        "source_frames": len(data),
        "duration_s": len(data) / rate,
        "prepared_rate_hz": target_rate,
        "prepared_channels": 1,
        "prepared_frames": audio.numel(),
    }


def compare(inner, external, columns):
    rows = []
    for dataset, frame in (("Inner", inner), ("External", external)):
        values = frame[columns]
        if not values.index.is_unique or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{dataset}: missing, duplicate or invalid measurements")
        for metric in columns:
            rows.append(
                (
                    dataset,
                    metric,
                    len(values),
                    values[metric].mean(),
                    values[metric].std(ddof=1),
                )
            )
    return pd.DataFrame(rows, columns=["dataset", "metric", "n", "mean", "std"])


@torch.inference_mode()
def analyze(source, run, out):
    paths = [source / f"{uid}.wav" for uid in RECORDINGS]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    info = read_json(run / "metrics.json")
    checkpoint = "saved/hifigan-v1-final/checkpoint-epoch200.pth"
    if (
        info["epoch"] != 200
        or cfg.inferencer.from_pretrained != checkpoint
        or info["checkpoint"] != checkpoint
    ):
        raise ValueError("Expected the baseline epoch-200 evaluation run")
    cfg.inferencer.from_pretrained = str(ROOT_PATH / checkpoint)
    sr = cfg.mel_spectrogram.sample_rate
    if sr != 22050 or cfg.mel_spectrogram.f_max != CUTOFF:
        raise ValueError("Unexpected mel configuration")
    inner = pd.read_csv(
        run / "per_utterance.csv",
        index_col="utterance_id",
        float_precision="round_trip",
    )
    inner_bands = pd.read_csv(
        run / "lsd_by_band.csv", index_col="utterance_id", float_precision="round_trip"
    )
    if len(inner) != info["utterances"] or set(inner.index) != set(inner_bands.index):
        raise ValueError("Incomplete Inner results")
    inner["utmos_drop"] = inner.original_utmos - inner.hifigan_utmos

    set_random_seed(cfg.inferencer.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.metrics.inference.utmos.metric.device = device
    metrics = instantiate(cfg.metrics)
    by_name = {m.name: m for m in metrics["inference"]}
    lsd = by_name["lsd"]
    freq = np.fft.rfftfreq(lsd.n_fft, 1 / sr)
    mel = instantiate(cfg.mel_spectrogram).eval()
    infer = Inferencer(
        model=instantiate(cfg.model).eval().to(device),
        config=cfg,
        device=device,
        dataloaders={},
        save_path=None,
        mel_transform=instantiate(cfg.mel_spectrogram).eval().to(device),
        metrics=metrics,
        batch_transforms=instantiate(cfg.transforms.batch_transforms),
    )
    infer.is_train = False
    manifest, quality_rows, band_rows, examples = {}, {}, {}, {}
    for i, path in enumerate(paths):
        uid = path.stem
        original, manifest[uid] = load_recording(path, sr)
        batch = {"utterance_id": [uid], "audio": original[None]}
        tracker = infer.evaluation_metrics
        tracker.reset()
        batch = infer.process_batch(i, batch, tracker, "external")
        generated = batch["fake_audio"].cpu().squeeze(0)
        pair = torch.stack((original, generated))
        if not torch.isfinite(pair).all() or any(tracker.skipped.values()):
            raise ValueError(f"{uid}: invalid waveform or missing scores")
        scores = {f"hifigan_{name}": tracker.avg(name) for name in by_name}
        scores["original_utmos"] = by_name["utmos"](fake_audio=batch["audio"])
        scores["utmos_drop"] = scores["original_utmos"] - scores["hifigan_utmos"]
        quality_rows[uid] = scores
        log_stft = torch.cat(
            [lsd._log_spectrogram(batch[key]) for key in ("audio", "fake_audio")]
        )
        diff_sq = (log_stft[0] - log_stft[1]).square()
        band_rows[uid] = {
            name: diff_sq[mask].mean(dim=0).sqrt().mean().item()
            for name, (_, _, mask) in zip(
                BANDS[:-1], frequency_bands(freq), strict=True
            )
        }
        band_rows[uid]["full"] = scores["hifigan_lsd"]
        np.testing.assert_allclose(
            diff_sq.mean(dim=0).sqrt().mean().item(),
            scores["hifigan_lsd"],
            atol=2e-5,
            rtol=0,
        )
        examples[uid] = (
            pair.numpy(),
            mel(pair).numpy(),
            log_stft.cpu().numpy(),
            mean_spectrum(pair, lsd),
        )
        folder = out / uid
        folder.mkdir(parents=True, exist_ok=True)
        for signal, filename in zip(
            pair, ("original.wav", "generated.wav"), strict=True
        ):
            sf.write(folder / filename, signal.numpy(), sr, subtype="FLOAT")
        print(f"{uid}: evaluated {len(original) / sr:.2f} s", flush=True)

    scores = pd.DataFrame.from_dict(quality_rows, orient="index")[QUALITY]
    bands = pd.DataFrame.from_dict(band_rows, orient="index")[BANDS]
    pd.DataFrame.from_dict(manifest, orient="index").to_csv(
        out / "source_audio.csv", index_label="utterance_id"
    )
    scores.to_csv(out / "per_utterance.csv", index_label="utterance_id")
    bands.to_csv(out / "lsd_by_band.csv", index_label="utterance_id")
    compare(inner, scores, QUALITY).to_csv(out / "quality_comparison.csv", index=False)
    compare(inner_bands, bands, BANDS).to_csv(out / "lsd_comparison.csv", index=False)
    render_analysis(
        examples, [x[3] for x in examples.values()], bands, sr, lsd, mel.clamp_min, out
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Completed Inner epoch-200 evaluation",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT_PATH / "outputs/analysis/external"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    analyze(args.source_dir, args.run_dir, args.output_dir)
