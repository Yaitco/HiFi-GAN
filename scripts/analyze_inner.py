"""Build the HiFi-GAN inner-analysis figures from a completed LJSpeech test run."""

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, MultipleLocator

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io_utils import ROOT_PATH, read_json
from src.utils.plotting import (
    COMPACT_SIZE,
    COMPARISON_SIZE,
    MODEL_STYLES,
    REPORT_STYLE,
    save_figure,
)

BANDS = ["0_4000", "4000_8000", "8000_11025", "full"]
LABELS = ["0–4", "4–8", "8–11.025", "Full"]
SIGNALS = ("Ground Truth", "HiFi-GAN")
CUTOFF = 8000


def spectrum_db(means, floor):
    # The input is already averaged in linear magnitude units.
    return 20 * np.log10(np.maximum(means, floor))


def spectrum_plot(means, freq, stem, floor, ylim):
    fig, ax = plt.subplots()
    cutoff = CUTOFF / 1000
    ax.axvspan(
        cutoff, freq[-1] / 1000, color=plt.rcParams["grid.color"], alpha=0.45, lw=0
    )
    ax.axvline(cutoff, color=plt.rcParams["axes.edgecolor"], ls=":", lw=0.8)
    for curve, signal in zip(spectrum_db(means, floor), SIGNALS):
        ax.plot(freq / 1000, curve, label=signal, **MODEL_STYLES[signal])
    ax.set(
        xlim=(0, freq[-1] / 1000),
        ylim=ylim,
        xlabel="Frequency (kHz)",
        ylabel="Mean STFT magnitude (dB)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.44, 1), ncols=2)
    save_figure(fig, stem)


def draw_spectrogram(ax, values, time_edges, vertical_edges, norm, cmap=None):
    ax.grid(False)
    return ax.pcolormesh(
        time_edges,
        vertical_edges,
        values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        rasterized=True,
    )


def mark_cutoff(ax):
    ax.axhline(CUTOFF / 1000, color="white", lw=0.65, alpha=0.75, ls="--")


def example_figures(folder, audio, log_mel, log_stft, sr, hop, freq, norms, peak):
    duration = audio.shape[1] / sr
    time = np.arange(audio.shape[1]) / sr
    centers = np.arange(log_stft.shape[-1]) * hop / sr
    time_edges = np.r_[0, (centers[:-1] + centers[1:]) / 2, duration]
    freq_edges = np.r_[0, (freq[:-1] + freq[1:]) / 2, freq[-1]] / 1000
    mel_edges = np.arange(log_mel.shape[1] + 1) - 0.5

    fig, axes = plt.subplots(
        3,
        2,
        figsize=COMPARISON_SIZE,
        sharex=True,
        sharey="row",
        height_ratios=(0.7, 1, 1),
    )
    for c, signal in enumerate(SIGNALS):
        wave_ax, mel_ax, stft_ax = axes[:, c]
        wave_ax.plot(
            time, audio[c], color=MODEL_STYLES[signal]["color"], ls="-", lw=0.7
        )
        wave_ax.set(title=signal, ylim=(-peak, peak), xlim=(0, duration))
        mel_image = draw_spectrogram(
            mel_ax, log_mel[c], time_edges, mel_edges, norms[0]
        )
        stft_image = draw_spectrogram(
            stft_ax, log_stft[c], time_edges, freq_edges, norms[1]
        )
        mark_cutoff(stft_ax)
    axes[0, 0].set_ylabel("Amplitude")
    axes[1, 0].set_ylabel("Mel bin")
    axes[2, 0].set_ylabel("Frequency (kHz)")
    axes[2, 0].yaxis.set_major_locator(MultipleLocator(2))
    axes[2, 0].xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    fig.supxlabel("Time (s)")
    for row, image, label in (
        (1, mel_image, "Log-mel magnitude"),
        (2, stft_image, "Magnitude (dB)"),
    ):
        fig.colorbar(image, ax=axes[row, :], label=label, pad=0.025, aspect=22)
    save_figure(fig, folder / "comparison")

    fig, ax = plt.subplots()
    image = draw_spectrogram(
        ax,
        np.abs(log_stft[0] - log_stft[1]),
        time_edges,
        freq_edges,
        norms[2],
        "cividis",
    )
    mark_cutoff(ax)
    ax.set(xlabel="Time (s)", ylabel="Frequency (kHz)", xlim=(0, duration))
    fig.colorbar(image, ax=ax, label="Absolute difference (dB)", pad=0.025)
    save_figure(fig, folder / "spectral_difference")


def plot_bands(bands, out):
    means = bands[BANDS].mean()
    stds = bands[BANDS].std(ddof=1)
    fig, ax = plt.subplots(figsize=COMPACT_SIZE)
    ax.bar(
        LABELS,
        means,
        yerr=stds,
        width=0.63,
        linewidth=0,
        color=MODEL_STYLES["HiFi-GAN"]["color"],
        error_kw={
            "elinewidth": 0.8,
            "capthick": 0.8,
            "ecolor": plt.rcParams["text.color"],
        },
    )
    ax.set(xlabel="Frequency band (kHz)", ylabel="LSD (dB, mean ± SD)", ylim=(0, None))
    save_figure(fig, out / "lsd_frequency_bands")


def frequency_bands(freq):
    nyquist = freq[-1]
    for lo, hi in [(0, 4000), (4000, CUTOFF), (CUTOFF, nyquist)]:
        yield lo, hi, (freq >= lo) & ((freq < hi) if hi < nyquist else (freq <= hi))


def mean_spectrum(audio, lsd):
    magnitude = torch.stft(
        audio,
        n_fft=lsd.n_fft,
        hop_length=lsd.hop_length,
        win_length=lsd.win_length,
        window=lsd.window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).abs()
    return magnitude.mean(dim=-1, dtype=torch.float64).numpy()


@plt.style.context(REPORT_STYLE)
def render_analysis(examples, spectra, bands, sr, lsd, mel_floor, out):
    """Render the same comparisons and spectrum summaries for either dataset."""
    freq = np.fft.rfftfreq(lsd.n_fft, 1 / sr)
    spectra = np.stack(spectra)
    test_means = spectra.mean(axis=0)
    out.mkdir(parents=True, exist_ok=True)
    # Use the same dB axis for individual utterances and the aggregate spectrum.
    curves = spectrum_db(
        np.stack([test_means, *(x[3] for x in examples.values())]), lsd.eps
    )
    ylim = (10 * np.floor(curves.min() / 10), 10 * np.ceil(curves.max() / 10))
    peak = max(np.abs(x[0]).max() for x in examples.values()) * 1.05
    spectrum_plot(test_means, freq, out / "test_average_spectrum", lsd.eps, ylim)
    plot_bands(bands, out)
    norms = (
        Normalize(
            np.log(mel_floor),
            max(x[1].max() for x in examples.values()),
        ),
        Normalize(20 * np.log10(lsd.eps), max(x[2].max() for x in examples.values())),
        Normalize(0, max(np.abs(x[2][0] - x[2][1]).max() for x in examples.values())),
    )
    for role, example in examples.items():
        folder = out / role
        folder.mkdir(exist_ok=True)
        audio, log_mel, log_stft, means = example
        example_figures(
            folder, audio, log_mel, log_stft, sr, lsd.hop_length, freq, norms, peak
        )
        spectrum_plot(means, freq, folder / "average_spectrum", lsd.eps, ylim)

    # Positive differences indicate larger reconstructed linear magnitudes in that band.
    band_summary = []
    for lo, hi, mask in frequency_bands(freq):
        band_means = spectra[:, :, mask].mean(axis=-1)
        gt, generated = band_means.mean(axis=0)
        delta = 20 * np.log10(generated / gt)
        band_summary.append(
            {
                "low_hz": lo,
                "high_hz": hi,
                "mean_magnitude_ratio_db": delta,
                "utterances_above_gt": np.count_nonzero(
                    band_means[:, 1] > band_means[:, 0]
                ),
                "utterances": len(spectra),
            }
        )
    pd.DataFrame(band_summary).to_csv(out / "test_spectrum_bands.csv", index=False)


@torch.inference_mode()
def analyze(run, out):
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    info = read_json(run / "metrics.json")
    if info["epoch"] != 200 or cfg.inferencer.from_pretrained != info["checkpoint"]:
        raise ValueError("Expected the LJSpeech test run from the epoch-200 checkpoint")
    mel = instantiate(cfg.mel_spectrogram).eval()
    lsd = instantiate(cfg.metrics.inference.lsd.metric)
    dataset = instantiate(cfg.datasets.test)
    sr = dataset.sample_rate
    if sr != 22050 or cfg.mel_spectrogram.f_max != CUTOFF:
        raise ValueError("Unexpected sample rate or mel upper frequency")

    metrics = pd.read_csv(
        run / "per_utterance.csv",
        index_col="utterance_id",
        float_precision="round_trip",
    )
    bands = pd.read_csv(
        run / "lsd_by_band.csv", index_col="utterance_id", float_precision="round_trip"
    )
    generated_dir = run / "audio" / "test"
    ids = {p.stem for p in generated_dir.glob("*.wav")}
    if (
        not metrics.index.is_unique
        or not bands.index.is_unique
        or set(metrics.index) != ids
        or set(bands.index) != ids
        or len(ids) != len(dataset)
        or len(ids) != info["utterances"]
    ):
        raise ValueError("Mismatched or duplicate test IDs in metrics, bands or WAVs")
    all_scores = metrics.join(bands[BANDS], validate="one_to_one")
    if not np.isfinite(all_scores.to_numpy()).all():
        raise ValueError("Non-finite test metrics")
    np.testing.assert_allclose(
        all_scores.hifigan_lsd, all_scores["full"], rtol=0, atol=2e-5
    )
    scores = all_scores.hifigan_lsd.sort_index().sort_values(kind="stable")
    # For even n, both central observations are equally valid; select the lower one.
    selected = {
        "best": scores.index[0],
        "median": scores.index[(len(scores) - 1) // 2],
        "worst": scores.index[-1],
    }

    spectra = []
    examples = {}
    sources = {}
    roles = {uid: role for role, uid in selected.items()}
    seen = set()
    for item in dataset:
        uid = item["utterance_id"]
        path = Path(item["path"])
        if uid not in ids or uid in seen or path.stem != uid:
            raise ValueError(f"{uid}: mismatch between test index and audio paths")
        seen.add(uid)
        original = item["audio"]
        generated, rate = sf.read(generated_dir / f"{uid}.wav", dtype="float32")
        if (
            rate != sr
            or generated.shape != original.shape
            or len(original) != item["length"]
        ):
            raise ValueError(f"{uid}: mismatch in sample rate, channels or length")
        audio = torch.stack((original, torch.from_numpy(generated)))
        if not torch.isfinite(audio).all():
            raise ValueError(f"{uid}: non-finite audio")
        means = mean_spectrum(audio, lsd)
        spectra.append(means)
        if uid in roles:
            sources[uid] = path
            examples[roles[uid]] = (
                audio.numpy(),
                mel(audio).numpy(),
                lsd._log_spectrogram(audio).numpy(),
                means,
            )

    render_analysis(
        examples, spectra, bands, sr, lsd, cfg.mel_spectrogram.clamp_min, out
    )
    rows = []
    for role, uid in selected.items():
        folder = out / role
        path = sources[uid]
        audio = examples[role][0]
        shutil.copyfile(path, folder / "original.wav")
        shutil.copyfile(generated_dir / f"{uid}.wav", folder / "generated.wav")
        columns = [
            "original_utmos",
            "hifigan_utmos",
            "hifigan_stoi",
            "hifigan_pesq",
            "hifigan_lsd",
            *BANDS[:-1],
        ]
        rows.append(
            {
                "selection": role,
                "utterance_id": uid,
                "duration_s": audio.shape[1] / sr,
                **all_scores.loc[uid, columns].to_dict(),
            }
        )
    pd.DataFrame(rows).to_csv(out / "selected_examples.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT_PATH / "outputs/analysis/inner"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    analyze(args.run_dir, args.output_dir)
