"""Shared Matplotlib style and export settings for report figures."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

REPORT_STYLE = Path(__file__).with_name("report.mplstyle")
MODEL_STYLES = dict(
    zip(
        ("Ground Truth", "HiFi-GAN", "Control", "Robustness"),
        mpl.rc_params_from_file(REPORT_STYLE, use_default_template=False)[
            "axes.prop_cycle"
        ],
        strict=True,
    )
)
COMPACT_SIZE = (3.4, 2.4)
COMPARISON_SIZE = (7.0, 5.5)


def save_figure(fig, stem):
    """Keep the physical page size and export the same layout in both formats."""
    for extension in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(extension))
    plt.close(fig)
