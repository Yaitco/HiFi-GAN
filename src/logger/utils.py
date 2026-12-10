import io

import matplotlib.pyplot as plt
import PIL
from torchvision.transforms import ToTensor

from src.utils.plotting import REPORT_STYLE

plt.switch_backend("agg")  # fix RuntimeError: main thread is not in main loop


@plt.style.context(REPORT_STYLE)
def plot_images(imgs, config):
    """
    Combine several images into one figure.

    Args:
        imgs (Tensor): array of images (B X C x H x W).
        config (DictConfig): hydra experiment config.
    Returns:
        image (Tensor): a single figure with imgs plotted side-to-side.
    """
    # name of each img in the array
    names = config.writer.names
    # figure size
    figsize = config.writer.figsize
    fig, axes = plt.subplots(1, len(names), figsize=figsize, squeeze=False)
    for i in range(len(names)):
        # channels must be in the last dim
        img = imgs[i].permute(1, 2, 0)
        axes[0, i].imshow(img)
        axes[0, i].set_title(names[i])
        axes[0, i].axis("off")
    # To create a tensor from matplotlib,
    # we need a buffer to save the figure
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    # convert buffer to Tensor
    image = ToTensor()(PIL.Image.open(buf))

    plt.close(fig)

    return image
