import logging
import math
import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    """
    Main script for inference. Instantiates the model, metrics, and
    dataloaders. Runs Inferencer to calculate metrics and (or)
    save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device, include_train=False)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    mel_transform = instantiate(config.mel_spectrogram).to(device)
    print(model)

    # get metrics
    metrics = instantiate(config.metrics)

    # save_path for model predictions
    save_path = ROOT_PATH / "data" / "saved" / config.inferencer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        mel_transform=mel_transform,
        metrics=metrics,
        skip_model_load=False,
    )

    if config.get("writer") is not None:
        inferencer.writer = instantiate(
            config.writer,
            logging.getLogger(__name__),
            OmegaConf.to_container(config, resolve=True),
        )
    try:
        logs = inferencer.run_inference()
    finally:
        if inferencer.writer is not None:
            inferencer.writer.close()

    for part in logs.keys():
        for key, value in logs[part].items():
            full_key = part + "_" + key
            display = "unavailable" if math.isnan(value) else value
            print(f"    {full_key:15s}: {display}")


if __name__ == "__main__":
    main()
