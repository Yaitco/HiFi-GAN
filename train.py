import warnings
from itertools import chain
from math import prod

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    generator_config = config.model.generator
    mel_config = config.mel_spectrogram
    if prod(generator_config.upsample_rates) != mel_config.hop_length:
        raise ValueError("Generator upsampling factor must equal mel hop_length")
    if generator_config.n_mels != mel_config.n_mels:
        raise ValueError("Generator n_mels must equal MelSpectrogram n_mels")

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    mel_transform = instantiate(config.mel_spectrogram).to(device)

    # get function handles of loss and metrics
    loss_function = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)

    # build optimizer, learning rate scheduler
    trainable_params_g = [p for p in model.generator.parameters() if p.requires_grad]
    trainable_params_d = [
        p
        for p in chain(model.mpd.parameters(), model.msd.parameters())
        if p.requires_grad
    ]
    generator_ids = {id(p) for p in trainable_params_g}
    discriminator_ids = {id(p) for p in trainable_params_d}
    model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if (
        generator_ids & discriminator_ids
        or generator_ids | discriminator_ids != model_ids
        or len(discriminator_ids) != len(trainable_params_d)
    ):
        raise ValueError(
            "Optimizer parameter groups must be disjoint and cover HiFiGAN"
        )

    optimizer_g = instantiate(config.optimizer.generator, params=trainable_params_g)
    optimizer_d = instantiate(config.optimizer.discriminator, params=trainable_params_d)

    lr_scheduler_g = instantiate(
        OmegaConf.select(config, "lr_scheduler.generator"), optimizer=optimizer_g
    )
    lr_scheduler_d = instantiate(
        OmegaConf.select(config, "lr_scheduler.discriminator"), optimizer=optimizer_d
    )

    # epoch_len = number of iterations for iteration-based training
    # epoch_len = None or len(dataloader) for epoch-based training
    epoch_len = config.trainer.get("epoch_len")

    logger = setup_saving_and_logging(config)
    logger.info(model)
    trainer = Trainer(
        model=model,
        criterion=loss_function,
        mel_transform=mel_transform,
        metrics=metrics,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        lr_scheduler_g=lr_scheduler_g,
        lr_scheduler_d=lr_scheduler_d,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=None,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", False),
    )
    project_config = OmegaConf.to_container(config, resolve=True)
    writer = instantiate(config.writer, logger, project_config)
    trainer.writer = writer
    try:
        trainer.train()
    finally:
        writer.close()


if __name__ == "__main__":
    main()
