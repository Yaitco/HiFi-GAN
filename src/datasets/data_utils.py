from itertools import repeat

from hydra.utils import instantiate
from torch.utils.data import WeightedRandomSampler

from src.datasets.collate import collate_fn
from src.utils.init_utils import set_worker_seed

def inf_loop(dataloader):
    """
    Wrapper function for endless dataloader.
    Used for iteration-based training scheme.

    Args:
        dataloader (DataLoader): classic finite dataloader.
    """
    for loader in repeat(dataloader):
        yield from loader


def move_batch_transforms_to_device(batch_transforms, device):
    """
    Move batch_transforms to device.

    Notice that batch transforms are applied on the batch
    that may be on GPU. Therefore, it is required to put
    batch transforms on the device. We do it here.

    Batch transforms are required to be an instance of nn.Module.
    If several transforms are applied sequentially, use nn.Sequential
    in the config (not torchvision.Compose).

    Args:
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
        device (str): device to use for batch transforms.
    """
    for transform_type in batch_transforms.keys():
        transforms = batch_transforms.get(transform_type)
        if transforms is not None:
            for transform_name in transforms.keys():
                transforms[transform_name] = transforms[transform_name].to(device)


def get_dataloaders(config, device, *, include_train=True):
    """
    Create dataloaders for each of the dataset partitions.
    Also creates instance and batch transforms.

    Args:
        config (DictConfig): hydra experiment config.
        device (str): device to use for batch transforms.
        include_train (bool): whether to create the training dataloader.
    Returns:
        dataloaders (dict[DataLoader]): dict containing dataloader for a
            partition defined by key.
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
    """
    # transforms or augmentations init
    batch_transforms = instantiate(config.transforms.batch_transforms)
    move_batch_transforms_to_device(batch_transforms, device)

    # dataloaders init
    dataloaders = {}
    section = config.get("trainer" if include_train else "inferencer", {})
    eval_parts = section.get("eval_partitions")
    if eval_parts is not None and set(eval_parts) - (set(config.datasets) - {"train"}):
        raise ValueError(f"Unknown evaluation partition in {eval_parts}")
    for dataset_partition, dataset_config in config.datasets.items():
        if dataset_partition == "train":
            if not include_train:
                continue
            loader_config = config.dataloader.train
        else:
            if eval_parts is not None and dataset_partition not in eval_parts:
                continue
            loader_config = config.dataloader.inference
            assert loader_config.batch_size == 1, (
                f"Inference batch size must be 1 for variable-length audio "
                f"(partition '{dataset_partition}', got {loader_config.batch_size})"
            )

        dataset = instantiate(dataset_config)
        assert loader_config.batch_size <= len(dataset), (
            f"The batch size ({loader_config.batch_size}) cannot "
            f"be larger than the dataset length ({len(dataset)})"
        )

        sampler = WeightedRandomSampler(dataset.get_sample_weights(), len(dataset)) if dataset_partition == "train" else None

        partition_dataloader = instantiate(
            loader_config,
            dataset=dataset,
            collate_fn=collate_fn,
            sampler=sampler,
            worker_init_fn=set_worker_seed,
        )
        dataloaders[dataset_partition] = partition_dataloader

    return dataloaders, batch_transforms
