import torch


def collate_fn(dataset_items: list[dict]):
    result_batch = {}

    result_batch["audio"] = torch.stack(
        [elem["audio"] for elem in dataset_items],
        dim=0,
    )
    result_batch["path"] = [elem["path"] for elem in dataset_items]
    result_batch["utterance_id"] = [elem["utterance_id"] for elem in dataset_items]
    result_batch["text"] = [elem["text"] for elem in dataset_items]

    return result_batch
