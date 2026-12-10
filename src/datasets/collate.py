import torch


def collate_fn(dataset_items: list[dict]):
    if "audio" not in dataset_items[0]:
        batch = {
            "real_mel": torch.stack([item["real_mel"] for item in dataset_items]),
            "utterance_id": [item["utterance_id"] for item in dataset_items],
        }
        if "text" in dataset_items[0]:
            batch["text"] = [item["text"] for item in dataset_items]
        return batch

    result_batch = {}

    if "mel" in dataset_items[0]:
        result_batch["mel"] = torch.stack(
            [elem["mel"] for elem in dataset_items],
            dim=0
        )

    result_batch["audio"] = torch.stack(
        [elem["audio"] for elem in dataset_items],
        dim=0,
    )
    result_batch["path"] = [elem["path"] for elem in dataset_items]
    result_batch["utterance_id"] = [elem["utterance_id"] for elem in dataset_items]
    result_batch["text"] = [elem["text"] for elem in dataset_items]

    return result_batch
