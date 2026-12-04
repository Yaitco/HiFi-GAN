"""Hydra selection and record-level aggregation of evaluation metrics."""

import logging
import math

import torch
from hydra.utils import instantiate

from src.metrics.base_metric import InvalidAudio


def selected_metrics(**specs):
    return [instantiate(spec.metric) for spec in specs.values() if spec.enabled]


@torch.inference_mode()
def update_quality(metrics, batch, tracker):
    if not metrics:
        return
    fake = batch["fake_audio"]
    if fake.ndim != 2 or len(batch["utterance_id"]) != fake.size(0):
        raise ValueError(
            "Quality metrics require [B,T] audio and one utterance_id per record"
        )
    for i, utterance_id in enumerate(batch["utterance_id"]):
        record = batch
        if fake.size(0) > 1:
            record = {}
            for key, value in batch.items():
                if (
                    torch.is_tensor(value)
                    and value.ndim
                    and value.size(0) == fake.size(0)
                ):
                    value = value[i : i + 1]
                elif isinstance(value, (tuple, list)) and len(value) == fake.size(0):
                    value = value[i : i + 1]
                record[key] = value
        for metric in metrics:
            try:
                if metric.requires_reference and record.get("audio") is None:
                    raise InvalidAudio("reference audio unavailable")
                with torch.autocast(device_type=fake.device.type, enabled=False):
                    value = metric(**record)
                if not math.isfinite(value):
                    raise InvalidAudio(f"non-finite score {value}")
            except InvalidAudio as error:
                logging.getLogger(__name__).warning(
                    "%s skipped %s: %s", metric.name, utterance_id, error
                )
                tracker.skip(metric.name)
            else:
                tracker.update(metric.name, value)
