import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.metrics.quality import update_quality
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        mel_transform,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            mel_transform (nn.Module): waveform-to-mel transform.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.writer = None
        self.model = model
        self.mel_transform = mel_transform
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                quality_names=[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        if "audio" in batch:
            batch = self.transform_batch(self.move_batch_to_device(batch))
            batch["real_mel"] = self.mel_transform(batch["audio"])
        else:
            batch["real_mel"] = batch["real_mel"].to(self.device, dtype=torch.float32)
        generated = self.model(batch["real_mel"])
        if "audio" in batch:
            generated = generated[..., :batch["audio"].size(-1)]
        batch["generated_audio"] = generated
        batch["fake_audio"] = generated.squeeze(1)

        if metrics is not None:
            update_quality(self.metrics["inference"], batch, metrics)

        if self.save_path is not None:
            sample_rate = self.config.mel_spectrogram.sample_rate
            for utterance_id, waveform in zip(
                batch["utterance_id"], generated, strict=True
            ):
                sf.write(
                    self.save_path / part / f"{utterance_id}.wav",
                    waveform.squeeze(0).float().cpu().numpy(),
                    sample_rate,
                )
        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()
        self.mel_transform.eval()

        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        # create Save dir
        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        if self.writer is not None and self.evaluation_metrics is not None:
            self.writer.set_step(0, part)
            self._log_scalars(self.evaluation_metrics)
        return (
            self.evaluation_metrics.result()
            if self.evaluation_metrics is not None
            else {}
        )
