from abc import abstractmethod
from contextlib import nullcontext
from itertools import chain, islice
from math import isnan
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from numpy import inf
from omegaconf import OmegaConf
from torch.nn.utils import clip_grad_norm_, get_total_norm
from tqdm.auto import tqdm

from src.datasets.data_utils import inf_loop
from src.metrics.tracker import MetricTracker
from src.utils.io_utils import ROOT_PATH


class BaseTrainer:
    """
    Base class for all trainers.
    """

    def __init__(
        self,
        model,
        criterion,
        mel_transform,
        metrics,
        optimizer_g,
        optimizer_d,
        lr_scheduler_g,
        lr_scheduler_d,
        config,
        device,
        dataloaders,
        logger,
        writer,
        epoch_len=None,
        skip_oom=False,
        batch_transforms=None,
    ):
        """
        Args:
            model (nn.Module): PyTorch model.
            criterion (nn.Module): loss function for model training.
            metrics (dict): dict with the definition of metrics for training
                (metrics[train]) and inference (metrics[inference]). Each
                metric is an instance of src.metrics.BaseMetric.
            mel_transform (nn.Module): waveform-to-mel transform.
            optimizer_g, optimizer_d: optimizers for generator and discriminators.
            lr_scheduler_g, lr_scheduler_d: optional epoch-based schedulers.
            config (DictConfig): experiment config containing training config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            logger (Logger): logger that logs output.
            writer (CometMLWriter | None): experiment tracker, set before training.
            epoch_len (int | None): number of steps in each epoch for
                iteration-based training. If None, use epoch-based
                training (len(dataloader)).
            skip_oom (bool): skip batches with the OutOfMemory error.
            batch_transforms (dict[Callable] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
        """
        self.is_train = True

        self.config = config
        self.cfg_trainer = self.config.trainer

        self.device = device
        self.skip_oom = skip_oom

        self.logger = logger
        self.log_step = config.trainer.get("log_step", 50)
        if self.log_step <= 0:
            raise ValueError("log_step must be positive")

        self.model = model
        self.criterion = criterion

        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d

        self.lr_scheduler_g = lr_scheduler_g
        self.lr_scheduler_d = lr_scheduler_d

        self.mel_transform = mel_transform
        self.batch_transforms = batch_transforms

        self.params_g = [
            p for p in self.model.generator.parameters() if p.requires_grad
        ]

        self.params_d = [
            p
            for p in chain(
                self.model.mpd.parameters(),
                self.model.msd.parameters(),
            )
            if p.requires_grad
        ]

        # define dataloaders
        self.train_dataloader = dataloaders["train"]
        if len(self.train_dataloader) == 0:
            raise ValueError("The training dataloader must contain at least one batch")
        if epoch_len is None:
            # epoch-based training
            self.epoch_len = len(self.train_dataloader)
        else:
            # iteration-based training
            if epoch_len <= 0:
                raise ValueError("epoch_len must be positive or null")
            self.train_dataloader = inf_loop(self.train_dataloader)
            self.epoch_len = epoch_len

        self.evaluation_dataloaders = {
            k: v for k, v in dataloaders.items() if k != "train"
        }

        # define epochs
        self.global_step = 0
        self.start_epoch = 1
        self.epochs = self.cfg_trainer.n_epochs

        # configuration to monitor model performance and save best

        self.save_period = (
            self.cfg_trainer.save_period
        )  # checkpoint each save_period epochs
        self.monitor = self.cfg_trainer.get(
            "monitor", "off"
        )  # format: "mnt_mode mnt_metric"

        if self.monitor == "off":
            self.mnt_mode = "off"
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ["min", "max"]

            self.mnt_best = inf if self.mnt_mode == "min" else -inf
            self.early_stop = self.cfg_trainer.get("early_stop", inf)
            if self.early_stop <= 0:
                self.early_stop = inf

        # setup visualization writer instance
        self.writer = writer

        # define metrics
        self.metric_periods = self.cfg_trainer.get("metric_periods", {})
        for name, period in self.metric_periods.items():
            if type(period) is not int or period < 1:
                raise ValueError(f"Metric period for {name} must be a positive integer")
        self.metrics = metrics
        self.train_metrics = MetricTracker(
            *self.config.writer.loss_names,
            "grad_norm_g",
            "grad_norm_d",
            *[m.name for m in self.metrics["train"]],
        )
        self.evaluation_metrics = MetricTracker(
            *self.config.writer.loss_names,
            quality_names=[m.name for m in self.metrics["inference"]],
        )

        # define checkpoint dir and init everything if required

        self.checkpoint_dir = (
            ROOT_PATH / config.trainer.save_dir / config.writer.run_name
        )

        resume_from = self.cfg_trainer.get("resume_from")
        from_pretrained = self.cfg_trainer.get("from_pretrained")
        init_training_state_from = self.cfg_trainer.get("init_training_state_from")
        if resume_from is not None and from_pretrained is not None:
            raise ValueError("Set only one of resume_from and from_pretrained")
        if init_training_state_from is not None and from_pretrained is not None:
            raise ValueError("Set only one of init_training_state_from and from_pretrained")
        if resume_from is not None:
            self._resume_checkpoint(self.checkpoint_dir / resume_from)
        elif init_training_state_from is not None:
            checkpoint = self._load_training_state(init_training_state_from)
            self.logger.info(
                "Initialized new run from epoch %s of %s",
                checkpoint["epoch"],
                init_training_state_from,
            )
        elif from_pretrained is not None:
            self._from_pretrained(from_pretrained)

    def train(self):
        if self.writer is None:
            raise RuntimeError("Set the experiment writer before training")
        self._train_process()

    def _train_process(self):
        """
        Full training logic:

        Training model for an epoch, evaluating it on non-train partitions,
        and monitoring the performance improvement (for early stopping
        and saving the best checkpoint).
        """
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch)

            # save logged information into logs dict
            logs = {"epoch": epoch}
            logs.update(result)

            # print logged information to the screen
            for key, value in logs.items():
                self.logger.info(f"    {key:15s}: {value}")

            # evaluate model performance according to configured metric,
            # save best checkpoint as model_best
            best, stop_process, not_improved_count = self._monitor_performance(
                logs, not_improved_count
            )

            periodic = epoch % self.save_period == 0
            final = self.cfg_trainer.get("save_final", False) and (
                epoch == self.epochs or stop_process
            )
            if periodic or best or final:
                self._save_checkpoint(
                    epoch, save_best=best, only_best=not periodic, final=final
                )

            if stop_process:  # early_stop
                break

    def _train_epoch(self, epoch):
        self.is_train = True
        self.model.train()
        self.train_metrics.reset()
        self.writer.set_epoch(epoch)
        completed_batch = False
        steps = islice(self.train_dataloader, self.epoch_len)
        for batch_idx, batch in enumerate(
            tqdm(steps, desc="train", total=self.epoch_len)
        ):
            self.global_step += 1
            try:
                batch = self.process_batch(batch, metrics=self.train_metrics)
            except torch.cuda.OutOfMemoryError:
                if not self.skip_oom:
                    raise
                self.logger.warning("OOM on batch. Skipping batch.")
                torch.cuda.empty_cache()
                continue

            completed_batch = True
            if batch_idx % self.log_step == 0 or batch_idx + 1 == self.epoch_len:
                self._log_training_batch(epoch, batch_idx, self.global_step, batch)

        if not completed_batch:
            raise RuntimeError(f"No training batch completed in epoch {epoch}")

        logs = self.train_metrics.result()
        if self.metric_periods:
            self.evaluation_metrics = MetricTracker(
                *self.config.writer.loss_names,
                quality_names=[
                    metric.name
                    for metric in self.metrics["inference"]
                    if epoch % self.metric_periods.get(metric.name, 1) == 0
                ],
            )
        for part, dataloader in self.evaluation_dataloaders.items():
            val_logs = self._evaluation_epoch(part, dataloader)
            logs.update({f"{part}_{name}": value for name, value in val_logs.items()})

        if self.lr_scheduler_g is not None:
            self.lr_scheduler_g.step()
        if self.lr_scheduler_d is not None:
            self.lr_scheduler_d.step()
        return logs

    def _log_training_batch(self, epoch, batch_idx, step, batch):
        self.writer.set_step(step)
        self.logger.debug(
            "Train Epoch: %s %s Loss: %.6f",
            epoch,
            self._progress(batch_idx),
            batch["loss"].item(),
        )
        self.writer.add_scalar("lr_g", self.optimizer_g.param_groups[0]["lr"])
        self.writer.add_scalar("lr_d", self.optimizer_d.param_groups[0]["lr"])
        self._log_scalars(self.train_metrics)
        self._log_batch(batch_idx, batch)

    def _evaluation_epoch(self, part, dataloader):
        metrics = self.evaluation_metrics
        if part == "val_tts":
            metrics = MetricTracker(
                quality_names=[name for name in metrics.quality_names if name == "utmos"]
            )
        metrics.reset()

        self.is_train = False
        self.model.eval()
        if not len(dataloader):
            return {}

        example_ids = self.cfg_trainer.get("eval_example_ids")
        self.writer.set_step(self.global_step, part)
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=part)):
                batch = self.process_batch(batch, metrics=metrics)
                if example_ids is not None and batch["utterance_id"][0] in example_ids:
                    self._log_batch(batch_idx, batch, part)
        if example_ids is None:
            self._log_batch(batch_idx, batch, part)
        self._log_scalars(metrics)
        return metrics.result()

    def _monitor_performance(self, logs, not_improved_count):
        """
        Check if there is an improvement in the metrics. Used for early
        stopping and saving the best checkpoint.

        Args:
            logs (dict): logs after training and evaluating the model for
                an epoch.
            not_improved_count (int): the current number of epochs without
                improvement.
        Returns:
            best (bool): if True, the monitored metric has improved.
            stop_process (bool): if True, stop the process (early stopping).
                The metric did not improve for too much epochs.
            not_improved_count (int): updated number of epochs without
                improvement.
        """
        best = False
        stop_process = False
        if self.mnt_mode != "off":
            try:
                # check whether model performance improved or not,
                # according to specified metric(mnt_metric)
                if self.mnt_mode == "min":
                    improved = logs[self.mnt_metric] <= self.mnt_best
                elif self.mnt_mode == "max":
                    improved = logs[self.mnt_metric] >= self.mnt_best
                else:
                    improved = False
            except KeyError:
                self.logger.warning(
                    f"Warning: Metric '{self.mnt_metric}' is not found. "
                    "Model performance monitoring is disabled."
                )
                self.mnt_mode = "off"
                improved = False

            if improved:
                self.mnt_best = logs[self.mnt_metric]
                not_improved_count = 0
                best = True
            else:
                not_improved_count += 1

            if not_improved_count >= self.early_stop:
                self.logger.info(
                    "Validation performance didn't improve for {} epochs. "
                    "Training stops.".format(self.early_stop)
                )
                stop_process = True
        return best, stop_process, not_improved_count

    def move_batch_to_device(self, batch):
        """
        Move all necessary tensors to the device.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader with some of the tensors on the device.
        """
        for tensor_for_device in self.cfg_trainer.device_tensors:
            batch[tensor_for_device] = batch[tensor_for_device].to(self.device)
        return batch

    def transform_batch(self, batch):
        """
        Transforms elements in batch. Like instance transform inside the
        BaseDataset class, but for the whole batch. Improves pipeline speed,
        especially if used with a GPU.

        Each tensor in a batch undergoes its own transform defined by the key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform).
        """
        # do batch transforms on device
        transform_type = "train" if self.is_train else "inference"
        transforms = self.batch_transforms.get(transform_type)
        if transforms is not None:
            for transform_name in transforms.keys():
                batch[transform_name] = transforms[transform_name](
                    batch[transform_name]
                )
        return batch

    def _clip_grad_norm(self, parameters, max_grad_norm):
        if max_grad_norm is not None:
            clip_grad_norm_(parameters, max_grad_norm)

    @torch.no_grad()
    def _get_grad_norm(self, parameters, norm_type=2):
        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        gradients = [p.grad.detach() for p in parameters if p.grad is not None]
        return get_total_norm(gradients, norm_type).item() if gradients else 0.0

    def _progress(self, batch_idx):
        """
        Calculates the percentage of processed batch within the epoch.

        Args:
            batch_idx (int): the current batch index.
        Returns:
            progress (str): contains current step and percentage
                within the epoch.
        """
        base = "[{}/{} ({:.0f}%)]"
        if hasattr(self.train_dataloader, "n_samples"):
            current = batch_idx * self.train_dataloader.batch_size
            total = self.train_dataloader.n_samples
        else:
            current = batch_idx
            total = self.epoch_len
        return base.format(current, total, 100.0 * current / total)

    @abstractmethod
    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Abstract method. Should be defined in the nested Trainer Class.

        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        return NotImplementedError()

    def _log_scalars(self, metric_tracker: MetricTracker):
        """
        Wrapper around the writer 'add_scalar' to log all metrics.

        Args:
            metric_tracker (MetricTracker): calculated metrics.
        """
        if self.writer is None:
            return
        for name, value in metric_tracker.result().items():
            if name in metric_tracker.quality_names and isnan(value):
                continue
            self.writer.add_scalar(name, value)

    def _save_checkpoint(self, epoch, save_best=False, only_best=False, final=False):
        """Publish the epoch, best and final snapshots requested for this epoch."""
        local = self.cfg_trainer.get("save_local", True)
        upload = self.config.writer.log_checkpoints
        if not (local or upload):
            return
        arch = type(self.model).__name__
        state = {
            "arch": arch,
            "epoch": epoch,
            "global_step": self.global_step,
            "state_dict": self.model.state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
            "lr_scheduler_g": (
                self.lr_scheduler_g.state_dict()
                if self.lr_scheduler_g is not None
                else None
            ),
            "lr_scheduler_d": (
                self.lr_scheduler_d.state_dict()
                if self.lr_scheduler_d is not None
                else None
            ),
            "monitor_best": self.mnt_best,
            "config": OmegaConf.to_container(self.config, resolve=False),
        }
        names = []
        if not only_best:
            names.append(f"checkpoint-epoch{epoch}.pth")
        if save_best:
            names.append("model_best.pth")
        if final:
            names.append("checkpoint-final.pth")

        directory = nullcontext(self.checkpoint_dir) if local else TemporaryDirectory()
        with directory as folder:
            for name in names:
                path = Path(folder) / name
                self._write_checkpoint(state, path)
                if upload:
                    self.writer.add_checkpoint(str(path), str(self.checkpoint_dir.parent))
                if local:
                    self.logger.info("Saved checkpoint: %s", path)

    @staticmethod
    def _write_checkpoint(state, path):
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)
        try:
            torch.save(state, temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _load_training_state(self, path):
        """Restore model, optimizers and schedulers from a full training checkpoint."""
        self.logger.info("Loading checkpoint: %s ...", path)
        checkpoint = self._load_checkpoint(path)
        required = {
            "epoch",
            "monitor_best",
            "config",
            "state_dict",
            "optimizer_g",
            "optimizer_d",
            "lr_scheduler_g",
            "lr_scheduler_d",
        }
        missing = required.difference(checkpoint)
        if missing:
            raise ValueError(
                f"Incomplete HiFiGAN checkpoint: missing {', '.join(sorted(missing))}"
            )
        checkpoint_config = OmegaConf.create(checkpoint["config"])
        for section in ("model", "optimizer", "lr_scheduler"):
            saved = checkpoint_config.get(section)
            current = self.config.get(section)
            saved = (
                OmegaConf.to_container(saved, resolve=True)
                if saved is not None
                else None
            )
            current = (
                OmegaConf.to_container(current, resolve=True)
                if current is not None
                else None
            )
            if saved != current:
                raise ValueError(
                    f"Cannot resume with a different {section} configuration"
                )

        schedulers = {
            "lr_scheduler_g": self.lr_scheduler_g,
            "lr_scheduler_d": self.lr_scheduler_d,
        }
        for key, scheduler in schedulers.items():
            if (scheduler is None) != (checkpoint[key] is None):
                raise ValueError(f"Cannot resume with a different {key} configuration")
            if (
                scheduler is not None
                and not scheduler.state_dict().keys() <= checkpoint[key].keys()
            ):
                raise ValueError(
                    f"Incomplete HiFiGAN checkpoint: missing state in {key}"
                )

        self.model.load_state_dict(checkpoint["state_dict"])
        self.optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        self.optimizer_d.load_state_dict(checkpoint["optimizer_d"])
        for key, scheduler in schedulers.items():
            if scheduler is not None:
                scheduler.load_state_dict(checkpoint[key])

        return checkpoint

    def _resume_checkpoint(self, resume_path):
        """Continue training and monitoring within the same experiment."""
        checkpoint = self._load_training_state(resume_path)
        self.start_epoch = checkpoint["epoch"] + 1
        self.mnt_best = checkpoint["monitor_best"]
        previous_epoch_len = OmegaConf.select(
            OmegaConf.create(checkpoint["config"]), "trainer.epoch_len"
        )
        self.global_step = checkpoint.get(
            "global_step", checkpoint["epoch"] * (previous_epoch_len or self.epoch_len)
        )

        self.logger.info(
            f"Checkpoint loaded. Resume training from epoch {self.start_epoch}"
        )

    def _from_pretrained(self, pretrained_path):
        """
        Init model with weights from pretrained pth file.

        Notice that 'pretrained_path' can be any path on the disk. It is not
        necessary to locate it in the experiment saved dir. The function
        initializes only the model.

        Args:
            pretrained_path (str): path to the model state dict.
        """
        pretrained_path = str(pretrained_path)
        if hasattr(self, "logger"):  # to support both trainer and inferencer
            self.logger.info(f"Loading model weights from: {pretrained_path} ...")
        else:
            print(f"Loading model weights from: {pretrained_path} ...")
        checkpoint = self._load_checkpoint(pretrained_path)

        if checkpoint.get("state_dict") is not None:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

    def _load_checkpoint(self, path):
        # Older template checkpoints pickle a DictConfig. Opt in only for trusted files.
        return torch.load(
            path,
            map_location=self.device,
            weights_only=not self.cfg_trainer.get("trust_legacy_checkpoint", False),
        )
