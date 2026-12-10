from datetime import datetime
from os import getenv
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from PIL import Image


class CometMLWriter:
    """
    Class for experiment tracking via CometML.

    See https://www.comet.com/docs/v2/.
    """

    def __init__(
        self,
        logger,
        project_config,
        project_name,
        workspace=None,
        run_id=None,
        run_name=None,
        mode="online",
        **kwargs,
    ):
        """
        Online mode uses the API key from the Comet environment or configuration.

        Args:
            logger (Logger): logger that logs output.
            project_config (dict): config for the current experiment.
            project_name (str): name of the project inside experiment tracker.
            workspace (str | None): name of the workspace inside experiment
                tracker. Used if you work in a team.
            run_id (str | None): the id of the current run.
            run_name (str | None): the name of the run. If None, random name
                is given.
            mode (str): if online, log data to the remote server. If
                offline, log locally.
        """
        import comet_ml

        if mode not in {"online", "offline"}:
            raise ValueError(f"Unknown Comet ML mode: {mode}")

        offline_directory = kwargs.get("offline_directory")
        if mode == "offline":
            archive_dir = Path(
                offline_directory or getenv("COMET_OFFLINE_DIRECTORY", ".cometml-runs")
            )
            archive_dir.mkdir(parents=True, exist_ok=True)
            # Resumed runs share a Comet key. Keep each session's archive independent.
            offline_directory = mkdtemp(prefix="run-", dir=archive_dir)

        start_mode = None
        if mode == "online" and "trainer" in project_config:
            start_mode = "get" if project_config["trainer"].get("resume_from") else "create"

        self.exp = comet_ml.start(
            project_name=project_name,
            workspace=workspace,
            experiment_key=run_id,
            online=mode == "online",
            mode=start_mode,
            experiment_config=comet_ml.ExperimentConfig(
                name=run_name,
                offline_directory=offline_directory,
                log_code=kwargs.get("log_code", False),
                log_graph=kwargs.get("log_graph", False),
                auto_metric_logging=kwargs.get("auto_metric_logging", False),
                auto_param_logging=kwargs.get("auto_param_logging", False),
                parse_args=False,
            ),
        )
        self.run_id = self.exp.get_key()
        try:
            if run_name is not None:
                self.exp.set_name(run_name)
            self.exp.log_parameters(project_config)
        except Exception:
            self.close()
            raise

        self.step = 0
        self.epoch = None
        self.mode = "train"
        self.timer = datetime.now()

    def set_epoch(self, epoch):
        self.exp.set_epoch(epoch)
        self.epoch = epoch

    def set_step(self, step, mode="train"):
        now = datetime.now()
        elapsed = (now - self.timer).total_seconds()
        previous_step, previous_mode = self.step, self.mode

        self.step = step
        self.mode = mode
        self.timer = now
        self.exp.set_step(step)
        if (
            mode == previous_mode == "train"
            and previous_step
            and step > previous_step
            and elapsed > 0
        ):
            self.add_scalar("steps_per_sec", (step - previous_step) / elapsed)

    def close(self):
        self.exp.end()

    def _object_name(self, object_name):
        """
        Update object_name (scalar, image, etc.) with the
        current mode (partition name). Used to separate metrics
        from different partitions.

        Args:
            object_name (str): current object name.
        Returns:
            object_name (str): updated object name.
        """
        return f"{object_name}_{self.mode}"

    def add_checkpoint(self, checkpoint_path, save_dir):
        """
        Log checkpoints to the experiment tracker.

        The checkpoints will be available in the Assets & Artifacts section
        inside the models/checkpoints directory.

        Args:
            checkpoint_path (str): path to the checkpoint file.
            save_dir (str): path to the dir, where checkpoint is saved.
        """
        # For comet, save dir is not required
        # It is kept for consistency with WandB
        self.exp.log_model(
            name="checkpoints", file_or_folder=checkpoint_path, overwrite=True
        )

    def add_scalar(self, scalar_name, scalar):
        """
        Log a scalar to the experiment tracker.

        Args:
            scalar_name (str): name of the scalar to use in the tracker.
            scalar (float): value of the scalar.
        """
        self.exp.log_metrics(
            {
                self._object_name(scalar_name): scalar,
            },
            step=self.step,
            epoch=self.epoch,
        )

    def add_scalars(self, scalars):
        """
        Log several scalars to the experiment tracker.

        Args:
            scalars (dict): dict, containing scalar name and value.
        """
        self.exp.log_metrics(
            {
                self._object_name(scalar_name): scalar
                for scalar_name, scalar in scalars.items()
            },
            step=self.step,
            epoch=self.epoch,
        )

    def add_image(self, image_name, image):
        """
        Log an image to the experiment tracker.

        Args:
            image_name (str): name of the image to use in the tracker.
            image (Path | Tensor | ndarray | list[tuple] | Image): image
                in the CometML-friendly format.
        """
        self.exp.log_image(
            image_data=image,
            name=self._object_name(image_name),
            step=self.step,
            metadata={"epoch": self.epoch} if self.epoch is not None else None,
        )

    def add_audio(self, audio_name, audio, sample_rate=None):
        """
        Log an audio to the experiment tracker.

        Args:
            audio_name (str): name of the audio to use in the tracker.
            audio (Path | ndarray): audio in the CometML-friendly format.
            sample_rate (int): audio sample rate.
        """
        audio = audio.detach().float().cpu().numpy().T
        audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        self.exp.log_audio(
            file_name=self._object_name(audio_name) + ".wav",
            audio_data=audio,
            normalize_data="OFF",
            sample_rate=sample_rate,
            step=self.step,
            metadata={"epoch": self.epoch} if self.epoch is not None else None,
        )

    def add_mel_spectrogram(self, name, mel):
        image = mel.detach().float().cpu()
        span = (image.max() - image.min()).clamp_min(1e-8)
        image = ((image - image.min()) / span * 255).numpy().astype(np.uint8)
        self.add_image(name, Image.fromarray(np.flipud(image)))

    def add_text(self, text_name, text):
        """
        Log text to the experiment tracker.

        Args:
            text_name (str): name of the text to use in the tracker.
            text (str): text content.
        """
        self.exp.log_text(
            text=text, step=self.step, metadata={"name": self._object_name(text_name)}
        )

    def add_histogram(self, hist_name, values_for_hist, bins=None):
        """
        Log histogram to the experiment tracker.

        Args:
            hist_name (str): name of the histogram to use in the tracker.
            values_for_hist (Tensor): array of values to calculate
                histogram of.
            bins (int | str): the definition of bins for the histogram.
        """
        # For comet, bins argument is not required
        # It is kept for consistency with WandB

        values_for_hist = values_for_hist.detach().cpu().numpy()

        # np_hist = np.histogram(values_for_hist, bins=bins)
        # if np_hist[0].shape[0] > 512:
        #     np_hist = np.histogram(values_for_hist, bins=512)

        self.exp.log_histogram_3d(
            values=values_for_hist,
            name=self._object_name(hist_name),
            step=self.step,
            epoch=self.epoch,
        )

    def add_table(self, table_name, table: pd.DataFrame):
        """
        Log table to the experiment tracker.

        Args:
            table_name (str): name of the table to use in the tracker.
            table (DataFrame): table content.
        """
        self.exp.set_step(self.step)
        # log_table does not support step directly
        self.exp.log_table(
            filename=self._object_name(table_name) + ".csv",
            tabular_data=table,
            headers=True,
        )

    def add_images(self, image_names, images):
        raise NotImplementedError()

    def add_pr_curve(self, curve_name, curve):
        raise NotImplementedError()

    def add_embedding(self, embedding_name, embedding):
        raise NotImplementedError()
