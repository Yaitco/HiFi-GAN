import torch

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """Process a train or evaluation batch and update its metric tracker.

        Return the batch with its scalar loss. Training steps can record
        grad_norm_g and grad_norm_d in the supplied tracker.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        model = self.model

        audio = batch['audio']
        with torch.no_grad():
            real_mel = self.mel_transform(audio)

        fake_audio = model(real_mel)
        fake_audio = fake_audio[..., :audio.shape[-1]]
        real_audio = audio.unsqueeze(1)

        if self.is_train:
            self.optimizer_d.zero_grad(set_to_none=True)
            real_scores, _ = model.discriminate(real_audio)
            fake_scores, _ = model.discriminate(fake_audio.detach())

            loss_d = self.criterion.discriminator_loss(
                real_scores,
                fake_scores,
            )
            loss_d.backward()
            
            grad_norm_d = self._get_grad_norm(self.params_d)
            self._clip_grad_norm(self.params_d, self.cfg_trainer.get("max_grad_norm_d"))

            self.optimizer_d.step()
            self.optimizer_d.zero_grad(set_to_none=True)

            for p in self.params_d:
                p.requires_grad_(False)
            try:
                self.optimizer_g.zero_grad(set_to_none=True)

                with torch.no_grad():
                    _, real_feature_maps = model.discriminate(real_audio)
                fake_scores, fake_feature_maps = model.discriminate(fake_audio)

                fake_mel = self.mel_transform(fake_audio.squeeze(1))

                losses_g = self.criterion.generator_loss(
                    fake_scores,
                    real_feature_maps,
                    fake_feature_maps,
                    real_mel,
                    fake_mel,
                )
                losses_g['loss'].backward()

                grad_norm_g = self._get_grad_norm(self.params_g)
                self._clip_grad_norm(self.params_g, self.cfg_trainer.get("max_grad_norm_g"))

                self.optimizer_g.step()
            finally:
                for p in self.params_d:
                    p.requires_grad_(True)

        else:
            real_scores, real_feature_maps = model.discriminate(real_audio)
            fake_scores, fake_feature_maps = model.discriminate(fake_audio)

            loss_d = self.criterion.discriminator_loss(
                real_scores,
                fake_scores,
            )

            fake_mel = self.mel_transform(fake_audio.squeeze(1))

            losses_g = self.criterion.generator_loss(
                fake_scores,
                real_feature_maps,
                fake_feature_maps,
                real_mel,
                fake_mel,
            )

        batch["fake_audio"] = fake_audio.squeeze(1).detach()
        batch["real_mel"] = real_mel.detach()
        batch["fake_mel"] = fake_mel.detach()

        batch.update({
            name: value.detach()
            for name, value in losses_g.items()
        })

        batch["loss_d"] = loss_d.detach()

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        if self.is_train:
            metrics.update("grad_norm_g", grad_norm_g)
            metrics.update("grad_norm_d", grad_norm_d)

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        sample_rate = self.config.mel_spectrogram.sample_rate
        for key in ("audio", "fake_audio"):
            if key in batch:
                self.writer.add_audio(key, batch[key][0], sample_rate=sample_rate)
        for key in ("real_mel", "fake_mel"):
            if key in batch:
                self.writer.add_mel_spectrogram(key, batch[key][0])
