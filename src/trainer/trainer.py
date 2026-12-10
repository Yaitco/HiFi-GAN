from contextlib import nullcontext

import torch

from src.metrics.quality import update_quality
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        optimization = self.config.get("optimization")
        self.amp_enabled = bool(optimization and optimization.amp.enabled)
        self.compile_enabled = bool(optimization and optimization.compile.enabled)
        device = torch.device(self.device)
        if self.amp_enabled:
            if optimization.amp.dtype != "bfloat16" or device.type != "cuda":
                raise ValueError("AMP training requires CUDA and dtype=bfloat16")
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("Selected GPU lacks native BF16 support")

        self.compiled_generate = None
        self.compiled_discriminate = None
        if self.compile_enabled:
            from torch._dynamo import config as dynamo_config

            if dynamo_config.disable:
                raise ValueError("torch.compile was requested but Dynamo is disabled")
            options = optimization.compile
            if not (options.generator or options.discriminators):
                raise ValueError("Select a component for torch.compile")
            if options.backend == "eager":
                raise ValueError("The eager backend does not compile training kernels")
            settings = {k: options[k] for k in ("backend", "mode", "dynamic", "fullgraph")}
            if options.generator:
                self.compiled_generate = torch.compile(self.model, **settings)
            if options.discriminators:
                self.compiled_discriminate = torch.compile(self.model.discriminate, **settings)

    def _forward(self, function, tensor):
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.is_train and self.amp_enabled else nullcontext()
        )
        with context:
            return function(tensor)

    def process_batch(self, batch, metrics: MetricTracker):
        if self.is_train and self.compile_enabled:
            from torch._dynamo import config as dynamo_config
            from torch._functorch import config as functorch_config

            # Cover lazy AOT tracing, guard misses and both backwards.
            with (
                functorch_config.patch(backward_pass_autocast="off"),
                dynamo_config.patch(suppress_errors=False, fail_on_recompile_limit_hit=True),
            ):
                return self._process_batch(batch, metrics)
        return self._process_batch(batch, metrics)

    def _process_batch(self, batch, metrics: MetricTracker):
        """Process a train or evaluation batch and update its metric tracker.

        Return the batch with its scalar loss. Training steps can record
        grad_norm_g and grad_norm_d in the supplied tracker.
        """
        if not self.is_train and "audio" not in batch:
            input_mel = batch["real_mel"].to(self.device, dtype=torch.float32)
            batch["fake_audio"] = self.model(input_mel).squeeze(1)

            active = [
                metric
                for metric in self.metrics["inference"]
                if metric.name in metrics.quality_names and not metric.requires_reference
            ]
            update_quality(active, batch, metrics)
            return batch

        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        generate = self.model
        discriminate = self.model.discriminate
        if self.is_train:
            if self.compiled_generate is not None:
                generate = self.compiled_generate
            if self.compiled_discriminate is not None:
                discriminate = self.compiled_discriminate
        audio = batch["audio"].float()
        with torch.no_grad():
            real_mel = self.mel_transform(audio)

        input_mel = batch.get("mel", real_mel).to(audio.device)
        fake_audio = self._forward(generate, input_mel).float()

        fake_audio = fake_audio[..., :audio.shape[-1]]
        real_audio = audio.unsqueeze(1)

        if self.is_train:
            self.optimizer_d.zero_grad(set_to_none=True)
            real_scores, _ = self._forward(discriminate, real_audio)
            fake_scores, _ = self._forward(discriminate, fake_audio.detach())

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
                    _, real_feature_maps = self._forward(discriminate, real_audio)
                fake_scores, fake_feature_maps = self._forward(discriminate, fake_audio)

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
            real_scores, real_feature_maps = self._forward(discriminate, real_audio)
            fake_scores, fake_feature_maps = self._forward(discriminate, fake_audio)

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
        else:
            active = [m for m in self.metrics["inference"] if m.name in metrics.quality_names]
            update_quality(active, batch, metrics)

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        sample_rate = self.config.mel_spectrogram.sample_rate
        suffix = ""
        if mode != "train" and self.cfg_trainer.get("eval_example_ids"):
            suffix = f"_{batch['utterance_id'][0]}"
            if "text" in batch:
                self.writer.add_text(f"text{suffix}", batch["text"][0])

        for key in ("audio", "fake_audio"):
            if key in batch:
                self.writer.add_audio(f"{key}{suffix}", batch[key][0], sample_rate=sample_rate)
        mel_names = {
            "real_mel": "real_mel" if "audio" in batch else "tts_mel",
            "fake_mel": "fake_mel",
            "mel": "teacher_forced_mel",
        }
        for key, name in mel_names.items():
            if key in batch:
                self.writer.add_mel_spectrogram(f"{name}{suffix}", batch[key][0])
