import torch
from torch import nn
import torch.nn.functional as F

def discriminator_loss(real_scores, fake_scores):
    losses = []
    for real_score, fake_score in zip(real_scores, fake_scores):
        real_loss = ((real_score.float() - 1) ** 2).mean()
        fake_loss = (fake_score.float() ** 2).mean()
        loss = real_loss + fake_loss
        losses.append(loss)

    return sum(losses)

def generator_adversarial_loss(fake_scores):
    return sum(((fake_score.float() - 1) ** 2).mean() for fake_score in fake_scores)

def feature_matching_loss(
    real_feature_maps,
    fake_feature_maps,
):
    return sum(
        F.l1_loss(fake_fm.float(), real_fm.detach().float())
        for real_fms, fake_fms in zip(real_feature_maps, fake_feature_maps)
        for real_fm, fake_fm in zip(real_fms, fake_fms)
    )

def mel_spectrogram_loss(real_mel, fake_mel):
    assert real_mel.shape == fake_mel.shape
    return F.l1_loss(fake_mel, real_mel.detach())

def generator_loss(
    fake_scores,
    real_feature_maps,
    fake_feature_maps,
    real_mel,
    fake_mel,
    lambda_adv: float = 1.0,
    lambda_fm: float = 2.0,
    lambda_mel: float = 45.0,
):
    loss_adv = generator_adversarial_loss(fake_scores)
    loss_fm = feature_matching_loss(real_feature_maps, fake_feature_maps)
    loss_mel = mel_spectrogram_loss(real_mel, fake_mel)
    loss = lambda_adv * loss_adv + lambda_fm * loss_fm + lambda_mel * loss_mel
    return {
        "loss": loss,
        "loss_adv": loss_adv,
        "loss_fm": loss_fm,
        "loss_mel": loss_mel,
    }

class HiFiGANLoss(nn.Module):
    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_fm: float = 2.0,
        lambda_mel: float = 45.0,
    ):
        super().__init__()
        self.lambda_adv = lambda_adv
        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def discriminator_loss(self, real_scores, fake_scores):
        return discriminator_loss(real_scores, fake_scores)

    def generator_loss(
        self,
        fake_scores,
        real_feature_maps,
        fake_feature_maps,
        real_mel,
        fake_mel,
    ):
        return generator_loss(
            fake_scores,
            real_feature_maps,
            fake_feature_maps,
            real_mel,
            fake_mel,
            self.lambda_adv,
            self.lambda_fm,
            self.lambda_mel,
        )
