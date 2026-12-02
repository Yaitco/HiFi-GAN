from torch import nn


class HiFiGAN(nn.Module):
    def __init__(
        self,
        generator: nn.Module,
        mpd: nn.Module,
        msd: nn.Module,
    ):
        super().__init__()
        self.generator = generator
        self.mpd = mpd
        self.msd = msd

    def forward(self, mel):
        return self.generator(mel)

    def discriminate(self, audio):
        mpd_scores, mpd_feature_maps = self.mpd(audio)
        msd_scores, msd_feature_maps = self.msd(audio)
        
        all_scores = mpd_scores + msd_scores
        all_feature_maps = mpd_feature_maps + msd_feature_maps
        return all_scores, all_feature_maps
        