from torch import nn
import torch
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

class PeriodDiscriminator(nn.Module):
    def __init__(
        self,
        period: int,
        channels: tuple = (32, 128, 512, 1024, 1024),
        kernel_size: int = 5,
        stride: int = 3,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert period > 0
        assert len(channels) > 0
        assert kernel_size > 0 and kernel_size % 2 == 1
        assert stride > 0


        self.period = period


        self.blocks = nn.ModuleList()
        channels = [1] + list(channels)
        n_blocks = len(channels)

        for i in range(n_blocks - 1):
            in_channels = channels[i]
            out_channels = channels[i + 1]
            conv_stride = stride if i != n_blocks - 2 else 1 
            block = nn.Sequential(
                weight_norm(
                    nn.Conv2d(
                        in_channels=in_channels, 
                        out_channels=out_channels, 
                        kernel_size=(kernel_size, 1), 
                        stride=(conv_stride, 1),
                        padding=(kernel_size // 2, 0),
                    )
                ),
                nn.LeakyReLU(negative_slope),
            )
            self.blocks.append(block)

        conv_post = weight_norm(
            nn.Conv2d(
                in_channels=channels[-1],
                out_channels=channels[0],
                kernel_size=(3, 1),
                stride=1,
                padding=(1, 0)
            )
        )
        self.blocks.append(conv_post)



    def forward(self, audio):
        B, C, N = audio.shape
        assert C == 1

        period = self.period
        
        pad_len = (-N) % period
        if pad_len > 0:
            audio = F.pad(audio, (0, pad_len), mode="reflect")

        x = audio.reshape((B, 1, -1, period))
        
        feature_maps = []
        for block in self.blocks:
            x = block(x)
            feature_maps.append(x)

        x = x.flatten(1)
        return x, feature_maps

class MultiPeriodDiscriminator(nn.Module):
    def __init__(
        self,
        periods: tuple = (2, 3, 5, 7, 11),
        channels: tuple = (32, 128, 512, 1024, 1024),
        kernel_size: int = 5,
        stride: int = 3,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        
        self.discriminators = nn.ModuleList([
            PeriodDiscriminator(
                period=period,
                channels=channels,
                kernel_size=kernel_size,
                stride=stride,
                negative_slope=negative_slope,
            )
            for period in periods
        ])

    def forward(self, audio):
        all_scores, all_feature_maps = [], []
        for discriminator in self.discriminators:
            scores, feature_map = discriminator(audio)
            all_scores.append(scores)
            all_feature_maps.append(feature_map)

        return all_scores, all_feature_maps
    