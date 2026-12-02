from torch import nn
import torch
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm, spectral_norm


class ScaleDiscriminator(nn.Module):
    def __init__(
        self,
        channels: tuple = (128, 128, 256, 512, 1024, 1024, 1024),
        kernel_sizes: tuple = (15, 41, 41, 41, 41, 41, 5),
        strides: tuple = (1, 2, 2, 4, 4, 1, 1),
        groups: tuple = (1, 4, 16, 16, 16, 16, 1),
        use_spectral_norm: bool = False,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert len(channels) == len(kernel_sizes) == len(strides) == len(groups) > 0
        assert all(k > 0 and k % 2 == 1 for k in kernel_sizes)
        assert all(s > 0 for s in strides)


        in_channels_list = [1] + list(channels)
        out_channels_list = list(channels) + [1]
        kernel_sizes = list(kernel_sizes) + [3]
        strides = list(strides) + [1]
        groups_list = list(groups) + [1]
        n_blocks = len(groups_list)

        norm = spectral_norm if use_spectral_norm else weight_norm

        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            conv = norm(
                nn.Conv1d(
                    in_channels=in_channels_list[i],
                    out_channels=out_channels_list[i],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    padding=(kernel_sizes[i] - 1) // 2,
                    groups=groups_list[i],
                )
            )

            if i != n_blocks - 1:
                block = nn.Sequential(
                    conv,
                    nn.LeakyReLU(negative_slope),
                )
            else:
                block = conv
        
            self.blocks.append(block)

    def forward(self, audio):
        feature_map = []
        for block in self.blocks:
            audio = block(audio)
            feature_map.append(audio)
        audio = audio.flatten(1)
        return audio, feature_map

class MultiScaleDiscriminator(nn.Module):
    def __init__(
        self,
        num_scales: int = 3,
        channels: tuple = (128, 128, 256, 512, 1024, 1024, 1024),
        kernel_sizes: tuple = (15, 41, 41, 41, 41, 41, 5),
        strides: tuple = (1, 2, 2, 4, 4, 1, 1),
        groups: tuple = (1, 4, 16, 16, 16, 16, 1),
        pool_kernel_size: int = 4,
        pool_stride: int = 2,
        pool_padding: int = 2,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert num_scales > 0

        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(
                channels=channels,
                kernel_sizes=kernel_sizes,
                strides=strides,
                groups=groups,
                use_spectral_norm=(i == 0),
                negative_slope=negative_slope,
            )
            for i in range(num_scales)
        ])

        self.pool = nn.AvgPool1d(
            kernel_size=pool_kernel_size,
            stride=pool_stride,
            padding=pool_padding,
        )


    def forward(self, audio):
        all_scores, all_feature_maps = [], []

        for i, discriminator in enumerate(self.discriminators):
            if i > 0:
                audio = self.pool(audio)

            scores, feature_maps = discriminator(audio)
            all_scores.append(scores)
            all_feature_maps.append(feature_maps)

        return all_scores, all_feature_maps