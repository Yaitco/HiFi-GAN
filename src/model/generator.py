from torch import nn
import torch
from torch.nn.utils.parametrizations import weight_norm

class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple = (1, 3, 5),
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert kernel_size > 0 and kernel_size % 2 == 1
        self.subblocks = nn.ModuleList()
        for d in dilations:
            p1 = (d * (kernel_size - 1)) // 2
            p2 = (kernel_size - 1) // 2
            subblock = nn.Sequential(
                nn.LeakyReLU(negative_slope),
                weight_norm(
                    nn.Conv1d(
                        in_channels=channels, 
                        out_channels=channels, 
                        kernel_size=kernel_size,
                        dilation=d,
                        padding=p1
                    )
                ),
                nn.LeakyReLU(negative_slope),
                weight_norm(
                    nn.Conv1d(
                        in_channels=channels,
                        out_channels=channels,
                        kernel_size=kernel_size,
                        dilation=1,
                        padding=p2,
                    )
                ),
            )
            self.subblocks.append(subblock)


    def forward(self, x):
        for subblock in self.subblocks:
            x = x +  subblock(x)
        return x

class MRF(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple = (3, 7, 11),
        dilations: tuple = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        ),
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert len(kernel_sizes) == len(dilations) > 0

        self.blocks = nn.ModuleList([
            ResBlock(
                channels=channels, 
                kernel_size=ks, 
                dilations=ds,  
                negative_slope=negative_slope
            )
            for ds, ks in zip(dilations, kernel_sizes)
        ])

    def forward(self, x):
        out = torch.zeros_like(x)
        for block in self.blocks:
            out = out + block(x)
        return out / len(self.blocks)

class Generator(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        initial_channels: int = 512,
        upsample_rates: tuple = (8, 8, 2, 2),
        upsample_kernel_sizes: tuple = (16, 16, 4, 4),
        resblock_kernel_sizes: tuple = (3, 7, 11),
        resblock_dilations: tuple = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        ),
        negative_slope: float = 0.1,
    ):
        super().__init__()
        assert len(upsample_rates) == len(upsample_kernel_sizes) > 0
        assert initial_channels % (2 ** len(upsample_rates)) == 0

        self.conv_pre = weight_norm(nn.Conv1d(n_mels, initial_channels, kernel_size=7, padding=3))
        self.upsample_blocks = nn.ModuleList()
    
        for i, (kernel_size, stride) in enumerate(zip(upsample_kernel_sizes, upsample_rates)):
            assert stride > 0
            assert kernel_size >= stride
            assert (kernel_size - stride) % 2 == 0

            in_channels = initial_channels // (2 ** i)
            out_channels = in_channels // 2
            padding = (kernel_size - stride) // 2

            block = nn.Sequential(
                nn.LeakyReLU(negative_slope),
                weight_norm(
                    nn.ConvTranspose1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                    )
                ),
                MRF(
                    out_channels, 
                    resblock_kernel_sizes,
                    resblock_dilations,
                    negative_slope,
                ),
            )
            self.upsample_blocks.append(block)

        in_channels = initial_channels // (2 ** len(self.upsample_blocks))
        self.post = nn.Sequential(
            nn.LeakyReLU(negative_slope=0.01),
            weight_norm(nn.Conv1d(in_channels, 1, kernel_size=7, padding=3)),
            nn.Tanh(),
        )

    def forward(self, mel):
        out = self.conv_pre(mel)
        
        for block in self.upsample_blocks:
            out = block(out)

        out = self.post(out)
        
        return out

if __name__ == "__main__":
    generator = Generator()

    mel = torch.randn(2, 80, 32)
    audio = generator(mel)

    assert audio.shape == (2, 1, 8192)
    assert torch.isfinite(audio).all()
    assert audio.abs().max() <= 1

    audio.mean().backward()

    assert all(
        p.grad is not None
        for p in generator.parameters()
    )
    n_params = sum(p.numel() for p in generator.parameters())
    print(f"{n_params / 1e6:.3f} M")