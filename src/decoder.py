import torch
import torch.nn as nn
import torch.nn.functional as F


class Decoder(nn.Module):
    """Convolutional decoder that upsamples 35x40x256 to 1024x1024x3."""

    def __init__(
        self, in_channels=256, hidden_dims=[256, 256, 256, 128, 64, 32], out_channels=3
    ):
        super().__init__()

        # Decoder layers (reverse of encoder)
        layers = []

        # Initial convolution to adjust channels
        layers.append(
            nn.Conv2d(in_channels, hidden_dims[0], kernel_size=3, stride=1, padding=1)
        )
        layers.append(nn.BatchNorm2d(hidden_dims[0]))
        layers.append(nn.ReLU(inplace=True))

        current_dim = hidden_dims[0]

        # Upsampling layers
        for i, dim in enumerate(hidden_dims[1:], 1):
            # Determine if we need residual connection
            use_residual = i >= 2  # Add residuals for deeper layers

            if use_residual:
                layers.append(ResidualUpsampleBlock(current_dim, dim))
            else:
                # Standard upsampling + conv
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                layers.append(
                    nn.Conv2d(current_dim, dim, kernel_size=3, stride=1, padding=1)
                )
                layers.append(nn.BatchNorm2d(dim))
                layers.append(nn.ReLU(inplace=True))

            current_dim = dim

        # Final upsampling to reach 1024x1024
        # From current size (after 5 upsamplings: 35*32 = 1120, close to 1024)
        # We'll use adaptive pooling or final upsampling
        layers.append(
            nn.Upsample(size=(1024, 1024), mode="bilinear", align_corners=False)
        )

        # Final convolution to RGB channels
        layers.append(
            nn.Conv2d(current_dim, out_channels, kernel_size=7, stride=1, padding=3)
        )
        # Note: No activation here - will use Tanh in the full model

        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.decoder(x)


class ResidualUpsampleBlock(nn.Module):
    """Residual block with upsampling for better gradient flow."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Main path
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                self.upsample,
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Sequential(self.upsample, nn.Identity())

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.upsample(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.relu(out)

        return out


# Test the decoder
if __name__ == "__main__":
    decoder = Decoder()
    x = torch.randn(1, 256, 35, 40)
    out = decoder(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: torch.Size([1, 3, 1024, 1024])")

    # Count parameters
    total_params = sum(p.numel() for p in decoder.parameters())
    print(f"Total parameters: {total_params:,}")
