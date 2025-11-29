import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Convolutional encoder that downsamples 1024x1024x3 to 35x40x256."""

    def __init__(
        self, in_channels=3, hidden_dims=[64, 128, 256, 256, 256, 256], out_channels=256
    ):
        super().__init__()

        # Encoder layers
        layers = []

        # Input layer: 1024x1024x3 -> 512x512x64
        layers.append(
            nn.Conv2d(in_channels, hidden_dims[0], kernel_size=7, stride=2, padding=3)
        )
        layers.append(nn.BatchNorm2d(hidden_dims[0]))
        layers.append(nn.ReLU(inplace=True))

        # Hidden layers with downsampling
        current_dim = hidden_dims[0]
        for i, dim in enumerate(hidden_dims[1:]):
            # Add residual connection for layers after the first downsampling
            if i >= 2:  # After 256x256 -> 128x128 transition
                layers.append(ResidualBlock(current_dim, dim, stride=2))
            else:
                layers.append(
                    nn.Conv2d(current_dim, dim, kernel_size=3, stride=2, padding=1)
                )
                layers.append(nn.BatchNorm2d(dim))
                layers.append(nn.ReLU(inplace=True))
            current_dim = dim

        # Final adaptive pooling to get exactly 35x40
        # From 64x64 -> 35x40 (approximately 1.8x downsampling)
        layers.append(nn.AdaptiveAvgPool2d((35, 40)))

        # Final convolution to get desired channel dimension
        layers.append(nn.Conv2d(current_dim, out_channels, kernel_size=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)


class ResidualBlock(nn.Module):
    """Residual block for better gradient flow in deeper networks."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.relu(out)

        return out


# Test the encoder
if __name__ == "__main__":
    encoder = Encoder()
    x = torch.randn(1, 3, 1024, 1024)
    out = encoder(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: torch.Size([1, 256, 35, 40])")

    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"Total parameters: {total_params:,}")
