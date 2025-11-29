import torch
import torch.nn as nn
from .encoder import Encoder
from .decoder import Decoder
from .vq_layer import VectorQuantizerEMA


class VQVAE(nn.Module):
    """
    Vector Quantized Variational Autoencoder for image compression.

    Compresses 1024x1024 RGB images into 1400 discrete tokens.
    """

    def __init__(
        self,
        in_channels=3,
        hidden_dims_enc=[64, 128, 256, 256, 256, 256],
        hidden_dims_dec=[256, 256, 256, 128, 64, 32],
        embedding_dim=256,
        num_embeddings=8192,
        commitment_cost=0.25,
    ):
        super().__init__()

        self.encoder = Encoder(in_channels, hidden_dims_enc, embedding_dim)
        self.decoder = Decoder(embedding_dim, hidden_dims_dec, in_channels)
        self.vq_layer = VectorQuantizerEMA(
            num_embeddings, embedding_dim, commitment_cost
        )

        # Final activation for decoder output
        self.tanh = nn.Tanh()

    def encode(self, x):
        """
        Encode image to discrete tokens.

        Args:
            x: Input image tensor (B, 3, 1024, 1024)

        Returns:
            indices: Token indices (B, 35, 40)
        """
        z = self.encoder(x)
        _, indices, _ = self.vq_layer(z)
        return indices

    def decode(self, indices):
        """
        Decode discrete tokens back to image.

        Args:
            indices: Token indices (B, 35, 40)

        Returns:
            reconstructed: Reconstructed image (B, 3, 1024, 1024)
        """
        # Convert indices to embeddings
        z = self.vq_layer.embedding(indices)  # (B, 35, 40, 256)
        z = z.permute(0, 3, 1, 2).contiguous()  # (B, 256, 35, 40)

        # Decode
        x_recon = self.decoder(z)
        x_recon = self.tanh(x_recon)

        return x_recon

    def forward(self, x):
        """
        Full forward pass: encode -> quantize -> decode

        Args:
            x: Input image tensor (B, 3, 1024, 1024)

        Returns:
            x_recon: Reconstructed image (B, 3, 1024, 1024)
            indices: Token indices (B, 35, 40)
            vq_loss: Vector quantization loss
        """
        # Encode
        z = self.encoder(x)

        # Quantize
        z_quantized, indices, vq_loss = self.vq_layer(z)

        # Decode
        x_recon = self.decoder(z_quantized)
        x_recon = self.tanh(x_recon)

        return x_recon, indices, vq_loss

    def get_codebook_usage(self, indices):
        """Get codebook usage statistics."""
        return self.vq_layer.get_codebook_usage(indices)

    def get_num_tokens(self):
        """Return the number of tokens per image."""
        return 35 * 40  # 1400 tokens


# Test the full VQVAE model
if __name__ == "__main__":
    model = VQVAE()

    # Test forward pass
    x = torch.randn(2, 3, 1024, 1024)
    x_recon, indices, vq_loss = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Reconstructed shape: {x_recon.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"VQ loss: {vq_loss.item():.4f}")
    print(f"Number of tokens: {model.get_num_tokens()}")

    # Test encode/decode separately
    tokens = model.encode(x)
    x_recon2 = model.decode(tokens)
    print(f"Encode/decode shapes match: {torch.allclose(x_recon, x_recon2)}")

    # Codebook usage
    usage_ratio, unique_count = model.get_codebook_usage(indices)
    print(
        f"Codebook usage: {usage_ratio:.2%} ({unique_count}/{model.vq_layer.num_embeddings} entries)"
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Memory usage estimate
    param_memory = total_params * 4 / (1024**2)  # MB (float32)
    print(f"Parameter memory: {param_memory:.1f} MB")
