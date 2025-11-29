import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Vector Quantization layer for VQVAE.

    Discretizes continuous features into discrete tokens using a learnable codebook.
    """

    def __init__(self, num_embeddings=8192, embedding_dim=256, commitment_cost=0.25):
        """
        Args:
            num_embeddings: Number of codebook entries (vocabulary size)
            embedding_dim: Dimension of each codebook entry
            commitment_cost: Weight for commitment loss
        """
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        # Learnable codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, inputs):
        """
        Args:
            inputs: Tensor of shape (batch_size, embedding_dim, height, width)

        Returns:
            quantized: Quantized features (same shape as inputs)
            indices: Token indices (batch_size, height, width)
            loss: VQ loss (commitment + codebook loss)
        """
        # Flatten spatial dimensions
        input_shape = inputs.shape
        flat_inputs = inputs.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        flat_inputs = flat_inputs.view(-1, self.embedding_dim)  # (B*H*W, C)

        # Compute distances to codebook entries
        distances = (
            torch.sum(flat_inputs**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.matmul(flat_inputs, self.embedding.weight.t())
        )

        # Find nearest codebook entries
        encoding_indices = torch.argmin(distances, dim=1)  # (B*H*W,)

        # Quantize inputs
        quantized = self.embedding(encoding_indices)  # (B*H*W, C)

        # Reshape back to spatial dimensions
        quantized = quantized.view(input_shape)  # (B, C, H, W)

        # Straight-through estimator: use quantized for forward pass, but gradients flow through inputs
        quantized = inputs + (quantized - inputs).detach()

        # Compute losses
        # Commitment loss: ||z - sg[e]||^2
        commitment_loss = F.mse_loss(quantized.detach(), inputs)

        # Codebook loss: ||sg[z] - e||^2
        codebook_loss = F.mse_loss(quantized, inputs.detach())

        loss = self.commitment_cost * commitment_loss + codebook_loss

        # Reshape indices back to spatial grid
        indices = encoding_indices.view(input_shape[0], input_shape[2], input_shape[3])

        return quantized, indices, loss

    def get_codebook_usage(self, indices):
        """Compute codebook usage statistics."""
        unique_indices = torch.unique(indices)
        usage_ratio = len(unique_indices) / self.num_embeddings
        return usage_ratio.item(), len(unique_indices)


class VectorQuantizerEMA(nn.Module):
    """
    Vector Quantizer with Exponential Moving Average updates to prevent codebook collapse.
    """

    def __init__(
        self,
        num_embeddings=8192,
        embedding_dim=256,
        commitment_cost=0.25,
        decay=0.99,
        epsilon=1e-5,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        # Learnable codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

        # EMA variables
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", torch.zeros(num_embeddings, embedding_dim))

        self.reset_ema()

    def reset_ema(self):
        """Reset EMA variables."""
        self.ema_cluster_size.fill_(self.decay * self.epsilon)
        self.ema_w.fill_(0)

    def forward(self, inputs):
        """
        Args:
            inputs: Tensor of shape (batch_size, embedding_dim, height, width)

        Returns:
            quantized: Quantized features (same shape as inputs)
            indices: Token indices (batch_size, height, width)
            loss: VQ loss (commitment loss only, codebook updated via EMA)
        """
        # Flatten spatial dimensions
        input_shape = inputs.shape
        flat_inputs = inputs.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        flat_inputs = flat_inputs.view(-1, self.embedding_dim)  # (B*H*W, C)

        # Compute distances
        distances = (
            torch.sum(flat_inputs**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.matmul(flat_inputs, self.embedding.weight.t())
        )

        # Find nearest codebook entries
        encoding_indices = torch.argmin(distances, dim=1)  # (B*H*W,)

        # Quantize
        quantized = self.embedding(encoding_indices)  # (B*H*W, C)
        quantized = quantized.view(input_shape)  # (B, C, H, W)

        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()

        # Commitment loss only (codebook updated via EMA)
        commitment_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self.commitment_cost * commitment_loss

        # Update EMA (only during training)
        if self.training:
            self.update_ema(flat_inputs, encoding_indices)

        # Reshape indices
        indices = encoding_indices.view(input_shape[0], input_shape[2], input_shape[3])

        return quantized, indices, loss

    def update_ema(self, flat_inputs, encoding_indices):
        """Update codebook using exponential moving averages."""
        with torch.no_grad():
            # Compute cluster sizes and sums
            encodings = F.one_hot(encoding_indices, self.num_embeddings).float()
            cluster_size = encodings.sum(dim=0)  # (num_embeddings,)
            cluster_sum = torch.matmul(
                encodings.t(), flat_inputs
            )  # (num_embeddings, embedding_dim)

            # Update EMA variables
            self.ema_cluster_size = (
                self.decay * self.ema_cluster_size + (1 - self.decay) * cluster_size
            )
            self.ema_w = self.decay * self.ema_w + (1 - self.decay) * cluster_sum

            # Update codebook
            n = self.ema_cluster_size.sum()
            weights = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon)
                * n
            )
            self.embedding.weight.data = self.ema_w / weights.unsqueeze(1)


# Test the VQ layer
if __name__ == "__main__":
    vq = VectorQuantizerEMA()
    x = torch.randn(2, 256, 35, 40)  # Batch of 2, 35x40 features
    quantized, indices, loss = vq(x)

    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {quantized.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"Loss: {loss.item():.4f}")

    usage_ratio, unique_count = vq.get_codebook_usage(indices)
    print(
        f"Codebook usage: {usage_ratio:.2%} ({unique_count}/{vq.num_embeddings} entries)"
    )

    # Count parameters
    total_params = sum(p.numel() for p in vq.parameters())
    print(f"Total parameters: {total_params:,}")
