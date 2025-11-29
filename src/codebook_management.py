import torch
import torch.nn as nn


class VQVAEWithCodebookManagement(nn.Module):
    """
    VQVAE with enhanced codebook management to prevent collapse.

    Includes EMA updates, unused entry reset, and monitoring.
    """

    def __init__(self, base_model, reset_threshold=0.1, reset_interval=1000):
        super().__init__()

        self.base_model = base_model
        self.reset_threshold = reset_threshold  # Reset if usage below this
        self.reset_interval = reset_interval  # Check every N steps
        self.step_counter = 0

        # Track codebook usage over time
        self.register_buffer(
            "codebook_usage_count", torch.zeros(base_model.vq_layer.num_embeddings)
        )

    def forward(self, x):
        # Standard forward pass
        x_recon, indices, vq_loss = self.base_model(x)

        # Periodic codebook management
        self.step_counter += 1
        if self.step_counter % self.reset_interval == 0:
            self._manage_codebook()

        return x_recon, indices, vq_loss

    def _manage_codebook(self):
        """Manage codebook to prevent collapse."""
        with torch.no_grad():
            # Get current usage
            usage = self.codebook_usage_count / self.codebook_usage_count.sum()

            # Find unused entries
            unused_mask = usage < self.reset_threshold

            if unused_mask.any():
                print(f"Resetting {unused_mask.sum().item()} unused codebook entries")

                # Reset unused entries to random encoder outputs
                # Get a batch of random inputs to generate reset values
                dummy_input = torch.randn(
                    4, 3, 1024, 1024, device=self.base_model.encoder[0].weight.device
                )
                with torch.no_grad():
                    z = self.base_model.encoder(dummy_input)
                    # Flatten and get random samples
                    z_flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
                    random_indices = torch.randperm(z_flat.shape[0])[
                        : unused_mask.sum()
                    ]
                    reset_values = z_flat[random_indices]

                # Update codebook entries
                unused_indices = torch.where(unused_mask)[0]
                self.base_model.vq_layer.embedding.weight.data[unused_indices] = (
                    reset_values
                )

                # Reset EMA for these entries
                if hasattr(self.base_model.vq_layer, "ema_w"):
                    self.base_model.vq_layer.ema_w[unused_indices] = reset_values
                    self.base_model.vq_layer.ema_cluster_size[unused_indices] = 0

            # Reset usage counter
            self.codebook_usage_count.zero_()

    def update_usage_stats(self, indices):
        """Update codebook usage statistics."""
        unique_indices = torch.unique(indices)
        self.codebook_usage_count[unique_indices] += 1

    def get_codebook_stats(self):
        """Get detailed codebook statistics."""
        usage = self.codebook_usage_count / (self.codebook_usage_count.sum() + 1e-8)

        return {
            "total_entries": self.base_model.vq_layer.num_embeddings,
            "used_entries": (usage > 0).sum().item(),
            "usage_ratio": (usage > 0).float().mean().item(),
            "max_usage": usage.max().item(),
            "min_usage": usage.min().item(),
            "avg_usage": usage.mean().item(),
        }

    # Delegate other methods to base model
    def encode(self, x):
        indices = self.base_model.encode(x)
        self.update_usage_stats(indices)
        return indices

    def decode(self, indices):
        return self.base_model.decode(indices)

    def get_num_tokens(self):
        return self.base_model.get_num_tokens()

    def get_codebook_usage(self, indices):
        return self.base_model.get_codebook_usage(indices)


# Enhanced trainer with codebook monitoring
class TrainerWithCodebookManagement:
    """
    Extended trainer that monitors and manages codebook health.
    """

    def __init__(self, model, *args, **kwargs):
        # Wrap model with codebook management
        self.model = VQVAEWithCodebookManagement(model)
        self.base_trainer = Trainer(self.model, *args, **kwargs)

        # Copy important attributes
        for attr in ["device", "step", "best_val_loss", "output_dir", "config"]:
            setattr(self, attr, getattr(self.base_trainer, attr))

    def train_step(self, batch):
        return self.base_trainer.train_step(batch)

    def validate(self):
        metrics = self.base_trainer.validate()

        # Add codebook stats
        codebook_stats = self.model.get_codebook_stats()
        metrics.update({f"codebook_{k}": v for k, v in codebook_stats.items()})

        return metrics

    def save_checkpoint(self, filename):
        self.base_trainer.save_checkpoint(filename)

    def load_checkpoint(self, checkpoint_path):
        self.base_trainer.load_checkpoint(checkpoint_path)

    def generate_samples(self, num_samples=4):
        self.base_trainer.generate_samples(num_samples)

    def train(self):
        self.base_trainer.train()


# Utility functions for codebook analysis
def analyze_codebook(checkpoint_path, save_path=None):
    """
    Analyze codebook from a saved checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        save_path: Optional path to save analysis results
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    from .vqvae import VQVAE

    config = checkpoint.get("config", {})
    model = VQVAE(
        in_channels=3,
        embedding_dim=config.get("embedding_dim", 256),
        num_embeddings=config.get("num_embeddings", 8192),
        commitment_cost=config.get("commitment_cost", 0.25),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Analyze codebook
    embeddings = model.vq_layer.embedding.weight.data.cpu().numpy()

    # Compute pairwise distances
    from scipy.spatial.distance import pdist

    distances = pdist(embeddings)
    avg_distance = distances.mean()
    min_distance = distances.min()
    max_distance = distances.max()

    # Check for collapsed entries (very close embeddings)
    collapsed_threshold = 0.1
    collapsed_pairs = (distances < collapsed_threshold).sum()

    analysis = {
        "num_embeddings": len(embeddings),
        "embedding_dim": embeddings.shape[1],
        "avg_pairwise_distance": avg_distance,
        "min_pairwise_distance": min_distance,
        "max_pairwise_distance": max_distance,
        "collapsed_pairs": collapsed_pairs,
        "collapse_ratio": collapsed_pairs / len(distances),
    }

    print("Codebook Analysis:")
    for key, value in analysis.items():
        print(f"  {key}: {value:.4f}")

    if save_path:
        import json

        with open(save_path, "w") as f:
            json.dump(analysis, f, indent=2)

    return analysis


# Test codebook management
if __name__ == "__main__":
    from .vqvae import VQVAE

    # Create base model
    base_model = VQVAE()

    # Wrap with codebook management
    managed_model = VQVAEWithCodebookManagement(base_model)

    print("VQVAE with codebook management created successfully")
    print(f"Codebook size: {managed_model.base_model.vq_layer.num_embeddings}")
    print(f"Reset threshold: {managed_model.reset_threshold}")
    print(f"Reset interval: {managed_model.reset_interval}")
