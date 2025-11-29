import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader
import os
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

from .vqvae import VQVAE
from .losses import VQLoss, compute_psnr, compute_ssim
from .data_loader import create_data_loaders


class Trainer:
    """
    Trainer class for VQVAE model training.
    """

    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
            betas=(0.9, 0.999),
        )

        # Setup learning rate scheduler
        warmup_steps = config["warmup_steps"]
        total_steps = config["max_steps"]

        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=total_steps - warmup_steps
        )
        self.warmup_scheduler = LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )

        # Setup loss function
        self.criterion = VQLoss(
            perceptual_weight=config.get("perceptual_weight", 0.1),
            use_perceptual=config.get("use_perceptual", True),
        )

        # Training state
        self.step = 0
        self.best_val_loss = float("inf")

        # Create output directories
        self.output_dir = Path(config["output_dir"])
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"
        self.sample_dir = self.output_dir / "samples"

        for dir_path in [self.checkpoint_dir, self.log_dir, self.sample_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Save config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)

    def train_step(self, batch):
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()

        x = batch.to(self.device)

        # Forward pass
        x_recon, indices, vq_loss = self.model(x)

        # Compute loss
        loss, loss_dict = self.criterion(x_recon, x_target=x, vq_loss=vq_loss)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["grad_clip"]
        )

        # Optimizer step
        self.optimizer.step()

        # Update learning rate
        if self.step < self.config["warmup_steps"]:
            self.warmup_scheduler.step()
        else:
            self.scheduler.step()

        self.step += 1

        return loss_dict

    def validate(self):
        """Validation step."""
        self.model.eval()
        total_loss = 0
        total_psnr = 0
        total_ssim = 0
        total_codebook_usage = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                x = batch.to(self.device)

                # Forward pass
                x_recon, indices, vq_loss = self.model(x)

                # Compute losses
                loss, loss_dict = self.criterion(x_recon, x_target=x, vq_loss=vq_loss)
                total_loss += loss.item()

                # Compute metrics (on smaller images for speed)
                x_small = torch.nn.functional.interpolate(
                    x, size=(256, 256), mode="bilinear"
                )
                x_recon_small = torch.nn.functional.interpolate(
                    x_recon, size=(256, 256), mode="bilinear"
                )

                psnr_val = compute_psnr(x_recon_small, x_small)
                ssim_val = compute_ssim(x_recon_small, x_small)
                usage_ratio, _ = self.model.get_codebook_usage(indices)

                total_psnr += psnr_val
                total_ssim += ssim_val
                total_codebook_usage += usage_ratio

                num_batches += 1

        avg_loss = total_loss / num_batches
        avg_psnr = total_psnr / num_batches
        avg_ssim = total_ssim / num_batches
        avg_usage = total_codebook_usage / num_batches

        metrics = {
            "val_loss": avg_loss,
            "val_psnr": avg_psnr,
            "val_ssim": avg_ssim,
            "codebook_usage": avg_usage,
        }

        return metrics

    def save_checkpoint(self, filename):
        """Save model checkpoint."""
        checkpoint = {
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "warmup_scheduler_state_dict": self.warmup_scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        torch.save(checkpoint, self.checkpoint_dir / filename)

    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.warmup_scheduler.load_state_dict(checkpoint["warmup_scheduler_state_dict"])
        self.step = checkpoint["step"]
        self.best_val_loss = checkpoint["best_val_loss"]

    def generate_samples(self, num_samples=4):
        """Generate sample reconstructions for visualization."""
        self.model.eval()

        with torch.no_grad():
            # Get a batch from validation set
            batch = next(iter(self.val_loader))
            x = batch[:num_samples].to(self.device)

            # Reconstruct
            x_recon, _, _ = self.model(x)

            # Convert from [-1, 1] to [0, 1] for plotting
            x = (x + 1) / 2
            x_recon = (x_recon + 1) / 2

            # Create comparison plot
            fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))

            for i in range(num_samples):
                # Original
                axes[i, 0].imshow(x[i].permute(1, 2, 0).cpu().numpy())
                axes[i, 0].set_title(f"Original {i + 1}")
                axes[i, 0].axis("off")

                # Reconstruction
                axes[i, 1].imshow(x_recon[i].permute(1, 2, 0).cpu().numpy())
                axes[i, 1].set_title(f"Reconstruction {i + 1}")
                axes[i, 1].axis("off")

            plt.tight_layout()
            plt.savefig(
                self.sample_dir / f"samples_step_{self.step}.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config['max_steps']} steps...")

        # Initialize logs
        train_logs = []
        val_logs = []

        # Training loop
        with tqdm(total=self.config["max_steps"], initial=self.step) as pbar:
            while self.step < self.config["max_steps"]:
                # Training step
                for batch in self.train_loader:
                    train_loss_dict = self.train_step(batch)

                    # Update progress bar
                    pbar.set_postfix(
                        {
                            "step": self.step,
                            "train_loss": f"{train_loss_dict['total_loss']:.4f}",
                            "lr": f"{self.optimizer.param_groups[0]['lr']:.6f}",
                        }
                    )
                    pbar.update(1)

                    # Log training metrics
                    train_logs.append(
                        {
                            "step": self.step,
                            **train_loss_dict,
                            "lr": self.optimizer.param_groups[0]["lr"],
                        }
                    )

                    # Validation and checkpointing
                    if self.step % self.config["val_freq"] == 0:
                        val_metrics = self.validate()
                        val_logs.append({"step": self.step, **val_metrics})

                        print(f"\nValidation at step {self.step}:")
                        for key, value in val_metrics.items():
                            print(f"  {key}: {value:.4f}")

                        # Save best model
                        if val_metrics["val_loss"] < self.best_val_loss:
                            self.best_val_loss = val_metrics["val_loss"]
                            self.save_checkpoint("best_model.pt")
                            print("  Saved best model!")

                        # Generate samples
                        if self.step % self.config["sample_freq"] == 0:
                            self.generate_samples()

                    # Regular checkpointing
                    if self.step % self.config["checkpoint_freq"] == 0:
                        self.save_checkpoint(f"checkpoint_step_{self.step}.pt")

                    if self.step >= self.config["max_steps"]:
                        break

        # Save final model and logs
        self.save_checkpoint("final_model.pt")

        # Save logs
        with open(self.log_dir / "train_logs.json", "w") as f:
            json.dump(train_logs, f, indent=2)

        with open(self.log_dir / "val_logs.json", "w") as f:
            json.dump(val_logs, f, indent=2)

        print("Training completed!")


def create_default_config():
    """Create default training configuration."""
    return {
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "warmup_steps": 10000,
        "max_steps": 200000,
        "batch_size": 16,
        "val_freq": 5000,
        "checkpoint_freq": 25000,
        "sample_freq": 10000,
        "output_dir": "./outputs",
        "perceptual_weight": 0.1,
        "use_perceptual": True,
    }
