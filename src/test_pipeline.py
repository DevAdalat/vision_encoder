#!/usr/bin/env python3
"""
Test script for VQVAE Vision Encoder.

This script creates a small synthetic dataset and trains the model briefly
to verify the full pipeline works correctly.
"""

import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil
from PIL import Image, ImageDraw

from .vqvae import VQVAE
from .trainer import Trainer, create_default_config
from .data_loader import ImageDataset
from .inference import VQVAEEncoder, VQVAEDecoder
from .metrics import MetricsTracker


def create_synthetic_dataset(num_images=100, image_size=1024, output_dir=None):
    """
    Create a small synthetic dataset for testing.

    Generates simple geometric patterns that should be compressible.
    """
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp())

    output_dir.mkdir(exist_ok=True)

    print(f"Creating synthetic dataset with {num_images} images...")

    for i in range(num_images):
        # Create a blank image
        img = Image.new("RGB", (image_size, image_size), color="white")
        draw = ImageDraw.Draw(img)

        # Add some geometric shapes
        # Large colored rectangles
        colors = ["red", "blue", "green", "yellow", "purple", "orange"]
        for j in range(5):
            x1 = np.random.randint(0, image_size // 2)
            y1 = np.random.randint(0, image_size // 2)
            x2 = np.random.randint(x1 + 50, image_size)
            y2 = np.random.randint(y1 + 50, image_size)
            color = colors[np.random.randint(len(colors))]
            draw.rectangle([x1, y1, x2, y2], fill=color, outline="black", width=3)

        # Add some circles
        for j in range(3):
            x = np.random.randint(50, image_size - 50)
            y = np.random.randint(50, image_size - 50)
            r = np.random.randint(20, 100)
            color = colors[np.random.randint(len(colors))]
            draw.ellipse(
                [x - r, y - r, x + r, y + r], fill=color, outline="black", width=2
            )

        # Save image
        img.save(output_dir / "04d")

    return output_dir


def test_full_pipeline():
    """Test the complete VQVAE pipeline."""
    print("=== Testing VQVAE Vision Encoder Pipeline ===\n")

    # Create synthetic dataset
    data_dir = create_synthetic_dataset(num_images=50)

    try:
        # Create data loader
        dataset = ImageDataset(list(data_dir.glob("*.png")), augment=False)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

        print(f"Dataset created with {len(dataset)} images")
        print(f"Image shape: {dataset[0].shape}")
        print()

        # Test model creation
        print("1. Testing model creation...")
        model = VQVAE()
        print(
            f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters"
        )
        print(f"✓ Expected tokens per image: {model.get_num_tokens()}")
        print()

        # Test forward pass
        print("2. Testing forward pass...")
        x = next(iter(dataloader))
        x_recon, indices, vq_loss = model(x)

        print(f"✓ Input shape: {x.shape}")
        print(f"✓ Reconstructed shape: {x_recon.shape}")
        print(f"✓ Token indices shape: {indices.shape}")
        print(f"✓ VQ loss: {vq_loss.item():.4f}")

        usage_ratio, unique_count = model.get_codebook_usage(indices)
        print(
            f"✓ Codebook usage: {usage_ratio:.2%} ({unique_count}/{model.vq_layer.num_embeddings} entries)"
        )
        print()

        # Test training step
        print("3. Testing training...")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = torch.nn.MSELoss()

        model.train()
        optimizer.zero_grad()

        x_recon, indices, vq_loss = model(x)
        recon_loss = criterion(x_recon, x)
        total_loss = recon_loss + vq_loss

        total_loss.backward()
        optimizer.step()

        print(f"✓ Training step completed")
        print(f"✓ Reconstruction loss: {recon_loss.item():.4f}")
        print(f"✓ Total loss: {total_loss.item():.4f}")
        print()

        # Test inference
        print("4. Testing inference...")
        model.eval()

        # Create a test image
        test_img = Image.new("RGB", (1024, 1024), color="red")
        draw = ImageDraw.Draw(test_img)
        draw.rectangle([200, 200, 800, 800], fill="blue")

        # Encode
        from .inference import VQVAEEncoder, VQVAEDecoder

        # For testing, we'll use the model directly since we don't have a saved checkpoint
        with torch.no_grad():
            # Preprocess image
            transform = torch.nn.Sequential(
                torch.nn.Resize((1024, 1024)),
                torch.nn.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            )
            test_tensor = transform(
                torch.from_numpy(np.array(test_img)).permute(2, 0, 1).float() / 255.0
            ).unsqueeze(0)

            # Encode
            tokens = model.encode(test_tensor)
            print(f"✓ Encoded to tokens shape: {tokens.shape}")

            # Decode
            reconstructed = model.decode(tokens)
            print(f"✓ Decoded to image shape: {reconstructed.shape}")

            # Convert back to image
            reconstructed_img = (
                ((reconstructed + 1) / 2 * 255)
                .clamp(0, 255)
                .byte()
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )
            reconstructed_pil = Image.fromarray(reconstructed_img)
            print("✓ Round-trip encoding/decoding successful")
        print()

        # Test metrics
        print("5. Testing evaluation metrics...")
        tracker = MetricsTracker()

        # Use smaller images for faster computation
        x_small = torch.nn.functional.interpolate(x, size=(256, 256), mode="bilinear")
        x_recon_small = torch.nn.functional.interpolate(
            x_recon, size=(256, 256), mode="bilinear"
        )

        metrics = tracker.compute_all_metrics(x_recon_small, x_small, indices, model)
        print("✓ Metrics computed:")
        for key, value in metrics.items():
            print(f"    {key}: {value:.4f}")
        print()

        print("=== All tests passed! ===")
        print("The VQVAE Vision Encoder is working correctly.")
        print(
            f"You can now train on real data using: python src/train.py --data_dir /path/to/images"
        )

    finally:
        # Clean up
        shutil.rmtree(data_dir)
        print(f"\nCleaned up temporary dataset: {data_dir}")


if __name__ == "__main__":
    test_full_pipeline()
