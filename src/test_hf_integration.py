#!/usr/bin/env python3
"""
Test HuggingFace dataset integration.

This script tests loading and training on a small HuggingFace dataset.
"""

import torch
from pathlib import Path
import tempfile

from .vqvae import VQVAE
from .trainer import Trainer, create_default_config
from .data_loader import create_data_loaders, load_huggingface_dataset


def test_huggingface_integration():
    """Test HuggingFace dataset loading and training."""
    print("=== Testing HuggingFace Dataset Integration ===\n")

    try:
        # Test loading a small public dataset
        # Using a small test dataset that should have images
        dataset_id = "zh-plus/tiny-imagenet"  # Small ImageNet subset
        image_column = "image"

        print(f"Testing with dataset: {dataset_id}")

        # Load dataset
        dataset = load_huggingface_dataset(
            dataset_id, image_column, split="train", streaming=False
        )

        # Take a small subset for testing
        small_dataset = dataset.select(range(min(100, len(dataset))))

        print(f"Using subset of {len(small_dataset)} samples for testing")

        # Create dataset objects directly
        from .data_loader import HuggingFaceImageDataset

        train_dataset = HuggingFaceImageDataset(
            small_dataset, image_column, augment=True
        )
        val_dataset = HuggingFaceImageDataset(
            small_dataset, image_column, augment=False
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=4, shuffle=True, num_workers=0
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=4, shuffle=False, num_workers=0
        )

        # Override with our small dataset
        from .data_loader import HuggingFaceImageDataset

        train_dataset = HuggingFaceImageDataset(
            small_dataset, image_column, augment=True
        )
        val_dataset = HuggingFaceImageDataset(
            small_dataset, image_column, augment=False
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=4, shuffle=True, num_workers=0
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=4, shuffle=False, num_workers=0
        )

        print(f"Created data loaders with {len(train_dataset)} training samples")

        # Test model creation
        print("\n1. Testing model creation...")
        model = VQVAE()
        print("✓ Model created successfully")

        # Test forward pass
        print("\n2. Testing forward pass...")
        x = next(iter(train_loader))
        x_recon, indices, vq_loss = model(x)

        print(f"✓ Input shape: {x.shape}")
        print(f"✓ Reconstructed shape: {x_recon.shape}")
        print(f"✓ Token indices shape: {indices.shape}")

        # Test training step
        print("\n3. Testing training...")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = torch.nn.MSELoss()

        model.train()
        optimizer.zero_grad()

        x_recon, indices, vq_loss = model(x)
        recon_loss = criterion(x_recon, x)
        total_loss = recon_loss + vq_loss

        total_loss.backward()
        optimizer.step()

        print("✓ Training step completed successfully")
        print(".4f")
        print(".4f")

        print("\n=== HuggingFace Integration Test Passed! ===")
        print("You can now train on HuggingFace datasets using:")
        print("python src/train.py --hf_dataset user/repo-name --hf_image_column image")

    except Exception as e:
        print(f"\n❌ HuggingFace integration test failed: {e}")
        print("This might be due to network issues or dataset availability.")
        print("Try with a different dataset or check your internet connection.")
        raise


if __name__ == "__main__":
    test_huggingface_integration()
