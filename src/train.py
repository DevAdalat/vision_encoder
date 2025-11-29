#!/usr/bin/env python3
"""
Main training script for VQVAE Vision Encoder.

Usage:
    python src/train.py --data_dir /path/to/images --output_dir ./outputs

Optional arguments:
    --config config.json          # Custom config file
    --batch_size 16               # Training batch size
    --max_steps 200000           # Maximum training steps
"""

import argparse
import json
import os
from pathlib import Path
import torch

from .vqvae import VQVAE
from .trainer import Trainer, create_default_config
from .data_loader import create_data_loaders


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train VQVAE Vision Encoder")

    # Data source arguments (one required)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--data_dir", type=str, help="Directory containing training images"
    )
    data_group.add_argument(
        "--hf_dataset", type=str, help="HuggingFace dataset ID (user/repo format)"
    )

    # Optional arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to custom config JSON file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Training batch size (overrides config)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum training steps (overrides config)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of data loading workers"
    )
    parser.add_argument(
        "--hf_image_column",
        type=str,
        default="image",
        help="Column name containing images in HuggingFace dataset (default: image)",
    )
    parser.add_argument(
        "--hf_split",
        type=str,
        default="train",
        help="HuggingFace dataset split to use (default: train)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for large HuggingFace datasets",
    )

    return parser.parse_args()


def load_config(args):
    """Load training configuration."""
    # Start with default config
    config = create_default_config()

    # Override with custom config file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            custom_config = json.load(f)
        config.update(custom_config)

    # Override with command line arguments
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps

    # Set output directory
    config["output_dir"] = args.output_dir

    # Add data directory to config
    if hasattr(args, "data_dir") and args.data_dir:
        config["data_dir"] = args.data_dir
    elif hasattr(args, "hf_dataset") and args.hf_dataset:
        config["hf_dataset"] = args.hf_dataset
        config["hf_image_column"] = getattr(args, "hf_image_column", "image")
        config["hf_split"] = getattr(args, "hf_split", "train")
        config["streaming"] = getattr(args, "streaming", False)

    return config


def main():
    """Main training function."""
    args = parse_args()

    # Load configuration
    config = load_config(args)
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()

    # Create data loaders based on data source
    if hasattr(args, "data_dir") and args.data_dir:
        # Local directory
        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            raise ValueError(f"Data directory {data_dir} does not exist")

        print(f"Loading data from local directory: {data_dir}")
        train_loader, val_loader = create_data_loaders(
            data_dir=str(data_dir),
            batch_size=config["batch_size"],
            num_workers=args.num_workers,
            augment=True,
        )
    elif hasattr(args, "hf_dataset") and args.hf_dataset:
        # HuggingFace dataset
        print(f"Loading data from HuggingFace dataset: {args.hf_dataset}")
        train_loader, val_loader = create_data_loaders(
            hf_dataset_id=args.hf_dataset,
            hf_image_column=getattr(args, "hf_image_column", "image"),
            hf_split=getattr(args, "hf_split", "train"),
            batch_size=config["batch_size"],
            num_workers=args.num_workers,
            augment=True,
            streaming=getattr(args, "streaming", False),
        )
    else:
        raise ValueError("Must specify either --data_dir or --hf_dataset")

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print()

    # Create model
    print("Creating VQVAE model...")
    model = VQVAE(
        in_channels=3, embedding_dim=256, num_embeddings=8192, commitment_cost=0.25
    )

    # Add model config to config dict
    config["num_embeddings"] = 8192
    config["embedding_dim"] = 256
    config["commitment_cost"] = 0.25

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print()

    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, config)

    # Resume from checkpoint if provided
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer.save_checkpoint("interrupted_checkpoint.pt")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        print("Saving emergency checkpoint...")
        trainer.save_checkpoint("emergency_checkpoint.pt")
        raise

    print("Training completed successfully!")


if __name__ == "__main__":
    main()
