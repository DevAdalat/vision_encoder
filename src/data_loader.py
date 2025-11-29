import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import os
from pathlib import Path
from datasets import load_dataset
from io import BytesIO


class ImageDataset(Dataset):
    """Dataset for loading and preprocessing images for VQVAE training."""

    def __init__(self, image_paths, image_size=1024, augment=False):
        """
        Args:
            image_paths: List of paths to image files
            image_size: Target image size (square)
            augment: Whether to apply data augmentation
        """
        self.image_paths = image_paths
        self.image_size = image_size

        # Basic transforms
        base_transforms = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # Converts to [0, 1]
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # To [-1, 1]
        ]

        if augment:
            # Add augmentation transforms
            augment_transforms = [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1
                ),
                transforms.RandomRotation(10),
            ]
            self.transform = transforms.Compose(augment_transforms + base_transforms)
        else:
            self.transform = transforms.Compose(base_transforms)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        try:
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a zero tensor as fallback
            return torch.zeros(3, self.image_size, self.image_size)


class HuggingFaceImageDataset(Dataset):
    """Dataset for loading images from HuggingFace datasets."""

    def __init__(self, hf_dataset, image_column="image", augment=False):
        """
        Args:
            hf_dataset: HuggingFace dataset object
            image_column: Column name containing images
            augment: Whether to apply data augmentation
        """
        self.hf_dataset = hf_dataset
        self.image_column = image_column

        # Basic transforms
        base_transforms = [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),  # Converts to [0, 1]
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # To [-1, 1]
        ]

        if augment:
            # Add augmentation transforms
            augment_transforms = [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1
                ),
                transforms.RandomRotation(10),
            ]
            self.transform = transforms.Compose(augment_transforms + base_transforms)
        else:
            self.transform = transforms.Compose(base_transforms)

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        sample = self.hf_dataset[idx]

        try:
            # Get image from the specified column
            image_data = sample[self.image_column]

            # Handle different image formats from HuggingFace
            if isinstance(image_data, Image.Image):
                # PIL Image
                image = image_data
            elif isinstance(image_data, dict) and "bytes" in image_data:
                # Image stored as bytes
                image = Image.open(BytesIO(image_data["bytes"]))
            elif hasattr(image_data, "decode"):
                # Bytes that need decoding
                image = Image.open(BytesIO(image_data))
            else:
                raise ValueError(
                    f"Unsupported image format in column '{self.image_column}'"
                )

            # Ensure RGB
            image = image.convert("RGB")

            # Apply transforms
            image = self.transform(image)
            return image

        except Exception as e:
            print(f"Error loading image at index {idx}: {e}")
            # Return a zero tensor as fallback
            return torch.zeros(3, 1024, 1024)


def load_image_paths(data_dir, extensions=[".jpg", ".jpeg", ".png", ".bmp"]):
    """Recursively find all image files in directory."""
    data_dir = Path(data_dir)
    image_paths = []

    for ext in extensions:
        image_paths.extend(list(data_dir.rglob(f"*{ext}")))
        image_paths.extend(list(data_dir.rglob(f"*{ext.upper()}")))

    return sorted([str(p) for p in image_paths])


def load_huggingface_dataset(
    dataset_id, image_column="image", split="train", streaming=False
):
    """
    Load a dataset from HuggingFace.

    Args:
        dataset_id: HuggingFace dataset ID (user/repo format)
        image_column: Column name containing images
        split: Dataset split to load
        streaming: Whether to use streaming mode

    Returns:
        HuggingFace dataset object
    """
    print(f"Loading HuggingFace dataset: {dataset_id}")
    print(f"Split: {split}, Image column: {image_column}, Streaming: {streaming}")

    dataset = load_dataset(dataset_id, split=split, streaming=streaming)

    # Verify the image column exists
    if image_column not in dataset.column_names:
        available_columns = list(dataset.column_names)
        raise ValueError(
            f"Column '{image_column}' not found in dataset. Available columns: {available_columns}"
        )

    print(f"Dataset loaded successfully with {len(dataset)} samples")
    return dataset


def create_data_loaders(
    data_dir=None,
    hf_dataset_id=None,
    hf_image_column="image",
    hf_split="train",
    batch_size=16,
    num_workers=4,
    augment=True,
    val_split=0.1,
    streaming=False,
):
    """Create train and validation data loaders from local directory or HuggingFace dataset."""

    if data_dir is not None and hf_dataset_id is not None:
        raise ValueError("Cannot specify both data_dir and hf_dataset_id")

    if data_dir is not None:
        # Local directory loading
        image_paths = load_image_paths(data_dir)

        if len(image_paths) == 0:
            raise ValueError(f"No images found in {data_dir}")

        # Split into train/val
        val_size = int(len(image_paths) * val_split)
        train_paths = image_paths[val_size:]
        val_paths = image_paths[:val_size]

        # Create datasets
        train_dataset = ImageDataset(train_paths, augment=augment)
        val_dataset = ImageDataset(val_paths, augment=False)

    elif hf_dataset_id is not None:
        # HuggingFace dataset loading
        full_dataset = load_huggingface_dataset(
            hf_dataset_id, hf_image_column, hf_split, streaming
        )

        if streaming:
            # For streaming datasets, we can't easily split, so use the full dataset for both
            train_dataset = HuggingFaceImageDataset(
                full_dataset, hf_image_column, augment=augment
            )
            val_dataset = HuggingFaceImageDataset(
                full_dataset, hf_image_column, augment=False
            )
            print("Warning: Using streaming mode - train and val sets are identical")
        else:
            # Split the dataset
            val_size = int(len(full_dataset) * val_split)
            train_dataset = HuggingFaceImageDataset(
                full_dataset.select(range(val_size, len(full_dataset))),
                hf_image_column,
                augment=augment,
            )
            val_dataset = HuggingFaceImageDataset(
                full_dataset.select(range(val_size)), hf_image_column, augment=False
            )

    else:
        raise ValueError("Must specify either data_dir or hf_dataset_id")

    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
