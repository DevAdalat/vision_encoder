import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path


class VQVAEEncoder:
    """
    Encoder for converting images to discrete tokens using trained VQVAE model.
    """

    def __init__(self, model_path, device="auto"):
        """
        Initialize encoder with trained model.

        Args:
            model_path: Path to saved model checkpoint
            device: Device to run on ('auto', 'cpu', 'cuda')
        """
        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)

        # Import here to avoid circular imports
        from .vqvae import VQVAE

        # Recreate model with same config
        config = checkpoint["config"]
        self.model = VQVAE(
            in_channels=3,
            embedding_dim=256,
            num_embeddings=config.get("num_embeddings", 8192),
            commitment_cost=config.get("commitment_cost", 0.25),
        )

        # Load state dict
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # To [-1, 1]
            ]
        )

    def encode_image(self, image):
        """
        Encode a single image to tokens.

        Args:
            image: PIL Image or numpy array or tensor

        Returns:
            tokens: Numpy array of shape (35, 40) with token indices
        """
        # Preprocess image
        if isinstance(image, Image.Image):
            # PIL Image
            tensor = self.transform(image).unsqueeze(0)
        elif isinstance(image, np.ndarray):
            # Numpy array
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)
            tensor = self.transform(pil_image).unsqueeze(0)
        elif isinstance(image, torch.Tensor):
            # PyTorch tensor - assume already in correct range
            if image.dim() == 3:
                tensor = image.unsqueeze(0)
            else:
                tensor = image
        else:
            raise ValueError("Unsupported image type")

        tensor = tensor.to(self.device)

        # Encode
        with torch.no_grad():
            tokens = self.model.encode(tensor)

        # Convert to numpy
        tokens_np = tokens.squeeze(0).cpu().numpy()

        return tokens_np

    def encode_batch(self, images):
        """
        Encode a batch of images to tokens.

        Args:
            images: List of images or batch tensor

        Returns:
            tokens_batch: Numpy array of shape (B, 35, 40)
        """
        if isinstance(images, list):
            # List of images
            tensors = []
            for img in images:
                if isinstance(img, Image.Image):
                    tensor = self.transform(img)
                elif isinstance(img, np.ndarray):
                    if img.dtype != np.uint8:
                        img = (img * 255).astype(np.uint8)
                    pil_image = Image.fromarray(img)
                    tensor = self.transform(pil_image)
                else:
                    raise ValueError("Unsupported image type in batch")
                tensors.append(tensor)

            batch_tensor = torch.stack(tensors, dim=0)
        else:
            # Assume it's already a batch tensor
            batch_tensor = images

        batch_tensor = batch_tensor.to(self.device)

        # Encode
        with torch.no_grad():
            tokens_batch = self.model.encode(batch_tensor)

        return tokens_batch.cpu().numpy()

    def get_num_tokens(self):
        """Return number of tokens per image."""
        return self.model.get_num_tokens()

    def get_codebook_size(self):
        """Return codebook size."""
        return self.model.vq_layer.num_embeddings


class VQVAEDecoder:
    """
    Decoder for converting discrete tokens back to images using trained VQVAE model.
    """

    def __init__(self, model_path, device="auto"):
        """
        Initialize decoder with trained model.

        Args:
            model_path: Path to saved model checkpoint
            device: Device to run on ('auto', 'cpu', 'cuda')
        """
        # Setup device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load model (same as encoder)
        checkpoint = torch.load(model_path, map_location=self.device)

        from .vqvae import VQVAE

        config = checkpoint["config"]
        self.model = VQVAE(
            in_channels=3,
            embedding_dim=256,
            num_embeddings=config.get("num_embeddings", 8192),
            commitment_cost=config.get("commitment_cost", 0.25),
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def decode_tokens(self, tokens):
        """
        Decode tokens back to image.

        Args:
            tokens: Numpy array of shape (35, 40) or (B, 35, 40)

        Returns:
            image: Numpy array of shape (1024, 1024, 3) in [0, 255] range
        """
        # Convert to tensor
        if isinstance(tokens, np.ndarray):
            tokens_tensor = torch.from_numpy(tokens).long()
        else:
            tokens_tensor = tokens

        # Add batch dimension if needed
        if tokens_tensor.dim() == 2:
            tokens_tensor = tokens_tensor.unsqueeze(0)

        tokens_tensor = tokens_tensor.to(self.device)

        # Decode
        with torch.no_grad():
            reconstructed = self.model.decode(tokens_tensor)

        # Convert from [-1, 1] to [0, 255]
        reconstructed = (reconstructed + 1) / 2  # To [0, 1]
        reconstructed = (reconstructed * 255).clamp(0, 255).byte()

        # Convert to numpy and remove batch dimension
        image_np = reconstructed.squeeze(0).permute(1, 2, 0).cpu().numpy()

        return image_np

    def decode_batch(self, tokens_batch):
        """
        Decode a batch of tokens.

        Args:
            tokens_batch: Numpy array of shape (B, 35, 40)

        Returns:
            images: Numpy array of shape (B, 1024, 1024, 3) in [0, 255] range
        """
        # Convert to tensor
        if isinstance(tokens_batch, np.ndarray):
            tokens_tensor = torch.from_numpy(tokens_batch).long()
        else:
            tokens_tensor = tokens_batch

        tokens_tensor = tokens_tensor.to(self.device)

        # Decode
        with torch.no_grad():
            reconstructed = self.model.decode(tokens_tensor)

        # Convert from [-1, 1] to [0, 255]
        reconstructed = (reconstructed + 1) / 2  # To [0, 1]
        reconstructed = (reconstructed * 255).clamp(0, 255).byte()

        # Convert to numpy (B, H, W, C)
        images_np = reconstructed.permute(0, 2, 3, 1).cpu().numpy()

        return images_np


# Utility functions
def save_tokens(tokens, filepath):
    """Save tokens to file."""
    np.save(filepath, tokens)


def load_tokens(filepath):
    """Load tokens from file."""
    return np.load(filepath)


def tokens_to_string(tokens):
    """Convert tokens to space-separated string for storage."""
    return " ".join(map(str, tokens.flatten()))


def string_to_tokens(token_string, height=35, width=40):
    """Convert string back to token array."""
    token_list = list(map(int, token_string.split()))
    return np.array(token_list).reshape(height, width)


# Test encoding/decoding
if __name__ == "__main__":
    # This would require a trained model checkpoint
    print("VQVAE Encoder/Decoder utilities loaded successfully")
    print("To test, you would need a trained model checkpoint:")
    print("encoder = VQVAEEncoder('path/to/checkpoint.pt')")
    print("tokens = encoder.encode_image(image)")
    print("reconstructed = decoder.decode_tokens(tokens)")
