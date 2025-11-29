import torch
import torch.nn.functional as F
import numpy as np
from scipy import linalg
import lpips
from skimage.metrics import structural_similarity as ssim_func
from tqdm import tqdm
import torchvision.models as models
import torchvision.transforms as transforms


def compute_psnr(x_recon, x_target, data_range=2.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).

    Args:
        x_recon: Reconstructed images (B, 3, H, W) in [-1, 1] range
        x_target: Target images (B, 3, H, W) in [-1, 1] range
        data_range: Maximum possible pixel value difference (2.0 for [-1, 1] range)

    Returns:
        psnr: PSNR value in dB
    """
    mse = F.mse_loss(x_recon, x_target, reduction="mean")
    if mse == 0:
        return float("inf")
    psnr = 20 * torch.log10(data_range / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(x_recon, x_target, win_size=11):
    """
    Compute Structural Similarity Index (SSIM).

    Args:
        x_recon: Reconstructed images (B, 3, H, W) in [-1, 1] range
        x_target: Target images (B, 3, H, W) in [-1, 1] range
        win_size: Window size for SSIM computation

    Returns:
        ssim: Average SSIM value across batch
    """
    # Convert to numpy and [0, 1] range
    x_recon_np = ((x_recon + 1) / 2).clamp(0, 1).cpu().numpy()
    x_target_np = ((x_target + 1) / 2).clamp(0, 1).cpu().numpy()

    ssim_values = []
    for i in range(x_recon.shape[0]):
        # Convert to HWC format
        img1 = x_recon_np[i].transpose(1, 2, 0)
        img2 = x_target_np[i].transpose(1, 2, 0)

        # Compute SSIM for each channel and average
        ssim_val = ssim_func(
            img1,
            img2,
            multichannel=True,
            data_range=1.0,
            win_size=min(win_size, img1.shape[0] // 2 * 2 + 1),
        )
        ssim_values.append(ssim_val)

    return np.mean(ssim_values)


def compute_lpips(x_recon, x_target, lpips_model=None):
    """
    Compute Learned Perceptual Image Patch Similarity (LPIPS).

    Args:
        x_recon: Reconstructed images (B, 3, H, W) in [-1, 1] range
        x_target: Target images (B, 3, H, W) in [-1, 1] range
        lpips_model: Pre-initialized LPIPS model

    Returns:
        lpips_score: Average LPIPS score (lower is better)
    """
    if lpips_model is None:
        lpips_model = lpips.LPIPS(net="vgg")
        lpips_model.eval()

    with torch.no_grad():
        score = lpips_model(x_recon, x_target).mean().item()

    return score


def compute_fid(real_images, fake_images, batch_size=50):
    """
    Compute Fréchet Inception Distance (FID).

    Args:
        real_images: Real images (N, 3, H, W) in [-1, 1] range
        fake_images: Fake images (N, 3, H, W) in [-1, 1] range
        batch_size: Batch size for Inception model

    Returns:
        fid_score: FID score (lower is better)
    """
    # Load Inception v3 model
    inception_model = models.inception_v3(pretrained=True, transform_input=False)
    inception_model.fc = torch.nn.Identity()  # Remove classification head
    inception_model.eval()

    # Convert images to [0, 1] range and then to expected Inception input
    transform = transforms.Compose(
        [
            transforms.Lambda(lambda x: (x + 1) / 2),  # [-1, 1] -> [0, 1]
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def get_activations(images):
        """Extract Inception features."""
        activations = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            batch = transform(batch)

            with torch.no_grad():
                features = inception_model(batch)
                activations.append(features.cpu().numpy())

        return np.concatenate(activations, axis=0)

    # Get activations
    real_activations = get_activations(real_images)
    fake_activations = get_activations(fake_images)

    # Compute FID
    mu_real = np.mean(real_activations, axis=0)
    sigma_real = np.cov(real_activations, rowvar=False)

    mu_fake = np.mean(fake_activations, axis=0)
    sigma_fake = np.cov(fake_activations, rowvar=False)

    # Compute FID
    diff = mu_real - mu_fake
    covmean, _ = linalg.sqrtm(sigma_real.dot(sigma_fake), disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma_real + sigma_fake - 2 * covmean)
    return fid


class MetricsTracker:
    """
    Comprehensive metrics tracker for VQVAE evaluation.
    """

    def __init__(self):
        self.lpips_model = lpips.LPIPS(net="vgg")
        self.lpips_model.eval()

    def compute_all_metrics(self, x_recon, x_target, indices=None, model=None):
        """
        Compute all evaluation metrics.

        Args:
            x_recon: Reconstructed images (B, 3, H, W)
            x_target: Target images (B, 3, H, W)
            indices: Token indices (optional, for codebook usage)
            model: VQVAE model (optional, for codebook usage)

        Returns:
            metrics: Dictionary of all computed metrics
        """
        metrics = {}

        # Basic metrics
        metrics["psnr"] = compute_psnr(x_recon, x_target)
        metrics["ssim"] = compute_ssim(x_recon, x_target)
        metrics["lpips"] = compute_lpips(x_recon, x_target, self.lpips_model)

        # Codebook usage
        if indices is not None and model is not None:
            usage_ratio, unique_count = model.get_codebook_usage(indices)
            metrics["codebook_usage"] = usage_ratio
            metrics["unique_tokens"] = unique_count
            metrics["total_tokens"] = model.vq_layer.num_embeddings

        return metrics

    def compute_fid_dataset(self, real_loader, fake_loader, max_samples=50000):
        """
        Compute FID on full datasets.

        Args:
            real_loader: DataLoader for real images
            fake_loader: DataLoader for fake/generated images
            max_samples: Maximum number of samples to use

        Returns:
            fid_score: FID score
        """
        real_images = []
        fake_images = []

        # Collect real images
        for batch in real_loader:
            real_images.append(batch)
            if len(real_images) * batch.shape[0] >= max_samples:
                break

        real_images = torch.cat(real_images, dim=0)[:max_samples]

        # Collect fake images
        for batch in fake_loader:
            fake_images.append(batch)
            if len(fake_images) * batch.shape[0] >= max_samples:
                break

        fake_images = torch.cat(fake_images, dim=0)[:max_samples]

        return compute_fid(real_images, fake_images)


# Test metrics
if __name__ == "__main__":
    tracker = MetricsTracker()

    # Test with random data
    x_recon = torch.randn(4, 3, 256, 256)
    x_target = torch.randn(4, 3, 256, 256)

    metrics = tracker.compute_all_metrics(x_recon, x_target)
    print("Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    # Test FID with small dataset
    from torch.utils.data import TensorDataset, DataLoader

    real_data = torch.randn(100, 3, 64, 64)
    fake_data = torch.randn(100, 3, 64, 64)

    real_loader = DataLoader(TensorDataset(real_data), batch_size=10)
    fake_loader = DataLoader(TensorDataset(fake_data), batch_size=10)

    fid_score = tracker.compute_fid_dataset(real_loader, fake_loader, max_samples=50)
    print(f"FID: {fid_score:.4f}")
