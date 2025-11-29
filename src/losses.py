import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips


class VQLoss(nn.Module):
    """
    Combined loss function for VQVAE training.

    Includes reconstruction loss, VQ losses, and optional perceptual loss.
    """

    def __init__(self, perceptual_weight=0.1, use_perceptual=True):
        super().__init__()

        self.perceptual_weight = perceptual_weight
        self.use_perceptual = use_perceptual

        # Reconstruction loss (MSE)
        self.reconstruction_loss = nn.MSELoss()

        # Perceptual loss using LPIPS (Learned Perceptual Image Patch Similarity)
        if use_perceptual:
            self.lpips_loss = lpips.LPIPS(net="vgg")  # Uses VGG-based perceptual loss
            # Freeze LPIPS parameters
            for param in self.lpips_loss.parameters():
                param.requires_grad = False

    def forward(self, x_recon, x_target, vq_loss):
        """
        Compute total loss.

        Args:
            x_recon: Reconstructed images (B, 3, H, W)
            x_target: Target images (B, 3, H, W)
            vq_loss: Vector quantization loss from VQ layer

        Returns:
            total_loss: Combined loss value
            loss_dict: Dictionary with individual loss components
        """
        # Reconstruction loss (pixel-wise MSE)
        recon_loss = self.reconstruction_loss(x_recon, x_target)

        # Perceptual loss (optional)
        if self.use_perceptual:
            # LPIPS expects images in [-1, 1] range and shape (B, 3, H, W)
            perceptual_loss = self.lpips_loss(x_recon, x_target).mean()
        else:
            perceptual_loss = torch.tensor(0.0, device=x_recon.device)

        # Total loss
        total_loss = recon_loss + vq_loss + self.perceptual_weight * perceptual_loss

        loss_dict = {
            "total_loss": total_loss.item(),
            "reconstruction_loss": recon_loss.item(),
            "vq_loss": vq_loss.item(),
            "perceptual_loss": perceptual_loss.item() if self.use_perceptual else 0.0,
        }

        return total_loss, loss_dict


def compute_psnr(x_recon, x_target):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).

    Args:
        x_recon: Reconstructed images (B, 3, H, W) in [-1, 1] range
        x_target: Target images (B, 3, H, W) in [-1, 1] range

    Returns:
        psnr: PSNR value in dB
    """
    mse = F.mse_loss(x_recon, x_target, reduction="mean")
    if mse == 0:
        return float("inf")
    # Convert from [-1, 1] to [0, 1] range for PSNR calculation
    max_val = 2.0  # Since we're in [-1, 1] range
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(x_recon, x_target):
    """
    Compute Structural Similarity Index (SSIM).

    Args:
        x_recon: Reconstructed images (B, 3, H, W) in [-1, 1] range
        x_target: Target images (B, 3, H, W) in [-1, 1] range

    Returns:
        ssim: SSIM value
    """
    # Convert to numpy for scikit-image SSIM
    from skimage.metrics import structural_similarity as ssim_func

    # Convert from [-1, 1] to [0, 1] range
    x_recon_np = ((x_recon + 1) / 2).clamp(0, 1).cpu().numpy()
    x_target_np = ((x_target + 1) / 2).clamp(0, 1).cpu().numpy()

    ssim_values = []
    for i in range(x_recon.shape[0]):
        # Convert to HWC format for scikit-image
        img1 = x_recon_np[i].transpose(1, 2, 0)
        img2 = x_target_np[i].transpose(1, 2, 0)

        ssim_val = ssim_func(img1, img2, multichannel=True, data_range=1.0)
        ssim_values.append(ssim_val)

    return sum(ssim_values) / len(ssim_values)


# Test the loss functions
if __name__ == "__main__":
    # Test VQ loss
    criterion = VQLoss(
        perceptual_weight=0.1, use_perceptual=False
    )  # Skip LPIPS for testing

    x_recon = torch.randn(2, 3, 1024, 1024)
    x_target = torch.randn(2, 3, 1024, 1024)
    vq_loss = torch.tensor(0.1)

    total_loss, loss_dict = criterion(x_recon, x_target, vq_loss)

    print("Loss components:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value:.4f}")

    # Test PSNR
    psnr_val = compute_psnr(x_recon, x_target)
    print(f"PSNR: {psnr_val:.2f} dB")

    # Test SSIM (on smaller images for speed)
    x_small_recon = F.interpolate(x_recon, size=(256, 256), mode="bilinear")
    x_small_target = F.interpolate(x_target, size=(256, 256), mode="bilinear")
    ssim_val = compute_ssim(x_small_recon, x_small_target)
    print(f"SSIM: {ssim_val:.4f}")
