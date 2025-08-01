"""
Utility functions for the diffusion model library.

This module contains helper functions for data processing,
visualization, and model utilities.
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Optional, Union
from PIL import Image
import os


def denormalize_image(image: torch.Tensor, mean: Tuple[float, ...] = (0.5, 0.5, 0.5), std: Tuple[float, ...] = (0.5, 0.5, 0.5)) -> torch.Tensor:
    """
    Denormalize an image tensor.
    
    Args:
        image: Image tensor to denormalize
        mean: Mean values used in normalization
        std: Standard deviation values used in normalization
        
    Returns:
        Denormalized image tensor
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if image.device != mean.device:
        mean = mean.to(image.device)
        std = std.to(image.device)
    
    return image * std + mean


def normalize_image(image: torch.Tensor, mean: Tuple[float, ...] = (0.5, 0.5, 0.5), std: Tuple[float, ...] = (0.5, 0.5, 0.5)) -> torch.Tensor:
    """
    Normalize an image tensor.
    
    Args:
        image: Image tensor to normalize
        mean: Mean values for normalization
        std: Standard deviation values for normalization
        
    Returns:
        Normalized image tensor
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if image.device != mean.device:
        mean = mean.to(image.device)
        std = std.to(image.device)
    
    return (image - mean) / std


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a tensor to PIL Image.
    
    Args:
        tensor: Image tensor [C, H, W] or [B, C, H, W]
        
    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor[0]  # Take first image in batch
    
    # Denormalize from [-1, 1] to [0, 1]
    tensor = (tensor + 1.0) / 2.0
    tensor = torch.clamp(tensor, 0, 1)
    
    return transforms.ToPILImage()(tensor.cpu())


def pil_to_tensor(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    """
    Convert PIL Image to tensor.
    
    Args:
        image: PIL Image
        normalize: Whether to normalize to [-1, 1]
        
    Returns:
        Image tensor
    """
    tensor = transforms.ToTensor()(image)
    
    if normalize:
        tensor = tensor * 2.0 - 1.0  # Scale to [-1, 1]
    
    return tensor


def make_image_grid(images: torch.Tensor, nrow: int = 4, padding: int = 2, normalize: bool = True) -> torch.Tensor:
    """
    Create a grid of images.
    
    Args:
        images: Batch of images [B, C, H, W]
        nrow: Number of images per row
        padding: Padding between images
        normalize: Whether to normalize images for display
        
    Returns:
        Image grid tensor
    """
    from torchvision.utils import make_grid
    
    if normalize:
        # Normalize from [-1, 1] to [0, 1] for display
        images = (images + 1.0) / 2.0
        images = torch.clamp(images, 0, 1)
    
    return make_grid(images, nrow=nrow, padding=padding)


def save_image_grid(images: torch.Tensor, filepath: str, nrow: int = 4, normalize: bool = True):
    """
    Save a grid of images to file.
    
    Args:
        images: Batch of images [B, C, H, W]
        filepath: Path to save the image
        nrow: Number of images per row
        normalize: Whether to normalize images for display
    """
    grid = make_image_grid(images, nrow=nrow, normalize=normalize)
    pil_image = transforms.ToPILImage()(grid.cpu())
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    pil_image.save(filepath)


def visualize_training_progress(losses: List[float], save_path: Optional[str] = None):
    """
    Visualize training progress.
    
    Args:
        losses: List of training losses
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss Over Time')
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    # Add moving average
    if len(losses) > 100:
        window_size = min(100, len(losses) // 10)
        moving_avg = []
        for i in range(len(losses)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(losses), i + window_size // 2)
            moving_avg.append(np.mean(losses[start_idx:end_idx]))
        
        plt.plot(moving_avg, color='red', alpha=0.7, label=f'Moving Average (window={window_size})')
        plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_noise_schedule(scheduler, save_path: Optional[str] = None):
    """
    Visualize the noise schedule used in diffusion.
    
    Args:
        scheduler: Noise scheduler object
        save_path: Path to save the plot (optional)
    """
    timesteps = torch.arange(scheduler.num_train_timesteps)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Beta schedule
    axes[0, 0].plot(timesteps, scheduler.betas)
    axes[0, 0].set_title('Beta Schedule (Noise Addition Rate)')
    axes[0, 0].set_xlabel('Timestep')
    axes[0, 0].set_ylabel('Beta')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Alpha schedule
    axes[0, 1].plot(timesteps, scheduler.alphas)
    axes[0, 1].set_title('Alpha Schedule (Signal Retention Rate)')
    axes[0, 1].set_xlabel('Timestep')
    axes[0, 1].set_ylabel('Alpha')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative alpha schedule
    axes[1, 0].plot(timesteps, scheduler.alphas_cumprod)
    axes[1, 0].set_title('Cumulative Alpha (Total Signal Retention)')
    axes[1, 0].set_xlabel('Timestep')
    axes[1, 0].set_ylabel('Alpha Cumulative Product')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Signal-to-noise ratio
    snr = scheduler.alphas_cumprod / (1 - scheduler.alphas_cumprod)
    axes[1, 1].plot(timesteps, torch.log10(snr))
    axes[1, 1].set_title('Signal-to-Noise Ratio (log scale)')
    axes[1, 1].set_xlabel('Timestep')
    axes[1, 1].set_ylabel('Log10(SNR)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def interpolate_latents(latent1: torch.Tensor, latent2: torch.Tensor, num_steps: int = 10) -> torch.Tensor:
    """
    Interpolate between two latent vectors.
    
    Args:
        latent1: First latent vector
        latent2: Second latent vector
        num_steps: Number of interpolation steps
        
    Returns:
        Interpolated latent vectors [num_steps+1, ...]
    """
    alphas = torch.linspace(0, 1, num_steps + 1, device=latent1.device)
    interpolated = []
    
    for alpha in alphas:
        interpolated_latent = (1 - alpha) * latent1 + alpha * latent2
        interpolated.append(interpolated_latent)
    
    return torch.stack(interpolated, dim=0)


def calculate_fid_score(real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
    """
    Calculate Fréchet Inception Distance (FID) between real and fake images.
    
    This is a simplified version for educational purposes.
    For production use, consider using proper FID implementations.
    
    Args:
        real_images: Real images [B, C, H, W]
        fake_images: Generated images [B, C, H, W]
        
    Returns:
        FID score (lower is better)
    """
    # This is a simplified placeholder implementation
    # Real FID requires a pre-trained Inception network
    
    def compute_statistics(images):
        # Flatten images
        images_flat = images.view(images.size(0), -1)
        
        # Compute mean and covariance
        mu = torch.mean(images_flat, dim=0)
        sigma = torch.cov(images_flat.T)
        
        return mu, sigma
    
    mu_real, sigma_real = compute_statistics(real_images)
    mu_fake, sigma_fake = compute_statistics(fake_images)
    
    # Simplified FID calculation (not the real one)
    mu_diff = torch.sum((mu_real - mu_fake) ** 2)
    sigma_diff = torch.trace(sigma_real + sigma_fake - 2 * torch.sqrt(sigma_real @ sigma_fake))
    
    fid = mu_diff + sigma_diff
    return fid.item()


def get_device_info():
    """Get information about available compute devices."""
    info = {
        'cpu_available': True,
        'cuda_available': torch.cuda.is_available(),
        'mps_available': torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    }
    
    if info['cuda_available']:
        info['cuda_version'] = torch.version.cuda
        info['gpu_names'] = [torch.cuda.get_device_name(i) for i in range(info['device_count'])]
    
    return info


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get the approximate size of a model in megabytes."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb


def seed_everything(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # For deterministic behavior (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ProgressiveResize:
    """Progressive resizing for training stability."""
    
    def __init__(self, initial_size: int, final_size: int, steps: int):
        self.initial_size = initial_size
        self.final_size = final_size
        self.steps = steps
        self.current_step = 0
    
    def get_current_size(self) -> int:
        """Get the current image size based on training progress."""
        if self.current_step >= self.steps:
            return self.final_size
        
        progress = self.current_step / self.steps
        size = int(self.initial_size + (self.final_size - self.initial_size) * progress)
        
        # Ensure size is even (common requirement for neural networks)
        size = size if size % 2 == 0 else size + 1
        
        return size
    
    def step(self):
        """Advance to the next step."""
        self.current_step += 1


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test device info
    device_info = get_device_info()
    print("Device info:", device_info)
    
    # Test image conversion
    dummy_tensor = torch.randn(3, 64, 64)
    pil_img = tensor_to_pil(dummy_tensor)
    back_to_tensor = pil_to_tensor(pil_img)
    
    print(f"Original tensor shape: {dummy_tensor.shape}")
    print(f"PIL image size: {pil_img.size}")
    print(f"Back to tensor shape: {back_to_tensor.shape}")
    
    # Test image grid
    batch_images = torch.randn(8, 3, 32, 32)
    grid = make_image_grid(batch_images, nrow=4)
    print(f"Image grid shape: {grid.shape}")
    
    print("All utility tests passed!")