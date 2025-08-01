"""
Interactive Demo for Simple Diffusion Model

This demo shows how diffusion models work by visualizing:
1. The forward diffusion process (adding noise)
2. The reverse diffusion process (generating images)
3. Image interpolation in diffusion space
4. Training a simple model on synthetic data
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
from typing import Optional
import argparse

from diffusion_model import SimpleDiffusionModel
from trainer import DiffusionTrainer, SimpleImageDataset
from torch.utils.data import DataLoader


def denormalize_tensor(tensor):
    """Convert tensor from [-1, 1] to [0, 1] for display."""
    return (tensor + 1.0) / 2.0


def tensor_to_pil(tensor):
    """Convert tensor to PIL Image."""
    tensor = denormalize_tensor(tensor)
    tensor = torch.clamp(tensor, 0, 1)
    if tensor.dim() == 4:
        tensor = tensor[0]  # Take first image in batch
    return transforms.ToPILImage()(tensor.cpu())


def create_image_grid(images, nrow=4, padding=2):
    """Create a grid of images for visualization."""
    from torchvision.utils import make_grid
    
    if images.dim() == 4:
        # Already a batch of images
        grid = make_grid(images, nrow=nrow, padding=padding, normalize=True, value_range=(-1, 1))
    else:
        # Single image
        grid = images
    
    return grid


class DiffusionDemo:
    """Interactive demo class for diffusion models."""
    
    def __init__(self, device: str = "auto"):
        """Initialize the demo."""
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Create a simple model for demonstration
        self.model = SimpleDiffusionModel(
            unet_config={
                "in_channels": 3,
                "out_channels": 3,
                "model_channels": 32,  # Smaller for faster demo
                "channel_mult": (1, 2, 4),
                "num_res_blocks": 1,
                "use_attention": False
            },
            scheduler_type="DDPM",
            num_train_timesteps=100  # Fewer steps for faster demo
        ).to(self.device)
        
        print(f"Demo model has {self.model.get_model_size():,} parameters")
    
    def demo_forward_diffusion(self, image_path: Optional[str] = None, save_path: str = "forward_diffusion.png"):
        """
        Demonstrate the forward diffusion process.
        
        Shows how clean images gradually become noise.
        """
        print("=== Forward Diffusion Demo ===")
        
        if image_path is None:
            # Create a simple synthetic image
            print("Creating synthetic test image...")
            image = self.create_test_image().unsqueeze(0)  # Add batch dimension
        else:
            # Load image from path
            print(f"Loading image from {image_path}...")
            image = self.load_image(image_path)
        
        image = image.to(self.device)
        
        # Show noise addition over time
        timesteps = [0, 10, 25, 50, 75, 99]
        noisy_images = []
        
        with torch.no_grad():
            for t in timesteps:
                timestep_tensor = torch.tensor([t], device=self.device)
                noise = torch.randn_like(image)
                noisy_image = self.model.scheduler.add_noise(image, noise, timestep_tensor)
                noisy_images.append(noisy_image[0])  # Remove batch dimension
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (t, img) in enumerate(zip(timesteps, noisy_images)):
            # Ensure proper tensor shape for visualization
            if img.dim() == 4:
                img = img[0]  # Remove batch dimension if present
            
            img_display = denormalize_tensor(img).cpu()
            
            # Ensure we have 3 dimensions [C, H, W]
            if img_display.dim() == 3:
                img_display = img_display.permute(1, 2, 0)
            else:
                print(f"Warning: Unexpected tensor shape {img_display.shape} at timestep {t}")
                continue
                
            axes[i].imshow(img_display)
            axes[i].set_title(f"Timestep {t}")
            axes[i].axis('off')
        
        plt.suptitle("Forward Diffusion Process: Clean Image → Noise", fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"Forward diffusion visualization saved to {save_path}")
    
    def demo_training_process(self, num_epochs: int = 20, save_path: str = "training_demo"):
        """
        Demonstrate the training process on synthetic data.
        
        Shows how the model learns to denoise images.
        """
        print("=== Training Process Demo ===")
        
        # Create synthetic dataset
        dataset = SimpleImageDataset(
            data_type="synthetic",
            image_size=32,  # Smaller for faster training
            num_samples=100
        )
        
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
        
        # Create trainer
        trainer = DiffusionTrainer(
            model=self.model,
            device=self.device,
            learning_rate=1e-3,
            use_ema=True  # Enable EMA for better generation quality
        )
        
        print(f"Training for {num_epochs} epochs on synthetic data...")
        
        # Training loop with visualization
        sample_epochs = [0, num_epochs // 4, num_epochs // 2, 3 * num_epochs // 4, num_epochs - 1]
        
        for epoch in range(num_epochs):
            avg_loss = trainer.train_epoch(dataloader, epoch)
            
            if epoch in sample_epochs:
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
                
                # Generate samples
                sample_images = trainer.sample_images(num_samples=4, image_size=(32, 32))
                
                # Save samples
                os.makedirs(save_path, exist_ok=True)
                grid = create_image_grid(sample_images, nrow=2)
                grid_pil = transforms.ToPILImage()(grid.cpu())
                grid_pil.save(f"{save_path}/epoch_{epoch:03d}_samples.png")
        
        # Plot training losses
        trainer.plot_losses(f"{save_path}/training_losses.png")
        
        print(f"Training demo completed! Results saved to {save_path}/")
    
    def demo_reverse_diffusion(self, num_samples: int = 4, save_steps: bool = True, save_path: str = "reverse_diffusion"):
        """
        Demonstrate the reverse diffusion process (sampling).
        
        Shows how noise gradually becomes a clean image.
        """
        print("=== Reverse Diffusion Demo ===")
        
        # First, quickly train the model if not already trained
        if not hasattr(self, '_trained'):
            print("Training model for demonstration...")
            self.demo_training_process(num_epochs=10, save_path="temp_training")
            self._trained = True
        
        self.model.eval()
        
        # Generate images step by step
        batch_size = num_samples
        shape = (batch_size, 3, 32, 32)
        
        # Start with pure noise
        current_sample = torch.randn(shape, device=self.device)
        
        if save_steps:
            os.makedirs(save_path, exist_ok=True)
            samples_over_time = [current_sample.clone()]
        
        # Reverse diffusion process
        timesteps = torch.arange(self.model.num_train_timesteps - 1, -1, -1)
        step_size = max(1, len(timesteps) // 10)  # Save 10 intermediate steps
        
        with torch.no_grad():
            for i, t in enumerate(timesteps):
                timestep_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
                
                # Get model prediction
                model_output = self.model.unet(current_sample, timestep_batch)
                
                # Take denoising step
                current_sample = self.model.scheduler.step(model_output, t, current_sample)
                
                # Save intermediate steps
                if save_steps and i % step_size == 0:
                    samples_over_time.append(current_sample.clone())
        
        if save_steps:
            samples_over_time.append(current_sample.clone())  # Final result
        
        # Create visualization
        if save_steps:
            fig, axes = plt.subplots(2, 6, figsize=(18, 6))
            axes = axes.flatten()
            
            steps_to_show = np.linspace(0, len(samples_over_time) - 1, 12, dtype=int)
            
            for i, step_idx in enumerate(steps_to_show):
                sample = samples_over_time[step_idx][0]  # First image in batch
                img_display = denormalize_tensor(sample).cpu().permute(1, 2, 0)
                axes[i].imshow(img_display)
                actual_timestep = self.model.num_train_timesteps - 1 - (step_idx * step_size)
                axes[i].set_title(f"Step {step_idx}\n(t={max(0, actual_timestep)})")
                axes[i].axis('off')
            
            plt.suptitle("Reverse Diffusion Process: Noise → Clean Image", fontsize=16)
            plt.tight_layout()
            plt.savefig(f"{save_path}/reverse_process.png", dpi=150, bbox_inches='tight')
            plt.show()
        
        # Save final generated images
        final_grid = create_image_grid(current_sample, nrow=2)
        final_pil = transforms.ToPILImage()(final_grid.cpu())
        final_pil.save(f"{save_path}/final_generated.png")
        
        print(f"Reverse diffusion demo completed! Results saved to {save_path}/")
    
    def demo_interpolation(self, save_path: str = "interpolation_demo.png"):
        """
        Demonstrate interpolation between images in diffusion space.
        """
        print("=== Interpolation Demo ===")
        
        # Create two different test images
        image1 = self.create_test_image(pattern="circle").to(self.device)
        image2 = self.create_test_image(pattern="square").to(self.device)
        
        # Quick training if needed
        if not hasattr(self, '_trained'):
            print("Training model for interpolation demo...")
            self.demo_training_process(num_epochs=10, save_path="temp_training")
            self._trained = True
        
        # Perform interpolation
        with torch.no_grad():
            interpolated = self.model.interpolate(
                image1.unsqueeze(0),
                image2.unsqueeze(0),
                num_interpolation_steps=8,
                interpolation_timestep=50
            )
        
        # Visualize interpolation
        interpolated = interpolated[0]  # Remove batch dimension
        
        fig, axes = plt.subplots(1, len(interpolated), figsize=(20, 4))
        
        for i, img in enumerate(interpolated):
            img_display = denormalize_tensor(img).cpu().permute(1, 2, 0)
            axes[i].imshow(img_display)
            axes[i].set_title(f"Step {i}")
            axes[i].axis('off')
        
        plt.suptitle("Interpolation in Diffusion Space", fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"Interpolation demo saved to {save_path}")
    
    def create_test_image(self, size: int = 32, pattern: str = "circle"):
        """Create a simple test image with geometric patterns."""
        img = torch.zeros(3, size, size)
        center = size // 2
        
        if pattern == "circle":
            # Create a circle
            y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
            dist = torch.sqrt((x - center) ** 2 + (y - center) ** 2)
            circle = (dist < size // 3).float()
            img[0] = circle  # Red channel
            img[1] = circle * 0.5  # Green channel
            img[2] = circle * 0.8  # Blue channel
        
        elif pattern == "square":
            # Create a square
            start = size // 4
            end = 3 * size // 4
            img[:, start:end, start:end] = torch.tensor([0.8, 0.3, 0.6]).unsqueeze(-1).unsqueeze(-1)
        
        elif pattern == "gradient":
            # Create a gradient
            x = torch.linspace(0, 1, size)
            y = torch.linspace(0, 1, size)
            xx, yy = torch.meshgrid(x, y, indexing='ij')
            img[0] = xx
            img[1] = yy
            img[2] = (xx + yy) / 2
        
        # Normalize to [-1, 1]
        img = img * 2 - 1
        
        return img
    
    def load_image(self, image_path: str, size: int = 32):
        """Load and preprocess an image."""
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        image = Image.open(image_path).convert('RGB')
        return transform(image).unsqueeze(0)  # Add batch dimension


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Diffusion Model Demo")
    parser.add_argument("--demo", type=str, default="all", 
                       choices=["forward", "training", "reverse", "interpolation", "all"],
                       help="Which demo to run")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--image", type=str, default=None, help="Path to image for forward diffusion demo")
    
    args = parser.parse_args()
    
    # Create demo instance
    demo = DiffusionDemo(device=args.device)
    
    print("🎨 Simple Diffusion Model Demo")
    print("=" * 50)
    print("This demo shows how diffusion models work!")
    print()
    
    if args.demo in ["forward", "all"]:
        demo.demo_forward_diffusion(image_path=args.image)
        print()
    
    if args.demo in ["training", "all"]:
        demo.demo_training_process(num_epochs=15)
        print()
    
    if args.demo in ["reverse", "all"]:
        demo.demo_reverse_diffusion()
        print()
    
    if args.demo in ["interpolation", "all"]:
        demo.demo_interpolation()
        print()
    
    print("🎉 Demo completed! Check the generated images and plots.")


if __name__ == "__main__":
    main()