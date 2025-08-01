"""
Training utilities for the diffusion model.

This module provides training loops, data loading, and utilities
for training diffusion models on image datasets.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from tqdm import tqdm
import os
import numpy as np
from typing import Optional, Dict, Any
import matplotlib.pyplot as plt
from PIL import Image

from diffusion_model import SimpleDiffusionModel


class SimpleImageDataset(Dataset):
    """
    Simple dataset for loading images from a directory or generating synthetic data.
    """
    
    def __init__(self, data_type: str = "synthetic", data_path: Optional[str] = None, image_size: int = 64, num_samples: int = 1000):
        """
        Initialize the dataset.
        
        Args:
            data_type: "synthetic", "cifar10", or "custom"
            data_path: Path to custom image directory
            image_size: Size to resize images to
            num_samples: Number of synthetic samples to generate
        """
        self.data_type = data_type
        self.image_size = image_size
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Scale to [-1, 1]
        ])
        
        if data_type == "synthetic":
            self.data = self._generate_synthetic_data(num_samples)
        elif data_type == "cifar10":
            dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=self.transform)
            self.data = [dataset[i][0] for i in range(len(dataset))]
        elif data_type == "custom":
            if data_path is None:
                raise ValueError("data_path must be provided for custom dataset")
            self.data = self._load_custom_data(data_path)
        else:
            raise ValueError(f"Unknown data_type: {data_type}")
    
    def _generate_synthetic_data(self, num_samples: int):
        """Generate simple synthetic image data for testing."""
        data = []
        for i in range(num_samples):
            # Create simple patterns: circles, squares, gradients
            img = torch.zeros(3, self.image_size, self.image_size)
            
            pattern_type = i % 4
            
            if pattern_type == 0:
                # Circle
                center = self.image_size // 2
                radius = self.image_size // 4
                y, x = torch.meshgrid(torch.arange(self.image_size), torch.arange(self.image_size), indexing='ij')
                dist = torch.sqrt((x - center) ** 2 + (y - center) ** 2)
                circle = (dist < radius).float()
                img[0] = circle
                img[1] = circle * 0.5
                img[2] = circle * 0.8
            
            elif pattern_type == 1:
                # Square
                start = self.image_size // 4
                end = 3 * self.image_size // 4
                img[:, start:end, start:end] = torch.tensor([0.8, 0.3, 0.6]).unsqueeze(-1).unsqueeze(-1)
            
            elif pattern_type == 2:
                # Gradient
                x = torch.linspace(0, 1, self.image_size)
                y = torch.linspace(0, 1, self.image_size)
                xx, yy = torch.meshgrid(x, y, indexing='ij')
                img[0] = xx
                img[1] = yy
                img[2] = (xx + yy) / 2
            
            else:
                # Random noise with structure
                img = torch.randn(3, self.image_size, self.image_size) * 0.5 + 0.5
                img = torch.clamp(img, 0, 1)
            
            # Normalize to [-1, 1]
            img = img * 2 - 1
            data.append(img)
        
        return data
    
    def _load_custom_data(self, data_path: str):
        """Load images from a custom directory."""
        data = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for filename in os.listdir(data_path):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                img_path = os.path.join(data_path, filename)
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = self.transform(img)
                    data.append(img_tensor)
                except Exception as e:
                    print(f"Failed to load {img_path}: {e}")
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


class DiffusionTrainer:
    """
    Trainer class for diffusion models.
    
    Handles the complete training pipeline including:
    - Data loading and preprocessing
    - Training loop with loss computation
    - Validation and sampling
    - Model checkpointing and logging
    """
    
    def __init__(
        self,
        model: SimpleDiffusionModel,
        device: str = "cpu",
        learning_rate: float = 2e-4,
        weight_decay: float = 0.0,
        ema_decay: float = 0.9999,
        use_ema: bool = True
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The diffusion model to train
            device: Device to train on
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for optimizer
            ema_decay: Exponential moving average decay rate
            use_ema: Whether to use EMA for better sampling
        """
        self.model = model.to(device)
        self.device = device
        self.use_ema = use_ema
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # EMA model for better sampling quality
        if use_ema:
            # Create EMA model with same architecture by copying state dict
            self.ema_model = SimpleDiffusionModel(
                scheduler_type=type(model.scheduler).__name__.replace('Scheduler', ''),
                num_train_timesteps=model.num_train_timesteps,
                prediction_type=model.prediction_type
            ).to(device)
            self.ema_model.load_state_dict(model.state_dict())
            self.ema_decay = ema_decay
        
        # Training metrics
        self.losses = []
        self.global_step = 0
    
    def update_ema(self):
        """Update the EMA model parameters."""
        if not self.use_ema:
            return
        
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(model_param.data, alpha=1 - self.ema_decay)
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(dataloader)
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
        
        for batch_idx, images in enumerate(progress_bar):
            images = images.to(self.device)
            
            # Forward pass
            result = self.model(images)
            loss = result["loss"]
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update EMA
            self.update_ema()
            
            # Logging
            total_loss += loss.item()
            self.losses.append(loss.item())
            self.global_step += 1
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def sample_images(self, num_samples: int = 16, image_size: tuple = (64, 64)) -> torch.Tensor:
        """
        Sample images from the model.
        
        Args:
            num_samples: Number of images to sample
            image_size: Size of images to generate
            
        Returns:
            Generated images
        """
        model_to_use = self.ema_model if self.use_ema else self.model
        model_to_use.eval()
        
        generated_images = model_to_use.sample(
            batch_size=num_samples,
            image_size=image_size,
            device=self.device
        )
        
        return generated_images
    
    def save_checkpoint(self, filepath: str, epoch: int, loss: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'global_step': self.global_step,
            'losses': self.losses
        }
        
        if self.use_ema:
            checkpoint['ema_model_state_dict'] = self.ema_model.state_dict()
        
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.losses = checkpoint['losses']
        
        if self.use_ema and 'ema_model_state_dict' in checkpoint:
            self.ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        
        return checkpoint['epoch'], checkpoint['loss']
    
    def plot_losses(self, save_path: Optional[str] = None):
        """Plot training losses."""
        if not self.losses:
            print("No losses to plot")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.losses)
        plt.title('Training Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def visualize_diffusion_process(self, image: torch.Tensor, timesteps: list = None) -> torch.Tensor:
        """
        Visualize the forward diffusion process on an image.
        
        Args:
            image: Input image [1, channels, height, width]
            timesteps: List of timesteps to visualize
            
        Returns:
            Images at different noise levels
        """
        if timesteps is None:
            timesteps = [0, 100, 200, 400, 600, 800, 999]
        
        self.model.eval()
        noisy_images = []
        
        with torch.no_grad():
            for t in timesteps:
                timestep_tensor = torch.tensor([t], device=self.device)
                noise = torch.randn_like(image)
                noisy_image = self.model.scheduler.add_noise(image, noise, timestep_tensor)
                noisy_images.append(noisy_image)
        
        return torch.cat(noisy_images, dim=0)


def train_simple_diffusion():
    """
    Simple training script for demonstration.
    """
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create model
    model = SimpleDiffusionModel(
        unet_config={
            "in_channels": 3,
            "out_channels": 3,
            "model_channels": 64,
            "channel_mult": (1, 2, 4),
            "num_res_blocks": 2,
            "use_attention": False  # Disable for faster training
        },
        scheduler_type="DDPM",
        num_train_timesteps=1000
    )
    
    print(f"Model has {model.get_model_size():,} parameters")
    
    # Create dataset
    dataset = SimpleImageDataset(
        data_type="synthetic",
        image_size=64,
        num_samples=1000
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0  # Set to 0 for compatibility
    )
    
    # Create trainer
    trainer = DiffusionTrainer(
        model=model,
        device=device,
        learning_rate=1e-4,
        use_ema=False  # Disable EMA for demo simplicity
    )
    
    # Training loop
    num_epochs = 10
    print(f"Training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        avg_loss = trainer.train_epoch(dataloader, epoch)
        print(f"Epoch {epoch}: Average Loss = {avg_loss:.4f}")
        
        # Sample images every few epochs
        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print("Generating sample images...")
            sample_images = trainer.sample_images(num_samples=4, image_size=(64, 64))
            
            # Convert to displayable format
            sample_images = (sample_images + 1) / 2  # Scale from [-1,1] to [0,1]
            sample_images = torch.clamp(sample_images, 0, 1)
            
            # Save samples
            os.makedirs("samples", exist_ok=True)
            for i, img in enumerate(sample_images):
                img_pil = transforms.ToPILImage()(img.cpu())
                img_pil.save(f"samples/epoch_{epoch}_sample_{i}.png")
    
    # Save final model
    os.makedirs("checkpoints", exist_ok=True)
    trainer.save_checkpoint(f"checkpoints/final_model.pt", num_epochs, avg_loss)
    
    # Plot training curve
    trainer.plot_losses("training_losses.png")
    
    print("Training completed!")


if __name__ == "__main__":
    train_simple_diffusion()