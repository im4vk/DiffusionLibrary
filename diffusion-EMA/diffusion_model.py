"""
Main Diffusion Model Implementation

This module contains the core diffusion model that ties together the U-Net
and noise scheduler to implement the complete diffusion process.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Union
import numpy as np

from unet import SimpleUNet
from noise_scheduler import DDPMScheduler, DDIMScheduler


class SimpleDiffusionModel(nn.Module):
    """
    Simple Diffusion Model for Image Generation
    
    This class implements the complete diffusion pipeline:
    1. Forward process: Add noise to images
    2. Training: Learn to predict and remove noise
    3. Sampling: Generate images from noise
    
    The model learns to reverse the noise addition process, allowing it
    to generate realistic images by starting from pure noise.
    """
    
    def __init__(
        self,
        unet_config: Optional[dict] = None,
        scheduler_type: str = "DDPM",
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        prediction_type: str = "epsilon"  # "epsilon" for noise prediction, "v_prediction" for v-parameterization
    ):
        """
        Initialize the diffusion model.
        
        Args:
            unet_config: Configuration for the U-Net model
            scheduler_type: Type of scheduler ("DDPM" or "DDIM")
            num_train_timesteps: Number of diffusion timesteps
            beta_start: Starting noise level
            beta_end: Ending noise level
            prediction_type: What the model should predict ("epsilon" or "v_prediction")
        """
        super().__init__()
        
        # Default U-Net configuration
        if unet_config is None:
            unet_config = {
                "in_channels": 3,
                "out_channels": 3,
                "model_channels": 64,
                "num_res_blocks": 2,
                "attention_resolutions": (16, 8),
                "channel_mult": (1, 2, 4),
                "use_attention": True
            }
        
        # Initialize U-Net
        self.unet = SimpleUNet(**unet_config)
        
        # Initialize scheduler
        if scheduler_type == "DDPM":
            self.scheduler = DDPMScheduler(
                num_train_timesteps=num_train_timesteps,
                beta_start=beta_start,
                beta_end=beta_end
            )
        elif scheduler_type == "DDIM":
            self.scheduler = DDIMScheduler(
                num_train_timesteps=num_train_timesteps,
                beta_start=beta_start,
                beta_end=beta_end
            )
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")
        
        self.prediction_type = prediction_type
        self.num_train_timesteps = num_train_timesteps
    
    def forward(self, images: torch.Tensor, timesteps: Optional[torch.Tensor] = None) -> dict:
        """
        Forward pass for training.
        
        This implements the training objective of diffusion models:
        1. Sample random timesteps
        2. Add noise to images according to the timestep
        3. Predict the noise using the U-Net
        4. Compute the loss between predicted and actual noise
        
        Args:
            images: Clean images [batch_size, channels, height, width]
            timesteps: Specific timesteps to use (optional)
            
        Returns:
            Dictionary with loss and intermediate values
        """
        batch_size = images.shape[0]
        device = images.device
        
        # Sample random timesteps if not provided
        if timesteps is None:
            timesteps = torch.randint(0, self.num_train_timesteps, (batch_size,), device=device)
        
        # Sample noise
        noise = torch.randn_like(images)
        
        # Add noise to images
        noisy_images = self.scheduler.add_noise(images, noise, timesteps)
        
        # Predict noise using U-Net
        if self.prediction_type == "epsilon":
            # Standard noise prediction
            target = noise
        elif self.prediction_type == "v_prediction":
            # v-parameterization: target = alpha_t * noise - sigma_t * x_0
            alpha_t = torch.sqrt(self.scheduler.alphas_cumprod[timesteps])
            sigma_t = torch.sqrt(1 - self.scheduler.alphas_cumprod[timesteps])
            
            # Reshape for broadcasting
            while len(alpha_t.shape) < len(images.shape):
                alpha_t = alpha_t.unsqueeze(-1)
                sigma_t = sigma_t.unsqueeze(-1)
            
            target = alpha_t * noise - sigma_t * images
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")
        
        # Get model prediction
        model_output = self.unet(noisy_images, timesteps)
        
        # Compute loss (simple MSE)
        loss = nn.functional.mse_loss(model_output, target)
        
        return {
            "loss": loss,
            "model_output": model_output,
            "target": target,
            "noisy_images": noisy_images,
            "timesteps": timesteps
        }
    
    @torch.no_grad()
    def sample(
        self,
        batch_size: int = 1,
        image_size: Tuple[int, int] = (64, 64),
        channels: int = 3,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        device: str = "cpu"
    ) -> torch.Tensor:
        """
        Generate images by sampling from the learned distribution.
        
        This implements the reverse diffusion process:
        1. Start with pure noise
        2. Iteratively denoise using the trained U-Net
        3. Return the final clean images
        
        Args:
            batch_size: Number of images to generate
            image_size: Size of images to generate (height, width)
            channels: Number of image channels
            num_inference_steps: Number of denoising steps (None = use all)
            eta: Amount of randomness in DDIM sampling (0 = deterministic)
            generator: Random number generator for reproducibility
            device: Device to generate on
            
        Returns:
            Generated images [batch_size, channels, height, width]
        """
        # Initialize with pure noise
        shape = (batch_size, channels, image_size[0], image_size[1])
        
        if generator is not None:
            current_sample = torch.randn(shape, generator=generator, device=device)
        else:
            current_sample = torch.randn(shape, device=device)
        
        # Set up timesteps
        if isinstance(self.scheduler, DDIMScheduler) and num_inference_steps is not None:
            self.scheduler.set_timesteps(num_inference_steps)
            timesteps = self.scheduler.timesteps
        else:
            timesteps = torch.arange(self.num_train_timesteps - 1, -1, -1)
            if num_inference_steps is not None:
                step = len(timesteps) // num_inference_steps
                timesteps = timesteps[::step]
        
        # Move timesteps to device
        timesteps = timesteps.to(device)
        
        # Iteratively denoise
        for i, t in enumerate(timesteps):
            # Create timestep tensor
            timestep_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # Get model prediction
            if self.prediction_type == "epsilon":
                model_output = self.unet(current_sample, timestep_batch)
            elif self.prediction_type == "v_prediction":
                # Convert v-prediction to noise prediction
                v_pred = self.unet(current_sample, timestep_batch)
                alpha_t = torch.sqrt(self.scheduler.alphas_cumprod[t])
                sigma_t = torch.sqrt(1 - self.scheduler.alphas_cumprod[t])
                model_output = alpha_t * v_pred + sigma_t * current_sample
            
            # Take denoising step
            if isinstance(self.scheduler, DDIMScheduler):
                current_sample = self.scheduler.step(model_output, t, current_sample, eta=eta)
            else:
                current_sample = self.scheduler.step(model_output, t, current_sample)
                
                # Add noise for DDPM (except for the last step)
                if i < len(timesteps) - 1:
                    variance = self.scheduler.get_variance(t)
                    if variance > 0:
                        noise = torch.randn_like(current_sample)
                        current_sample = current_sample + torch.sqrt(variance) * noise
        
        return current_sample
    
    @torch.no_grad()
    def interpolate(
        self,
        images1: torch.Tensor,
        images2: torch.Tensor,
        num_interpolation_steps: int = 10,
        interpolation_timestep: int = 500
    ) -> torch.Tensor:
        """
        Interpolate between two images in the latent space.
        
        This demonstrates how diffusion models can smoothly transition
        between different images by mixing their noisy representations.
        
        Args:
            images1: First set of images
            images2: Second set of images
            num_interpolation_steps: Number of interpolation steps
            interpolation_timestep: Timestep to interpolate at
            
        Returns:
            Interpolated images
        """
        device = images1.device
        batch_size = images1.shape[0]
        
        # Add noise to both sets of images
        noise1 = torch.randn_like(images1)
        noise2 = torch.randn_like(images2)
        
        timesteps = torch.full((batch_size,), interpolation_timestep, device=device)
        
        noisy_images1 = self.scheduler.add_noise(images1, noise1, timesteps)
        noisy_images2 = self.scheduler.add_noise(images2, noise2, timesteps)
        
        # Interpolate in noise space
        interpolated_images = []
        for i in range(num_interpolation_steps + 1):
            alpha = i / num_interpolation_steps
            interpolated_noisy = (1 - alpha) * noisy_images1 + alpha * noisy_images2
            
            # Denoise from the interpolation timestep
            current_sample = interpolated_noisy
            timesteps_to_run = torch.arange(interpolation_timestep - 1, -1, -1)
            
            for t in timesteps_to_run:
                timestep_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
                model_output = self.unet(current_sample, timestep_batch)
                current_sample = self.scheduler.step(model_output, t, current_sample)
            
            interpolated_images.append(current_sample)
        
        return torch.stack(interpolated_images, dim=1)  # [batch, steps, channels, height, width]
    
    def get_model_size(self) -> int:
        """Get the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the diffusion model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create model
    model = SimpleDiffusionModel(
        unet_config={
            "in_channels": 3,
            "out_channels": 3,
            "model_channels": 64,
            "channel_mult": (1, 2, 4)
        },
        scheduler_type="DDPM",
        num_train_timesteps=1000
    ).to(device)
    
    print(f"Model has {model.get_model_size():,} parameters")
    
    # Test training forward pass
    batch_size = 4
    images = torch.randn(batch_size, 3, 64, 64, device=device)
    
    model.train()
    result = model(images)
    print(f"Training loss: {result['loss'].item():.4f}")
    
    # Test sampling
    model.eval()
    generated_images = model.sample(
        batch_size=2,
        image_size=(64, 64),
        device=device
    )
    print(f"Generated images shape: {generated_images.shape}")
    
    print("All tests passed!")