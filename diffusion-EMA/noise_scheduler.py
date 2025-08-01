"""
Noise Scheduler for Diffusion Models

This module implements the noise scheduling mechanisms that control how noise
is added during the forward diffusion process and removed during sampling.
"""

import torch
import numpy as np
from typing import Tuple


class DDPMScheduler:
    """
    Denoising Diffusion Probabilistic Models (DDPM) Scheduler
    
    This implements the linear noise schedule from the original DDPM paper.
    The key idea is to gradually add noise to images over T timesteps until
    they become pure noise, then learn to reverse this process.
    """
    
    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.0001, beta_end: float = 0.02):
        """
        Initialize the noise scheduler.
        
        Args:
            num_train_timesteps: Number of diffusion steps
            beta_start: Starting noise level (small)
            beta_end: Ending noise level (larger)
        """
        self.num_train_timesteps = num_train_timesteps
        
        # Create linear noise schedule
        # Beta controls how much noise to add at each step
        self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        
        # Alpha is the complement of beta (how much original signal to keep)
        self.alphas = 1.0 - self.betas
        
        # Alpha_cumprod is the cumulative product of alphas
        # This tells us the total noise level after t steps
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # Shifted version for variance calculations
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # Calculate variance for sampling
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Add noise to original samples according to the noise schedule.
        
        This is the forward diffusion process: x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
        
        Args:
            original_samples: Clean images [batch_size, channels, height, width]
            noise: Random noise tensor (same shape as original_samples)
            timesteps: Which timestep to noise to [batch_size]
            
        Returns:
            Noisy images at the specified timesteps
        """
        # Get the noise coefficients for these timesteps
        sqrt_alpha_prod = torch.sqrt(self.alphas_cumprod[timesteps])
        sqrt_one_minus_alpha_prod = torch.sqrt(1 - self.alphas_cumprod[timesteps])
        
        # Reshape to broadcast properly with image tensors
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        # Apply noise: noisy_image = sqrt(alpha_cumprod) * original + sqrt(1-alpha_cumprod) * noise
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        
        return noisy_samples
    
    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor) -> torch.Tensor:
        """
        One step of the reverse diffusion process (denoising).
        
        Given a model's prediction of the noise, remove some noise from the sample.
        
        Args:
            model_output: The model's prediction of the noise
            timestep: Current timestep
            sample: Current noisy sample
            
        Returns:
            Less noisy sample (one step closer to clean image)
        """
        t = timestep
        
        # Get coefficients for this timestep
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod_prev[t]
        beta_prod_t = 1 - alpha_prod_t
        
        # Compute the previous sample mean
        # This formula comes from the DDPM paper - it's the reverse process mean
        pred_original_sample = (sample - torch.sqrt(beta_prod_t) * model_output) / torch.sqrt(alpha_prod_t)
        pred_sample_direction = torch.sqrt(1 - alpha_prod_t_prev) * model_output
        prev_sample = torch.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction
        
        return prev_sample
    
    def get_variance(self, timestep: int) -> float:
        """Get the variance for sampling at a given timestep."""
        return self.posterior_variance[timestep]


class DDIMScheduler(DDPMScheduler):
    """
    Denoising Diffusion Implicit Models (DDIM) Scheduler
    
    This is a deterministic version that can generate images faster
    by skipping timesteps while maintaining quality.
    """
    
    def __init__(self, num_train_timesteps: int = 1000, num_inference_steps: int = 50, **kwargs):
        super().__init__(num_train_timesteps, **kwargs)
        self.num_inference_steps = num_inference_steps
        
        # Create inference timestep schedule (skip some timesteps)
        step_ratio = num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(0, num_train_timesteps, step_ratio).flip(0)
    
    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor, eta: float = 0.0) -> torch.Tensor:
        """
        DDIM sampling step - deterministic (eta=0) or adds some randomness (eta>0).
        
        Args:
            model_output: Model's noise prediction
            timestep: Current timestep
            sample: Current sample
            eta: Amount of randomness (0 = deterministic, 1 = DDPM-like)
        """
        # Find the index of this timestep in our inference schedule
        prev_timestep = timestep - self.num_train_timesteps // self.num_inference_steps
        
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else torch.tensor(1.0)
        
        beta_prod_t = 1 - alpha_prod_t
        
        # Compute predicted original sample
        pred_original_sample = (sample - torch.sqrt(beta_prod_t) * model_output) / torch.sqrt(alpha_prod_t)
        
        # Compute variance
        variance = eta * torch.sqrt((1 - alpha_prod_t_prev) / (1 - alpha_prod_t)) * torch.sqrt(1 - alpha_prod_t / alpha_prod_t_prev)
        
        # Compute direction pointing to x_t
        pred_sample_direction = torch.sqrt(1 - alpha_prod_t_prev - variance**2) * model_output
        
        # Compute x_{t-1}
        prev_sample = torch.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction
        
        if eta > 0:
            noise = torch.randn_like(sample)
            prev_sample = prev_sample + variance * noise
            
        return prev_sample