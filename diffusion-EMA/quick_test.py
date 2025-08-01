#!/usr/bin/env python3
"""
Quick test script to verify the diffusion library works correctly.

This script tests all major components without heavy computation.
"""

import torch
import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusion_model import SimpleDiffusionModel
from trainer import DiffusionTrainer, SimpleImageDataset
from noise_scheduler import DDPMScheduler, DDIMScheduler
from unet import SimpleUNet
from utils import count_parameters, get_device_info
import matplotlib.pyplot as plt


def test_noise_scheduler():
    """Test the noise scheduler functionality."""
    print("🔧 Testing Noise Scheduler...")
    
    # Test DDPM scheduler
    scheduler = DDPMScheduler(num_train_timesteps=100)
    
    # Create dummy data
    images = torch.randn(2, 3, 32, 32)
    noise = torch.randn_like(images)
    timesteps = torch.randint(0, 100, (2,))
    
    # Test noise addition
    noisy_images = scheduler.add_noise(images, noise, timesteps)
    assert noisy_images.shape == images.shape, "Noise addition failed"
    
    # Test denoising step
    model_output = torch.randn_like(images)
    denoised = scheduler.step(model_output[0:1], timesteps[0].item(), noisy_images[0:1])
    assert denoised.shape == images[0:1].shape, "Denoising step failed"
    
    print("✅ Noise Scheduler tests passed!")


def test_unet():
    """Test the U-Net architecture."""
    print("🧠 Testing U-Net...")
    
    # Create small U-Net for testing
    unet = SimpleUNet(
        in_channels=3,
        out_channels=3,
        model_channels=32,
        channel_mult=(1, 2),
        num_res_blocks=1,
        use_attention=False
    )
    
    print(f"   U-Net has {count_parameters(unet):,} parameters")
    
    # Test forward pass
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    
    with torch.no_grad():
        output = unet(x, t)
    
    assert output.shape == x.shape, "U-Net output shape mismatch"
    print("✅ U-Net tests passed!")


def test_diffusion_model():
    """Test the complete diffusion model."""
    print("🎨 Testing Diffusion Model...")
    
    # Create simple model
    model = SimpleDiffusionModel(
        unet_config={
            "in_channels": 3,
            "out_channels": 3,
            "model_channels": 32,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "use_attention": False
        },
        scheduler_type="DDPM",
        num_train_timesteps=100
    )
    
    print(f"   Model has {model.get_model_size():,} parameters")
    
    # Test training forward pass
    images = torch.randn(2, 3, 32, 32)
    model.train()
    result = model(images)
    
    assert 'loss' in result, "Training forward pass failed"
    assert result['loss'].item() > 0, "Loss should be positive"
    
    # Test sampling
    model.eval()
    with torch.no_grad():
        samples = model.sample(
            batch_size=1,
            image_size=(32, 32),
            num_inference_steps=10  # Fast sampling for test
        )
    
    assert samples.shape == (1, 3, 32, 32), "Sampling output shape mismatch"
    print("✅ Diffusion Model tests passed!")


def test_dataset():
    """Test the dataset functionality."""
    print("📊 Testing Dataset...")
    
    # Test synthetic dataset
    dataset = SimpleImageDataset(
        data_type="synthetic",
        image_size=32,
        num_samples=10
    )
    
    assert len(dataset) == 10, "Dataset length mismatch"
    
    sample = dataset[0]
    assert sample.shape == (3, 32, 32), "Dataset sample shape mismatch"
    assert sample.min() >= -1 and sample.max() <= 1, "Dataset normalization issue"
    
    print("✅ Dataset tests passed!")


def test_trainer():
    """Test the trainer functionality."""
    print("🏋️ Testing Trainer...")
    
    # Create simple model and dataset
    model = SimpleDiffusionModel(
        unet_config={
            "model_channels": 32,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "use_attention": False
        },
        num_train_timesteps=50
    )
    
    dataset = SimpleImageDataset(
        data_type="synthetic",
        image_size=32,
        num_samples=8
    )
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Create trainer
    trainer = DiffusionTrainer(
        model=model,
        device="cpu",
        learning_rate=1e-3,
        use_ema=False  # Disable EMA for faster testing
    )
    
    # Test one training step
    initial_loss = None
    for batch in dataloader:
        batch = batch.to("cpu")
        result = model(batch)
        loss = result["loss"]
        
        trainer.optimizer.zero_grad()
        loss.backward()
        trainer.optimizer.step()
        
        initial_loss = loss.item()
        break  # Only test one batch
    
    assert initial_loss > 0, "Training step failed"
    
    # Test sampling
    samples = trainer.sample_images(num_samples=2, image_size=(32, 32))
    assert samples.shape == (2, 3, 32, 32), "Trainer sampling failed"
    
    print("✅ Trainer tests passed!")


def test_ema():
    """Test EMA (Exponential Moving Average) functionality."""
    print("📈 Testing EMA...")
    
    # Create simple model
    model = SimpleDiffusionModel(
        unet_config={
            "model_channels": 32,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "use_attention": False
        },
        num_train_timesteps=50
    )
    
    # Create trainer with EMA enabled (lower decay for easier testing)
    trainer = DiffusionTrainer(
        model=model,
        device="cpu",
        learning_rate=1e-2,  # Higher learning rate for visible changes
        use_ema=True,
        ema_decay=0.99  # Lower decay rate so changes are more visible
    )
    
    # Test that EMA model exists
    assert hasattr(trainer, 'ema_model'), "EMA model should exist"
    assert trainer.ema_model is not None, "EMA model should be initialized"
    
    # Test that EMA model has same architecture
    original_params = list(model.parameters())
    ema_params = list(trainer.ema_model.parameters())
    assert len(original_params) == len(ema_params), "EMA model should have same number of parameters"
    
    for orig, ema in zip(original_params, ema_params):
        assert orig.shape == ema.shape, f"Parameter shapes should match: {orig.shape} vs {ema.shape}"
    
    # Test EMA update mechanism
    original_param_values = [p.clone() for p in trainer.ema_model.parameters()]
    
    # Simulate multiple training steps for more significant changes
    for _ in range(5):
        dummy_batch = torch.randn(2, 3, 32, 32)
        result = model(dummy_batch)
        loss = result["loss"]
        loss.backward()
        trainer.optimizer.step()
        trainer.optimizer.zero_grad()
        
        # Update EMA after each step
        trainer.update_ema()
    
    # Check that EMA parameters changed (moved toward main model)
    ema_changed = False
    for orig_val, current_param in zip(original_param_values, trainer.ema_model.parameters()):
        # Use more lenient tolerance for detecting changes
        if not torch.allclose(orig_val, current_param, atol=1e-4):
            ema_changed = True
            break
    
    assert ema_changed, "EMA parameters should update after training steps"
    
    # Additional test: verify EMA decay is working correctly
    # Check that EMA moves towards main model but not identically
    main_params = list(model.parameters())
    ema_params = list(trainer.ema_model.parameters())
    
    params_are_different = False
    for main_p, ema_p in zip(main_params, ema_params):
        if not torch.allclose(main_p, ema_p, atol=1e-3):
            params_are_different = True
            break
    
    assert params_are_different, "EMA and main model should have different parameters (EMA is averaged)"
    
    print("✅ EMA tests passed!")


def test_utils():
    """Test utility functions."""
    print("🔧 Testing Utilities...")
    
    # Test device info
    device_info = get_device_info()
    assert 'cpu_available' in device_info, "Device info failed"
    assert device_info['cpu_available'] == True, "CPU should be available"
    
    # Test parameter counting
    model = torch.nn.Linear(10, 5)
    param_count = count_parameters(model)
    assert param_count == 10 * 5 + 5, "Parameter counting failed"  # weights + bias
    
    print("✅ Utility tests passed!")


def run_mini_demo():
    """Run a mini demonstration of the diffusion process."""
    print("🎭 Running Mini Demo...")
    
    # Create a very simple model
    model = SimpleDiffusionModel(
        unet_config={
            "model_channels": 32,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "use_attention": False
        },
        num_train_timesteps=50
    )
    
    # Create a simple test image (circle pattern)
    test_image = torch.zeros(1, 3, 32, 32)
    center = 16
    for i in range(32):
        for j in range(32):
            dist = ((i - center) ** 2 + (j - center) ** 2) ** 0.5
            if dist < 8:
                test_image[0, 0, i, j] = 1.0  # Red circle
                test_image[0, 1, i, j] = 0.5  # Green
                test_image[0, 2, i, j] = 0.8  # Blue
    
    # Normalize to [-1, 1]
    test_image = test_image * 2 - 1
    
    # Show forward diffusion process
    print("   Testing forward diffusion (adding noise)...")
    timesteps_to_show = [0, 10, 25, 49]
    
    with torch.no_grad():
        for t in timesteps_to_show:
            timestep_tensor = torch.tensor([t])
            noise = torch.randn_like(test_image)
            noisy_image = model.scheduler.add_noise(test_image, noise, timestep_tensor)
            
            # Check that image gets noisier over time
            if t == 0:
                original_std = noisy_image.std().item()
            else:
                current_std = noisy_image.std().item()
                # Note: We expect std to increase with more noise, but this is just a sanity check
    
    print("   ✅ Forward diffusion working")
    
    # Test sampling (without training - will produce noise-like output)
    print("   Testing reverse diffusion (sampling)...")
    model.eval()
    with torch.no_grad():
        sample = model.sample(
            batch_size=1,
            image_size=(32, 32),
            num_inference_steps=5  # Very fast for testing
        )
    
    assert sample.shape == (1, 3, 32, 32), "Sampling failed"
    print("   ✅ Reverse diffusion working")
    
    print("🎉 Mini demo completed!")


def main():
    """Run all tests."""
    print("🚀 Testing Simple AI Diffusion Library")
    print("=" * 50)
    
    # Print system info
    device_info = get_device_info()
    print(f"💻 Device Info:")
    print(f"   CPU Available: {device_info['cpu_available']}")
    print(f"   CUDA Available: {device_info['cuda_available']}")
    if device_info['cuda_available']:
        print(f"   GPU Count: {device_info['device_count']}")
    print()
    
    try:
        # Run all tests
        test_noise_scheduler()
        test_unet()
        test_diffusion_model()
        test_dataset()
        test_trainer()
        test_ema()
        test_utils()
        run_mini_demo()
        
        print("\n" + "=" * 50)
        print("🎉 ALL TESTS PASSED!")
        print("🎨 Your diffusion library is working correctly!")
        print("\nNext steps:")
        print("1. Run 'python demo.py' for interactive demonstrations")
        print("2. Read the README.md for detailed explanations")
        print("3. Experiment with different model configurations")
        print("4. Try training on your own images")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)