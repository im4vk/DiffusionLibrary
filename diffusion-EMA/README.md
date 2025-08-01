# Simple AI Diffusion Library

A comprehensive, educational implementation of diffusion models for image generation. This library demonstrates how stable diffusion works from the ground up, with clear explanations and working code.

## 🎯 What You'll Learn

This library teaches you:
- **Forward Diffusion Process**: How clean images gradually become noise
- **Reverse Diffusion Process**: How models learn to generate images from noise
- **U-Net Architecture**: The neural network that predicts and removes noise
- **Noise Scheduling**: How to control the noise addition/removal process
- **Training Process**: How to train diffusion models from scratch
- **Sampling Methods**: Different ways to generate images (DDPM vs DDIM)

## 📚 Core Concepts Explained

### What is Diffusion?

Diffusion models work by learning to reverse a gradual noise addition process:

1. **Forward Process**: Take a clean image and gradually add noise over T timesteps until it becomes pure noise
2. **Reverse Process**: Train a neural network to remove noise step by step, recovering the original image
3. **Generation**: Start with pure noise and use the trained network to generate new images

### Key Components

- **U-Net**: The neural network that predicts noise in images
- **Noise Scheduler**: Controls how much noise to add/remove at each timestep
- **Time Embedding**: Tells the network which timestep we're at in the process
- **Loss Function**: Trains the network to predict the exact noise that was added

## 🚀 Quick Start

### Installation

```bash
cd zzdiffusion
pip install -r requirements.txt
```

### Run the Interactive Demo

```bash
python demo.py --demo all
```

This will show you:
- Forward diffusion (image → noise)
- Training process on synthetic data
- Reverse diffusion (noise → image)
- Image interpolation

### Basic Usage

```python
from diffusion_model import SimpleDiffusionModel
from trainer import DiffusionTrainer, SimpleImageDataset
import torch

# Create a simple diffusion model
model = SimpleDiffusionModel(
    unet_config={
        "in_channels": 3,
        "out_channels": 3,
        "model_channels": 64,
        "channel_mult": (1, 2, 4)
    },
    scheduler_type="DDPM",
    num_train_timesteps=1000
)

# Generate images (after training)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

generated_images = model.sample(
    batch_size=4,
    image_size=(64, 64),
    device=device
)
```

## 📁 File Structure

```
zzdiffusion/
├── README.md              # This file
├── requirements.txt       # Dependencies
├── noise_scheduler.py     # DDPM and DDIM schedulers
├── unet.py               # U-Net architecture
├── diffusion_model.py    # Main diffusion model
├── trainer.py            # Training utilities
├── demo.py               # Interactive demonstrations
└── utils.py              # Helper functions
```

## 🧠 Understanding Each Component

### 1. Noise Scheduler (`noise_scheduler.py`)

Controls the noise addition/removal process:

```python
from noise_scheduler import DDPMScheduler

scheduler = DDPMScheduler(num_train_timesteps=1000)

# Add noise to an image
noisy_image = scheduler.add_noise(clean_image, noise, timestep)

# Remove noise during sampling
less_noisy = scheduler.step(predicted_noise, timestep, noisy_image)
```

**Key Concepts:**
- **Beta Schedule**: How much noise to add at each timestep
- **Alpha Values**: How much of the original signal to keep
- **Forward Process**: q(x_t | x_{t-1}) - adding noise
- **Reverse Process**: p(x_{t-1} | x_t) - removing noise

### 2. U-Net Architecture (`unet.py`)

The neural network that learns to predict noise:

```python
from unet import SimpleUNet

unet = SimpleUNet(
    in_channels=3,      # RGB images
    out_channels=3,     # Predict RGB noise
    model_channels=64,  # Base channel count
    channel_mult=(1, 2, 4)  # Channel multipliers per level
)

# Predict noise in a noisy image
predicted_noise = unet(noisy_image, timestep)
```

**Architecture Features:**
- **Encoder**: Downsamples image while increasing channels
- **Decoder**: Upsamples back to original size
- **Skip Connections**: Preserve fine details
- **Time Embedding**: Incorporates timestep information
- **Attention Blocks**: Focus on relevant image regions

### 3. Diffusion Model (`diffusion_model.py`)

Combines U-Net and scheduler for the complete process:

```python
from diffusion_model import SimpleDiffusionModel

model = SimpleDiffusionModel()

# Training forward pass
result = model(clean_images)
loss = result["loss"]

# Generate new images
generated = model.sample(batch_size=4, image_size=(64, 64))
```

### 4. Training (`trainer.py`)

Handles the complete training process:

```python
from trainer import DiffusionTrainer, SimpleImageDataset

# Create dataset
dataset = SimpleImageDataset(data_type="synthetic", num_samples=1000)

# Train the model
trainer = DiffusionTrainer(model, device="cuda")
trainer.train_epoch(dataloader, epoch=0)

# Generate samples
samples = trainer.sample_images(num_samples=16)
```

## 🔬 Mathematical Foundation

### Forward Diffusion Process

The forward process gradually adds Gaussian noise:

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)
```

Where:
- `x_t` is the image at timestep t
- `β_t` is the noise schedule
- `N(μ, σ²)` is a Gaussian distribution

### Reverse Diffusion Process

The reverse process learns to remove noise:

```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

The neural network predicts the mean `μ_θ(x_t, t)` by predicting the noise.

### Training Objective

The model learns to predict the noise that was added:

```
L = E[||ε - ε_θ(x_t, t)||²]
```

Where:
- `ε` is the actual noise added
- `ε_θ(x_t, t)` is the network's prediction

## 🎮 Interactive Examples

### Demo 1: Forward Diffusion
```bash
python demo.py --demo forward
```
Shows how a clean image gradually becomes noise.

### Demo 2: Training Process
```bash
python demo.py --demo training
```
Trains a model on synthetic data and shows learning progress.

### Demo 3: Reverse Diffusion
```bash
python demo.py --demo reverse
```
Generates images from noise step by step.

### Demo 4: Interpolation
```bash
python demo.py --demo interpolation
```
Smoothly transitions between different images.

## 🔧 Customization

### Create Your Own Dataset

```python
from trainer import SimpleImageDataset

# Use your own images
dataset = SimpleImageDataset(
    data_type="custom",
    data_path="/path/to/your/images",
    image_size=64
)
```

### Modify the U-Net

```python
# Larger model for better quality
unet_config = {
    "model_channels": 128,
    "channel_mult": (1, 2, 4, 8),
    "num_res_blocks": 3,
    "use_attention": True
}

model = SimpleDiffusionModel(unet_config=unet_config)
```

### Different Sampling Methods

```python
# DDPM (slower, higher quality)
model = SimpleDiffusionModel(scheduler_type="DDPM")

# DDIM (faster, deterministic)
model = SimpleDiffusionModel(scheduler_type="DDIM")
```

## 📊 Understanding the Results

### Training Metrics
- **Loss**: Should decrease over time (model getting better at predicting noise)
- **Sample Quality**: Generated images should become more realistic

### Sampling Parameters
- **num_inference_steps**: More steps = better quality but slower
- **eta**: Controls randomness in DDIM sampling (0 = deterministic)

## 🚨 Common Issues & Solutions

### Training Issues
- **Loss not decreasing**: Try lower learning rate or smaller model
- **Mode collapse**: Increase dataset diversity or model capacity
- **Memory issues**: Reduce batch size or image resolution

### Sampling Issues
- **Poor quality**: Train longer or use more inference steps
- **Slow generation**: Use DDIM scheduler or fewer steps

## 🔬 Advanced Topics

### Classifier-Free Guidance
```python
# Not implemented in this simple version, but here's the concept:
# Use conditional training with random drops of condition information
# During sampling, use guidance scale to balance condition following vs diversity
```

### Latent Diffusion
```python
# This simple version works in pixel space
# Stable Diffusion works in latent space (encoded by VAE) for efficiency
```

## 📚 Further Reading

- **Original DDPM Paper**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
- **DDIM Paper**: "Denoising Diffusion Implicit Models" (Song et al., 2020)
- **Stable Diffusion**: "High-Resolution Image Synthesis with Latent Diffusion Models" (Rombach et al., 2022)

## 🤝 Contributing

This is an educational library! Feel free to:
- Add more visualization tools
- Implement additional schedulers
- Create new demo scenarios
- Improve documentation

## 📄 License

MIT License - Feel free to use this for learning and education!

## 🎉 Conclusion

This library gives you a complete understanding of how diffusion models work. You can:

1. **See the process**: Visual demos show each step clearly
2. **Understand the math**: Code comments explain the theory
3. **Experiment freely**: Modify parameters and see results
4. **Build intuition**: Train models and watch them learn

Start with the demos, read the code, and experiment with different settings. Soon you'll have a deep understanding of how stable diffusion creates amazing images from pure noise!

Happy learning! 🚀