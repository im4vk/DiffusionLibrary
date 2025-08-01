"""
Simple U-Net Architecture for Diffusion Models

This implements a simplified U-Net that learns to predict noise in images.
The U-Net has an encoder (downsampling) path and decoder (upsampling) path
with skip connections, making it excellent for image-to-image tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding to encode the diffusion timestep.
    
    This tells the model what timestep we're at in the diffusion process,
    which is crucial for predicting the right amount of noise to remove.
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        """Convert timestep to sinusoidal embeddings."""
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResnetBlock(nn.Module):
    """
    Residual block with time embedding injection.
    
    This is the basic building block of our U-Net. It processes the image
    while also incorporating information about the current timestep.
    """
    
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        # Skip connection
        if in_channels != out_channels:
            self.skip_connection = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip_connection = nn.Identity()
    
    def forward(self, x, time_emb):
        """
        Forward pass with time embedding injection.
        
        Args:
            x: Input image features [batch, channels, height, width]
            time_emb: Time embedding [batch, time_emb_dim]
        """
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]  # Broadcast to spatial dimensions
        
        h = self.block2(h)
        
        return h + self.skip_connection(x)


class TimestepBlock(nn.Module):
    """
    Wrapper for blocks that need both input and time embedding.
    
    This allows us to use ResNet + Attention blocks in a list while
    properly handling the time embedding parameter.
    """
    
    def __init__(self, resnet_block, attention_block=None, upsample_block=None):
        super().__init__()
        self.resnet_block = resnet_block
        self.attention_block = attention_block
        self.upsample_block = upsample_block
    
    def forward(self, x, time_emb):
        h = self.resnet_block(x, time_emb)
        if self.attention_block is not None:
            h = self.attention_block(h)
        if self.upsample_block is not None:
            h = self.upsample_block(h)
        return h


class AttentionBlock(nn.Module):
    """
    Simple self-attention block for the U-Net.
    
    Attention helps the model focus on relevant parts of the image
    when predicting noise, improving generation quality.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
    
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        
        # Compute queries, keys, values
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for attention computation
        q = q.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]
        k = k.view(B, C, H * W)                   # [B, C, HW]
        v = v.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]
        
        # Compute attention
        attn = torch.bmm(q, k) * (C ** (-0.5))
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        h = torch.bmm(attn, v)
        h = h.permute(0, 2, 1).view(B, C, H, W)
        
        # Project back
        h = self.proj_out(h)
        
        return x + h


class SimpleUNet(nn.Module):
    """
    Simplified U-Net for diffusion models.
    
    This network takes a noisy image and timestep as input and predicts
    the noise that was added to create that noisy image.
    
    Architecture:
    - Encoder: Downsamples the image while increasing channels
    - Bottleneck: Processes the most compressed representation
    - Decoder: Upsamples back to original size with skip connections
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        model_channels: int = 64,
        num_res_blocks: int = 2,
        attention_resolutions: tuple = (16, 8),
        channel_mult: tuple = (1, 2, 4, 8),
        num_heads: int = 8,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.channel_mult = channel_mult
        
        # Time embedding
        time_emb_dim = model_channels * 4
        self.time_embedding = TimeEmbedding(model_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Input projection
        self.input_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)
        
        # Encoder (downsampling path)
        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        
        ch = model_channels
        input_block_chans = [model_channels]
        
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                resnet_block = ResnetBlock(ch, mult * model_channels, time_emb_dim)
                ch = mult * model_channels
                
                # Add attention at specified resolutions
                attention_block = None
                if use_attention and (64 // (2 ** level)) in attention_resolutions:
                    attention_block = AttentionBlock(ch)
                
                self.encoder_blocks.append(TimestepBlock(resnet_block, attention_block))
                input_block_chans.append(ch)
            
            # Downsample (except for the last level)
            if level != len(channel_mult) - 1:
                self.downsample_blocks.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                input_block_chans.append(ch)
        
        # Middle block (bottleneck)
        self.middle_block_1 = ResnetBlock(ch, ch, time_emb_dim)
        self.middle_attention = AttentionBlock(ch) if use_attention else nn.Identity()
        self.middle_block_2 = ResnetBlock(ch, ch, time_emb_dim)
        
        # Decoder (upsampling path)
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()
        
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                # Skip connection from encoder
                ich = input_block_chans.pop()
                resnet_block = ResnetBlock(ch + ich, mult * model_channels, time_emb_dim)
                ch = mult * model_channels
                
                # Add attention at specified resolutions
                attention_block = None
                if use_attention and (64 // (2 ** level)) in attention_resolutions:
                    attention_block = AttentionBlock(ch)
                
                # Upsample (except for the last iteration of the last level)
                upsample_block = None
                if level and i == num_res_blocks:
                    upsample_block = nn.Sequential(
                        nn.Upsample(scale_factor=2, mode='nearest'),
                        nn.Conv2d(ch, ch, 3, padding=1)
                    )
                
                self.decoder_blocks.append(TimestepBlock(resnet_block, attention_block, upsample_block))
        
        # Output projection
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, model_channels),
            nn.SiLU(),
            nn.Conv2d(model_channels, out_channels, 3, padding=1)
        )
    
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the U-Net.
        
        Args:
            x: Noisy images [batch_size, channels, height, width]
            timesteps: Diffusion timesteps [batch_size]
            
        Returns:
            Predicted noise [batch_size, channels, height, width]
        """
        # Time embedding
        t_emb = self.time_embedding(timesteps)
        t_emb = self.time_mlp(t_emb)
        
        # Input convolution
        h = self.input_conv(x)
        hs = [h]
        
        # Encoder path
        encoder_idx = 0
        for level, mult in enumerate(self.channel_mult):
            for _ in range(self.num_res_blocks):
                h = self.encoder_blocks[encoder_idx](h, t_emb)
                hs.append(h)
                encoder_idx += 1
            
            # Downsample
            if level != len(self.channel_mult) - 1:
                h = self.downsample_blocks[level](h)
                hs.append(h)
        
        # Middle block
        h = self.middle_block_1(h, t_emb)   # First ResNet
        h = self.middle_attention(h)        # Attention (if present)
        h = self.middle_block_2(h, t_emb)   # Second ResNet
        
        # Decoder path
        decoder_idx = 0
        for level, mult in list(enumerate(self.channel_mult))[::-1]:
            for i in range(self.num_res_blocks + 1):
                # Skip connection
                h = torch.cat([h, hs.pop()], dim=1)
                h = self.decoder_blocks[decoder_idx](h, t_emb)
                decoder_idx += 1
        
        # Output
        h = self.output_conv(h)
        
        return h


def count_parameters(model):
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the U-Net
    model = SimpleUNet(
        in_channels=3,
        out_channels=3,
        model_channels=64,
        channel_mult=(1, 2, 4)
    )
    
    print(f"Model has {count_parameters(model):,} parameters")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 64, 64)
    t = torch.randint(0, 1000, (batch_size,))
    
    with torch.no_grad():
        output = model(x, t)
        
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("Forward pass successful!")