import torch
import torch.nn as nn
from .config import DeepSeekJambaConfig
from .mla import MultiHeadLatentAttention
from .moe import DeepSeekMoE

# Try to import Mamba, otherwise use fallback
try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("Warning: mamba_ssm not found. Using slow pure-PyTorch fallback.")

class MambaFallback(nn.Module):
    """
    Simplified Mamba layer for fallback.
    Uses a simple Gated CNN + Linear projection to mimic the interface.
    NOT a true SSM, just a placeholder for structural correctness.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.d_model = config.hidden_size
        self.d_state = config.d_state
        self.d_conv = config.d_conv
        self.expand = config.expand
        self.d_inner = self.expand * self.d_model
        
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, H)
        B, L, H = x.shape
        
        xz = self.in_proj(x) # (B, L, 2*D_inner)
        x_proj, z = xz.chunk(2, dim=-1)
        
        # Conv
        x_conv = x_proj.transpose(1, 2) # (B, D_inner, L)
        x_conv = self.conv1d(x_conv)[:, :, :L] # Causal padding
        x_conv = x_conv.transpose(1, 2)
        
        x_conv = self.act(x_conv)
        
        # Gating (Simplified SSM replacement)
        y = x_conv * F.silu(z)
        
        return self.out_proj(y)
        
import torch.nn.functional as F

class JambaBlock(nn.Module):
    def __init__(self, config: DeepSeekJambaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        
        # Determine if this is an Attention layer or Mamba layer
        # Ratio 7:1 means every 8th layer is Attention (0-6 Mamba, 7 Attn, ...)
        self.is_attention = (layer_idx + 1) % (config.mamba_ratio + 1) == 0
        
        self.norm = nn.LayerNorm(config.hidden_size)
        
        if self.is_attention:
            self.mixer = MultiHeadLatentAttention(config)
        else:
            # Use Mamba if available AND requested
            if MAMBA_AVAILABLE and config.use_mamba_kernels:
                self.mixer = Mamba(
                    d_model=config.hidden_size,
                    d_state=config.d_state,
                    d_conv=config.d_conv,
                    expand=config.expand
                )
            else:
                self.mixer = MambaFallback(config)
                
        # MoE Layer (FFN replacement)
        # Apply MoE every N layers
        if (layer_idx + 1) % config.moe_layer_freq == 0:
            self.moe = DeepSeekMoE(config)
        else:
            self.moe = DeepSeekMoE(config)
            
        self.norm_moe = nn.LayerNorm(config.hidden_size)

    def forward(self, x: torch.Tensor, map_static_cache: torch.Tensor = None) -> torch.Tensor:
        # Mixer (Mamba or Attention)
        residual = x
        x = self.norm(x)
        
        if self.is_attention:
            x = self.mixer(x, map_static_cache=map_static_cache)
        else:
            x = self.mixer(x)
            
        x = residual + x
        
        # MoE
        residual = x
        x = self.norm_moe(x)
        x = self.moe(x)
        x = residual + x
        
        return x

class DeepSeekJambaModel(nn.Module):
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            JambaBlock(config, i) for i in range(config.num_layers)
        ])
        self.norm_f = nn.LayerNorm(config.hidden_size)

    def forward(self, x: torch.Tensor, map_static_cache: torch.Tensor = None) -> torch.Tensor:
        # x: (B, L, H) from embedding
        for layer in self.layers:
            x = layer(x, map_static_cache=map_static_cache)
        x = self.norm_f(x)
        return x
