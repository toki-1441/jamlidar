from dataclasses import dataclass

@dataclass
class DeepSeekJambaConfig:
    """Configuration for DeepSeek-Jamba model."""
    # Input
    num_lidar_points: int = 1080
    
    # Embedding
    patch_kernel: int = 4
    patch_stride: int = 4
    hidden_size: int = 256
    
    # Backbone (Jamba)
    num_layers: int = 4  # Total layers
    mamba_ratio: int = 7 # Ratio of Mamba layers to Attention layers (7:1 means 7 Mamba then 1 Attention)
    
    # Mamba
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    
    # MLA (Multi-Head Latent Attention)
    num_heads: int = 4
    kv_lora_rank: int = 64 # Compression rank for KV
    q_lora_rank: int = 0   # 0 means no compression for Query (optional)
    rope_theta: float = 10000.0
    
    # MoE (DeepSeek-MoE)
    num_experts: int = 64
    num_shared_experts: int = 2
    top_k: int = 2
    moe_layer_freq: int = 1 # Apply MoE every N layers (1 = every layer)

    # Mamba Runtime
    use_mamba_kernels: bool = True # Set to False to force fallback (e.g. on CPU)
    
    # Map-Aware Specifics
    n_map_tokens: int = 1024  # Size of the static map cache
    n_prompt_tokens: int = 30 # Size of the trajectory prompt
    rope_theta: float = 10000.0 # RoPE base frequencyevery layer)
    
    # Output
    prediction_horizon: int = 30 # steps
    
    def __post_init__(self):
        # Calculated properties
        self.seq_len = self.num_lidar_points // self.patch_stride
