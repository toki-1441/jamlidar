import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .config import DeepSeekJambaConfig

def apply_rotary_pos_emb(x, cos, sin):
    # x: (B, H, L, D)
    # cos, sin: (1, 1, L, D)
    return (x * cos) + (rotate_half(x) * sin)

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (MLA)
    Compresses KV into a low-rank latent vector to reduce memory usage.
    Supports Static Map Cache for F1TENTH.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.kv_lora_rank = config.kv_lora_rank
        self.rope_theta = config.rope_theta
        
        # Query Projection
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        
        # KV Compression (Down-projection)
        self.kv_down_proj = nn.Linear(self.hidden_size, self.kv_lora_rank, bias=False)
        self.kv_norm = nn.LayerNorm(self.kv_lora_rank)
        
        # KV Decompression (Up-projection)
        self.kv_up_proj = nn.Linear(self.kv_lora_rank, self.hidden_size * 2, bias=False)
        
        # Output Projection
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def _get_rope_embeddings(self, seq_len, device, dtype):
        # Simple RoPE implementation
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim))
        t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)
        return cos.view(1, 1, seq_len, self.head_dim), sin.view(1, 1, seq_len, self.head_dim)

    def forward(self, x: torch.Tensor, map_static_cache: torch.Tensor = None) -> torch.Tensor:
        # x: (B, L_q, H) - Query (LiDAR + State)
        # map_static_cache: (B, L_map, Rank) - Compressed KV for Map (Optional)
        
        B, L_q, H = x.shape
        
        # 1. Query Generation
        q = self.q_proj(x) # (B, L_q, H)
        q = q.view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2) # (B, NumHeads, L_q, HeadDim)
        
        # 2. Key/Value Generation
        # If map_static_cache is provided, we use it as the base KV.
        # We also generate KV from the current input (self-attention part) and concat.
        # For this specific design (Map-Aware), the Attention layer is primarily for Map Matching.
        # So we might ONLY attend to the Map, or Map + Current History.
        # Let's assume we attend to Map + Current Sequence (Causal).
        
        # Current Sequence KV
        c_kv_cur = self.kv_down_proj(x) # (B, L_q, Rank)
        c_kv_cur = self.kv_norm(c_kv_cur)
        
        if map_static_cache is not None:
            # map_static_cache: (B, L_map, Rank)
            # Concat compressed latents
            c_kv_combined = torch.cat([map_static_cache, c_kv_cur], dim=1) # (B, L_map + L_q, Rank)
        else:
            c_kv_combined = c_kv_cur
            
        # Decompress to get full K, V
        kv = self.kv_up_proj(c_kv_combined) # (B, L_total, 2*H)
        k_full, v_full = torch.split(kv, self.hidden_size, dim=-1)
        
        k = k_full.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2) # (B, NumHeads, L_total, HeadDim)
        v = v_full.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 3. RoPE
        # We need to apply RoPE to Q and K.
        # Note: K has length L_map + L_q. The positions should reflect this.
        # Map tokens are at 0..L_map-1, Query tokens are at L_map..L_map+L_q-1
        L_total = k.size(2)
        cos, sin = self._get_rope_embeddings(L_total, x.device, x.dtype)
        
        # Apply to K (all positions)
        k = apply_rotary_pos_emb(k, cos, sin)
        
        # Apply to Q (positions L_map..L_total)
        # We need to slice cos/sin for Q's positions
        q_start_idx = L_total - L_q
        cos_q = cos[:, :, q_start_idx:, :]
        sin_q = sin[:, :, q_start_idx:, :]
        q = apply_rotary_pos_emb(q, cos_q, sin_q)
        
        # 4. Attention
        # (B, NumHeads, L_q, L_total)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # Causal Masking
        # We want Q to attend to all Map tokens, but only past Q tokens.
        # Map part (0..L_map) is fully visible.
        # Query part (L_map..end) is causal.
        mask = torch.ones(L_q, L_total, device=x.device, dtype=torch.bool)
        # Mask out future in the query part
        causal_mask = torch.tril(torch.ones(L_q, L_q, device=x.device, dtype=torch.bool))
        mask[:, q_start_idx:] = causal_mask
        
        # Apply mask
        att = att.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        att = F.softmax(att, dim=-1)
        
        # 5. Output
        y = att @ v # (B, NumHeads, L_q, HeadDim)
        y = y.transpose(1, 2).contiguous().view(B, L_q, H)
        
        return self.o_proj(y)
