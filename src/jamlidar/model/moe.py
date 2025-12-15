import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import DeepSeekJambaConfig

class DeepSeekMoE(nn.Module):
    """
    DeepSeek-MoE: Sparse Mixture of Experts
    Uses a router to select Top-K experts for each token.
    Includes Shared Experts that are always active.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_shared_experts = config.num_shared_experts
        self.top_k = config.top_k
        self.expert_dim = config.hidden_size * 4 # Standard MLP expansion
        
        # Shared Experts (Always active)
        self.shared_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, self.expert_dim),
                nn.SiLU(),
                nn.Linear(self.expert_dim, self.hidden_size)
            ) for _ in range(self.num_shared_experts)
        ])
        
        # Routed Experts (Selected by Router)
        self.routed_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, self.expert_dim),
                nn.SiLU(),
                nn.Linear(self.expert_dim, self.hidden_size)
            ) for _ in range(self.num_experts)
        ])
        
        # Router
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, H = x.shape
        identity = x
        
        # 1. Shared Experts
        shared_out = sum(expert(x) for expert in self.shared_experts)
        
        # 2. Router
        # (B*L, H)
        x_flat = x.view(-1, H)
        router_logits = self.router(x_flat) # (B*L, NumExperts)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # Select Top-K
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        
        # Normalize probabilities
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # 3. Routed Experts Execution
        # This is a naive implementation (looping). 
        # Optimized implementations use scatter/gather or specialized kernels.
        routed_out = torch.zeros_like(x_flat)
        
        # Iterate over all experts (slow but simple for prototype)
        # In production, we would group tokens by expert index.
        for i, expert in enumerate(self.routed_experts):
            # Find tokens that selected this expert
            # mask: (B*L, TopK)
            mask = (top_k_indices == i)
            
            if mask.any():
                # Get indices of tokens that use this expert
                # We need to know WHICH of the top-k slots it filled to get the prob
                batch_indices, k_indices = torch.where(mask)
                
                # Extract tokens
                selected_tokens = x_flat[batch_indices]
                
                # Run expert
                expert_out = expert(selected_tokens)
                
                # Weight by router probability
                probs = top_k_probs[batch_indices, k_indices].unsqueeze(-1)
                
                # Add to output (scatter add)
                routed_out.index_add_(0, batch_indices, expert_out * probs)
        
        routed_out = routed_out.view(B, L, H)
        
        return shared_out + routed_out
