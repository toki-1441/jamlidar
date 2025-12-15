import torch
import torch.nn as nn
import math
from .config import DeepSeekJambaConfig

class LidarEmbedding(nn.Module):
    """
    Encodes 1D LiDAR scan into a sequence of tokens.
    Uses 1D CNN to compress 4 points into 1 token.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # Input: (B, 1, 1080) -> Output: (B, Hidden, 270)
        # Kernel=4, Stride=4 reduces length by 4x
        self.conv = nn.Conv1d(
            in_channels=1, 
            out_channels=self.hidden_size, 
            kernel_size=4, 
            stride=4
        )
        self.norm = nn.LayerNorm(self.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1080)
        B, L = x.shape
        x = x.unsqueeze(1) # (B, 1, 1080)
        
        x = self.conv(x) # (B, H, 270)
        x = x.transpose(1, 2) # (B, 270, H)
        x = self.norm(x)
        return x

class MapEmbedding(nn.Module):
    """
    Encodes Map data into tokens.
    For this prototype, we assume the map is already processed into features 
    or we use a simple projection if it's raw grid data.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        # Assuming input is already feature-rich or we project it
        # If input is raw grid patches, we might need a CNN here.
        # For now, simple linear projection for flexibility.
        self.proj = nn.Linear(config.hidden_size, config.hidden_size) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_map, H)
        return self.proj(x)

class InitPoseEmbedding(nn.Module):
    """
    Encodes Initial Pose (x, y, theta) into a single token.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3) -> (B, 1, H)
        x = self.mlp(x)
        return x.unsqueeze(1)

class TrajectoryPromptEmbedding(nn.Module):
    """
    Encodes Trajectory Prompt (Waypoints) into tokens.
    Adds Positional Encoding to respect the sequence order.
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.n_tokens = config.n_prompt_tokens
        
        self.mlp = nn.Sequential(
            nn.Linear(2, self.hidden_size), # (x, y)
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        
        # Learnable Positional Encoding for the prompt sequence
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_tokens, self.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 30, 2)
        x = self.mlp(x) # (B, 30, H)
        
        # Add positional encoding
        if x.shape[1] == self.n_tokens:
             x = x + self.pos_emb
        
        return x
