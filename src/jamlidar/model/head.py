import torch
import torch.nn as nn
from .config import DeepSeekJambaConfig

class TrajectoryHead(nn.Module):
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.horizon = config.prediction_horizon
        
        # Output: (B, T, 2) -> (x, y) for each step
        self.head = nn.Linear(self.hidden_size, self.horizon * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H)
        out = self.head(x)
        return out.view(-1, self.horizon, 2)

class SpeedHead(nn.Module):
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.horizon = config.prediction_horizon
        
        # Output: (B, T, 1) -> speed for each step
        self.head = nn.Linear(self.hidden_size, self.horizon * 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H)
        out = self.head(x)
        return out.view(-1, self.horizon, 1)

class LocalizationHead(nn.Module):
    """
    Predicts the current global pose (x, y, theta).
    """
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # Output: (B, 3) -> (x, y, theta)
        self.head = nn.Linear(self.hidden_size, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H)
        return self.head(x) # (B, 3)
