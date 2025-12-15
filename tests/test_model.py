import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from jamlidar.model.config import DeepSeekJambaConfig
from jamlidar.model.model import DeepSeekJamba

def test_model_forward():
    print("Testing DeepSeek-Jamba Forward Pass...")
    
    # 1. Initialize Config
    config = DeepSeekJambaConfig(
        num_layers=2, # Small model for testing
        hidden_size=64,
        num_heads=4,
        num_experts=8,
        top_k=2
    )
    print(f"Config: {config}")
    
    # 2. Initialize Model
    model = DeepSeekJamba(config)
    print("Model initialized successfully.")
    
    # 3. Create Dummy Input
    batch_size = 2
    lidar_points = torch.randn(batch_size, config.num_lidar_points)
    print(f"Input shape: {lidar_points.shape}")
    
    # 4. Forward Pass
    try:
        traj, speed = model(lidar_points)
        print("Forward pass successful.")
        print(f"Trajectory Output shape: {traj.shape}") # Should be (B, 30, 2)
        print(f"Speed Output shape: {speed.shape}")      # Should be (B, 30, 1)
        
        assert traj.shape == (batch_size, config.prediction_horizon, 2)
        assert speed.shape == (batch_size, config.prediction_horizon, 1)
        print("Shape verification passed!")
        
    except Exception as e:
        print(f"Forward pass failed: {e}")
        raise e

if __name__ == "__main__":
    test_model_forward()
