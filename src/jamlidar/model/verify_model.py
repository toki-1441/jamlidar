import torch
from jamlidar.model.config import DeepSeekJambaConfig
from jamlidar.model.model import DeepSeekJamba

def test_model_forward():
    print("Initializing Model...")
    config = DeepSeekJambaConfig()
    # Use smaller config for quick test
    config.hidden_size = 64
    config.num_layers = 4
    config.num_heads = 4
    config.kv_lora_rank = 16
    config.n_map_tokens = 100
    config.n_map_tokens = 100
    config.n_prompt_tokens = 30
    
    # Force CPU and Fallback for this test environment
    # (Because GPU is incompatible with PyTorch version)
    config.use_mamba_kernels = False
    device = "cpu"
    print(f"Using device: {device} (Forced due to environment issues)")
    
    model = DeepSeekJamba(config).to(device)
    
    # Dummy Inputs
    B = 2
    map_data = torch.randn(B, config.n_map_tokens, config.hidden_size).to(device)
    init_pose = torch.randn(B, 3).to(device)
    traj_prompt = torch.randn(B, 30, 2).to(device)
    lidar_scan = torch.randn(B, 1080).to(device)
    
    # Create Static Map Cache (Simulated)
    # In real usage, this comes from a pre-computation step.
    # Here we just make a random tensor of correct shape.
    # Shape: (B, N_map, Rank)
    map_static_cache = torch.randn(B, config.n_map_tokens, config.kv_lora_rank).to(device)
    
    print("\n=== Input Data Shapes ===")
    print(f"Map Data:        {map_data.shape}")
    print(f"Init Pose:       {init_pose.shape}")
    print(f"Traj Prompt:     {traj_prompt.shape}")
    print(f"LiDAR Scan:      {lidar_scan.shape}")
    print(f"Map Static Cache:{map_static_cache.shape}")
    print("=========================\n")

    print("Running Forward Pass...")
    traj, speed, loc = model(
        map_data=map_data,
        init_pose=init_pose,
        traj_prompt=traj_prompt,
        lidar_scan=lidar_scan,
        map_static_cache=map_static_cache
    )
    
    print("Checking Shapes...")
    print(f"Trajectory: {traj.shape} (Expected: [{B}, 30, 2])")
    print(f"Speed: {speed.shape} (Expected: [{B}, 30, 1])")
    print(f"Localization: {loc.shape} (Expected: [{B}, 3])")
    
    assert traj.shape == (B, 30, 2)
    assert speed.shape == (B, 30, 1)
    assert loc.shape == (B, 3)
    
    print("Test Passed!")

    # Benchmarking
    print("\n=== Speed Benchmark (10 runs) ===")
    import time
    
    # Warmup
    print("Warming up...")
    for _ in range(2):
        _ = model(map_data, init_pose, traj_prompt, lidar_scan, map_static_cache)
        
    print("Running benchmark...")
    times = []
    for i in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(map_data, init_pose, traj_prompt, lidar_scan, map_static_cache)
        end = time.perf_counter()
        times.append(end - start)
        print(f"Run {i+1}: {(end - start)*1000:.2f} ms")
        
    avg_time = sum(times) / len(times)
    print(f"Average Inference Time: {avg_time*1000:.2f} ms")
    print(f"Estimated Frequency: {1.0/avg_time:.2f} Hz")
    print("Note: This benchmark uses the pure-PyTorch fallback for Mamba, which is significantly slower than the optimized CUDA kernel.")
    print("=================================\n")

if __name__ == "__main__":
    test_model_forward()
