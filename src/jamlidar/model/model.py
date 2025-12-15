import torch
import torch.nn as nn
from .config import DeepSeekJambaConfig
from .embedding import LidarEmbedding, MapEmbedding, InitPoseEmbedding, TrajectoryPromptEmbedding
from .backbone import DeepSeekJambaModel
from .head import TrajectoryHead, SpeedHead, LocalizationHead

class DeepSeekJamba(nn.Module):
    def __init__(self, config: DeepSeekJambaConfig):
        super().__init__()
        self.config = config
        
        # 1. Embeddings
        self.map_embedding = MapEmbedding(config)
        self.pose_embedding = InitPoseEmbedding(config)
        self.prompt_embedding = TrajectoryPromptEmbedding(config)
        self.lidar_embedding = LidarEmbedding(config)
        
        # 2. Backbone (Jamba + MoE)
        self.backbone = DeepSeekJambaModel(config)
        
        # 3. Heads
        self.traj_head = TrajectoryHead(config)
        self.speed_head = SpeedHead(config)
        self.loc_head = LocalizationHead(config)

    def forward(self, 
                map_data: torch.Tensor, 
                init_pose: torch.Tensor, 
                traj_prompt: torch.Tensor, 
                lidar_scan: torch.Tensor,
                map_static_cache: torch.Tensor = None):
        """
        Forward pass for Map-Aware DeepSeek-Jamba.
        
        Args:
            map_data: (B, N_map, H) - Pre-processed map features (or raw to be embedded)
            init_pose: (B, 3) - (x, y, theta)
            traj_prompt: (B, 30, 2) - Waypoints
            lidar_scan: (B, 1080) - Raw LiDAR
            map_static_cache: (B, N_map, Rank) - Optional pre-computed KV cache for Map
        """
        
        # 1. Embed Inputs
        # Map Embedding (if cache is NOT provided, we might need to compute it for the first time)
        # However, MLA design expects the cache to be passed if we want to use it as Key/Value.
        # If we want to "encode" the map to create the cache, we would run this.
        # For the main forward pass, we assume map_data is used to generate the "Map Tokens" 
        # that sit at the start of the sequence (if we were doing full attention).
        # BUT, our design says Map is ONLY accessed via Attention (MLA) as KV Cache.
        # So, the "Input Sequence" to Mamba is [InitPose, Prompt, LiDAR].
        # The "Map" is a side-channel memory.
        
        # Sequence Construction: [InitPose, Prompt, LiDAR]
        t_pose = self.pose_embedding(init_pose)     # (B, 1, H)
        t_prompt = self.prompt_embedding(traj_prompt) # (B, 30, H)
        t_lidar = self.lidar_embedding(lidar_scan)    # (B, 270, H)
        
        # Concatenate
        x_seq = torch.cat([t_pose, t_prompt, t_lidar], dim=1) # (B, 1+30+270, H)
        
        # 2. Backbone
        # Pass x_seq through Mamba/Attention layers.
        # Attention layers will attend to map_static_cache (if provided) + x_seq (causal).
        x_feat = self.backbone(x_seq, map_static_cache=map_static_cache) # (B, L, H)
        
        # 3. Pooling / Head Selection
        # We need specific tokens for specific heads.
        
        # Trajectory & Speed: Based on the "Prompt" tokens (refined) OR the last LiDAR token?
        # The spec says: "Refinement" of the prompt.
        # So we should probably take the output corresponding to the Prompt tokens?
        # OR, we use the global context gathered at the end.
        # Let's follow the standard "Last Token" approach for simplicity first, 
        # OR better, use the tokens corresponding to the Prompt positions if we want per-waypoint refinement.
        # But Mamba is causal. The Prompt tokens haven't seen the LiDAR yet!
        # Wait, sequence order matters.
        # If order is [Pose, Prompt, LiDAR], then Prompt tokens only see Pose. They don't see LiDAR.
        # This is bad for "Refinement based on LiDAR".
        # 
        # CORRECT ORDER should be: [Map(Implicit), InitPose, LiDAR, Prompt]?
        # If we put Prompt at the end, it sees LiDAR.
        # BUT, the Prompt is "Instruction". Usually Instructions come first.
        # 
        # Re-reading Spec: "Logic: 入力された「Trajectory Prompt（指示）」に対し、LiDAR情報を加味して**微修正（Refinement）**を加えた最終軌道。"
        # If we use a Transformer, we can have bidirectional attention.
        # But Mamba is strictly causal.
        # 
        # Option A: [Pose, LiDAR, Prompt] -> Prompt sees LiDAR.
        # Option B: [Pose, Prompt, LiDAR] -> We use the LAST token (which saw everything) to generate the WHOLE trajectory.
        # 
        # Let's go with Option B (Standard Encoder-Decoder style where Encoder is the sequence).
        # We use the LAST token of the sequence (which is the last LiDAR token) to predict everything.
        # This is robust.
        
        last_token_feat = x_feat[:, -1, :] # (B, H)
        
        # 4. Heads
        trajectory = self.traj_head(last_token_feat) # (B, 30, 2)
        speed = self.speed_head(last_token_feat)     # (B, 30, 1)
        localization = self.loc_head(last_token_feat) # (B, 3)
        
        return trajectory, speed, localization
