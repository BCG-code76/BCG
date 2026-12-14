import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftHistogram(nn.Module):
    """
    可微分直方图层：通过径向基函数(RBF)模拟直方图分箱
    """
    def __init__(self, bins=32, min_val=0.0, max_val=1.0, sigma=0.02):
        super().__init__()
        self.bins = bins
        self.sigma = sigma
        self.register_buffer('bin_centers', torch.linspace(min_val, max_val, bins))

    def forward(self, x):
        # x: [B, C, H, W] -> [B, C, H*W, 1]
        b, c, h, w = x.shape
        x_flat = x.view(b, c, -1, 1)
        centers = self.bin_centers.view(1, 1, 1, self.bins)
        
        weights = torch.exp(-torch.pow(x_flat - centers, 2) / (2 * self.sigma ** 2))
        # 先对每个像素在 bins 维度归一化为软分配概率，再求空间平均
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
        hist = torch.mean(weights, dim=2) # [B, C, bins]
        return hist


class ColorStatisticEncoder(nn.Module):
    """
    色彩统计专用编码器：输出 3 个解耦的色彩统计 Token（直方图视角、统计矩视角、隐式语义视角）
    """
    def __init__(self, in_channels=3, hidden_dim=64, output_dim=1024):
        super().__init__()
        self.soft_hist = SoftHistogram(bins=32)
        
        self.color_mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # 分别映射到 output_dim，避免过早压缩丢失各统计维度的独立性
        self.hist_proj = nn.Linear(in_channels * 32, output_dim)
        self.stat_proj = nn.Linear(in_channels * 2, output_dim)
        self.sem_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_norm):
        b = x_norm.shape[0]
        # 1. 显式直方图 Token [B, 1, D]
        hist_feat = self.soft_hist(x_norm).view(b, -1)
        t_hist = self.hist_proj(hist_feat).unsqueeze(1)
        
        # 2. 低阶统计矩 Token [B, 1, D]
        feat_var, feat_mean = torch.var_mean(x_norm, dim=(2, 3))
        stats_feat = torch.cat([feat_mean, torch.sqrt(feat_var + 1e-6)], dim=1)
        t_stat = self.stat_proj(stats_feat).unsqueeze(1)
        
        # 3. 隐式色彩语义 Token [B, 1, D]
        color_feat = self.color_mlp(x_norm).view(b, -1)
        t_sem = self.sem_proj(color_feat).unsqueeze(1)
        
        return torch.cat([t_hist, t_stat, t_sem], dim=1) # [B, 3, output_dim]


class HistogramLikeEncoder(nn.Module):
    """
    改进版双分支先验条件编码器 (PCE)：
    输出序列长度 N = 19 (16个空间网格Token + 3个色彩统计Token)，
    彻底解决原版 cond_len=1 导致的 Cross-Attention 权重退化问题。
    """
    def __init__(self, output_dim=1024, grid_size=4, dropout_rate=0.3):
        super().__init__()
        self.output_dim = output_dim
        self.grid_size = grid_size
        self.num_spatial_tokens = grid_size * grid_size # 16
        
        # 分支1：空间结构编码器
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)) # [B, 128, 4, 4]
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(128, output_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        # 2D可学习空间位置编码，使去噪主干在 Cross-Attention 时能精准定位病灶空间区域
        self.spatial_pos_embed = nn.Parameter(
            torch.randn(1, self.num_spatial_tokens, output_dim) * 0.02
        )
        
        # 分支2：色彩统计编码器
        self.color_encoder = ColorStatisticEncoder(in_channels=3, output_dim=output_dim)
        
        self.norm = nn.LayerNorm(output_dim)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def forward(self, x):
        # x: [B, 3, H, W] in [-1, 1]
        x_norm = torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)
        
        # 1. 提取空间网格 Token 序列 [B, 16, 1024]
        spa_feat = self.spatial_encoder(x) # [B, 128, 4, 4]
        spa_tokens = spa_feat.flatten(2).transpose(1, 2) # [B, 16, 128]
        spa_tokens = self.spatial_proj(spa_tokens) + self.spatial_pos_embed
        
        # 2. 提取色彩统计 Token 序列 [B, 3, 1024]
        color_tokens = self.color_encoder(x_norm)
        
        # 3. 拼接为多模态条件序列 [B, 19, 1024]
        condition = torch.cat([spa_tokens, color_tokens], dim=1)
        return self.norm(condition)
