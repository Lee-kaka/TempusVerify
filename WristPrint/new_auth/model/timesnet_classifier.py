

import torch
import torch.nn as nn
import torch.nn.functional as F

# ========== Inception Block (2D) ==========
class InceptionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0)
        self.branch3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.out = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1)

    def forward(self, x):
        return self.out(torch.cat([self.branch1(x), self.branch3(x), self.branch5(x)], dim=1))

# ========== 时域周期建模块：TimesBlockPlus ==========
class TimesBlockPlus(nn.Module):
    def __init__(self, d_model, k_periods=3):
        super().__init__()
        self.k = k_periods
        self.inception = InceptionBlock(d_model + 1)  # +1 是为了拼接 timestamp

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.inter_period_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x, timestamps):  # x: [B, T, D], timestamps: [B, T]
        B, T, C = x.shape

        # === 归一化时间戳到 [0, 1] ===
        timestamps = (timestamps - timestamps.min(dim=1, keepdim=True)[0]) / (
            timestamps.max(dim=1, keepdim=True)[0] - timestamps.min(dim=1, keepdim=True)[0] + 1e-8
        )

        # === FFT 提取主频周期长度 ===

        topk = torch.topk(amps, self.k)
        # periods = (T / freqs[topk.indices].float()).round().int()

        periods = (T / freqs[topk.indices.to(freqs.device)].float()).round().int()

        cycle_reps = []
        for i in range(self.k):
            p = periods[i]
            pad = (p - T % p) % p
            padded = F.pad(x, (0, 0, 0, pad))              # [B, T+pad, C]
            ts_pad = F.pad(timestamps, (0, pad))           # [B, T+pad]

            t_new = padded.shape[1]
            x2d = padded.view(B, t_new // p, p, C)         # [B, num_cycles, p, C]
            ts2d = ts_pad.view(B, t_new // p, p).unsqueeze(-1)  # [B, num_cycles, p, 1]
            x2d_with_ts = torch.cat([x2d, ts2d], dim=-1)   # [B, num_cycles, p, C+1]
            x2d_input = x2d_with_ts.permute(0, 3, 1, 2)    # [B, C+1, num_cycles, p]

            out = self.inception(x2d_input)                # [B, C+1, num_cycles, p]
            out = out.permute(0, 2, 3, 1).reshape(B, t_new // p, p, C+1)  # [B, num_cycles, p, C+1]

            rep = out.mean(dim=2)[..., :C]  # [B, num_cycles, C]
            cycle_reps.append(rep * topk.values[i])

        # === 周期融合并编码 ===
        min_cycles = min(rep.shape[1] for rep in cycle_reps)
        truncated = [rep[:, :min_cycles, :] for rep in cycle_reps]
        weights = [topk.values[i] for i in range(len(truncated))]
        fused = sum(w * r for w, r in zip(weights, truncated)) / sum(weights)

        encoded = self.inter_period_encoder(fused)  # [B, num_cycles, C]
        encoded_repeat = F.interpolate(encoded.permute(0, 2, 1), size=T, mode='linear', align_corners=False)
        return encoded_repeat.permute(0, 2, 1)  # [B, T, C]

# ========== Cross-Attention 模块 ==========
class TimeFrequencyFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

    def forward(self, h_time, h_freq):
        Q = self.q_proj(h_time)
        K = self.k_proj(h_freq)
        V = self.v_proj(h_freq)
        A = torch.softmax(Q @ K.transpose(-2, -1) / (Q.size(-1) ** 0.5), dim=-1)
        H = A @ V
        return self.norm(h_time + self.out_proj(H))

# ========== 主分类模型 TFusionNet ==========
class TimesNetClassifier(nn.Module):
    def __init__(self, input_dim=6, d_model=64, n_classes=5, n_blocks=3):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.fusion = TimeFrequencyFusion(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x, timestamps):  # x: [B, T, 6], timestamps: [B, T]
        x_embed = self.embed(x)
        for block in self.blocks:
            x_embed = x_embed + block(x_embed, timestamps)

        ffted = torch.fft.rfft(x, dim=1)                  # [B, T//2, 6]
        power = torch.abs(ffted).mean(dim=2)              # [B, T//2]
        h_freq = power.expand(-1, x_embed.shape[2], -1).permute(0, 2, 1)  # [B, T, D]

        x_fused = self.fusion(x_embed, h_freq)
        x_fused = x_fused.permute(0, 2, 1)
        x_pooled = self.pool(x_fused).squeeze(-1)
        return self.fc(x_pooled)
