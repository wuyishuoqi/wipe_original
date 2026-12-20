"""HPE-Li (ECCV 2024) baseline adapted to the project's 2D CSI pose pipeline.

Reference:
  Toan D. Gian et al., "HPE-Li: WiFi-enabled Lightweight Dual Selective Kernel
  Convolution for Human Pose Estimation", ECCV 2024.
  Official repository: Toandinh1/HPE-Li-ECCV2024 (OriginalHPE / ECCV 2024).

Flow:
  CSI [B, 9, 114, 3, 3] -> slice tx=0 -> [B, 3, 114, 9]
    -> DSKUnit1 (3 -> 64, M=4, freq-chan SKA) -> AvgPool2d(2, 2) -> [B, 64, 57, 4]
    -> DSKUnit2 (64 -> 128, M=4, freq-chan SKA) -> AvgPool2d(2, 2) -> [B, 128, 28, 2]
    -> PoseRegressionHead (7168 -> 32 -> 64 -> 34) -> [B, 17, 2]
"""

import torch
import torch.nn as nn


class DSKConv(nn.Module):
  """Dual Selective Kernel Convolution with joint frequency-channel attention."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    n_branches: int = 4,
    groups: int = 1,
    reduction: int = 4,
  ):
    super().__init__()
    self.n_branches = n_branches
    self.out_channels = out_channels
    hidden_channels = max(out_channels // reduction, 16)

    self.convs = nn.ModuleList([
      nn.Sequential(
        nn.Conv2d(
          in_channels,
          out_channels,
          kernel_size=3,
          stride=1,
          padding=1 + branch_idx,
          dilation=1 + branch_idx,
          groups=groups,
          bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
      )
      for branch_idx in range(n_branches)
    ])

    self.fc = nn.Sequential(
      nn.Conv1d(out_channels, hidden_channels, kernel_size=1, stride=1),
      nn.BatchNorm1d(hidden_channels),
      nn.ReLU(inplace=True),
    )
    self.fcs = nn.ModuleList([
      nn.Conv1d(hidden_channels, out_channels, kernel_size=1, stride=1)
      for _ in range(n_branches)
    ])
    self.softmax = nn.Softmax(dim=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Multi-scale dilated branch features: [B, M, C, H, W]
    branch_feats = torch.stack([conv(x) for conv in self.convs], dim=1)
    fused = branch_feats.sum(dim=1)

    # Joint frequency-channel descriptor by averaging over time dimension W: [B, C, H]
    freq_chan_desc = fused.mean(dim=3)
    compact = self.fc(freq_chan_desc)

    # Branch selection weights over [B, M, C, H, 1]
    attn_logits = torch.stack([fc(compact) for fc in self.fcs], dim=1)
    attn_weights = self.softmax(attn_logits).unsqueeze(-1)

    return (branch_feats * attn_weights).sum(dim=1)


class DSKUnit(nn.Module):
  """1x1 channel projection followed by DSKConv + BN + ReLU."""

  def __init__(
    self,
    in_features: int,
    mid_features: int,
    out_features: int,
    n_branches: int = 4,
    groups: int = 1,
    reduction: int = 4,
  ):
    super().__init__()
    self.conv1 = nn.Sequential(
      nn.Conv2d(in_features, mid_features, kernel_size=1, stride=1, bias=False),
      nn.BatchNorm2d(mid_features),
      nn.ReLU(inplace=True),
    )
    self.conv2_sk = nn.Sequential(
      DSKConv(
        in_channels=mid_features,
        out_channels=out_features,
        n_branches=n_branches,
        groups=groups,
        reduction=reduction,
      ),
      nn.BatchNorm2d(out_features),
      nn.ReLU(inplace=True),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.conv2_sk(self.conv1(x))


class PoseRegressionHead(nn.Module):
  """Three-layer MLP coordinate regression head from official HPE-Li."""

  def __init__(
    self,
    input_dim: int = 7168,
    output_dim: int = 34,
    hidden_dim: int = 32,
    dropout: float = 0.1,
  ):
    super().__init__()
    self.fc1 = nn.Linear(input_dim, hidden_dim)
    self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
    self.fc3 = nn.Linear(hidden_dim * 2, output_dim)
    self.bn = nn.BatchNorm1d(hidden_dim * 2)
    self.relu = nn.ReLU(inplace=True)
    self.dropout = nn.Dropout(p=dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(x.size(0), -1)
    x = self.dropout(self.relu(self.fc1(x)))
    x = self.dropout(self.relu(self.bn(self.fc2(x))))
    return self.fc3(x)


class HpeLi(nn.Module):
  """ECCV 2024 HPE-Li (OriginalHPE) adapted to [B, 9, 114, 3, 3] -> [B, 17, 2]."""

  def __init__(self, nInChannel: int, nOutChannel: int):
    super().__init__()
    # Retained for compatibility with the project's model constructor API.
    del nInChannel, nOutChannel

    base_channels = 64
    hidden_reg = 32

    self.skunit1 = DSKUnit(
      in_features=3,
      mid_features=base_channels,
      out_features=base_channels,
      n_branches=4,
      groups=1,
      reduction=4,
    )
    self.skunit2 = DSKUnit(
      in_features=base_channels,
      mid_features=base_channels * 2,
      out_features=base_channels * 2,
      n_branches=4,
      groups=1,
      reduction=4,
    )
    self.pool = nn.AvgPool2d(kernel_size=(2, 2))
    self.regression = PoseRegressionHead(
      input_dim=(base_channels * 2) * 28 * 2,
      output_dim=17 * 2,
      hidden_dim=hidden_reg,
      dropout=0.1,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    batch_size = x.size(0)
    # Match WPFormer / HreformerV10 input contract: [B, 9, 114, 3, 3] -> [B, 3, 114, 9]
    x = x[:, :, :, 0, :].permute(0, 3, 2, 1)
    x = self.pool(self.skunit1(x))
    x = self.pool(self.skunit2(x))
    x = self.regression(x)
    return x.reshape(batch_size, 17, 2)
