"""HreformerV10 ablation with standard attention instead of EVT."""

import math

import torch
import torch.nn as nn

from model.hreformer_v10 import HreformerV10, _init_weights


class StandardSpatialTransformer(nn.Module):
  """Parameter-matched spatial Transformer without the EVT distance prior."""

  def __init__(self, channels: int, num_heads: int = 4):
    super().__init__()
    if channels % num_heads != 0:
      raise ValueError("channels must be divisible by num_heads")

    self.channels = channels
    self.num_heads = num_heads
    self.head_dim = channels // num_heads
    self.norm1 = nn.LayerNorm(channels)
    self.qkv = nn.Linear(channels, channels * 3, bias=False)
    self.proj = nn.Linear(channels, channels)
    self.norm2 = nn.LayerNorm(channels)
    self.mlp = nn.Sequential(
      nn.Linear(channels, channels * 4),
      nn.GELU(),
      nn.Dropout(0.1),
      nn.Linear(channels * 4, channels),
      nn.Dropout(0.1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    n_tokens = height * width
    tokens = x.flatten(2).transpose(1, 2)
    shortcut = tokens
    normalized = self.norm1(tokens)

    qkv = self.qkv(normalized).reshape(
      batch, n_tokens, 3, self.num_heads, self.head_dim
    ).permute(2, 0, 3, 1, 4)
    query, key, value = qkv[0], qkv[1], qkv[2]
    attention = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
    attention = attention.softmax(dim=-1)

    out = attention @ value
    out = out.transpose(1, 2).reshape(batch, n_tokens, channels)
    out = shortcut + self.proj(out)
    out = out + self.mlp(self.norm2(out))
    return out.transpose(1, 2).reshape(batch, channels, height, width)


class WeakGatedTransformerStack(nn.Module):
  """One full standard Transformer followed by a weak gated second block."""

  def __init__(
    self,
    channels: int = 128,
    heads: int = 4,
    second_gate_init: float = -3.0,
    second_gate_max: float = 0.25,
  ):
    super().__init__()
    self.primary = StandardSpatialTransformer(channels, heads)
    self.secondary = StandardSpatialTransformer(channels, heads)
    self.second_gate_logit = nn.Parameter(torch.tensor(second_gate_init))
    self.second_gate_max = second_gate_max

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    primary = self.primary(x)
    secondary = self.secondary(primary)
    gate = self.second_gate_max * torch.sigmoid(self.second_gate_logit)
    return primary + gate * (secondary - primary)


class HreformerV10NoEVT(HreformerV10):
  """Replace EVT spatial-prior blocks with standard Transformer blocks."""

  def __init__(self, nInChannel: int, nOutChannel: int):
    super().__init__(nInChannel, nOutChannel)
    self.evt = WeakGatedTransformerStack(channels=128, heads=4)
    self.evt.apply(_init_weights)
