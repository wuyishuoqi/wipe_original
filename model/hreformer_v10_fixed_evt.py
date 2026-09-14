"""HreformerV10 ablation with two fully active EVT blocks."""

import torch
import torch.nn as nn

from model.hreformer_v10 import (
  HreformerV10,
  StabilizedEVTSpatialAttention,
  _init_weights,
)


class FixedEVTStack(nn.Module):
  """Apply two EVT blocks sequentially without a weak residual gate."""

  def __init__(
    self,
    channels: int = 128,
    heads: int = 4,
    gamma_init: float = 0.15,
  ):
    super().__init__()
    self.primary = StabilizedEVTSpatialAttention(
      channels=channels,
      num_heads=heads,
      gamma_init=gamma_init,
    )
    self.secondary = StabilizedEVTSpatialAttention(
      channels=channels,
      num_heads=heads,
      gamma_init=gamma_init,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.secondary(self.primary(x))


class HreformerV10FixedEVT(HreformerV10):
  """Replace the weak-gated EVT stack with a fixed two-block EVT stack."""

  def __init__(self, nInChannel: int, nOutChannel: int):
    super().__init__(nInChannel, nOutChannel)
    self.evt = FixedEVTStack(channels=128, heads=4, gamma_init=0.15)
    self.evt.apply(_init_weights)
