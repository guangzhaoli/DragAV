"""Small, explicit LoRA projections for the frozen H3 attention stack."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Add the FP32 adapter projection, using BF16 compute on CUDA."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        with torch.autocast(
            device_type=inputs.device.type, dtype=torch.bfloat16, enabled=inputs.is_cuda
        ):
            x = inputs if inputs.is_cuda else inputs.float()
            update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return output + (update * self.scaling).to(output.dtype)


def inject_attention_lora(backbone: nn.Module, rank: int, alpha: float) -> None:
    """Adapt attention and feed-forward projections in both H3 block stacks."""
    for block in (*backbone.transformer_blocks, *backbone.token_refiner.refiner_blocks):
        for name in ("to_q", "to_k", "to_v"):
            layer = getattr(block.attn, name)
            setattr(block.attn, name, LoRALinear(layer, rank, alpha))
        block.attn.to_out[0] = LoRALinear(block.attn.to_out[0], rank, alpha)
        block.ff.net[0].proj = LoRALinear(block.ff.net[0].proj, rank, alpha)
        block.ff.net[2] = LoRALinear(block.ff.net[2], rank, alpha)
