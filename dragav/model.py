"""Video and text packing, native H3 modulation and strict adapter loading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .lora import inject_attention_lora


@dataclass(frozen=True)
class DragModelConfig:
    lora_rank: int
    lora_alpha: float
    resmem_layers: tuple[int, ...]
    resmem_groups: int
    resmem_pool: int

    def __post_init__(self):
        object.__setattr__(self, "resmem_layers", tuple(self.resmem_layers))
        if not self.resmem_layers or len(set(self.resmem_layers)) != len(self.resmem_layers):
            raise ValueError("Expected distinct motion memory layers")
        if min(self.lora_rank, self.lora_alpha, self.resmem_groups, self.resmem_pool) <= 0:
            raise ValueError("Expected positive LoRA and motion memory parameters")


def patchify_video(latents: torch.Tensor) -> torch.Tensor:
    """H3's channel-first (1,2,2) patch order, producing [B,N,96]."""
    batch, channels, frames, height, width = latents.shape
    if height % 2 or width % 2:
        raise ValueError("Video latent height/width must be divisible by two")
    return (
        latents.reshape(batch, channels, frames, height // 2, 2, width // 2, 2)
        .permute(0, 2, 3, 5, 1, 4, 6)
        .reshape(batch, frames * (height // 2) * (width // 2), channels * 4)
    )


def unpatchify_video(rows: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    batch, channels, frames, height, width = shape
    return (
        rows.reshape(batch, frames, height // 2, width // 2, channels, 2, 2)
        .permute(0, 4, 1, 2, 5, 3, 6)
        .reshape(shape)
    )


def _position_ids(text_length: int, frames: int, height: int, width: int, device):
    """Reproduce the native FL2VA spatial grid and nonuniform latent time clock."""
    area_root = np.sqrt(height * width)
    grids = []
    for dimension in (height, width):
        ratio = dimension / area_root
        left = (1 - ratio) / 2
        # Native H3 uses numpy float64 endpoint=False, not torch.linspace.
        grid = np.linspace(left, left + ratio, dimension // 2, endpoint=False) * 32.0
        grids.append(torch.from_numpy(grid).to(device))
    spatial = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 2)
    rows_per_frame = spatial.shape[0]
    spans = torch.tensor(
        [5 / 3 * (1 if index % 5 == 0 else 4) for index in range(frames)],
        dtype=torch.float64,
        device=device,
    )
    times = text_length + torch.cat([spans.new_zeros(1), spans[:-1].cumsum(0)])
    positions = torch.zeros(
        text_length + (frames + 1) * rows_per_frame, 3, dtype=torch.float64, device=device
    )
    positions[:text_length, 0] = torch.arange(text_length, device=device)
    positions[text_length : text_length + rows_per_frame, 0] = text_length
    positions[text_length : text_length + rows_per_frame, 1:] = spatial
    target_positions = positions[text_length + rows_per_frame :].view(frames, rows_per_frame, 3)
    target_positions[..., 0] = times[:, None]
    target_positions[..., 1:] = spatial[None]
    return positions


class ControlAdaLNDelta(nn.Module):
    """Append motion and kinematics rows to the native video, text and audio tables."""

    def __init__(self, base: nn.Module, hidden_size: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.hidden_size = hidden_size
        device = next(base.parameters(), torch.empty(0)).device
        self.delta = nn.Parameter(torch.zeros(6, hidden_size, device=device, dtype=torch.float32))
        self.kin_delta = nn.Parameter(
            torch.zeros(6, hidden_size, device=device, dtype=torch.float32)
        )

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        native_tables = self.base(temb)
        if len(native_tables) != 6:
            raise ValueError("Native H3 AdaLN must return six modulation tables")
        expanded = []
        for index, table in enumerate(native_tables):
            native = table.reshape(temb.shape[0], 3, self.hidden_size)
            control = native[:, 0] + self.delta[index].to(dtype=table.dtype)
            kin = native[:, 2] + self.kin_delta[index].to(dtype=table.dtype)
            expanded.append(
                torch.cat([native, control[:, None], kin[:, None]], dim=1).flatten(0, 1)
            )
        return tuple(expanded)


class DragVideoModel(nn.Module):
    """Attach the video control projection and low-rank adapters."""

    def __init__(self, backbone: nn.Module, config: DragModelConfig):
        super().__init__()
        self.config = config
        self.backbone = backbone
        if tuple(backbone.config.patch_size) != (1, 2, 2) or backbone.config.in_channels != 24:
            raise ValueError("DragVideoModel requires native H3 24-channel (1,2,2) video patches")
        if not all(0 <= layer < len(backbone.transformer_blocks) for layer in config.resmem_layers):
            raise ValueError("Motion memory layer outside the backbone")
        if getattr(backbone, "sp_world_size", 1) != 1:
            raise ValueError("Use one model replica per GPU")
        backbone.requires_grad_(False)
        inject_attention_lora(backbone, config.lora_rank, config.lora_alpha)
        self.control_token_projection = nn.Linear(96, backbone.config.hidden_size)
        self.control_type_embedding = nn.Parameter(torch.empty(backbone.config.hidden_size))
        for block in backbone.transformer_blocks:
            block.adaln_proj = ControlAdaLNDelta(block.adaln_proj, backbone.config.hidden_size)

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor], strict: bool = True) -> None:
        parameters = {name: p for name, p in self.named_parameters() if p.requires_grad}
        if strict and set(state) != set(parameters):
            raise ValueError("Drag adapter parameter keys do not match the model")
        if set(state) - set(parameters):
            raise ValueError("Drag adapter contains frozen or unknown parameter keys")
        for name, value in state.items():
            if value.shape != parameters[name].shape:
                raise ValueError(f"Drag adapter tensor shape mismatch: {name}")
        with torch.no_grad():
            for name, value in state.items():
                parameter = parameters[name]
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
