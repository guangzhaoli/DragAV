"""Gated attention lets audio queries read motion tokens on the 40 Hz audio clock."""

import sys
from dataclasses import dataclass

import torch
from torch import nn

KIN_TAG = 4


@dataclass(frozen=True)
class KinContext:
    """Passed through the block's attention_mask slot (the block forwards it untouched)."""

    main: int  # native rows come first; kinematics rows are hidden[:, main:]
    audio_start: int
    audio_end: int
    layer: int


class KinTokenEncoder(nn.Module):
    """Per-object kinematics [K, A, F] -> rows [1, K*A, hidden] (local ±200 ms temporal conv)."""

    def __init__(self, features: int, hidden_size: int, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(features, width, 9, padding=4),
            nn.SiLU(),
            nn.Conv1d(width, width, 9, padding=4),
            nn.SiLU(),
        )
        self.out = nn.Linear(width, hidden_size)
        self.type_embedding = nn.Parameter(torch.empty(hidden_size))
        nn.init.normal_(self.type_embedding, std=0.02)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.net(features.float().transpose(1, 2)).transpose(1, 2)  # [K, A, width]
        rows = self.out(hidden) + self.type_embedding
        return rows.flatten(0, 1)[None]


class KinAttnProcessor:
    """Native H3 attention plus the one-way audio -> kinematics read (see module doc)."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(
        self, attn, hidden_states, rotary_emb=None, attention_mask=None, valid_length=None
    ):
        if not isinstance(attention_mask, KinContext):
            return self.inner(attn, hidden_states, rotary_emb, attention_mask, valid_length)
        ctx = attention_mask
        module = sys.modules[type(attn).__module__]
        rotate, attend = module.apply_minimax_h3_rotary_emb, module.attention
        cos, sin = rotary_emb

        def project(rows, c, s):
            query = attn.to_q(rows).unflatten(-1, (attn.heads, -1))
            key = attn.to_k(rows).unflatten(-1, (attn.heads, -1))
            value = attn.to_v(rows).unflatten(-1, (attn.heads, -1))
            query, key = attn.norm_q(query), attn.norm_k(key)
            return rotate(query, c, s), rotate(key, c, s), value

        def output(rows, like):
            rows = rows.flatten(2, 3).type_as(like)
            return attn.to_out[1](attn.to_out[0](rows))

        main = hidden_states[:, : ctx.main]
        query, key, value = project(main, cos[: ctx.main], sin[: ctx.main])
        out = attend(query, key, value, causal=False)
        if hidden_states.shape[1] == ctx.main:
            return output(out, query)
        gate = torch.tanh(attn.kin_gate)
        a0, a1 = ctx.audio_start, ctx.audio_end
        kin_query, kin_key, kin_value = project(
            hidden_states[:, ctx.main :], cos[ctx.main :], sin[ctx.main :]
        )
        keys, values = torch.cat([key, kin_key], 1), torch.cat([value, kin_value], 1)
        with_kin = attend(query[:, a0:a1], keys, values, causal=False)
        native_audio = out[:, a0:a1]
        delta = gate.to(native_audio.dtype)[None, None, :, None] * (with_kin - native_audio)
        out = torch.cat([out[:, :a0], native_audio + delta, out[:, a1:]], 1)
        kin_out = attend(kin_query, kin_key, kin_value, causal=False)
        # Separate output projections keep the native rows' GEMM shapes unchanged.
        return torch.cat([output(out, query), output(kin_out, query)], 1)


def install(backbone) -> None:
    """Wrap every block's processor and give its attention a zero per-head gate."""
    for block in backbone.transformer_blocks:
        attn = block.attn
        device = next(attn.parameters()).device
        attn.kin_gate = nn.Parameter(torch.zeros(attn.heads, device=device, dtype=torch.float32))
        attn.set_processor(KinAttnProcessor(attn.get_processor()))


def kin_positions(plan, frames: int, objects: int) -> torch.Tensor:
    """Each object's tokens sit on the audio rows' 25 ms clock, midway between L and R."""
    audio = plan.position_ids[plan.audio_indices]
    left, right = audio[:frames], audio[frames:]
    single = left.clone()
    single[:, 2] = (left[:, 2] + right[:, 2]) / 2
    return single.repeat(objects, 1)
