"""Joint H3 audio/video flow prediction with the established Drag control tokens.

Audio targets stay in the shared attention document; the original audio heads,
stereo row order, 40 Hz rotary clock and modality-2 AdaLN remain intact.
"""

from dataclasses import dataclass, replace

import torch

from .audio_motion import AUDIO_MOTION_FEATURES
from .kin_tokens import KIN_TAG, KinContext, KinTokenEncoder, install, kin_positions
from .model import DragVideoModel, _position_ids, patchify_video, unpatchify_video
from .resmem import ResMemHeads, memory_positions, pool_layout, pool_rows


@dataclass
class AVPackedPlan:
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    timesteps: torch.Tensor
    timestep_indices: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    target_start: int


def build_av_plan(text_tags, frames, height, width, audio_frames, video_time, audio_time):
    """Pack text, first frame, stereo audio and target video on the native H3 clock."""
    if audio_frames < 1:
        raise ValueError("Joint AV packing requires stereo audio rows")
    device = video_time.device
    text_length = len(text_tags)
    start = text_length + (height // 2) * (width // 2)
    video_positions = _position_ids(text_length, frames, height, width, device)
    audio_positions = torch.zeros(2 * audio_frames, 3, dtype=torch.float64, device=device)
    audio_positions[:, 0] = len(text_tags) + torch.arange(
        audio_frames, dtype=torch.float64, device=device
    ).repeat(2)
    target_positions = video_positions[start:]
    audio_positions[:audio_frames, 2] = target_positions[:, 2].min()
    audio_positions[audio_frames:, 2] = target_positions[:, 2].max()
    positions = torch.cat([video_positions[:start], audio_positions, target_positions])
    audio_end = start + 2 * audio_frames
    tags = torch.zeros(len(positions), dtype=torch.long, device=device)
    tags[:text_length] = text_tags
    tags[start:audio_end] = 2
    row_times = video_time.float().expand(len(tags)).clone()
    row_times[text_length:start].clamp_min_(0.999)
    row_times[start:audio_end] = audio_time.float()
    times, time_indices = torch.unique(row_times, sorted=True, return_inverse=True)
    video_indices = torch.cat(
        [
            torch.arange(text_length, start, device=device),
            torch.arange(audio_end, len(tags), device=device),
        ]
    )
    return AVPackedPlan(
        positions,
        tags,
        times,
        time_indices,
        video_indices,
        torch.arange(start, start + 2 * audio_frames, device=device),
        audio_end,
    )


def insert_rows(plan, start, positions, tag, time):
    """Insert extra clean condition rows at `start` and re-index everything after it."""
    count = positions.shape[0]
    device = plan.position_ids.device
    pos = torch.cat(
        [plan.position_ids[:start], positions.to(plan.position_ids), plan.position_ids[start:]]
    )
    tags = torch.cat(
        [
            plan.token_tags[:start],
            torch.full((count,), tag, dtype=torch.long, device=device),
            plan.token_tags[start:],
        ]
    )
    rows = plan.timesteps[plan.timestep_indices]
    rows = torch.cat([rows[:start], rows.new_full((count,), time), rows[start:]])
    times, indices = torch.unique(rows, sorted=True, return_inverse=True)

    def shift(index):
        return index + (index >= start).long() * count

    return AVPackedPlan(
        pos,
        tags,
        times,
        indices,
        shift(plan.video_indices),
        shift(plan.audio_indices),
        plan.target_start + count,
    )


class DragAVModel(DragVideoModel):
    def __init__(self, backbone, config):
        super().__init__(backbone, config)
        self.kin_encoder = KinTokenEncoder(AUDIO_MOTION_FEATURES, backbone.config.hidden_size)
        install(backbone)
        self.resmem = ResMemHeads(
            backbone.config.hidden_size, config.resmem_layers, config.resmem_groups
        )

    def forward(
        self,
        noisy_video,
        first_frame_latents,
        text_embeddings,
        motion_volume,
        timesteps,
        text_token_tags=None,
        condition_noise=None,
        control_present=None,
        *,
        noisy_audio,
        audio_timesteps,
        audio_motion=None,
        memory_cells=None,
        memory_slots=None,
        memory_frame=None,
        memory_xy=None,
        memory_group=None,
        memory_warp_index=None,
        memory_warp_weight=None,
    ):
        if memory_cells is None or memory_cells.shape[0] != noisy_video.shape[0]:
            raise ValueError("resmem control requires per-sample memory-row inputs")
        batch, channels, frames, height, width = noisy_video.shape
        if channels != 24 or height % 2 or width % 2:
            raise ValueError("Invalid native video geometry")
        if noisy_audio.ndim != 4 or noisy_audio.shape[:3] != (batch, 2, 32):
            raise ValueError("Audio must be normalized [B,2,32,T] with L/R channel order")
        if first_frame_latents.shape != (batch, 24, 1, height, width):
            raise ValueError("Invalid keyframe geometry")
        if motion_volume.shape != noisy_video.shape:
            raise ValueError("VideoVAE control and target latent geometry must match")
        if text_embeddings.ndim != 3 or text_embeddings.shape[0] != batch:
            raise ValueError("A separate Qwen document is required for each sample")
        if text_token_tags is None or text_token_tags.shape != text_embeddings.shape[:2]:
            raise ValueError("Preserve Qwen visual/text modality tags")
        if timesteps.shape != (batch,) or audio_timesteps.shape != (batch,):
            raise ValueError("Each modality requires one clean-time per sample")
        if condition_noise is None:
            condition_noise = torch.randn_like(first_frame_latents)
        if control_present is None or control_present.shape != (batch,):
            raise ValueError("An explicit control-presence mask is required")
        first = patchify_video(
            0.999 * first_frame_latents.float() + 0.001 * condition_noise.float()
        )
        target, motion = patchify_video(noisy_video), patchify_video(motion_volume.float())
        audio_rows = noisy_audio.permute(0, 1, 3, 2).flatten(1, 2)
        outputs = [
            self._forward_joint(
                target[i : i + 1],
                first[i : i + 1],
                text_embeddings[i : i + 1],
                motion[i : i + 1],
                audio_rows[i : i + 1],
                timesteps[i],
                audio_timesteps[i],
                text_token_tags[i],
                bool(control_present[i]),
                frames,
                height,
                width,
                noisy_audio.shape[-1],
                None if audio_motion is None else audio_motion[i],
                (
                    memory_cells[i],
                    memory_slots[i],
                    memory_frame[i],
                    memory_xy[i],
                    memory_group[i],
                    memory_warp_index[i],
                    memory_warp_weight[i],
                ),
            )
            for i in range(batch)
        ]
        video = unpatchify_video(torch.cat([x[0] for x in outputs]), tuple(noisy_video.shape))
        audio = torch.cat([x[1] for x in outputs]).reshape(batch, 2, -1, 32).permute(0, 1, 3, 2)
        return video, audio

    def _forward_joint(
        self,
        target,
        first,
        text,
        motion,
        audio,
        vt,
        at,
        text_tags,
        has_control,
        frames,
        height,
        width,
        audio_frames,
        audio_motion,
        memory,
    ):
        base = self.backbone
        text_features = base.token_refiner(
            base.context_embedder(text.to(base.context_embedder.weight.dtype))
        )
        video_features = base.proj_in(torch.cat([first, target], 1).to(base.proj_in.weight.dtype))
        audio_features = base.audio_proj_in(audio.to(base.audio_proj_in.weight.dtype))
        controls = self.control_token_projection(
            motion.to(self.control_token_projection.weight.dtype)
        )
        controls = controls + self.control_type_embedding.to(controls.dtype)[None, None]
        read_layers, memory_rows, pooled = (), None, None
        cells, slots, memory_frame, memory_xy, memory_group, *warp_layout = memory
        blocks = [text_features, video_features[:, : first.shape[1]]]
        if has_control and memory_group.numel():
            read_layers = self.config.resmem_layers
            memory_rows = self.resmem.memory(controls, cells, slots, memory_group)
            if self.config.resmem_pool > 1:
                pooled = pool_layout(
                    frames, height // 2, width // 2, self.config.resmem_pool, controls.device
                )
                rows = pool_rows(controls[0].float(), *pooled).to(memory_rows.dtype)
                memory_rows = torch.cat([memory_rows, rows[None]], 1)
            blocks.append(memory_rows)
        blocks += [audio_features, video_features[:, first.shape[1] :]]
        hidden = torch.cat([x.to(text_features.dtype) for x in blocks], 1)
        plan = build_av_plan(text_tags, frames, height, width, audio_frames, vt, at)
        if memory_rows is not None:
            positions = memory_positions(memory_frame, memory_xy, len(text_tags), height, width)
            if pooled is not None:  # pooled rows sit at their cells' mean target position
                positions = torch.cat(
                    [
                        positions.to(plan.position_ids),
                        pool_rows(plan.position_ids[plan.target_start :], *pooled),
                    ]
                )
            plan = insert_rows(plan, text_features.shape[1] + first.shape[1], positions, 3, 0.999)
        native_rows = hidden.shape[1]
        if has_control:
            hidden, plan = self._append_kinematics(hidden, plan, audio_motion, audio_frames)
        temb = base.time_embedder(
            base.time_proj(plan.timesteps).to(base.time_embedder.linear_1.weight.dtype)
        ).to(hidden.dtype)
        # Three native H3 modalities plus motion memory and kinematics.
        adaln = plan.timestep_indices * 5 + plan.token_tags
        cos, sin = base.rope(plan.position_ids)
        audio_start, audio_end = int(plan.audio_indices[0]), int(plan.audio_indices[-1]) + 1
        if read_layers:
            target_rows = plan.video_indices[first.shape[1] :]
            first_rows = plan.video_indices[: first.shape[1]]  # the clean keyframe rows
            carry = self.resmem.carry_matrix(*warp_layout, target.shape[1], first.shape[1])
        for layer, block in enumerate(base.transformer_blocks):
            if layer in read_layers:
                delta = self.resmem.warp(
                    layer,
                    hidden.index_select(1, first_rows),
                    hidden.index_select(1, target_rows),
                    *carry,
                )
                hidden = hidden.index_add(1, target_rows, delta.to(hidden.dtype))
            context = KinContext(native_rows, audio_start, audio_end, layer)
            hidden = block(hidden, temb, adaln, (cos, sin), context, None)
        vi, ai = plan.video_indices, plan.audio_indices
        video_hidden = base.norm_out(hidden.index_select(1, vi), temb, plan.timestep_indices[vi])
        audio_hidden = base.norm_out(hidden.index_select(1, ai), temb, plan.timestep_indices[ai])
        video = base.proj_out(video_hidden.to(base.proj_out.weight.dtype))[:, first.shape[1] :]
        audio = base.audio_proj_out(audio_hidden.to(base.audio_proj_out.weight.dtype))
        return video, audio

    def _append_kinematics(self, hidden, plan, audio_motion, audio_frames):
        """Append motion features at the audio frame rate."""
        if audio_motion is None or audio_motion.shape[1] != audio_frames:
            raise ValueError("Kinematics tokens require [objects, audio_frames, F] features")
        # One object for now: the left-channel row of the trajectory statistics (the pan
        # sign is a constant there; the screen position is in the content).
        objects = audio_motion[:1]
        rows = self.kin_encoder(objects).to(hidden.dtype)
        count = rows.shape[1]
        positions = kin_positions(plan, audio_frames, objects.shape[0])
        times = plan.timesteps[plan.timestep_indices]
        times = torch.cat([times, times.new_full((count,), 0.999)])
        unique, indices = torch.unique(times, sorted=True, return_inverse=True)
        tags = torch.cat([plan.token_tags, plan.token_tags.new_full((count,), KIN_TAG)])
        plan = replace(
            plan,
            position_ids=torch.cat([plan.position_ids, positions.to(plan.position_ids)]),
            token_tags=tags,
            timesteps=unique,
            timestep_indices=indices,
        )
        return torch.cat([hidden, rows], 1), plan
