"""Trajectory statistics on the 40 Hz audio clock, added to the audio rows.

The VideoVAE control tokens compress time 4x (167 ms per latent frame), while an
audio latent frame is 25 ms. These features come from the same sampled tracks that
are rendered into the control video, so they exist identically at inference.
"""

import torch
from torch import nn

AUDIO_MOTION_FEATURES = 16


def _log_speed(value: torch.Tensor) -> torch.Tensor:
    return torch.log1p(10 * value)


@torch.no_grad()
def audio_motion_features(
    tracks_xy: torch.Tensor,
    visible: torch.Tensor,
    control_present: bool,
    *,
    width: int,
    height: int,
    audio_frames: int,
    fps: int = 24,
    audio_rate: int = 40,
) -> torch.Tensor:
    """Return [2(L/R), audio_frames, F] float32 features; zeros without control."""
    out = torch.zeros(2, audio_frames, AUDIO_MOTION_FEATURES)
    xy = torch.as_tensor(tracks_xy, dtype=torch.float32)
    vis = torch.as_tensor(visible, dtype=torch.bool)
    if not control_present or xy.ndim != 3 or xy.shape[1] == 0:
        return out
    frames = xy.shape[0]
    xy = xy / float(width)  # one unit = canvas width, for both axes
    d = torch.zeros_like(xy)
    d[1:] = xy[1:] - xy[:-1]
    both = torch.zeros_like(vis)
    both[1:] = vis[1:] & vis[:-1]
    d = torch.where(both[..., None], d, torch.zeros_like(d))
    speed = d.norm(dim=-1) * fps  # widths per second
    acc = torch.zeros_like(speed)
    acc[2:] = (d[2:] - d[1:-1]).norm(dim=-1) * fps
    acc = torch.where(both & torch.roll(both, 1, 0), acc, torch.zeros_like(acc))
    decel = torch.zeros_like(speed)
    decel[1:] = (speed[:-1] - speed[1:]).clamp_min(0)
    moving = (speed > 0.05) & both
    cos = torch.zeros_like(speed)
    cos[1:] = nn.functional.cosine_similarity(d[1:], d[:-1], dim=-1, eps=1e-8)
    reversal = moving & torch.roll(moving, 1, 0) & (cos < 0)
    count = both.float().sum(1).clamp_min(1)
    masked = torch.where(both, speed, torch.zeros_like(speed))
    p90 = torch.nanquantile(
        torch.where(both, speed, torch.full_like(speed, float("nan"))), 0.9, dim=1
    )
    p90_acc = torch.nanquantile(
        torch.where(both, acc, torch.full_like(acc, float("nan"))), 0.9, dim=1
    )
    weight = masked + 1e-6
    cx = ((xy[..., 0] - 0.5) * 2 * weight).sum(1) / weight.sum(1)
    cy = ((xy[..., 1] * width / height - 0.5) * 2 * weight).sum(1) / weight.sum(1)
    previous = torch.roll(vis, 1, 0)
    previous[0] = vis[0]
    per_frame = torch.stack(
        [
            _log_speed(masked.sum(1) / count),
            _log_speed(torch.nan_to_num(p90)),
            moving.float().sum(1) / count,
            _log_speed(torch.where(both, acc, 0).sum(1) / count),
            _log_speed(torch.nan_to_num(p90_acc)),
            _log_speed(torch.where(both, decel, 0).sum(1) / count),
            reversal.float().sum(1) / moving.float().sum(1).clamp_min(1),
            cx.clamp(-1, 1),
            cy.clamp(-1, 1),
            vis.float().mean(1),
            (vis & ~previous).float().mean(1) * 10,
            (~vis & previous).float().mean(1) * 10,
        ],
        1,
    )  # [T, 12]
    onset = torch.zeros(frames, 1)
    onset[1:, 0] = per_frame[1:, 0] - per_frame[:-1, 0]
    per_frame = torch.cat([per_frame, onset], 1)  # [T, 13]
    # Linear interpolation from video-frame instants to audio-latent centers.
    audio_t = (torch.arange(audio_frames, dtype=torch.float64) + 0.5) / audio_rate
    position = torch.clamp(audio_t * fps, 0, frames - 1)
    low = position.floor().long().clamp(max=frames - 1)
    high = (low + 1).clamp(max=frames - 1)
    frac = (position - low.double()).float()[:, None]
    sampled = per_frame[low] * (1 - frac) + per_frame[high] * frac  # [A, 13]
    for channel, sign in enumerate((-1.0, 1.0)):
        out[channel, :, :13] = sampled
        out[channel, :, 13] = sign * sampled[:, 7]  # signed pan: L prefers left motion
        out[channel, :, 14] = sign
        out[channel, :, 15] = 1.0  # control present
    return out
