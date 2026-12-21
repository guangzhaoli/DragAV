"""Encode colored point trajectories with the native video VAE."""

import torch


def identity_colors(identities):
    identities = torch.as_tensor(identities, dtype=torch.int64)
    if bool(((identities < 0) | (identities >= 2**24 - 1)).any()):
        raise ValueError("random_identity_ids must lie in [0, 2**24-1)")
    # Each xor-shift and odd multiplication is invertible modulo 2**24.
    # They fix zero, so starting at ID+1 can never produce the black code.
    codes = identities + 1
    codes = ((codes ^ (codes >> 13)) * 0x5BD1E995) & 0xFFFFFF
    codes = ((codes ^ (codes >> 11)) * 0x27D4EB2D) & 0xFFFFFF
    color_ids = codes ^ (codes >> 15)
    rgb = torch.stack(((color_ids >> 16) & 255, (color_ids >> 8) & 255, color_ids & 255), dim=1)
    return rgb.float() / 255


def render_rgb_trajectories_batched(
    tracks_xy,
    visible,
    point_colors,
    *,
    canvas_width,
    canvas_height,
    radius=3,
    point_padding_mask=None,
    _validated=False,
    _offsets=None,
) -> torch.Tensor:
    """Vectorized splat for a small CUDA frame chunk, with the CPU reference semantics."""
    xy = torch.as_tensor(tracks_xy, dtype=torch.float32)
    visibility = torch.as_tensor(visible, dtype=torch.bool, device=xy.device)
    colors = torch.as_tensor(point_colors, dtype=torch.float32, device=xy.device)
    if xy.ndim != 3 or xy.shape[-1] != 2 or visibility.shape != xy.shape[:2]:
        raise ValueError("Expected tracks [F,K,2] and visibility [F,K]")
    if colors.shape != (xy.shape[1], 3) or (
        not _validated and not bool(torch.isfinite(colors).all())
    ):
        raise ValueError("Expected finite point_colors [K,3]")
    if min(canvas_width, canvas_height) < 1 or not isinstance(radius, int) or radius < 0:
        raise ValueError("Invalid canvas or radius")
    if not _validated and bool(((colors < 0) | (colors > 1)).any()):
        raise ValueError("point_colors must lie in [0,1]")
    if point_padding_mask is not None:
        padding = torch.as_tensor(point_padding_mask, device=xy.device, dtype=torch.bool)
        if padding.shape != (xy.shape[1],):
            raise ValueError("Expected point_padding_mask [K]")
        visibility = visibility & ~padding[None]
    finite = torch.isfinite(xy).all(dim=-1)
    active = visibility & finite & (xy[..., 0] >= -0.5) & (xy[..., 0] < canvas_width - 0.5)
    active &= (xy[..., 1] >= -0.5) & (xy[..., 1] < canvas_height - 0.5)
    safe = torch.where(finite[..., None], xy, torch.zeros_like(xy))
    lower = safe.floor().long()
    fraction = safe - lower
    disk = [
        (x, y)
        for y in range(-radius, radius + 1)
        for x in range(-radius, radius + 1)
        if x * x + y * y <= radius * radius
    ]
    offsets = _offsets
    if offsets is None:
        offsets = (
            torch.tensor(disk, device=xy.device)[:, None]
            + xy.new_tensor([(0, 0), (1, 0), (0, 1), (1, 1)], dtype=torch.long)[None]
        )
    positions = lower[:, :, None] + offsets.reshape(1, 1, -1, 2)
    fx, fy = fraction.unbind(-1)
    weights = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), -1)
    weights = (
        weights[:, :, None].expand(-1, -1, len(disk), -1).reshape(xy.shape[0], xy.shape[1], -1)
    )
    x, y = positions.unbind(-1)
    keep = active[:, :, None] & (x >= 0) & (x < canvas_width) & (y >= 0) & (y < canvas_height)
    keep &= weights > 0
    frame_offsets = torch.arange(xy.shape[0], device=xy.device)[:, None, None]
    indices = ((frame_offsets * canvas_height + y) * canvas_width + x)[keep]
    total_pixels = xy.shape[0] * canvas_height * canvas_width
    color_sum = xy.new_zeros(total_pixels, 3)
    weight_sum = xy.new_zeros(total_pixels)
    color_sum.index_add_(0, indices, (colors[None, :, None] * weights[..., None])[keep])
    weight_sum.index_add_(0, indices, weights[keep])
    return (
        (color_sum / weight_sum.clamp_min(1)[:, None])
        .reshape(xy.shape[0], canvas_height, canvas_width, 3)
        .permute(0, 3, 1, 2)
    )
