"""Group tracks on the latent timeline and carry first-frame states into video tokens."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def native_frame_to_latent(num_frames: int) -> torch.Tensor:
    """Align control bins with H3 RoPE spans (1,4,4,4,4) in each 17-frame group.

    These are token time bins, not a claim about the encoder's receptive field.
    """
    if num_frames < 5 or (num_frames - 5) % 17:
        raise ValueError("H3 control time bins require F=17*n+5")
    frames = torch.arange(num_frames)
    within = frames % 17
    return (frames // 17) * 5 + torch.where(within == 0, 0, (within - 1) // 4 + 1)


TOKEN_PX = 32  # one target row is a 2x2 patch of 16 px latent cells


def _farthest(features: torch.Tensor, count: int) -> torch.Tensor:
    chosen = torch.zeros(count, dtype=torch.long, device=features.device)
    distance = torch.full((features.shape[0],), float("inf"), device=features.device)
    index = 0
    for i in range(count):
        chosen[i] = index
        distance = torch.minimum(distance, (features - features[index]).square().sum(-1))
        index = int(distance.argmax())
    return chosen


def latent_positions(tracks_xy, visible, latent_frames):
    """Mean visible position of every point in each latent span: [T,K,2], counts [T,K].

    Spans with no visible frame hold the mean over all of its frames (tracks continue
    through occlusion), so the motion path used for clustering is always defined.
    """
    xy = torch.nan_to_num(torch.as_tensor(tracks_xy, dtype=torch.float32))
    seen = torch.as_tensor(visible, dtype=torch.bool, device=xy.device)
    mapping = native_frame_to_latent(xy.shape[0]).to(xy.device)
    if int(mapping.max()) + 1 != latent_frames:
        raise ValueError("Track frames do not match the video latent clock")
    span = (mapping[None] == torch.arange(latent_frames, device=xy.device)[:, None]).float()
    weight = span[:, :, None] * seen.float()[None]  # [T,F,K]
    count = weight.sum(1)
    visible_mean = torch.einsum("tfk,fkc->tkc", weight, xy) / count.clamp_min(1)[..., None]
    all_mean = torch.einsum("tf,fkc->tkc", span, xy) / span.sum(1)[:, None, None]
    return torch.where((count > 0)[..., None], visible_mean, all_mean), count


def motion_groups(xy_path, groups, *, iterations=10, motion_weight=2.0, diagonal=1.0):
    """k-means labels [K] of points by displacement path and start position.

    xy_path [T,K,2] pixels. Both parts are scaled by the frame diagonal; the path part is
    divided by sqrt(T) so its weight does not grow with clip length.
    """
    frames, points = xy_path.shape[:2]
    count = min(groups, points)
    start = xy_path[0] / diagonal
    path = (xy_path - xy_path[:1]).permute(1, 0, 2).flatten(1) / diagonal
    features = torch.cat([motion_weight * path / frames**0.5, start], -1)
    centres = features[_farthest(features, count)].clone()
    labels = torch.zeros(points, dtype=torch.long, device=features.device)
    for _ in range(iterations):
        labels = torch.cdist(features, centres).argmin(1)
        onehot = F.one_hot(labels, count).float()
        size = onehot.sum(0)
        update = onehot.T @ features / size.clamp_min(1)[:, None]
        centres = torch.where((size > 0)[:, None], update, centres)
    return torch.cdist(features, centres).argmin(1)


def _bilinear(xy, grid_w, grid_h):
    """Token-grid corners [E,4] (flat y*gw+x) and weights [E,4] of pixel points [E,2]."""
    u = xy / TOKEN_PX - 0.5
    low = u.floor()
    frac = u - low
    low = low.long()
    corners, weights = [], []
    for dy in (0, 1):
        for dx in (0, 1):
            x = (low[:, 0] + dx).clamp(0, grid_w - 1)
            y = (low[:, 1] + dy).clamp(0, grid_h - 1)
            wx = frac[:, 0] if dx else 1 - frac[:, 0]
            wy = frac[:, 1] if dy else 1 - frac[:, 1]
            corners.append(y * grid_w + x)
            weights.append(wx * wy)
    return torch.stack(corners, 1), torch.stack(weights, 1)


def warp_layout(path, use, grid_w, grid_h):
    """Sparse [target row x first-frame row] carry matrix of the visible point samples.

    path [T,K,2] pixels, use [T,K]. Returns flat indices (target * gw*gh + source) and
    weights; a point contributes bilinear(target) x bilinear(source at latent frame 0).
    """
    use = use & use[:1]
    t, k = use.nonzero(as_tuple=True)
    cells = grid_w * grid_h
    target, target_w = _bilinear(path[t, k], grid_w, grid_h)
    source, source_w = _bilinear(path[0, k], grid_w, grid_h)
    target = target + (t * cells)[:, None]
    index = (target[:, :, None] * cells + source[:, None, :]).flatten()
    weight = (target_w[:, :, None] * source_w[:, None, :]).flatten()
    return index[None], weight[None]


def memory_inputs(tracks_xy, valid, latent_shape, groups: int, device) -> dict:
    """Memory-row layout of one clip (batch dim 1 on every tensor).

    memory_cells [1,N]  target-row offsets (t*rows + y*gw + x) of visible point samples
    memory_slots [1,N]  memory row each sample belongs to
    memory_frame [1,M], memory_xy [1,M,2] (pixels), memory_group [1,M]
    memory_warp_index / memory_warp_weight [1,E]  the track carry (warp_layout)
    A dropped control (no points) gives M = N = E = 0.
    """
    frames, height, width = (int(x) for x in latent_shape[1:])
    xy = torch.as_tensor(tracks_xy, dtype=torch.float32, device=device)
    visible = torch.as_tensor(valid, dtype=torch.bool, device=device)
    empty = {
        "memory_cells": torch.zeros(1, 0, dtype=torch.long, device=device),
        "memory_slots": torch.zeros(1, 0, dtype=torch.long, device=device),
        "memory_frame": torch.zeros(1, 0, dtype=torch.long, device=device),
        "memory_xy": torch.zeros(1, 0, 2, device=device),
        "memory_group": torch.zeros(1, 0, dtype=torch.long, device=device),
        "memory_warp_index": torch.zeros(1, 0, dtype=torch.long, device=device),
        "memory_warp_weight": torch.zeros(1, 0, device=device),
    }
    if xy.ndim != 3 or xy.shape[1] == 0:
        return empty
    path, seen = latent_positions(xy, visible, frames)
    canvas = path.new_tensor([16.0 * width, 16.0 * height])
    label = motion_groups(path, groups, diagonal=float(canvas.norm()))
    grid_w, grid_h = width // 2, height // 2
    inside = ((path >= 0) & (path < canvas)).all(-1)
    use = (seen > 0) & inside  # [T,K]
    cell = (path / TOKEN_PX).floor().long()
    cell[..., 0].clamp_(0, grid_w - 1)
    cell[..., 1].clamp_(0, grid_h - 1)
    t, k = use.nonzero(as_tuple=True)
    if len(t) == 0:
        return empty
    raw_slot = label[k] * frames + t  # group-major
    present, slots = torch.unique(raw_slot, return_inverse=True)
    weight = torch.zeros(len(present), device=device).index_add_(0, slots, path.new_ones(len(t)))
    centroid = torch.zeros(len(present), 2, device=device).index_add_(0, slots, path[t, k])
    value = {
        "memory_cells": (t * grid_w * grid_h + cell[t, k, 1] * grid_w + cell[t, k, 0])[None],
        "memory_slots": slots[None],
        "memory_frame": (present % frames)[None],
        "memory_xy": (centroid / weight[:, None])[None],
        "memory_group": (present // frames)[None],
    }
    value["memory_warp_index"], value["memory_warp_weight"] = warp_layout(path, use, grid_w, grid_h)
    return value


def memory_positions(frame, xy, text_length, height, width):
    """RoPE positions [M,3] on the native H3 clock and the continuous patch grid."""
    frame = frame.long()
    total = int(frame.max()) + 1 if frame.numel() else 1
    spans = torch.tensor(
        [5 / 3 * (1 if f % 5 == 0 else 4) for f in range(total)], dtype=torch.float64
    )
    times = (text_length + torch.cat([spans.new_zeros(1), spans[:-1].cumsum(0)])).to(xy.device)
    area_root = (height * width) ** 0.5
    coords = []
    for axis, size in ((1, height), (0, width)):  # RoPE dims are (time, row, column)
        ratio = size / area_root
        left = (1 - ratio) / 2
        index = (xy[:, axis].double() - 15.5) / TOKEN_PX
        coords.append((left + ratio * index / (size // 2)) * 32.0)
    return torch.stack([times[frame], *coords], -1)


def pool_layout(frames, grid_h, grid_w, size, device):
    """Pooled-row id [T*gh*gw] of every target row (pool x pool cells per frame) and the count."""
    ph, pw = -(-grid_h // size), -(-grid_w // size)
    cell = (
        (torch.arange(grid_h, device=device) // size)[:, None] * pw
        + (torch.arange(grid_w, device=device) // size)[None]
    ).flatten()
    frame = torch.arange(frames, device=device)[:, None] * (ph * pw)
    return (frame + cell[None]).flatten(), frames * ph * pw


def pool_rows(values, pooled, count):
    """Mean of values [N,C] over each pooled id: [count,C] in values' dtype."""
    total = values.new_zeros(count, values.shape[-1]).index_add_(0, pooled, values)
    size = values.new_zeros(count).index_add_(0, pooled, values.new_ones(len(pooled)))
    return total / size[:, None]


class ResMemHeads(nn.Module):
    """Group embeddings and per-layer warp gates."""

    def __init__(self, hidden_size: int, layers: tuple[int, ...], groups: int):
        super().__init__()
        self.layers = tuple(layers)
        self.group_embedding = nn.Parameter(torch.zeros(groups, hidden_size))
        self.warp_gate = nn.ParameterDict(
            {str(x): nn.Parameter(torch.zeros(hidden_size)) for x in self.layers}
        )
        self.warp_scale = nn.ParameterDict(
            {str(x): nn.Parameter(torch.zeros(1)) for x in self.layers}
        )

    @staticmethod
    def carry_matrix(index, weight, target_rows: int, first_rows: int):
        """Dense row-normalized carry matrix [target, first] and coverage [target]."""
        flat = weight.new_zeros(target_rows * first_rows, dtype=torch.float32)
        matrix = flat.index_add_(0, index, weight.float()).view(target_rows, first_rows)
        cover = matrix.sum(1)
        return matrix / cover.clamp_min(1e-6)[:, None], cover.clamp(max=1.0)

    def warp(self, layer: int, first_hidden, target_hidden, matrix, cover):
        """Pull covered target rows toward the carried first-frame hidden: [1,N,H]."""
        carried = matrix @ first_hidden[0].float()
        delta = cover[:, None] * (carried - target_hidden[0].float())
        gate = self.warp_gate[str(layer)].float() + self.warp_scale[str(layer)].float()
        return (gate * delta)[None]

    def memory(self, controls, cells, slots, groups):
        """Mean control row over each memory row's cells plus its group identity: [1,M,H].

        A dense [M, rows] averaging matrix (M is a few hundred) instead of gathering one
        hidden-size row per point sample.
        """
        rows = groups.shape[0]
        average = controls.new_zeros(rows, controls.shape[1], dtype=torch.float32)
        average.index_put_((slots, cells), average.new_ones(len(slots)), accumulate=True)
        average = average / average.sum(1, keepdim=True).clamp_min(1)
        content = average.to(controls.dtype) @ controls[0]
        return (content + self.group_embedding.to(content.dtype)[groups])[None]
