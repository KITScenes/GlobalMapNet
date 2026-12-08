"""PyTorch version of the soft rasterizer's forward (rasterize_cuda_kernel.cu), the fallback of SoftPolygon / SoftLane
when the CUDA extension native_rasterizer is not built or the vertices are on the CPU: a debugging / CPU path, not
meant for training speed (all pixels x all segments at once).

Per pixel (x, y) = (column, row) as in the kernel: the squared distance to the nearest polygon segment, the
inside / outside sign by ray casting (W. R. Franklin), then
    boundary:  exp(-d / inv_smoothness)
    mask:      sigmoid(sign * d / inv_smoothness)  (= 1 / (1 + exp(-sign * d / inv_smoothness)))
    hard_mask: 1 inside, 0 outside.
Differentiable with autograd (the gradient flows through the nearest segment, as in the kernel's backward).
"""
import torch

MODE_BOUNDARY = 0
MODE_MASK = 1
MODE_HARD_MASK = 2


def _inside_outside(vertices, xp, yp):
    """+1 inside, -1 outside; vertices (B, P, 2), grids (H, W)."""
    fx, fy = vertices[:, :, 0, None, None], vertices[:, :, 1, None, None]  # vertex vn
    prev = torch.roll(vertices, 1, dims=1)  # vertex j = vn - 1 (the kernel's loop starts with j = P - 1)
    jx, jy = prev[:, :, 0, None, None], prev[:, :, 1, None, None]
    with torch.no_grad():
        crosses = ((fy > yp) != (jy > yp)) & (xp < (jx - fx) * (yp - fy) / (jy - fy) + fx)
        inside = crosses.sum(dim=1) % 2 == 1
    return torch.where(inside, 1.0, -1.0).to(vertices.dtype)


def soft_rasterize(vertices, width, height, inv_smoothness=1.0, mode=MODE_BOUNDARY):
    """vertices (B, P, 2) in pixels (x = column, y = row) -> (B, height, width)."""
    yp, xp = torch.meshgrid(torch.arange(height, dtype=vertices.dtype, device=vertices.device),
                            torch.arange(width, dtype=vertices.dtype, device=vertices.device), indexing='ij')
    fx, fy = vertices[:, :, 0, None, None], vertices[:, :, 1, None, None]  # segment vn -> vn + 1
    nxt = torch.roll(vertices, -1, dims=1)
    tx, ty = nxt[:, :, 0, None, None], nxt[:, :, 1, None, None]
    dx, dy = tx - fx, ty - fy
    dot = ((xp - fx) * dx + (yp - fy) * dy) / (dx * dx + dy * dy + 0.00001)
    d_from = (xp - fx) ** 2 + (yp - fy) ** 2
    d_to = (xp - tx) ** 2 + (yp - ty) ** 2
    d_proj = (xp - (fx + dot * dx)) ** 2 + (yp - (fy + dot * dy)) ** 2
    dist = torch.where(dot < 0, d_from, torch.where(dot > 1, d_to, d_proj))  # (B, P, H, W)
    nearest = dist.min(dim=1)[0]  # (B, H, W), squared distance
    if mode == MODE_BOUNDARY:
        return torch.exp(-nearest / inv_smoothness)
    sign = _inside_outside(vertices, xp, yp)
    if mode == MODE_MASK:
        return torch.sigmoid(sign * nearest / inv_smoothness)
    return (sign > 0).to(vertices.dtype)
