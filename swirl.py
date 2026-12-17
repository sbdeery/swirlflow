"""Backward swirl labels and sampling helpers from the SwirlFlow project."""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import hsv_to_rgb

def make_pixel_grid(height, width, device=None, dtype=torch.float32):
    # Returns two [H, W] grids in pixel coordinates.
    y = torch.arange(height, device=device, dtype=dtype)
    x = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx, yy

def build_swirl_map(height, width, params, device=None, dtype=torch.float32):
    # Backward warping convention:
    # every output pixel asks "where should we sample from in the original image?"
    # Outputs:
    #   grid -> [H, W, 2] normalized coords for grid_sample
    #   flow -> [2, H, W] backward flow in pixel units
    #   mask -> [H, W] validity mask for in-bounds samples
    cx = float(params["cx"])
    cy = float(params["cy"])
    radius = max(float(params["radius"]), 1e-6)
    k = float(params["k"])

    xx, yy = make_pixel_grid(height, width, device=device, dtype=dtype)
    dx = xx - cx
    dy = yy - cy
    r = torch.sqrt(dx * dx + dy * dy + 1e-12)

    # Rotation is strongest near the center and fades with radius.
    theta = k * torch.exp(-((r / radius) ** 2))

    # The negative sign matters: we are mapping output pixels back into the source image.
    cos_theta = torch.cos(-theta)
    sin_theta = torch.sin(-theta)

    src_x = cx + cos_theta * dx - sin_theta * dy
    src_y = cy + sin_theta * dx + cos_theta * dy

    # Backward flow is "sample location - current pixel", still in pixel units.
    flow = torch.stack([src_x - xx, src_y - yy], dim=0)

    # 1 where the backward sample stayed inside the source image.
    mask = (
        (src_x >= 0.0)
        & (src_x <= width - 1.0)
        & (src_y >= 0.0)
        & (src_y <= height - 1.0)
    ).float()

    # grid_sample wants coords normalized to [-1, 1].
    gx = 2.0 * (src_x / max(width - 1, 1)) - 1.0
    gy = 2.0 * (src_y / max(height - 1, 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1)

    return grid, flow, mask

def warp_image(image, grid):
    # image is [3, H, W], grid is [H, W, 2].
    # Border padding avoids black rims when the sample lands near the edge.
    return F.grid_sample(
        image.unsqueeze(0),
        grid.unsqueeze(0),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).squeeze(0)

# Just for visualization, not for training.
def flow_to_color(flow):
    if flow.ndim == 4:
        flow = flow[0]

    flow = flow.detach().cpu().float()
    u = flow[0].numpy()
    v = flow[1].numpy()

    mag = np.sqrt(u ** 2 + v ** 2)
    ang = np.arctan2(v, u)

    hue = (ang + np.pi) / (2 * np.pi)
    scale = max(float(np.percentile(mag, 99)), 1e-6)
    sat = np.clip(mag / scale, 0.0, 1.0)
    val = np.ones_like(sat)

    return hsv_to_rgb(np.stack([hue, sat, val], axis=-1))
