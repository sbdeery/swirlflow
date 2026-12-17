"""Generate a dataset-free example of exact swirl labels (not model inference)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from swirl import build_swirl_map, flow_to_color, make_pixel_grid, warp_image


def main(output):
    size = 128
    x, y = make_pixel_grid(size, size)
    checker = ((x.floor() // 12 + y.floor() // 12) % 2)
    image = torch.stack((0.2 + 0.6 * checker, x / (size - 1), y / (size - 1)))
    params = {"cx": 48, "cy": 70, "radius": 57, "k": 1.5}
    grid, flow, mask = build_swirl_map(size, size, params)
    warped = warp_image(image, grid)
    zero_grid, zero_flow, zero_mask = build_swirl_map(size, size, {**params, "k": 0})
    assert torch.count_nonzero(zero_flow) == 0 and zero_mask.all()
    torch.testing.assert_close(warp_image(image, zero_grid), image, atol=1e-5, rtol=0)
    assert warped.shape == image.shape and torch.isfinite(flow).all() and mask.any()

    fig, axes = plt.subplots(1, 4, figsize=(8, 2.15), layout="constrained")
    for ax, panel, title in zip(
        axes, (image.permute(1, 2, 0), warped.permute(1, 2, 0), flow_to_color(flow), mask),
        ("Original", "Swirl warp", "Exact backward flow", "Valid pixels"),
    ):
        ax.imshow(panel, cmap="gray", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=85)
    plt.close(fig)
    print(f"Wrote {output}. Identity and shape checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/swirl-demo.png"))
    main(parser.parse_args().output)
