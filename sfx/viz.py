"""Small plotting helpers (matplotlib, no display needed)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def save_image_grid(items: Sequence[Tuple[np.ndarray, Optional[Sequence[float]], Optional[np.ndarray], str]],
                    path, ncols: int = 4, title: str = "", heat: Optional[Sequence[Optional[np.ndarray]]] = None) -> None:
    """items: (RGB or gray image, box x1y1x2y2 or None, binary mask or None, caption). heat: optional heatmaps in [0,1] overlaid per item."""
    n = len(items)
    ncols = min(ncols, max(n, 1))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (ax, (img, box, mask, cap)) in enumerate(zip(axes.ravel(), items)):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        if heat is not None and heat[k] is not None:
            ax.imshow(heat[k], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        if mask is not None and mask.any():
            ax.contour(mask.astype(float), levels=[0.5], colors="yellow", linewidths=1.0)
        if box is not None and not np.isnan(np.asarray(box, dtype=float)).any():
            x1, y1, x2, y2 = box
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=1.3))
        ax.set_title(cap, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=105)
    plt.close(fig)
