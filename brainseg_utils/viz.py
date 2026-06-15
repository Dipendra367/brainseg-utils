import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


LABEL_COLORS = {
    1: (1, 0, 0),      # necrotic core - red
    2: (0, 1, 0),      # edema - green
    4: (0, 0, 1),      # enhancing tumor - blue
}


def show_slice(
    volume_slice: np.ndarray,
    mask_slice: np.ndarray = None,
    alpha: float = 0.4,
    title: str = None,
    ax=None
):
    """
    Show a single 2D MRI slice with optional mask overlay.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    ax.imshow(volume_slice, cmap="gray", interpolation="none")

    if mask_slice is not None:
        overlay = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
        for label, color in LABEL_COLORS.items():
            region = mask_slice == label
            overlay[region, 0] = color[0]
            overlay[region, 1] = color[1]
            overlay[region, 2] = color[2]
            overlay[region, 3] = alpha

        ax.imshow(overlay, interpolation="none")

        patches = [
            mpatches.Patch(color=LABEL_COLORS[1], label="Necrotic Core"),
            mpatches.Patch(color=LABEL_COLORS[2], label="Edema"),
            mpatches.Patch(color=LABEL_COLORS[4], label="Enhancing Tumor"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=8)

    if title:
        ax.set_title(title)
    ax.axis("off")

    if ax is None:
        plt.tight_layout()
        plt.show()


def show_all_modalities(subject: dict, slice_idx: int = 75):
    """
    Show all 4 BraTS modalities + segmentation side by side for a subject.
    subject: dict from load_brats_subject()
    """
    modalities = ["flair", "t1", "t1ce", "t2"]
    n = len(modalities) + (1 if "seg" in subject else 0)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))

    for i, mod in enumerate(modalities):
        if mod in subject:
            axes[i].imshow(subject[mod][:, :, slice_idx], cmap="gray")
            axes[i].set_title(mod.upper())
            axes[i].axis("off")

    if "seg" in subject:
        show_slice(
            subject["flair"][:, :, slice_idx],
            subject["seg"][:, :, slice_idx],
            ax=axes[-1],
            title="FLAIR + Seg"
        )

    plt.tight_layout()
    plt.show()