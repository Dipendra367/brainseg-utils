import numpy as np
from typing import Tuple, List


def extract_slices(
        volume: np.ndarray,
        mask: np.ndarray = None,
        axis: int = 2,
        skip_empty: bool = True,
        empty_threshold: float = 0.01
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Extract 2D slices from a 3D volume along given axis.

    axis: 0=sagittal, 1=coronal, 2=axial
    skip_empty: skip slices where mask has no tumor
    returns: list of (slice, mask_slice) tuples
    """
    slices = []
    n = volume.shape[axis]

    for i in range(n):
        if axis == 0:
            vol_slice = volume[i, :, :]
            msk_slice = mask[i, :, :] if mask is not None else None
        elif axis == 1:
            vol_slice = volume[:, i, :]
            msk_slice = mask[:, i, :] if mask is not None else None
        else:
            vol_slice = volume[:, :, i]
            msk_slice = mask[:, :, i] if mask is not None else None

        if skip_empty and msk_slice is not None:
            if msk_slice.sum() < empty_threshold:
                continue

        slices.append((vol_slice, msk_slice))

    return slices


def patient_split(
        subject_ids: List[str],
        train: float = 0.7,
        val: float = 0.15,
        test: float = 0.15,
        seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """
    Split subject IDs at patient level to avoid data leakage.
    Returns (train_ids, val_ids, test_ids)
    """
    assert abs(train + val + test - 1.0) < 1e-6, "Splits must sum to 1"

    rng = np.random.default_rng(seed)
    ids = list(subject_ids)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * train)
    n_val = int(n * val)

    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]