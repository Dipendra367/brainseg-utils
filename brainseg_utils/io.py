import nibabel as nib
import numpy as np
from pathlib import Path


def load_nifti(path: str) -> np.ndarray:
    """Load a .nii or .nii.gz file and return as numpy array."""
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32)


def load_brats_subject(folder: str, subject_id: str) -> dict:
    """
    Load all 4 modalities + mask for a BraTS subject.

    Expects files like:
      BraTS20_Training_001_flair.nii.gz
      BraTS20_Training_001_t1.nii.gz
      BraTS20_Training_001_t1ce.nii.gz
      BraTS20_Training_001_t2.nii.gz
      BraTS20_Training_001_seg.nii.gz
    """
    folder = Path(folder)
    modalities = ["flair", "t1", "t1ce", "t2"]
    data = {}

    for mod in modalities:
        p = folder / f"{subject_id}_{mod}.nii.gz"
        data[mod] = load_nifti(str(p))

    seg_path = folder / f"{subject_id}_seg.nii.gz"
    if seg_path.exists():
        data["seg"] = load_nifti(str(seg_path))

    return data


def normalize(volume: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Normalize a 3D volume.
    method: 'zscore' or 'minmax'
    """
    if method == "zscore":
        mean = volume[volume > 0].mean()
        std = volume[volume > 0].std()
        out = np.where(volume > 0, (volume - mean) / (std + 1e-8), 0)
    elif method == "minmax":
        vmin, vmax = volume.min(), volume.max()
        out = (volume - vmin) / (vmax - vmin + 1e-8)
    else:
        raise ValueError(f"Unknown method: {method}")
    return out.astype(np.float32)