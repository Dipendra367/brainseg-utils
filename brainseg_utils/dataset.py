import numpy as np
from pathlib import Path
from typing import List, Callable, Optional

try:
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object


from .io import load_brats_subject, normalize
from .slices import extract_slices


class BraTSSliceDataset(Dataset):
    """
    PyTorch Dataset that loads BraTS subjects and serves 2D slices.

    Usage:
        dataset = BraTSSliceDataset(
            root="path/to/brats",
            subject_ids=train_ids,
            modality="flair"
        )
        loader = DataLoader(dataset, batch_size=8, shuffle=True)
    """

    def __init__(
        self,
        root: str,
        subject_ids: List[str],
        modality: str = "flair",
        axis: int = 2,
        skip_empty: bool = True,
        normalize_method: str = "zscore",
        transform: Optional[Callable] = None,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required. pip install torch")

        self.transform = transform
        self.modality = modality
        self.samples = []  # list of (vol_slice, mask_slice)

        root = Path(root)

        for subject_id in subject_ids:
            folder = root / subject_id
            try:
                subject = load_brats_subject(str(folder), subject_id)
            except FileNotFoundError:
                print(f"Warning: skipping {subject_id}, files not found")
                continue

            vol = normalize(subject[modality], method=normalize_method)
            mask = subject.get("seg", None)

            slices = extract_slices(vol, mask, axis=axis, skip_empty=skip_empty)
            self.samples.extend(slices)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import torch
        vol_slice, mask_slice = self.samples[idx]

        # add channel dim: (1, H, W)
        vol_tensor = torch.from_numpy(vol_slice).unsqueeze(0)

        if mask_slice is not None:
            mask_tensor = torch.from_numpy(mask_slice.astype(np.int64))
            if self.transform:
                vol_tensor, mask_tensor = self.transform(vol_tensor, mask_tensor)
            return vol_tensor, mask_tensor

        if self.transform:
            vol_tensor = self.transform(vol_tensor)
        return vol_tensor