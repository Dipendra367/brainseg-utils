import numpy as np


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Binary Dice score between pred and target."""
    pred = pred.flatten()
    target = target.flatten()
    intersection = (pred * target).sum()
    return (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Binary IoU (Jaccard) score."""
    pred = pred.flatten()
    target = target.flatten()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def brats_dice(pred: np.ndarray, target: np.ndarray) -> dict:
    """
    Compute Dice for all 3 BraTS regions:
      WT (Whole Tumor)  : labels 1+2+4
      TC (Tumor Core)   : labels 1+4
      ET (Enhancing)    : label 4

    pred and target should be label maps (H x W x D) with values 0,1,2,4
    """
    def _dice(p, t):
        return dice_score((p > 0).astype(np.float32), (t > 0).astype(np.float32))

    wt_pred = np.isin(pred, [1, 2, 4])
    wt_true = np.isin(target, [1, 2, 4])

    tc_pred = np.isin(pred, [1, 4])
    tc_true = np.isin(target, [1, 4])

    et_pred = pred == 4
    et_true = target == 4

    return {
        "WT": _dice(wt_pred, wt_true),
        "TC": _dice(tc_pred, tc_true),
        "ET": _dice(et_pred, et_true),
    }


def hausdorff_distance(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Approximate Hausdorff distance between binary pred and target.
    Requires scipy.
    """
    from scipy.ndimage import distance_transform_edt

    pred_bin = (pred > 0).astype(bool)
    target_bin = (target > 0).astype(bool)

    if not pred_bin.any() or not target_bin.any():
        return float("inf")

    dt_pred = distance_transform_edt(~pred_bin)
    dt_target = distance_transform_edt(~target_bin)

    h1 = dt_target[pred_bin].max()
    h2 = dt_pred[target_bin].max()

    return float(max(h1, h2))