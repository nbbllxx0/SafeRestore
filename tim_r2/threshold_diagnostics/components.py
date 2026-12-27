"""Component diagnostics of one image: annotated mask against detector calls (no tolerance ring)."""
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

EIGHT = np.ones((3, 3), dtype=bool)
IOU_LIMITS = (0.50, 0.25)


def label(mask):
    """Eight-connected components, numbered in raster order of their first pixel."""
    return ndimage.label(mask, structure=EIGHT)


def diagnose(mask, call, mask_labels=None):
    """Counts for the image, one row per annotated component and one per predicted component."""
    mask, call = np.asarray(mask, bool), np.asarray(call, bool)
    m_lab, m_n = mask_labels if mask_labels is not None else label(mask)
    p_lab, p_n = label(call)
    # joint[i, j] = pixels in annotated component i and predicted component j (0 = background)
    joint = np.bincount(m_lab.ravel().astype(np.int64) * (p_n + 1) + p_lab.ravel(),
                        minlength=(m_n + 1) * (p_n + 1)).reshape(m_n + 1, p_n + 1)
    m_area, p_area = joint.sum(1)[1:], joint.sum(0)[1:]
    inter = joint[1:, 1:]
    p_inside = inter.sum(0)
    localised = 2 * p_inside >= p_area
    overlap = (inter > 0).any(1)
    retained = (inter[:, localised] > 0).any(1)
    iou = inter / (m_area[:, None] + p_area[None, :] - inter) if m_n and p_n else np.zeros((m_n, p_n))
    return {"true_positive": int(inter.sum()), "mask_pixels": int(mask.sum()), "calls": int(call.sum()),
            "annotated": m_n, "predicted": p_n, "area": m_area, "overlap": overlap, "retained": retained,
            "matched_iou": match(iou), "predicted_area": p_area, "predicted_inside": p_inside}


def match(iou):
    """IoU of the pair given to each annotated component by the one-to-one matching of largest total IoU."""
    out = np.zeros(iou.shape[0])
    if iou.size:
        bonus = sum((iou >= limit).astype(float) for limit in IOU_LIMITS) * 1e-9
        rows, columns = linear_sum_assignment(iou + bonus, maximize=True)
        out[rows] = iou[rows, columns]
    return out


def first_incident_count(clean_pixels):
    """Smallest number of calls whose rate exceeds 0.002: floor(0.002 N) + 1, in integers."""
    return (2 * np.asarray(clean_pixels, dtype=np.int64)) // 1000 + 1


def passes(true_positive, mask_pixels, floor_percent):
    return 100 * np.asarray(true_positive, np.int64) >= floor_percent * np.asarray(mask_pixels, np.int64)
