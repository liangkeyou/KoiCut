"""Filter compact, weak tonal flecks left in a scene after tracing."""
import cv2
import numpy as np

from ..progress import checkpoint


def _prune(mask, protect, contrast, scale, cutoff):
    # The structural check correctly reports corner contacts as disconnected.
    # Treat them as one stroke for removal purposes so a thin diagonal survives.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.view(np.uint8), connectivity=8)
    if n <= 2:
        return
    x, y, w, h, area = stats.T
    span = np.maximum(w, h)
    limit = max(2., 72.*scale**2)
    if area[1:].max() <= limit:
        return
    candidates = (area <= limit) & (span <= max(3., 15.*scale))
    candidates &= (x > 0) & (y > 0) & (x+w < mask.shape[1]) & (y+h < mask.shape[0])
    # Keep long narrow twigs, crests and small curved contour fragments.
    candidates &= (span <= 3*np.minimum(w, h)) & (span.astype(np.float32)**2 <= 4*area)
    candidates[0] = False
    if not candidates.any():
        return
    # Limit extra memory on large photographs. Only inspect actual candidate
    # pixels, never an entire bounding box containing unrelated details.
    sums = np.zeros(n, np.float64)
    step = max(1, 1_000_000//mask.shape[1])
    for top in range(0, len(mask), step):
        checkpoint()
        band = slice(top, top+step)
        selected = candidates[labels[band]]
        ids = labels[band][selected]
        candidates[ids[protect[band][selected]]] = False
        np.add.at(sums, ids, contrast[band][selected])
    # The smallest isolated specks need more contrast than a coherent patch.
    candidates &= sums < area*cutoff*(1.24-.60*area/limit)
    if candidates.any():
        mask[candidates[labels]] = False


def simplify(rgb, draft, options):
    """Keep shared lines, traced detail and the user's focus intact in every draft."""
    if options.denoise < 2 or not options.background or min(rgb.shape[:2]) < 48:
        return
    checkpoint(65, "核对零散色块和线条")
    h, w = rgb.shape[:2]
    resolution = min(2.5, max(.5, max(h, w)/2400.))
    amount = (options.background/55.)**.5*(1.38-.0076*options.detail)
    if options.denoise == 3:
        amount *= 1.45
    amount = min(amount, 1.6)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    side = max(7, round(22*resolution) | 1)
    contrast = cv2.absdiff(cv2.blur(gray, (side, side)), gray)
    protect = draft.lines
    if draft.deferred is not None:
        protect = protect | draft.deferred
    if options.point is not None:
        px, py = options.point
        protect = protect.copy()
        center = round(px*(w-1)), round(py*(h-1))
        cv2.circle(protect.view(np.uint8), center, round(.19*min(h, w)), 1, -1)
    for name, mask in draft.masks.items():
        checkpoint()
        if name == "自定义" and not options.bias:
            mask[:] = draft.masks["均衡"]
        else:
            _prune(mask, protect, contrast, resolution*amount, 36.*min(1.4, amount))
