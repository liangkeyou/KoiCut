"""Recover narrow, photo-supported projections near a group silhouette."""
import cv2
import numpy as np

from ..progress import checkpoint


def _ridges(gray, radius):
    """Check contrast on opposite sides of a shaft, arm or piece of clothing."""
    h, w = gray.shape
    out = np.zeros_like(gray)
    sign = np.zeros_like(gray, bool)
    for y, x in ((0, radius), (radius, 0)):
        if 2*y >= h or 2*x >= w:
            continue
        center = np.s_[y:h-y, x:w-x]
        a, b = gray[:h-2*y, :w-2*x], gray[2*y:, 2*x:]
        light = cv2.subtract(gray[center], cv2.max(a, b))
        dark = cv2.subtract(cv2.min(a, b), gray[center])
        strength = cv2.subtract(cv2.max(light, dark), cv2.absdiff(a, b)//2)
        np.copyto(sign[center], light > dark, where=strength > out[center])
        np.maximum(out[center], strength, out=out[center])
    return out, sign


def _attached(candidates, kernel, region, uncertain, size):
    """Require a long projection connected to a person through softer evidence."""
    paths = cv2.dilate(candidates.view(np.uint8), kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paths, connectivity=8)
    lengths = np.maximum(stats[:, 2], stats[:, 3])
    areas = stats[:, 4]
    keep = (lengths > max(9, .54*size)) & (lengths < 7.2*size)
    keep[0] = False
    roots = np.bincount(labels[region], minlength=n)
    count = np.bincount(labels[uncertain], minlength=n)
    keep &= (count > areas*.34) & (roots >= areas*.05)
    keep &= np.minimum(stats[:, 2], stats[:, 3]) < size*5.1
    keep &= areas < lengths*size*1.28
    # Horizontal field markings often graze a player's silhouette.
    keep &= (stats[:, 2] < 3*stats[:, 3]) | (roots > .18*areas)
    for j in np.flatnonzero(keep):
        x, y, w, h, area = stats[j]
        rect = np.s_[y:y+h, x:x+w]
        section = labels[rect] == j
        # Reject clusters of sparse highlights linked by dilation, and
        # compact background texture without a dominant axis.
        m = cv2.moments(section.view(np.uint8))
        anisotropy = np.hypot(m["mu20"]-m["mu02"], 2*m["mu11"])/(m["mu20"]+m["mu02"])
        keep[j] = anisotropy > .84 and candidates[rect][section].mean() > .22
    return keep[labels]


def recover(rgb, alpha, span):
    """Raise confidence along thin shafts and limbs, without changing core tones."""
    size = max(12., min(float(span), .15*min(alpha.shape)))
    if min(alpha.shape) < 12 or alpha.max() < .48 or alpha.min() > .55:
        return alpha
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), max(.85, size*.012))
    region = alpha > .42
    uncertain = (alpha >= .055) & (alpha <= .4)
    if not uncertain.any():
        return alpha
    gap = max(2, round(size*.035))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap*2+1,)*2)
    recovered = np.zeros_like(gray, bool)
    for width in (.13, .94):
        score, sign = _ridges(gray, max(3, round(width*size)))
        # Opposite polarities can cross without belonging to the same object.
        for kind in (True, False):
            checkpoint()
            candidates = (score > 34) & (alpha < .75) & (sign == kind)
            recovered |= _attached(candidates, kernel, region, uncertain, size)
    if not recovered.any():
        return alpha
    distance = cv2.distanceTransform((~region).view(np.uint8), cv2.DIST_L2, 3)
    recovered[distance >= size*5.1] = False
    soft = cv2.GaussianBlur(recovered.astype(np.float32), (0, 0), max(.8, size*.015))
    # Stay below the exposure sampling threshold of the people converter.
    return np.maximum(alpha, .55*soft)
