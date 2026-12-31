"""Illustration cleanup; PS originals are kept alongside any cleaned copy."""
import cv2
import numpy as np


def _scale(shape):
    return min(2.5, max(.5, max(shape[:2]) / 2400))


def smooth(rgb):
    """Suppress JPEG grain and stipple before the multiscale maxima amplify it."""
    scale = _scale(rgb.shape)
    space = 2.7 * scale**.5
    diameter = min(11, 2 * round(1.4 * space) + 1)
    filtered = cv2.bilateralFilter(rgb, diameter, 65, space)
    return cv2.GaussianBlur(filtered, (5, 5), .82 * scale**.5)


def _specks(binary, strength, holes):
    """Erase compact noise, retaining elongated strokes and open white gaps."""
    scale = _scale(binary.shape)
    if holes:
        binary = 1 - binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count == 1:
        return binary if not holes else 1 - binary
    x, y, w, h, area = stats.T
    limit = max(2, round((0, 4, 14, 38)[strength] * scale**2))
    extent = max(3, round((0, 4, 8, 15)[strength] * scale))
    remove = (area <= limit) & (np.maximum(w, h) <= extent)
    if holes:
        # Never close a white channel that reaches the edge of the page.
        remove &= (x > 0) & (y > 0) & (x+w < binary.shape[1]) & (y+h < binary.shape[0])
    remove[0] = False
    binary[remove[labels]] = 0
    return 1 - binary if holes else binary


def _trim(binary, strength):
    """Remove jagged tips without applying a global erosion to hairlines."""
    total = cv2.boxFilter(binary, cv2.CV_16U, (3, 3), normalize=False,
                          borderType=cv2.BORDER_REPLICATE)
    # A pixel with two separated foreground arcs may be a thin turn, not a
    # burr. Never trim it just because few neighbours are black.
    p = np.pad(binary, 1, mode="edge")
    ring = (p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:],
            p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2])
    arcs = np.zeros_like(binary)
    for i, a in enumerate(ring):
        arcs += a > ring[i-1]
    # Two orthogonal neighbours can meet through the centre only. Retain the
    # corner even if a diagonal neighbour makes it look redundant in 8-connectivity.
    sides = ring[1] + ring[3] + ring[5] + ring[7]
    arcs[sides >= 2] = 2
    binary[(total <= strength + 1) & (arcs < 2)] = 0
    return binary


def clean(mask, strength, *, fill_only=False):
    if not strength:
        return mask
    binary = mask.astype(np.uint8)
    if not fill_only and strength >= 2:
        binary = _trim(binary, strength)
    binary = _specks(binary, strength, False)
    binary = _specks(binary, strength, True)
    return binary.astype(bool)
