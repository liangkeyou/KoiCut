"""Illustration cleanup; PS originals are kept alongside any cleaned copy."""
import cv2
import numpy as np
from .progress import checkpoint


def _scale(shape):
    return min(2.5, max(.5, max(shape[:2]) / 2400))


def smooth(rgb):
    """Suppress JPEG grain and stipple before the multiscale maxima amplify it."""
    scale = _scale(rgb.shape)
    space = 2.7 * scale**.5
    diameter = min(11, 2 * round(1.4 * space) + 1)
    filtered = cv2.bilateralFilter(rgb, diameter, 65, space)
    return cv2.GaussianBlur(filtered, (5, 5), .82 * scale**.5)


def _coherence(gray, scale, noise=12):
    """Directional structure tensor: protect long contours, not stipple."""
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)
    size = max(7, round(19*scale) | 1)
    xx = cv2.blur(x*x, (size, size))
    xy = cv2.blur(x*y, (size, size))
    yy = cv2.blur(y*y, (size, size))
    return cv2.magnitude(xx-yy, 2*xy)/(xx+yy+noise)


def paper_grain(gray, *, negative=False):
    """Soften dense, weak, directionless grain without smoothing whole subjects."""
    if min(gray.shape) < 13:
        return gray
    result = gray.copy()
    height, width = gray.shape
    rows = max(32, 1_000_000 // width)
    kernel = np.ones((13, 13), np.uint8)
    for top in range(0, height, rows):
        checkpoint()
        # 2 Gaussian + 6 density + 4 closing + 2 blending pixels of context.
        start = max(0, top - 14)
        block = gray[start:top+rows+14]
        lo = cv2.erode(block, kernel)
        span = cv2.dilate(block, kernel) - lo
        area = (lo >= 132) & (span < 85)
        if not negative and not area.any():
            continue
        # Isolated marks and sparse stars should not trigger the filter.
        smooth = cv2.GaussianBlur(block, (5, 5), 1)
        fine = cv2.absdiff(block, smooth)
        density = cv2.blur(cv2.compare(fine, 3, cv2.CMP_GE), (13, 13))
        area &= density >= 80
        if not negative and not area.any():
            continue
        # Lower regularization here so faint pencil marks remain directional.
        direction = _coherence(block, .7, noise=3)
        area &= direction < 1/3
        weight = cv2.blur(area.astype(np.uint8)*255, (5, 5))
        delta = cv2.subtract(smooth, block, dtype=cv2.CV_16S)
        delta = cv2.multiply(delta, weight, scale=1/255, dtype=cv2.CV_16S)
        filtered = cv2.add(block, delta, dtype=cv2.CV_8U)
        if negative:
            # Local contrast enhancement in dark scenes can turn the paper
            # grain of a mid-tone wash into thousands of dark marks.
            tone = cv2.blur(block, (15, 15))
            flat = (lo >= 94) & (span < 73) & (tone >= 128) & (tone < 200)
            grain = flat & (density >= 54) & (direction < .45)
            if grain.any():
                blend = np.ones((5, 5), np.uint8)
                weight = cv2.morphologyEx(grain.view(np.uint8), cv2.MORPH_CLOSE, blend)
                weight[~flat | (direction >= .6)] = 0
                weight = cv2.blur(weight*255, (5, 5))
                weight[(fine > 18) | (direction > .65)] = 0
                soft = cv2.GaussianBlur(block, (15, 15), 2.6)
                delta = cv2.subtract(soft, filtered, dtype=cv2.CV_16S)
                delta = cv2.multiply(delta, weight, scale=1/255, dtype=cv2.CV_16S)
                filtered = cv2.add(filtered, delta, dtype=cv2.CV_8U)
        offset = top - start
        result[top:top+rows] = filtered[offset:offset+rows]
    return result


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
