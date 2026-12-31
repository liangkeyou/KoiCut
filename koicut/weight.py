"""Conservative optical emphasis for sparse, supported contours."""
import cv2
import numpy as np

from .progress import checkpoint


# Clockwise neighbour code. A single consecutive run of foreground around
# the ring means that neither phase can be split or fused by changing the
# centre, provided both have cardinal access. The same test handles cuts.
_ring = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)
_simple = np.array([
    (k & 85) not in (0, 85) and (k ^ ((k*2 & 255) | (k >> 7))).bit_count() == 2
    for k in range(256)
])
_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _safe_add(marks, candidates, masks, ink):
    # Four parity groups: simultaneously changed pixels cannot share a
    # 3x3 centre neighbourhood as neighbours of one another.
    for row in (0, 1):
        for col in (0, 1):
            checkpoint()
            ys, xs = np.nonzero(candidates[row::2, col::2])
            y, x = ys*2+row, xs*2+col
            for layer in (marks, *masks):
                if not len(y):
                    break
                same = layer[y, x] == (True if layer is marks else ink)
                code = np.zeros(len(y), np.uint8)
                for dy, dx in zip(*np.nonzero(_ring)):
                    code |= layer[y+dy-1, x+dx-1].astype(np.uint8)*int(_ring[dy, dx])
                ok = same | _simple[code]
                y, x = y[ok], x[ok]
            marks[y, x] = True
            for layer in masks:
                layer[y, x] = ink


def emphasize(rgb, lines, masks, amount, negative=False, cuts=None, zones=None):
    """Grow selected walls only if all output variants preserve local topology."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    score = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    # Normalize only genuinely muted scenes; cap the gain so that noise
    # on a near-flat dark background cannot become a prominent outline.
    lo, hi = np.percentile(gray[::4, ::4], [2, 98])
    gain = min(1.8, 155/max(1., hi-lo))
    if gain > 1:
        score = cv2.convertScaleAbs(score, alpha=gain)
    if zones is not None:
        score = cv2.multiply(score, 96+(zones & 127), scale=1/223)
    layer_masks = list(masks.values())
    delta = np.zeros(lines.shape, bool)
    for wall, black, other in ((lines, not negative, cuts), (cuts, False, lines)):
        if wall is None:
            continue
        src = wall.astype(np.uint8)
        density = cv2.blur(src*255, (13, 13))
        # Suppress dots, dense hatch and small ornaments. Prefer long edges.
        run = cv2.boxFilter(src, cv2.CV_16U, (9, 9), normalize=False)
        strong = (score >= (0, 105, 66, 35)[amount]) & (run >= 7)
        strong &= density < (0, 60, 85, 104)[amount]
        if other is not None:
            strong &= cv2.dilate(other.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        for step in range(2 if amount == 3 else 1):
            checkpoint()
            src = wall.astype(np.uint8)
            seed = strong if not step else strong & (score > 132) & (density < 50)
            wanted = cv2.dilate(src & seed.astype(np.uint8), _cross) != 0
            wanted &= ~wall
            # A clear two-pixel corridor between parallel strokes stays clear.
            for a, w in ((wall, wanted), (wall.T, wanted.T)):
                for d in (2, 3, 4):
                    pair = a[:, :-d] & a[:, d:]
                    w[:, 1:1-d] &= ~pair
                    w[:, d-1:-1] &= ~pair
            wanted[[0, -1], :] = False
            wanted[:, [0, -1]] = False
            before = wall.copy()
            _safe_add(wall, wanted, layer_masks, black)
            delta |= wall & ~before
    return delta
