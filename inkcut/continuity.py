"""Recover weak source strokes between two existing, aligned line fragments."""
import cv2
import numpy as np


class Trace:
    """Record which source pixels were restored before manual width changes."""
    def __init__(self, limit):
        self.limit = limit
        self.added = None

    def apply(self, lines, source, *, seam=None, **options):
        if not self.limit:
            return lines
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY) if source.ndim == 3 else source
        result = recover(lines, gray, self.limit, **options)
        if seam is not None:
            # Continue a strong ridge briefly across a mixed polarity boundary,
            # never introduce a whole disconnected region of the other polarity.
            front = lines.astype(np.uint8)
            kernel = np.ones((3, 3), np.uint8)
            for _ in range(min(6, self.limit)):
                front |= cv2.dilate(front, kernel) & seam
            result |= front != 0
        if self.added is None:
            self.added = result & ~lines
        else:
            self.added |= result & ~lines
        return result


def _reach(anchors, weak, kernel, length):
    """Distance in forward steps. A step may also move one pixel sideways."""
    def step(a):
        return cv2.dilate(a, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    # Require a run behind the gap, not just a speck or a crossing.
    front = anchors & step(anchors & step(anchors))
    dist = np.full(anchors.shape, 255, np.uint8)
    for i in range(1, length+1):
        front = step(front) & weak
        front[dist != 255] = 0
        if not cv2.countNonZero(front):
            break
        dist[front != 0] = i
    return dist


def _between(ink, raw, limit, floor, allowed):
    """Trace horizontally; transposition provides the vertical counterpart."""
    h = raw.shape[0]
    radius = min(10, max(4, limit//2))
    pad = cv2.copyMakeBorder(raw, radius, radius, 0, 0, cv2.BORDER_REPLICATE)
    response = np.zeros_like(raw)
    for r in (2, radius):
        sides = cv2.min(pad[radius-r:radius-r+h], pad[radius+r:radius+r+h])
        cv2.max(response, cv2.subtract(sides, raw), dst=response)
    # Require pigment at the actual pixel, not an interpolated blur across a gap.
    weak = (response >= floor) & ~ink
    if allowed is not None:
        weak &= allowed
    # Reject painted shoulders of an already continuous parallel stroke.
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 1), np.uint8))
    parallel = cv2.erode(near, np.ones((1, 3), np.uint8))
    weak[parallel != 0] = False
    weak = weak.astype(np.uint8)
    anchors = ink.astype(np.uint8)
    result = np.zeros_like(ink)
    # For each slope sign allow straight and diagonal steps. This follows
    # rasterised arcs without zigzagging between neighbouring strokes.
    for y in (0, 1):
        kernel = np.zeros((3, 3), np.uint8)
        kernel[y:y+2, 0] = 1
        left = _reach(anchors, weak, kernel, limit)
        right = _reach(anchors, weak, kernel[::-1, ::-1], limit)
        result |= cv2.add(left, right) <= limit+1
    return result


def _corners(mask, raw, allowed):
    """Keep one evidenced antialiasing pixel at corner-only contact."""
    out = np.zeros_like(mask)
    if min(mask.shape) < 3:
        return out
    a, b = mask[:-1, :-1], mask[:-1, 1:]
    c, d = mask[1:, :-1], mask[1:, 1:]
    y, x = np.nonzero((a == d) & (b == c) & (a != b))
    if not len(x):
        return out
    # Compare the two off-diagonal samples against the paper on their own
    # side. Perfectly blank corner pixels are never turned into a connection.
    dx = np.where(a[y, x], 1, -1)
    top = x + (dx > 0)
    bottom = x + (dx < 0)
    h, w = raw.shape
    def score(row, col, dy, shift):
        vertical = raw[(row+dy).clip(0, h-1), col]
        lateral = raw[row, (col+shift).clip(0, w-1)]
        paper = np.minimum(vertical, lateral)
        paper = np.where((row+dy < 0) | (row+dy >= h), lateral, paper)
        paper = np.where((col+shift < 0) | (col+shift >= w), vertical, paper)
        diff = paper.astype(np.int16) - raw[row, col]
        if allowed is not None:
            diff[~allowed[row, col]] = 0
        return diff
    u = score(y, top, -1, dx)
    v = score(y+1, bottom, 1, -dx)
    choose = (u >= v) & (u >= 12)
    out[y[choose], top[choose]] = True
    choose = (v > u) & (v >= 12)
    out[y[choose]+1, bottom[choose]] = True
    return out


def recover(mask, gray, limit, *, light=False, allowed=None):
    """Never infer ink on flat paper or use restored pixels as new anchors."""
    if not limit or not mask.any():
        return mask
    raw = 255-gray if light else gray
    # Alternating dots can look like many diagonals. Reject patches with
    # repeated reversals across both axes, not isolated antialiased corners.
    if min(raw.shape) > 2:
        a, b = raw[:-1, :-1], raw[:-1, 1:]
        c, d = raw[1:, :-1], raw[1:, 1:]
        def density(light, dark):
            checker = cv2.subtract(light, dark) >= 5
            return cv2.boxFilter(checker.astype(np.uint8), cv2.CV_16U, (9, 9), normalize=False)
        # A lone one-pixel diagonal also has corner reversals, but only
        # of one sign. A screen alternates the two signs repeatedly.
        pos = density(cv2.min(a, d), cv2.max(b, c))
        neg = density(cv2.min(b, c), cv2.max(a, d))
        valid = np.pad((pos < 3) | (neg < 3), ((0, 1), (0, 1)), mode="edge")
        del pos, neg
        allowed = valid if allowed is None else (allowed & valid)
    noise = np.median(np.abs(cv2.Laplacian(raw, cv2.CV_16S)[::4, ::4]))
    floor = max(6, min(28, round(float(noise)*.65)))
    extra = _between(mask, raw, limit, floor, allowed)
    extra |= _between(mask.T.copy(), raw.T.copy(), limit, floor, None if allowed is None else allowed.T).T
    extra |= _corners(mask | extra, raw, allowed)
    return mask | extra
