"""Geometric checks on retained pixels. No material assumptions or mask edits."""

import cv2
import numpy as np
from .progress import checkpoint


def _narrow_ridges(binary, limit):
    """Mark thin centerlines, not the low-clearance perimeter of every shape."""
    # Treat the area outside the image as empty. Two extra samples allow
    # testing both sides of a two-pixel-wide distance maximum at the border.
    padded = cv2.copyMakeBorder(binary, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    narrow = np.zeros(binary.shape, dtype=bool)
    for field, result in ((distance, narrow), (distance.T, narrow.T)):
        checkpoint()
        rows = field[2:-2]
        left, mid, right = rows[:, 1:-3], rows[:, 2:-2], rows[:, 3:-1]
        # Distances are measured to background pixel centers. A peak at
        # distance d spans about 2d-1 pixels, or 2d for a two-sample peak.
        rising = left < mid
        result |= rising & (mid > right) & (mid < (limit + 1) / 2)
        pair = rising & (mid == right) & (right > rows[:, 4:]) & (mid < limit / 2)
        result |= pair
        result[:, 1:] |= pair[:, :-1]
    return narrow


def _trace_points(restored, labels):
    """Prioritize white incisions between distinct pieces of retained paper."""
    n, groups, stats, _ = cv2.connectedComponentsWithStats(restored.astype(np.uint8), connectivity=4)
    y, x = np.nonzero(restored)
    ids = groups[y, x]
    h, w = labels.shape
    low = np.full(n, np.iinfo(np.int32).max, np.int32)
    high = np.zeros(n, np.int32)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        neighbours = labels[(y+dy).clip(0, h-1), (x+dx).clip(0, w-1)]
        valid = neighbours > 0
        np.minimum.at(low, ids[valid], neighbours[valid])
        np.maximum.at(high, ids[valid], neighbours[valid])
    black = np.zeros(n, bool)
    black[ids[labels[y, x] > 0]] = True
    risk = (low < high) & ~black
    order = np.lexsort((-stats[1:, 4], ~risk[1:]))[:300]+1
    points = []
    for i in order:
        left, top, width, height, area = map(int, stats[i])
        mid = top + height//2
        column = left + width//2
        if groups[mid, column] != i:
            column = left + int(np.argmax(groups[mid, left:left+width] == i))
        points.append([column, mid, area, bool(risk[i])])
    return {"trace_points": points, "trace_between_pieces": int(risk.sum())}


def _open_ends(labels, limit=300):
    """Locate corner contacts and opposed thin tips on *different* pieces.

    An intentional opening can look exactly like a break. Return coordinates
    for inspection only. Prefer actual corner contacts; group nearby hits
    between the same two pieces to avoid cycling through one thick stroke.
    """
    points, visited = [], set()

    def add(field, y1, x1, y2, x2, transpose=False):
        a, b = int(field[y1, x1]), int(field[y2, x2])
        if transpose:
            x1, y1, x2, y2 = y1, x1, y2, x2
        key = min(a, b), max(a, b), (x1+x2)//24, (y1+y2)//24
        if key not in visited:
            visited.add(key)
            points.append(list(map(int, (x1, y1, x2, y2))))
        return len(points) >= limit

    h, w = labels.shape
    rows = max(1, 500_000//w)
    for start in range(0, h-1, rows):
        checkpoint()
        block = labels[start:start+rows+1]
        for left, right in ((0, 1), (1, 0)):
            a = block[:-1, left:left+w-1]
            b = block[1:, right:right+w-1]
            y, x = np.nonzero((a != 0) & (b != 0) & (a != b))
            for j, i in zip(y, x):
                if add(labels, start+j, i+left, start+j+1, i+right):
                    return points

    for field, transpose in ((labels, False), (labels.T, True)):
        h, w = field.shape
        if h < 9 or w < 11:
            continue
        rows = max(1, 500_000//w)
        for start in range(4, h-4, rows):
            checkpoint()
            block = field[start:min(h-4, start+rows)]
            ink = block != 0
            ends = np.flatnonzero(ink[:, :-1] & ~ink[:, 1:])
            begins = np.flatnonzero(~ink[:, :-1] & ink[:, 1:])
            if not len(ends) or not len(begins):
                continue
            pos = np.searchsorted(begins, ends)
            ok = pos < len(begins)
            y, x = np.divmod(ends[ok], w-1)
            yy, xx = np.divmod(begins[pos[ok]], w-1)
            xx += 1
            ok = (y == yy) & (x >= 4) & (xx+4 < w) & (xx-x <= 25)
            y, x, xx = y[ok]+start, x[ok], xx[ok]
            first, second = field[y, x], field[y, xx]
            ok = first != second
            for step in range(1, 5):
                ok &= (field[y, x-step] == first) & (field[y, xx+step] == second)
            for off in (-4, 4):
                ok &= (field[y+off, x-2] != first) & (field[y+off, xx+2] != second)
            for j, i, end in zip(y[ok], x[ok], xx[ok]):
                if add(field, j, i, j, end, transpose):
                    return points
    return points


def analyze(mask, width_mm, threshold_mm, restored=None):
    """Return an RGB diagnostic overlay and JSON-compatible measurements.

    Width refers to the full canvas. Orange pixels sample local widths below
    the reference, not necessarily cut points. Red takes precedence on islands.
    """
    if mask.ndim != 2 or not mask.size:
        raise ValueError("mask must be a nonempty 2D array")
    width_mm, threshold_mm = float(width_mm), float(threshold_mm)
    if not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("width_mm must be finite and positive")
    if not np.isfinite(threshold_mm) or threshold_mm < 0:
        raise ValueError("threshold_mm must be finite and nonnegative")

    scale = width_mm / mask.shape[1]
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    count, labels = cv2.connectedComponents(binary, connectivity=4)
    components = count - 1
    overlay = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    narrow_pixels = 0
    locations = []
    if components:
        areas = np.bincount(labels.ravel(), minlength=count)
        largest = int(areas[1:].argmax()) + 1
        overlay[labels != 0] = (255, 0, 0)
        main = labels == largest
        overlay[main] = (80, 80, 80)
        # Report a real pixel in each component rather than a centroid that
        # might fall inside a cut-out. Bound navigation data for noisy scans.
        if components > 1:
            areas[[0, largest]] = 0
            n = min(500, components - 1)
            ids = np.argpartition(areas, -n)[-n:]
            ids = ids[np.argsort(-areas[ids])]
            indices = np.full(count, mask.size, np.int64)
            for start in range(0, mask.size, 1_000_000):
                checkpoint()
                chunk = labels.ravel()[start:start + 1_000_000]
                np.minimum.at(indices, chunk, np.arange(start, start + chunk.size))
            for i in ids:
                y, x = divmod(int(indices[i]), mask.shape[1])
                locations.append([x, y, int(areas[i])])
        if threshold_mm > scale:
            narrow = _narrow_ridges(main.astype(np.uint8), threshold_mm / scale)
            overlay[narrow] = (255, 145, 0)
            narrow_pixels = int(np.count_nonzero(narrow))

    traces = _trace_points(restored, labels) if restored is not None and restored.any() else {}
    return overlay, {
        **traces,
        "components": components,
        "islands": max(0, components - 1),
        "narrow_pixels": narrow_pixels,
        "mm_per_pixel": scale,
        "island_points": locations,
        "open_ends": _open_ends(labels) if components > 1 else [],
    }
