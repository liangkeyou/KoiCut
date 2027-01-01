"""Geometric checks on retained pixels. No material assumptions or mask edits."""

from itertools import islice, zip_longest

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


# Retain every hit for ordinary drawings. Bound the JSON and navigation list
# even if an input contains millions of checkerboard contacts.
_END_LIMIT = 10_000
_CELL = 12
_MAX_SPAN = 25  # Endpoint separation, including one step beyond the gap.


def _tips(field):
    """Aligned thin endpoints. The caller transposes the tile for vertical gaps."""
    h, w = field.shape
    if h < 9 or w < 11:
        return np.empty((0, 4), np.int32)
    ink = field[4:-4] != 0
    ends = np.flatnonzero(ink[:, :-1] & ~ink[:, 1:])
    begins = np.flatnonzero(~ink[:, :-1] & ink[:, 1:])
    pos = np.searchsorted(begins, ends)
    ok = pos < len(begins)
    y, x = np.divmod(ends[ok], w-1)
    yy, xx = np.divmod(begins[pos[ok]], w-1)
    xx += 1
    ok = (y == yy) & (x >= 4) & (xx+4 < w) & (xx-x <= _MAX_SPAN)
    y, x, xx = y[ok]+4, x[ok], xx[ok]
    first, second = field[y, x], field[y, xx]
    ok = first != second
    for step in range(1, 5):
        ok &= (field[y, x-step] == first) & (field[y, xx+step] == second)
    for off in (-4, 4):
        ok &= (field[y+off, x-2] != first) & (field[y+off, xx+2] != second)
    return np.column_stack((x[ok], y[ok], xx[ok], y[ok])).astype(np.int32)


def _region_ends(labels, left, top, right, bottom, areas, limit):
    """Assign each pair to the region containing its midpoint, including seams."""
    # A tip's midpoint can be 13 px from its endpoint. Its anchor needs 4 more.
    halo = (_MAX_SPAN+1)//2+4
    x0, y0 = max(0, left-halo), max(0, top-halo)
    field = labels[y0:bottom+halo, x0:right+halo]
    groups = []
    for i in (0, 1):
        a = field[:-1, i:i+field.shape[1]-1]
        b = field[1:, 1-i:field.shape[1]-i]
        y, x = np.nonzero((a != 0) & (b != 0) & (a != b))
        groups.append(np.column_stack((x+i, y, x+1-i, y+1)).astype(np.int32))
    groups.extend((_tips(field), _tips(field.T)[:, [1, 0, 3, 2]]))
    points = np.concatenate(groups)
    points += (x0, y0, x0, y0)
    x, y, xx, yy = points.T
    mx, my = (x+xx)//2, (y+yy)//2
    owned = (mx >= left) & (mx < right) & (my >= top) & (my < bottom)
    points = points[owned]
    if not len(points):
        return points, 0

    # The 12-pixel grouping cells never straddle region edges. Keep the first
    # representative of each unordered component pair per cell (corner first).
    x, y, xx, yy = points.T
    cell = (my[owned]//_CELL)*((labels.shape[1]+_CELL-1)//_CELL) + mx[owned]//_CELL
    a, b = labels[y, x], labels[yy, xx]
    pair = np.minimum(a, b).astype(np.int64)*len(areas) + np.maximum(a, b)
    order = np.lexsort((pair, cell))
    prev, curr = order[:-1], order[1:]
    keep = order[np.r_[True, (cell[prev] != cell[curr]) | (pair[prev] != pair[curr])]]

    # Interleave contacts, horizontal gaps and vertical gaps. Inside each
    # kind prefer short gaps and pairs where even the smaller piece is large.
    kind = np.where(x[keep] == xx[keep], 2, (y[keep] == yy[keep]).astype(np.int8))
    span = np.maximum(abs(x[keep]-xx[keep]), abs(y[keep]-yy[keep]))
    size = np.minimum(areas[a[keep]], areas[b[keep]])
    order = np.lexsort((keep, -size, span, kind))
    counts = np.bincount(kind)
    offsets = counts.cumsum()-counts
    rank = np.arange(len(order))-offsets[kind[order]]
    selected = order[np.argsort(rank, kind="stable")[:limit]]
    return points[keep[selected]], len(keep)


def _scan_ends(labels, areas, limit):
    """Round-robin across the canvas; report the full grouped count at any limit."""
    h, w = labels.shape
    # About 8 × 8 regions, with more subdivisions across very thin canvases.
    def step(length, other):
        n = max(8, 64//((other+_CELL-1)//_CELL))
        return ((length+_CELL*n-1)//(_CELL*n))*_CELL

    dx, dy = step(w, h), step(h, w)
    batches, total = [], 0
    for top in range(0, h, dy):
        for left in range(0, w, dx):
            checkpoint()
            group, count = _region_ends(labels, left, top, min(w, left+dx),
                                        min(h, top+dy), areas, limit)
            if count:
                batches.append(group)
                total += count
    points = (p.tolist() for row in zip_longest(*batches) for p in row if p is not None)
    return list(islice(points, limit)), total


def _open_ends(labels, limit=300):
    """Compatibility helper for callers interested only in the first page."""
    return _scan_ends(labels, np.bincount(labels.ravel()), limit)[0]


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
    ends, total = [], 0
    if components:
        areas = np.bincount(labels.ravel(), minlength=count)
        largest = int(areas[1:].argmax()) + 1
        overlay[labels != 0] = (255, 0, 0)
        main = labels == largest
        overlay[main] = (80, 80, 80)
        # Report a real pixel in each component rather than a centroid that
        # might fall inside a cut-out. Bound navigation data for noisy scans.
        if components > 1:
            ends, total = _scan_ends(labels, areas, _END_LIMIT)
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
        "open_ends": ends,
        "open_ends_total": total,
        "open_ends_truncated": total > len(ends),
    }
