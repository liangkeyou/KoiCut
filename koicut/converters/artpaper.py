"""Connect isolated pieces in illustration fills without thickening drawn outlines."""
from dataclasses import replace

import cv2
import numpy as np

from . import bridges, diagonal
from ..progress import checkpoint


def _fragmented(mask):
    """Bound label statistics before allocation, including for 40 MP screens."""
    # Each 4-connected component starts at a pixel with no neighbour above
    # or to the left. Counting these starts is a cheap conservative bound.
    if mask.size < 200_000:
        return False
    count = int(mask[0, 0]) + np.count_nonzero(mask[0, 1:] & ~mask[0, :-1])
    step = max(1, 750_000 // mask.shape[1])
    for top in range(1, len(mask), step):
        checkpoint()
        bottom = min(len(mask), top+step)
        band = mask[top:bottom] & ~mask[top-1:bottom-1]
        band[:, 1:] &= ~mask[top:bottom, :-1]
        count += np.count_nonzero(band)
        if count >= 200_000:
            return True
    return False


def _stitch(mask, gray, cuts, deferred):
    # Limit work on halftones. Discard the entire batch on overflow to
    # avoid selectively strengthening just the first part of a drawing.
    proposals = []
    total = 0
    for y, x in diagonal.isolated(mask, gray, cuts, deferred):
        total += len(y)
        if total > 50_000:
            return
        proposals.append((y, x))
    if not proposals:
        return

    count, labels = cv2.connectedComponents(mask.view(np.uint8), connectivity=4)
    parent = list(range(count))
    border = np.zeros(count, bool)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        border[edge] = True

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # A bridge to an already connected component would close a loop.
    # Treat the outside of the image as connected to every margin as well.
    # Isolated proposals cannot be cardinal neighbours of each other, so
    # only the component roots, not the label image, need updating.
    for rows, cols in proposals:
        checkpoint()
        for i, (y, x) in enumerate(zip(rows, cols)):
            if i % 1024 == 0:
                checkpoint()
            ids = [int(v) for v in (labels[y-1, x], labels[y+1, x],
                                    labels[y, x-1], labels[y, x+1]) if v]
            if len(ids) != 2:
                continue
            a, b = root(ids[0]), root(ids[1])
            if a == b or (border[a] and border[b]):
                continue
            parent[b] = a
            border[a] |= border[b]
            mask[y, x] = True


def refine(rgb, draft, options):
    """Apply supported joins to each fill and report added pixels per draft."""
    if (not options.repair or options.trace_limit < 1 or options.stroke or
            options.denoise < 2 or min(rgb.shape[:2]) < 12):
        return {}
    checkpoint(66, "检查插画斜线与相邻留白")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cuts = draft.lines if draft.technique == "negative" else draft.cuts
    before = {}
    eligible = {}
    for name, mask in draft.masks.items():
        checkpoint()
        before[name] = np.count_nonzero(mask)
        if name == "自定义" and not options.bias:
            continue
        if not _fragmented(mask):
            _stitch(mask, gray, cuts, draft.deferred)
            eligible[name] = mask
    del gray
    if eligible:
        # Recheck connectivity after the corner joins. The same short bridge
        # rules as city scenes protect white cuts and pending white traces.
        bridges.refine(rgb, replace(draft, masks=eligible), options)
    if not options.bias and "自定义" in draft.masks:
        draft.masks["自定义"][:] = draft.masks["均衡"]
    return {k: int(np.count_nonzero(v) - before[k]) for k, v in draft.masks.items()}
