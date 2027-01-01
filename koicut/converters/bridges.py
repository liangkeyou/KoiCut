"""Short source-supported joins between substantial retained pieces."""
import cv2
import numpy as np

from ..progress import checkpoint


def _spans(mask, labels, large, cuts, deferred, limit):
    """Find two-pixel-wide horizontal joins, using the original fill only."""
    h, w = mask.shape
    bands = max(1, 400000//w)
    for top in range(3, h-4, bands):
        checkpoint()
        bottom = min(top+bands, h-4)
        a, b = mask[top:bottom], mask[top+1:bottom+1]
        # Start at a two-pixel anchor on the left. Allow staggered tips.
        start = a[:, :-1] & b[:, :-1] & ~(a[:, 1:] & b[:, 1:])
        y, x = np.nonzero(start)
        y += top
        first = labels[y, x]
        live = large[first] & (x > 0)
        y, x, first = y[live], x[live], first[live]
        for length in range(1, limit+1):
            if not y.size:
                break
            col = x+length
            live = col+1 < w
            for blocked in (cuts, deferred):
                if blocked is not None:
                    live &= ~(blocked[y, col] | blocked[y+1, col])
            y, x, first, col = y[live], x[live], first[live], col[live]
            end = mask[y, col+1] & mask[y+1, col+1]
            last = labels[y, col+1]
            take = end & large[last] & (first != last)
            if take.any():
                yield y[take], x[take], first[take], last[take], length
            y, x, first = y[~end], x[~end], first[~end]


def _proposals(mask, labels, large, gray, cuts, deferred, limit, vertical):
    for y, x, left, right, length in _spans(mask, labels, large, cuts, deferred, limit):
        # No unrelated paper on either flank or in the span. Only attach
        # at facing edges, never cross an intervening tip or enclose a hole.
        valid = np.ones(len(y), bool)
        peak = np.zeros(len(y), np.int16)
        edge = np.maximum.reduce([gray[y+i, x+j] for i in (0, 1)
                                  for j in (0, length+1)]).astype(np.int16)
        for i in (-1, 0, 1, 2):
            prefix = labels[y+i, x] == left
            suffix = np.zeros(len(y), bool)
            for j in range(1, length+1):
                owner = labels[y+i, x+j]
                prefix &= owner == left
                suffix |= owner == right
                valid &= prefix | ((owner == 0) & ~suffix) | (owner == right)
                if i in (0, 1):
                    peak = np.maximum(peak, np.where(owner == 0, gray[y+i, x+j], 0))
            valid &= ~suffix | (labels[y+i, x+length+1] == right)
        # The source should show a darker continuation against a brighter
        # flank. A luminous stripe between dark bars must stay a cut.
        middle = x+1+length//2
        flank = np.maximum.reduce([gray[y+i, middle] for i in (-3, -2, 3, 4)])
        valid &= (peak <= edge+12) & (flank >= peak+6)
        cost = 12*length + np.clip(peak-edge, -16, 16) - np.minimum(24, flank-peak)
        for row, col, price in zip(y[valid], x[valid], cost[valid]):
            yield int(price), vertical, int(row), int(col)+1, length


def _join(mask, gray, cuts, deferred, limit):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=4)
    large = stats[:, 4] > 64
    large[0] = False
    if np.count_nonzero(large) < 2:
        return
    # Reject pathological fragmentation or long arrays of competing
    # bridges before allocating a large number of Python objects.
    if n > 200000:
        return
    proposals = []
    for vertical in (False, True):
        def orient(a):
            return a.T if vertical and a is not None else a

        for item in _proposals(orient(mask), orient(labels), large, orient(gray),
                               orient(cuts), orient(deferred), limit, vertical):
            if len(proposals) >= 50000:
                return
            proposals.append(item)
    del labels
    if not proposals:
        return
    # A corner contact cannot carry paper but can already bound a white
    # channel. Recheck with eight neighbours before permitting a join.
    # Include previous joins so a second bridge cannot close a loop.
    checkpoint()
    count, groups = cv2.connectedComponents(mask.view(np.uint8), connectivity=8)
    parent = list(range(count))
    border = np.zeros(count, bool)
    for edge in (groups[0], groups[-1], groups[:, 0], groups[:, -1]):
        border[edge] = True

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    added = np.zeros_like(mask)
    for _, vertical, y, x, length in sorted(proposals):
        ids = groups.T if vertical else groups
        a, b = root(ids[y, x-1]), root(ids[y, x+length])
        if a == b or (border[a] and border[b]):
            continue
        pending = added.T if vertical else added
        if pending[y-1:y+3, x-1:x+length+1].any():
            continue
        pending[y:y+2, x:x+length] = True
        parent[b] = a
        border[a] |= border[b]
    mask |= added


def refine(rgb, draft, options):
    """Connect nearby pieces without rewriting shared ink or incisions."""
    if (not options.repair or options.trace_limit < 1 or options.stroke or
            options.denoise < 2 or min(rgb.shape[:2]) < 12):
        return
    checkpoint(68, "核对大块留纸间的短连接")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cuts = draft.lines if draft.technique == "negative" else draft.cuts
    limit = min(options.trace_limit, 9, max(3, round(max(gray.shape)/450)))
    for name, mask in draft.masks.items():
        checkpoint()
        if name == "自定义" and not options.bias:
            mask[:] = draft.masks["均衡"]
        else:
            _join(mask, gray, cuts, draft.deferred, limit)
