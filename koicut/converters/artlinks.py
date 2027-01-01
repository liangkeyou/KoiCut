"""Follow short, visible brush marks between separate pieces of an illustration."""
import cv2
import numpy as np

from .artpaper import _fragmented
from ..progress import checkpoint
from ..structure import _MAX_SPAN, _tips


def _facing(labels, area, border, radius):
    """Pair the edge of a smaller piece with the nearest substantial neighbour."""
    ids = np.flatnonzero(area >= max(65, area.sum()//4000))
    if len(ids) < 2:
        return
    ids = ids[np.argsort(-area[ids], kind="stable")]
    rank = np.full(len(area), 65535, np.uint16)
    rank[ids] = np.arange(len(ids))
    h, w = labels.shape
    kernel = np.ones((2*radius+1,)*2, np.uint8)
    dy, dx = np.indices(kernel.shape, dtype=np.int32).reshape(2, -1)-radius
    order = np.argsort(dx*dx+dy*dy, kind="stable")
    dy, dx = dy[order], dx[order]
    # Only the labels are full size. Bound the work on long parallel hatching.
    budget = 48_000
    step = max(1, 800_000//w)
    for top in range(0, h, step):
        checkpoint()
        lo, hi = max(0, top-radius), min(h, top+step+radius)
        band = rank[labels[lo:hi]]
        near = cv2.erode(band, kernel)
        outer = cv2.dilate(band, np.ones((3, 3), np.uint8))
        core = slice(top-lo, top-lo+step)
        y, x = np.nonzero((near[core] < band[core]) & (outer[core] == 65535)
                          & (band[core] != 65535))
        if not len(y):
            continue
        y += top
        inside = (x >= 6) & (x < w-6) & (y >= 6) & (y < h-6)
        y, x = y[inside], x[inside]
        if len(y) > budget:
            return
        budget -= len(y)
        stride = max(1, 1_000_000//len(dy))
        for start in range(0, len(y), stride):
            checkpoint()
            a, b = y[start:start+stride], x[start:start+stride]
            neighbours = band[(a[:, None]-lo+dy).clip(0, hi-lo-1),
                              (b[:, None]+dx).clip(0, w-1)]
            hit = (neighbours < band[a-lo, b, None]).argmax(axis=1)
            c, d = a+dy[hit], b+dx[hit]
            valid = (c >= 6) & (c < h-6) & (d >= 6) & (d < w-6)
            a, b, c, d = a[valid], b[valid], c[valid], d[valid]
            ok = ~(border[labels[a, b]] & border[labels[c, d]])
            if ok.any():
                yield np.column_stack((a[ok], b[ok], c[ok], d[ok]))


def _paths(gray, anchors):
    """Sample shallow arcs in both directions, looking for a dark ridge or edge."""
    y, x, yy, xx = anchors.T
    vertical = abs(yy-y) > abs(xx-x)
    major, minor = np.where(vertical, yy-y, xx-x), np.where(vertical, xx-x, yy-y)
    span = abs(major)
    # A diagonal corner has no intermediate sample. Require dark pigment
    # in one of the two possible stair pixels, as well as contrast nearby.
    corner = span == 1
    for a, b, c, d in anchors[corner]:
        for u, v in ((a, d), (c, b)):
            tone = int(gray[u, v])
            contrast = int(gray[u+(u-a)+(u-c), v+(v-b)+(v-d)])-tone
            if contrast >= 6 and tone <= max(gray[a, b], gray[c, d]).item()+16:
                yield 1-min(48, contrast)/64, a, b, c, d, np.array([u]), np.array([v])
    if corner.all():
        return

    y, x, yy, xx, vertical, major, minor, span = (
        v[~corner, None] for v in (y, x, yy, xx, vertical, major, minor, span))
    t = np.arange(span.max()+1, dtype=np.int32)[None, :]
    forward = np.sign(major)*np.minimum(t, span)
    fraction = np.minimum(t/span, 1.)
    active = (t > 0) & (t < span)
    for bend in (0, -1, 1):
        checkpoint()
        side = np.rint(minor*fraction+4*bend*fraction*(1-fraction)).astype(np.int32)
        valid = (abs(np.diff(side, axis=1)) <= 1).all(axis=1)
        rows = y+np.where(vertical, forward, side)
        cols = x+np.where(vertical, side, forward)
        tone = gray[rows, cols].astype(np.int16)
        strength = np.zeros_like(tone)
        ridge = np.zeros_like(tone)
        for r in (2, 5):
            u, v = r*(~vertical), r*vertical
            left = gray[rows-u, cols-v]
            right = gray[rows+u, cols+v]
            strength = np.maximum(strength, np.maximum(left, right)-tone)
            ridge = np.maximum(ridge, np.minimum(left, right)-tone)
        # A pale slash through dark paper is a cut, even near a strong edge.
        edge = np.maximum(tone[:, :1], tone[:, -1:])
        observed = (strength >= 7) & ((tone <= edge+16) | (ridge >= 9))
        valid &= (observed | ~active).all(axis=1)
        score = (np.minimum(48, strength+ridge)*active).sum(axis=1)/(span[:, 0]-1)
        for i in np.flatnonzero(valid):
            length = int(span[i, 0])
            row, col = rows[i, :length+1], cols[i, :length+1]
            cost = length + abs(bend)*.5 - score[i]/20
            yield cost, row[0], col[0], row[-1], col[-1], row, col


def _euler(m):
    """Vertices minus edges plus square faces for four-connected paper."""
    horizontal = m[:, :-1] & m[:, 1:]
    return (np.count_nonzero(m) - np.count_nonzero(horizontal)
            - np.count_nonzero(m[:-1] & m[1:])
            + np.count_nonzero(horizontal[:-1] & horizontal[1:]))


def _new_tip(mask, row, col):
    """Veto a newly aligned five-pixel end facing a different stroke."""
    reach = _MAX_SPAN+8
    top, left = max(0, row.min()-reach), max(0, col.min()-reach)
    before = mask[top:row.max()+reach+1, left:col.max()+reach+1]
    after = before.copy()
    after[row-top, col-left] = True
    _, local = cv2.connectedComponents(after.view(np.uint8), connectivity=4)
    for ids, original in ((local, before), (local.T, before.T)):
        for x, y, xx, _ in _tips(ids):
            if not (original[y, x-4:x+1].all() and original[y, xx:xx+5].all()):
                return True
    return False


def _paint(mask, labels, gray, protected, a, b, row, col, budget):
    # The observed centreline itself must supply at least one missing pixel.
    # Otherwise two existing tips could justify a stair on perfectly blank paper.
    if mask[row, col].all():
        return 0
    # Sample the darker of the two stair pixels along each diagonal step.
    diagonal = (row[1:] != row[:-1]) & (col[1:] != col[:-1])
    if diagonal.any():
        y, x = row[:-1][diagonal], col[:-1][diagonal]
        yy, xx = row[1:][diagonal], col[1:][diagonal]
        first = gray[y, xx] <= gray[yy, x]
        row = np.r_[row, np.where(first, y, yy)]
        col = np.r_[col, np.where(first, xx, x)]
    missing = ~mask[row, col]
    row, col = row[missing], col[missing]
    if not len(row) or len(row) > budget:
        return 0
    if any(layer is not None and layer[row, col].any() for layer in protected):
        return 0
    top, left = row.min()-1, col.min()-1
    box = np.s_[top:row.max()+2, left:col.max()+2]
    old = mask[box]
    path = np.zeros_like(old)
    path[row-top, col-left] = True
    halo = cv2.dilate(path.view(np.uint8), np.ones((3, 3), np.uint8)) != 0
    owners = labels[box][halo & old]
    if ((owners != a) & (owners != b)).any():
        return 0
    # Joining two distinct components must lower Euler characteristic by one.
    # A single contiguous addition cannot erase one white region and split
    # another, so this local test preserves every eight-connected white region.
    if (_euler(old | path) != _euler(old)-1 or
            cv2.connectedComponents(path.view(np.uint8), connectivity=4)[0] != 2
            or _new_tip(mask, row, col)):
        return 0
    mask[row, col] = True
    return int(np.count_nonzero(path))


def _join(mask, gray, protected, limit):
    if _fragmented(mask):
        return 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=4)
    x, y, w, h, area = stats.T
    area[0] = 0
    border = (x == 0) | (y == 0) | (x+w == mask.shape[1]) | (y+h == mask.shape[0])
    pairs = list(_facing(labels, area, border, limit+1))
    if not pairs:
        return 0
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    budget = max(24, min(3000, int(area.sum())//250))
    added = 0
    paths = _paths(gray, np.concatenate(pairs).astype(np.int32))
    order = sorted(paths, key=lambda p: (-area[labels[p[1], p[2]]], p[0]))
    for i, (_, y, x, yy, xx, row, col) in enumerate(order):
        if i % 256 == 0:
            checkpoint()
        a, b = labels[y, x], labels[yy, xx]
        u, v = root(a), root(b)
        if u == v or (border[u] and border[v]):
            continue
        pixels = _paint(mask, labels, gray, protected, a, b, row, col, budget-added)
        if pixels:
            parent[u] = v
            border[v] |= border[u]
            added += pixels
            if added >= budget:
                break
    return added


def refine(rgb, draft, options):
    """Add source-supported paper only to the individual fill layers."""
    if (not options.repair or options.trace_limit < 1 or options.stroke or
            options.denoise < 2 or min(rgb.shape[:2]) < 12):
        return {}
    checkpoint(68, "沿原画笔触核对大块纸片连接")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cuts = draft.lines if draft.technique == "negative" else draft.cuts
    counts = {}
    for name, mask in draft.masks.items():
        checkpoint()
        if name == "自定义" and not options.bias:
            continue
        counts[name] = _join(mask, gray, (cuts, draft.deferred), options.trace_limit)
    if not options.bias and "自定义" in draft.masks:
        draft.masks["自定义"][:] = draft.masks["均衡"]
        counts["自定义"] = counts["均衡"]
    return counts
