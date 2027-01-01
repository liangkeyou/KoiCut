"""Recover weak source strokes between two existing, aligned line fragments."""
import cv2
import numpy as np
from .progress import checkpoint


class Trace:
    """Record which source pixels were restored before manual width changes."""
    def __init__(self, limit):
        self.limit = limit
        self.added = None
        self.deferred = None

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
        if not options.get("light"):
            result = _anchored_ink(lines, result, gray)
        if self.added is None:
            self.added = result & ~lines
        else:
            self.added |= result & ~lines
        return result

    def apply_ink(self, lines, proposals, variants):
        """Never fill an entire eight-connected white accent by tracing.

        The drafts already include the original ink and all fill decisions.
        A white component disappears precisely when an eight-connected patch
        of newly painted white pixels has no neighbouring white left. Test
        each draft independently and veto the whole offending path.
        """
        pending = proposals & ~lines
        if not pending.any():
            return lines
        reject = np.zeros_like(pending)
        kernel = np.ones((3, 3), np.uint8)
        for mask in variants.values():
            checkpoint()
            paint = pending & ~mask
            if not paint.any():
                continue
            near = cv2.dilate((~(mask | pending)).view(np.uint8), kernel)
            if not (paint & (near == 0)).any():
                continue
            count, labels = cv2.connectedComponents(paint.view(np.uint8), connectivity=8)
            erased = np.ones(count, bool)
            erased[0] = False
            erased[labels[paint & (near != 0)]] = False
            reject |= erased[labels]
            del labels
        if reject.any():
            count, paths = cv2.connectedComponents(pending.view(np.uint8), connectivity=8)
            skip = np.zeros(count, bool)
            skip[paths[reject]] = True
            pending &= ~skip[paths]
        for mask in variants.values():
            mask |= pending
        return lines | pending

    def apply_cuts(self, cuts, proposals, variants):
        """Only remove retained pixels if every version preserves its pieces.

        Each four-connected group of removed paper must touch exactly one
        surviving piece. Zero neighbours means erasure, two means a split.
        Reject whole candidate strokes, not just their risky pixels: cutting
        an arbitrary subset could leave an isolated fragment inside a stroke.
        """
        pending = proposals & ~cuts
        if not pending.any():
            return cuts
        n, paths = cv2.connectedComponents(pending.astype(np.uint8), connectivity=8)
        reject = np.zeros(n, bool)
        h, w = cuts.shape
        for mask in variants.values():
            checkpoint()
            removed = pending & mask
            y, x = np.nonzero(removed)
            if not y.size:
                continue
            count, groups = cv2.connectedComponents(removed.astype(np.uint8), connectivity=4)
            ids = groups[y, x]
            del groups, removed
            _, kept = cv2.connectedComponents((mask & ~pending).astype(np.uint8), connectivity=4)
            low = np.full(count, np.iinfo(np.int32).max, np.int32)
            high = np.zeros(count, np.int32)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                neighbours = kept[(y+dy).clip(0, h-1), (x+dx).clip(0, w-1)]
                ok = neighbours > 0
                np.minimum.at(low, ids[ok], neighbours[ok])
                np.maximum.at(high, ids[ok], neighbours[ok])
            del kept
            reject[paths[y, x][(low != high)[ids]]] = True
        if reject.any():
            self.deferred = reject[paths]
            pending &= ~self.deferred
        for mask in variants.values():
            mask[pending] = False
        return cuts | pending


def _anchored_ink(lines, result, gray):
    """Reject disconnected flecks from gradients beside an existing edge.

    A real one-pixel diagonal often has no four-neighbour ink at all. Keep
    those components when they have a narrow local ridge in the original.
    Never invent a bridge between diagonal samples.
    """
    pending = result & ~lines
    if not pending.any():
        return result
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    contact = cv2.dilate(lines.view(np.uint8), cross)
    if not (pending & (contact == 0)).any():
        return result
    count, labels = cv2.connectedComponents(pending.view(np.uint8), connectivity=4)
    keep = np.zeros(count, bool)
    keep[labels[pending & (contact != 0)]] = True
    h, w = gray.shape
    step = max(1, 500_000 // w)
    for start in range(0, h, step):
        checkpoint()
        band = slice(start, start+step)
        y, x = np.nonzero(pending[band] & ~keep[labels[band]])
        if not len(y):
            continue
        y += start
        ridge = np.zeros(len(y), np.uint8)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = gray[(y+dy).clip(0, h-1), (x+dx).clip(0, w-1)]
            b = gray[(y-dy).clip(0, h-1), (x-dx).clip(0, w-1)]
            np.maximum(ridge, np.minimum(a, b), out=ridge)
        clear = ridge.astype(np.int16) - gray[y, x] >= 6
        keep[labels[y[clear], x[clear]]] = True
    return lines | keep[labels]


def _reach(anchors, weak, kernel, length):
    """Distance in forward steps. A step may also move one pixel sideways."""
    def step(a):
        return cv2.dilate(a, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    # Require a run behind the gap, not just a speck or a crossing.
    front = anchors & step(anchors & step(anchors))
    dist = np.full(anchors.shape, 255, np.uint8)
    for i in range(1, length+1):
        checkpoint()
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
    noise = np.median(np.abs(cv2.Laplacian(raw, cv2.CV_16S)[::4, ::4]))
    floor = max(6, min(28, round(float(noise)*.65)))
    if mask.size <= 3_000_000:
        return _recover_core(mask, raw, limit, allowed, floor)
    # Keep the noise estimate global. The overlap covers anchor runs,
    # directional growth, the screen detector and the final corner test.
    return _tiled(mask, raw, limit, allowed, floor)


def _tiled(mask, raw, limit, allowed, floor, side=1280):
    h, w = raw.shape
    out = mask.copy()
    halo = limit+24
    for top in range(0, h, side):
        for left in range(0, w, side):
            checkpoint()
            y, x = max(0, top-halo), max(0, left-halo)
            block = np.s_[y:top+side+halo, x:left+side+halo]
            if not mask[block].any():
                continue
            gate = allowed[block] if allowed is not None else None
            tile = _recover_core(mask[block], raw[block], limit, gate, floor)
            out[top:top+side, left:left+side] = tile[top-y:top-y+side, left-x:left-x+side]
    return out


def _recover_core(mask, raw, limit, allowed, floor):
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
        # A shallow V can supply three samples of either sign. Do not
        # reject that single turn unless reversals also repeat nearby.
        valid = np.pad((pos < 3) | (neg < 3) | (pos+neg <= 6), ((0, 1), (0, 1)), mode="edge")
        del pos, neg
        allowed = valid if allowed is None else (allowed & valid)
    extra = _between(mask, raw, limit, floor, allowed)
    extra |= _between(mask.T.copy(), raw.T.copy(), limit, floor, None if allowed is None else allowed.T).T
    # Arcs can change slope sign at the apex. Follow a short, evidenced
    # turn only when the two existing runs approach from opposite sides.
    if limit >= 3:
        for src, out, tone, gate in ((mask, extra, raw, allowed),
                                     (mask.T, extra.T, raw.T, None if allowed is None else allowed.T)):
            checkpoint()
            if min(src.shape) < 7:
                continue
            middle = tone[2:-2]
            weak = cv2.subtract(cv2.min(tone[:-4], tone[4:]), middle) >= floor
            if gate is not None:
                weak &= gate[2:-2]
            anchors = src[2:-2].astype(np.uint8)
            weak &= ~src[2:-2]
            kernel = np.zeros((3, 3), np.uint8)
            kernel[:, 0] = 1
            span = min(6, limit)
            a = _reach(anchors, weak.astype(np.uint8), kernel, span)
            b = _reach(anchors, weak.astype(np.uint8), kernel[:, ::-1], span)
            # Only very short paths with no existing line running alongside.
            occupied = cv2.erode(cv2.dilate(anchors, np.ones((3, 1), np.uint8)),
                                 np.ones((1, 3), np.uint8))
            out[2:-2] |= (cv2.add(a, b) <= span+1) & (occupied == 0)
    extra |= _corners(mask | extra, raw, allowed)
    return mask | extra
