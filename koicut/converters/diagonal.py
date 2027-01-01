"""Rasterise narrow diagonal strokes without joining separate silhouettes."""
import cv2
import numpy as np

from ..progress import checkpoint


def _corners(mask, gray, cuts, deferred, sign):
    # A diagonal step has two opposite occupied corners in a 2x2 block.
    # Exclude broad regions meeting at a corner and strokes with no tangent.
    m = mask[:, ::sign]
    g = gray[:, ::sign]
    h, w = m.shape
    stride = max(1, 750000//w)
    for start in range(2, h-3, stride):
        checkpoint()
        end = min(start+stride, h-3)
        a = m[start:end]
        b = m[start+1:end+1]
        y, x = np.nonzero(a[:, 2:-3] & b[:, 3:-2] & ~a[:, 3:-2] & ~b[:, 2:-3])
        if not x.size:
            continue
        y += start
        x += 2
        # Look for continuation on the same diagonal or an adjacent stair.
        back = m[y-1, x-1] | m[y-1, x] | m[y, x-1]
        ahead = m[y+2, x+2] | m[y+1, x+2] | m[y+2, x+1]
        thin = ~(m[y-1, x] & m[y, x-1]) & ~(m[y+1, x+2] & m[y+2, x+1])
        # A side touching a third stroke cannot be used. Preserve explicit
        # incisions and any candidate cuts deferred by tracing.
        left = ~(m[y+1, x-1] | m[y+2, x])
        right = ~(m[y-1, x+1] | m[y, x+2])
        for protected in (cuts, deferred):
            if protected is not None:
                p = protected[:, ::sign]
                left &= ~p[y+1, x]
                right &= ~p[y, x+1]
        # Require real contrast across the stroke, even on a light-on-dark
        # edge. Only a single square is needed to sample the line on a grid.
        center = (g[y, x].astype(np.float32)+g[y+1, x+1])*.5
        hi = np.maximum(g[y+2, x-1], g[y-1, x+2])
        lo = np.minimum(g[y+2, x-1], g[y-1, x+2])
        observed = np.maximum(hi-center, center-lo) >= 6.
        tangent = (back & ahead) | m[y-1, x-1] | m[y+2, x+2]
        use = tangent & thin & observed & (left | right)
        choose_left = left & (~right | (g[y+1, x] <= g[y, x+1]))
        yy = y[use] + choose_left[use]
        xx = x[use] + ~choose_left[use]
        if xx.size:
            yield yy, xx if sign == 1 else w-1-xx


def isolated(mask, gray, cuts, deferred):
    """Yield batches of corner proposals, independent of any newly added ink."""
    # Read both orientations from the same image. Newly covered pixels
    # must never be used to extend a stroke recursively.
    pending = np.zeros_like(mask)
    for sign in (1, -1):
        for y, x in _corners(mask, gray, cuts, deferred, sign):
            pending[y, x] = True
    # Do not join neighbouring proposals across a thin white channel.
    step = max(1, 750000//mask.shape[1])
    for start in range(0, len(mask), step):
        checkpoint()
        y, x = np.nonzero(pending[start:start+step])
        y += start
        alone = ~(pending[y-1, x] | pending[y+1, x] | pending[y, x-1] | pending[y, x+1])
        if alone.any():
            yield y[alone], x[alone]


def refine(rgb, draft, options):
    """Resolve corner-only sampling in each fill without changing shared lines."""
    if not options.repair or options.trace_limit < 1 or min(rgb.shape[:2]) < 8:
        return
    checkpoint(66, "核对斜向线条的像素连接")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cuts = draft.lines if draft.technique == "negative" else draft.cuts
    for name, mask in draft.masks.items():
        if name == "自定义" and not options.bias:
            mask[:] = draft.masks["均衡"]
            continue
        for y, x in isolated(mask, gray, cuts, draft.deferred):
            mask[y, x] = True
