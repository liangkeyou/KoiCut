"""Give vulnerable retained strokes room to widen into unoccupied paper."""
import cv2
import numpy as np

from ..progress import checkpoint
from ..weight import _ring, _safe_add


# A one-pixel chord crosses the centre when opposite neighbours are
# both white. Ignore isolated dots and tips without two cardinal contacts.
_chord = np.array([any(not (k & pair) for pair in (17, 34, 68, 136))
                   for k in range(256)], dtype=np.uint8)
_thin = _chord & np.array([(k & 85).bit_count() >= 2 for k in range(256)], np.uint8)


def _widen(mask, observed, cuts, deferred):
    neighbours = cv2.filter2D(mask.view(np.uint8), -1, _ring)
    fragile = cv2.LUT(neighbours, _thin)
    fragile &= observed
    fragile &= mask.view(np.uint8)
    del neighbours
    if not fragile.any():
        return
    # A tiny detached mark cannot carry a load. Leave those marks alone
    # instead of making each one heavier. Work on substantial strokes only.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=4)
    substantial = stats[:, 4] >= max(80, min(320, max(mask.shape)//18))
    substantial[0] = False
    # Only move into open space. With parallel strokes five pixels apart
    # even simultaneous growth from both sides leaves two clear pixels.
    wanted = np.zeros_like(mask)
    step = max(1, 500000//mask.shape[1])
    for start in range(4, len(mask)-4, step):
        checkpoint()
        y, x = np.nonzero(fragile[start:min(start+step, len(mask)-4), 4:-4])
        y += start
        x += 4
        keep = substantial[labels[y, x]]
        y, x = y[keep], x[keep]
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            room = ~(mask[y+dy, x+dx] | mask[y+2*dy, x+2*dx] |
                     mask[y+3*dy, x+3*dx] | mask[y+4*dy, x+4*dx])
            wanted[y[room]+dy, x[room]+dx] = True
    del labels, stats, fragile
    if not wanted.any():
        return
    for block in (cuts, deferred):
        if block is not None:
            wanted[block] = False
    # A lone sideways protrusion would just move a fragile tip outward.
    # Check support across the proposed band before committing candidates.
    code = cv2.filter2D((mask | wanted).view(np.uint8), -1, _ring)
    wanted[cv2.LUT(code, _chord) != 0] = False
    del code
    # Check each parity group against the updated neighbourhood. Never
    # close a white hole, split a channel or join different retained pieces.
    _safe_add(mask, wanted, (), True)


def refine(rgb, draft, options):
    """Support thin source strokes in each fill, keeping shared lines intact."""
    if (not options.repair or not options.trace_limit or options.stroke or
            options.denoise < 2 or min(rgb.shape[:2]) < 12):
        return
    checkpoint(67, "复核细线连接与留白宽度")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    observed = (contrast >= 14).view(np.uint8)
    del gray, contrast
    cuts = draft.lines if draft.technique == "negative" else draft.cuts
    for name, mask in draft.masks.items():
        checkpoint()
        if name == "自定义" and not options.bias:
            mask[:] = draft.masks["均衡"]
        else:
            _widen(mask, observed, cuts, draft.deferred)
