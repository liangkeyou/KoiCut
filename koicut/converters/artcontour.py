"""Give the contour of a drawn subject more weight than the texture behind it."""
import cv2
import numpy as np

from ..progress import checkpoint
from ..weight import _safe_add


def _edge_band(priority, accents):
    # The subject estimate can be wrong by a few pixels. Use a neighbourhood
    # of its transition as a search area, never as a stroke template.
    side = min(63, max(11, round(min(priority.shape)*.032) | 1))
    box = np.ones((side, side), np.uint8)
    peak = cv2.dilate(priority, box)
    base = cv2.erode(priority, box)
    band = ((peak >= 63) & (peak-base >= 36)).view(np.uint8)
    if accents is not None:
        band[cv2.dilate(accents, np.ones((7, 7), np.uint8)) != 0] = 0
    return band


def _supported(gray, band, marks, black, other, deferred):
    # Work from the initial line layer, before any contour gets stronger.
    # An existing, sustained stroke with air on one side gets at most one
    # extra sample on its pigment side. Skip stipple, dense hatching and
    # thin bright channels, even when adjacent to a very strong contour.
    line = marks.view(np.uint8)
    count = cv2.boxFilter(line, cv2.CV_16U, (11, 11), normalize=False)
    seed = (marks & (count >= 10) & (count < 40)).view(np.uint8)
    adjacent = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    wanted = (adjacent & band).view(bool)
    wanted &= ~marks
    wanted[[0, -1]] = False
    wanted[:, [0, -1]] = False
    del count, seed, adjacent
    if other is not None:
        wanted &= cv2.dilate(other.view(np.uint8), np.ones((5, 5), np.uint8)) == 0
    if deferred is not None:
        wanted &= ~deferred
    for a, b in ((marks, wanted), (marks.T, wanted.T)):
        checkpoint()
        for d in (2, 3, 4):
            pair = a[:, :-d] & a[:, d:]
            b[:, 1:1-d] &= ~pair
            b[:, d-1:-1] &= ~pair
    box = np.ones((7, 7), np.uint8)
    lo, hi = cv2.erode(gray, box), cv2.dilate(gray, box)
    # The extra ink must be visibly darker than the paper beside it.
    # Reverse the sign for white incisions on dark grounds.
    strong, weak = (hi-gray, gray-lo) if black else (gray-lo, hi-gray)
    wanted &= (strong >= 34) & (strong > weak)
    return wanted


def refine(rgb, draft, priority, accents, options):
    if (options.art_mode not in ("mixed", "figure") or options.stroke
            or options.denoise < 2 or priority is None or min(priority.shape) < 32):
        return 0
    band = _edge_band(priority, accents)
    if not band.any():
        return 0
    checkpoint(65, "区分人物外轮廓和背景细纹")
    h, w = rgb.shape[:2]
    band = cv2.resize(band, (w, h), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    masks = list(draft.masks.values())
    added = 0
    for marks, black, other in ((draft.lines, draft.technique != "negative", draft.cuts),
                                (draft.cuts, False, draft.lines)):
        if marks is None:
            continue
        wanted = _supported(gray, band, marks, black, other, draft.deferred)
        # Recheck all variants to avoid joining two strokes or losing a hole
        # in any of the fills. Large-piece joining is a separate decision.
        before = np.count_nonzero(marks)
        _safe_add(marks, wanted, masks, black)
        added += np.count_nonzero(marks)-before
        del wanted
    return int(added)
