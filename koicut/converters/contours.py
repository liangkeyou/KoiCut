"""Reconnect interrupted cheek outlines using photographic and matte edges."""

import cv2
import numpy as np


def refine(rgb, alpha, box, points, tone, edge):
    """Reinforce long silhouette edges on the portrait analysis grid in place."""
    x, _, fw, fh = box
    if points is None or min(fw, fh) < 42:
        return
    h, w = tone.shape
    # Eye and mouth heights track head roll. Stay outside the eye sockets.
    for side, sign in enumerate((-1, 1)):
        eye_x, eye_y = points[side]
        lip_x, lip_y = points[side+3]
        lo = max(0, int(eye_y-.16*fh))
        hi = min(h, round(lip_y+.21*fh))
        outer = x+(.5+sign*.68)*fw
        inner = min(eye_x, lip_x)-fw*.07 if side == 0 else max(eye_x, lip_x)+fw*.07
        left, right = max(0, int(min(outer, inner))), min(w, round(max(outer, inner)))
        if right-left < fw*.08 or hi-lo < fh*.16:
            continue
        # In either crop the first column faces the background.
        cols = slice(left, right) if side == 0 else slice(right-1, left-1 if left else None, -1)
        strip = np.s_[lo:hi, cols]
        _reconnect(rgb[strip], alpha[strip], tone[strip], edge[strip], fw, fh)


def _reconnect(rgb, alpha, tone, edge, fw, fh):
    step = max(3, round(.03*fw))
    if alpha.shape[1] <= 2*step:
        return
    # Require both foreground support on the inside and lower confidence
    # outside. The neural mask may be several pixels off in either direction.
    outer, inner = alpha[:, :-2*step], alpha[:, 2*step:]
    transition = (inner > .65) & (outer < .5) & (inner-outer > .34)
    if not transition.any():
        return
    sigma = max(.85, fw*.005)
    color = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigma)
    grad = cv2.Sobel(color, cv2.CV_32F, 1, 0, scale=sigma/8)[:, step:-step]
    # A colour transition may be strong even where greyscale luminance
    # barely changes. No hue or brightness ordering is assumed.
    response = np.maximum(np.abs(grad).max(axis=2)*.50, np.ptp(grad, axis=2))
    score = response * transition * (1 - np.abs(alpha[:, step:-step]-.5))
    score = cv2.GaussianBlur(score, (3, 7), .75, sigmaY=1.4)*transition
    rows = np.arange(len(score))
    cols = score.argmax(axis=1)
    valid = score[rows, cols] > 3
    # Stabilize a noisy ridge across a few neighbouring rows. Retain the
    # smoothed position only when supported by a local colour transition.
    smoothed = cv2.GaussianBlur(cols.astype(np.float32)[:, None], (1, 7), 1.35).ravel()
    smooth = np.rint(smoothed).astype(int).clip(0, score.shape[1]-1)
    cols = np.where(score[rows, smooth] > 3, smooth, cols)+step
    stroke = max(1, round(fw*.0035))
    # Reject jumps to an unrelated boundary, and short texture fragments.
    adjacent = valid[1:] & valid[:-1] & (np.abs(np.diff(cols)) <= 2*stroke)
    starts = np.flatnonzero(np.diff(np.r_[False, adjacent, False]))
    for start, stop in starts.reshape(-1, 2):
        if stop-start < max(9, .085*fh):
            continue
        rr, cc = rows[start:stop+1], cols[start:stop+1]
        offsets = np.arange(-stroke, stroke+1)
        supported = (tone[rr[:, None], cc[:, None]+offsets] < -22).any(axis=1)
        # A gap must be appreciable relative to face size. Extend each
        # repair slightly onto existing ink so there is no floating segment.
        radius = max(2, round(.009*fw))
        nearby = (tone[rr[:, None], cc[:, None]+np.arange(-radius, radius+1)] < -22).any(axis=1)
        if not supported.any() or (~nearby).sum() < max(3, fh*.012, min(len(rr)*.08, fh*.03)):
            continue
        # Give repairs a short overlap at the ends on the same ridge.
        span = min(2*step+1, len(rr))
        gaps = np.convolve(~supported, np.ones(span, np.uint8), mode="same") > 0
        # The coarse matte can report short parallel streaks in the
        # background. Remove only small fragments fully contained between
        # the traced silhouette and its low-confidence outer margin.
        margin_mask = np.zeros_like(alpha, bool)
        xx = np.maximum(0, cc[:, None]-np.arange(stroke+1, round(.055*fw)+1))
        margin_mask[rr[:, None], xx] = True
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (margin_mask & (tone < -16)).view(np.uint8))
        discard = stats[:, 4] < max(12, .0016*fw*fh)
        # Use the same foreground threshold as the edge search. A single
        # half-covered pixel on a blurred border is weak evidence for ink.
        total = np.bincount(labels.ravel(), weights=alpha.ravel())
        discard &= total < .5*stats[:, 4]
        discard[labels[alpha >= .65]] = False
        discard[labels[rr[~gaps]]] = False
        discard[labels[rr[[0, -1]]]] = False
        discard[labels[rr, xx[:, -1]]] = False
        discard[0] = False
        tone[discard[labels]] = 72
        edge[discard[labels]] = 0
        # Constrain edits to breaks and their immediate neighbours.
        x = cc[gaps, None]+offsets
        y = rr[gaps, None]
        tone[y, x] = np.minimum(tone[y, x], -77)
        edge[y, x] = np.minimum(edge[y, x], -64)
