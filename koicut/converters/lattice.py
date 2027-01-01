"""Recover faint repeated bars in low-contrast glass and cable arrays."""
import cv2
import numpy as np

from ..progress import checkpoint


def _support(residual, radius):
    """Measure contrast along tangents, allowing intersecting lattice bars."""
    signal = np.clip(residual, -12., 12.)
    low = np.zeros_like(signal)
    high = np.zeros_like(signal)
    for a in np.arange(12)*np.pi/12:
        checkpoint()
        x, y = round(radius*np.cos(a)), round(radius*np.sin(a))
        kernel = np.zeros((2*abs(y)+1, 2*abs(x)+1), np.float32)
        cv2.line(kernel, (abs(x)-x, abs(y)-y), (abs(x)+x, abs(y)+y), 1.)
        response = cv2.filter2D(signal, -1, kernel/kernel.sum())
        np.minimum(low, response, out=low)
        np.maximum(high, response, out=high)
    return -low, high


def _competition(gray, straight, radius, detail, simplify):
    """Measure broad, well-defined framing already present around a fine grid."""
    # Work above the pane scale. Fine texture alone or a bright, unstructured
    # patch beside a facade should not be mistaken for a supporting beam.
    span = (10*radius+1,)*2
    plane = cv2.blur(gray, (2*radius+1,)*2)
    relief = cv2.absdiff(plane, cv2.blur(plane, (8*radius+1,)*2))
    contrast = np.clip((cv2.blur(relief, span)-4.)/6., 0., 1.)
    frame = np.clip((cv2.blur(straight, span)-.02)/.05, 0., 1.)
    return contrast*frame*np.minimum(1., simplify*(2.4-2.*detail))


def refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge):
    if min(gray.shape) < 48:
        return
    radius = max(6, round(8*scale))
    delta = gray-cv2.GaussianBlur(gray, (0, 0), max(1.4, 2.4*scale))
    dark, light = _support(delta, radius)
    box = (radius*5+1,)*2
    rough = cv2.blur(np.abs(delta), box)
    threshold = np.maximum(2.5, 2.4+1.8*simplify-detail-.7*focus)
    peak = np.maximum(dark, light)
    texture = cv2.blur(peak, box)
    black = cv2.blur((tone < -22.).astype(np.float32), box)
    competition = None
    for sign, support, background in ((-1., dark, 1.-black), (1., light, black)):
        core = (support > threshold) & (delta*sign > 1.8)
        # Count transitions rather than pixels to reject solitary wide edges.
        span = radius*10+1
        repeats = np.zeros_like(gray)
        for rows in (core, core.T):
            changes = np.zeros(rows.shape, np.uint8)
            changes[1:] = rows[1:] & ~rows[:-1]
            count = cv2.boxFilter(changes, cv2.CV_32F, (span, span), normalize=False,
                                  borderType=cv2.BORDER_CONSTANT)
            np.maximum(repeats, count if rows is core else count.T, out=repeats)
        # Only reveal bars in smooth, mostly solid fields. With random
        # texture the directional mean is weak relative to local contrast.
        match = (repeats > 2.5*span) & (rough < 4.5) & (background > .84)
        match &= texture > rough*.875+.04
        if not (core & match).any():
            continue
        candidate = (support > threshold*.54) & (delta*sign > .65) & match
        closed = cv2.morphologyEx(candidate.view(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        candidate |= (closed > 0) & (support > 1.) & (delta*sign > 0.)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.view(np.uint8))
        strong = np.bincount(labels[core & candidate], minlength=n)
        size = np.maximum(stats[:, 2], stats[:, 3])
        # Reopening a light slit in a dark wall can detach a whole panel.
        # Require a longer, better supported pattern for these incisions.
        length = 12 if sign > 0 else 9
        keep = (size > radius*length) & (strong > radius*length*1.5)
        keep[0] = False
        if not keep.any():
            continue
        valid = keep[labels]
        # Give uninterrupted primary framing priority. Vote on entire groups
        # so a beam crossing a grid cannot punch a local hole in that grid.
        if competition is None:
            competition = _competition(gray, straight, radius, detail, simplify)
        weight = np.bincount(labels[valid], competition[valid], minlength=n)
        keep &= weight < .55*stats[:, cv2.CC_STAT_AREA]
        valid = keep[labels]
        target = -22.+sign*26.
        tone[valid] += sign*np.maximum(0., sign*(target-tone[valid]))
