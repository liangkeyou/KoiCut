"""Local tone anchors for photographic eyes and expressions."""
import cv2
import numpy as np


def _window(shape, start, end, center, rx, ry):
    """Finite, feathered ellipse along the actual eye or lip axis."""
    span = float(np.linalg.norm(end-start))
    if span < 7 or min(rx, ry) < 2:
        return None
    co, si = (end-start)/span
    cx, cy = center
    reach = int(np.ceil(max(rx, ry))) + 1
    ys = slice(max(0, int(cy)-reach), min(shape[0], int(cy)+reach+1))
    xs = slice(max(0, int(cx)-reach), min(shape[1], int(cx)+reach+1))
    dy, dx = np.ogrid[ys, xs]
    dx, dy = dx.astype(np.float32)-cx, dy.astype(np.float32)-cy
    u, v = (dx*co+dy*si)/rx, (dy*co-dx*si)/ry
    return (ys, xs), np.clip((1-u*u-v*v)*1.85, 0., 1.)


def refine(raw, gray, box, points, tone, local, edge):
    """Steer only existing photographic contrast, before background fade."""
    if points is None or min(box[2:]) < 48:
        return
    left, right, _, a, b = points
    span = float(np.linalg.norm(right-left))
    width = float(np.linalg.norm(b-a))
    if not .18*box[2] < span < .8*box[2]:
        return
    for eye in (left, right):
        region = _window(gray.shape, left, right, eye, .39*span, .2*span)
        if region is not None:
            _balance(region, raw, gray, tone, local, edge, span, eye=True)
    if .14*box[2] < width < .8*box[2]:
        region = _window(gray.shape, a, b, (a+b)/2, .61*width, .255*width)
        if region is not None:
            _balance(region, raw, gray, tone, local, edge, span, eye=False)


def _balance(region, raw, gray, tone, local, edge, span, *, eye):
    index, mask = region
    g = gray[index]
    sample = g[mask > .4]
    if sample.size < 32:
        return
    black, light = np.percentile(sample, [6, 90])
    if light-black < 18:
        return
    # A high-pass mark on a dark lip or eyelid can be lighter than the
    # inside of the mouth or the iris without being a paper-white opening.
    gain = float(np.clip(126/(light-black), .55, 2.0))
    level = (g-float(black))*gain
    anchor = level - (65 if eye else 58)
    # Preserve the lid and smile creases on the lit side. Light teeth and
    # reflections in lip gloss should retain their own edges too.
    if eye:
        blend = mask * (.08 + .40*np.clip((83-level)/49, 0, 1))
    else:
        confidence = float(np.clip((light-black-35)/85, .28, 1.))
        blend = mask * (.25 + .46*np.clip((104-level)/42, 0, 1)) * confidence
    target = tone[index]
    target += blend*(anchor-target)
    local[index] *= 1-.72*blend
    edge[index] *= 1-.71*blend
    if eye:
        # Rescue localized reflections in the dark portion of an eye.
        k = 2*max(1, round(.037*span))+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        patch = cv2.GaussianBlur(raw[index], (0, 0), max(.45, span*.004))
        peak = cv2.morphologyEx(patch, cv2.MORPH_TOPHAT, kernel)
        sparkle = np.clip((peak.astype(np.float32)*min(gain, 1.3)-9)/16, 0, 1)
        # Do not spread an already bright catchlight into the surrounding
        # iris or mistake fine lashes against the lit lid for a reflection.
        neighbours = cv2.dilate(level, kernel)
        sparkle *= np.clip((107-neighbours)/39, 0, 1)
        sparkle *= mask*np.clip((75-level)/34, 0, 1)
        target += 155*sparkle
