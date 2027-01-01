"""Geometric support for observed straight edges on the architecture grid."""
import cv2
import numpy as np


def _evidence(gray, lines, lengths, scale):
    """Check the contrast and polarity along a segment, not just at its centre."""
    x, y, x1, y1 = lines.T
    dx, dy = x1-x, y1-y
    nx, ny = (-dy/lengths)[:, None], (dx/lengths)[:, None]
    t = (np.arange(24, dtype=np.float32)+.5)/24.
    cx, cy = x[:, None]+dx[:, None]*t, y[:, None]+dy[:, None]*t

    def across(radius):
        a = cv2.remap(gray, cx+radius*nx, cy+radius*ny, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(gray, cx-radius*nx, cy-radius*ny, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        return a-b

    # Reject gradual shading and repeated polarity reversals. A real step
    # has most of its contrast close to the line even at modest exposure.
    radius = max(1.15, 1.7*scale)
    near = across(radius)
    far = across(3.5*radius)
    sign = np.sign(np.clip(near, -8., 8.).sum(axis=1, keepdims=True))
    relief = near*sign-.31*np.abs(far)
    votes = np.clip((relief-1.)/2.5, 0., 1.)
    return np.clip((votes.mean(axis=1)-.35)*1.85, 0., 1.)


def strength(gray, scale, detail):
    """Float32 confidence, independent of whether a line is cut or retained."""
    h, w = gray.shape
    result = np.zeros((h, w), np.float32)
    if min(h, w) < 24:
        return result
    # Detect in the original perspective, without snapping to a set of
    # scene axes. The detector returns endpoints in the input coordinates.
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, min(.87, .62/scale),
                                              .62, .63, 26.)
    found = detector.detect(cv2.convertScaleAbs(gray))[0]
    if found is None:
        return result
    lines = found.reshape(-1, 4)
    lengths = np.linalg.norm(lines[:, 2:]-lines[:, :2], axis=1)
    minimum = max(15., (63.-36.*detail)*scale)
    keep = lengths >= minimum
    lines, lengths = lines[keep], lengths[keep]
    if not len(lines):
        return result
    # Bound the dimensions of remap on facades with many parallel features.
    scores = np.empty_like(lengths)
    for start in range(0, len(lines), 8192):
        part = slice(start, start+8192)
        scores[part] = _evidence(gray, lines[part], lengths[part], scale)
    scores *= np.clip(lengths/minimum-.44, 0., 1.)
    # Integer rasterisation keeps maxima at intersections. Do not extend
    # short segments to meet each other through an occluder.
    raster = np.zeros_like(result)
    ends = np.rint(lines).astype(np.int32)
    for i in np.argsort(scores):
        if scores[i] > .08:
            x0, y0, x1, y1 = ends[i]
            cv2.line(raster, (x0, y0), (x1, y1), float(scores[i]))
    # Closely spaced rows (e.g. brick courses) should not fill the facade.
    span = max(25, round(68*scale) | 1)
    density = cv2.blur(raster, (span, span))
    sigma = max(.68, .89*scale)
    cv2.GaussianBlur(raster, (0, 0), sigma, dst=result)
    result *= 2.75*sigma*np.clip(1.46-7.*density*max(.8, scale), .22, 1.)
    return np.clip(result, 0., 1., out=result)
