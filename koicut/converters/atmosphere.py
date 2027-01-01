"""Long, faint contours in mist and open cloud banks."""
import cv2
import numpy as np


def _contours(near, wide, sky, scale, detail):
    h, w = near.shape
    # Work in units of the smoothing radius of near. A typical edge spans
    # several pixels here even for a small original.
    step = max(1., 2.4*scale)
    size = round(w/step), round(h/step)
    small = cv2.resize(near, size, interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(wide, size, interpolation=cv2.INTER_AREA)
    air = cv2.resize(sky, size, interpolation=cv2.INTER_AREA)
    air = cv2.GaussianBlur(air, (0, 0), 9.)
    # Compare gradients across two spatial scales. A linear ramp has the
    # same slope on both and should never turn into a stripe in the sky.
    dx = cv2.Sobel(small, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(small, cv2.CV_32F, 0, 1, scale=.125)
    sx = cv2.Sobel(coarse, cv2.CV_32F, 1, 0, scale=.125)
    sy = cv2.Sobel(coarse, cv2.CV_32F, 0, 1, scale=.125)
    mag = cv2.magnitude(dx, dy)
    sharp = mag-cv2.magnitude(sx, sy)
    # Canny with floating-point source gradients quantized only after
    # differentiation, so even a faint mountain edge has stable direction.
    path = cv2.Canny(np.int16(dx*64), np.int16(dy*64), 34, 98, L2gradient=True)
    path[(air < .055) | (sharp < .23+.2*mag) | (mag > 9.)] = 0
    # Near a border the coarse filter loses support before the narrow
    # filter. Suppress parallel responses there to avoid framing the sky.
    for a, y, x in ((path, dy, dx), (path.T, dx.T, dy.T)):
        for band in (slice(12), slice(-12, None)):
            a[band][np.abs(y[band]) > np.abs(x[band])] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(path, connectivity=8)
    reach = np.maximum(stats[:, 2], stats[:, 3])
    # A single sharp point can start a long, barely visible run. Require
    # contrast along the contour as a whole to keep open sky spacious.
    contrast = np.bincount(labels.ravel(), weights=mag.ravel(), minlength=count)
    keep = (reach >= 76-54*detail) & (contrast >= (1.95-.8*detail)*stats[:, 4])
    keep[0] = False
    if not keep.any():
        return
    distance = cv2.distanceTransform((~keep[labels]).view(np.uint8), cv2.DIST_L2, 3)
    width = cv2.GaussianBlur(np.minimum(mag, 3.), (0, 0), 1.8)
    return 1.08+.38*width+.37*detail-distance


def refine(near, wide, sky, tone, edge, scale, detail, simplify, focus):
    """Reinstate observed edges lost when smooth sky is cleared to white."""
    h, w = near.shape
    if min(h, w) < 32 or not sky.any():
        return
    contours = _contours(near, wide, sky, scale, detail)
    if contours is None:
        return
    strength = cv2.resize(contours, (w, h), interpolation=cv2.INTER_LINEAR)
    strength = np.clip(strength-.32*simplify+.24*focus-.44*sky, 0., 1.)
    # Only add dark strokes on pale fields. Foreground shadows and their
    # incised highlights keep the polarity selected by the scene analysis.
    strength *= np.clip((tone+12.)/20., 0., 1.)
    tone += strength*np.minimum(-86.-tone, 0.)
    edge += strength*np.minimum(-76.-edge, 0.)
