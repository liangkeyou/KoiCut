"""Source evidence for tilted illustrated faces with open or closed eyes."""
import cv2
import numpy as np

from . import face
from ..progress import checkpoint


def supported(gray, points):
    """Reject two weak dark patches on folds or variegated petals."""
    (x, y), (u, v) = points
    gap = u-x
    cx, cy = (x+u)*.5, (y+v)*.5
    cheeks = gray[int(cy+.38*gap):int(cy+.60*gap), int(cx-.27*gap):int(cx+.27*gap)]
    if not cheeks.size:
        return False
    radius = max(1, round(.10*gap))
    level = cheeks.mean()
    for a, b in np.rint(points).astype(int):
        eye = gray[max(0, b-radius):b+radius, max(0, a-radius):a+radius]
        if not eye.size or level-eye.mean() < 30+.08*level:
            return False
    return True


def paired_heads(rgb):
    """Measure paired shadows above a quiet, lighter cheek region.

    The fixed spacing is only a sampling scale. Coordinates come from two
    independent local extrema. Never stamp landmarks onto the artwork.
    """
    h, w = rgb.shape[:2]
    for gap in (45, 66, 99, 148, 222):
        if gap > min(h, w)*.55:
            break
        checkpoint()
        ratio = 24/gap
        small = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        level = cv2.blur(gray, (7, 5))
        depth = cv2.blur(gray, (17, 17))-level
        peaks = (depth > 12) & (depth == cv2.dilate(depth, np.ones((13, 13), np.uint8)))
        y, x = np.nonzero(peaks)
        # Repeating stamps and flat peaks can otherwise make pairing quadratic.
        if not 2 <= len(x) <= 650:
            continue
        dx = x[None, :]-x[:, None]
        dy = y[None, :]-y[:, None]
        a, b = np.nonzero((dx >= 16) & (dx < 29) & (np.abs(dy) <= 16))
        if not 0 < len(a) <= 1200:
            continue
        ux, uy = dx[a, b]/24, dy[a, b]/24
        cx, cy = (x[a]+x[b])*.5, (y[a]+y[b])*.5

        def sample(field, left, right, top, bottom):
            # Sample along and across the actual eye axis, including head roll.
            j, i = np.mgrid[top:bottom:2, left:right:2].reshape(2, -1)
            cols = cx[:, None]+ux[:, None]*i-uy[:, None]*j
            rows = cy[:, None]+uy[:, None]*i+ux[:, None]*j
            return cv2.remap(field, cols.astype(np.float32), rows.astype(np.float32),
                             cv2.INTER_LINEAR)

        r, g, blue = cv2.split(small.astype(np.float32))
        pale = (r >= g-5) & (r >= blue-8) & (g >= blue-20) & (r >= 160) & (blue >= 75)
        skin = sample(pale.astype(np.float32), -15, 16, 5, 18).mean(1)
        cheeks = sample(gray, -15, 16, 6, 17)
        light = cheeks.mean(1)
        bridge = sample(gray, -5, 6, 2, 8).mean(1)
        mouth = light-sample(gray, -6, 7, 10, 21).min(1)
        eye = np.maximum(level[y[a], x[a]], level[y[b], x[b]])
        good = (light > 170) & (light < 230) & (cheeks.std(1) < 46)
        good &= (light-eye > 41) & (bridge > light-35) & (mouth > 8) & (cy > 8)
        # Cool iris accents or two dark eyelids above a distinct mouth.
        # Require evidence in BOTH patches, permitting asymmetric eyes.
        cool = np.ones(len(a), bool)
        for start in (-16, 7):
            patch = sample(gray, start, start+10, -2, 9)
            good &= (patch.min(1) < 115) & (patch.max(1) >= 165)
            cool &= sample(blue-r, start, start+10, -2, 9).max(1) > 18
        span = np.hypot(ux, uy)*gap
        colored = cool & (skin > .35) & (eye < 90) & (mouth > 12)
        subtle = cool & (skin > .8) & (cheeks.std(1) < 26) & (span > 90)
        closed = (skin > .84) & (mouth > 90) & (span > 80) & (cheeks.std(1) < 34)
        good &= (colored | subtle | closed) & (span >= 49) & (cy/ratio > .08*h)
        for k in np.flatnonzero(good)[:12]:
            points = np.float32([[x[a[k]], y[a[k]]], [x[b[k]], y[b[k]]]])/ratio
            width = float(1.94*span[k])
            px, py = points.mean(0).tolist()
            yield face.Face((px-.5*width, py-.43*width, width, width), points, .74)
