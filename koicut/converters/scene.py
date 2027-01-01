"""Shared, bounded measurements for landscape and architecture photographs."""
import cv2
import numpy as np

from . import photo


def grid(rgb):
    """Bound scene analysis, keeping the original aspect ratio and frame."""
    h, w = rgb.shape[:2]
    ratio = min(1., 2304/max(h, w), (2_800_000/(h*w))**.5)
    if ratio >= 1.:
        return rgb
    return cv2.resize(rgb, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                      interpolation=cv2.INTER_AREA)


def focus_at(shape, point):
    """A local change in texture scale, with no artificial mark at the click."""
    if point is None:
        return np.zeros(shape, np.float32)
    h, w = shape
    y, x = np.ogrid[:h, :w]
    radius = max(1., .19*min(w, h))
    dx = (x.astype(np.float32)-point[0]*(w-1))/radius
    dy = (y.astype(np.float32)-point[1]*(h-1))/radius
    weight = np.clip(1-dx*dx-dy*dy, 0., 1.)
    return weight*weight*(3-2*weight)


def directionality(gray, scale):
    """Compare aligned gradients to total variation in a small neighbourhood."""
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)
    side = max(5, round(12*scale) | 1)
    kernel = (side, side)
    xx, yy, xy = (cv2.blur(a, kernel) for a in (dx*dx, dy*dy, dx*dy))
    return cv2.magnitude(xx-yy, 2*xy)/(xx+yy+1.8)


def open_sky(gray, near, scale):
    """Follow smooth atmospheric gradients from the top edge to a real break."""
    h, w = gray.shape
    soft = photo.blur(np.abs(gray-near), max(1., 3*scale))
    # Low texture alone would mistake smooth lakes and dark rocks for sky.
    # A step edge, even one with modest contrast, stops region growth.
    dx = cv2.Sobel(near, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(near, cv2.CV_32F, 0, 1, scale=.125)
    calm = (soft < 2.6) & (cv2.magnitude(dx, dy)*scale < .96)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(calm.view(np.uint8))
    votes = np.bincount(labels[:max(1, h//32)].ravel(), minlength=count)
    keep = (votes >= .06*w*max(1, h//32)) & (stats[:, 4] >= .03*h*w)
    keep[0] = False
    sky = keep[labels].astype(np.float32)
    # A uniform scan has no skyline. Do not create one from a vertical ramp.
    if not keep.any() or sky.mean() > .97:
        return np.zeros_like(gray)
    return np.clip(photo.blur(sky, max(1., 4.5*scale)), 0., 1.)
