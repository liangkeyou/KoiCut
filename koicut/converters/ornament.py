"""Retain continuous dark and light ridges in relief, tiles and tracery."""
import cv2
import numpy as np


def _runs(signal, radius):
    """A line opening requires contrast along the tangent, even on a curve."""
    supported = np.zeros_like(signal)
    line = np.zeros((2*radius+1,)*2, np.uint8)
    for angle in np.arange(8)*np.pi/8.:
        dx, dy = round(radius*np.cos(angle)), round(radius*np.sin(angle))
        line.fill(0)
        cv2.line(line, (radius-dx, radius-dy), (radius+dx, radius+dy), 1)
        # Symmetric samples ensure the opening cannot extend past the evidence.
        kernel = line | line[::-1, ::-1]
        opened = cv2.morphologyEx(signal, cv2.MORPH_OPEN, kernel,
                                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
        np.maximum(supported, opened, out=supported)
    return supported


def refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge):
    """Reveal narrow grooves against strong illumination on either side."""
    if min(gray.shape) < 24:
        return
    width = max(5, round(10*scale) | 1)
    radius = max(5, round((10.-4.*detail)*scale))
    image = cv2.convertScaleAbs(gray)
    box = np.ones((width, width), np.uint8)
    aligned = cv2.blur(direction, (width, width))
    shade = cv2.blur(gray, (2*width+1,)*2)
    threshold = np.maximum(5., 9.+12.*simplify-6.*detail-4.*focus)
    for operation, sign in ((cv2.MORPH_BLACKHAT, -1.), (cv2.MORPH_TOPHAT, 1.)):
        ridge = cv2.morphologyEx(image, operation, box)
        # Seek a long core with consistent contrast, then expand only within
        # the measured ridge. This follows intersections and gentle curves.
        runs = _runs(ridge, radius)
        core = (runs > threshold) & (aligned > .60) & (straight < .5)
        if not core.any():
            continue
        nearby = cv2.dilate(core.view(np.uint8), box)
        candidate = (nearby > 0) & (ridge > .65*threshold)
        # Bright ridges can split a continuous dark panel. Only retain them
        # in shade and require a longer run before opening a channel.
        candidate &= (shade < 154.) if sign > 0 else (shade > 164.)
        candidate &= sign*(gray-shade) > .35*threshold
        _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.view(np.uint8))
        span = np.maximum(stats[:, 2], stats[:, 3])
        keep = (span >= 5*radius) & (stats[:, 4] >= 12*radius)
        if sign > 0:
            keep &= (span >= 7*radius) & (stats[:, 4] >= 18*radius)
        keep[0] = False
        valid = keep[labels]
        contrast = np.minimum(ridge.astype(np.float32)*1.8, 40.)
        target = -22.+sign*(10.+contrast)
        change = valid*np.maximum(0., sign*(target-tone))
        tone += sign*change
        edge += sign*np.minimum(change, contrast)
        local += sign*.32*np.minimum(change, contrast)
