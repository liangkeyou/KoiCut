"""Estimate when a two-tone cut may lose important light and shade."""
import cv2
import numpy as np


def _shaded_areas(sample, multiple_lights, scattered):
    gray = sample.astype(np.int16)
    center = gray[1:-1, 1:-1]

    def ramp(a, b):
        # Three pixels progressing in one direction at similar rates.
        step = np.abs(a - b)
        return (step >= 2) & (step <= 28) & (2 * np.abs(a + b - 2 * center) <= step)

    shading = ramp(gray[1:-1, :-2], gray[1:-1, 2:]) | ramp(gray[:-2, 1:-1], gray[2:, 1:-1])
    # Look for sustained gradation, especially details a cut will fill in
    # with a solid shadow. Isolated antialiased edges contribute very little.
    patches = cv2.blur(shading.astype(np.float32), (5, 5)) > .4
    # A bright background and a few disconnected dark objects are common.
    # In that case look for gradation over much more of the frame.
    coverage = .12 if multiple_lights or scattered else .40
    shadow = (patches & (center < 100)).mean()
    return patches.mean() >= coverage and shadow >= (.07 if scattered else .085)


def _separated(mask, fraction=.02, count=2):
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
    areas = stats[1:, cv2.CC_STAT_AREA]
    return np.count_nonzero(areas >= fraction * mask.size) >= count


def complex_lighting(rgb: np.ndarray) -> bool:
    """Flag substantial, interleaved light and shade in an RGB uint8 image.

    This is a conservative warning heuristic, not a light source count.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        return False
    # Sample actual pixels first. Area averaging would manufacture intermediate
    # tones from hatching, screentones and binary line art.
    sample = cv2.resize(rgb, (min(w, 384), min(h, 384)), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    # Use a fixed grid in fractions of the frame so the contrast and region
    # tests have the same scale at different input resolutions.
    thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    broad = cv2.GaussianBlur(thumb.astype(np.float32), (9, 9), 1.25)
    low, high = np.percentile(broad, (2, 98))
    span = high - low
    if span < 110:
        return False

    # A gradient or a single broad glow can span the full range but changes
    # very little when blurred at a second, coarser scale.
    surround = cv2.GaussianBlur(broad, (25, 25), 4)
    if cv2.absdiff(broad, surround).mean() < 5:
        return False
    # A single pool of light (or a vignette) generally has just one large
    # region at either end of its tonal range.
    multiple_lights = _separated(broad > high - .35 * span)
    # A bright window may push smaller pools of reflected light below the
    # global threshold. Check for several local peaks on a darker field.
    scattered = (np.mean(broad > 150) < .30 and
                 _separated((broad > 115) & (broad - surround > 22), .005, 3))
    if not (multiple_lights or scattered or _separated(broad < low + .35 * span)):
        return False
    # Ignore subjects on a mostly solid backdrop, allowing slight JPEG noise.
    histogram = np.bincount(gray.ravel(), minlength=256)
    if np.convolve(histogram, np.ones(9), mode="valid").max() > .55 * gray.size:
        return False
    return bool(_shaded_areas(gray, multiple_lights, scattered))
