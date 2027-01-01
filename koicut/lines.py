"""Extract dark illustration strokes in the source pixel grid."""

import cv2
import numpy as np
from .progress import checkpoint


# Blur sigma, minimum seed contrast, noise multiplier, minimum component area.
_MODES = {
    "clean": (0.85, 32, 2.4, 12),
    "balanced": (0.68, 21, 2.0, 7),
    "fine": (0.52, 13, 1.8, 4),
    "scan": (0.58, 9, 1.7, 5),
}
_AXES = ((0, 1), (1, 0), (1, 1), (1, -1))


def _noise(gray):
    # Median absolute five-point Laplacian, sampled after taking differences.
    lap = cv2.Laplacian(gray, cv2.CV_16S)
    return np.median(np.abs(lap[::3, ::3])) / (0.6745 * np.sqrt(20))


def _shift(padded, shape, border, dy, dx):
    y, x = border + dy, border + dx
    return padded[y:y + shape[0], x:x + shape[1]]


def _across_ink(tone, dy, dx, step):
    """Has a long probe crossed darker ink before reaching its samples?

    A light sliver between two strokes can be darker than both *distant*
    samples. Look for a deeper trough along this axis only: a crossing on
    another axis cannot disqualify an otherwise supported thin stroke.
    Keep dark pigment and tolerate modest shading and antialiasing.
    """
    span = 2*step + 1
    if dy and dx:
        kernel = np.eye(span, dtype=np.uint8)
        if dx < 0:
            kernel = kernel[:, ::-1]
    else:
        kernel = np.ones((span if dy else 1, span if dx else 1), np.uint8)
    return (tone >= 108) & (cv2.subtract(tone, cv2.erode(tone, kernel)) > 30)


def _ridge(gray, smooth, guard=True):
    # Look for lighter pixels on BOTH sides of a stroke. A single tone
    # boundary has no such pair; a wide ink stroke gives one filled band.
    radius = min(16, max(8, round(max(gray.shape) / 160)))
    padded = cv2.copyMakeBorder(smooth, radius, radius, radius, radius,
                                cv2.BORDER_REPLICATE)
    score = np.zeros_like(gray)
    # Requiring contrast in the original too keeps blur from painting gaps.
    center = cv2.max(gray, smooth)
    for distance in (2, radius // 2, radius):
        checkpoint()
        best = np.zeros_like(gray)
        for dy, dx in _AXES:
            step = round(distance * 0.7071) if dx and dy else distance
            a = _shift(padded, gray.shape, radius, dy * step, dx * step)
            b = _shift(padded, gray.shape, radius, -dy * step, -dx * step)
            sides = cv2.min(a, b)
            if guard and step >= 2:
                sides[_across_ink(center, dy, dx, step)] = 0
            cv2.max(best, sides, dst=best)
        # Discount broad valleys (soft shading) more than narrow marks.
        contrast = cv2.subtract(best, center)
        if distance == radius:
            contrast = cv2.convertScaleAbs(contrast, alpha=0.65)
        cv2.max(score, contrast, dst=score)
    return score


def _color_score(rgb, gray, score, sigma, guard=True):
    # A colored pen can have the same luminance as the wash behind it.
    # Test both polarities of channel differences, never a one-sided step.
    radius = min(16, max(8, round(max(gray.shape) / 160)))
    green = cv2.extractChannel(rgb, 1)
    color = np.zeros_like(gray)
    for channel in (0, 2):
        checkpoint()
        opponent = cv2.addWeighted(cv2.extractChannel(rgb, channel), .5, green, -.5, 128)
        lo, hi = cv2.minMaxLoc(opponent)[:2]
        if hi - lo < 12:
            continue
        smooth = cv2.GaussianBlur(opponent, (5, 5), sigma)
        padded = cv2.copyMakeBorder(smooth, radius, radius, radius, radius,
                                    cv2.BORDER_REPLICATE)
        dark, light = cv2.max(opponent, smooth), cv2.min(opponent, smooth)
        for distance in (3, radius):
            for dy, dx in _AXES:
                step = round(distance * .7071) if dx and dy else distance
                a = _shift(padded, gray.shape, radius, dy * step, dx * step)
                b = _shift(padded, gray.shape, radius, -dy * step, -dx * step)
                contrast = cv2.max(cv2.subtract(cv2.min(a, b), dark),
                                   cv2.subtract(light, cv2.max(a, b)))
                if guard and step >= 2:
                    contrast[_across_ink(gray, dy, dx, step)] = 0
                cv2.max(color, contrast, dst=color)
    # Neutral paper between two colored strokes is also an opponent extremum.
    chroma = cv2.max(cv2.absdiff(cv2.extractChannel(rgb, 0), green),
                     cv2.absdiff(cv2.extractChannel(rgb, 2), green))
    color[chroma < 15] = 0
    cv2.max(score, color, dst=score)


def _wide_ink(gray, smooth, scan):
    # At a thick T or cross the nearest pair of paper pixels may be well
    # beyond the ordinary ridge radius. Require pigment at the center too.
    radius = min(96, max(32, round(max(gray.shape) / 24)))
    padded = cv2.copyMakeBorder(smooth, radius, radius, radius, radius,
                                cv2.BORDER_REPLICATE)
    best = np.zeros_like(gray)
    for distance in (radius // 2, radius):
        checkpoint()
        for dy, dx in _AXES:
            step = round(distance * .7071) if dx and dy else distance
            a = _shift(padded, gray.shape, radius, dy * step, dx * step)
            b = _shift(padded, gray.shape, radius, -dy * step, -dx * step)
            cv2.max(best, cv2.min(a, b), dst=best)
    center = cv2.max(gray, smooth)
    return (center < (165 if scan else 90)) & (cv2.subtract(best, center) >= 48)


def _repair(ink, support):
    # One pass, never chaining repairs. Require two aligned ink pixels
    # beyond each end and actual dark evidence at every missing pixel.
    padded = np.pad(ink, 3)
    evidence = np.pad(support, 3)
    result = ink.copy()
    for dy, dx in _AXES:
        checkpoint()
        def at(n, source=padded):
            return _shift(source, ink.shape, 3, n * dy, n * dx)

        left = at(-2) & at(-1)
        right = at(1) & at(2)
        result |= support & left & right
        result |= support & left & at(1, evidence) & at(2) & at(3)
        result |= support & right & at(-1, evidence) & at(-2) & at(-3)
    return result


def _silhouettes(gray, smooth, ink, high):
    """Recover edges of broad dark fills where a two-sided ridge cannot exist."""
    # Only trace strong, sustained steps. Exclude a neighborhood of strokes
    # already extracted so that a narrow pen mark doesn't get two outlines.
    edges = cv2.Canny(smooth, max(65, high * 2), max(140, high * 4), L2gradient=True)
    # Suppress bare mid-tone steps with no dark pigment or strong contrast.
    window = np.ones((7, 7), np.uint8)
    local_min = cv2.erode(gray, window)
    edges[(local_min > 105) & (cv2.dilate(gray, window) - local_min < 105)] = 0
    nearby = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8))
    edges[nearby != 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 6
    # An isolated step running straight across the canvas is not an outline.
    w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    keep &= np.maximum(w, h) >= 5  # ignore Canny rings around single-pixel grain
    keep &= ~(((w <= 2) & (h == gray.shape[0])) | ((h <= 2) & (w == gray.shape[1])))
    keep[0] = False
    boundary = cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8))
    # Canny may land on paper. Never paint the light side or a white slit.
    boundary[cv2.subtract(cv2.dilate(gray, window), gray) < 20] = 0
    # Preserve frame and T-junctions but leave interior fill to the design step.
    dark = ((gray < 58) & (smooth < 72)).astype(np.uint8)
    core = cv2.erode(dark, np.ones((11, 11), np.uint8))
    combined = ink | (boundary != 0) | (dark > core)
    del labels
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        combined.astype(np.uint8), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= 3
    keep[0] = False
    # Never discard a genuine one-pixel diagonal stroke from the ridge pass.
    return ink | keep[labels]


def extract(rgb, mode="balanced", detail=50, repair=True, *, guard=True, grain=False):
    """Return an HxW boolean ink mask (True = black) for uint8 RGB input.

    Higher detail retains fainter and smaller marks. Scan favors pencil lines.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise ValueError("expected a nonempty HxWx3 uint8 RGB image")
    if mode not in _MODES:
        raise ValueError(f"unknown mode: {mode}")
    if not 0 <= detail <= 100:
        raise ValueError("detail must be between 0 and 100")

    sigma, base, multiplier, area = _MODES[mode]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if grain and mode != "scan":
        from .denoise import paper_grain
        gray = paper_grain(gray)
    noise = _noise(gray)
    sensitivity = 2 ** ((50 - float(detail)) / 50)
    high = max(base * sensitivity, noise * multiplier, 5)
    low = max(0.48 * high, noise * 1.15, 3)
    if mode == "scan":
        # Multiple orientations and scales amplify random paper texture.
        # Demand a reliable seed but allow weaker pencil continuations.
        high = max(high, 2.65 * noise)
        low = max(low, 1.45 * noise)
    smooth = cv2.GaussianBlur(gray, (5, 5), sigma)
    guard = guard and mode != "scan"
    score = _ridge(gray, smooth, guard)
    if mode != "clean":
        _color_score(rgb, gray, score, sigma, guard)
    wide = _wide_ink(gray, smooth, mode == "scan")
    cv2.max(score, wide.astype(np.uint8) * 60, dst=score)
    del wide

    # Hysteresis: keep weak continuations only in components with a strong
    # seed. Label lookup avoids per-contour Python loops on grainy scans.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (score >= low).astype(np.uint8), connectivity=8)
    seeded = np.zeros(count, dtype=bool)
    seeded[labels[score >= high]] = True
    seeded[0] = False
    sizes = stats[:, cv2.CC_STAT_AREA]
    keep = seeded & (sizes >= max(3, area * sensitivity))
    if mode != "clean":
        # Keep short, high-confidence accents without accepting isolated dust.
        strong = np.zeros(count, dtype=bool)
        strong[labels[score >= max(55, high * 2)]] = True
        keep |= seeded & strong & (sizes >= 3)
    ink = keep[labels]
    del labels
    if mode != "scan":
        ink = _silhouettes(gray, smooth, ink, high)
    if repair:
        ink = _repair(ink, score >= max(2, low * 0.4, noise))
    return ink
