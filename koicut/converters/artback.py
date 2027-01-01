"""Background measurements for drawings, before the shared ink extraction."""
import cv2
import numpy as np

from . import habitat, ornament, scene, water
from ..progress import checkpoint


def _scale(shape):
    return min(1.6, max(.5, min(shape)/1100))


def analyze(rgb):
    """Soft evidence for built detail, fine texture and open space."""
    shape = rgb.shape[:2]
    if min(shape) < 24:
        return tuple(np.zeros(shape, np.float32) for _ in range(3))

    built, sky = habitat.analyze(rgb)
    checkpoint()
    scale = _scale(shape)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # The photo detector requires long straight edges. Short bars, engraved
    # curves and tiles also have locally aligned strokes. Require evidence
    # across the neighbourhood so a single outline is not a facade.
    window = (max(15, round(35*scale) | 1),)*2
    fine = gray-cv2.GaussianBlur(gray, (0, 0), max(.8, 1.35*scale))
    density = cv2.blur(np.minimum(np.abs(fine), 9.), window)
    repeated = np.clip((density-.9)/2.3, 0., 1.)
    aligned = cv2.blur(scene.directionality(gray, scale), window)
    structure = repeated*np.clip((aligned-.42)/.46, 0., 1.)
    # Repeated horizontal sweeps without other framing are likely water.
    ripples = water._ripples(gray, sky, scale)
    checkpoint()
    # The photographic line detector can miss light pencil grids. Require
    # a run of one polarity so alternating speckle cannot vote as a line.
    radius = max(5, round(7*scale))
    dark = ornament._runs(np.uint8(fine <= -6.), radius)
    light = ornament._runs(np.uint8(fine >= 6.), radius)
    strokes = (dark | light).astype(np.float32)
    span = max(53, round(90*scale) | 1)
    density = cv2.blur(strokes, (span, span))
    ruled = np.clip((density-.022)/.042, 0., 1.)
    np.maximum(built, np.maximum(structure, ruled)*(1.-ripples), out=built)
    texture = repeated*np.maximum(1.-aligned, ripples)*(1.-.78*built)
    sky *= (1.-repeated)*(1.-built)
    return built, np.clip(texture, 0., 1.), np.clip(sky, 0., 1.)


def _engraving(gray, built, texture, sky, scale, detail):
    # The line opening from architectural tracery finds sustained peaks or
    # valleys. Do not sharpen both sides of a one-sided wash boundary.
    width = max(7, round(10*scale) | 1)
    box = np.ones((width, width), np.uint8)
    plane = cv2.blur(gray, (2*width+1,)*2)
    range_map = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, box)
    residual = cv2.subtract(gray, plane, dtype=cv2.CV_16S)
    radius = max(4, round(6*scale))
    result = np.zeros_like(built)
    for operation, sign in ((cv2.MORPH_BLACKHAT, -1), (cv2.MORPH_TOPHAT, 1)):
        checkpoint()
        relief = cv2.morphologyEx(gray, operation, box)
        side = (plane > 115) if sign < 0 else (plane < 138)
        relief[~side | (residual*sign < 5) | (range_map > 96)] = 0
        runs = ornament._runs(relief, radius)
        # Work only on the pigment side of a thin mark. Intervals of
        # unmarked paper between adjacent lines keep their original shade.
        core = runs >= 9
        if not core.any():
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(core.view(np.uint8))
        keep = np.maximum(stats[:, 2], stats[:, 3]) >= 7*radius
        keep[0] = False
        y, x = np.nonzero(keep[labels])
        if not y.size:
            continue
        strength = relief[y, x].astype(np.float32)
        # Lift weak ridges to the ink detector's useful range. Already
        # distinct strokes need no heavier outline or added light halo.
        gain = np.minimum(strength*2., np.clip(50.-strength, 0., 28.))
        gain *= np.clip((built[y, x]-.13)/.72, 0., 1.)*(1.-.85*texture[y, x])*(1.-sky[y, x])
        # A narrow transition beside a fully established contour can be
        # paper, ink bleed or antialiasing, not a new decorative line.
        gain *= np.clip((85.-range_map[y, x])/36., 0., 1.)
        result[y, x] += sign*gain*detail
    return result


def detail_delta(rgb, built, texture, sky, options):
    """Signed tonal adjustment at the analysis scale. Leave flat ink intact."""
    if min(rgb.shape[:2]) < 24:
        return np.zeros_like(built)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = _scale(gray.shape)
    detail = (.46+.98*options.detail/100)*{"clean": .7, "fine": 1.1}.get(options.mode, 1.)
    result = _engraving(gray, built, texture, sky, scale, detail)
    if options.background and options.denoise:
        checkpoint()
        # Median residual is zero on flat washes and simple colour steps.
        # Damp diffuse short marks, keeping long ridges and hard ink edges.
        width = 5 if scale > .85 else 3
        residual = cv2.subtract(cv2.medianBlur(gray, width), gray, dtype=cv2.CV_32F)
        protect = np.clip((62.-np.abs(residual))/28., 0., 1.)
        density = cv2.blur((np.abs(residual) >= 6.).astype(np.float32), (11, 11))
        span = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
        protect *= np.clip((117.-span)/38., 0., 1.)
        protect *= np.clip((density-.12)/.32, 0., 1.)
        # A median at a crossing can fill the paper in all four corners.
        # Keep its whole sampling footprint off the recovered strokes.
        guard = cv2.dilate((result != 0.).view(np.uint8), np.ones((width, width), np.uint8))
        weight = np.maximum(texture, sky*.46)*protect*(guard == 0)
        amount = (0., .5, 1., 1.25)[options.denoise]*(1.35-.8*options.detail/100)
        result += np.clip(residual, -32., 32.)*weight*min(.92, amount*options.background/80.)
    return np.clip(result, -28., 28., out=result)
