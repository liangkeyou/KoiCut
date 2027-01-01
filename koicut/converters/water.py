"""Simplify bands of ripples and recover broad highlights in dark reflections."""
import cv2
import numpy as np

from .photo import blur


def _ripples(gray, sky, scale):
    """Require repeated changes in both directions across a horizontal band."""
    h = gray.shape[0]
    window = (max(15, round(58*scale) | 1), max(13, round(44*scale) | 1))
    # Clip the influence of any single edge. A shoreline or a gradient
    # on its own has little variation after subtracting the signed change.
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)
    np.clip(dy, -5., 5., out=dy)
    across = cv2.blur(np.abs(dy), window) - np.abs(cv2.blur(dy, window))
    along = cv2.blur(np.minimum(5., np.abs(dx)), window)
    rows = np.linspace(0., 1., h, dtype=np.float32)[:, None]
    confidence = np.clip((across-1.14*along-.12)/(.18+.41*along), 0., 1.)
    confidence *= np.clip((rows-.30)*3.5, 0., 1.)*(1.-sky)
    # A few isolated horizontal strokes in bark or rocks are insufficient.
    field = blur(confidence, max(5., 28*scale))
    return np.clip((field-.22)*2.5, 0., 1.)


def _mirror_axis(near):
    """Look for aligned detail on opposite sides of a possible waterline."""
    n = 144
    scene = cv2.resize(near, (n, n), interpolation=cv2.INTER_AREA)
    rows = np.arange(n//4, 4*n//5)
    offset = np.arange(5, 61)
    a = rows[:, None]-offset
    b = rows[:, None]+offset
    valid = (a >= 0) & (b < n)
    a, b = a.clip(min=0), b.clip(max=n-1)

    def symmetry(field):
        # Normalise each row independently. Reflected trees are often
        # much darker overall than the same trees on the bank.
        t = field-field.mean(axis=1, keepdims=True)
        t /= np.sqrt((t*t).sum(axis=1, keepdims=True)+n*16.)
        return ((t@t.T)[a, b]*valid).sum(axis=1)/valid.sum(axis=1)

    # A skyline silhouette may align by chance. Also require a distinct
    # peak in the fine structure, which rejects continuous vertical trunks.
    sharp = symmetry(scene-cv2.GaussianBlur(scene, (0, 0), 3.))
    i = sharp.argmax()
    second = sharp[np.abs(rows-rows[i]) > 7].max()
    if sharp[i] < max(.18, second+.085) or symmetry(scene)[i] < .32:
        return None
    return (rows[i]+.5)/n


def _reflection(near, sky, tone, scale, detail, simplify, axis):
    """Expose broad shapes in shadow using light measured below the bank."""
    h, w = near.shape
    first = round(h*axis)
    section = near[first:]
    step = max(2., 8.*scale)
    shape = max(1, round(w/step)), max(1, round(len(section)/step))
    cells = cv2.resize(section, shape, interpolation=cv2.INTER_AREA)
    # Locate the darker side of each reflection at a broad scale. Do not
    # transfer the skyline itself into the water or amplify fine grain.
    floor = cv2.erode(cv2.GaussianBlur(cells, (0, 0), 1.), np.ones((27, 27), np.uint8))
    floor = cv2.resize(cv2.GaussianBlur(floor, (0, 0), 3.), (w, len(section)))
    strip = cv2.blur(section, (max(7, round(38*scale) | 1), 3))
    light = strip-floor
    # Only brighten where the reflection and its source have compatible
    # structure. A near bank can lie well below the inferred horizon.
    source = cv2.resize(near[:first][::-1], (shape[0], max(1, round(first/step))),
                        interpolation=cv2.INTER_AREA)
    depth = min(len(cells), len(source))
    x, y = (a-cv2.GaussianBlur(a, (0, 0), 5.) for a in (cells[:depth], source[:depth]))
    xy, xx, yy = (cv2.GaussianBlur(a, (0, 0), 8.) for a in (x*y, x*x, y*y))
    # Local correlation alone may match a single tree. Verify that the
    # surrounding row also corresponds to the reflected bank.
    evidence = np.zeros_like(cells)
    evidence[:depth] = xy/np.sqrt((xx+8.)*(yy+8.))
    profile = xy.mean(axis=1)/np.sqrt((xx.mean(axis=1)+8.)*(yy.mean(axis=1)+8.))
    evidence[:depth] *= np.clip((profile[:, None]-.12)*4., 0., 1.)
    confidence = cv2.resize(np.clip((evidence-.10)*3.3, 0., 1.), (w, len(section)))
    level = np.clip(.68*np.percentile(np.vstack((source, cells)), 60), 34., 94.)
    dark = blur((section < level).astype(np.float32), max(8., 45.*scale))
    lift = np.clip((dark-.41)*2.5, 0., 1.)*(1.-sky[first:])
    # A clipped shadow gives no reliable estimate of reflected contrast.
    lift *= np.clip(.46+floor*.05, 0., 1.)
    lift *= np.clip((strip-blur(strip, max(5., 34.*scale))+2.)/5., 0., 1.)
    # Leave a margin for the sampling uncertainty of the mirrored axis.
    offset = np.arange(len(section), dtype=np.float32)[:, None]-h/144.
    lift *= confidence*np.clip(offset/(36.*scale), 0., 1.)
    threshold = 10.+.32*floor+6.*simplify[first:]-4.*detail
    target = 2.8*(light-threshold)-8.+.58*tone[first:]
    tone[first:] += lift*np.maximum(np.minimum(target, 8.)-tone[first:], 0.)


def refine(gray, near, sky, tone, local, edge, scale, detail, simplify):
    if min(gray.shape) < 40:
        return
    axis = _mirror_axis(near)
    if axis is not None:
        _reflection(near, sky, tone, scale, detail, simplify, axis)
    waves = _ripples(gray, sky, scale)
    if waves.max() < .2:
        return
    # Average mainly along the ripples. Strong steps and long colour
    # boundaries are handled separately in the landscape contour pass.
    span = max(7, round((11.+9.*(1.-detail))*scale) | 1)
    band = (span, max(3, round(4.*scale) | 1))
    amount = waves*np.clip(simplify*(2.-.65*detail), 0., 1.)
    for field in (tone, local, edge):
        field += amount*(cv2.blur(field, band)-field)

    # Still patches often show a diffuse reflection just below disturbed
    # water. Extend evidence downwards only through low-texture areas.
    h, w = gray.shape
    shape = max(1, w//12), max(1, h//12)
    small = cv2.resize(waves, shape, interpolation=cv2.INTER_AREA)
    reach = max(1, round(shape[1]*.31))
    side = max(1, round(shape[0]*.24) | 1)
    below = cv2.dilate(small, np.ones((reach, side), np.uint8), anchor=(side//2, reach-1))
    calm = cv2.resize(cv2.GaussianBlur(below, (0, 0), 1.5), (w, h))
    activity = blur(np.abs(gray-near), max(3., 23.*scale))
    calm *= np.clip((3.5-activity)/1.85, 0., 1.)
    # Only observed bright lobes may interrupt a dark mass. Use a soft
    # threshold on relief to avoid a hard edge around the water estimate.
    crest = cv2.blur(gray-near, (span, 3))
    crest *= np.clip((10.-activity)/6., 0., 1.)
    # Real reflected highlights have horizontal extent. Compare with both
    # neighbouring strips to exclude vertical slits and single bank edges.
    width = max(9, round(36*scale) | 1)
    height = max(7, round(24*scale))
    strip = cv2.blur(near, (width, 1))
    above = cv2.blur(strip, (1, height), anchor=(0, height-1))
    below = cv2.blur(strip, (1, height), anchor=(0, 0))
    relief = strip-np.maximum(above, below)
    threshold = 1.5+2.6*simplify-1.8*detail
    lift = np.maximum(waves*np.clip((crest-threshold)/4., 0., 1.),
                      calm*np.clip((2.5*relief-.7*threshold)/3.2, 0., 1.))
    tone += lift*np.maximum(9.-tone, 0.)
