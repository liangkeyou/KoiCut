"""Natural scenery: preserve landforms and long edges while simplifying texture."""
import cv2
import numpy as np

from . import atmosphere, fragments, photo, water, woodland
from .base import Draft, Options
from .scene import (directionality as _direction, focus_at as _focus,
                    grid as _grid, open_sky as _open_sky)
from ..progress import checkpoint


def _ridges(rgb, base, scale, detail, simplify, sky):
    """Follow continuous boundaries, including changes of colour at equal gray."""
    blur = max(1.34, 2.12*scale)
    image = cv2.GaussianBlur(rgb, (0, 0), blur)
    strokes = cv2.Canny(image, 19/blur, 48/blur, L2gradient=True)
    # At small sizes, grain can connect across an entire patch. Check
    # whether the colour gradient survives a second, broader smoothing.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grain = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S))
    window = round(10*blur) | 1
    noise = cv2.blur(grain, (window, window)).astype(np.float32)
    coarse = cv2.GaussianBlur(image, (0, 0), 1.75*blur)
    support = np.zeros_like(base)
    for channel in range(3):
        dx = cv2.Sobel(coarse[:, :, channel], cv2.CV_32F, 1, 0, scale=.125)
        dy = cv2.Sobel(coarse[:, :, channel], cv2.CV_32F, 0, 1, scale=.125)
        np.maximum(support, cv2.magnitude(dx, dy), out=support)
    weak = support*blur < (noise-16.)*.048
    strokes[weak] = 0
    del image, coarse, gray, dx, dy, noise, support, weak, grain
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    if count == 1:
        return np.zeros_like(base)
    # A mass of short twig, foam or gravel edges should not survive merely
    # because the image has a high pixel count. Keep paths with actual reach.
    length = np.maximum(stats[:, 2], stats[:, 3])
    minimum = max(8., scale*(55-36*detail))
    # Small disconnected cloud edges tend to read as scratches. Require
    # more reach against the sky than against rough ground.
    in_sky = np.bincount(labels.ravel(), weights=sky.ravel(), minlength=count)
    keep = length >= minimum*(1.+1.65*(in_sky > .25*stats[:, 4]))
    keep[0] = False
    if not keep.any():
        return np.zeros_like(base)
    # Give each connected contour one polarity, using local surroundings.
    # This avoids broken dashes when a ridge alternates between light and dark.
    mid = photo.blur(base, max(2., 5*scale))
    sums = np.bincount(labels.ravel(), weights=mid.ravel(), minlength=count)
    bright = sums > -28*stats[:, 4]
    result = np.zeros_like(base)
    for select, sign in ((keep & bright, -1.), (keep & ~bright, 1.)):
        if not select.any():
            continue
        path = select[labels]
        far = cv2.distanceTransform((~path).view(np.uint8), cv2.DIST_L2, 3)
        strength = np.clip(1-far/max(1.55, 2.9*scale), 0., 1.)
        result += sign*strength
    return result*(1-.20*simplify)


def _study(rgb, options):
    checkpoint(26, "分析全景明暗和纹理尺度")
    h, w = rgb.shape[:2]
    focus = _focus((h, w), options.point)
    simplify = (options.background/100)*(1.-focus)
    detail = options.detail/100
    size = min(h, w)
    scale = max(.48, size/1380)*{"clean": 1.42, "balanced": 1., "fine": .74}[options.mode]
    sigma = max(.46, scale*(.74, .94, 1.14, 1.42)[options.denoise])
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if options.denoise:
        raw = cv2.bilateralFilter(raw, 7, (0, 13, 23, 34)[options.denoise], 3)
    gray = photo.blur(raw.astype(np.float32), sigma)
    lo, middle, hi = np.percentile(gray, [4, 42, 96])
    # Limit gain in mist and the influence of a single large area of sky.
    gain = float(np.clip(166/max(1., hi-lo), .74, 2.15))
    anchor = float(.55*middle+.45*(lo+.43*(hi-lo)))
    anchor = float(np.clip(anchor, 32., 205.))
    checkpoint(31, "归并林地、碎石和波纹，保护连续轮廓")
    direction = _direction(gray, scale)
    near = photo.blur(gray, max(1.7, scale*5.3))
    wide = photo.blur(near, max(4., scale*21))
    sky = _open_sky(gray, near, scale)
    # Smooth high-frequency variations more strongly on isotropic patches.
    # Mid-scale relief still distinguishes successive ranges and river banks.
    weight = np.clip(.41+.59*detail-.98*simplify+.58*focus+.70*direction, .055, 1.)
    fine = (gray-near)*weight
    relief = (near-wide)*(.85-.54*simplify+.28*direction)
    local = (fine*1.25 + relief*.75)*gain*(.38+.92*detail+.5*focus)
    # Smooth nearly uniform patches have no reliable mid-tone split.
    quiet = max(0., 1.-float(hi-lo)/30.)*18.
    tone = ((wide-anchor)*.76+relief+fine)*gain+local-20.+quiet
    # Preserve wisps of tree cover and rock relief near mist.
    air = sky*np.clip((near-45.)/46., 0., 1.)
    air *= np.clip(1.42-np.abs(near-wide)/17., 0., 1.)
    tone += air*np.maximum(26.-tone, 0.)
    edge = (fine*1.36+relief*.73)*gain*(.8+.42*detail+.6*focus)
    # Keep polarity independent of a local detail selection.
    base = (near-anchor)*gain-20.
    del raw, fine, relief, air, weight
    checkpoint(33, "分离树冠、细枝和林间亮隙")
    woodland.refine(gray, near, wide, sky, direction, tone, scale, detail, simplify, focus)
    woodland.clearing(rgb, tone, local)
    checkpoint(35, "复核淡云和雾中山脊")
    atmosphere.refine(near, wide, sky, tone, edge, scale, detail, simplify, focus)
    checkpoint(37, "梳理水纹和倒影")
    water.refine(gray, near, sky, tone, local, edge, scale, detail, simplify)
    del gray, near, wide
    checkpoint(39, "复核山脊、树干和水岸的长边界")
    rim = _ridges(rgb, base, scale, detail, simplify, sky)
    # Reinforce edges only near the path. Regions between contours retain
    # independent tone and remain adjustable across the six drafts.
    ink = np.clip(-rim*1.55, 0., 1.)
    cut = np.clip(rim*1.55, 0., 1.)
    tone += ink*np.minimum(-90.-tone, 0.) + cut*np.maximum(56.-tone, 0.)
    edge += ink*np.minimum(-80.-edge, 0.) + cut*np.maximum(80.-edge, 0.)
    priority = np.maximum(focus, np.maximum(direction*.82, np.abs(rim)))
    zones = np.rint(priority*127).astype(np.uint8)
    zones[tone < -22] |= 128
    return tone, local, edge, zones, None


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    grid = _grid(rgb)
    draft = photo.render(rgb, options, _study(grid, options),
                         {"focus": "local" if options.point is not None else "landscape"})
    fragments.simplify(rgb, draft, options)
    return draft
