"""Common photo rendering on the source grid, after subject analysis."""
import cv2
import numpy as np

from .base import Draft
from ..continuity import Trace
from ..denoise import clean
from ..progress import checkpoint


def validate(guide, options):
    if guide is not None or options.mode == "scan":
        raise ValueError("附加线稿与扫描模式请使用插画转换。")
    if options.mode not in ("clean", "balanced", "fine") or not 0 <= options.detail <= 100:
        raise ValueError("请检查照片提线模式和细节保留数值。")
    if not 0 <= options.background <= 100 or (options.point is not None and
            (len(options.point) != 2 or not all(0 <= v <= 1 for v in options.point))):
        raise ValueError("请检查背景简化程度和主体中心坐标。")


def blur(a, sigma):
    """Estimate broad illumination at a bounded resolution."""
    h, w = a.shape
    if sigma <= 4:
        return cv2.GaussianBlur(a, (0, 0), max(.35, sigma))
    size = max(1, round(3*w/sigma)), max(1, round(3*h/sigma))
    small = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.), (w, h), interpolation=cv2.INTER_CUBIC)


def attention(shape, box, landmarks):
    """Soft weights follow actual landmark spacing and head roll."""
    x, y, fw, fh = box
    cx, cy = x+fw*.5, y+fh*.5
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    yy, xx = yy.astype(np.float32), xx.astype(np.float32)
    radial = ((xx-cx)/(.55*fw))**2 + ((yy-cy)/(.59*fh))**2
    focus = np.clip(1.52-radial, 0, 1)
    feature = np.zeros(shape, np.float32)
    if landmarks is not None:
        dx, dy = landmarks[1]-landmarks[0]
        span = max(1., float(np.hypot(dx, dy)))
        co, si = dx/span, dy/span
        for idx, (px, py) in enumerate(landmarks):
            ax, ay = (.17, .105) if idx < 2 else (.12, .115) if idx == 2 else (.17, .082)
            u = ((xx-px)*co + (yy-py)*si)/(ax*fw)
            v = ((yy-py)*co - (xx-px)*si)/(ay*fh)
            np.maximum(feature, np.exp(-.68*(u*u+v*v)), out=feature)
    return focus, feature


def outline(rgb, alpha, fw):
    """Follow long photographic edges where foreground confidence changes."""
    # Colour edges can separate two regions with the same luminance.
    sigma = max(.98, fw*.0062)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    response = cv2.Canny(blurred, 18/sigma, 46/sigma, L2gradient=True)
    radius = max(3, round(fw*.025))
    k = np.ones((2*radius+1,)*2, np.uint8)
    slope = cv2.dilate(alpha, k)-cv2.erode(alpha, k)
    response[(slope < .29) | ((slope < .67) & ((alpha < .13) | (alpha > .91)))] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(response, connectivity=8)
    keep = stats[:, 4] >= max(7, fw*.072)
    keep[0] = False
    path = keep[labels].view(np.uint8)
    if not path.any():
        return np.zeros_like(alpha)
    # Cap the width relative to the face, not the size of the full canvas.
    distance = cv2.distanceTransform(1-path, cv2.DIST_L2, 3)
    return np.clip(1-distance/max(3., fw*.011), 0, 1)


def _marks(edge, tone, shape, technique, options):
    h, w = shape
    # Strong dark creases and highlights stay fixed across the six studies.
    threshold = 26 * 2**((50-options.detail)/82)
    ink = np.zeros(shape, bool)
    cuts = np.zeros(shape, bool)
    if technique != "negative":
        score = np.minimum(-edge-threshold, -tone-14)
        ink = clean(cv2.resize(score, (w, h)) > 0, options.denoise)
    if technique != "positive":
        score = np.minimum(edge-threshold, tone+9)
        cuts = clean(cv2.resize(score, (w, h)) > 0, options.denoise) & ~ink
    if options.stroke:
        side = 2*abs(options.stroke)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        op = cv2.dilate if options.stroke > 0 else cv2.erode
        black = op(ink.view(np.uint8), kernel) != 0
        white = op(cuts.view(np.uint8), kernel) != 0
        # Preserve the original ownership of collisions, especially iris glints.
        ink, cuts = black & (~white | ink), white & (~black | cuts)
    return ink, cuts


def _masks(tone, local, ink, cuts, technique, options):
    h, w = ink.shape
    offset = {"positive": -6, "negative": 10, "hybrid": 0}[technique]
    levels = [("清透", -35, 0.), ("均衡", -22, 0.), ("浓墨", -10, 0.)]
    if options.preset == "studio":
        levels += [("精雕", -20, .78), ("强对比", -23, -.59), ("自定义", -22+options.bias, 0.)]
    else:
        offset += options.bias
    masks = {}
    for i, (name, threshold, extra) in enumerate(levels):
        checkpoint(49+2*i, "照片明暗分区 · " + name)
        if name == "自定义" and not options.bias:
            masks[name] = masks["均衡"].copy()
            continue
        field = tone + extra*local if extra else tone
        # Sample the continuous score on the source grid before thresholding.
        mask = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC) < threshold+offset
        mask = clean((mask | ink) & ~cuts, options.denoise, fill_only=True)
        masks[name] = (mask | ink) & ~cuts
    return masks


def render(rgb, options, fields, metadata):
    """Render continuous tone, detail, edges and zone priority into aligned layers."""
    tone, local, edge, zone, segmented = fields
    del fields
    technique = options.polarity
    if technique == "auto":
        fraction = (zone >= 128).mean()
        technique = "positive" if fraction < .045 else "negative" if fraction > .93 else "hybrid"
    h, w = rgb.shape[:2]
    checkpoint(45, "提取局部轮廓与高光")
    ink, cuts = _marks(edge, tone, (h, w), technique, options)
    del edge
    masks = _masks(tone, local, ink, cuts, technique, options)
    del tone, local
    trace = Trace(options.trace_limit if options.repair else 0)
    if trace.limit:
        checkpoint(62, "复核照片线条与高光")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if technique != "positive":
            extra = trace.apply(cuts, gray, light=True, allowed=~ink)
            cuts = trace.apply_cuts(cuts, extra & ~ink, masks)
        if technique != "negative":
            extra = trace.apply(ink, gray, allowed=~cuts)
            ink = trace.apply_ink(ink, extra & ~cuts, masks)
    mixed = technique == "hybrid"
    zones = cv2.resize(zone, (w, h), interpolation=cv2.INTER_NEAREST) if mixed else None
    return Draft(technique=technique, lines=cuts if technique == "negative" else ink,
                 masks=masks, cuts=cuts if mixed else None, zones=zones, uses_focus=True,
                 restored=trace.added, deferred=trace.deferred,
                 metadata=metadata if segmented is None else {**metadata, "segmented": segmented})
