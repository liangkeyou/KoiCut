"""Local paper polarity and foreground-weighted detail on the source grid."""
import cv2
import numpy as np

from .denoise import clean
from .intaglio import _descreen
from .lines import extract, _repair
from .progress import checkpoint


def attention(rgb, point):
    """Estimate detail priority, not a semantic segmentation."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (240, 240), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    y, x = np.mgrid[:240, :240].astype(np.float32) / 239
    if point is not None:
        px, py = point
        distance = ((x-px)/.22)**2 + ((y-py)/.26)**2
        priority = np.exp(-distance*.75)
    else:
        # A colour frequent along the frame is less likely to be a subject.
        codes = (lab[..., 0]//32*256 + lab[..., 1]//16*16 + lab[..., 2]//16).astype(int)
        rim = (x < .07) | (x > .93) | (y < .07) | (y > .93)
        counts = np.bincount(codes[rim], minlength=2048)
        rare = 1 / (1 + counts[codes]/80)
        centre = np.exp(-4*((x-.5)**2 + (y-.45)**2))
        contrast = np.linalg.norm(lab-cv2.blur(lab, (35, 35)), axis=2)
        priority = .66*centre + .32*rare + .25*np.minimum(contrast/48, 1) - .22
    priority = cv2.GaussianBlur(priority.astype(np.float32), (0, 0), 7)
    priority = np.clip(priority*1.35, 0, 1)
    return cv2.resize((priority*127).astype(np.uint8), (w, h))


def zone_preview(rgb, zones):
    """Orange = dark lines; blue = white incisions; vivid = higher priority."""
    colors = np.array([[229, 127, 41], [31, 148, 212]], np.uint8)
    palette = np.repeat(colors, 128, axis=0)
    palette = (palette * (.38 + .62*(np.arange(256)%128)/127)[:, None]).astype(np.uint8)
    return cv2.addWeighted(rgb, .38, palette[zones], .62, 0)


def _ink(response, limit, denoise, repair):
    strong = response > limit
    weak = response > (limit//2)
    support = cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8))
    selected = weak & (support != 0)
    if repair:
        selected = _repair(selected, response > limit//3)
    return clean(selected, denoise)


def _coherence(gray, scale):
    """Directional structure tensor: protect long contours, not stipple."""
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)
    size = max(7, round(19*scale) | 1)
    xx = cv2.blur(x*x, (size, size))
    xy = cv2.blur(x*y, (size, size))
    yy = cv2.blur(y*y, (size, size))
    return cv2.magnitude(xx-yy, 2*xy)/(xx+yy+12)


def mix(rgb, mode, detail, bias, repair, guide, stroke, denoise, preset, pitch, background, point, trace):
    focus = attention(rgb, point)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if pitch:
        gray = cv2.blur(cv2.blur(gray, (2*pitch,)*2, anchor=(pitch-1,)*2), (2*pitch,)*2)
    original = gray
    lo, hi = np.percentile(gray[::3, ::3], [2, 98])
    if denoise >= 2 and hi-lo < 115:
        gray = _descreen(gray)
    # Stretch genuinely dark exposures, preserving flat white/black canvases.
    if hi-lo >= 32:
        low = min(lo, 42)
        lut = np.clip((np.arange(256)-low)*255/max(72, hi-low), 0, 255)
        gray = cv2.LUT(gray, lut.astype(np.uint8))
    h, w = gray.shape
    scale = max(.5, min(3, min(h, w)/1200))
    if denoise:
        gray = cv2.bilateralFilter(gray, 7, 6+denoise*6, 2)
        if denoise >= 2:
            gray = cv2.GaussianBlur(gray, (0, 0), scale*(.52 if denoise == 2 else .95))
    # A continuous blur weight avoids hard seams around the priority region.
    strength = np.rint((127-np.arange(128))*background/50).clip(0, 127).astype(np.uint8)[focus]
    relief = None
    if preset == "studio":
        # Preserve pre-simplification microcontrast for the detail variant.
        # Ignore weak variations instead of magnifying grain in flat shadows.
        near = max(5, round(17*scale) | 1)
        residual = cv2.subtract(gray, cv2.blur(gray, (near, near)), dtype=cv2.CV_16S)
        gate = (strength//14 + 2 + denoise).astype(np.int16)
        relief = np.maximum(residual-gate, 0) + np.minimum(residual+gate, 0)
        del residual, gate
    if background:
        # Estimate direction at bounded resolution, but filter the original.
        ratio = min(1, 1800/max(h, w))
        thumb = cv2.resize(gray, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                           interpolation=cv2.INTER_AREA)
        coherence = _coherence(thumb, scale*ratio)
        # Protect even faint continuous boundaries but not repetitive texture.
        protect = (np.sqrt(np.clip(coherence, 0, 1))*108).astype(np.uint8)
        strength = cv2.multiply(strength, 127-cv2.resize(protect, (w, h)), scale=1/127)
        coarse = cv2.GaussianBlur(gray, (0, 0), 3.5*scale)
        diff = cv2.subtract(coarse, gray, dtype=cv2.CV_16S)
        gray = cv2.add(gray, cv2.multiply(diff, strength, scale=1/127, dtype=cv2.CV_16S),
                       dtype=cv2.CV_8U)
        del coarse, diff
    checkpoint(40, "分析主体与阴阳分区")
    span = max(9, round(min(h, w)/20) | 1)
    base = cv2.blur(gray, (span, span))
    regional = cv2.addWeighted(base, .65, cv2.blur(gray, (span*3, span*3)), .35, 0)
    dark = regional < 125
    zones = focus | (dark.astype(np.uint8) << 7)
    if guide is None:
        radius = max(2, round(5*scale))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        threshold = {"clean": 27, "balanced": 15, "fine": 10, "scan": 8}[mode]
        limit = np.clip((threshold + np.arange(128)*.32)*2**((50-detail)/65),
                        5, 200).astype(np.uint8)[strength]
        ink = _ink(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel), limit, denoise, repair)
        cuts = _ink(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel), limit, denoise, repair)
        # Local lighting changes gradually. Keep a strong ridge across the
        # regional boundary rather than clipping both strokes at the same seam.
        close = cv2.blur(gray, (2*radius+3,)*2)
        edge_ink = ink & dark & (regional >= 90) & (cv2.subtract(close, gray) >= 12)
        edge_cut = cuts & ~dark & (regional < 160) & (cv2.subtract(gray, close) >= 12)
        ink &= ~dark & (gray < regional)
        cuts &= dark & (gray > regional)
        traced_ink = trace.apply(ink, original, allowed=(regional >= 90) & ~cuts & ~edge_cut,
                                 seam=edge_ink & ~cuts)
        traced_cuts = trace.apply(cuts, original, light=True, allowed=(regional < 160) & ~traced_ink,
                                  seam=edge_cut & ~traced_ink)
    else:
        marks = clean(extract(guide, "scan", detail, repair), denoise)
        ink, cuts = marks & ~dark, marks & dark
        traced = trace.apply(marks, guide)
        traced_ink, traced_cuts = traced & ~dark, traced & dark
    if stroke:
        op = cv2.dilate if stroke > 0 else cv2.erode
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*abs(stroke)+1,)*2)
        def adjust(black, white):
            a = op(black.astype(np.uint8), kernel).astype(bool)
            b = op(white.astype(np.uint8), kernel).astype(bool)
            return a & (~b | ~dark), b & (~a | dark)
        ink, cuts = adjust(ink, cuts)
        if trace.limit:
            traced_ink, traced_cuts = adjust(traced_ink, traced_cuts)
    # Shift the threshold along with illumination, never invert the whole
    # image. Dark-field and light-field strokes have explicit precedence.
    contrast = cv2.subtract(gray, regional, dtype=cv2.CV_16S)
    contrast = cv2.multiply(contrast, 127-strength, scale=1/127, dtype=cv2.CV_16S)
    levels = [("清透", 103, 1.25), ("均衡", 126, 1.25), ("浓墨", 151, 1.25)]
    if preset == "studio":
        levels += [("精雕", 129, 2.6), ("强对比", 122, .15), ("自定义", 126+bias, 1.25)]
    variants = {}
    for k, (name, cutoff, gain) in enumerate(levels):
        checkpoint(53+2*k, "混刻分区 · "+name)
        score = cv2.addWeighted(gray, 1, contrast, gain, 0, dtype=cv2.CV_16S)
        if name == "精雕":
            score = cv2.addWeighted(score, 1, relief, 4, 0)
        mask = score < cutoff + (bias if preset == "classic" else 0)
        mask = clean((mask | ink) & ~cuts, denoise, fill_only=True)
        variants[name] = (mask | ink) & ~cuts
    if trace.limit:
        # Freeze untraced fills first. Denoising after the trace could
        # otherwise remove small pieces even when a cut was rejected.
        cuts = trace.apply_cuts(cuts, traced_cuts & ~ink, variants)
        ink |= traced_ink & ~cuts
        for mask in variants.values():
            mask |= ink
    return ink, cuts, zones, variants
