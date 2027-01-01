"""Bright incisions on dark retained paper."""
import cv2
import numpy as np
from .progress import checkpoint

from .denoise import clean, smooth, paper_grain
from .lines import extract


def _screen_pitch(gray):
    """A repeated pixel grid alone isn't dithering: require alternating tones."""
    if min(gray.shape) < 128:
        return 0
    sample = gray[::5]
    energy = cv2.absdiff(sample[:, 1:], sample[:, :-1]).mean(axis=0)
    if np.percentile(energy, 99) < max(12, 5*np.median(energy)):
        return 0
    for pitch in range(2, 25):
        if np.corrcoef(energy[pitch:], energy[:-pitch])[0, 1] < .78:
            continue
        step = cv2.absdiff(sample[:, pitch:], sample[:, :-pitch]).mean()
        pair = cv2.absdiff(sample[:, 2*pitch:], sample[:, :-2*pitch]).mean()
        if pair < .85*step:
            return pitch
    return 0


def dark_scene(rgb, screened=False):
    thumb = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    rim = np.concatenate((gray[:8].ravel(), gray[-8:].ravel(),
                          gray[:, :8].ravel(), gray[:, -8:].ravel()))
    return bool(gray.mean() < 132 and (screened or (np.median(gray) < 119 and np.median(rim) < 165)))


def _descreen(gray):
    # Horizontal scan lines may stop at the subject. Check local directional
    # energy instead of assuming a single offset across the entire row.
    delta = cv2.subtract(gray, cv2.blur(gray, (1, 9)), dtype=cv2.CV_16S)
    stripe = cv2.blur(delta, (65, 1))
    if np.mean(np.abs(stripe[::4, ::4]) >= 2) < .18:
        return gray
    dense = cv2.blur(np.abs(stripe), (1, 51)) >= 2
    stripe[~dense] = 0
    return cv2.subtract(gray, np.clip(stripe, -12, 12), dtype=cv2.CV_8U)


def carve(rgb, mode, detail, bias, repair, guide, stroke, denoise, preset, pitch=0, trace=None):
    if pitch:
        # Average one full period using a centred triangular filter. All
        # calculations and the returned masks remain on the original grid.
        rgb = cv2.blur(cv2.blur(rgb, (2*pitch,)*2, anchor=(pitch-1,)*2), (2*pitch,)*2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(gray[::3, ::3], [2, 98])
    span = max(48, hi - lo)
    lut = np.clip((np.arange(256) - lo) * 255 / span, 0, 255).astype(np.uint8)
    if denoise >= 2:
        if denoise == 2 and guide is None and mode != "scan" and not pitch:
            gray = paper_grain(gray, negative=True)
        if span < 115:
            gray = _descreen(gray)
        if max(gray.shape) > 3000:
            gray = cv2.GaussianBlur(gray, (5, 5), max(gray.shape)/4800)
        gray = cv2.bilateralFilter(gray, 7, 10 if span > 115 else 16, 2)
    tone = cv2.LUT(gray, lut)
    if denoise == 3:
        tone = smooth(tone)
    if guide is None:
        src = cv2.cvtColor(255-tone, cv2.COLOR_GRAY2RGB)
        cuts = extract(src, mode, detail, repair, guard=False)
        del src
    else:
        cuts = extract(guide, "scan", detail, repair)
    # Both polarities matter: dark eyelashes and lips inside a bright face
    # must survive cutting the surrounding light area.
    size = max(9, round(min(gray.shape)/14) | 1)
    soft = cv2.GaussianBlur(tone, (5, 5), .85)
    base = cv2.blur(soft, (size, size))
    local = cv2.subtract(soft, base, dtype=cv2.CV_16S)
    near = max(5, round(min(gray.shape)/100) | 1)
    fine = cv2.subtract(tone, cv2.blur(tone, (near, near)), dtype=cv2.CV_16S)
    floor = (13 if mode == "clean" else 8) * 2**((50-detail)/70)
    shadow = (fine < -floor) & (local < -4)
    # Distinguish dark strokes from the lower side of a broad shadow boundary.
    radius = max(2, min(9, near//3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    valleys = cv2.morphologyEx(tone, cv2.MORPH_BLACKHAT, kernel)
    shadow |= (valleys > floor*1.5) & (fine < -floor*.5)
    light_side = (tone > 140) & (valleys < floor)
    shadow &= ~light_side
    # Small, saturated colour accents (e.g. an iris on a bright face)
    # can have almost the same grayscale value as the neighbouring pigment.
    if mode != "clean" and guide is None:
        sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
        sat = cv2.GaussianBlur(sat, (5, 5), 1)
        peak = cv2.subtract(sat, cv2.blur(sat, (near, near)))
        shadow |= (peak > 26) & (base > 145) & (fine < 0)
        del peak, sat
    if guide is None:
        cuts &= ~shadow
    cuts = clean(cuts, denoise)
    traced = cuts
    if trace is not None and trace.limit:
        traced = (trace.apply(cuts, rgb, light=True, allowed=~shadow) if guide is None
                  else trace.apply(cuts, guide))
    if stroke:
        side = 2*abs(stroke)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        op = cv2.dilate if stroke > 0 else cv2.erode
        if trace is not None and trace.limit:
            traced = op(traced.astype(np.uint8), kernel).astype(bool)
        cuts = op(cuts.astype(np.uint8), kernel).astype(bool)
    # Compress broad illumination while maintaining true highlights.
    value = cv2.addWeighted(soft, .6, local, .9, 51, dtype=cv2.CV_16S)
    # A step in face lighting should not become a heavy black stripe.
    local[light_side] = np.maximum(local[light_side], -5)
    value[light_side] = np.maximum(value[light_side], soft[light_side])
    del gray, tone, soft, base, fine, light_side, valleys
    levels = [("清透", 125, 1.1), ("均衡", 156, 1.3), ("浓墨", 192, 1.3)]
    if preset == "studio":
        levels.extend([("精雕", 179, 2.4), ("强对比", 145, .45),
                       ("自定义", 156+bias, 1.3)])
    variants = {}
    for k, (name, cutoff, gain) in enumerate(levels):
        checkpoint(53+2*k, "高光与阴刻 · "+name)
        score = cv2.addWeighted(value, 1, local, gain, 0, dtype=cv2.CV_16S)
        white = ((score > cutoff + (bias if preset == "classic" else 0)) & ~shadow) | cuts
        variants[name] = ~(clean(white, denoise, fill_only=True) | cuts)
    if trace is not None and trace.limit:
        cuts = trace.apply_cuts(cuts, traced, variants)
    return cuts, variants
