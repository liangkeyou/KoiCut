"""Portrait tone separation and local contrast on the source grid.

The networks supply attention weights only. Every mark comes from the
photograph, without synthesizing or repositioning facial features.
"""
import cv2
import numpy as np

from . import contours, expression, face, lighting, photo, separation, subject
from .base import Draft, Options
from ..progress import checkpoint


def _region(rgb, point):
    h, w = rgb.shape[:2]
    found = face.locate(rgb, point)
    if found is not None:
        return found.box, found.landmarks, "auto" if point is None else "picked", found.others
    cx, cy = point if point is not None else (.5, .41)
    fw = max(1., min(w*.54, h*.46))
    return (cx*w-fw/2, cy*h-.63*fw, fw, 1.26*fw), None, "manual" if point else "fallback", ()


def _study(rgb, box, points, options, others=()):
    """Analyse continuous tone maps before sampling any binary marks."""
    h, w = rgb.shape[:2]
    # Tie filter sizes to the face, keep temporary float maps bounded.
    ratio = min(1., 1850/max(h, w), 660/box[2])
    if ratio < 1:
        rgb = cv2.resize(rgb, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                         interpolation=cv2.INTER_AREA)
        box = tuple(v*ratio for v in box)
        if points is not None:
            points = points*ratio
    x, y, fw, fh = box
    raw = gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    focus, features = photo.attention(gray.shape, box, points)
    centre = (x+fw*.5, y+fh*.5)
    checkpoint(32, "分离人像与背景")
    alpha = subject.foreground(rgb, gray.astype(np.float32), centre) if options.background else None
    segmented = alpha is not None
    strength = options.background/100
    if alpha is None:
        alpha = np.ones(gray.shape, np.float32)
    elif others:
        alpha = separation.refine(rgb, alpha, box, points, strength, others, ratio)
    priority = np.maximum(focus, alpha*.52)
    texture = 1 - strength*(1-priority)
    level = options.denoise
    smooth = {"fine": .72, "balanced": 1., "clean": 1.48}[options.mode]
    sigma = max(.36, fw/420) * smooth * (.65, .82, 1., 1.35)[level]
    if level:
        gray = cv2.bilateralFilter(gray, 7, (0, 7, 14, 24)[level], 2.5)
    gray = photo.blur(gray.astype(np.float32), sigma)
    checkpoint(40, "根据面部曝光分离五官与明暗")
    ref = gray[focus > .70]
    if ref.size < 12:
        ref = gray.ravel()
    lo, mid, hi = np.percentile(ref, [6, 54, 94])
    gain = float(np.clip(130/max(1., hi-lo), .72, 2.1))
    # Suppress fabric grain away from the head without flattening hair.
    rows = np.arange(gray.shape[0], dtype=np.float32)[:, None]
    clothing = np.clip((rows-y-fh*.9)/(.42*fh), 0, 1)
    gray += (photo.blur(gray, max(1.4, fw*.007))-gray)*clothing*min(1., strength*level*.75)
    fine = gray-photo.blur(gray, max(1.1, fw*.009))
    medium = gray-photo.blur(gray, max(2.3, fw*.035))
    base = photo.blur(gray, max(4., fw*.106))
    detail = (options.detail+30)/80 * (.80 if options.mode == "clean" else
                                      1.18 if options.mode == "fine" else 1.)
    local = (1.22*fine + .72*medium)*texture*gain
    local *= (1 + .45*features) * detail * (1-clothing*strength*.82)
    shade = (base-float(mid))*gain*(.70-.29*focus)
    # Discount broad eye socket shadows so eyelids and catchlights separate.
    tone = (np.clip(shade, -79, 71)*(1-.68*features)
            + (gray-base)*gain*(1-.38*features) + local + fine*features*gain*.94)
    # Light reflected by an eye can be darker than the surrounding skin.
    # Compare the source locally in shaded features so this signal survives.
    dark = np.clip((float(mid)-(gray-medium))*gain/62, 0, 1)
    weight = np.minimum(1., 1.32*features)*dark
    relative = (1.6*medium + 2.1*fine)*gain*detail - 7
    tone += weight*(relative-tone)
    local += weight*((fine+medium)*gain-local)
    edge = (fine*1.75 + medium*.42)*gain*(.72+.41*features+.13*focus)*texture
    lighting.balance(gray, base, medium, fine, mid, gain, box, points, focus, features,
                     tone, options.denoise)
    expression.refine(raw, gray, box, points, tone, local, edge)
    fade = np.clip((.85-alpha)*2, 0, 1)*min(1., 1.66*strength)
    tone = tone*(1-fade) + 72*fade
    local *= 1-fade
    edge *= (1-fade)*(1-clothing*strength*.69)
    if segmented:
        rim = photo.outline(rgb, alpha, fw)
        tone = np.minimum(tone, 96-191*rim)
        edge = np.minimum(edge, 65-155*rim)
        local *= 1-rim
        if points is not None:
            contours.refine(rgb, alpha, box, points, tone, edge)
    zone = np.rint(priority*127).astype(np.uint8)
    zone[shade*(1-fade) + 72*fade < -20] |= 128
    return tone, local, edge, zone, segmented


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    checkpoint(25, "在本机定位人脸与五官")
    box, points, focus, others = _region(rgb, options.point)
    info = {"focus": focus}
    return photo.render(rgb, options, _study(rgb, box, points, options, others), info)
