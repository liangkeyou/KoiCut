"""Architectural studies: facade planes, openings, eaves and perspective edges."""
import cv2
import numpy as np

from . import bridges, diagonal, fragments, lattice, neon, night, ornament, photo, reinforce, scene, segments
from .base import Draft, Options
from ..progress import checkpoint


def _contours(rgb, scale, detail):
    """Follow curved silhouettes and arches, including equal-luminance colours."""
    sigma = max(1.05, 1.8*scale)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    thin = cv2.Canny(blurred, 24/sigma, 62/sigma, L2gradient=True)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    _, _, w, h, area = stats.T
    span = np.maximum(w, h)
    # Reject tangled paths in foliage. Do not impose an axis or a vanishing
    # point on ornate rooflines.
    minimum = max(10., (62.-40.*detail)*scale)
    keep = (span >= minimum) & (area <= 5*span)
    keep[0] = False
    if not keep.any():
        return np.zeros(thin.shape, np.float32)
    distance = cv2.distanceTransform((~keep[labels]).view(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.-distance/max(1.65, 2.75*scale), 0., 1.)


def _planes(gray, scale, lines, sky, direction, detail, simplify, focus):
    """Compress broad illumination while retaining the contrast of window bays."""
    lo, mid, hi = np.percentile(gray, (4, 43, 96))
    gain = float(np.clip(161./max(1., hi-lo), .69, 2.1))
    anchor = float(np.clip(.48*mid+.52*(lo+.43*(hi-lo)), 32., 205.))
    near = photo.blur(gray, max(1.9, 6.5*scale))
    wide = photo.blur(near, max(5., 32.*scale))
    # Structured bars, panes and railings have aligned gradients over
    # several pixels. Reduce the influence of isotropic wall texture.
    side = max(9, round(27*scale) | 1)
    coherence = cv2.blur(direction, (side, side))
    regular = np.maximum(np.minimum(direction, 1.5*coherence), lines)
    weight = np.clip(.38+.46*detail+.86*regular-1.06*simplify+.56*focus, .055, 1.)
    clutter = np.clip((.64-coherence)*3.2, 0., 1.)*(1.-lines)*simplify
    weight *= 1.-.93*clutter
    fine = (gray-near)*weight
    relief = (near-wide)*(.95-.51*simplify+.27*regular)*(1.-.65*clutter)
    local = gain*(1.18*fine+.79*relief)*(.49+.84*detail+.44*focus)
    tone = .64*(wide-anchor)*gain+gain*(fine+relief)+local-16.
    tone += 18.*max(0., 1.-float(hi-lo)/30.)
    edge = gain*(1.31*fine+.77*relief)*(.8+.44*detail+.5*focus)
    # Collapse small contrasting flecks in crowded texture before adding
    # measured contours. Keep the aligned edges of narrow window frames.
    amount = np.clip((.86-coherence)*2., 0., 1.)*(1.-regular*.69)
    amount *= np.minimum(1., simplify*(2.16-.93*detail))
    for field in (tone, edge, local):
        field += amount*(photo.blur(field, max(1.2, 3.4*scale))-field)
    air = sky*np.clip((near-48.)/56., 0., 1.)*np.clip(1.42-np.abs(near-wide)/19., 0., 1.)
    tone += air*np.maximum(22.-tone, 0.)
    return tone, local, edge, .36*near+.64*wide-anchor


def _study(rgb, options):
    h, w = rgb.shape[:2]
    scale = max(.48, min(h, w)/1380)*{"clean": 1.42, "balanced": 1., "fine": .74}[options.mode]
    detail = options.detail/100
    focus = scene.focus_at((h, w), options.point)
    simplify = options.background/100*(1.-focus)
    checkpoint(26, "分析建筑立面与透视线")
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if options.denoise:
        raw = cv2.bilateralFilter(raw, 7, (0, 13, 24, 36)[options.denoise], 3)
    sigma = max(.46, scale*(.65, .86, 1., 1.26)[options.denoise])
    gray = photo.blur(raw.astype(np.float32), sigma)
    straight = segments.strength(gray, scale, detail)
    checkpoint(31, "分离墙面、门窗与栏杆")
    direction = scene.directionality(gray, scale)
    strength = night.exposure(rgb, gray)
    if strength >= 1.:
        checkpoint(34, "辨认楼群、霓虹与倒影")
        checkpoint(39, "复核夜景结构与光源")
        tone, local, edge, zones, _ = night.study(
            rgb, gray, scale, straight, direction, detail, simplify, focus,
            _contours(rgb, scale, detail))
        neon.refine(rgb, gray, scale, straight, direction, detail, simplify, focus,
                    strength, tone, local, edge)
        zones &= 127
        zones[tone < -22.] |= 128
        return tone, local, edge, zones, None
    sky = scene.open_sky(gray, photo.blur(gray, max(1.7, scale*5.3)), scale)
    tone, local, edge, base = _planes(gray, scale, straight, sky, direction,
                                      detail, simplify, focus)
    checkpoint(34, "核对重复纹饰与檐口")
    ornament.refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge)
    checkpoint(35, "辨认成组窗格与平行线")
    lattice.refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge)
    checkpoint(36, "检查楼群亮部与灯光")
    night.refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge)
    # A narrow dark mullion can sit between two bright reflected edges.
    # Reserve its measured core before deciding the white contour width.
    width = max(5, round(6*scale) | 1)
    ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((width, width), np.uint8))
    deep = np.clip((ridge-8.)/16., 0., 1.)*np.clip((direction-.34)*2.4, 0., 1.)
    del raw, ridge
    checkpoint(39, "复核屋檐、拱门与街道轮廓")
    contour = _contours(rgb, scale, detail)
    path = np.maximum(np.clip((straight-.14)*1.85, 0., 1.),
                      np.clip(1.45*contour, 0., 1.)*(1.-.55*simplify*(1.-direction)))
    # Resolve polarity from the surrounding plane, not a one-pixel edge.
    dark = photo.blur(base, max(2., 6*scale)) < -13.
    ink = path*(~dark)
    cut = path*dark*(1.-deep)
    tone += ink*np.minimum(-88.-tone, 0.)+cut*np.maximum(51.-tone, 0.)
    edge += ink*np.minimum(-74.-edge, 0.)+cut*np.maximum(74.-edge, 0.)
    priority = np.maximum(np.maximum(path, direction*.72), focus)
    if strength:
        del sky, base, ink, cut, path, deep
        fields = night.study(rgb, gray, scale, straight, direction, detail, simplify, focus, contour)
        for field, lit in zip((tone, local, edge), fields[:3]):
            field += strength*(lit-field)
        priority += strength*((fields[3] & 127).astype(np.float32)/127.-priority)
        del fields, lit, contour
        neon.refine(rgb, gray, scale, straight, direction, detail, simplify, focus,
                    strength, tone, local, edge)
    zones = np.rint(127*priority).astype(np.uint8)
    zones[tone < -22] |= 128
    return tone, local, edge, zones, None


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    grid = scene.grid(rgb)
    draft = photo.render(rgb, options, _study(grid, options),
                         {"focus": "local" if options.point is not None else "cityscape"})
    fragments.simplify(rgb, draft, options)
    diagonal.refine(rgb, draft, options)
    reinforce.refine(rgb, draft, options)
    bridges.refine(rgb, draft, options)
    return draft
