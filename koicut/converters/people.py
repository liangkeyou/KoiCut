"""Body silhouettes and multiple independent facial exposures on one photo grid."""
import cv2
import numpy as np

from . import equipment, expression, face, garments, lighting, photo, subject
from .base import Draft, Options
from ..progress import checkpoint


def _emphasis(shape, point, radius):
    h, w = shape
    if point is None:
        return np.zeros(shape, np.float32)
    x, y = point
    yy, xx = np.ogrid[:h, :w]
    dist = ((xx.astype(np.float32)-x*w)/radius)**2 + ((yy.astype(np.float32)-y*h)/radius)**2
    return np.clip(1.45-dist, 0., 1.)


def _faces(raw, faces, tone, local, edge, alpha, priority, detail, denoise):
    """Expose each face against its own skin tones. No face wins selection."""
    h, w = raw.shape
    for found in faces:
        checkpoint()
        x, y, fw, fh = found.box
        # A distant spectator with no foreground below the face must not
        # reappear as a floating head. A user point can restore this area.
        torso = np.s_[int(y):int(y+2.2*fh)+1, int(x):int(x+fw)+1]
        if alpha[torso].max() < .25:
            continue
        left, top = max(0, int(x-.25*fw)), max(0, int(y-.25*fh))
        rect = np.s_[top:min(h, int(y+1.22*fh)+1), left:min(w, int(x+1.25*fw)+1)]
        crop = raw[rect]
        box = x-left, y-top, fw, fh
        pts = found.landmarks - np.array([left, top], np.float32)
        focus, features = photo.attention(crop.shape, box, pts)
        gray = photo.blur(crop.astype(np.float32), max(.35, fw/430)*(.8+.12*denoise))
        sample = gray[focus > .70]
        if sample.size < 16:
            continue
        lo, mid, hi = np.percentile(sample, [6, 55, 94])
        gain = float(np.clip(128/max(1., hi-lo), .72, 2.1))
        fine = gray-photo.blur(gray, max(.85, fw*.009))
        medium = gray-photo.blur(gray, max(1.55, fw*.036))
        base = photo.blur(gray, max(2.5, fw*.11))
        relief = (fine*1.3 + medium*.66)*gain*detail[rect]*(1+.52*features)
        level = (base-float(mid))*.41*gain*(1-.65*features)
        level += (gray-base)*gain*(1-.29*features) + relief
        line = (fine*1.6 + medium*.42)*gain*(.82+.55*features)
        # A distant eye or lip may span only two pixels. Strengthen the
        # measured local contrast, with no new marks on flat features.
        if fw < 70:
            weight = features * min(1., (70.-fw)/42)
            accent = weight*np.clip(medium*gain*.62, -11., 11.)
            level += accent
            line += accent
        lighting.balance(gray, base, medium, fine, mid, gain, box, pts, focus, features,
                         level, denoise)
        expression.refine(crop, gray, box, pts, level, relief, line)
        level -= np.clip((65.-fw)/2., 0., 7.) * np.clip((float(hi-lo)-12)/38, 0., 1.)
        for target, field in ((tone, level), (local, relief), (edge, line)):
            target[rect] += focus*(field-target[rect])
        np.maximum(priority[rect], focus, out=priority[rect])


def _contours(rgb, alpha, focus, span, sigma):
    """Keep long colour edges of light clothing, even on a light backdrop."""
    blur = max(1., sigma*1.32)
    colour = cv2.GaussianBlur(rgb, (0, 0), blur)
    strokes = cv2.Canny(colour, 42/blur, 98/blur, L2gradient=True)
    strokes[(alpha < .43) | (focus > .28)] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    # A patch of woven texture can be long in pixels yet have very little reach.
    keep = np.maximum(stats[:, 2], stats[:, 3]) >= max(10., .21*span)
    keep[0] = False
    path = keep[labels].view(np.uint8)
    distance = cv2.distanceTransform(1-path, cv2.DIST_L2, 3)
    return np.clip(1-distance/max(1.6, .002*min(alpha.shape)), 0, 1)


def _scale(faces, alpha):
    """Estimate detail scale from visible figures when faces are too small."""
    size = min(alpha.shape)
    span = size*.15
    if faces:
        span = float(np.median([f.box[2] for f in faces]))
    elif (alpha > .5).mean() < .12:
        _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(alpha > .38), connectivity=8)
        bodies = stats[1:]
        heights = bodies[(bodies[:, 4] > alpha.size*.001) & (bodies[:, 3] > bodies[:, 2]*.6), 3]
        if heights.size:
            span = min(span, float(np.median(heights))*.15)
    return max(12., min(.28*size, span))


def _expose(rgb, faces, options, *, foreground=None):
    """Return photo fields and the refined coverage before background removal.

    In a mixed photo, the caller already ran group segmentation and needs the
    clothing and prop corrections to align the person with the scenery.
    """
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = raw.shape
    gray = raw.astype(np.float32)
    checkpoint(30, "合并全身和合影的前景分区")
    alpha = foreground
    if foreground is None and options.background:
        alpha = subject.group_foreground(rgb, gray)
    strength = options.background/100
    segmented = alpha is not None
    if not segmented:
        alpha = np.ones_like(gray)
    # Use a body-scale filter for folds and limbs, even when no face is visible.
    size = min(h, w)
    span = _scale(faces, alpha)
    emphasis = _emphasis(raw.shape, options.point, max(span*1.1, .12*size))
    level = options.denoise
    scale = {"clean": 1.42, "balanced": 1., "fine": .72}[options.mode]
    sigma = max(.5, size/1250)*scale*(.65, .82, 1., 1.32)[level]
    if level:
        gray = cv2.bilateralFilter(raw, 7, (0, 11, 22, 33)[level], 3).astype(np.float32)
    gray = photo.blur(gray, sigma)
    checkpoint(36, "保留肢体外形、服装明暗和动作轮廓")
    sample = gray[alpha > .58]
    low, mid, high = np.percentile(sample if sample.size else gray, [8, 52, 92])
    gain = float(np.clip(155/max(1., high-low), .76, 1.65))
    fine = gray-photo.blur(gray, max(1.4, sigma*2.3))
    folds = gray-photo.blur(gray, max(3., span*.055))
    broad = photo.blur(gray, max(5., span*.20))
    # Coherent garment folds carry pose, so retain them at a larger scale
    # than the high-frequency weave of the fabric or the venue behind it.
    detail = ((options.detail+30)/80)*(.85+.40*emphasis)
    local = (fine*.91 + folds*.68)*detail*gain
    # A median alone can fall within black fabric and leave the entire
    # garment white. Use the upper tail to keep its mass and the folds.
    anchor = float(max(mid+.18*(high-mid), low+.40*(high-low)))
    tone = ((broad-anchor)*.68 + (gray-broad)*1.04)*gain + local
    edge = (fine*1.52 + folds*.64)*gain*(.90+.32*emphasis)
    del gray, fine, folds, broad
    if segmented:
        checkpoint(38, "分离暗色衣物，复核手脚与道具轮廓")
        alpha = garments.refine(rgb, alpha, tone, local, edge, span)
        alpha = equipment.recover(rgb, alpha, span)
    checkpoint(40, "按每张脸的局部明暗保留眉眼和嘴形")
    visible = np.maximum(alpha, emphasis)
    focus = np.zeros_like(alpha)
    _faces(raw, faces, tone, local, edge, visible, focus, detail, level)
    priority = np.maximum(np.maximum(focus, emphasis), alpha*.68)
    if segmented:
        # Protect faces near the foreground boundary and the manual detail point.
        np.maximum(visible, focus, out=visible)
        if foreground is None:
            fade = np.clip((.56-visible)/.49, 0, 1)*min(1., 1.72*strength)
            tone += fade*(72-tone)
            local *= 1-fade
            edge *= 1-fade
        else:
            alpha = np.maximum(alpha, focus)
        rim = photo.outline(rgb, alpha, max(span, size*.18))*(1-focus)*min(1., strength*3)
    else:
        rim = 0.
    rim = np.maximum(rim, _contours(rgb, alpha, focus, span, sigma))
    tone = np.minimum(tone, 72-202*rim)
    edge = np.minimum(edge, 55-162*rim)
    zone = np.rint(priority*127).astype(np.uint8)
    zone[tone < -20] |= 128
    return (tone, local, edge, zone, segmented), alpha


def _study(rgb, faces, options):
    return _expose(rgb, faces, options)[0]


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    checkpoint(25, "定位全幅照片中的多张人脸")
    h, w = rgb.shape[:2]
    ratio = min(1., 2480/max(h, w), (3_200_000/(h*w))**.5)
    grid = rgb
    if ratio < 1.:
        grid = cv2.resize(rgb, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                          interpolation=cv2.INTER_AREA)
    faces = face.locate_group(grid)
    info = {"focus": "manual" if options.point is not None else "group", "faces": len(faces)}
    return photo.render(rgb, options, _study(grid, faces, options), info)
