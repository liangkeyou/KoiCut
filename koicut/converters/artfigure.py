"""Soft figure and feature weights for drawings, independent of paper polarity."""
import cv2
import numpy as np

from . import artexpression, face, photo, scene, subject
from ..progress import checkpoint


def _eye_pair(patch, support):
    """Look for two dark cores separated by open space and supported by cheeks."""
    # A narrow region in a very dense ornament rarely represents skin.
    if cv2.Canny(patch, 60, 120).mean() > 78.:
        return None
    # Work at a fixed fraction of the candidate width. Do not assume a
    # realistic forehead height, narrow eyes or a well-defined nose.
    gray = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    skin = cv2.resize(support.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    values = gray[skin > .8]
    if values.size < 850:
        return None
    level = float(np.median(values))
    if level < 69 or np.mean(np.abs(values-level)) > 25:
        return None
    dark = np.clip((level-gray-15)/(level*.48), 0., 1.)
    energy = cv2.blur(dark, (9, 9))
    maxima = (energy == cv2.dilate(energy, np.ones((11, 11), np.uint8))) & (energy > .32)
    # Consolidate flat peaks, including an eye filled with a solid colour.
    yy, xx = np.ogrid[:64, :64]
    maxima &= (xx >= 6) & (xx < 57) & (yy >= 13) & (yy < 46)
    _, _, _, centers = cv2.connectedComponentsWithStats(maxima.view(np.uint8))
    peaks = np.rint(centers[1:]).astype(int)
    best, pair = .0, None
    for x, y in peaks:
        for u, v in peaks:
            gap = u-x
            if not 17 <= gap <= 36 or abs(y-v) > .32*gap:
                continue
            cx, cy = (x+u)//2, (y+v)//2
            if not 17 <= cx <= 46 or energy[cy, cx] > .22:
                continue
            # Repeated windows have no clean cheeks below or interior
            # accent at the next smaller scale (a lip, nose or expression).
            bottom = min(63, cy+round(.94*gap))
            band = skin[cy+7:bottom, x:u+1]
            if band.mean() < .57:
                continue
            radius = max(4, gap//5)
            near = dark[cy+7:bottom, cx-radius:cx+radius+1]
            if np.count_nonzero(near > .16) < 3:
                continue
            left, right = energy[y, x], energy[v, u]
            score = min(left, right)-abs(left-right)*.3-abs(y-v)*.017
            if score > .28 and score > best:
                best, pair = score, ((x, y), (u, v))
    return pair


def _drawn_heads(rgb, legacy=False):
    """A second, geometry-based path for illustrated eyes that YuNet misses."""
    r, g, b = (channel.astype(np.int16) for channel in cv2.split(rgb))
    warm = ((r-g >= 3) & (r-b >= 10) & (g >= b-8) & (r-g < 106) &
            (r-b < 147) & (r >= 80) & (b > 35))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # In monochrome drawings try enclosed light cells too. Repeated dark
    # windows get filtered by the interocular valley and cheek test.
    if warm.mean() < .015 and np.mean(np.abs(r-b) > 16) < .04:
        warm = gray >= max(120., float(np.percentile(gray, 65))*.73)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(warm.view(np.uint8))
    w, h, area = stats[:, 2:].T
    keep = (w > max(24., .05*min(gray.shape))) & (h >= .54*w) & (h <= 2.25*w)
    keep &= (area >= .18*w*h) & (w < .93*gray.shape[1])
    candidates = np.flatnonzero(keep[1:])+1
    for i in candidates[area[candidates].argsort()[::-1]][:64]:
        checkpoint()
        x, y, side, height = stats[i, :4].tolist()
        height = min(side, height)
        rect = np.s_[y:y+height, x:x+side]
        eyes = _eye_pair(gray[rect], labels[rect] == i)
        if eyes is not None:
            points = np.float32(eyes)*np.float32([side/64, height/64])+np.float32([x, y])
            if not legacy and not artexpression.supported(gray, points):
                continue
            cx, cy = points.mean(axis=0).tolist()
            yield face.Face((cx-.48*side, cy-.48*side, .96*side, side), points, .76)


def _heads(rgb, legacy=False):
    # YuNet still works well for realistic portraits and some drawn styles.
    # Use a short and a middle scale so large heads survive thick outlines.
    found = []
    try:
        detector = face._detector()
        for side in (320, 640):
            checkpoint()
            found.extend(face._detect(detector, rgb, side))
        if not legacy and not found:
            # Local contrast recovers softly shaded profiles.
            checkpoint()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.createCLAHE(1.9, (9, 9)).apply(gray)
            found.extend(face._detect(detector, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 320))
    except (OSError, cv2.error):
        pass
    found.extend(_drawn_heads(rgb, legacy))
    if not legacy and not found:
        found.extend(artexpression.paired_heads(rgb))
    if not found:
        return ()
    keep = cv2.dnn.NMSBoxes([f.box for f in found], [f.score for f in found], .7, .32)
    return tuple(found[i] for i in keep[:48])


def _attend(figure, features, head, legacy=False):
    x, y, w, h = head.box
    left, top = max(0, int(x-w*.55)), max(0, int(y-h*.8))
    rect = np.s_[top:int(y+1.6*h)+1, left:int(x+1.55*w)+1]
    box = x-left, y-top, w, h
    eyes = head.landmarks[:2]-np.float32([left, top])
    focus, _ = photo.attention(features[rect].shape, box, None)
    # Hair, shoulders, mouth and cheeks get a wider, weaker field. Large
    # animated eyes may fill most of the face, with tiny highlight holes.
    crown = (box[0]-.25*w, box[1]-.42*h, 1.5*w, 1.7*h)
    wide, detail = photo.attention(focus.shape, crown, eyes)
    if not legacy:
        # Preserve tilted lips and the nose as well as the eyes. For a
        # two-point detection only widen the search over the lower face.
        if len(head.landmarks) > 2:
            points = head.landmarks-np.float32([left, top])
            _, marks = photo.attention(focus.shape, crown, points)
            np.maximum(detail, marks, out=detail)
        else:
            dx, dy = eyes[1]-eyes[0]
            cx, cy = eyes.mean(0)
            yy, xx = np.ogrid[:focus.shape[0], :focus.shape[1]]
            u, v = xx.astype(np.float32)-cx, yy.astype(np.float32)-cy
            denom = max(1., dx*dx+dy*dy)
            cross = (u*dx+v*dy)/denom
            along = (v*dx-u*dy)/denom
            band = np.clip(1.1-3*cross**2-2.1*(along-.57)**2, 0., 1.)
            np.maximum(detail, band, out=detail)
    np.maximum(figure[rect], np.maximum(focus, wide*.84), out=figure[rect])
    np.maximum(features[rect], np.minimum(1., detail*1.3+focus*.4), out=features[rect])


def analyze(rgb, point=None):
    """Return figure protection, face detail weights and a candidate count."""
    return _analyze(rgb, point, False)


def analyze_legacy(rgb, point=None):
    """Preserve the beta.1 detector and eye-only emphasis for comparison."""
    return _analyze(rgb, point, True)


def _analyze(rgb, point, legacy):
    h, w = rgb.shape[:2]
    shape = h, w
    if min(h, w) < 20:
        return scene.focus_at(shape, point), np.zeros(shape, np.float32), 0
    checkpoint()
    ratio = min(1., 810/max(h, w))
    thumb = rgb
    if ratio < 1.:
        thumb = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    heads = _heads(thumb, legacy) if min(thumb.shape[:2]) >= 20 else ()
    checkpoint()
    figure = np.zeros(thumb.shape[:2], np.float32)
    detail = np.zeros_like(figure)
    # Regions are advisory only. Allow shoulders, limbs and hair outside
    # a face box, but ignore isolated low-confidence texture on buildings.
    try:
        prob = subject._confidence(thumb)
    except (OSError, cv2.error):
        prob = None
    if prob is not None and np.isfinite(prob).all():
        if heads or (prob > .80).mean() > .06:
            confidence = np.clip((prob-.21)/.68, 0., 1.)
            gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            figure = subject._refine(cv2.resize(confidence, gray.shape[::-1]), gray)
    for head in heads:
        checkpoint()
        _attend(figure, detail, head, legacy)
    if ratio < 1.:
        figure = cv2.resize(figure, (w, h))
        detail = cv2.resize(detail, (w, h))
    if point is not None:
        selected = scene.focus_at(shape, point)
        np.maximum(figure, selected, out=figure)
        np.maximum(detail, selected, out=detail)
    return figure, detail, len(heads)


def detail_delta(rgb, figure, features, options):
    """Signed luma correction on supported ink ridges and enclosed glints."""
    if not figure.any():
        return np.zeros_like(figure)
    checkpoint()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = min(1.55, max(.55, min(gray.shape)/1050.))
    sigma = (.40, .48, .58, .76)[options.denoise]*scale
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(.38, sigma))
    # A one-sided step is not an ink stroke. A white accent must have dark
    # support on both sides in at least one direction (and vice versa).
    radius = max(2, round(3.2*scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    dark = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    light = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, kernel)
    checkpoint()
    relief = smooth-photo.blur(smooth, max(1.5, 2.5*scale))
    fine = light-dark
    support = cv2.blur(np.minimum(np.abs(fine), 24.), (3, 3))
    strength = np.clip((support-(1.5+options.denoise))/5., 0., 1.)
    gain = (.36*figure+.84*features)*((options.detail+42)/92.)
    gain *= {"clean": .68, "balanced": 1., "fine": 1.15}.get(options.mode, 0.)
    # Keep the effect bounded on dark pupils and light paper. Tiny glints
    # may receive more support within a measured face than on clothing.
    delta = (fine*.65+np.clip(relief, -28., 28.)*.35)*strength*gain
    cap = 12.*figure+18.*features
    if getattr(options, "art_mode", None) != "beta1":
        checkpoint()
        # Coherent short valleys survive a weak pen or a pale wash. Avoid
        # amplifying grain and small ridges between dense strands of hair.
        del support, strength, relief
        # Paper grain also appears in the quietest patches of a painting.
        # Estimate it on the unmodified grid, before boosting weak strokes.
        if options.denoise >= 2:
            residual = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
            floor = np.percentile(cv2.blur(np.minimum(residual, 12.), (15, 15))[::8, ::8], 10)
            grain = float(np.clip((floor-2.)*.45, 0., 1.))
            del residual
        else:
            grain = 0.
        direction = scene.directionality(smooth, max(.55, .95*scale))
        aligned = np.clip((direction-.38)*2.3, 0., 1.)
        radius = max(5, round(11*scale) | 1)
        crowd = cv2.blur((np.abs(fine) > 7).astype(np.float32), (radius, radius))
        quiet = np.clip((.62-crowd)*3., 0., 1.)
        # Weight the existing ridge once. Retain the sign and avoid adding
        # bright rims beside the darker pen strokes.
        pen = np.clip((dark-2.)*.28, 0., 1.) * np.clip((52.-dark)/30., 0., 1.)
        boost = aligned**2*quiet*pen
        # A textured wash may contain short dark streaks in many directions.
        # Only reinforce weak ridges if a line persists through the patch.
        stable = np.maximum(aligned, np.clip((np.abs(fine)-15.)/25., 0., 1.))
        delta *= (.44+.56*quiet)*(.25+.75*stable) + boost*(.62+.55*features)
        if grain:
            delta *= 1.-grain*.77*np.clip((42.-np.abs(fine))/22., 0., 1.)
        # Isolated glints are round and have little directional coherence.
        glint = (features > .72) & (light > 30.)
        delta[glint] = np.maximum(delta[glint], (light[glint]*gain[glint])*.82)
    return np.clip(delta, -cap, cap)


def reopen_glints(rgb, accents, draft, *, legacy=False):
    """Recover compact highlights swallowed by cleanup in solid positive ink.

    Require a dark surround in the source and an unbroken two-pixel frame
    in every draft. Never thin a line, connect two cuts, or punch an island
    into the interior. Limit label allocations even for a large manual focus.
    """
    h, w = rgb.shape[:2]
    focus = cv2.resize(accents, (w, h), interpolation=cv2.INTER_NEAREST)
    size = min(18, max(5, round(max(h, w)/230)))
    if not legacy:
        size = min(28, max(6, round(max(h, w)/115)))
    halo = size+3
    count = 0
    for y in range(0, h, 512):
        for x in range(0, w, 512):
            checkpoint()
            if not focus[y:y+512, x:x+512].any():
                continue
            top, left = max(0, y-halo), max(0, x-halo)
            source = rgb[top:y+512+halo, left:x+512+halo]
            gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
            _, labels, stats, _ = cv2.connectedComponentsWithStats((gray >= 180).view(np.uint8))
            X, Y, W, H, area = stats.T
            good = (W <= size) & (H <= size) & (np.minimum(W, H) >= 2)
            good &= (area >= 4) & (area >= .56*W*H)
            good &= (X >= 2) & (Y >= 2) & (X+W+2 <= gray.shape[1]) & (Y+H+2 <= gray.shape[0])
            good &= (X+left >= x) & (X+left < x+512) & (Y+top >= y) & (Y+top < y+512)
            candidates = np.flatnonzero(good[1:])+1
            if len(candidates) > 256:  # Repetitive stipple
                continue
            for k in candidates:
                u, v, a, b, _ = stats[k].tolist()
                row, col = v+top, u+left
                if not focus[row+b//2, col+a//2]:
                    continue
                block = gray[v-2:v+b+2, u-2:u+a+2]
                bright = labels[v-2:v+b+2, u-2:u+a+2] == k
                mean, surround = block[bright].mean(), block[~bright].mean()
                if legacy and (mean < 207 or surround > 100):
                    continue
                if not legacy and (mean < 200 or surround > 125 or mean-surround < 95):
                    continue
                rect = np.s_[row-2:row+b+2, col-2:col+a+2]
                if any(not mask[rect].all() for mask in draft.masks.values()):
                    continue
                # Only disk-like cores. A ring would leave disconnected ink.
                if cv2.connectedComponents((~bright).view(np.uint8), connectivity=4)[0] != 2:
                    continue
                draft.lines[rect][bright] = False
                for mask in draft.masks.values():
                    mask[rect][bright] = False
                count += 1
    return count
