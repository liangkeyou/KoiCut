"""Recover silhouettes in mist and gaps between trunks in deep shade."""
import cv2
import numpy as np

from . import photo


def _texture(fine, residual, scale):
    """Find repeated detail across a patch, downweighting horizontal ripples."""
    radius = 36*scale

    def density(dx, dy):
        g = cv2.Sobel(fine, cv2.CV_32F, dx, dy, scale=.125*scale)
        # Capping each vote stops a single high-contrast edge dominating.
        return photo.blur(np.minimum(np.abs(g), 2.), radius)

    x, y = density(1, 0), density(0, 1)
    upright = np.clip((x-.50*y)/(.32*y+.02), 0., 1.)
    trunks = np.clip((x-1.05*y)/(.45*y+.06), 0., 1.)
    support = np.clip((x-.10)*8., 0., 1.)*upright
    # Smooth shading has little response at the finer scale. Isotropic
    # grain concentrates almost all its energy there, unlike foliage.
    band = photo.blur(np.abs(residual), radius)/(photo.blur(np.abs(fine), radius)+.1)
    support *= np.clip((band-.30)*11., 0., 1.)
    return support, upright, trunks, band


def _canopy(gray, near, wide, mid, direction, support, upright, scale):
    """Test two widths of dark structures against their brighter surroundings."""
    # Close gaps on a reduced grid to measure a crown against the light
    # behind it. A monotone hillside has little response to closing.
    h, w = gray.shape
    size = max(1, round(w/(8*scale))), max(1, round(h/(8*scale)))
    small = cv2.resize(near, size, interpolation=cv2.INTER_AREA)
    fill = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    shadow = .38*(cv2.resize(fill, (w, h))-mid)+.37*(photo.blur(wide, 66*scale)-mid)
    shadow += .4*(mid-gray)+.6*direction*(near-gray)
    shade = np.clip((shadow-2.)*.1, 0., 1.)*np.clip((185.-mid)/28., 0., 1.)*support
    # Require neighbouring evidence before darkening a textured mass.
    shade *= np.clip(photo.blur(shade, 20*scale)*3.-.42, 0., 1.)
    # A thin branch can stand alone if it has a coherent direction and
    # brighter pixels on both sides. Keep its actual width.
    side = max(3, round(8*scale) | 1)
    trough = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((side, side), np.uint8))
    twig = np.clip((trough-4.)/9., 0., 1.)*np.clip((direction-.45)*2.5, 0., 1.)
    return np.maximum(shade, twig*upright)


def _stands(gray, near, wide, sky, direction, tone, scale, simplify, strength):
    """Find sustained shafts of light and shade within groups of upright trees."""
    h, w = gray.shape
    step = 3.6*scale
    if min(h, w) < 33*step:
        return
    small = cv2.resize(gray, (round(w/step), round(h/step)), interpolation=cv2.INTER_AREA)
    dark = np.zeros_like(small)
    light = np.zeros_like(small)
    for radius in (2, 5, 10):
        # Both flanks need to support the same polarity. A single edge or
        # a diagonal change of exposure across a hillside gives no vote.
        center = cv2.blur(small, (round(radius/2) | 1, 3))
        padded = cv2.copyMakeBorder(center, 0, 0, radius, radius, cv2.BORDER_REPLICATE)
        left = padded[:, :-2*radius]-center
        right = padded[:, 2*radius:]-center
        shade = np.maximum(0., np.minimum(left, right))
        glow = np.maximum(0., np.minimum(-left, -right))
        votes = np.clip((shade-glow)/7., -1., 1.)
        # Test upright and leaning trunks. Each row contributes at most
        # one vote so an isolated bright leaf cannot define a long axis.
        for slope in (-4, -2, 0, 2, 4):
            kernel = np.zeros((33, 9), np.float32)
            cv2.line(kernel, (4-slope, 0), (4+slope, 32), 1/33)
            axis = cv2.filter2D(votes, -1, kernel)+.1*votes
            np.maximum(dark, axis, out=dark)
            np.maximum(light, -axis, out=light)
        if radius == 5:
            # Broad shadows alone, without neighbouring slender stems,
            # are not sufficient evidence for a stand of trees.
            density = cv2.blur((dark > .55).astype(np.float32), (103, 103))
            if density.max() <= .026:
                return
    forest = cv2.resize(np.clip((density-.026)*28., 0., 1.), (w, h))
    # Smooth isolated fluctuations along the trunks while preserving
    # crossing branches and already coherent outlines.
    amount = np.minimum(1.15*simplify, .85)*forest*(1.-direction)
    tone += amount*(cv2.blur(tone, (3, round(13*scale) | 1))-tone)
    dark = cv2.resize(dark, (w, h))
    light = cv2.resize(light, (w, h))
    ink = np.clip((dark-.47)*4., 0., 1.)*np.clip((wide-35.)/35., 0., 1.)
    # Refer back to the original grid to constrain the width of a trunk.
    ink *= np.clip(1.+(wide-gray)/6., .2, 1.)
    tone -= np.maximum(tone+67., 0.)*ink*strength*forest
    # Smooth reflected columns in dark water should not acquire cuts.
    grain = photo.blur(np.abs(gray-near), 30*scale)
    cut = np.clip((light-.13*dark-.55)*4., 0., 1.)*np.clip((grain-1.65)*.8, 0., 1.)
    # A strong vote farther along a trunk must not cut through shadow
    # here. The pixel and its neighbourhood must support the opening.
    cut *= np.clip((gray-wide+1.)/18., 0., 1.)*np.clip((near-34.)/46., 0., 1.)
    tone += np.maximum(16.-tone, 0.)*cut*strength*forest*(1.-sky)


def refine(gray, near, wide, sky, direction, tone, scale, detail, simplify, focus):
    """Adjust tone only. Preserve the renderer's independent edge and detail fields."""
    mid = photo.blur(gray, max(1., 2.3*scale))
    support, upright, trunks, band = _texture(gray-near, gray-mid, scale)
    strength = np.clip(1.+.35*(detail-simplify+focus), 0., 1.)
    if sky.any():
        fringe = np.clip((photo.blur(sky, 42*scale)-.32)*2.8, 0., 1.)
        crown = _canopy(gray, near, wide, mid, direction, support, upright, scale)
        tone -= np.clip(tone+65., 0., 130.)*crown*fringe*strength
        del fringe, crown
    # In deep shade let broad highlights separate trees. Fine texture
    # must have a consistent upright direction to qualify on its own.
    light = (near-wide)*.88+(mid-near)+.18*(gray-mid)*direction
    gaps = np.clip((light-2.)/6., 0., 1.)*support*strength*(1.-sky)
    gaps *= np.maximum(trunks, np.clip((.45-band)*7., 0., 1.))
    gaps *= np.clip((72.-wide)/32., 0., 1.)
    tone += np.maximum(2.-tone, 0.)*gaps
    del support, upright, trunks, band, light, gaps, mid
    _stands(gray, near, wide, sky, direction, tone, scale, simplify, strength)


def clearing(rgb, tone, local):
    """Separate a foreground trail from similar-luminance green ground cover."""
    h, w = tone.shape
    if min(h, w) < 80:
        return
    ratio = min(1., 180/min(h, w), 420/max(h, w))
    size = round(w*ratio), round(h*ratio)
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    red, green, blue = cv2.split(cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.3))
    excess = (green-red)+(green-blue)
    foliage = np.clip((excess-10.)/16., 0., 1.)
    if foliage.mean() < .055:
        return
    # The gap must reach the foreground and extend appreciably into the
    # picture. Avoid exposing scattered leaf colours or narrow stems.
    ground = np.clip((14.-excess)/14., 0., 1.)*np.clip((red-green+3.)/10., 0., 1.)
    mask = cv2.morphologyEx(np.uint8(ground > .37), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    _, y, dx, dy, area = stats.T
    keep = (y+dy >= len(mask)-1) & (dy > len(mask)*.115) & (dx > min(size)*.1)
    keep &= (area > .008*mask.size) & (area < .21*mask.size)
    keep[0] = False
    if not keep.any():
        return
    # Look for vegetation on both sides, without assuming a centred trail.
    width = max(3, round(min(size)*.30))
    band = np.ones((7, width), np.uint8)
    left = cv2.dilate(foliage, band, anchor=(width-1, 3))
    right = cv2.dilate(foliage, band, anchor=(0, 3))
    surround = np.minimum(left, right)
    votes = np.bincount(labels.ravel(), weights=surround.ravel(), minlength=count)
    keep &= votes > .58*area
    if not keep.any():
        return
    confidence = ground*keep[labels]*cv2.GaussianBlur(surround, (0, 0), 5.)
    reach = cv2.GaussianBlur(confidence, (0, 0), 1.1)
    weight = cv2.resize(np.clip(1.85*reach-.22, 0., 1.), (w, h))
    tone += weight*np.clip(-11.+1.14*local-tone, 0., 69.)
