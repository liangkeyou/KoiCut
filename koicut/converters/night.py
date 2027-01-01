"""Separate diffuse night illumination from observed edges and local lights."""
import cv2
import numpy as np

from . import photo


def exposure(rgb, gray):
    """Recognise luminous skylines and sign-filled streets on separate evidence."""
    if min(gray.shape) < 48:
        return 0.
    sample = gray[::3, ::3]
    shade = (sample < 70.).mean()
    if shade < .18:
        return 0.
    tiles = cv2.resize(sample, (24, 24), interpolation=cv2.INTER_AREA)
    daylight = (tiles > 196.).mean()
    if daylight > .1:
        return 0.
    side = max(5, round(min(sample.shape)*.028) | 1)
    relief = sample-cv2.blur(sample, (side, side))
    top = slice(0, max(1, len(sample)//4))
    calm = (np.abs(relief[top]) < 5.)
    sky = ((sample[top] < 96.) & calm).mean()
    ground = (tiles[9:] < 80.).mean()
    hot = sample > 138.
    ratio = hot.mean()
    if ratio < .001 or ratio > .36:
        return 0.
    _, _, stats, _ = cv2.connectedComponentsWithStats(hot.view(np.uint8))
    largest = stats[1:, 4].max()/hot.sum()
    flat = (hot & (np.abs(relief) < 3.)).mean()/ratio

    # A dark foreground can coexist with a bright river, road or floodlit
    # facade. Look for lamps instead of capping the whole image's brightness.
    # A well-lit opening under a dark roof has little interior relief.
    lit = (hot & (relief > 26.)).mean()
    skyline = min((sky-.5)/.15, (shade-.24)/.12, (ratio-.001)/.006,
                  (.32-ratio)/.06, (lit-.002)/.007, (.08-daylight)/.03,
                  (.98-largest)/.1, (.58-flat)/.18)
    # Preserve scenes with few visible sky pixels (e.g. rows of lit windows)
    # when bright areas occur in many small groups, not a single opening.
    windows = min((shade-.5)/.15, (ground-.34)/.18, (.32-largest)/.16,
                  (lit-.004)/.01, (.20-ratio)/.08)
    if max(skyline, windows) >= 1.:
        return 1.
    # Bright, saturated lettering can fill the top and leave few shadows.
    # A broad light sky above a street at dusk must not count as a sign.
    colour = rgb[::3, ::3]
    peak = colour.max(axis=2)
    neon = ((peak > 196) & (peak-colour.min(axis=2) > 108) & (relief > 12.)).mean()
    sky_light = ((sample[top] > 125.) & calm).mean()
    letters = (relief > 48.).mean()
    signs = min((neon-.012)/.009, max((letters-.035)/.02, (neon-.035)/.02),
                (shade-.18)/.10, (ground-.13)/.12, (.36-ratio)/.08,
                (.18-sky_light)/.10, (.88-largest)/.20)
    return float(np.clip(max(skyline, windows, signs), 0., 1.))


def _haze(texture, straight, scale):
    """Follow low-texture halos from the sky to the first measured structure."""
    calm = ((texture < 3.4) & (straight < .48)).view(np.uint8)
    count, labels = cv2.connectedComponents(calm)
    linked = np.bincount(labels[0], minlength=count) >= max(3, .03*texture.shape[1])
    linked[0] = False
    haze = photo.blur(linked[labels].astype(np.float32), max(1.5, 4.*scale))
    return np.clip(haze, 0., 1.)


def _speckle(score, scale, simplify, detail, straight):
    """Filter compact pinholes before committing shared strokes to paper."""
    amount = simplify*(1.4-.8*detail)
    if not amount.any():
        return
    # Use eight neighbours so slanted cables and cursive strokes survive.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((score < 0.).view(np.uint8))
    radius = max(.6, scale)
    size = stats[:, 4]
    span = np.maximum(stats[:, 2], stats[:, 3])
    small = (size <= 85*radius**2) & (span <= 12*radius) & (span**2 <= 4*size)
    small[0] = False
    if not small.any():
        return
    target = small[labels]
    ids = labels[target]
    limit = np.bincount(ids, weights=amount[target], minlength=n)/np.maximum(1, size)
    # Compact high-contrast dots may be punctuation or small lit windows.
    strength = np.bincount(ids, weights=-score[target], minlength=n)/np.maximum(1, size)
    keep = (size > 60*radius**2*limit) | (strength > 84*limit)
    keep[ids[straight[target] > .45]] = True
    score[target] = np.where(keep[ids], score[target], 20.)


def study(rgb, gray, scale, straight, direction, detail, simplify, focus, contour):
    """Separate emitted light, illuminated surfaces and the local black point."""
    # Retain coloured tubes that would turn dark in a luminance-only study.
    peak = photo.blur(rgb.max(axis=2).astype(np.float32), max(.6, scale))
    light = gray+.21*np.maximum(peak-gray-16., 0.)
    near = photo.blur(light, max(2., 5.*scale))
    far = photo.blur(near, max(6., 26.*scale))
    broad = photo.blur(far, max(12., 72.*scale))
    fine = light-near
    texture = photo.blur(np.abs(fine), max(1.6, 4.5*scale))
    clutter = np.clip((texture-4.)/11., 0., 1.)
    clutter *= np.minimum(1., (2.55-detail)*simplify)*(1.-.65*direction)*(1.-straight)
    fine += clutter*(photo.blur(fine, max(1.1, scale*2.6))-fine)
    local = fine*(.92+.74*detail+.65*focus)+(near-far)*.78
    # Where many lamps overlap, preserve the measured peak and reduce
    # the dark undershoot that would otherwise appear on both its sides.
    surround = np.clip((near-65.)/65., 0., 1.)*np.clip((135.-far)/50., 0., 1.)
    local += .52*surround*np.maximum(-local, 0.)
    # A bright board may contain dark letters. Dim the gradient cast by
    # its halo while retaining the contrast of smaller measured strokes.
    threshold = np.clip(68.+.42*broad, 72., 153.)
    score = .43*(far-threshold)+local
    haze = _haze(texture, straight, scale)*np.clip((230.-light)/32., 0., 1.)
    score += haze*np.minimum(-38.-score, 0.)
    # Preserve dark gaps separating lights. Avoid an extra white rim
    # on the shadow side of a bright lamp or around each small window.
    core = np.clip((near-light-5.)/18., 0., 1.)
    core = np.maximum(core, np.clip((near-45.)/35., 0., 1.) *
                      np.clip((light-48.)/26., 0., 1.))
    ridge = np.maximum(np.clip((straight-.09)*1.8, 0., 1.),
                       np.minimum(1., 1.45*contour)*(1.-.67*clutter))
    ink = ridge*np.clip((far-93.)/43., 0., 1.)
    cut = ridge*np.clip((110.-far)/44., 0., 1.)*(1.-core)
    score += ink*np.minimum(-47.-score, 0.)+cut*np.maximum(42.-score, 0.)
    # Two parallel lights may be too close to leave a continuous strip
    # of paper. Merge a subpixel gap only in strongly aligned highlights.
    aligned = np.clip((direction-.84)*10., 0., 1.)*np.clip((near-18.)/12., 0., 1.)
    aligned *= np.minimum(1., simplify*(3.-2.*detail))
    closed = cv2.morphologyEx(score, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    score += aligned*np.maximum(np.minimum(closed, 24.)-score, 0.)
    _speckle(score, scale, simplify, detail, straight)
    tone = score-22.
    edge = .78*local+48.*(cut-ink)
    priority = np.maximum(np.maximum(straight, .72*direction), focus)
    zones = np.rint(127*priority).astype(np.uint8)
    zones[tone < -22.] |= 128
    return tone, local, edge, zones, None


def _lighting(gray):
    """Distinguish small light sources from daylight through a dark canopy."""
    sample = gray[::3, ::3]
    shade = float((sample < 62).mean())
    if shade < .29:
        return 0., 0.
    # Block averages distinguish broad windows from a field of point lights.
    # A dark ceiling alone must not turn a well-lit lower scene into night.
    tiles = cv2.resize(sample, (24, 24), interpolation=cv2.INTER_AREA)
    ambient = np.clip(((tiles[8:] < 70).mean()-.18)/.2, 0., 1.)
    ambient *= np.clip((.06-(tiles > 196).mean())/.04, 0., 1.)
    contrast = np.clip(((sample > 156).mean()-.003)/.018, 0., 1.)
    level = ambient*min(contrast, (shade-.29)/.10, 1.)
    if not level:
        return 0., 0.
    # Open sky needs a calm dark area. In a street with no visible sky
    # use the contrast of the brightest pixels against their surroundings.
    side = max(5, round(min(sample.shape)*.024) | 1)
    relief = sample-cv2.blur(sample, (side, side))
    top = slice(0, max(1, len(sample)//4))
    sky = ((sample[top] < 62) & (np.abs(relief[top]) < 5.)).mean()
    upper = np.clip((sky-.39)/.31, 0., 1.)
    peaks = sample >= max(156., np.percentile(sample, 98)-1.)
    lamps = np.clip((relief[peaks].mean()-40.)/18., 0., 1.)
    lamps *= np.clip(((sample > 220).mean()-.015)/.02, 0., 1.)
    lamps *= np.clip(((sample < 32).mean()-.15)/.07, 0., 1.)
    return float(level*max(upper, lamps)), float(level*upper)


def refine(gray, scale, straight, direction, detail, simplify, focus, tone, local, edge):
    """Adjust the three rendering fields in place only where light has spread."""
    if min(gray.shape) < 32:
        return
    night, sky = _lighting(gray)
    if not night:
        return
    near = photo.blur(gray, max(2., 7.*scale))
    wide = photo.blur(near, max(6., 30.*scale))
    residual = gray-near
    texture = photo.blur(np.abs(residual), max(1.6, 4.5*scale))
    structure = np.maximum(direction, straight)
    # Bright lettering can cover a noisy wall. With no open sky, require
    # nearby directional support before retaining individual bright specks.
    signs = night-sky
    if signs:
        side = max(5, round(11*scale) | 1)
        support = cv2.blur(direction, (side, side))
        structure = np.maximum(straight, direction+.4*signs*(support-direction))
    # Local adaptation only where surroundings are illuminated. Avoid
    # lifting grain on unlit facades or flattening the brightest lamp cores.
    amount = night*np.clip((wide-69.)/56., 0., 1.)
    trust = np.maximum(structure, np.clip((texture-2.)/9., 0., 1.))
    fine = residual*(1.-.8*simplify*(1.-trust))
    relief = .62*(near-wide)+fine*(1.15+.55*detail+.48*focus)
    # Avoid creating a stippled pattern in illuminated crowds and noisy
    # reflections. Keep the original geometry around sign frames.
    smooth = simplify*(1.-structure)*np.clip((texture-7.)/15., 0., 1.)
    smooth = np.minimum(.92, smooth*(1.+.75*signs))*amount
    for field in (relief, local, edge):
        field += smooth*(photo.blur(field, max(1.3, 3.*scale))-field)
    target = -19.+.17*(near-85.)+relief
    tone += amount*np.minimum(target-tone, 0.)
    if sky:
        # Track smooth haze back to the top, stopping at textured roofs.
        haze = sky*_haze(texture, straight, scale)*np.clip((228.-gray)/30., 0., 1.)
        tone += haze*np.minimum(-51.-tone, 0.)
