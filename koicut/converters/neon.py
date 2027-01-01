"""Separate luminous lettering, illuminated walls and dim skyline edges."""
import cv2
import numpy as np

from . import night, photo


def _skyline(gray, scale, tone):
    """Look for long, low contrast silhouettes above the local noise floor."""
    smooth = photo.blur(gray, max(1.8, 3.2*scale))
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=.125)
    slope = cv2.magnitude(dx, dy)*scale
    # Non-maximum suppression on the unquantised gradient is important
    # for dim facades. Rounding the gray image first breaks these paths.
    edges = cv2.Canny(np.rint(dx*scale*128.).astype(np.int16),
                      np.rint(dy*scale*128.).astype(np.int16), 26, 56,
                      L2gradient=True)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    span = np.maximum(stats[:, 2], stats[:, 3])
    keep = (span > max(28., 54.*scale)) & (stats[:, 4] < 2.1*span)
    keep[0] = False
    if not keep.any():
        return np.zeros_like(gray)
    # Reject paths that merely follow a halo around a sharp bright edge.
    observed = (slope > .25) & (slope < 4.) & (smooth < 128.) & (edges != 0)
    # Tangents on a facade point the same way over a long run. Discard
    # swirling paths in clouds or noise even if they pass the length test.
    width = max(25, int(48*scale) | 1)

    def accumulate(field):
        return cv2.boxFilter(field, cv2.CV_32F, (width, width), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)

    unit = observed.astype(np.float32)*scale/np.maximum(slope, .01)
    aligned = cv2.magnitude(accumulate(dx*unit), accumulate(dy*unit))
    votes = accumulate(observed.view(np.uint8))
    coherent = observed & (aligned > .9*votes) & (votes >= .55*width)
    enough = np.bincount(labels[coherent], minlength=n)
    # A faint outline should meet a cut that already describes the
    # structure. Leave isolated cloud gradients and glints alone.
    nearby = cv2.dilate((tone > -20.).view(np.uint8), np.ones((9, 9), np.uint8))
    links = np.bincount(labels[(nearby != 0) & observed], minlength=n)
    vertical = (stats[:, 3] > 2.4*stats[:, 2]) & (stats[:, 3] > width*1.25)
    keep &= (enough > .25*stats[:, 4]) & ((links >= 3) | vertical)
    valid = keep[labels] & observed
    distance = cv2.distanceTransform((~valid).view(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.55-distance/max(1.3, 2.5*scale), 0., 1.)


def _street(gray, peak, scale, simplify, tone, edge, strength):
    """Separate unlit foreground silhouettes against a smooth lit pavement."""
    h, w = gray.shape
    signs = peak[:h*2//3:3, ::3]
    density = np.mean((signs > 215.) & (signs-gray[:h*2//3:3, ::3] > 38.))
    rich = float(np.clip((density-.045)/.08, 0., 1.))
    if not rich:
        return
    band = slice(h//2, h)
    ground = gray[band]
    plane = photo.blur(ground, max(1.4, 3.*scale))
    grain = photo.blur(np.abs(ground-plane), max(2., 6.*scale))
    base = photo.blur(plane, max(9., 38.*scale))
    # Require mid-tones and low texture with shadow beside them. Dense
    # clusters of lamps and specular highlights do not indicate open space.
    lit = np.clip((base-46.)/23., 0., 1.)*np.clip((139.-base)/30., 0., 1.)
    smooth = np.clip((10.-grain)/7., 0., 1.)
    floor = np.clip((plane-49.)/24., 0., 1.)*np.clip((161.-plane)/31., 0., 1.)
    # A pavement must extend down to a broad run on the bottom edge.
    # A similar tone on a shirt or a sign must not inherit the adjustment.
    calm = (grain < 6.) & (floor > .35) & (peak[band]-ground < 48.)
    count, regions, stats, _ = cv2.connectedComponentsWithStats(calm.view(np.uint8))
    touch = np.bincount(regions[-max(1, h//48):].ravel(), minlength=count)
    pavement = (touch > .001*h*w) & (stats[:, 4] > .016*h*w)
    pavement[0] = False
    if not pavement.any():
        return
    reach = photo.blur(pavement[regions].astype(np.float32), max(1.4, 4.*scale))
    ramp = np.linspace(0., 2.5, len(plane), dtype=np.float32)[:, None]
    amount = rich*strength*np.minimum(1., ramp)*lit*smooth*floor*np.clip(reach, 0., 1.)
    amount *= np.minimum(1., simplify[band]*2.)
    # Do not paint across dark seams or through measured shadow boundaries.
    amount *= np.clip((ground-plane+16.)/14., 0., 1.)
    amount *= np.clip((edge[band]+37.)/27., 0., 1.)
    amount *= np.clip((ground-base+18.)/19., 0., 1.)
    tone[band] += amount*np.maximum(8.-tone[band], 0.)


def refine(rgb, gray, scale, straight, direction, detail, simplify, focus,
           strength, tone, local, edge):
    """Use the remaining colour contrast when a lamp clips one or two channels."""
    if not strength or min(gray.shape) < 48:
        return
    low = photo.blur(rgb.min(axis=2).astype(np.float32), max(.6, .88*scale))
    peak = photo.blur(rgb.max(axis=2).astype(np.float32), max(.6, .88*scale))
    # The darkest channel still carries detail on a strongly coloured panel.
    light = gray+.42*(low-gray)+.14*(peak-gray)
    near = photo.blur(light, max(1.7, 4.5*scale))
    wide = photo.blur(near, max(5., 20.*scale))
    ambient = photo.blur(peak, max(6., 15.*scale))
    spread = photo.blur(np.abs(light-near), max(2., 5.*scale))
    lit = np.clip((ambient-148.)/54., 0., 1.)*np.clip((spread-4.)/9., 0., 1.)
    texture = light-near
    # A measured character spans multiple pixels. Do not lift sensor noise.
    noise = np.minimum(1., simplify*(2.5-detail))*(1.-.85*direction)*(1.-straight)
    texture += noise*(photo.blur(texture, max(.95, 2.2*scale))-texture)
    contrast = texture*(1.08+.61*detail+.38*focus)+.83*(near-wide)
    board = .29*(wide-152.)+contrast-22.
    mid = photo.blur(board, max(.65, 1.35*scale))
    board += noise*(mid-board)
    change = strength*lit
    tone += change*(board-tone)
    local += change*(contrast-local)
    edge += change*(contrast-edge)
    del low, near, texture, light, change, contrast, board, mid, noise
    _street(gray, peak, scale, simplify, tone, edge, strength)
    del peak
    path = _skyline(gray, scale, tone)
    weight = strength*path*np.clip((7.-spread)/5., 0., 1.)*np.clip((108.-wide)/30., 0., 1.)
    tone += weight*np.maximum(29.-tone, 0.)
    edge += weight*np.maximum(52.-edge, 0.)
    score = tone+22.
    night._speckle(score, scale, simplify*lit, detail, straight*(1.-lit))
    tone += strength*(score-(tone+22.))
