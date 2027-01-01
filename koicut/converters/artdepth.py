"""Tone down short, repeated marks in illustrated surroundings."""
import cv2
import numpy as np

from . import artback, ornament, scene
from ..hybrid import attention
from ..progress import checkpoint


def _relief(gray, width):
    """Limit a local tone estimate to the existing peaks and valleys."""
    box = np.ones((width, width), np.uint8)
    target = cv2.blur(gray, (2*width+1,)*2)
    # On flat paint and on either side of a step, opening and closing
    # agree. A bright dot can move down and a dark dot up, with no halo.
    cv2.max(target, cv2.morphologyEx(gray, cv2.MORPH_OPEN, box), dst=target)
    cv2.min(target, cv2.morphologyEx(gray, cv2.MORPH_CLOSE, box), dst=target)
    return cv2.subtract(target, gray, dtype=cv2.CV_16S)


def _repetition(gray, change, built, texture, sky, scale):
    """Estimate how much of each neighbourhood is short, unaligned detail."""
    span = max(25, round(47*scale) | 1)
    # A field of separated bright specks can cover little area. Count
    # their immediate surroundings, but adjust only the specks themselves.
    footprint = max(3, round(3*scale) | 1)
    marks = cv2.dilate((np.abs(change) >= 6).view(np.uint8),
                       np.ones((footprint, footprint), np.uint8))
    density = cv2.blur(marks.astype(np.float32), (span, span))
    strength = np.clip((density-.09)/.23, 0., 1.)
    checkpoint()
    # Dense flowers and branches can score highly as architecture. Look
    # for directional support at a coarser scale as well, so a coherent
    # sweep survives even when its ink line curves away from the ruler.
    small = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    aligned = scene.directionality(small, .75*scale)
    aligned = cv2.resize(aligned, gray.shape[::-1])
    strength *= np.clip((.87-aligned)/.49, 0., 1.)
    strength *= np.clip(1.-.18*built+.55*texture+.25*sky, 0., 1.)
    return strength


def _long_marks(mask, radius):
    # A one-pixel slope can fall between the eight sampled directions.
    # Allow one pixel of drift only in sparse patches. Expanding dense
    # stipple here would let unrelated flecks pass as a continuous line.
    count = cv2.boxFilter(mask, cv2.CV_16U, (7, 7), normalize=False)
    thin = mask & (count <= 10)
    support = mask | cv2.dilate(thin, np.ones((3, 3), np.uint8))
    return ornament._runs(support, radius)


def detail_delta(grid, built, texture, sky, protect, options):
    """Signed luma change on the analysis grid, before foreground blending."""
    shape = grid.shape[:2]
    if (not options.background or not options.denoise or min(shape) < 48
            or options.mode == "scan"):
        return np.zeros(shape, np.float32)
    checkpoint()
    gray = cv2.cvtColor(grid, cv2.COLOR_RGB2GRAY)
    if np.ptp(gray) < 6 or np.mean((gray > 15) & (gray < 240)) < .035:
        return np.zeros(shape, np.float32)
    scale = artback._scale(shape)
    width = max(7, round(14*scale) | 1)
    change = _relief(gray, width)
    strength = _repetition(gray, change, built, texture, sky, scale)
    checkpoint()

    # Protect long lines of either sign even where a crosshatch has no
    # dominant direction. Include the adjacent antialiased edge pixels.
    radius = max(7, round(12*scale))
    lines = _long_marks((change >= 5).view(np.uint8), radius)
    checkpoint()
    lines |= _long_marks((change <= -5).view(np.uint8), radius)
    margin = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    strength *= 1.-np.maximum(margin, cv2.blur(margin.astype(np.float32), (5, 5)))
    checkpoint()
    # Keep the sampling footprint off a selected face or manual focus.
    # The caller feathers the remaining soft priority at composition.
    near = cv2.dilate(protect, np.ones((width, width), np.uint8))
    strength *= np.clip((.7-near)*3., 0., 1.)
    if options.art_mode == "mixed" and options.point is None:
        # A drawn figure can escape both face and silhouette detectors.
        # Use colour rarity and broad contrast as additional soft evidence.
        strength *= 1.-attention(grid, None).astype(np.float32)*(.73/127.)
    amount = (0., .48, 1., 1.23)[options.denoise]*(options.background/100.)**.5
    amount *= {"clean": 1.2, "fine": .65}.get(options.mode, 1.)
    amount *= 1.4-.008*options.detail
    strength *= min(.94, amount)
    # artback already takes out some single-pixel grain in textured
    # regions. Reserve part of the residual for that correction.
    median = cv2.medianBlur(gray, 5 if scale > .85 else 3)
    same = np.sign(change)*cv2.subtract(median, gray, dtype=cv2.CV_16S)
    strength *= 1.-.8*np.maximum(texture, sky*.46)*np.clip(same.astype(np.float32)/7., 0., 1.)
    strength *= change
    return np.clip(strength, -32., 32., out=strength)
