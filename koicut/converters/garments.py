"""Colour-supported dark gaps and folds on the group analysis grid."""
import cv2
import numpy as np

from ..progress import checkpoint


def _colours(rgb, sample, support, window, span):
    # Compare both raw colour and chromaticity. A small denominator offset
    # avoids amplifying noise in nearly black fabric.
    colour = cv2.split(cv2.GaussianBlur(rgb, (0, 0), max(.9, span*.011)))
    intensity = colour[0].astype(np.float32)+colour[1]+colour[2]+45
    hue = np.zeros_like(sample)
    distance = np.zeros_like(sample)
    for value in colour:
        ref = cv2.blur(value*sample, window)/support
        np.maximum(distance, np.abs(value-ref), out=distance)
        chroma = value/intensity
        diff = chroma - cv2.blur(chroma*sample, window)/support
        np.maximum(hue, np.abs(diff), out=hue)
    return distance, hue


def _valley(distance, alpha, reach, span):
    # Require more confident foreground of a different colour on both
    # sides. A uniform jacket on a dark backdrop is not a gap.
    kernel = np.ones((1, reach+1), np.uint8)
    smooth = cv2.GaussianBlur(alpha, (0, 0), max(1., .026*span))
    flanks = np.minimum(np.clip((distance-20)/32, 0, 1), smooth)
    left = cv2.dilate(flanks, kernel, anchor=(reach, 0))
    right = cv2.dilate(flanks, kernel, anchor=(0, 0))
    return np.clip((np.minimum(left, right)-smooth-.046)*9, 0, 1)


def _gaps(rgb, gray, alpha, span):
    # Estimate the nearby background in a band at the same height, allowing
    # for lighting gradients between and around the legs.
    reach = max(5, round(max(span*1.25, min(alpha.shape)*.105)))
    window = (4*reach+1, max(3, (reach//6) | 1))
    sample = np.clip((.21-alpha)*8, 0, 1)
    support = cv2.blur(sample, window)
    if support.max() < .04:
        return alpha
    np.maximum(.01, support, out=support)
    distance, hue = _colours(rgb, sample, support, window, span)
    del sample
    valley = _valley(distance, alpha, reach, span)
    match = np.maximum(np.clip((32-distance)/18, 0, 1),
                       np.clip((.115-hue)/.067, 0, 1)*np.clip((105-distance)/60, 0, 1))
    del distance, hue
    gap = valley*match*np.clip((support-.025)*16, 0, 1)*np.clip((88-gray)/32, 0, 1)
    # Close pinholes only within the supported valley.
    side = max(3, round(.042*span) | 1)
    closed = cv2.morphologyEx(gap, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    return alpha*(1-np.maximum(gap, closed*valley))


def _folds(gray, alpha, tone, local, edge, span):
    # Raise only connected highlights above a dark local baseline. Uniform
    # black remains black even under an uneven foreground probability.
    k = max(5, round(.26*span) | 1)
    base = cv2.blur(gray, (k, k))
    ridge = np.clip((gray-base-2.6)/6, 0, 1)
    ridge *= np.clip((alpha-.61)*4, 0, 1)*np.clip((67-gray)/20, 0, 1)
    ridge *= np.clip((-tone-16)/17, 0, 1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ridge > .16).view(np.uint8), connectivity=8)
    keep = ((np.maximum(stats[:, 2], stats[:, 3]) >= max(8, .19*span))
            & (stats[:, 4] >= max(9, .34*span)))
    keep[0] = False
    lift = np.minimum(1., ridge*1.6)*keep[labels]
    tone += np.maximum(-8-tone, 0)*lift
    local += 8*lift
    edge += 18*lift


def refine(rgb, alpha, tone, local, edge, span):
    """Adjust continuous tones in place and return the refined foreground."""
    checkpoint()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1., span*.018))
    cleaned = _gaps(rgb, gray, alpha, span)
    checkpoint()
    _folds(gray, cleaned, tone, local, edge, span)
    return cleaned
