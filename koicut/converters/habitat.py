"""Continuous structure and sky cues for blending outdoor photo renderers."""
import cv2
import numpy as np

from . import photo, scene
from ..progress import checkpoint


def _strokes(gray, span):
    """Accumulate line length and orientation, ignoring endpoint ordering."""
    field = np.zeros((*gray.shape, 3), np.float32)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return field
    lines = lines.reshape(-1, 4)
    dx, dy = (lines[:, 2:] - lines[:, :2]).T
    length = np.hypot(dx, dy)
    strength = np.clip(length/max(13., span*.03)-.65, 0., 1.)
    # Doubled angles make parallel lines reinforce and corners cancel.
    weight = strength/np.maximum(length*length, 1.)
    values = np.column_stack((strength, weight*(dx*dx-dy*dy), weight*2*dx*dy))
    index = strength.argsort()
    index = index[strength[index] > 0]
    for (x, y, u, v), value in zip(np.rint(lines[index]).astype(int).tolist(),
                                    values[index].tolist()):
        cv2.line(field, (x, y), (u, v), value)
    return field


def _structure(field, width):
    """Estimate lengths crossing a neighbourhood in distinct directions."""
    total, u, v = cv2.split(cv2.blur(field, (width, width)))
    # An isolated horizon or a few parallel trunks are weak evidence.
    corners = np.maximum(.92*total-cv2.magnitude(u, v), 0.)
    evidence = np.minimum(.18*total*width, .43) + 1.08*corners*width
    return np.clip((evidence-.5)/1.8, 0., 1.)


def _lights(gray, width):
    """Dense, small, isolated highlights in a dark frame can be distant windows."""
    darkness = np.clip((np.mean(gray < 60)-.40)/.28, 0., 1.)
    darkness *= np.clip((84.-gray[:len(gray)//4].mean())/30., 0., 1.)
    if darkness <= 0.:
        return None
    peaks = ((gray > 138) & (gray-photo.blur(gray, 3.) > 52)).astype(np.float32)
    density = photo.blur(peaks, width*.28)
    return np.clip((density-.004)/.026, 0., 1.)*float(darkness)


def analyze(rgb):
    """Return (built environment, open sky) as soft float32 maps on the input grid."""
    h, w = rgb.shape[:2]
    ratio = min(1., 960/max(h, w))
    if min(h, w)*ratio < 24:
        return np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    if ratio < 1:
        rgb = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    gray8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    span = min(gray8.shape)
    gray = gray8.astype(np.float32)
    scale = max(.45, span/960)
    sky = scene.open_sky(gray, photo.blur(gray, 2*scale), scale)
    checkpoint()
    field = _strokes(gray8, span)
    width = max(31, round(.16*span)) | 1
    local = _structure(field, width)
    broad = _structure(field, 2*width+1)
    # Keep blank walls within a facade while preserving trees in front of it.
    red, green, blue = cv2.split(rgb.astype(np.float32))
    foliage = np.clip((green-.5*(red+blue)-9.)/25., 0., 1.)
    foliage = np.clip(photo.blur(foliage, width*.08), 0., 1.)
    built = photo.blur(.57*local+.43*broad, width*.13)
    lights = _lights(gray, width)
    if lights is not None:
        np.maximum(built, lights*.85, out=built)
        sky *= 1.-lights
    # In dim scenes smooth water or the pavement can connect to the sky.
    height = np.linspace(0, 1, gray.shape[0], dtype=np.float32)[:, None]
    sky *= np.clip((.95-height)/.36, 0., 1.)*(1.-foliage)
    np.clip(built, 0., 1., out=built)
    built *= (1.-.9*foliage)*(1.-sky)
    if ratio < 1:
        built = cv2.resize(built, (w, h))
        sky = cv2.resize(sky, (w, h))
    return built, sky
