"""Detect a rotated print screen across separate parts of an illustration."""
import cv2
import numpy as np

from ..progress import checkpoint


def _lattice(gray):
    # A print screen has two nearly perpendicular frequencies with the
    # same spacing across the page. A roof or a hatch normally has just
    # one direction, or stops at the edge of a single object.
    side = 192
    h, w = gray.shape
    if min(h, w) < side*2:
        return ()
    window = np.hanning(side).astype(np.float32)
    taper = np.outer(window, window)
    power = np.zeros((side, side//2+1), np.float32)
    votes = np.zeros_like(power)
    for top in np.linspace(0, h-side, 5, dtype=int):
        checkpoint()
        for left in np.linspace(0, w-side, 5, dtype=int):
            patch = gray[top:top+side, left:left+side].astype(np.float32)
            patch -= cv2.GaussianBlur(patch, (5, 5), .95)
            if patch.std() < 2:
                continue
            spectrum = np.abs(np.fft.rfft2(patch*taper))**2
            spectrum /= max(1., spectrum.sum())
            power += spectrum/25
            votes += spectrum > .001
    peaks = (power == cv2.dilate(power, np.ones((9, 9), np.uint8)))
    rows, cols = np.nonzero(peaks & (power > .002) & (votes >= 8))
    points = []
    for i in np.argsort(power[rows, cols])[::-1][:16]:
        v, u = rows[i], cols[i]
        f = np.array([v if v < side//2 else v-side, u], np.float64)/side
        if min(abs(f)) < .055 or np.linalg.norm(f) < .2:
            continue
        for other in points:
            # A quarter turn, in either direction. Both the angle and
            # the pitch must agree within a few frequency bins.
            rotated = np.array([-f[1], f[0]])
            if min(np.linalg.norm(other-rotated), np.linalg.norm(other+rotated)) < .022:
                return other, f
        points.append(f)
    return ()


def suppress(rgb):
    """Remove the coherent carrier only, preserving aperiodic pen strokes."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pair = _lattice(gray)
    if not pair:
        return rgb
    checkpoint()
    y, x = np.ogrid[-12:13, -12:13]
    window = np.exp(-(x*x+y*y)/32.)
    window /= window.sum()
    waves = np.stack([np.cos(2*np.pi*(v*y+u*x)) for v, u in pair])
    waves -= (waves*window).sum(axis=(1, 2), keepdims=True)
    # Near Nyquist the two notches can overlap. Calibrate their joint
    # response and remove no DC, including in perfectly flat backgrounds.
    gram = (waves*window).reshape(2, -1) @ waves.reshape(2, -1).T
    gains = np.linalg.lstsq(gram, np.ones(2), rcond=.01)[0]
    kernel = ((gains[:, None, None]*waves).sum(axis=0)*window).astype(np.float32)
    corrected = np.empty_like(rgb)
    rows = max(32, 750_000//gray.shape[1])
    for y0 in range(0, len(gray), rows):
        checkpoint()
        begin = max(0, y0-12)
        block = gray[begin:y0+rows+12]
        carrier = cv2.filter2D(block, cv2.CV_16S, kernel)[y0-begin:y0-begin+rows]
        band = slice(y0, y0+rows)
        shift = np.clip(carrier, -48, 48)
        corrected[band] = np.clip(rgb[band]-shift[..., None], 0, 255)
    # Multi-ink printing can leave a second screen at another angle. A
    # small edge-aware pass is reserved for that case. It avoids chasing
    # individual harmonics and keeps the outline of the printed subject.
    del gray
    if _lattice(cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)):
        checkpoint()
        corrected = cv2.bilateralFilter(corrected, 7, 65, 1.35)
    return corrected
