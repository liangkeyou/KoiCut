"""Suppress secondary faces only where they extend outside the selected portrait."""
import cv2
import numpy as np

from ..progress import checkpoint


def refine(rgb, alpha, box, points, strength, others=(), ratio=1.):
    """Project the detections once, onto the existing foreground analysis grid."""
    if alpha is None or not others or points is None or not strength:
        return alpha
    x, y, fw, fh = box
    h, w = alpha.shape
    cx = x+.5*fw
    result = alpha
    for candidate in others:
        u, v, sw, sh = (p*ratio for p in candidate.box)
        dx = u+.5*sw-cx
        if abs(dx) < .40*fw or min(sw, sh) < 8:
            continue
        # A clipped face can be much narrower than its hair and shoulders.
        width = max(sw, .70*sh)
        sx = u+.50*sw
        region = alpha[max(0,int(v)):min(h,round(v+sh)),
                       max(0,int(sx-.23*sw)):min(w,round(sx+.23*sw))]
        if not region.size or (region > .36).mean() < .06:
            continue
        checkpoint()
        # Orient each strip with the selected face on the left.
        right = dx > 0
        lo = max(0, int(v-1.4*sh))
        hi = min(h, round(max(v+2.5*sh, y+2.06*fh)))
        left = max(0, int(cx+.26*fw)) if right else max(0, int(sx-1.8*width))
        end = min(w, round(sx+1.8*width)) if right else min(w, round(cx-.26*fw))
        if end-left < 5 or hi-lo < 5:
            continue
        cols = slice(left,end) if right else slice(end-1,left-1 if left else None,-1)
        strip = np.s_[lo:hi,cols]
        pivot = cx-left if right else end-1-cx
        side = 1 if right else -1
        # Avoid erasing features on a turned face, even with overlapping boxes.
        guard = max(.34*fw, float(((points[:, 0]-cx)*side).max()) + .076*fw)
        fade = _weight(rgb[strip], alpha[strip], pivot+guard, fw, fh, y-lo,
                       pivot+abs(dx), v-lo, width, sh)
        if not fade.any():
            continue
        if result is alpha:
            result = alpha.copy()
        result[strip] = np.minimum(result[strip], alpha[strip]*(1-min(1.,2*strength)*fade))
    return result


def _weight(rgb, alpha, guard, fw, fh, top, sx, v, sw, sh):
    """Follow the first supported foreground transition toward a secondary face."""
    h, w = alpha.shape
    yy, xx = np.ogrid[:h,:w]
    yy, xx = yy.astype(np.float32), xx.astype(np.float32)
    # Confidence is one across most of the selected face. Locate the first
    # sustained drop, allowing a little blur at contact with a second head.
    sigma = max(1.1, .009*fw)
    smooth = cv2.GaussianBlur(alpha, (0,0), sigma)
    limits = guard + np.clip((yy-top-.9*fh)/(.35*fh), 0, 1)*.25*fw
    crosses = (smooth < .90) & (xx >= limits)
    bound = np.where(crosses.any(axis=1), crosses.argmax(axis=1), sx-.40*sw)
    bound = np.minimum(bound, sx-.29*sw).astype(np.float32)
    bound = cv2.GaussianBlur(bound[:,None], (1,0), sigma*2)
    # Prefer a colour edge close to the confidence drop. Do not invent a
    # sharp outline if only the network suggests a separation.
    blurred = cv2.GaussianBlur(rgb, (0,0), sigma)
    grad = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, scale=sigma/8)
    edge = np.max(np.abs(grad),axis=2)
    support = np.clip(edge/15, 0, 1)*np.exp(-((xx-bound)/(.05*fw))**2)
    support[xx < limits] = 0
    ridge = support.argmax(axis=1)
    seam = np.where(support.max(axis=1) > .18, ridge, bound.ravel()).astype(np.float32)
    seam = np.maximum(cv2.GaussianBlur(seam[:,None],(1,0),sigma*1.3),limits)
    beyond = np.clip((xx-seam)/sigma*.45+.5,0,1)
    near = np.clip((1.8-np.abs(xx-sx)/sw)*2,0,1)
    # Preserve overhanging hair near the selected temple. A detached secondary
    # head can be suppressed farther above its face than one under that hair.
    distance = (sx-guard)/sw
    headroom = float(np.clip(distance-.25, 0., 1.))
    upper = np.clip((yy-v)/(.35*sh)+1.05+2.8*headroom, 0, 1)
    lower = np.clip(2.5-(yy-v)/sh, 0, 1)
    # Below a second head, continue only across a deep valley in the matte,
    # never across the selected subject's uninterrupted collar and shoulders.
    valley = np.min(np.where((xx>=limits)&(xx<sx),smooth,1.), axis=1)[:,None]
    # Taper this extension diagonally toward the outside of the shoulder
    # rather than leaving a flat horizontal cutoff across the second person.
    valley = cv2.GaussianBlur(valley, (1, 0), max(1., .045*fh)).ravel()
    shift = np.clip(xx-guard-.1*fw, 0., .65*fw)*.86
    index = np.maximum(yy-shift, 0).astype(np.int32)
    tail = np.clip((.60-valley[index])*3, 0, 1)
    lower = np.maximum(lower, tail*np.clip((h-yy)/(.12*fh), 0, 1))
    vertical = upper*lower
    return beyond*near*vertical
