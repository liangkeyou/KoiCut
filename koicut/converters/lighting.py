"""Separate broad illumination on a face from the shadows of small features."""
import cv2
import numpy as np


def balance(gray, base, medium, fine, mid, gain, box, points, focus, features, tone, denoise):
    """Adjust continuous face tones in place, leaving source pixels untouched."""
    if points is None or min(box[2:]) < 48:
        return
    x, y, fw, fh = box
    h, w = gray.shape
    # Limit the extra float planes to the face crop at the analysis scale.
    rect = np.s_[max(0, int(y-.1*fh)):min(h, int(y+fh*1.1)+1),
                 max(0, int(x-.15*fw)):min(w, int(x+fw*1.15)+1)]
    uy, ux = np.ogrid[rect]
    dx, dy = points[1]-points[0]
    span = float(np.hypot(dx, dy))
    if span < .18*fw:
        return
    cx, cy = points[3:5].mean(axis=0)
    v = ((uy.astype(np.float32)-cy)*dx-(ux.astype(np.float32)-cx)*dy)/(span*fh)
    # Start the transition near the actual eye line, so dark hair or a
    # hat above the brow cannot be mistaken for shaded skin on a tilted face.
    ex, ey = points[0]
    eye_line = ((ey-cy)*dx-(ex-cx)*dy)/(span*fh)
    plane = np.clip((focus[rect]-.30)/.45, 0, 1)
    plane *= np.clip((.045-v)*13, 0, 1)*np.clip((v-eye_line+.085)*8, 0, 1)
    # The intermediate blur follows side lighting while the broad estimate
    # spans a cheek. Their difference describes slow transitions across skin.
    near = gray[rect]-medium[rect]
    falloff = (near-float(mid))*gain
    drift = (near-base[rect])*gain
    samples = falloff[plane > .7]
    if samples.size < 64:
        return
    low, high = np.percentile(samples, [10, 90])
    strength = float(np.clip((high-low-18)/40, 0., 1.))
    if not strength:
        return
    plane *= strength
    relief = (np.abs(medium[rect])+.85*np.abs(fine[rect]))*gain
    smooth = np.clip((28-relief)/22, 0., 1.)
    protected = np.clip(1.-1.25*features[rect], 0., 1.)
    # Bound compensation at the dark end. Preserve genuine hair, eye
    # sockets and the structural shadow under the chin.
    amount = plane*smooth*protected*np.clip((falloff+91)/32, 0., 1.)
    level = .44*falloff + .56*drift
    tone[rect] -= amount*np.clip(level*.83, -26., 0.)
    # Recover darker strokes on the bright side only where the source
    # contains a local trough, without inventing lines in clipped areas.
    support = np.clip((-medium[rect]*gain-3)/10., 0., 1.) * (1.-.8*protected)
    tone[rect] -= plane*support*np.clip((falloff-5)*.35, 0., 10.)
    if denoise:
        # Avoid replacing a lifted shadow with scattered pinpricks.
        broad = np.clip(-level/15., 0., 1.)
        smooth_tone = cv2.GaussianBlur(tone[rect], (0, 0), max(.65, fw*.004))
        weight = amount*broad*min(.78, denoise*.31)
        tone[rect] += weight*(smooth_tone-tone[rect])
