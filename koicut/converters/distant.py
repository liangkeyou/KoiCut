"""Confirm small, distant figures using a second view at their own scale."""
import cv2
import numpy as np

from ..progress import checkpoint


def _window(bounds, center, w, h):
    _, _, width, height, _ = bounds
    reach = max(80., height*1.75, width*1.42)
    ww = min(w, round(max(.78*reach, width*1.5)))
    hh = min(h, round(reach))
    x = min(w-ww, max(0, round(center[0]-.5*ww)))
    y = min(h-hh, max(0, round(center[1]-.50*hh)))
    return np.s_[y:y+hh, x:x+ww]


def _confirm(crop, core, predict):
    """Accept only components with substantial support in both views."""
    prob = predict(crop)
    if prob is None or not np.isfinite(prob).all():
        return None
    h, w = core.shape
    view = cv2.resize(prob, (w, h))
    solid = view > .68
    if (core & solid).sum() < .12*core.sum():
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(view > .24), connectivity=8)
    votes = np.bincount(labels[core & solid], minlength=count)
    keep = votes >= np.maximum(12, stats[:, 4]*.12)
    keep[0] = False
    if not keep.any():
        return None
    # Taper a candidate near a crop edge instead of creating rectangular cuts.
    ramp = np.linspace(0., 1., max(2, w//10), dtype=np.float32)
    view[:, :len(ramp)] *= ramp
    view[:, -len(ramp):] *= ramp[::-1]
    ramp = np.linspace(0., 1., max(2, h//10), dtype=np.float32)
    view[:len(ramp)] *= ramp[:, None]
    view[-len(ramp):] *= ramp[::-1, None]
    return view*keep[labels]


def _neighbours(rgb, field, predict):
    """Check the row of a distant group for figures missed between proposals."""
    h, w = field.shape
    # Only use rows with foreground evidence. Two overlapping views allow
    # figures with weak scores in the overview to support one another.
    ys = np.nonzero(field > .20)[0]
    if len(ys) < max(100, .002*field.size):
        return None
    middle = np.percentile(ys, [6, 94]).mean()
    height = round(.42*min(h, w))
    width = max(round(.30*min(h, w)), round(w/6))
    count = min(11, int(np.ceil(2*(w-width)/width))+1)
    first = np.zeros_like(field)
    other = field.copy()
    for x in np.linspace(0, w-width, count).round().astype(int):
        checkpoint()
        yy = np.nonzero(field[:, x:x+width] > .07)[0]
        center = .6*np.median(yy)+.4*middle if len(yy) else middle
        y = max(0, min(h-height, round(center-height/2)))
        rect = np.s_[y:y+height, x:x+width]
        prob = predict(rgb[rect])
        if prob is None or not np.isfinite(prob).all():
            continue
        view = cv2.resize(prob, (width, height))
        ramp = np.linspace(0., 1., max(2, height//10), dtype=np.float32)
        view[:len(ramp)] *= ramp[:, None]
        view[-len(ramp):] *= ramp[::-1, None]
        ramp = np.linspace(0., 1., max(2, width//12), dtype=np.float32)
        if x:
            view[:, :len(ramp)] *= ramp
        if x+width < w:
            view[:, -len(ramp):] *= ramp[::-1]
        other[rect] = np.maximum(other[rect], np.minimum(first[rect], view))
        np.maximum(first[rect], view, out=first[rect])
    joint = np.sqrt(first*other)
    # Isolated specks do not justify masking out the rest of a photograph.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(joint > .28), connectivity=8)
    accepted = (stats[:, 4] >= max(28, .00032*h*w)) & (stats[:, 3] > .032*min(w, h))
    # Require even weak evidence in the original view. Two overlapping
    # crops of the same distracting object can agree with each other.
    votes = np.bincount(labels[field > .04], minlength=len(stats))
    accepted &= votes >= np.maximum(6, stats[:, 4]*.035)
    accepted[0] = False
    return joint*accepted[labels]


def recover(rgb, field, predict):
    """Return a confirmed sparse matte, or None to retain the whole scene."""
    h, w = field.shape
    if min(h, w) < 80:
        return None
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(field > .23), connectivity=8)
    confirmed = np.zeros_like(field)
    for idx in np.argsort(-stats[1:, 4])[:10]+1:
        _, _, sw, sh, area = stats[idx]
        if area < max(48, h*w*.00045):
            break
        if sh < max(14, min(w, h)*.042) or sh > .65*h or sw > 2.1*sh:
            continue
        rect = _window(stats[idx], centers[idx], w, h)
        core = labels[rect] == idx
        if not core.any() or field[rect][core].max() < .43:
            continue
        checkpoint()
        try:
            local = _confirm(rgb[rect], core, predict)
        except (OSError, cv2.error):
            return None
        if local is not None:
            original = field[rect]*core
            weight = np.minimum(1., local*2.5)
            support = .24*original*weight + .76*local
            target = confirmed[rect]
            np.maximum(target, np.maximum(support, weight*original), out=target)
    if not (confirmed > .66).any():
        return None
    if min(h, w) >= 240:
        try:
            nearby = _neighbours(rgb, field, predict)
        except (OSError, cv2.error):
            nearby = None
        if nearby is not None:
            np.maximum(confirmed, nearby, out=confirmed)
    # A few foreground pixels are not enough evidence to remove an entire scene.
    if (confirmed > .66).mean() < .01:
        return None
    return confirmed
