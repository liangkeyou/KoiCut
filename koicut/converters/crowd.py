"""Recover overlooked members of a group at the scale of their bodies."""
import cv2
import numpy as np

from . import bodies
from ..progress import checkpoint


_MAX_CROPS = 36


def _group(roster, h, w):
    """Choose a comparable scale without assuming people line up in one row."""
    trusted = [f.box[3] for f in roster if f.score >= .48]
    if len(trusted) < 2:
        return ()
    # A large single subject and a gallery of much smaller spectators.
    if max(trusted) > .69*h or (max(trusted) > .53*h and w < 2*h):
        return ()
    # A judge on a tall chair or a merged detection can be an outlier.
    height = max(np.percentile(trusted, 80), min(.87*max(trusted), 1.16*sorted(trusted)[-2]))
    candidates = [f for f in roster if f.score >= .33 and f.box[3] >= .65*height
                  and f.box[2] < 1.55*f.box[3]]
    if sum(f.score >= .48 for f in candidates) < 2:
        return ()
    return tuple(candidates)


def _person(rgb, body, predict):
    """Use only segmented components supported inside a detector proposal."""
    h, w = rgb.shape[:2]
    x, y, bw, bh = body.box
    cx, cy = x+bw/2, y+bh/2
    dx, dy = max(.79*bw, .43*bh), .71*bh
    l, r = max(0, round(cx-dx)), min(w, round(cx+dx))
    t, b = max(0, round(cy-dy)), min(h, round(cy+dy))
    prob = predict(rgb[t:b, l:r])
    if prob is None or not np.isfinite(prob).all():
        return None
    view = cv2.resize(prob, (r-l, b-t))
    # A cropped neighbour at the edge can be more prominent than the target.
    # Feather outside the proposal so a rectangular window never becomes ink.
    u = np.abs((np.arange(l, r, dtype=np.float32)+.5-cx)/bw)
    v = np.abs((np.arange(t, b, dtype=np.float32)+.5-cy)/bh)
    view *= np.clip((.78-u)*4, 0, 1)
    view *= np.clip((.70-v[:, None])*6, 0, 1)
    core = (u < .32) & (v[:, None] < .34)
    solid = core & (view > .64)
    if solid.sum() < core.sum()*(.22 if body.score >= .48 else .38):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (view > .21).view(np.uint8), connectivity=8)
    hits = np.bincount(labels[solid], minlength=count)
    keep = (hits >= stats[:, 4]*.08) & (stats[:, 3] >= bh*.32)
    keep[0] = False
    if not keep.any():
        return None
    return np.s_[t:b, l:r], view*keep[labels]


def _cluster(rgb, field, group):
    """Keep a dense group together when members obscure one another.

    Preserve real scene detail across short gaps, with a soft falloff away
    from the group. The overview also covers parts without separable bodies.
    """
    h, w = field.shape
    size = float(np.median([f.box[3] for f in group]))
    if len(group) < 10 or size > .18*h or sum(f.score >= .46 for f in group) < 4:
        return None
    occupied = np.zeros((h, w), np.uint8)
    for member in group:
        x, y, bw, bh = member.box
        occupied[y:y+bh, x:x+bw] = 1
    if occupied.mean() < .014:
        return None
    if (occupied & (field > .06)).sum() < .02*occupied.sum():
        return None
    # Unresolved heads and shoulders can have low confidence individually
    # while occupying a sizeable connected region in the overview.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (field > .09).view(np.uint8), connectivity=8)
    keep = stats[:, 4] > max(.24*size*size, .003*h*w)
    keep[0] = False
    occupied[keep[labels]] = 1
    # Bridge an occluded section only through textured patches contiguous
    # with a group. Flat ground or empty sky must not grow with it.
    side = max(5, round(.24*size) | 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = np.abs(gray-cv2.blur(gray, (side, side)))
    texture = cv2.blur(detail, (side, side))
    distance = cv2.distanceTransform(1-occupied, cv2.DIST_L2, 5)
    colour = cv2.blur(rgb.max(axis=2)-rgb.min(axis=2), (side, side))
    join = (texture > 17) & (colour > 44) & (distance < 1.25*size)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(join.view(np.uint8), connectivity=8)
    hits = np.bincount(labels[occupied > 0], minlength=len(stats))
    keep = hits > .14*stats[:, 4]
    keep[0] = False
    occupied[keep[labels]] = 1
    gap = round(1.45*size) | 1
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0) | occupied
    dist = cv2.distanceTransform(1-occupied, cv2.DIST_L2, 5)/size
    fade = np.clip((dist-.05)/.87, 0., 1.)
    return 1.-fade*fade*(3.-2.*fade)


def supplement(rgb, alpha, field, predict):
    """Return a partial matte to add to a known foreground, or a verified group."""
    h, w = rgb.shape[:2]
    if min(h, w) < 160:
        return None
    roster = bodies.locate(rgb)
    group = _group(roster, h, w)
    if not group:
        return None
    # Never cut out the rest of a dense scene on the basis of a truncated
    # list of people. The detector favours visible outer rows in such scenes.
    if alpha is None and len(group) > _MAX_CROPS:
        return None
    extra = np.zeros((h, w), np.float32)
    accepted = known = calls = 0
    if alpha is not None:
        # Limit effects of a single merged box when estimating the front row.
        heights = sorted(f.box[3] for f in group if f.score >= .48)
        reference = min(heights[-1], 1.20*heights[-2])
        rows = np.cumsum((alpha > .52).sum(axis=1))
        top = np.searchsorted(rows, .10*rows[-1])
        # A second scale of standing figures can share a horizon with a
        # closer pair. Require strong person scores across the smaller row.
        rear = [f for f in roster if f not in group and f.score > .57
                and .14*reference < f.box[3] < .7*reference
                and f.box[2] < .61*f.box[3] and f.box[1]+f.box[3] >= top]
        if len(rear) >= 3:
            group += tuple(rear)
    for person in group:
        x, y, bw, bh = person.box
        core = np.s_[y+bh//5:y+4*bh//5, x+bw//5:x+4*bw//5]
        if alpha is not None and (alpha[core] > .54).mean() > .64:
            known += 1
            continue
        # Small figures further back than the known group are often spectators.
        if alpha is not None and y+bh*.34 < top and bh < .78*reference and person not in rear:
            continue
        if calls >= _MAX_CROPS:
            break
        checkpoint()
        calls += 1
        try:
            result = _person(rgb, person, predict)
        except (OSError, cv2.error):
            return None
        if result is not None:
            rect, view = result
            np.maximum(extra[rect], view, out=extra[rect])
            accepted += 1
    if alpha is None:
        # A convincing front row can still omit a crowd behind it. Check
        # coverage against the independent overview before discarding it.
        evidence = field > .23
        # Allow small positional errors at the downsampled silhouette edges.
        reach = round(.35*np.median([f.box[3] for f in group])) | 1
        covered = cv2.dilate((extra > .22).view(np.uint8), np.ones((reach, reach), np.uint8))
        missing = np.count_nonzero(evidence & (covered == 0))
        incomplete = missing > max(.004*field.size, .45*evidence.sum())
        # When several separate people agree across models, estimate the
        # required area from their boxes. A fixed fraction of the whole
        # image would force a broad band of sand or water into the result.
        area = sum(f.box[2]*f.box[3] for f in group)
        minimum = .008*field.size
        if accepted >= 5 and sum(f.score >= .5 for f in group) >= 4:
            minimum = min(minimum, max(.002*field.size, .17*area))
        if incomplete or accepted < .68*len(group) or (extra > .66).sum() < minimum:
            return _cluster(rgb, field, group)
    if not accepted or accepted+known < 2:
        return None
    return extra
