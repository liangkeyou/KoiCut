"""Reconvert source-pixel selections while keeping every cut layer registered."""
from copy import deepcopy
from dataclasses import replace
from numbers import Integral

import cv2
import numpy as np

from .converters import Options, face, people, photo, portrait, scene, separation, subject
from .pipeline import Work, _deferred_points, _finish, prepare
from .progress import checkpoint


_MANUAL = ("portrait", "people", "nature", "architecture")
_SOURCES = _MANUAL + ("auto", "mixed")
_LAYERS = ("lines", "cuts", "zones", "restored", "emphasis", "deferred")


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _validate(work, box, converter, detail):
    if (not isinstance(work, Work) or work.params.get("converter") not in _SOURCES
            or work.lines is None or work.params.get("external")):
        raise ValueError("仅能在照片转换稿上重新转换局部。")
    if not isinstance(converter, str) or converter not in _MANUAL:
        raise ValueError("局部转换请选择人像、全身与多人、自然风景或建筑与城市。")
    if not _integer(detail) or not 0 <= detail <= 100:
        raise ValueError("局部细节应为 0 至 100 的整数。")
    if (not isinstance(box, (tuple, list)) or len(box) != 4
            or not all(map(_integer, box))):
        raise ValueError("局部选区须由四个整数像素坐标指定。")
    h, w = work.rgb.shape[:2]
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("局部选区须在原图内且宽高均大于零。")
    return (x0, y0, x1, y1)


def _figures(rgb, src, converter, options, smart_width):
    """Expose people without replacing the scenery behind them with white."""
    checkpoint(23, "分离选区中的人物与背景")
    grid = scene.grid(rgb)
    gray = cv2.cvtColor(grid, cv2.COLOR_RGB2GRAY).astype(np.float32)
    unmasked = replace(options, background=0)
    if converter == "people":
        faces = face.locate_group(grid)
        alpha = subject.group_foreground(grid, gray)
        # Reuse group exposure's refined silhouette, including distant people,
        # garments and carried objects. A missing matte yields all ones there.
        fields, refined = people._expose(grid, faces, options if alpha is not None else unmasked,
                                         foreground=alpha)
        if alpha is not None:
            alpha = refined
        elif faces:
            alpha = np.zeros_like(gray)
            for found in faces:
                x, y, fw, fh = found.box
                rect = np.s_[max(0, int(y-.25*fh)):int(y+1.25*fh)+1,
                             max(0, int(x-.25*fw)):int(x+1.25*fw)+1]
                box = x-rect[1].start, y-rect[0].start, fw, fh
                focus, _ = photo.attention(alpha[rect].shape, box, None)
                np.maximum(alpha[rect], focus, out=alpha[rect])
    else:
        box, points, _, others = portrait._region(grid, options.point)
        x, y, fw, fh = box
        if points is not None:
            alpha = subject.foreground(grid, gray, (x+.5*fw, y+.5*fh))
            if alpha is not None and others:
                alpha = separation.refine(grid, alpha, box, points, 1., others, 1.)
            # Keep hair extending beyond the face box. With no segmentation
            # model the measured facial area is still a reliable local guide.
            focus, _ = photo.attention(gray.shape, box, points)
            alpha = focus if alpha is None else np.maximum(alpha, focus)
        else:
            alpha = subject.group_foreground(grid, gray)
        fields = portrait._study(grid, box, points, unmasked)
    draft = photo.render(rgb, options, fields, {})
    patch = _finish(rgb, draft, options, converter, False, smart_width)
    marks = patch.lines[src].copy()
    if patch.cuts is not None:
        marks |= patch.cuts[src]
    if alpha is None:
        # No confident person or face. Allow local stroke corrections without
        # overwriting a street, wall or sky with an estimated subject fill.
        return patch, marks
    if alpha.shape != rgb.shape[:2]:
        alpha = cv2.resize(alpha, rgb.shape[1::-1])
    coverage = alpha[src]
    # A weaker fringe can carry a measured hair, fingertip or distant limb,
    # but cannot overwrite the background fill on its own.
    return patch, (coverage >= .48) | ((coverage >= .20) & marks)


def _convert(work, box, converter, detail):
    """Allow filters, segmentation and line repair to see beyond the selection."""
    h, w = work.rgb.shape[:2]
    x0, y0, x1, y1 = box
    p = work.params
    pad = max(40, 3*p["trace_limit"], round(.18*min(x1-x0, y1-y0)))
    left, top = max(0, x0-pad), max(0, y0-pad)
    right, bottom = min(w, x1+pad), min(h, y1+pad)
    point = None
    if p.get("point") is not None:
        x, y = p["point"][0]*(w-1), p["point"][1]*(h-1)
        if x0 <= x < x1 and y0 <= y < y1:
            point = ((x-left)/max(1, right-left-1), (y-top)/max(1, bottom-top-1))
    options = {k: p[k] for k in ("mode", "bias", "repair", "preset", "stroke", "denoise",
                                 "trace_limit", "smart_width")}
    # Auto polarity has already been resolved on the complete photograph.
    options.update(detail=detail, polarity=p["technique"], point=point,
                   background=p.get("background", 55))
    rgb = np.ascontiguousarray(work.rgb[top:bottom, left:right])
    src = np.s_[y0-top:y1-top, x0-left:x1-left]
    if converter in ("portrait", "people") and (x1-x0, y1-y0) != (w, h):
        smart_width = options.pop("smart_width")
        patch, figures = _figures(rgb, src, converter, Options(**options), smart_width)
        return patch, src, figures
    return prepare(rgb, converter=converter, **options), src, None


def _seam(cost):
    """Least-cost continuous path through a shallow strip, one depth per column."""
    depth, length = cost.shape
    steps = min(length, 1024)
    if steps < length:
        cost = cv2.resize(cost, (steps, depth), interpolation=cv2.INTER_AREA)
    # Prefer a short inset and penalize zigzags across thin linework.
    cost += np.linspace(0, .15, depth, dtype=np.float32)[:, None]
    previous = np.empty((steps, depth), np.int8)
    choices = np.full((3, depth), np.inf, np.float32)
    best = cost[:, 0]
    for i in range(1, steps):
        choices[0, 1:] = best[:-1]+.35
        choices[1] = best
        choices[2, :-1] = best[1:]+.35
        previous[i] = choices.argmin(axis=0)-1
        best = cost[:, i]+choices.min(axis=0)
    path = np.empty(steps, np.float32)
    pos = int(best.argmin())
    for i in range(steps-1, 0, -1):
        path[i] = pos
        pos += int(previous[i, pos])
    path[0] = pos
    return cv2.resize(path[None, :], (length, 1)).round().astype(np.int32)+1


def _ownership(work, patch, box, dest, src):
    """One binary seam for all layers avoids gray pixels and mismatched cuts."""
    x0, y0, x1, y1 = box
    h, w = work.rgb.shape[:2]
    use = np.ones((y1-y0, x1-x0), bool)
    depth = min(24, round(.055*min(use.shape)))
    if depth < 2:
        return use
    layers = [(work.lines, patch.lines)]
    if work.cuts is not None:
        layers.append((work.cuts, patch.cuts))
    layers.extend((mask, patch.masks[k]) for k, mask in work.masks.items())
    for axis, step, interior in ((0, 1, y0 > 0), (0, -1, y1 < h),
                                 (1, 1, x0 > 0), (1, -1, x1 < w)):
        if not interior:
            continue
        checkpoint()

        def strip(a):
            return a.swapaxes(0, axis)[::step][:depth+1]

        # Seek places where switching algorithms preserves both sides of a
        # stroke. If disagreement is unavoidable, follow a real source edge.
        region = strip(use)
        cost = np.zeros(region.shape, np.float32)
        for old, new in layers:
            cost += strip(old[dest]) != strip(new[src])
        rgb = strip(work.rgb[dest])
        gradient = cv2.absdiff(rgb[:-1], rgb[1:]).max(axis=2)
        cost = (cost[:-1]+cost[1:])*(1-np.minimum(gradient, 60).astype(np.float32)/80)
        offset = _seam(cost)
        region[:depth] &= np.arange(depth)[:, None] >= offset
    return use


def reprocess(work, box, converter, detail) -> Work:
    """Append a local edit. The source box is half-open, in original RGB pixels."""
    checkpoint()
    box = _validate(work, box, converter, detail)
    x0, y0, x1, y1 = box
    detail = int(detail)
    patch, src, figures = _convert(work, box, converter, detail)
    checkpoint(74, "衔接选区边缘")
    dest = np.s_[y0:y1, x0:x1]
    whole = (y1-y0, x1-x0) == work.lines.shape
    use = None if whole else _ownership(work, patch, box, dest, src)
    if figures is not None:
        use &= figures

    def merge(old, new):
        checkpoint()
        if whole or (old is None and new is None):
            return new
        result = old.copy() if old is not None else np.zeros(work.lines.shape, new.dtype)
        np.copyto(result[dest], new[src] if new is not None else False, where=use)
        return result

    masks = {k: merge(old, patch.masks[k]) for k, old in work.masks.items()}
    layers = {k: merge(getattr(work, k), getattr(patch, k)) for k in _LAYERS}
    params = deepcopy(work.params)
    params.setdefault("regions", []).append(
        {"box": list(box), "converter": converter, "detail": detail})
    for name, key in (("restored", "restored_pixels"), ("emphasis", "emphasized_pixels"),
                      ("deferred", "deferred_pixels")):
        layer = layers[name]
        params[key] = int(np.count_nonzero(layer)) if layer is not None else 0
    if layers["zones"] is not None:
        params["dark_fraction"] = float((layers["zones"] >= 128).mean())
    params.pop("deferred_strokes", None)
    params.pop("deferred_points", None)
    if whole:
        for key in ("deferred_strokes", "deferred_points"):
            if key in patch.params:
                params[key] = patch.params[key]
    elif layers["deferred"] is not None:
        checkpoint(80, "复核局部转换后的白线")
        stats = _deferred_points(layers["deferred"]) if params["deferred_pixels"] else (0, [])
        params["deferred_strokes"], params["deferred_points"] = stats
    checkpoint()
    return Work(rgb=work.rgb, masks=masks, params=params, **layers)


def replay(work, entries) -> Work:
    """Apply saved selections in order to an unedited conversion at the same size."""
    if not isinstance(entries, (list, tuple)):
        raise ValueError("局部转换记录须为列表。")
    for entry in entries:
        if not isinstance(entry, dict) or not {"box", "converter", "detail"} <= entry.keys():
            raise ValueError("局部转换记录缺少选区、算法或细节数值。")
        work = reprocess(work, entry["box"], entry["converter"], entry["detail"])
    return work
