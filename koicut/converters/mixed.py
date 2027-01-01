"""Local photo routing and spatial blending before black/white thresholding."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import (architecture, bodies, bridges, diagonal, face, fragments, habitat,
               nature, people, photo, portrait, reinforce, scene, subject)
from .base import Draft, Options
from ..progress import checkpoint, stage


@dataclass(slots=True)
class _Layout:
    grid: np.ndarray
    faces: tuple
    human: np.ndarray
    buildings: np.ndarray
    sky: np.ndarray
    ratio: float
    recommended: str


def _ramp(value, low, high):
    t = np.clip((value-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def _subject(rgb, gray, faces):
    alpha = subject.group_foreground(rgb, gray)
    if alpha is None:
        return np.zeros_like(gray)
    # Water, tree trunks and shadows can resemble backlit silhouettes.
    # Ask for independent body evidence in faceless frames.
    if not faces:
        if (alpha > .6).mean() < .0015:
            return np.zeros_like(gray)
        support = np.zeros_like(gray)
        for found in bodies.locate(rgb):
            x, y, w, h = found.box
            if found.score < .40 or (alpha[y:y+h, x:x+w] > .45).mean() < .09:
                continue
            # Let hands and bags extend past the detection, but discount
            # unrelated shapes like the entire ridge beneath a hiker.
            left, top = max(0, x-w//2), max(0, y-h//3)
            window = support[top:y+h+h//3+1, left:x+w+w//2+1]
            yy, xx = np.ogrid[:window.shape[0], :window.shape[1]]
            dx = np.abs((xx.astype(np.float32)+left-x)/w-.5)
            dy = np.abs((yy.astype(np.float32)+top-y)/h-.5)
            weight = (1.-_ramp(dx, .52, .98))*(1.-_ramp(dy, .5, .79))
            np.maximum(window, weight, out=window)
        alpha *= support
    return _ramp(alpha, .12, .86)


def _analyze(rgb):
    grid = scene.grid(rgb)
    gray = cv2.cvtColor(grid, cv2.COLOR_RGB2GRAY).astype(np.float32)
    checkpoint(21, "识别人脸、人物轮廓和背景")
    faces = face.locate_group(grid)
    with stage(22, 23):
        human = _subject(grid, gray, faces)
    checkpoint(24, "区分建筑、自然景物和天空")
    built, sky = habitat.analyze(grid)
    # Exclude people from both counts so a striped shirt cannot vote for a city.
    bg = 1.-human
    ratio = float((bg*built).mean()/max(.001, (bg*(1.-sky)).mean()))
    occupied = float(human.mean())
    strong = float(((built > .8) & (human < .5)).mean())
    sizes = sorted((f.box[2]/min(gray.shape) for f in faces), reverse=True)
    size = sizes[0] if sizes else 0.
    single = size > 0 and (len(sizes) == 1 or sizes[1] < size*.42)
    # Check for visible context outside a portrait or group.
    width = max(5, round(min(gray.shape)*.009) | 1)
    texture = np.abs(gray-cv2.blur(gray, (width, width))) > 7.
    context = float((bg*texture).mean())
    if single and (size >= .30 or (size >= .19 and (occupied >= .45 or context < .035))):
        choice = "portrait"
    elif occupied >= .5 or (occupied >= .07 and context < .016 and ratio < .21):
        choice = "people"
    elif occupied >= .015 or size >= .06 or (occupied >= .003 and faces):
        choice = "mixed"
    elif ratio >= .42:
        choice = "architecture"
    elif ratio >= .18 or strong >= .055:
        choice = "mixed"
    else:
        choice = "nature"
    return _Layout(grid, faces, human, built, sky, ratio, choice)


def _heads(plan):
    """Use portrait exposures on large faces, group exposures on tiny ones."""
    h, w = plan.human.shape
    for found in sorted(plan.faces, key=lambda f: f.box[2], reverse=True)[:12]:
        x, y, fw, fh = found.box
        if fw < 36:
            break
        left, top = max(0, int(x-.55*fw)), max(0, int(y-.55*fh))
        right, bottom = min(w, int(x+1.55*fw)+1), min(h, int(y+1.55*fh)+1)
        box = (x-left, y-top, fw, fh)
        pts = found.landmarks-np.array((left, top), np.float32)
        focus, _ = photo.attention((bottom-top, right-left), box, pts)
        focus *= min(1., (fw-28.)/36.)
        yield np.s_[top:bottom, left:right], box, pts, focus


def _shares(plan):
    heads = np.zeros_like(plan.human)
    for rect, _, _, focus in _heads(plan):
        heads[rect] += focus*(1.-heads[rect])
    bg = (1.-plan.human)*(1.-heads)
    return {"portrait": float(heads.mean()), "people": float((plan.human*(1.-heads)).mean()),
            "architecture": float((bg*plan.buildings).mean()), "sky": float((bg*plan.sky).mean()),
            "nature": float((bg*np.maximum(0., 1.-plan.sky-plan.buildings)).mean())}


def _info(plan, applied):
    return dict(recommended=plan.recommended, applied=applied, faces=len(plan.faces),
                shares=_shares(plan))


def recommend(rgb: np.ndarray) -> dict:
    """Analyze a photo locally, without constructing a Work or storing the pixels."""
    plan = _analyze(rgb)
    return _info(plan, plan.recommended)


def _mix(fields, other, weight):
    """Blend score, relief, edges and detail priority on one pixel grid."""
    for target, source in zip(fields, other[:4]):
        if source.dtype == np.uint8:
            source = (source & 127).astype(np.float32)
        if source.shape != target.shape:
            source = cv2.resize(source, target.shape[::-1], interpolation=cv2.INTER_CUBIC)
        target += weight*(source-target)


def _background(plan, options):
    # Long rooflines, horizons and reflections cross region boundaries.
    grid, built = plan.grid, plan.buildings
    urban = plan.ratio >= .74 and (built < .15).mean() < .08
    rural = plan.ratio < .035 and (built > .65).mean() < .002
    first = architecture if urban else nature
    with stage(25, 30):
        tone, local, edge, zone, _ = first._study(grid, options)
    fields = tone, local, edge, (zone & 127).astype(np.float32)
    if not (urban or rural):
        with stage(31, 35):
            city = architecture._study(grid, options)
        # Extend the prevailing exposure into untextured sky to avoid white
        # halos directly above a night skyline.
        city_weight = _ramp(built, .07, .82)
        city_weight += (1.-city_weight)*plan.sky*_ramp(plan.ratio, .2, .5)
        # A global exposure difference must not draw an artificial contour
        # just above the rooftops in a dense skyline.
        upper = np.linspace(1., 0., len(grid), dtype=np.float32)[:, None]
        skyline = _ramp(plan.ratio, .30, .55)*_ramp(upper, .27, .60)
        city_weight += (1.-city_weight)*skyline
        _mix(fields, city, city_weight)
    calm = plan.sky*(options.background/100.)
    local *= 1.-.78*calm
    edge *= 1.-.54*calm
    return fields


def _silhouette(grid, alpha, figures):
    """A nearly unlit figure against a bright sky should remain a silhouette."""
    gray = cv2.cvtColor(grid, cv2.COLOR_RGB2GRAY)
    core = gray[alpha > .7]
    if core.size < 32:
        return
    level = float(np.percentile(core, 80))
    strength = _ramp(float(gray.mean())-level, 24., 86.)*(1.-_ramp(level, 22., 76.))
    if strength > 0:
        weight = (1.-_ramp(gray.astype(np.float32), level, level+44.))*strength
        figures[0][:] += weight*np.minimum(-78.-figures[0], 0.)
        figures[2][:] -= weight*np.maximum(0., figures[2])


def _quiet_edges(fields, alpha, options):
    """Suppress small competing marks just outside a figure, retaining planes."""
    if not options.background:
        return
    span = min(alpha.shape)
    size = max(7, round(span*.047) | 1)
    nearby = cv2.blur(alpha, (size, size))
    weight = _ramp(nearby, .03, .4)*(1.-alpha)*min(1., options.background/72.)
    # A selected detail point always takes precedence over simplification.
    if options.point is not None:
        weight *= 1.-scene.focus_at(alpha.shape, options.point)
    tone, local, edge, _ = fields
    tone += (photo.blur(tone, max(1.2, span*.0035))-tone)*weight*.72
    local *= 1.-weight*.7
    edge *= 1.-weight*.68


def _compose(rgb, plan, options):
    # Reduce competing background texture when people are prominent.
    simplify = _ramp(float(plan.human.mean()), .025, .21)*(options.background/100.)
    scenery = replace(options,
                      background=round(options.background+(100-options.background)*.56*simplify),
                      detail=round(options.detail*(1.-.36*simplify)))
    fields = _background(plan, scenery)
    segmented = bool(plan.human.max() > .25)
    if segmented:
        with stage(36, 39):
            figures, alpha = people._expose(plan.grid, plan.faces, options, foreground=plan.human)
        plan.human = np.clip(alpha, 0., 1.)
        _silhouette(plan.grid, plan.human, figures)
        _quiet_edges(fields, plan.human, options)
        _mix(fields, figures, plan.human)
        del figures, alpha
    checkpoint(40, "融合衣物、五官与周围景物")
    head_options = replace(options, background=0, point=None)
    with stage(41, 41):
        for rect, box, pts, weight in _heads(plan):
            checkpoint()
            head = portrait._study(plan.grid[rect], box, pts, head_options)
            _mix(tuple(field[rect] for field in fields), head, weight)
    tone, local, edge, priority = fields
    zones = np.rint(np.clip(priority, 0., 127.)).astype(np.uint8)
    zones[tone < -22.] |= 128
    info = _info(plan, "mixed")
    urban = plan.ratio >= .12
    del fields, priority
    draft = photo.render(rgb, options, (tone, local, edge, zones, segmented), info)
    fragments.simplify(rgb, draft, options)
    if urban:
        diagonal.refine(rgb, draft, options)
        reinforce.refine(rgb, draft, options)
        bridges.refine(rgb, draft, options)
    return draft


def auto(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    plan = _analyze(rgb)
    if plan.recommended == "mixed":
        return _compose(rgb, plan, options)
    converter = {"portrait": portrait, "people": people, "architecture": architecture,
                 "nature": nature}[plan.recommended]
    info = _info(plan, plan.recommended)
    del plan
    draft = converter.convert(rgb, guide, options)
    draft.metadata.update(info)
    return draft


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    photo.validate(guide, options)
    return _compose(rgb, _analyze(rgb), options)
