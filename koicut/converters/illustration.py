"""Illustration-specific technique selection, line extraction and region filling."""
import cv2
import numpy as np

from . import artblend, artcontour, artfigure, artlinks, artpaper, artprint, photo
from .base import Draft, Options
from ..continuity import Trace
from ..denoise import clean, smooth
from ..design import designs
from ..hybrid import mix
from ..intaglio import carve, dark_scene, _screen_pitch
from ..lines import extract
from ..progress import checkpoint


def _automatic(rgb, pitch, artwork):
    """Choose from global tones and two-sided relief at a common scale."""
    if dark_scene(rgb, pitch):
        return "negative"
    if not artwork or pitch or min(rgb.shape[:2]) < 128:
        return "positive"
    thumb = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    # Printed borders can dominate the rim in a dark scene. Require texture
    # and substantial light areas inside the frame, not just a white margin.
    detail = cv2.subtract(gray, cv2.blur(gray, (9, 9)), dtype=cv2.CV_16S)
    inner = gray[24:-24, 24:-24]
    if (gray.mean() < 120 and np.mean(inner < 100) > .55
            and np.mean(inner > 155) > .12 and np.mean(detail > 35) > .035):
        return "negative"
    # A dense ornament has many dark AND light strokes across both kinds of
    # ground. Avoid treating neutral screens or binary line art as mixed cuts.
    if np.mean(detail > 35) > .13 and np.mean(detail < -35) > .13:
        field = cv2.blur(gray, (21, 21))
        if (np.mean(field > 130) > .1 and np.mean(field < 120) > .1
                and np.mean(np.ptp(thumb, axis=2) > 18) > .12):
            return "hybrid"
    return "positive"


def convert(rgb: np.ndarray, guide: np.ndarray | None, options: Options) -> Draft:
    """Run only the stages specific to drawn or scanned artwork."""
    trace = Trace(options.trace_limit if options.repair else 0)
    pitch = (_screen_pitch(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
             if options.denoise >= 2 and options.polarity != "positive" else 0)
    technique = options.polarity
    if technique == "auto":
        technique = _automatic(rgb, pitch, guide is None and options.mode != "scan")

    artwork = guide is None and options.mode != "scan"
    spatial = artwork and options.art_mode in ("figure", "background", "mixed", "beta1")
    base = rgb
    study = artblend.Study(base, None, {})
    if spatial:
        photo.validate(guide, options)
        if not pitch and options.denoise >= 2 and options.art_mode != "figure":
            checkpoint(21, "检查斜向印刷网点")
            if not artblend._is_line_art(rgb):
                base = artprint.suppress(rgb)
        study = artblend.study(base, options, pitch)
        if base is not rgb:
            study.metadata["descreened"] = True

    checkpoint(30, "提取笔迹与分区轮廓")
    cuts = zones = None
    if technique == "hybrid":
        if not 0 <= options.background <= 100 or (options.point is not None and
                (len(options.point) != 2 or not all(0 <= v <= 1 for v in options.point))):
            raise ValueError("请检查背景简化程度和主体坐标。")
        lines, cuts, zones, masks = mix(
            study.image, options.mode, options.detail, options.bias, options.repair, guide, options.stroke,
            options.denoise, options.preset, pitch, options.background, options.point, trace,
            priority=study.priority)
    elif technique == "negative":
        lines, masks = carve(
            study.image, options.mode, options.detail, options.bias, options.repair, guide, options.stroke,
            options.denoise, options.preset, pitch, trace)
    else:
        lines, masks = _positive(base, guide, options, trace, study.image)

    draft = Draft(technique=technique, lines=lines, masks=masks, cuts=cuts, zones=zones,
                  restored=trace.added, deferred=trace.deferred,
                  uses_focus=spatial,
                  metadata={"screen_pitch": pitch if technique != "positive" else 0, **study.metadata})
    if (study.accents is not None and technique == "positive"
            and options.denoise == 2 and not options.stroke):
        draft.metadata["glints"] = artfigure.reopen_glints(
            rgb, study.accents, draft, legacy=options.art_mode == "beta1")
    if spatial and options.art_mode != "beta1":
        emphasized = artcontour.refine(base, draft, study.priority, study.accents, options)
        if emphasized:
            draft.metadata["contour_px"] = emphasized
    del study, base
    if options.art_mode != "legacy" and artwork:
        joins = artpaper.refine(rgb, draft, options)
        if joins:
            if options.art_mode != "beta1":
                added = artlinks.refine(rgb, draft, options)
                for key, pixels in added.items():
                    joins[key] += pixels
                draft.metadata["large_joins_px"] = added
            draft.metadata["joins_px"] = joins
        elif options.art_mode == "structure":
            draft.metadata["art_note"] = "纸片连接暂停。请检查修补、追线跨度、净化和线宽。"
    return draft


def _positive(rgb, guide, options, trace, adjusted):
    source = rgb if guide is None else guide
    line_mode = options.mode if guide is None else "scan"
    walls = extract(source, line_mode, options.detail, options.repair,
                    grain=options.denoise == 2 and guide is None)
    lines = walls
    if adjusted is not rgb:
        # A two-pixel change can close the entire skirt or sky. Keep original
        # cell boundaries and pigment measurements, adjust only the pen marks.
        checkpoint(38, "分离笔迹细节与大块填色")
        lines = extract(adjusted, line_mode, options.detail, options.repair,
                        grain=options.denoise == 2)
    if options.denoise == 3:
        # Heavy mode: reject texture that disappears at the coarser scale.
        filtered = smooth(source)
        coarse = extract(filtered, line_mode, options.detail, options.repair)
        support = cv2.dilate(coarse.astype(np.uint8), np.ones((5, 5), np.uint8))
        lines = lines & (support != 0)
    checkpoint(44, "净化碎点与追踪断线")
    lines = clean(lines, options.denoise)
    traced = trace.apply(lines, source)
    if options.stroke:
        # Explicit user-controlled operation; no implicit line growth or joining.
        side = 2*abs(options.stroke)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        op = cv2.dilate if options.stroke > 0 else cv2.erode
        if trace.limit:
            traced = op(traced.astype(np.uint8), kernel).astype(bool)
        lines = op(lines.astype(np.uint8), kernel).astype(bool)
        walls = op(walls.astype(np.uint8), kernel).astype(bool)
    # Freeze the original cell boundaries: removing a two-pixel speck before
    # flood fill could otherwise completely change the chosen color of a skirt.
    checkpoint(56, "生成黑白方案")
    variants = designs(rgb, walls, options.bias, options.preset,
                       stabilize=guide is None and options.mode != "scan")
    if options.denoise or adjusted is not rgb:
        for key, mask in variants.items():
            checkpoint()
            variants[key] = clean((mask & ~walls) | lines, options.denoise, fill_only=True) | lines
    if trace.limit:
        # Evaluate trace candidates after cleanup. Closing a small gap must
        # not let a second cleanup pass silently erase a previously open dot.
        lines = trace.apply_ink(lines, traced, variants)
    return lines, variants
