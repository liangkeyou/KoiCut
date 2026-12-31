"""Core operations shared by the desktop app and repeatable offline tests."""
from dataclasses import dataclass

import cv2
import numpy as np

from .design import designs
from .continuity import Trace
from .denoise import clean, smooth
from .intaglio import carve, dark_scene, _screen_pitch
from .hybrid import mix
from .lines import extract
from .structure import analyze


@dataclass
class Work:
    rgb: np.ndarray
    lines: np.ndarray | None
    masks: dict
    params: dict
    cuts: np.ndarray | None = None
    zones: np.ndarray | None = None
    restored: np.ndarray | None = None

    def check(self, selected, width, reference):
        mask = self.masks[selected]
        overlay, data = analyze(mask, width, reference, self.restored)
        data.update(self.params, selected=selected, width_mm=width, reference_mm=reference,
                    ink_fraction=float(mask.mean()), resolution_px=list(mask.shape[::-1]))
        return overlay, data


def prepare(rgb, mode="balanced", detail=50, bias=0, repair=True, guide=None,
            preset="classic", threshold=128, stroke=0, denoise=0, polarity="positive",
            background=55, point=None, trace_limit=10):
    if denoise not in (0, 1, 2, 3):
        raise ValueError("净化档位应为 0 至 3。")
    if mode == "inspect":
        mask = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < threshold
        masks = {"原稿": mask}
        if denoise:
            masks["净化稿"] = clean(mask, denoise)
        return Work(rgb, None, masks, {"mode": mode, "threshold": threshold, "denoise": denoise})
    if guide is not None and guide.shape != rgb.shape:
        raise ValueError("外部线稿与原图像素尺寸不一致，请在 PS 中对齐后再导入。")
    if polarity not in ("positive", "negative", "auto", "hybrid"):
        raise ValueError("未知刻制方式")
    if not isinstance(stroke, int) or abs(stroke) > 5:
        raise ValueError("线宽调节应为 -5 至 +5 的整数。")
    if not isinstance(trace_limit, int) or not 0 <= trace_limit <= 24:
        raise ValueError("追线跨度应为 0 至 24 的整数。")
    trace = Trace(trace_limit if repair else 0)
    pitch = (_screen_pitch(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
             if denoise >= 2 and polarity != "positive" else 0)
    negative = polarity == "negative" or (polarity == "auto" and dark_scene(rgb, pitch))
    params = dict(mode=mode, detail=detail, bias=bias, repair=repair,
                  stroke=stroke, denoise=denoise, preset=preset, external=guide is not None,
                  polarity=polarity, negative=negative, screen_pitch=pitch if negative else 0,
                  trace_limit=trace_limit)
    def finish(lines, masks, cuts=None, zones=None):
        restored = trace.added
        if restored is not None:
            restored &= lines if cuts is None else lines | cuts
        params["restored_pixels"] = int(np.count_nonzero(restored)) if restored is not None else 0
        return Work(rgb, lines, masks, params, cuts, zones, restored)
    if polarity == "hybrid":
        if not 0 <= background <= 100 or (point is not None and
                (len(point) != 2 or not all(0 <= v <= 1 for v in point))):
            raise ValueError("请检查背景简化程度和主体坐标。")
        ink, cuts, zones, variants = mix(rgb, mode, detail, bias, repair, guide, stroke,
                                         denoise, preset, pitch, background, point, trace)
        params.update(background=background, point=point, screen_pitch=pitch,
                      dark_fraction=float((zones >= 128).mean()))
        return finish(ink, variants, cuts, zones)
    if negative:
        cuts, variants = carve(rgb, mode, detail, bias, repair, guide, stroke, denoise, preset, pitch, trace)
        return finish(cuts, variants)
    source = rgb if guide is None else guide
    line_mode = mode if guide is None else "scan"
    walls = extract(source, line_mode, detail, repair)
    lines = walls
    if denoise == 3:
        # Heavy mode: reject texture that disappears at the coarser scale.
        filtered = smooth(source)
        coarse = extract(filtered, line_mode, detail, repair)
        support = cv2.dilate(coarse.astype(np.uint8), np.ones((5, 5), np.uint8))
        lines = walls & (support != 0)
    lines = clean(lines, denoise)
    lines = trace.apply(lines, source)
    if stroke:
        # Explicit user-controlled operation; no implicit line growth or joining.
        side = 2*abs(stroke)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        op = cv2.dilate if stroke > 0 else cv2.erode
        lines = op(lines.astype(np.uint8), kernel).astype(bool)
        walls = op(walls.astype(np.uint8), kernel).astype(bool)
    # Freeze the original cell boundaries: removing a two-pixel speck before
    # flood fill could otherwise completely change the chosen color of a skirt.
    variants = designs(rgb, walls, bias, preset)
    if denoise or trace.limit:
        for key, mask in variants.items():
            variants[key] = clean((mask & ~walls) | lines, denoise, fill_only=True) | lines
    return finish(lines, variants)
