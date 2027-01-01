"""Public conversion entry point, independent of the selected source algorithm."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .converters import ART_MODES, DEFAULT_CONVERTER, SCHEMES, TECHNIQUES, Draft, Options, get_converter
from .denoise import clean
from .progress import checkpoint
from .structure import analyze
from .weight import emphasize


@dataclass
class Work:
    rgb: np.ndarray
    lines: np.ndarray | None
    masks: dict
    params: dict
    cuts: np.ndarray | None = None
    zones: np.ndarray | None = None
    restored: np.ndarray | None = None
    emphasis: np.ndarray | None = None
    deferred: np.ndarray | None = None

    def check(self, selected, width, reference):
        mask = self.masks[selected]
        overlay, data = analyze(mask, width, reference, self.restored)
        data.update(self.params, selected=selected, width_mm=width, reference_mm=reference,
                    ink_fraction=float(mask.mean()), resolution_px=list(mask.shape[::-1]))
        return overlay, data


def _inspect(rgb, threshold, denoise):
    """Recheck finished paper without reinterpreting it as source artwork."""
    mask = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < threshold
    masks = {"原稿": mask}
    if denoise:
        masks["净化稿"] = clean(mask, denoise)
    return Work(rgb, None, masks, {"mode": "inspect", "threshold": threshold, "denoise": denoise})


def _deferred_points(deferred):
    count, groups, stats, _ = cv2.connectedComponentsWithStats(
        deferred.astype(np.uint8), connectivity=8)
    points = []
    for i in np.argsort(-stats[1:, 4])[:300]+1:
        x, y, w, h, area = map(int, stats[i])
        # Use an actual pixel on the path, even on curved strokes.
        row = y+h//2
        col = x + int(np.argmax(groups[row, x:x+w] == i))
        points.append([col, row, area])
    return count-1, points


def _finish(rgb, draft: Draft, options: Options, converter, external, smart_width):
    checkpoint(68, "保护间隙与细节")
    draft.validate(rgb.shape[:2], options)
    negative = draft.technique == "negative"
    params = asdict(options)
    if converter != DEFAULT_CONVERTER:
        del params["art_mode"]
    params.update(converter=converter, technique=draft.technique, negative=negative,
                  external=external, smart_width=smart_width)
    if draft.zones is not None:
        params["dark_fraction"] = float((draft.zones >= 128).mean())
    elif not draft.uses_focus:
        del params["background"], params["point"]

    restored = draft.restored
    if restored is not None:
        restored &= draft.lines if draft.cuts is None else draft.lines | draft.cuts
    added = None
    if smart_width and not external:
        added = emphasize(rgb, draft.lines, draft.masks, smart_width, negative,
                          draft.cuts, draft.zones)
    params["restored_pixels"] = int(np.count_nonzero(restored)) if restored is not None else 0
    params["emphasized_pixels"] = int(added.sum()) if added is not None else 0
    params["deferred_pixels"] = int(np.count_nonzero(draft.deferred)) if draft.deferred is not None else 0
    if draft.deferred is not None:
        params["deferred_strokes"], params["deferred_points"] = _deferred_points(draft.deferred)
    # Keep the legacy report field. Other algorithm-specific measurements
    # cannot replace shared options, physical dimensions or structure counts.
    info = draft.metadata.copy()
    if "screen_pitch" in info:
        params["screen_pitch"] = info.pop("screen_pitch")
    if info:
        params["converter_info"] = info
    return Work(rgb, draft.lines, draft.masks, params, draft.cuts, draft.zones,
                restored, added, draft.deferred)


def prepare(rgb, mode="balanced", detail=50, bias=0, repair=True, guide=None,
            preset="classic", threshold=128, stroke=0, denoise=0, polarity="positive",
            background=55, point=None, trace_limit=10, smart_width=0, *,
            converter=DEFAULT_CONVERTER, art_mode="legacy"):
    """Convert RGB pixels using a named algorithm, or inspect a finished mask.

    The keyword-only converter selects a source algorithm. Polarity specifies
    the cutting technique within it. Existing calls keep the v2.0 algorithm.
    Use art_mode="mixed" for spatially adaptive illustration processing.
    """
    checkpoint(20, "分析明暗与图像纹理")
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise ValueError("需要非空的 8 位 RGB 图像。")
    if smart_width not in (0, 1, 2, 3):
        raise ValueError("智能线宽档位应为 0 至 3。")
    if denoise not in (0, 1, 2, 3):
        raise ValueError("净化档位应为 0 至 3。")
    if mode == "inspect":
        return _inspect(rgb, threshold, denoise)
    convert = get_converter(converter)
    if guide is not None and (not isinstance(guide, np.ndarray) or guide.dtype != np.uint8
                              or guide.shape != rgb.shape):
        raise ValueError("外部线稿须为与原图同尺寸的 8 位 RGB 图像，请在 PS 中对齐后再导入。")
    if preset not in SCHEMES:
        raise ValueError("未知方案预设。")
    if polarity != "auto" and polarity not in TECHNIQUES:
        raise ValueError("未知刻制方式")
    if not isinstance(art_mode, str) or art_mode not in ART_MODES:
        raise ValueError("未知的插画处理方式。")
    if converter != DEFAULT_CONVERTER and art_mode != "legacy":
        raise ValueError("插画处理方式只适用于插画来源。")
    if not isinstance(stroke, int) or abs(stroke) > 5:
        raise ValueError("线宽调节应为 -5 至 +5 的整数。")
    if not isinstance(trace_limit, int) or not 0 <= trace_limit <= 24:
        raise ValueError("追线跨度应为 0 至 24 的整数。")
    options = Options(mode=mode, detail=detail, bias=bias, repair=repair, preset=preset,
                      stroke=stroke, denoise=denoise, polarity=polarity, background=background,
                      point=point, trace_limit=trace_limit, art_mode=art_mode)
    draft = convert(rgb, guide, options)
    return _finish(rgb, draft, options, converter, guide is not None, smart_width)
