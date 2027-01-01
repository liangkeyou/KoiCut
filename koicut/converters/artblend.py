"""Blend continuous cues from drawn subjects and their surroundings on one grid."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import artback, artdepth, artfigure, photo, scene
from ..progress import checkpoint, stage


@dataclass(slots=True)
class Study:
    image: np.ndarray
    priority: np.ndarray | None
    metadata: dict
    accents: np.ndarray | None = None


def _adjust(rgb, delta):
    """Apply one signed luminance correction to the full-resolution pigments."""
    # Preserve channel differences away from saturation. Encode the bounded
    # signed delta before scaling up to 40 MP.
    shift = np.rint(np.clip(delta, -36., 36.)).astype(np.int16)
    if not np.any(shift):
        return rgb
    h, w = rgb.shape[:2]
    field = (shift+128).astype(np.uint8)
    if field.shape != (h, w):
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    result = np.empty_like(rgb)
    chunk = max(1, 500_000//w)
    for y in range(0, h, chunk):
        checkpoint()
        band = slice(y, y+chunk)
        adjusted = rgb[band]+(field[band, :, None].astype(np.int16)-128)
        result[band] = np.clip(adjusted, 0, 255)
    return result


def _is_line_art(rgb):
    # Sample the original: downsampling thin ink produces gray washes.
    h, w = rgb.shape[:2]
    small = rgb[::max(1, h//620), ::max(1, w//620)]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if np.ptp(gray) < 6:
        return True
    return ((np.ptp(small, axis=2) > 10).mean() < .001
            and ((gray > 15) & (gray < 240)).mean() < .035)


def study(rgb, options, pitch):
    """Use a single continuous image for both lines and fills."""
    if pitch:
        return Study(rgb, None, {"art_note": "检测到印刷网点，保留去网处理和纸片连接。"})
    if min(rgb.shape[:2]) < 48 or _is_line_art(rgb):
        return Study(rgb, None, {"art_note": "小图或线稿保留原版提线。"})
    grid = scene.grid(rgb)
    h, w = grid.shape[:2]
    focus = scene.focus_at((h, w), options.point)
    mode = options.art_mode
    delta = np.zeros((h, w), np.float32)
    protect = focus
    accents = None
    info = {}
    if mode != "background":
        checkpoint(22, "检查插画人物轮廓和五官笔触")
        with stage(23, 24):
            analyze = artfigure.analyze_legacy if mode == "beta1" else artfigure.analyze
            figure, features, count = analyze(grid, options.point)
            if features.max() > .72:
                accents = (features > .72).view(np.uint8)
            protect = np.maximum(focus, np.maximum(figure, features))
            delta = artfigure.detail_delta(grid, figure, features, options)
        info.update(art_faces=int(count), figure_weight=float(figure.mean()))
    if mode != "figure":
        checkpoint(25, "区分建筑纹饰、自然纹理和留白")
        with stage(26, 27):
            built, texture, sky = artback.analyze(grid)
            context = artback.detail_delta(grid, built, texture, sky, options)
            if mode != "beta1":
                context += artdepth.detail_delta(grid, built, texture, sky, protect, options)
        # Cover the pen edge just beyond a silhouette, with a continuous
        # transition. Never draw a line at an inferred zone boundary.
        radius = max(1., min(h, w)/260.)
        soft = np.clip(photo.blur(protect, radius), 0., 1.)
        weight = 1.-np.maximum(protect, soft)
        delta += context*weight
        info.update(geometry_weight=float((built*weight).mean()),
                    texture_weight=float((texture*weight).mean()))
    checkpoint(28, "合并分区细节，保留原画色块")
    if options.point is not None and mode == "background":
        gray = cv2.cvtColor(grid, cv2.COLOR_RGB2GRAY).astype(np.float32)
        detail = gray-photo.blur(gray, max(1., min(h, w)/700.))
        delta += focus*np.clip(detail*(options.detail/125.), -14., 14.)
    adjusted = _adjust(rgb, delta)
    priority = np.rint(np.clip(protect, 0., 1.)*127).astype(np.uint8)
    return Study(adjusted, priority, info, accents)
