"""In-memory, source-bound revisions. No path, artwork or history is persisted."""
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .converters import ART_MODES, DEFAULT_CONVERTER, PHOTO_CATEGORIES


def source_name(params):
    if params["mode"] == "inspect":
        return "PS 成稿"
    key = params.get("converter", DEFAULT_CONVERTER)
    return "插画" if key == DEFAULT_CONVERTER else PHOTO_CATEGORIES.get(key, key)


@dataclass(eq=False)
class Revision:
    key: str
    params: dict
    shape: tuple
    bits: np.ndarray
    time: str
    favorite: bool

    def image(self):
        return (1-np.unpackbits(self.bits, axis=1, count=self.shape[1]))*255

    def title(self):
        p = self.params
        mode = {"auto": "自动", "hybrid": "混刻", "positive": "阳刻", "negative": "阴刻"}.get(
            p.get("polarity"), "")
        count = len(p.get("regions", ()))
        edits = f" · 局部 {count}" if count else ""
        return f"{'★ ' if self.favorite else ''}{self.time} {source_name(p)} {mode} · {self.key} · 净化 {p['denoise']}{edits}"

    def summary(self):
        p = self.params
        if p["mode"] == "inspect":
            return f"PS 成稿 · 阈值 {p['threshold']}，净化 {p['denoise']}"
        mode = {"balanced": "均衡", "clean": "简化", "fine": "精细", "scan": "铅笔"}.get(
            p["mode"], p["mode"])
        text = (f"{source_name(p)} · {mode}提线，细节 {p['detail']}，留黑 {p['bias']:+}，线宽 {p['stroke']:+} px，"
                f"智能 {p.get('smart_width', 0)}，追线 {p['trace_limit'] if p['repair'] else '关'}")
        if p.get("art_mode") in ART_MODES:
            text += f"，{ART_MODES[p['art_mode']]}"
        if "background" in p:
            text += f"，背景简化 {p['background']}%"
        info = p.get("converter_info", {})
        if p.get("converter") == "auto" and info.get("applied") in PHOTO_CATEGORIES:
            text += f"，采用{PHOTO_CATEGORIES[info['applied']]}"
        if p.get("regions"):
            text += f"，局部重算 {len(p['regions'])} 处"
        if p.get("point") is not None:
            x, y = p["point"]
            text += f"，指定中心 ({x:.0%}, {y:.0%})"
        return text


class History:
    def __init__(self):
        self.entries = []

    def save(self, work, key, favorite=False):
        mask = work.masks[key]
        params = {k:v for k,v in work.params.items() if k != "comparisons"}
        existing = next((e for e in self.entries if e.key == key and e.params == params), None)
        if existing is not None:
            self.entries.remove(existing)
            existing.favorite |= favorite
        else:
            existing = Revision(key, params, mask.shape, np.packbits(mask, axis=1),
                                datetime.now().strftime("%H:%M:%S"), favorite)
        self.entries.insert(0, existing)
        # At most 12 binary snapshots (60 MB at the 40 MP input limit).
        if len(self.entries) > 12:
            oldest = next((e for e in reversed(self.entries) if not e.favorite), None)
            self.entries.remove(oldest or existing)
        return existing in self.entries
