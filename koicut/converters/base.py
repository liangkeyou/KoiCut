"""The source-grid contract shared by independent conversion algorithms."""
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


TECHNIQUES = {"positive": "阳刻", "negative": "阴刻", "hybrid": "阴阳混刻"}
ART_MODES = {
    "mixed": "智能分区 · 人物与背景",
    "figure": "人物优先",
    "background": "背景优先",
    "structure": "仅优化纸片连接",
    "beta1": "智能分区 · beta.1",
    "legacy": "原版插画 · v2.0",
}
_CLASSIC = ("清透", "均衡", "浓墨")
SCHEMES = {"classic": _CLASSIC, "studio": _CLASSIC + ("精雕", "强对比", "自定义")}


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """Settings for one invocation. Image arrays are passed separately."""
    mode: str
    detail: int
    bias: int
    repair: bool
    preset: str
    stroke: int
    denoise: int
    polarity: str
    background: int
    point: tuple[float, float] | None
    trace_limit: int
    art_mode: str = "legacy"


@dataclass(slots=True, kw_only=True)
class Draft:
    """Owned working layers, before shared line emphasis and structural checks.

    Every mask uses True for retained paper. Lines are white incisions for
    negative work and black ink otherwise. Hybrid work adds a white cuts
    layer and uint8 zones (bit 7 = negative, low bits = detail priority).
    """
    technique: str
    lines: np.ndarray
    masks: dict[str, np.ndarray]
    cuts: np.ndarray | None = None
    zones: np.ndarray | None = None
    restored: np.ndarray | None = None
    deferred: np.ndarray | None = None
    uses_focus: bool = False
    metadata: dict = field(default_factory=dict)

    def validate(self, shape, options):
        """Check the layer layout without copying or rescanning large rasters."""
        if self.technique not in TECHNIQUES or options.polarity not in ("auto", self.technique):
            raise ValueError("转换器返回的刻法与请求不符。")
        if tuple(self.masks) != SCHEMES[options.preset]:
            raise ValueError("转换器返回的方案名称或顺序不符合预设。")
        mixed = self.technique == "hybrid"
        if (self.cuts is not None) != mixed or (self.zones is not None) != mixed:
            raise ValueError("混刻稿须同时提供白线和分区，单色稿不使用这两层。")

        def check(name, layer, dtype=np.bool_):
            if not isinstance(layer, np.ndarray) or layer.shape != shape or layer.dtype != dtype:
                raise ValueError(f"转换器返回的{name}尺寸或像素类型不正确。")

        check("线稿", self.lines)
        for name, mask in self.masks.items():
            check(name, mask)
        if mixed:
            check("白线", self.cuts)
            check("分区", self.zones, np.uint8)
        if self.restored is not None:
            check("追线", self.restored)
        if self.deferred is not None:
            check("跳过的白线", self.deferred)


# RGB input, optional aligned guide, settings. No GUI or filesystem dependency.
Converter = Callable[[np.ndarray, np.ndarray | None, Options], Draft]
