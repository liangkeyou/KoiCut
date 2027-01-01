"""Built-in conversion algorithms, explicitly imported for portable builds."""
from . import architecture, illustration, mixed, nature, people, portrait
from .base import ART_MODES, Converter, Draft, Options, SCHEMES, TECHNIQUES


DEFAULT_CONVERTER = "illustration"
PHOTO_CATEGORIES = {
    "auto": "自动识别",
    "mixed": "混合场景",
    "portrait": "写实人像",
    "people": "全身与多人",
    "nature": "自然风景",
    "architecture": "建筑与城市",
}

_CONVERTERS: dict[str, Converter] = {
    "auto": mixed.auto,
    "mixed": mixed.convert,
    "illustration": illustration.convert,
    "portrait": portrait.convert,
    "people": people.convert,
    "nature": nature.convert,
    "architecture": architecture.convert,
}


def get_converter(key: str) -> Converter:
    try:
        return _CONVERTERS[key]
    except (KeyError, TypeError):
        raise ValueError(f"未知的转换算法：{key}") from None
