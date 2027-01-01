"""Low-resolution trials and comparison against the independently generated draft."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import regions
from .converters import TECHNIQUES
from .pipeline import prepare
from .progress import checkpoint
from .storage import load_rgb


def trial_inputs(source, guide, options, longest=1200):
    """Prepare aligned inputs, scaling only the two source-pixel controls."""
    def shrink(a):
        if a is None or max(a.shape[:2]) <= longest:
            return a
        image = Image.fromarray(a)
        image.thumbnail((longest, longest), Image.Resampling.LANCZOS)
        return np.asarray(image)

    if not isinstance(source, np.ndarray):
        rgb, original = load_rgb(source, thumbnail=longest)
        w, h = original
    else:
        h, w = source.shape[:2]
        rgb = shrink(source)
    if guide is not None and guide.shape[:2] != (h, w):
        raise ValueError("外部线稿与原图像素尺寸不一致，请在 PS 中对齐后再导入。")

    scaled = dict(options, guide=shrink(guide), preset="studio")
    for k in ("trace_limit", "stroke"):
        scaled[k] = round(scaled[k]*min(1., longest/max(w, h)))
    return rgb, (w, h), scaled


def scaled_regions(entries, source_shape, target_shape):
    """Map half-open boxes between aligned drafts, keeping tiny regions in bounds."""
    h, w = source_shape[:2]
    th, tw = target_shape[:2]
    result = []
    for entry in entries:
        x0, y0, x1, y1 = entry["box"]
        left = min(tw-1, round(x0*tw/w))
        top = min(th-1, round(y0*th/h))
        right = max(left+1, round(x1*tw/w))
        bottom = max(top+1, round(y1*th/h))
        result.append(dict(entry, box=[left, top, right, bottom]))
    return result


def prepare_trial(rgb, options, entries=()):
    return regions.replay(prepare(rgb, **options), entries)


def compare_techniques(rgb, options, entries=()):
    """Keep only the six trial masks per technique, not three Work objects."""
    trials = {}
    for mode, title in TECHNIQUES.items():
        checkpoint(None, "试算" + title)
        trials[mode] = prepare_trial(rgb, dict(options, polarity=mode), entries).masks
    return trials


@dataclass
class TrialReview:
    key: str
    preview: np.ndarray
    changes: list
    total: int

    @classmethod
    def compare(cls, key, preview, final):
        # Only use the reduced mask to flag changes, never to paint a full-size
        # result. A local majority avoids flagging normal one-pixel edge shifts.
        h, w = preview.shape
        nh, nw = final.shape
        native = cv2.resize(final.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        delta = cv2.blur(native - preview, (5, 5))
        changes = []
        total = 0
        for direction, field in (("转黑", delta > .6), ("转白", delta < -.6)):
            checkpoint()
            _, labels, stats, _ = cv2.connectedComponentsWithStats(field.astype(np.uint8))
            ids = np.flatnonzero(stats[1:, 4] >= max(24, preview.size * .0001))+1
            total += len(ids)
            for i in ids[np.argsort(-stats[ids, 4])[:40]]:
                x, y, bw, bh, area = map(int, stats[i])
                # Centre on an actual changed pixel, even for a crescent.
                row = y + bh//2
                col = x + int(np.argmax(labels[row, x:x+bw] == i))
                changes.append((area, direction, (col+.5)*nw/w, (row+.5)*nh/h,
                                bw*nw/w, bh*nh/h))
        return cls(key, preview, sorted(changes, reverse=True)[:40], total)

    def reference(self, shape):
        return cv2.resize((~self.preview).astype(np.uint8)*255, shape[::-1],
                          interpolation=cv2.INTER_NEAREST_EXACT)
