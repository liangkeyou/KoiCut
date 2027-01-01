"""Locate people in an overview and overlapping crops, locally."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np

from ..progress import checkpoint


MODEL = Path(__file__).resolve().parents[1] / "models" / "object_detection_nanodet_2022nov.onnx"
MODEL_SHA256 = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
_SIDE = 416
_MIN = .24


@dataclass(frozen=True, slots=True)
class Body:
    box: tuple[int, int, int, int]  # x, y, width, height on the working grid
    score: float


def _detector():
    weights = MODEL.read_bytes()
    if hashlib.sha256(weights).hexdigest() != MODEL_SHA256:
        raise OSError("NanoDet 模型校验失败。")
    return cv2.dnn.readNetFromONNX(np.frombuffer(weights, np.uint8))


def _input(rgb):
    h, w = rgb.shape[:2]
    scale = _SIDE/max(w, h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (_SIDE-rw)//2, (_SIDE-rh)//2
    view = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    block = np.zeros((_SIDE, _SIDE, 3), np.float32)
    block[top:top+rh, left:left+rw] = view[:, :, ::-1]
    block -= (103.53, 116.28, 123.675)
    block /= (57.375, 57.12, 58.395)
    return cv2.dnn.blobFromImage(block), (left, top, w/rw, h/rh)


def _decode(outputs, transform):
    """Join class and box heads by grid size. Layer order varies with OpenCV."""
    left, top, sx, sy = transform
    heads = {a.shape[1:]: a[0] for a in outputs}
    for stride in (8, 16, 32):
        n = _SIDE//stride
        classes, boxes = heads.get((n*n, 80)), heads.get((n*n, 32))
        if classes is None or boxes is None:
            raise ValueError("缺少 NanoDet 输出层")
        # COCO class zero is person. Decode only plausible person locations.
        candidates = np.flatnonzero(classes[:, 0] >= _MIN)
        indices = candidates[classes[candidates].argmax(axis=1) == 0]
        if not indices.size:
            continue
        logits = boxes[indices].reshape(-1, 4, 8)
        prob = np.exp(logits-logits.max(axis=2, keepdims=True))
        offsets = (prob @ np.arange(8, dtype=np.float32))/prob.sum(axis=2)*stride
        y, x = np.divmod(indices, n)
        x = x*stride+(stride-1)*.5-left
        y = y*stride+(stride-1)*.5-top
        coords = np.column_stack(((x-offsets[:, 0])*sx, (y-offsets[:, 1])*sy,
                                  (x+offsets[:, 2])*sx, (y+offsets[:, 3])*sy))
        for (x1, y1, x2, y2), score in zip(coords, classes[indices, 0]):
            yield x1, y1, x2, y2, float(score)


def _views(w, h):
    yield 0, 0, w, h
    # Limit work on panoramas and avoid splitting tiny inputs.
    side = max(256, round(.58*max(w, h)))
    if side >= max(w, h):
        return

    def tiles(length):
        if length <= 1.28*side:
            return [(0, length)]
        return [(0, side), (length-side, side)]

    for top, height in tiles(h):
        for left, width in tiles(w):
            yield left, top, width, height


def _locate(rgb, net):
    h, w = rgb.shape[:2]
    boxes, scores = [], []
    for left, top, width, height in _views(w, h):
        checkpoint()
        blob, transform = _input(rgb[top:top+height, left:left+width])
        net.setInput(blob)
        outputs = net.forward(net.getUnconnectedOutLayersNames())
        if not all(np.isfinite(a).all() for a in outputs):
            raise ValueError("NanoDet 输出无效")
        for x1, y1, x2, y2, score in _decode(outputs, transform):
            # Avoid clipped duplicates at interior seams.
            if ((left and x1 < 2) or (top and y1 < 2) or
                    (left+width < w and x2 > width-2) or
                    (top+height < h and y2 > height-2)):
                continue
            x, y = max(0, round(x1)), max(0, round(y1))
            bw, bh = min(width, round(x2))-x, min(height, round(y2))-y
            if bw < 6 or bh < max(14, .024*min(h, w)):
                continue
            boxes.append((left+x, top+y, bw, bh))
            scores.append(score)
    keep = cv2.dnn.NMSBoxes(boxes, scores, _MIN, .47)
    return tuple(Body(boxes[i], scores[i]) for i in keep[:128])


def locate(rgb):
    try:
        return _locate(rgb, _detector())
    except (OSError, cv2.error, ValueError):
        return ()


def self_test():
    if _locate(np.full((192, 240, 3), 135, np.uint8), _detector()):
        raise RuntimeError("NanoDet 在空白图中检测到人物。")
