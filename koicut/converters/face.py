"""Locate a portrait subject and side faces locally, without identifying anyone."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np

from ..progress import checkpoint


MODEL = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2026may.onnx"
MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
_MIN_SCORE = .78
_SIDE_SCORE = .52
_SCALES = (320, 640)


@dataclass(frozen=True, slots=True)
class Face:
    box: tuple[float, float, float, float]
    # YuNet order: subject's right and left eye, nose tip, right and left lip.
    landmarks: np.ndarray
    score: float
    others: tuple["Face", ...] = ()


def _detector():
    # The buffer overload also works under non-ASCII installation paths.
    model = MODEL.read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        raise OSError("YuNet 模型校验失败。")
    return cv2.FaceDetectorYN.create("onnx", model, b"", (_SCALES[0],)*2, _SIDE_SCORE, .3, 1000)


def self_test():
    """Load the real weights and exercise both shapes without a user photo."""
    detector = _detector()
    blank = np.full((413, 259, 3), 137, np.uint8)
    for side in _SCALES:
        if list(_detect(detector, blank, side)):
            raise RuntimeError("YuNet 在空白图中错误地定位到人脸。")


def _detect(detector, rgb, side, minimum=_MIN_SCORE):
    """Letterbox on the detector's 32-pixel grid, then invert the transform."""
    h, w = rgb.shape[:2]
    scale = (side - 32) / max(h, w)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    width, height = (rw+63)//32*32, (rh+63)//32*32
    left, top = (width-rw)//2, (height-rh)//2
    block = np.zeros((height, width, 3), np.uint8)
    small = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    block[top:top+rh, left:left+rw] = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    detector.setInputSize((width, height))
    _, rows = detector.detect(block)
    if rows is None:
        return
    sx, sy = w/rw, h/rh
    for row in rows:
        if not np.isfinite(row).all() or row[14] < minimum:
            continue
        x, y, bw, bh = map(float, row[:4])
        x, y = (x-left)*sx, (y-top)*sy
        x2, y2 = min(w, x+bw*sx), min(h, y+bh*sy)
        x, y = max(0., x), max(0., y)
        if x2-x < 8 or y2-y < 8:
            continue
        points = (row[4:14].reshape(5, 2) - (left, top)) * (sx, sy)
        points = points.clip((0, 0), (w-1, h-1)).astype(np.float32)
        yield Face((x, y, x2-x, y2-y), points, float(row[14]))


def _choose(faces, w, h, point):
    if not faces:
        return None
    # Consolidate both scales so a click cannot favour a less accurate box
    # for the same subject simply because the estimated centre moved a bit.
    keep = cv2.dnn.NMSBoxes([face.box for face in faces], [face.score for face in faces],
                            _MIN_SCORE, .45)
    px, py = point if point is not None else (.5, .5)

    def priority(face):
        x, y, bw, bh = face.box
        dx, dy = x+bw/2-px*w, y+bh/2-py*h
        if point is not None:
            return -(dx*dx + dy*dy)
        return bw*bh*face.score**2 / (1 + 4*((dx/w)**2 + (dy/h)**2))

    return max((faces[i] for i in keep), key=priority, default=None)


def _side_faces(selected, groups):
    """Consolidate both passes; weak detections need independent scale support."""
    def overlap(a, b):
        x, y, w, h = a.box
        u, v, s, t = b.box
        area = max(0., min(x+w, u+s)-max(x, u))*max(0., min(y+h, v+t)-max(y, v))
        return area / min(w*h, s*t)

    candidates = []
    for group in groups:
        for f in group:
            if overlap(f, selected) > .42:
                continue
            if f.score >= _MIN_SCORE or (f.score >= .63 and any(
                    other is not group and any(overlap(f, g) >= .60 for g in other)
                    for other in groups)):
                candidates.append(f)
    accepted = []
    for f in sorted(candidates, key=lambda f: -f.score):
        if not any(overlap(f, g) > .42 for g in accepted):
            accepted.append(f)
    return tuple(accepted)


def locate_group(rgb: np.ndarray) -> tuple[Face, ...]:
    """Keep distinct faces across the frame, including small faces in a line-up."""
    h, w = rgb.shape[:2]
    if min(h, w) < 12:
        return ()
    try:
        detector = _detector()
        found = []
        for side in (640, 1088):
            checkpoint()
            found.extend(_detect(detector, rgb, side))
        if not found:
            return ()
        keep = cv2.dnn.NMSBoxes([f.box for f in found], [f.score for f in found],
                                _MIN_SCORE, .35)
        # Tiny faces in a distant crowd are unreliable exposure references.
        minimum = max(10., .018*min(h, w), .22*max(f.box[2] for f in found))
        return tuple(found[i] for i in keep if found[i].box[2] >= minimum)[:48]
    except (OSError, cv2.error):
        return ()


def locate(rgb: np.ndarray, point=None) -> Face | None:
    """Return the selected face in source pixels, or None if unavailable.

    A point is a normalized (x, y) user selection. In its absence prefer a
    large, central face. The smaller pass also covers tightly cropped heads.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 8:
        return None
    try:
        detector = _detector()
        groups = []
        for side in _SCALES:
            checkpoint()
            groups.append(list(_detect(detector, rgb, side, _SIDE_SCORE)))
        # Keep the original threshold and ordering for selecting the subject.
        faces = [f for group in groups for f in group if f.score >= _MIN_SCORE]
        selected = _choose(faces, w, h, point)
        if selected is None:
            return None
        return Face(selected.box, selected.landmarks, selected.score, _side_faces(selected, groups))
    except (OSError, cv2.error):
        return None
