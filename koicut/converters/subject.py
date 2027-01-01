"""Offline soft foreground confidence for portrait tone and detail control."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from . import crowd, distant
from ..progress import checkpoint


MODEL = Path(__file__).resolve().parents[1] / "models" / "human_segmentation_pphumanseg_2023mar.onnx"
MODEL_SHA256 = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"


def _network():
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        return None
    return cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))


def _confidence(rgb, net=None):
    """The PP-HumanSeg network expects RGB values in [-1, 1]."""
    if net is None:
        net = _network()
    if net is None:
        return None
    small = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
    net.setInput(cv2.dnn.blobFromImage(small, 1/127.5, mean=(127.5,)*3))
    return net.forward()[0, 1]


def self_test():
    field = _confidence(np.full((96, 144, 3), 180, np.uint8))
    if field is None or field.shape != (192, 192) or not np.isfinite(field).all():
        raise RuntimeError("人像分区模型校验或推理失败。")


def foreground(rgb, gray, centre):
    """Refine the low-res soft map against the image, never use it as a cut."""
    try:
        prob = _confidence(rgb)
    except (OSError, cv2.error):
        return None
    if prob is None or not np.isfinite(prob).all():
        return None
    h, w = gray.shape
    cx, cy = centre
    # A missed subject must not be erased by a confident background prediction.
    if prob[int(np.clip(cy*192/h, 0, 191)), int(np.clip(cx*192/w, 0, 191))] < .45:
        return None
    checkpoint()
    return _refine(cv2.resize(prob, (w, h)), gray)


def _refine(field, gray, span=None):
    h, w = gray.shape
    # Refine the soft transition near hair and shoulders with a guided filter.
    span = span or max(5, round(max(h, w)/46) | 1)

    def mean(a):
        return cv2.blur(a, (span, span))

    level = mean(gray)
    alpha = mean(field)
    variance = np.maximum(0, mean(gray*gray) - level*level)
    slope = (mean(field*gray) - alpha*level) / (variance + 52)
    return np.clip(mean(slope)*gray + mean(alpha-slope*level), 0, 1)


def _windows(w, h):
    """Cover a line-up with overlapping views close to standing-person proportions."""
    yield 0, w
    width = max(96, round(h*.68))
    if w < width*1.26:
        return
    count = min(10, 1+int(np.ceil((w-width)/(.63*width))))
    width = max(width, int(np.ceil(w/(.68*count))))
    for left in np.linspace(0, w-width, count).round().astype(int):
        yield int(left), int(left)+width


def _gaps(rgb, alpha):
    """Recover narrow spaces between limbs only with matching background colour."""
    h, w = alpha.shape
    reach = max(3, round(min(h, w)*.105))
    kernel = np.ones((1, reach+1), np.uint8)
    left = cv2.dilate(alpha, kernel, anchor=(reach, 0))
    right = cv2.dilate(alpha, kernel, anchor=(0, 0))
    valley = np.clip((np.minimum(left, right)-alpha-.07)*6, 0, 1)
    # Sample nearby background along the same row, excluding the person.
    bg = np.clip((.23-alpha)*8, 0, 1)
    window = (4*reach+1, max(3, reach//8 | 1))
    support = cv2.blur(bg, window)
    diff = np.zeros_like(alpha)
    for channel in range(3):
        colour = rgb[:, :, channel]
        ref = cv2.blur(colour*bg, window)/np.maximum(.01, support)
        np.maximum(diff, np.abs(colour-ref), out=diff)
    match = np.clip((36-diff)/24, 0, 1)*np.clip((support-.045)*10, 0, 1)
    return alpha*(1-valley*match)


def group_foreground(rgb, gray):
    """Use the union of supported people, feathering artificial window edges."""
    h, w = gray.shape
    if min(h, w) < 12:
        return None
    field = np.zeros_like(gray)
    for left, right in _windows(w, h):
        checkpoint()
        try:
            prob = _confidence(rgb[:, left:right])
        except (OSError, cv2.error):
            return None
        if prob is None or not np.isfinite(prob).all():
            return None
        width = right-left
        window = cv2.resize(prob, (width, h))
        border = max(1, width//6)
        ramp = np.linspace(0, 1, border, dtype=np.float32)
        if left:
            window[:, :border] *= ramp
        if right < w:
            window[:, -border:] *= ramp[::-1]
        target = field[:, left:right]
        np.maximum(target, window, out=target)
    alpha = _refine(field, gray)
    coverage = (alpha > .72).mean()
    uncertain = coverage < .015 or (field > .60).mean() < .018 or (field > .80).mean() < .008
    if uncertain or coverage < .04:
        closer = distant.recover(rgb, field, _confidence)
        if closer is None and uncertain:
            alpha = None
        if closer is not None:
            # Keep the smoothing radius below the size of a distant limb.
            detail = _refine(closer, gray, span=max(5, round(min(h, w)/100) | 1))
            alpha = detail if uncertain else np.maximum(alpha, detail)
    if coverage < .105 or (w > 2*h and coverage < .23):
        checkpoint(33, "按人物大小补查远景中的同伴")
        # A net is mutable. Reuse it only within this conversion's local crops.
        local_net = None

        def predict(crop):
            nonlocal local_net
            if local_net is None:
                local_net = _network()
            return _confidence(crop, local_net) if local_net is not None else None

        extra = crowd.supplement(rgb, alpha, field, predict)
        if extra is not None:
            span = max(3, round(min(h, w)/145) | 1)
            detail = _refine(extra, gray, span)
            alpha = detail if alpha is None else np.maximum(alpha, detail)
    return _gaps(rgb, alpha) if alpha is not None else None
