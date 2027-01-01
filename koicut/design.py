"""Region-based paper cuts. Masks use True for black ink."""

import cv2
import numpy as np
from .progress import checkpoint


def _regions(lines):
    # Seal short breaks for the flood only. Four-connected paper cannot
    # escape through diagonal strokes, even at a single pixel width.
    radius = max(1, min(3, round(min(lines.shape) / 900)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1,) * 2)
    walls = cv2.morphologyEx(lines.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    paper = 1 - walls
    paper[lines] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    inside = np.ones(count, dtype=bool)
    inside[0] = False
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        inside[edge] = False
    return labels, inside, stats


def _wash_boundary(gray, lines, labels, inside):
    """Find small leaks in nearly closed dark washes, for flood filling only.

    Reduction can leave a short gap in a silhouette. A candidate boundary
    must follow the light side of a real tonal edge near an existing stroke.
    Do not close intentional swaths of open paper or paint this boundary.
    """
    exterior = ~inside
    exterior[0] = False
    paper = exterior[labels]
    dark = (gray < 140).view(np.uint8)
    minimum = max(128, lines.size // 1000)
    if cv2.countNonZero(paper & dark) < minimum:
        return None
    checkpoint()
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    gap = (cv2.dilate(dark, np.ones((3, 3), np.uint8)) != dark) & paper
    gap &= cv2.dilate(lines.view(np.uint8), np.ones((9, 9), np.uint8)) != 0
    if not gap.any():
        return None
    cells = (paper & ~gap).view(np.uint8)
    count, groups, stats, _ = cv2.connectedComponentsWithStats(cells, connectivity=4)
    valid = stats[:, 4] >= minimum
    valid[0] = False
    for edge in (groups[0], groups[-1], groups[:, 0], groups[:, -1]):
        valid[edge] = False
    if not valid.any():
        return None
    # Require an overwhelmingly dark interior and at least 98% of the
    # perimeter already closed by the original stroke grid.
    bright = (cells != 0) & (dark == 0)
    valid &= np.bincount(groups[bright], minlength=count) <= .05*stats[:, 4]
    rim = (cells != 0) & (cv2.erode(cells, cross) == 0)
    near = rim & (cv2.dilate(gap.view(np.uint8), cross) != 0)
    contact = np.bincount(groups[near], minlength=count)
    valid &= (contact > 0) & (contact <= .02*np.bincount(groups[rim], minlength=count))
    if valid.any():
        return gap & (cv2.dilate(valid[groups].view(np.uint8), cross) != 0)


def _neighbors(labels, count):
    """Unique cell pairs facing each other across one horizontal/vertical wall."""
    pairs = []
    limit = max(12, min(96, round(max(labels.shape) / 40)))
    for view in (labels, labels.T):
        # Bound transition arrays even on a dense screen pattern.
        step = max(1, 500000 // view.shape[1])
        for start in range(0, len(view), step):
            rows = view[start:start + step]
            walls = np.pad(rows == 0, ((0, 0), (1, 1)))
            y, x = np.nonzero(walls[:, 1:] != walls[:, :-1])
            left, right = x[::2], x[1::2]
            valid = (left > 0) & (right < rows.shape[1]) & (right - left <= limit)
            y = y[::2][valid]
            a, b = rows[y, left[valid] - 1], rows[y, right[valid]]
            different = a != b
            a, b = a[different], b[different]
            pairs.append(np.unique(np.minimum(a, b).astype(np.int64) * count
                                   + np.maximum(a, b)))
    return np.divmod(np.unique(np.concatenate(pairs)), count)


def _context(labels, inside, stats, color, tone, score):
    """Identify enclosed accents and pool adjacent, nearly identical pigments."""
    a, b = _neighbors(labels, len(inside))
    valid = inside[a] & inside[b]
    a, b = a[valid], b[valid]
    child, parent = np.r_[a, b], np.r_[b, a]
    x, y, w, h, area = stats.T
    nested = ((x[child] > x[parent]) & (y[child] > y[parent])
              & ((x + w)[child] < (x + w)[parent])
              & ((y + h)[child] < (y + h)[parent]))
    negative = np.zeros_like(inside)
    negative[child[nested & (tone[child] >= tone[parent] + 20)]] = True

    # One hop only: no propagation along a gradient. Include the cell itself
    # so isolated matching pairs receive exactly the same decision.
    # Exclude containment in both directions from pigment pooling.
    related = nested[:len(a)] | nested[len(a):]
    similar = (~np.r_[related, related] & ~negative[child] & ~negative[parent]
               & (np.max(np.abs(color[child] - color[parent]), axis=1) <= 14)
               & (np.abs(score[child] - score[parent]) <= 22))
    i, j = child[similar], parent[similar]
    weight = np.sqrt(area)
    sums = np.bincount(i, weights=score[j] * weight[j], minlength=len(area))
    weights = np.bincount(i, weights=weight[j], minlength=len(area))
    pooled = (score * weight + sums) / np.maximum(1, weight + weights)
    # Neighboring color fields, even where they are separated by thick ink.
    counts = np.bincount(child, minlength=len(area))
    total = np.bincount(child, weights=tone[parent], minlength=len(area))
    adjacent = np.divide(total, counts, out=tone.copy(), where=counts > 0)
    return negative, pooled, adjacent


def designs(rgb: np.ndarray, lines: np.ndarray, bias=0, preset="classic", *,
            stabilize=False) -> dict[str, np.ndarray]:
    """Return three nested classic masks or five fixed studio studies and a custom mask.

    Positive bias adds ink. Exterior paper and source strokes are invariant.
    """
    if (lines.ndim != 2 or not lines.size or rgb.shape != (*lines.shape, 3)
            or rgb.dtype != np.uint8 or lines.dtype != np.bool_):
        raise ValueError("Expected HxWx3 uint8 RGB and matching HxW bool lines")

    if preset not in ("classic", "studio"):
        raise ValueError(f"unknown preset: {preset}")
    levels = (("清透", 97), ("均衡", 140), ("浓墨", 181))
    names = [name for name, _ in levels]
    studio = preset == "studio"
    if studio:
        names.extend(("精雕", "强对比", "自定义"))
    labels, inside, stats = _regions(lines)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if stabilize:
        virtual = _wash_boundary(gray, lines, labels, inside)
        if virtual is not None:
            labels, inside, stats = _regions(lines | virtual)
            del virtual
    if not inside.any():
        return {name: lines.copy() for name in names}

    # A single reduction per feature, rather than one image scan per cell.
    area = stats[:, cv2.CC_STAT_AREA]
    divisor = np.maximum(area, 1)

    def mean(feature):
        # bincount promotes both arrays to 64 bits; cap temporary storage.
        total = np.zeros(len(inside))
        step = max(1, 1000000 // lines.shape[1])
        for start in range(0, len(lines), step):
            checkpoint()
            strip = slice(start, start + step)
            total += np.bincount(labels[strip].ravel(), weights=feature[strip].ravel(),
                                 minlength=len(inside))
        return (total / divisor).astype(np.float32)

    color = np.column_stack([mean(rgb[..., i]) for i in range(3)])
    tone = color @ np.array([.299, .587, .114], np.float32)
    # Compare each cell with its neighborhood at illustration scale.
    # Slightly favor saturated pigments over equally bright neutral paper.
    size = max(9, round(min(lines.shape) / 12) | 1)
    surround = mean(cv2.blur(gray, (size, size)))
    chroma = np.ptp(color, axis=1) * 255 / np.maximum(1, color.max(axis=1))
    # Large enclosed washes often change their boundary slightly on reduction.
    # On these cells prioritise the pigment itself over the colour of a
    # neighbouring sheet. Keep the full local adjustment for small accents.
    # A continuous transition avoids another size-dependent decision boundary.
    context = 0.32 * np.clip(surround - tone, -80, 80) + 0.08 * chroma
    coverage = np.clip(area / max(64., .004 * lines.size), 0, 1)
    score = tone - context * (1 - .8 * coverage)
    # Prefer open paper for large ambiguous mid-tones. This margin falls
    # away for genuine shadows and tiny details, leaving them responsive.
    score += 4 * coverage * np.clip(1 - np.abs(tone - 140)/35, 0, 1)

    # Keep tiny counters in filigree open unless distinctly dark. Retain
    # bright in-cell reflections even when the enclosing pigment is black.
    small = max(9, lines.size / 80000)
    score += 65 * np.maximum(0, 1 - area / small)
    # A frame can enclose the background. Protect expansive washes, including
    # dark ones matching the paper outside the frame.
    h, w = lines.shape
    border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    matches = np.max(np.abs(color - np.median(border, axis=0)), axis=1) <= 16
    wide = stats[:, cv2.CC_STAT_WIDTH] >= .8 * w
    tall = stats[:, cv2.CC_STAT_HEIGHT] >= .8 * h
    backdrop = (wide & tall & (area > .24 * lines.size)
                & ((matches & (tone >= 55)) | (tone >= 115)))
    inside &= (tone < 222) & ~backdrop
    negative, pooled, adjacent = _context(labels, inside, stats, color, tone, score)
    inside &= ~negative
    highlight = gray >= np.clip(tone + 45, 85, 245).astype(np.uint8)[labels]
    bias = float(np.clip(bias, -30, 30))
    result = {}

    def render(name, selected, light=highlight):
        checkpoint()
        fill = (inside & selected)[labels]
        fill[light] = False
        fill |= lines
        result[name] = fill

    for name, cutoff in levels:
        render(name, pooled <= cutoff + (0 if studio else bias))
    if studio:
        # Preserve fine counters and shallow highlights in a dark wash.
        fine_light = gray >= np.clip(tone + 23, 50, 245).astype(np.uint8)[labels]
        counter = (area <= max(36, lines.size / 20000)) & (tone > 65)
        broad = (area >= .015 * lines.size) & (tone > 105)
        render("精雕", (score <= 140) & ~counter & ~broad, fine_light)
        # Emphasize local value separation, including saturated shadow masses.
        reference = .35 * surround + .65 * adjacent
        contrast = tone + .9 * np.clip(tone - reference, -65, 65) - .32 * chroma
        render("强对比", (contrast <= 133) & ((area >= small) | (tone < 65)))
        render("自定义", pooled <= 140 + bias)
    return result
