"""Read-only geometric measurements and optional, separate tracing guides."""
from dataclasses import dataclass
import heapq
import math

import cv2
import numpy as np
from PIL import Image


@dataclass
class Route:
    points: np.ndarray
    length_mm: float
    ink: float
    area_mm2: float
    other_pieces: int


def local_width(mask, x, y):
    """Shortest through-pixel chord (px); a gap needs paper on both sides."""
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("请在画布内点测。")
    paper = bool(mask[y, x])
    best = math.inf
    for angle in np.arange(36) * math.pi / 36:
        dx, dy = math.cos(angle), math.sin(angle)
        norm = max(abs(dx), abs(dy))
        dx, dy = dx/norm, dy/norm
        # March along the dominant axis; count the centre pixel once.
        span = 1
        for sign in (-1, 1):
            reach = max(w, h)
            for d, pos, size in ((dx*sign, x, w), (dy*sign, y, h)):
                if abs(d) > 1e-10:
                    reach = min(reach, int(((size-.5-pos) if d > 0 else (pos+.5))/abs(d)))
            t = np.arange(1, reach+1) * sign
            xx = np.rint(x+t*dx).astype(int).clip(0, w-1)
            yy = np.rint(y+t*dy).astype(int).clip(0, h-1)
            hits = np.flatnonzero((mask[yy, xx] != 0) != paper)
            if not hits.size and not paper:
                break
            span += int(hits[0]) if hits.size else reach
        else:
            best = min(best, span/norm)
    return best if math.isfinite(best) else None


def _details(binary, scale):
    """Bound distance and contour workspace even on high-resolution scans."""
    step = max(1, math.ceil(math.sqrt(binary.size / 4_000_000)))
    small = np.ascontiguousarray(binary[::step, ::step])
    d = cv2.distanceTransform(np.pad(small, 2), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    samples = []
    for field in (d, d.T):
        r = field[2:-2]
        left, mid, right = r[:, 1:-3], r[:, 2:-2], r[:, 3:-1]
        rising = left < mid
        samples.append(2*mid[rising & (mid > right)] - 1)
        samples.append(2*mid[rising & (mid == right) & (right > r[:, 4:])])
    widths = np.concatenate(samples) * (scale*step)
    percentiles = np.percentile(widths, [10, 50, 90]) if widths.size else None
    # Avoid creating millions of individual Python contours on halftone noise.
    turns = None
    if cv2.connectedComponents(small)[0] + cv2.connectedComponents(1-small, connectivity=4)[0] < 30000:
        contours, _ = cv2.findContours(small, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        turns = 0
        for contour in contours:
            if len(contour) < 3:
                continue
            p = cv2.approxPolyDP(contour, 1.25, True).reshape(-1, 2).astype(float)
            if len(p) < 3:
                continue
            a, b = np.roll(p, 1, axis=0)-p, np.roll(p, -1, axis=0)-p
            turns += int(np.count_nonzero((a*b).sum(1) >
                         .5*np.sqrt((a*a).sum(1)*(b*b).sum(1))))
    return step, percentiles, turns


def _density(binary, scale):
    # Four-direction Crofton estimate, excluding edges of the canvas.
    h, w = binary.shape
    side = min(max(h, w), max(1, round(10/scale)))
    cells = np.zeros(((h+side-1)//side, (w+side-1)//side), float)
    for y in range(0, h, 512):
        row = binary[y:y+512]
        cost = np.zeros(row.shape, np.float32)
        cost[:, 1:] += row[:, 1:] != row[:, :-1]
        start = int(y == 0)
        prev = binary[y+start-1:y+len(row)-1]
        cost[start:] += row[start:] != prev
        cost[start:, 1:] += (row[start:, 1:] != prev[:, :-1]) * np.float32(2**-.5)
        cost[start:, :-1] += (row[start:, :-1] != prev[:, 1:]) * np.float32(2**-.5)
        totals = np.add.reduceat(cost, np.arange(0, w, side), axis=1, dtype=np.float64)
        np.add.at(cells, (np.arange(len(row))+y)//side, totals)
    cells *= math.pi/8 * scale
    cy, cx = np.unravel_index(cells.argmax(), cells.shape)
    return float(cells.sum()), (int(cx)*side, int(cy)*side, side), float(cells.max())/(side*scale)**2


class Geometry:
    def __init__(self, mask, width_mm):
        if mask.ndim != 2 or not mask.size or not math.isfinite(width_mm) or width_mm <= 0:
            raise ValueError("需要非空二维蒙版和有效的整图宽度。")
        self.scale = width_mm / mask.shape[1]
        self.binary = np.asarray(mask != 0, np.uint8)
        self.ratio = float(self.binary.mean())
        # Outside white is a single component. Dual connectivity avoids
        # counting a diagonal white escape as an enclosed hole.
        self.holes = cv2.connectedComponents(np.pad(1-self.binary, 1, constant_values=1),
                                             connectivity=8)[0]-2
        self.length, self.hotspot, self.density = _density(self.binary, self.scale)
        self.step, self.widths, self.turns = _details(self.binary, self.scale)
        n, self.labels = cv2.connectedComponents(self.binary, connectivity=4)
        self.areas = np.bincount(self.labels.ravel(), minlength=n)
        self.main = int(self.areas[1:].argmax())+1 if n > 1 else 0
        self.islands = max(0, n-2)
        self.paths = n-1 + self.holes
        self.areas[[0, self.main]] = 0
        k = min(500, self.islands)
        ids = np.argpartition(self.areas, -k)[-k:] if k else np.array([], int)
        self.largest = ids[np.argsort(-self.areas[ids])]

    def routes(self, rgb, island, thickness=1):
        """Multi-source search to the largest piece. Never writes to the mask."""
        if island <= 0 or island == self.main or island >= len(self.areas):
            return []
        # Keep the native grid for small local gaps on a large sheet.
        x, y, bw, bh = cv2.boundingRect((self.labels == island).view(np.uint8))
        margin = max(32, bw, bh)
        while True:
            x0, y0 = max(0, x-margin), max(0, y-margin)
            region = np.s_[y0:y+bh+margin, x0:x+bw+margin]
            if np.any(self.labels[region] == self.main):
                break
            margin *= 2
        labels_roi = self.labels[region]
        h, w = labels_roi.shape
        step = max(1, math.ceil(max(h, w)/256))
        rows, cols = (h+step-1)//step, (w+step-1)//step
        # Preserve actual endpoint pixels even for sub-grid islands. Pool the
        # darkest source sample so fine pencil strokes survive coarse search.
        starts, ends = {}, {}
        ink = np.zeros((rows, cols), np.float32)
        for y in range(0, h, step):
            strip = labels_roi[y:y+step]
            gray = cv2.cvtColor(rgb[region][y:y+step], cv2.COLOR_RGB2GRAY)
            ink[y//step] = 1-np.minimum.reduceat(gray.min(0), np.arange(0, w, step))/255
            for ident, nodes in ((island, starts), (self.main, ends)):
                hit = strip == ident
                x = np.flatnonzero(hit.any(0))
                if x.size:
                    x = x[np.r_[True, np.diff(x//step) != 0]]
                    for j, i in zip(x, hit[:, x].argmax(0)):
                        nodes[int(y//step*cols+j//step)] = (int(j), y+int(i))
        penalty = np.zeros_like(ink)
        choices = []
        for weight in (5, 0, 3, 2):
            cost = 1 + weight*(1-ink) + (penalty if weight in (3, 2) else 0)
            nodes = _path(cost, starts, ends)
            xy = [(min(w-1, i%cols*step+step//2), min(h-1, i//cols*step+step//2))
                  for i in nodes[1:-1]]
            points = np.array([starts[nodes[0]], *xy, ends[nodes[-1]]], np.int32)
            points += (x0, y0)
            grid = np.array([(i%cols, i//cols) for i in nodes], np.int32)
            cv2.polylines(penalty, [grid], False, 8, 3)
            if any(np.array_equal(points, r.points) for r in choices):
                continue
            x, y, bw, bh = cv2.boundingRect(points)
            pad = thickness+1
            box = np.s_[max(0, y-pad):y+bh+pad, max(0, x-pad):x+bw+pad]
            labels = self.labels[box]
            line = np.zeros(labels.shape, np.uint8)
            cv2.polylines(line, [points-(box[1].start, box[0].start)], False, 1, thickness, cv2.LINE_4)
            ids = np.unique(labels[line != 0])
            other = len(set(ids)-{0, island, self.main})
            added = (line != 0) & (labels == 0)
            pixels = rgb[box][added]
            support = 1-float(pixels.mean())/255 if pixels.size else 0
            length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            choices.append(Route(points, length*self.scale, support,
                                 len(pixels)*self.scale**2, other))
        return sorted(choices, key=lambda r: r.length_mm*(1+5*(1-r.ink)))

    def layer(self, route, thickness=1):
        """Full-canvas RGBA tracing layer; keep existing paper transparent."""
        alpha = np.zeros_like(self.binary)
        cv2.polylines(alpha, [route.points], False, 255, thickness, cv2.LINE_4)
        alpha[self.binary != 0] = 0
        image = Image.new("RGBA", self.binary.shape[::-1], (239, 65, 36, 0))
        image.putalpha(Image.fromarray(alpha))
        return image


def _path(cost, starts, ends):
    h, w = cost.shape
    values = cost.ravel().tolist()
    dist = [math.inf]*len(values)
    prev = [-1]*len(values)
    queue = [(0., i) for i in starts]
    heapq.heapify(queue)
    for i in starts:
        dist[i] = 0.
    while queue:
        score, i = heapq.heappop(queue)
        if score != dist[i]:
            continue
        if i in ends:
            path = []
            while i >= 0:
                path.append(i)
                i = prev[i]
            return path[::-1]
        y, x = divmod(i, w)
        for dy in range(max(-1, -y), min(2, h-y)):
            for dx in range(max(-1, -x), min(2, w-x)):
                j = i+dy*w+dx
                new = score + (1.41421356 if dx and dy else 1)*(1 if j in ends else values[j])
                if new < dist[j]:
                    dist[j], prev[j] = new, i
                    heapq.heappush(queue, (new, j))
