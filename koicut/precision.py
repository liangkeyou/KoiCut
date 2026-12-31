"""Geometry-constrained output. Coordinates are pixel edges, not pixel centres."""
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath

from .progress import checkpoint


SHEETS = {"A4": (210, 297), "A3": (297, 420), "A2": (420, 594)}
_STRIP_PIXELS = 2_000_000


def fitted_width(shape, sheet, margin=8):
    """Fit inside an oriented sheet without rounding beyond the margins."""
    h, w = shape
    a, b = SHEETS[sheet]
    if w > h:
        a, b = b, a
    return math.floor(min(a - margin * 2, (b - margin * 2) * w / h) * 100) / 100


def target_size(shape, width_mm, mode, custom=0):
    h, w = shape[:2]
    if mode in (2, 4, 8):
        width = w*mode
    elif mode in (300, 600, 1200):
        width = max(w, round(width_mm*mode/25.4))
    elif mode == -1:
        width = custom
    else:
        width = w
    if width < w:
        raise ValueError("自定义宽度不能小于源图宽度。")
    size = width, round(h*width/w)
    if max(size) > 30000 or size[0]*size[1] > 160_000_000:
        raise ValueError("增强副本超过 1.6 亿像素或长边 30000 px。请降低倍率或仅导出矢量。")
    return size


def _loops(mask):
    """Chain directed unit edges clockwise around ink. Turn right at point contacts."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    stride = w+1
    starts, directions = [], []
    total = 0
    for direction, (dy, dx, offset) in enumerate((
            (0, 1, 0), (1, 2, 1), (2, 1, stride+1), (1, 0, stride))):
        checkpoint()
        boundary = mask & ~padded[dy:dy+h, dx:dx+w]
        total += int(boundary.sum())
        if total > 4_000_000:
            raise ValueError("边界超过 400 万像素段，请先净化网点或减少碎片。")
        y, x = np.nonzero(boundary)
        starts.append((y*stride+x+offset).astype(np.int32))
        directions.append(np.full(len(x), direction, np.int8))
    if not total:
        return
    start = np.concatenate(starts)
    d = np.concatenate(directions)
    end = start + np.array([1, stride, -1, -stride], np.int32)[d]
    order = start.argsort()
    sorted_start = start[order]
    k = np.searchsorted(sorted_start, end)
    alt = np.minimum(k+1, total-1)
    double = (alt != k) & (sorted_start[alt] == end)
    choose = double & (d[order[alt]] == ((d+1) % 4))
    k[choose] = alt[choose]
    nxt = order[k]
    # Straight runs need no intermediate vertices.
    turn = d[nxt] != d
    if turn.sum() > 900_000:
        raise ValueError("拐点超过 90 万，请降低细节或先净化网点。")
    seen = bytearray(total)
    links = nxt.tolist()
    del starts, directions, start, d, order, sorted_start, k, alt, choose, nxt, padded, boundary
    remaining = total
    for first in np.flatnonzero(turn):
        if seen[first]:
            continue
        current = int(first)
        loop = []
        while not seen[current]:
            remaining -= 1
            if remaining % 8192 == 0:
                checkpoint()
            seen[current] = 1
            if turn[current]:
                loop.append(current)
            current = links[current]
        if current != first:
            raise ValueError("轮廓未闭合，已停止矢量导出。")
        ids = np.asarray(loop)
        yield np.column_stack((end[ids] % stride, end[ids] // stride)), double[ids]


def _curves(points, contacts, gray, tolerance):
    """Replace only stair turns in disjoint half-pixel squares."""
    prev = np.roll(points, 1, axis=0)-points
    after = np.roll(points, -1, axis=0)-points
    before_len = np.abs(prev).sum(axis=1)
    after_len = np.abs(after).sum(axis=1)
    turn = prev[:, 0]*after[:, 1]-prev[:, 1]*after[:, 0]
    # Alternating turns are steps. Protect genuine corners, tips and counters.
    stair = ((before_len <= 2) & (turn*np.roll(turn, 1) < 0)
             | (after_len <= 2) & (turn*np.roll(turn, -1) < 0))
    sharp = ((before_len == 1) & (turn*np.roll(turn, 1) > 0)
             | (after_len == 1) & (turn*np.roll(turn, -1) > 0))
    can = stair & ~sharp & ~contacts
    if len(points) <= 4:
        can[:] = False
    # Optional original-image evidence modulates rounding, never shifts a
    # whole segment. Grey antialiased samples support stronger smoothing.
    weight = np.ones(len(points))
    if gray is not None:
        h, w = gray.shape
        x, y = points.T
        x0, y0 = (x-1).clip(0, w-1), (y-1).clip(0, h-1)
        x1, y1 = x.clip(0, w-1), y.clip(0, h-1)
        patch = np.stack((gray[y0, x0], gray[y0, x1], gray[y1, x0], gray[y1, x1]))
        # Subpixel edge support: compare the four original samples with
        # a bounded bicubic reconstruction at the corner between the samples.
        lo, hi = patch.min(0), patch.max(0)
        sample = gray[y0, x0].copy()
        for start in range(0, len(points), 16000):
            checkpoint()
            sl = slice(start, start+16000)
            sub = (points[sl].astype(np.float32)-.5).reshape(-1, 1, 2)
            sample[sl] = cv2.remap(gray, sub, None, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE).ravel()
        reconstructed = np.clip(sample, lo, hi)
        balance = (.5*patch.mean(0)+.5*reconstructed-lo)/np.maximum(1, hi-lo)
        weight = .78 + .22*(1-abs(2*balance-1))
    # Midpoint distance = sqrt(2) * (.25 + .5*.45) * trim.
    trim = np.minimum(.5, tolerance/(np.sqrt(2)*.475))*weight*can
    a = prev/before_len[:, None]*trim[:, None]
    b = after/after_len[:, None]*trim[:, None]
    return points+a, points+.45*(a+b), points+b, trim


def _fit_steps(points, trim, tolerance, entry, control, exit_):
    """Fit alternating stair runs with chains of monotone cubic S bends.

    In local coordinates each step is (0,0), (a,0), (a,h), (a+b,h).
    Both coordinates of the cubic are monotone: the x derivative divided
    by three has Bernstein coefficients a+d, -2d, b+d, d <= min(a,b).
    Thus two ordered witnesses within tolerance of the inner corners
    certify *both* directed distances on the entire continuous step:
    project onto each edge, using its witness for any uncovered end.
    The search grid only selects witnesses; it never samples for safety.
    """
    edges = np.roll(points, -1, axis=0)-points
    lengths = np.abs(edges).sum(1)
    before = np.roll(edges, 1, axis=0)
    signs = np.sign(before[:, 0]*edges[:, 1]-before[:, 1]*edges[:, 0])
    # Preserve extrema, including both shoulders of a notch or thin bridge.
    locked = ((signs == np.roll(signs, 1)) | (signs == np.roll(signs, -1))
              | ((lengths >= 2) & (np.roll(lengths, 1) >= 2)))
    trim[locked] = 0
    entry[locked] = points[locked]
    eligible = (trim > 0) & (np.roll(trim, -1) > 0)
    candidates = np.flatnonzero(eligible)
    selected = np.zeros(len(points), bool)
    deviation = 0.
    if not len(candidates):
        return selected, deviation
    # Prefer spanning the short riser; start at a run boundary to avoid
    # leaving two unpaired corners across the cyclic seam.
    order = np.roll(eligible, 1)[candidates].astype(int) + 2*lengths[candidates]
    candidates = candidates[order.argsort(kind="stable")]
    t = np.linspace(.04, .46, 43)
    u = 3*t*(1-t)**2
    v = 3*t*t*(1-t)
    for start in range(0, len(candidates), 2048):
        checkpoint()
        ids = candidates[start:start+2048]
        js = (ids+1) % len(points)
        a = np.minimum(lengths[ids-1]*.5, 3.)
        b = np.minimum(lengths[js]*.5, 3.)
        h = lengths[ids]
        # Use the flattest passing bend first. Adjacent equal steps share
        # their endpoint and tangent. Never consume more than half a run.
        choice = np.full(len(ids), -1)
        errors = np.zeros(len(ids))
        handles = ((0., .30), (0., .20), (.25, .10), (.6, 0.), (1., 0.))
        for index, (reach, tilt) in enumerate(handles):
            d = reach*np.minimum(a, b)
            y = h[:, None]*(t**3+v+tilt*(u-v))
            def bound(left, right):
                x = (right[:, None]*t**3 - left[:, None]*(1-t)**3
                     + d[:, None]*(u-v))
                return np.min(x*x+y*y, axis=1)
            err = np.sqrt(np.maximum(bound(a, b), bound(b, a)))
            passed = (choice < 0) & (err <= tolerance-1e-6)
            choice[passed] = index
            errors[passed] = err[passed]
            if np.all(choice >= 0):
                break
        # Reuse the two old quadratic control slots for a single cubic.
        for k in np.flatnonzero(choice >= 0):
            i, j = int(ids[k]), int(js[k])
            if not trim[i] or not trim[j]:
                continue
            reach, tilt = handles[choice[k]]
            d = reach*min(a[k], b[k])
            entry[i] = points[i]-edges[i-1]*(a[k]/lengths[i-1])
            exit_[j] = points[j]+edges[j]*(b[k]/lengths[j])
            handle = edges[i-1]*(d/lengths[i-1])+edges[i]*tilt
            control[i] = points[i]+handle
            control[j] = points[j]-handle
            selected[i] = True
            deviation = max(deviation, float(errors[k]))
            trim[i] = trim[j] = 0
    return selected, deviation


@dataclass
class Outline:
    path: QPainterPath
    shape: tuple
    stats: dict

    def raster(self, size, crop=None, aa=False):
        """Render only the requested viewport, retaining the full image transform."""
        left, top, width, height = crop or (0, 0, *size)
        result = np.empty((height, width), np.uint8)
        for start, strip in self.strips(size, crop, aa):
            result[start:start+len(strip)] = strip
        return result

    def strips(self, size, crop=None, aa=False):
        left, top, width, height = crop or (0, 0, *size)
        rows = max(1, _STRIP_PIXELS//width)
        for start in range(0, height, rows):
            checkpoint()
            yield start, self._render(size, left, top+start, width, min(rows, height-start), aa)

    def _render(self, size, left, top, width, height, aa):
        h, w = self.shape
        image = QImage(width, height, QImage.Format.Format_Grayscale8)
        if image.isNull():
            raise MemoryError("无法分配放大图内存。")
        image.fill(255)
        p = QPainter(image)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, aa)
            p.translate(-left, -top)
            p.scale(size[0]/w, size[1]/h)
            p.fillPath(self.path, Qt.GlobalColor.black)
        finally:
            p.end()
        return np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())[:, :width].copy()


class _Frontier:
    """Count strip labels, merging equivalences only along the active seam."""

    def __init__(self, connectivity):
        self.connectivity = connectivity
        self.previous = None
        self.total = 0

    def add(self, ink, last):
        checkpoint()
        previous = self.previous
        connectivity = self.connectivity
        if connectivity == 8:
            ink = np.pad(~ink, ((int(previous is None), int(last)), (1, 1)),
                         constant_values=True)
        count, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=connectivity)
        self.total += count-1
        bottom = labels[-1].copy()
        if previous is not None:
            # Negative ids distinguish frontier labels from new strip labels.
            pairs = []
            top = labels[0]
            for shift in ((0,) if connectivity == 4 else (-1, 0, 1)):
                a = previous[max(0, shift):len(top)+min(0, shift)]
                b = top[max(0, -shift):len(top)-max(0, shift)]
                valid = (a != 0) & (b != 0)
                pairs.append(np.column_stack((-a[valid], b[valid])))
            parent = {}

            def root(x):
                while x in parent:
                    parent[x] = parent.get(parent[x], parent[x])
                    x = parent[x]
                return x

            for k, (a, b) in enumerate(np.unique(np.concatenate(pairs), axis=0).tolist()):
                if k % 4096 == 0:
                    checkpoint()
                a, b = root(a), root(b)
                if a != b:
                    parent[a] = b
                    self.total -= 1
            if parent:
                bottom = np.fromiter((root(x) for x in bottom.tolist()), np.int32)
        self.previous = bottom


def topology(mask):
    """Four-connected paper, dual eight-connected voids including the exterior."""
    pieces, holes = _Frontier(4), _Frontier(8)
    rows = max(1, _STRIP_PIXELS//mask.shape[1])
    for start in range(0, len(mask), rows):
        part = mask[start:start+rows]
        pieces.add(part, start+rows >= len(mask))
        holes.add(part, start+rows >= len(mask))
    return dict(pieces=pieces.total, holes=holes.total-1)


def outline(mask, tolerance=.32, rgb=None, smooth=False):
    checkpoint()
    if not 0 <= tolerance <= .35:
        raise ValueError("轮廓误差应在 0–0.35 源像素之间。")
    if max(mask.shape) > 30000:
        raise ValueError("矢量复核要求原图长边不超过 30000 px。")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb is not None else None
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    loops = corners = curved = baseline = long_curves = 0
    deviation = 0.
    for points, contacts in _loops(mask):
        loops += 1
        corners += len(points)
        entry, control, exit_, trim = _curves(points, contacts, gray, tolerance)
        baseline += len(points)+int(np.count_nonzero(trim))
        if tolerance >= .5*math.sqrt(2)*.475:
            # Full half-pixel trims on a unit edge already share a node.
            baseline -= int(np.count_nonzero(np.all(exit_ == np.roll(entry, -1, axis=0), axis=1)))
        fits = None
        if smooth and trim.any():
            fits, bound = _fit_steps(points, trim, tolerance, entry, control, exit_)
            deviation = max(deviation, bound)
            long_curves += int(np.count_nonzero(fits))
        curved += int(np.count_nonzero(trim))
        deviation = max(deviation, float(trim.max())*np.sqrt(2)*.475)
        start = int(fits is not None and fits[-1])
        k = 0
        while k < len(points):
            if k % 4096 < 2:
                checkpoint()
            i = (start+k) % len(points)
            if k:
                path.lineTo(*entry[i])
            else:
                path.moveTo(*entry[i])
            if fits is not None and fits[i]:
                j = (i+1) % len(points)
                path.cubicTo(*control[i], *control[j], *exit_[j])
                k += 1
            elif trim[i]:
                path.quadTo(*control[i], *exit_[i])
            k += 1
        path.closeSubpath()
    curved += long_curves
    model = Outline(path, mask.shape, dict(loops=loops, corners=corners, curves=curved,
                    smooth=bool(smooth), long_curves=long_curves, baseline_nodes=baseline,
                    nodes=path.elementCount()-loops-2*curved,
                    tolerance_px=tolerance, max_deviation_px=float(deviation), **topology(mask)))
    mismatch = 0
    locations = []
    for y, strip in model.strips(mask.shape[::-1]):
        diff = (strip < 128) != mask[y:y+len(strip)]
        mismatch += int(np.count_nonzero(diff))
        if mismatch and len(locations) < 100:
            locations.extend((np.argwhere(diff)[:100-len(locations), ::-1]+[0, y]).tolist())
    if mismatch:
        if tolerance:
            safe = outline(mask, 0, smooth=smooth)
            safe.stats.update(fallback_pixels=mismatch, tolerance_px=tolerance, baseline_nodes=baseline)
            safe.stats["fallback_points_xy"] = locations
            return safe
        raise ValueError(f"原尺寸回测有 {mismatch} 像素不符，已停止增强。")
    model.stats["roundtrip_errors"] = mismatch
    return model


def _commands(path):
    """Share Qt's exact cubic representation between PDF and SVG."""
    kind = QPainterPath.ElementType
    i = 0
    while i < path.elementCount():
        if i % 4096 < 3:
            checkpoint()
        elem = path.elementAt(i)
        op = {kind.MoveToElement: "M", kind.LineToElement: "L", kind.CurveToElement: "C"}[elem.type]
        if op == "M" and i:
            yield "Z", ""
        count = 3 if op == "C" else 1
        parts = []
        for j in range(count):
            e = path.elementAt(i+j)
            parts.extend(f"{v:.7f}".rstrip("0").rstrip(".") for v in (e.x, e.y))
        yield op, " ".join(parts)
        i += count
    if i:
        yield "Z", ""


def vectors(folder, model, mm):
    """Single full-bleed page, exact physical dimensions, no raster embedding."""
    folder = Path(folder)
    h, w = model.shape
    scale = mm*72/25.4
    compressor = zlib.compressobj()
    pdf = bytearray(compressor.compress(f"q {scale:.12f} 0 0 {-scale:.12f} 0 {h*scale:.10f} cm\n".encode()))
    with (folder/"12_矢量刻稿.svg").open("w", encoding="utf8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w*mm:.8f}mm" '
                f'height="{h*mm:.8f}mm" viewBox="0 0 {w} {h}"><path fill="black" fill-rule="evenodd" d="')
        for op, coords in _commands(model.path):
            f.write(op+coords+"\n")
            pdf.extend(compressor.compress(f"{coords} {'h' if op == 'Z' else op.lower()}\n".encode()))
        f.write('"/></svg>')
    pdf.extend(compressor.compress(b"f* Q\n"))
    pdf.extend(compressor.flush())
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w*scale:.10f} {h*scale:.10f}] "
         "/Resources << >> /Contents 4 0 R >>").encode(),
        f"<< /Length {len(pdf)} /Filter /FlateDecode >>\nstream\n".encode()]
    with (folder/"12_矢量刻稿.pdf").open("wb") as f:
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, obj in enumerate(objects, 1):
            offsets.append(f.tell())
            f.write(f"{i} 0 obj\n".encode()+obj)
            if i == 4:
                f.write(pdf)
                f.write(b"\nendstream")
            f.write(b"\nendobj\n")
        start = f.tell()
        f.write(b"xref\n0 5\n0000000000 65535 f \n")
        for offset in offsets:
            f.write(f"{offset:010d} 00000 n \n".encode())
        f.write(f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())


def _rgb_strips(rgb, size):
    """Strip-wise Lanczos, constrained to each original interpolation cell."""
    h, w = rgb.shape[:2]
    width, height = size
    block = max(1, 1_000_000//width)
    if (w, h) == size:
        for start in range(0, height, block):
            checkpoint()
            yield start, rgb[start:start+block]
        return
    if max(w, h, width) >= 32767:
        raise ValueError("原图长边超出彩色重采样范围。")
    x = (np.arange(width, dtype=np.float32)+.5)*(w/width)-.5
    kernel = np.ones((2, 2), np.uint8)
    ix = np.floor(x).astype(int).clip(0, w-1)
    for start in range(0, height, block):
        checkpoint()
        y = (np.arange(start, min(start+block, height), dtype=np.float32)+.5)*(h/height)-.5
        xx, yy = np.meshgrid(x, y)
        pixels = cv2.remap(rgb, xx, yy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        iy = np.floor(y).astype(int).clip(0, h-1)[:, None]
        base = int(iy[0, 0])
        region = rgb[base:int(iy[-1, 0])+2]
        lo = cv2.erode(region, kernel, anchor=(0, 0))
        hi = cv2.dilate(region, kernel, anchor=(0, 0))
        np.clip(pixels, lo[iy-base, ix], hi[iy-base, ix], out=pixels)
        yield start, pixels


def enlarge_rgb(rgb, size):
    result = Image.new("RGB", size)
    for start, pixels in _rgb_strips(rgb, size):
        result.paste(Image.fromarray(pixels), (0, start))
    return result


def _png(filename, size, dpi, strips, color=False):
    """Stream non-interlaced scanlines without allocating a full PIL image."""
    with filename.open("wb") as f:
        def chunk(kind, data):
            f.write(struct.pack(">I", len(data)))
            f.write(kind)
            f.write(data)
            f.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))))

        f.write(b"\x89PNG\r\n\x1a\n")
        chunk(b"IHDR", struct.pack(">IIBBBBB", *size, 8, 2 if color else 0, 0, 0, 0))
        chunk(b"pHYs", struct.pack(">IIB", *(round(v/.0254) for v in dpi), 1))
        compressor = zlib.compressobj()
        for _, pixels in strips:
            rows = pixels.reshape(len(pixels), -1)
            data = compressor.compress(np.pad(rows, ((0, 0), (1, 0))))
            if data:
                chunk(b"IDAT", data)
        chunk(b"IDAT", compressor.flush())
        chunk(b"IEND", b"")


def preview(mask, rgb, tolerance, centre, smooth=False):
    """Compare the same source region at 8×, without re-running extraction."""
    h, w = mask.shape
    model = outline(mask, tolerance, rgb, smooth)
    cw, ch = min(65, w), min(72, h)
    x = int(np.clip(centre[0]-cw//2, 0, w-cw))
    y = int(np.clip(centre[1]-ch//2, 0, h-ch))
    left = cv2.resize((~mask[y:y+ch, x:x+cw]).astype(np.uint8)*255,
                      (cw*8, ch*8), interpolation=cv2.INTER_NEAREST)
    right = model.raster((w*8, h*8), (x*8, y*8, cw*8, ch*8), aa=True)
    return np.hstack((left, np.full((ch*8, 5), 120, np.uint8), right)), model.stats


def _proof(binary, model, mask, nearest=False):
    """Render and verify the very strips pasted into the final 1-bit image."""
    width, height = binary.size
    h, w = mask.shape
    xs = ((np.arange(w)+.5)*width/w).astype(int)
    ys = ((np.arange(h)+.5)*height/h).astype(int)
    pieces, holes = _Frontier(4), _Frontier(8)
    mismatch = 0

    def replicate():
        cols = ((np.arange(width)+.5)*w/width).astype(int)
        rows = max(1, _STRIP_PIXELS//width)
        for start in range(0, height, rows):
            checkpoint()
            src = ((np.arange(start, min(start+rows, height))+.5)*h/height).astype(int)
            yield start, (~mask[src[:, None], cols]).astype(np.uint8)*255

    for start, strip in (replicate() if nearest else model.strips(binary.size)):
        stop = start+len(strip)
        ink = strip < 128
        pieces.add(ink, stop == height)
        holes.add(ink, stop == height)
        lo, hi = np.searchsorted(ys, (start, stop))
        mismatch += int(np.count_nonzero(ink[ys[lo:hi, None]-start, xs] != mask[lo:hi]))
        binary.paste(Image.fromarray(strip).convert("1", dither=Image.Dither.NONE), (0, start))
    return dict(pieces=pieces.total, holes=holes.total-1), mismatch


def enhance(folder, mask, rgb, mm, options):
    """Keep original outputs independent of optional enlarged copies."""
    mode = options["mode"]
    size = target_size(mask.shape, mm*mask.shape[1], mode, options["custom"]) if mode else None
    model = outline(mask, options["tolerance"], rgb, options.get("smooth", False))
    stats = model.stats
    stats["max_deviation_mm"] = stats["max_deviation_px"]*mm
    if options["vectors"]:
        vectors(folder, model, mm)
    if model.stats.get("fallback_points_xy"):
        marks = cv2.cvtColor((~mask).astype(np.uint8)*255, cv2.COLOR_GRAY2RGB)
        for xy in model.stats["fallback_points_xy"]:
            cv2.circle(marks, tuple(xy), 6, (240, 40, 30), 2)
        Image.fromarray(marks).save(folder/"12_轮廓回退位置.png")
    if size:
        dpi = tuple(25.4*size[k]/(mask.shape[1-k]*mm) for k in (0, 1))
        binary = Image.new("1", size)
        actual, mismatch = _proof(binary, model, mask)
        expected = {k: stats[k] for k in actual}
        if actual != expected or mismatch:
            stats.update(raster_fallback=True, rejected_topology=actual, rejected_centres=mismatch)
            actual, mismatch = _proof(binary, model, mask, nearest=True)
            if actual != expected or mismatch:
                raise ValueError("放大稿未通过几何复检，请改为仅导出矢量。")
        stats.update(size_px=list(size), dpi=list(dpi), raster_topology=actual)
        checkpoint()
        binary.save(folder/"13_放大刻稿.png", dpi=dpi)
        checkpoint()
        binary.save(folder/"13_放大刻稿.tif", dpi=dpi, compression="group4")
        del binary
        if size[0] <= 2*mask.shape[1] and not stats.get("raster_fallback"):
            _png(folder/"13_抗锯齿预览_非刻稿.png", size, dpi, model.strips(size, aa=True))
        if options["color"] and rgb is not None:
            _png(folder/"14_保边放大原图.png", size, dpi, _rgb_strips(rgb, size), color=True)
    return stats
