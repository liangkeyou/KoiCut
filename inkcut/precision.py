"""Geometry-constrained output. Coordinates are pixel edges, not pixel centres."""
from dataclasses import dataclass
import math
from pathlib import Path
import zlib

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath


SHEETS = {"A4": (210, 297), "A3": (297, 420), "A2": (420, 594)}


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
    for first in np.flatnonzero(turn):
        if seen[first]:
            continue
        current = int(first)
        loop = []
        while not seen[current]:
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


@dataclass
class Outline:
    path: QPainterPath
    shape: tuple
    stats: dict

    def raster(self, size, crop=None, aa=False):
        """Render only the requested viewport, retaining the full image transform."""
        h, w = self.shape
        left, top, width, height = crop or (0, 0, *size)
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


def topology(mask):
    """Four-connected paper, dual eight-connected voids including the exterior."""
    pieces = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[0]-1
    holes = cv2.connectedComponents(np.pad(~mask, 1, constant_values=True).astype(np.uint8),
                                    connectivity=8)[0]-2
    return dict(pieces=pieces, holes=holes)


def outline(mask, tolerance=.32, rgb=None):
    if not 0 <= tolerance <= .35:
        raise ValueError("轮廓误差应在 0–0.35 源像素之间。")
    if max(mask.shape) > 30000:
        raise ValueError("矢量复核要求原图长边不超过 30000 px。")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb is not None else None
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    loops = corners = curved = 0
    deviation = 0.
    for points, contacts in _loops(mask):
        loops += 1
        corners += len(points)
        entry, control, exit_, trim = _curves(points, contacts, gray, tolerance)
        curved += int(np.count_nonzero(trim))
        deviation = max(deviation, float(trim.max())*np.sqrt(2)*.475)
        path.moveTo(*entry[0])
        for i in range(len(points)):
            if i:
                path.lineTo(*entry[i])
            if trim[i]:
                path.quadTo(*control[i], *exit_[i])
        path.closeSubpath()
    model = Outline(path, mask.shape, dict(loops=loops, corners=corners, curves=curved,
                    tolerance_px=tolerance, max_deviation_px=float(deviation), **topology(mask)))
    check = model.raster(mask.shape[::-1]) < 128
    mismatch = int(np.count_nonzero(check != mask))
    if mismatch:
        if tolerance:
            safe = outline(mask, 0)
            safe.stats.update(fallback_pixels=mismatch, tolerance_px=tolerance)
            safe.stats["fallback_points_xy"] = np.argwhere(check != mask)[:100, ::-1].tolist()
            return safe
        raise ValueError(f"原尺寸回测有 {mismatch} 像素不符，已停止增强。")
    model.stats["roundtrip_errors"] = mismatch
    return model


def _commands(path):
    """Share Qt's exact cubic representation between PDF and SVG."""
    kind = QPainterPath.ElementType
    i = 0
    while i < path.elementCount():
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
    pdf = bytearray(f"q {scale:.12f} 0 0 {-scale:.12f} 0 {h*scale:.10f} cm\n".encode())
    with (folder/"12_矢量刻稿.svg").open("w", encoding="utf8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w*mm:.8f}mm" '
                f'height="{h*mm:.8f}mm" viewBox="0 0 {w} {h}"><path fill="black" fill-rule="evenodd" d="')
        for op, coords in _commands(model.path):
            f.write(op+coords+"\n")
            pdf.extend(f"{coords} {'h' if op == 'Z' else op.lower()}\n".encode())
        f.write('"/></svg>')
    pdf.extend(b"f* Q\n")
    stream = zlib.compress(pdf)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w*scale:.10f} {h*scale:.10f}] "
         "/Resources << >> /Contents 4 0 R >>").encode(),
        f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode()+stream+b"\nendstream"]
    with (folder/"12_矢量刻稿.pdf").open("wb") as f:
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, obj in enumerate(objects, 1):
            offsets.append(f.tell())
            f.write(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
        start = f.tell()
        f.write(b"xref\n0 5\n0000000000 65535 f \n")
        for offset in offsets:
            f.write(f"{offset:010d} 00000 n \n".encode())
        f.write(f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())


def enlarge_rgb(rgb, size):
    """Strip-wise Lanczos, constrained to each original interpolation cell."""
    h, w = rgb.shape[:2]
    width, height = size
    if (w, h) == size:
        return Image.fromarray(rgb)
    if max(w, h, width) >= 32767:
        raise ValueError("原图长边超出彩色重采样范围。")
    result = Image.new("RGB", size)
    x = (np.arange(width, dtype=np.float32)+.5)*(w/width)-.5
    kernel = np.ones((2, 2), np.uint8)
    lo = cv2.erode(rgb, kernel, anchor=(0, 0))
    hi = cv2.dilate(rgb, kernel, anchor=(0, 0))
    ix = np.floor(x).astype(int).clip(0, w-1)
    block = max(1, 1_000_000//width)
    for start in range(0, height, block):
        y = (np.arange(start, min(start+block, height), dtype=np.float32)+.5)*(h/height)-.5
        xx, yy = np.meshgrid(x, y)
        pixels = cv2.remap(rgb, xx, yy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        iy = np.floor(y).astype(int).clip(0, h-1)[:, None]
        np.clip(pixels, lo[iy, ix], hi[iy, ix], out=pixels)
        result.paste(Image.fromarray(pixels), (0, start))
    return result


def preview(mask, rgb, tolerance, centre):
    """Compare the same source region at 8×, without re-running extraction."""
    h, w = mask.shape
    model = outline(mask, tolerance, rgb)
    cw, ch = min(65, w), min(72, h)
    x = int(np.clip(centre[0]-cw//2, 0, w-cw))
    y = int(np.clip(centre[1]-ch//2, 0, h-ch))
    left = cv2.resize((~mask[y:y+ch, x:x+cw]).astype(np.uint8)*255,
                      (cw*8, ch*8), interpolation=cv2.INTER_NEAREST)
    right = model.raster((w*8, h*8), (x*8, y*8, cw*8, ch*8), aa=True)
    return np.hstack((left, np.full((ch*8, 5), 120, np.uint8), right)), model.stats


def enhance(folder, mask, rgb, mm, options):
    """Keep original outputs independent of optional enlarged copies."""
    mode = options["mode"]
    size = target_size(mask.shape, mm*mask.shape[1], mode, options["custom"]) if mode else None
    model = outline(mask, options["tolerance"], rgb)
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
        raster = model.raster(size)
        actual = topology(raster < 128)
        expected = {k: stats[k] for k in actual}
        # Test the entire set of original cell centres, not just global totals.
        h, w = mask.shape
        xs = ((np.arange(w)+.5)*size[0]/w).astype(int)
        ys = ((np.arange(h)+.5)*size[1]/h).astype(int)
        mismatch = int(np.count_nonzero((raster[ys[:, None], xs] < 128) != mask))
        if actual != expected or mismatch:
            stats.update(raster_fallback=True, rejected_topology=actual, rejected_centres=mismatch)
            raster = np.asarray(Image.fromarray((~mask).astype(np.uint8)*255).resize(
                size, Image.Resampling.NEAREST))
            actual = topology(raster < 128)
            if actual != expected or np.any((raster[ys[:, None], xs] < 128) != mask):
                raise ValueError("放大稿未通过几何复检，请改为仅导出矢量。")
        stats.update(size_px=list(size), dpi=list(dpi), raster_topology=actual)
        binary = Image.fromarray(raster).convert("1", dither=Image.Dither.NONE)
        binary.save(folder/"13_放大刻稿.png", dpi=dpi)
        binary.save(folder/"13_放大刻稿.tif", dpi=dpi, compression="group4")
        del raster, binary
        if size[0] <= 2*mask.shape[1] and not stats.get("raster_fallback"):
            Image.fromarray(model.raster(size, aa=True)).save(folder/"13_抗锯齿预览_非刻稿.png", dpi=dpi)
        if options["color"] and rgb is not None:
            enlarge_rgb(rgb, size).save(folder/"14_保边放大原图.png", dpi=dpi)
    return stats
