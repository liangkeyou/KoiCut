"""Local-only, source-resolution raster interchange with Photoshop."""
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import cv2
import numpy as np
from PIL import Image, ImageOps
from .progress import checkpoint


def load_rgb(path, *, thumbnail=0):
    with Image.open(path) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("当前版本支持至 4000 万像素，请先在 PS 中缩小副本。")
        if thumbnail:
            # JPEG decoders can reduce before producing any full-size RGB buffers.
            original = image.size
            if image.getexif().get(274, 1) in (5, 6, 7, 8):
                original = original[::-1]
            image.thumbnail((thumbnail, thumbnail), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        rgb = np.asarray(image.convert("RGB"))
        return (rgb, original) if thumbnail else rgb


def paper(mask, red=False, colors=None):
    if not red:
        return (~mask).astype(np.uint8) * 255
    ink, background = colors or ((158, 26, 34), (255, 249, 235))
    rgb = np.full((*mask.shape, 3), background, np.uint8)
    rgb[mask] = ink
    return rgb


def export_bundle(folder, lines, designs, selected, overlay, report, *, dpi_copy=0,
                  cuts=None, zones=None, restored=None, precision=None, rgb=None, emphasis=None,
                  deferred=None):
    """Write to a fresh directory so repeated exports never overwrite PS edits."""
    with TemporaryDirectory(prefix=".koicut-", dir=folder) as stage:
        target = _write(stage, lines, designs, selected, overlay, report, dpi_copy,
                        cuts, zones, restored, precision, rgb, emphasis, deferred)
        checkpoint(99, "完成导出")
        return target.rename(Path(folder)/target.name)


def _write(folder, lines, designs, selected, overlay, report, dpi_copy,
           cuts, zones, restored, precision, rgb, emphasis, deferred):
    checkpoint(8, "准备透明图层")
    dpi = 25.4 / report["mm_per_pixel"]
    mask = designs[selected]
    if dpi_copy:
        size = tuple(max(1, round(x * dpi_copy / dpi)) for x in mask.shape[::-1])
        if size[0]*size[1] > 160_000_000 or max(size) > 64000:
            raise ValueError("打印副本过大，请选择较低 DPI 或仅导出源像素。")
    target = Path(mkdtemp(prefix=datetime.now().strftime("KoiCut_%Y%m%d_%H%M%S_"), dir=folder))

    negative = report.get("negative", False)

    def save(name, pixels, alpha=False, white=negative):
        checkpoint()
        if alpha:
            image = Image.new("RGBA", pixels.shape[::-1], (255, 255, 255, 0) if white else (0, 0, 0, 0))
            image.putalpha(Image.fromarray(pixels.astype(np.uint8) * 255))
        else:
            image = Image.fromarray(pixels)
        image.save(target / f"{name}.png", dpi=(dpi, dpi))

    if cuts is not None:
        preview = np.full(mask.shape, 150, np.uint8)
        preview[lines] = 0
        preview[cuts] = 255
        save("01_混刻线稿_灰底预览", preview)
        save("02_阳刻黑线", lines, True)
        save("02b_阴刻白线", cuts, True, white=True)
        save("03_透明填充", (mask & ~lines) | cuts, True)
        save("09_阴刻区蒙版", paper(zones < 128))
        save("10_主体权重", ((zones & 127)*2).astype(np.uint8))
    elif lines is not None:
        save("01_线稿", paper(~lines if negative else lines))
        save("02_透明线稿", lines, True)
        save("03_透明填充", (~mask if negative else mask) & ~lines, True)
        if negative:
            save("00_阴刻黑底", np.zeros(mask.shape, np.uint8))
    if restored is not None and restored.any():
        save("11_追线位置_白色为恢复像素", paper(~restored))
    if emphasis is not None and emphasis.any():
        save("11b_智能线宽_白色为加宽像素", paper(~emphasis))
    if deferred is not None and deferred.any():
        save("11c_跳过的白线_仅供复核", paper(~deferred))
    for i, (name, candidate) in enumerate(designs.items()):
        checkpoint(24 + i*30//len(designs), "保存刻稿 · " + name)
        save("方案_" + name, paper(candidate))
    checkpoint(55, "保存选定稿、结构与纸色")
    save("04_选定稿_" + selected, paper(mask))
    save("05_结构标注", overlay)
    save("06_纸色预览", paper(mask, red=True, colors=report.get("colors")))
    if dpi_copy:
        checkpoint(65, "生成黑白 TIFF")
        # Preserve binary pixels without anti-aliasing or lossy compression.
        im = Image.fromarray(paper(mask)).convert("1", dither=Image.Dither.NONE)
        result = im.resize(size, Image.Resampling.NEAREST)
        print_info = {"size_px": list(size), "dpi": dpi_copy}
        if size[0] < mask.shape[1] or size[1] < mask.shape[0]:
            count, _ = cv2.connectedComponents((~np.asarray(result)).astype(np.uint8), connectivity=4)
            print_info.update(components=count-1, resampled_down=True)
            if count-1 != report.get("components"):
                (target / "注意_打印稿连通性变化.txt").write_text(
                    f"缩小后留黑区域由 {report.get('components')} 块变为 {count-1} 块。"
                    "请提高打印分辨率或重新精修。", encoding="utf-8")
        else:
            print_info.update(components=report.get("components"), resampled_down=False)
        report = dict(report, print_copy=print_info)
        result.save(
            target / f"打印副本_{dpi_copy}dpi.tif", dpi=(dpi_copy, dpi_copy), compression="group4")
    if precision:
        checkpoint(72, "拟合轮廓并复核放大稿")
        from .precision import enhance
        stats = enhance(target, mask, rgb, report["mm_per_pixel"], precision)
        report = dict(report, precision=stats)
        if stats.get("raster_fallback") or stats.get("fallback_pixels"):
            (target / "增强回退说明.txt").write_text(
                "平滑结果未通过几何复检，相关输出已回退至原像素边界。详见检测记录。", encoding="utf-8")
    (target / "检测记录.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target
