"""Source-grid preview colors shared by the desktop and raster exporter."""
import cv2
import numpy as np


def paper(mask, red=False, colors=None):
    if not red:
        return (~mask).astype(np.uint8) * 255
    ink, background = colors or ((158, 26, 34), (255, 249, 235))
    rgb = np.full((*mask.shape, 3), background, np.uint8)
    rgb[mask] = ink
    return rgb


def zone_preview(rgb, zones):
    """Orange = dark lines; blue = white incisions; vivid = higher priority."""
    colors = np.array([[229, 127, 41], [31, 148, 212]], np.uint8)
    palette = np.repeat(colors, 128, axis=0)
    palette = (palette * (.38 + .62*(np.arange(256)%128)/127)[:, None]).astype(np.uint8)
    return cv2.addWeighted(rgb, .38, palette[zones], .62, 0)
