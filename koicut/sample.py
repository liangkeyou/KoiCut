"""自绘的本地回归样图：月、折枝梅、山与水纹。"""
from math import cos, sin, tau

import numpy as np
from PIL import Image, ImageDraw


def sample():
    canvas = Image.new("RGB", (2400, 2400), "#faf5e8")
    pen = ImageDraw.Draw(canvas)
    ink = "#282b33"
    pen.rounded_rectangle((65, 65, 2335, 2335), 52, "#aad1cf", ink, 25)
    pen.ellipse((305, 295, 1365, 1355), "#ffefbe", "#c4894a", 7)
    for i in range(4):
        x, y = 220 + 245*i, 530 + 175*i
        pen.rounded_rectangle((x, y, x+580, y+56), 28, "#fff9ea", "#ba9463", 5)
    for i, fill in enumerate(("#a7b5ae", "#568a89", "#234b53")):
        y = 1330 + i*250
        points = [(75, y)]
        for j in range(1, 10):
            points.append((75+j*225, y+int(200*sin(2.1*j+i*2))))
        points.extend([(2325, y), (2325, 2325), (75, 2325)])
        pen.polygon(points, fill, ink, 10)
    for i in range(5):
        x = 195 + (i % 2)*260
        pen.rounded_rectangle((x, 2010+i*60, x+1040, 2030+i*60), 10, "#fff4cb")
    pen.polygon([(2325, 160), (2070, 462), (1720, 610), (1530, 510),
                 (1790, 735), (1500, 970), (1075, 1130), (668, 1430),
                 (1090, 1200), (1490, 1090), (1820, 890), (2220, 825),
                 (1840, 807), (2170, 603), (2325, 520)], "#503c38", ink, 12)
    for x, y, r in [(1640,550,125),(1800,700,145),(2030,855,104),
                    (1410,1050,140),(1130,1155,96),(910,1270,134),
                    (688,1410,77),(2080,430,113),(1330,400,50)]:
        for i in range(5):
            a = i*tau/5 + x
            cx, cy = x+r*cos(a), y+r*sin(a)
            d = r*.74
            pen.ellipse((cx-d,cy-d,cx+d,cy+d), "#f5acaa", ink, 9)
        d = r*.44
        pen.ellipse((x-d,y-d,x+d,y+d), "#ebac51", ink, 8)
    pen.rounded_rectangle((65,65,2335,2335), 52, outline=ink, width=25)
    return np.asarray(canvas.resize((1600, 1600), Image.Resampling.LANCZOS))
