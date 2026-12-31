# 剪纸线稿初步提取工具——KoiCut

在 Windows 上离线提取插画线稿，生成六套黑白剪纸初稿。你可以比较各套方案，找出容易脱落的纸片，再把透明图层导入 Photoshop，手动修整断线和连接处。

**黑色留纸，白色刻去。** 图像处理在本机完成，无需账号、联网或下载模型。

![KoiCut 工作台：内置「月下折梅」的纸色预览和六套方案](docs/studio.png)

## 使用免安装版

从 [Releases](https://github.com/liangkeyou/KoiCut/releases/latest) 下载文件名以 `Windows-x64.zip` 结尾的压缩包。适用于 Windows 10 / 11 x64，无需另装 Python。

1. 右键 ZIP → **全部解压**，保留 `_internal` 文件夹与 `KoiCut.exe` 在同一目录。
2. 双击 `KoiCut.exe`。首次启动会打开内置示例「月下折梅」，可以直接试用。
3. 点击 **打开原图**，选择 PNG、JPEG、TIFF、WebP 或 BMP。输入上限为 4000 万像素。

## 从插画到刻稿

| 页面 | 可以做什么 |
| --- | --- |
| 创作 | 自动判断明暗，或选择阳刻、阴刻、阴阳混刻。调节净化、细节和追线，比较清透、均衡、浓墨、精雕、强对比和自定义方案。 |
| 结构 | 选择 A4、A3、A2 或填写实际整图宽度。查看独立纸片，按自定参考线宽标出偏窄中心线。 |
| 输出 | 预览纸色，导出原尺寸 PNG、透明图层、结构标注和 JSON 检测记录，可另存 300 / 600 DPI 黑白 TIFF。 |
| 增强 | 对照局部轮廓，按倍率、目标像素宽度或打印分辨率放大，导出 SVG 和实际尺寸矢量 PDF。 |

**操作技巧**：滚轮缩放，拖动平移，F11 切换全屏。混刻时用 `Shift + 左键` 指定主体中心。参数改动后重新生成，再点下方缩略图选稿。

### 检查留纸

结构图中，灰色是最大连通部分，红色是其余独立纸片，橙色是主体上偏窄的中心线。点「定位下一片」逐处查看。仅角点相接不算连通。追线会参考原图笔迹，软件不会自行设计连接桥。

「1 块」只说明黑色像素上下左右连通。打印前仍要按实际尺寸检查细线、孔洞和接点。对比度低、纹理密集或有遮挡的图像可能漏线；净化也可能去掉刻意保留的小纹样。

### 与 Photoshop 配合

- 可附加与原图同尺寸、已对齐的线稿。也可将导出的透明 PNG 在 Photoshop 中叠放精修。混刻稿从下往上依次为白底、`03` 填充、`02` 黑线、`02b` 白线。
- 将精修结果另存为黑白 PNG 或 TIFF，通过「检测 PS 成稿」独立复检。每次导出新建子文件夹，`04` 开头的文件是选定的黑白稿。

### 放大和打印

纸张预设按图像方向等比适配，四边至少留 8 mm。PDF 页面大小是整图实际尺寸，打印时选 **100% 实际大小**。放大刻稿上限为 1.6 亿像素，长边不超过 30000 px。

已有满意的黑白稿时，直接导出矢量即可。默认连续轮廓偏差上限为 0.32 个源像素，设为 0 可保留像素台阶。放大无法恢复已经丢失的细节；放大原图重新提线可能改变分区，请对照原稿复核。

## 从源码运行

使用 Windows x64、Python 3.14。在项目根目录打开 PowerShell：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m koicut
```

完成依赖安装后也可双击 `启动KoiCut.cmd`。程序设置保存在当前 Windows 用户下，图片与导出文件由使用者自行管理。

### 测试和构建

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe release.py
```

测试使用合成图和内置示例。首次构建需获取第三方许可文本。脚本在本地生成 ZIP，解压运行自检，再将生成物和 SHA-256 校验文件放入 `output/release/`。

实现原理及限制见 [DESIGN.md](DESIGN.md)。主要依赖为 NumPy、OpenCV、Pillow 和 PySide6；免安装包的 `licenses/` 目录附有第三方许可说明。

## 开源许可

[MIT](LICENSE)。第三方组件遵循各自的许可证。
