项目更名为 **KoiCut**。本次更新统一了软件界面、启动程序和下载包的名称，原有参数预设仍可使用。

适用于 Windows 10 / 11 x64。用 KoiCut 从插画提取剪纸初稿，在 Photoshop 中精修后，可导回 KoiCut 检查连接处。

- 自动提线、阳刻、阴刻、主体优先混刻和六套刻稿对比。
- 碎点净化、短断线追踪、独立纸片定位与窄线几何检查。
- A4、A3、A2 及自定义整图宽度，纸色预览与 Photoshop 透明图层导出。
- 黑白 PNG / TIFF、几何保真放大、SVG 和矢量 PDF。

**使用**：下载 `KoiCut-1.0.1-Windows-x64.zip`，全部解压后双击 `KoiCut.exe`。请保留同目录的 `_internal` 文件夹。无需安装 Python。GitHub 自动生成的 Source code 压缩包用于源码运行。

**校验**：使用 PowerShell 执行 `Get-FileHash .\KoiCut-1.0.1-Windows-x64.zip -Algorithm SHA256`，将结果与同名 `.sha256` 文件对比。

**已知限制**：输入上限 4000 万像素。自动刻稿可能存在断线或孤片，请在「结构」页复检。矢量放大不会补回原图缺失的纹样。
