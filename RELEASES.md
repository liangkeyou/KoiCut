# 墨裁 InkCut 1.0.0

作者：凉轲由 · 开源许可：MIT

适用于 Windows 10 / 11 x64 的离线刻纸设计工具。

- 自动提线、阳刻、阴刻、主体优先混刻和六套刻稿对比。
- 碎点净化、短断线追踪、独立纸片定位与窄线几何检查。
- A4、A3、A2 及自定义整图宽度，纸色预览与 Photoshop 透明图层导出。
- 黑白 PNG / TIFF、几何保真放大、SVG 和矢量 PDF。

**使用**：下载 `InkCut-1.0.0-Windows-x64.zip`，全部解压后双击 `墨裁.exe`。请保留同目录的 `_internal` 文件夹。无需安装 Python。GitHub 自动生成的 Source code 压缩包用于源码运行。

**校验**：使用 PowerShell 执行 `Get-FileHash .\InkCut-1.0.0-Windows-x64.zip -Algorithm SHA256`，将结果与同名 `.sha256` 文件对比。

**已知限制**：输入上限 4000 万像素。自动刻稿可能存在断线或孤片，请在「结构」页复检。矢量放大不会补回原图缺失的纹样。
