**KoiCut 1.1.0** 新增原图同步对照、智能线宽和连接建议。可在同一位置比较六套刻稿，选定后再到 Photoshop 精修。

适用于 Windows 10 / 11 x64，全程离线处理。[查看操作演示与使用说明](https://github.com/liangkeyou/KoiCut/blob/v1.1.0/README.md)

- `Ctrl+D` 同步对照，空格看原图，支持缩略试算、历史收藏和参数恢复。
- 智能线宽、转折追线、白线断纸保护、孤片与疑似断口定位。
- 毫米标尺、幅面对比、线宽间隙点测、连接候选与透明 PS 引导层。
- 长曲线拟合、分条渲染、SVG 和矢量 PDF，另可保存纸纹光影展示图。

**使用**：下载 `KoiCut-1.1.0-Windows-x64.zip`，全部解压到新文件夹后双击 `KoiCut.exe`。请保留同目录的 `_internal` 文件夹。无需安装 Python。原有公开版参数预设仍可使用。

**校验**：使用 PowerShell 执行 `Get-FileHash .\KoiCut-1.1.0-Windows-x64.zip -Algorithm SHA256`，将结果与同名 `.sha256` 文件对比。

**已知限制**：输入上限 4000 万像素。自动刻稿可能存在断线或孤片，请在「结构」页复检。矢量放大不会补回原图缺失的纹样。
