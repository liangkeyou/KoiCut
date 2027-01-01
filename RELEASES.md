**KoiCut 2.0.0 支持把人像、合影、风景和城市照片转成六套黑白剪纸初稿。** 适用于 Windows 10 / 11 x64，图像处理全程在本机完成。

[下载 Windows 免安装版](https://github.com/liangkeyou/KoiCut/releases/download/v2.0.0/KoiCut-2.0.0-Windows-x64.zip) · [下载 SHA-256 校验文件](https://github.com/liangkeyou/KoiCut/releases/download/v2.0.0/KoiCut-2.0.0-Windows-x64.sha256) · [查看使用说明](https://github.com/liangkeyou/KoiCut/blob/v2.0.0/README.md)

## 从一张旅行照开始

1. 在「创作 → 来源」选择「自动识别」，打开照片。已打开图片时按 `Ctrl+R` 重新生成。也可以手动选择写实人像、全身与多人、自然风景或建筑与城市。
2. 如果想同时保留前景人物和背景楼阁，选择「混合场景」。程序会分别处理五官、衣物、建筑和自然景物，再生成一张完整的刻稿。阳刻、阴刻和阴阳混刻仍可单独选择。
3. 点「框选重算」，拖框选中需要调整的地方，例如远处的屋檐。选择局部算法和细节后，点「只重算框内 · 六稿同步」。局部调整可以叠加、撤销或清空。

## 试算和输出

- 三种刻法可以并排试算。生成原尺寸稿后，可复核大块填色差异，再按 `Ctrl+D` 同步对照原图。
- 改进暗部填色、细小亮缝保护和密集纹理净化，支持按编号跳转到疑似断口。
- 继续支持透明 Photoshop 图层、黑白刻稿、SVG 和矢量 PDF。

## 安装与升级

请把 ZIP **全部解压到新文件夹**，保留 `_internal` 目录，双击 `KoiCut.exe`。无需安装 Python 或另行下载模型。旧版个人预设可继续使用，未指定来源时使用插画模式。

可在 PowerShell 运行 `Get-FileHash .\KoiCut-2.0.0-Windows-x64.zip -Algorithm SHA256`，与上方的校验文件比对。

## 使用限制

输入上限为 4000 万像素。遮挡人群和微小建筑可能漏分，保留复杂背景也可能增加孤片。实际剪刻前请在「结构」页检查连接、细线和局部交界处。
