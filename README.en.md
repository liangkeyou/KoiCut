# KoiCut · Paper-cut draft extraction

[中文](README.md) · [Windows downloads](https://github.com/liangkeyou/KoiCut/releases/latest) · [Changelog](CHANGELOG.md) · [Issues](https://github.com/liangkeyou/KoiCut/issues/new/choose)

KoiCut converts illustrations, portraits, group photos, landscapes and architectural photographs into six black-and-white drafts for hand-cut paper. **Keep black and cut away white.** Compare the drafts, locate disconnected pieces, and finish the design in Photoshop. All processing runs locally on the CPU. The portrait models are included.

![Built-in drawing, automatically extracted draft and simulated ivory paper on indigo](docs/process.png)

The flower above the branch is still detached. The mockup on the right is a visualization, not a finished physical cut. Screenshots show KoiCut 2.0.0. The desktop interface is in Chinese.

## Run on Windows 10 / 11 x64

**[Download KoiCut 2.1.0 for Windows x64](https://github.com/liangkeyou/KoiCut/releases/download/v2.1.0/KoiCut-2.1.0-Windows-x64.zip)** · [SHA-256 checksum](https://github.com/liangkeyou/KoiCut/releases/download/v2.1.0/KoiCut-2.1.0-Windows-x64.sha256) · [Changelog](CHANGELOG.md)

Extract the entire ZIP to a new folder. Keep `KoiCut.exe` beside `_internal` and launch the executable. The portable build includes Python and all three models. Presets saved without a source continue to use the illustration converter.

## Illustration controls in KoiCut 2.1.0

Under **创作 → 来源 → 插画**, select a mode and press Ctrl+R. New installations use **智能分区**. It protects detail around drawn figures and simplifies fine background textures. Shift-click to set a focal point. Side profiles and small figures can be missed. For faint pencil sketches, try **PS 铅笔线稿** or the structural pass alone.

**人物优先** and **背景优先** run the figure and background adjustments separately. Both include the same short paper joins as **仅优化纸片连接**, which retains the original line extraction and fills. Joins require repair, positive tracing distance, standard or strong cleanup, and zero manual stroke adjustment. Inspect remaining islands and narrow strokes before cutting.

**智能分区 · beta.1** preserves the mixed illustration mode from 2.1.0-beta.1. The new version uses local strokes to reconnect larger pieces, emphasizes facial features and subject contours and reduces repetitive background texture.

An amber message above the canvas flags complex light and shade in illustrations and photos. Compare bright and dark areas against the original to spot lost detail. Quick previews assess a smaller copy and can give a different warning. The message has no effect on conversion or export. Scans and finished cuts skip this check.

**原版插画 · v2.0** restores the previous algorithm. Presets without this setting, scans and external PS line guides use the original pipeline. The library keeps its earlier defaults. Use `prepare(rgb, art_mode="mixed", denoise=2)` to opt in.

## Choose a photo converter

Select **自动识别** under **创作 → 来源** and press Ctrl+R to choose a photo algorithm locally. The panel shows the recommendation, the algorithm used and estimated area shares. Illustrations retain their separate workflow. Choose **混合场景** to blend portraits, clothing, buildings and landscapes in one photograph. This setting works with all three cutting techniques.

In any photo draft, choose **框选重算**, drag a rectangle and select a local photo algorithm and detail level. Press **只重算框内 · 六稿同步** to update the six drafts. Leave some room around the feature for a clean join. Use **撤销上次** to undo the latest region or **清空** to reset all regions. Regions replay in order when regenerating the same photo and are kept in session history. Inspect silhouettes, small distant structures and crowded scenes before cutting.

Choose **建筑与城市** under **创作 → 来源** for buildings, streets and interiors. Press Ctrl+R to regenerate. KoiCut follows the perspective of beams and window frames and traces curves along arches and eaves. Start with standard cleanup, detail 50 and background simplification 55%. Raise simplification to soften wall texture or Shift-click a feature to keep more detail. Use Ctrl+D to inspect roof tiles, glass reflections and neon signs. Check for disconnected pieces and add bridges where needed before cutting.

With line repair enabled and a nonzero tracing span, the architecture converter checks corner contacts along narrow diagonal strokes. Standard or strong cleanup with the manual stroke adjustment at zero also widens selected narrow sections of retained paper where space permits. Check the width and gaps at the intended print size before cutting.

KoiCut uses sky brightness, the surrounding light and saturated highlights to detect night scenes. For flooded signs it uses the remaining colour contrast to separate lettering. With standard or strong cleanup, tracing enabled, positive tracing distance and no manual stroke adjustment, short joins can connect substantial pieces across narrow gaps. Check detached paper before cutting. KoiCut separates glow from individual lights and gives prominent beams priority over fine pane patterns. Raise detail or lower background simplification for more window texture. Check small lettering, closely spaced lights and cables for lost strokes and loose pieces.

Choose **自然风景** under **创作 → 来源** for mountains, forests, dunes and coastlines. Press Ctrl+R after switching. Background simplification reduces fine texture across the scene. Raise it to simplify ripples and foliage or lower it to retain faint details. Shift-click to emphasize one area and click **恢复全景处理** to clear the selection. Check distant ridgelines, mist and reflections at full size before cutting.

The landscape converter treats cloud contours, tree crowns and ripples separately. Reduce detail if the sky looks crowded. Check for disconnected branches after recovering foliage. Faint ridges in dense fog and very dark reflections may still merge.

The converter checks groups of upright and leaning trunks, colour differences along forest paths, and matching detail across a waterline. With background simplification enabled, standard and strong cleanup also remove compact, low-contrast flecks. Shift-click to protect a small subject or lower the cleanup setting. Inspect the retained pieces before cutting.

Choose **全身与多人** for full-length figures, pairs and group photos. With background simplification enabled, KoiCut can use the bundled [NanoDet](koicut/models/NanoDet-SOURCE.txt) model to find distant people across the frame and in smaller crops. It checks their silhouettes up close with PP-HumanSeg, even when no face is visible. The face count only includes detected faces.

Shift-click to give one area extra detail. Press Ctrl+D to compare the draft with the source. Check the back row and the edges of the frame, then zoom in on hands, feet and accessories. Tiny or overlapping people, motion blur and objects separated from the body can still cause gaps. Lower background simplification to keep more of the scene or set it to zero to skip segmentation.

Portrait conversion softens broad cheek shadows and adjusts contrast along the eyes and lips. It uses photographic edges and foreground confidence to repair gaps along the cheeks. Background simplification also fades other detected faces to the sides of the subject. Overlapping figures and bodies with no visible face can remain. Check the gaze, mouth shape and silhouette at close range before cutting.

Choose **写实人像** under **创作 → 来源** before opening a portrait, or press Ctrl+R after switching. Shift-click a face to choose the closest detection or set the focus manually if detection fails. Set background simplification to zero to retain the environment. Side profiles, occlusion and small faces can reduce fidelity. Scanned and attached guides use **插画**. Bundled [YuNet](koicut/models/YuNet-SOURCE.txt) and [PP-HumanSeg](koicut/models/PPHumanSeg-SOURCE.txt) run offline to locate features and separate the foreground. KoiCut does not identify people.

## Create a draft

1. **Open** (`打开原图`, `Ctrl+O`): PNG, JPEG, TIFF, WebP or BMP, up to 40 megapixels. `Ctrl+Shift+O` tries a reduced preview first. Generate at source resolution before judging fine gaps.
2. **Create** (`创作`): keep dark lines, cut light lines, or mix the two locally. In mixed mode, `Shift` + left click prioritizes detail around that point. Adjust cleanup, detail and optional contour emphasis. `Ctrl+R` regenerates the drafts. Only the custom draft responds to the ink bias.
3. **Compare** (`同步对照`, `Ctrl+D`): pan and zoom both views together, slide the divider, or blend the two. Hold Space to see the base image. Use `←` / `→` on the main canvas to select another draft. `Ctrl+0` fits the view; `Ctrl+1` maps one source pixel to one screen pixel. `Tab` hides the panel; `F11` toggles full screen.
4. **Review** (`结构`): gray is the largest piece, red marks islands, and orange marks narrow centerlines below your reference width. `N` jumps to the next island. Diagonal corner contact does not connect paper. A single connected component does not guarantee that fine cuts will hold.
5. **Export** (`Ctrl+E`): each export creates a new directory. `04` is the selected binary mask. Use **检测 PS 成稿** to check a flattened black-and-white PNG or TIFF after editing.

Automatic mode can select light cuts for dark scenes and mixed cuts for dense color ornament. Use **并排试算** to compare all three techniques with linked zoom. After generating the selected draft at full resolution, **复核试算** highlights up to 40 of the largest changes in fill. Check thin lines and holes separately. File previews now decode the source before resizing, which can increase peak memory. The structure panel samples possible gaps across the image and supports jumping by number, with up to 10,000 locations.

![Synchronized comparison, wipe and overlay using the built-in example](docs/compare.gif)

**History** (`历史`) keeps up to 12 selected masks and their parameters for the current input. Stars protect favorites from first eviction. Save a PNG and parameters before switching images, changing the attached guide or closing the window.

## Refinement and print

- In the trace view, red marks recovered source strokes. Blue marks proposed white strokes skipped because at least one variant would split or lose retained paper. In the emphasis view, teal marks widened pixels. These overlays are review aids.
- **几何与连接** measures approximate line widths, gaps and distances, compares A4/A3/A2, and identifies dense regions. Calibrate the on-screen ruler before using actual size. Candidate connections to the largest piece are suggestions only. You can export a separate transparent 1 px guide; the draft stays intact.
- In Photoshop, stack `03` then `02` over a white background for dark-line work or the `00` black background for light-line work. Mixed cuts use white, `03`, `02`, then `02b` from bottom to top. Keep `11`, `11b`, `11c` and candidate guides out of the final cut.
- **增强** exports SVG, physical-size PDF and enlarged black-and-white PNG/TIFF. The default continuous outline tolerance is 0.32 source pixels. Set it to zero to retain pixel steps. Optional longer Bézier segments reduce nodes. Raster enlargement is limited to 160 MP and 30,000 px per side. Print at 100% actual size.
- **成品展示** exports a separate presentation PNG with paper texture, lighting and a custom backdrop. Use the binary draft for cutting.

## Build from source

In PowerShell, with 64-bit Python 3.14:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m koicut
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe release.py
```

The first build fetches third-party license texts if they are not cached. The build script extracts and checks the archive, then writes the ZIP and SHA-256 file to `output/release/`.

[MIT](LICENSE). Bundled dependencies retain their respective licenses.
