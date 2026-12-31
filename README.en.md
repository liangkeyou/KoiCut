# KoiCut · Paper-cut draft extraction

[中文](README.md) · [Windows downloads](https://github.com/liangkeyou/KoiCut/releases/latest) · [Changelog](CHANGELOG.md) · [Issues](https://github.com/liangkeyou/KoiCut/issues/new/choose)

KoiCut turns an illustration into six black-and-white drafts for hand-cut paper. **Keep black; cut away white.** Compare the drafts, locate disconnected pieces, and finish the design in Photoshop. Image processing runs locally on the CPU with no account or model download.

![Built-in drawing, automatically extracted draft and simulated ivory paper on indigo](docs/process.png)

The flower above the branch is still detached. The mockup on the right is a visualization, not a finished physical cut. Screenshots show [KoiCut 1.1.0](https://github.com/liangkeyou/KoiCut/releases/tag/v1.1.0). The desktop interface is in Chinese.

## Run on Windows 10 / 11 x64

Download the `Windows-x64.zip` asset from Releases, extract the entire folder, and launch `KoiCut.exe` beside `_internal`. The portable build includes Python. The built-in example opens automatically.

1. **Open** (`打开原图`, `Ctrl+O`): PNG, JPEG, TIFF, WebP or BMP, up to 40 megapixels. `Ctrl+Shift+O` tries a reduced preview first. Generate at source resolution before judging fine gaps.
2. **Create** (`创作`): keep dark lines, cut light lines, or mix the two locally. In mixed mode, `Shift` + left click prioritizes detail around that point. Adjust cleanup, detail and optional contour emphasis. `Ctrl+R` regenerates the drafts. Only the custom draft responds to the ink bias.
3. **Compare** (`同步对照`, `Ctrl+D`): pan and zoom both views together, slide the divider, or blend the two. Hold Space to see the base image. Use `←` / `→` on the main canvas to select another draft. `Ctrl+0` fits the view; `Ctrl+1` maps one source pixel to one screen pixel. `Tab` hides the panel; `F11` toggles full screen.
4. **Review** (`结构`): gray is the largest piece, red marks islands, and orange marks narrow centerlines below your reference width. `N` jumps to the next island. Diagonal corner contact does not connect paper. A single connected component does not guarantee that fine cuts will hold.
5. **Export** (`Ctrl+E`): each export creates a new directory. `04` is the selected binary mask. Use **检测 PS 成稿** to check a flattened black-and-white PNG or TIFF after editing.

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
