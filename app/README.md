# 5G Planning Studio V1.2

Studio runs the released V2.1 Potsdam model on aerial imagery and lets you inspect the three predicted land-cover classes around potential radio sites. The browser UI and model run on the same Windows computer. A warmed server needs only a browser for the classroom demonstration.

## First installation on Windows

Open PowerShell in the project. Use Python 3.11, Git LFS and Node.js with npm (tested with Node 24.11.1). These commands reuse the project's Python environment.

```powershell
Set-Location 'C:\Users\Nadelta\Documents\5G DL V1.2'
# For a fresh checkout only, create the environment and install the project's CPU stack.
if (!(Test-Path .venv\Scripts\python.exe)) {
    py -3.11 -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements-training.txt
}
.\.venv\Scripts\python -m pip install -r app/requirements.txt
npm.cmd ci --prefix app/frontend
```

If an existing environment lacks PyTorch, install the repository's pinned CPU stack with ` .\.venv\Scripts\python -m pip install -r requirements-training.txt `. A fresh checkout needs one materialized release file, `models/releases/v2.1/best.pt`. If it is missing or contains only an LFS pointer, fetch that file from the repository root:

```powershell
git lfs pull --include="models/releases/v2.1/best.pt" --exclude=""
```

The server verifies its 74,313,813-byte size and SHA-256 against the release record before loading. The scientific dashboards and bundled demo use tracked files. The full dataset is optional. Initial package installation or Git LFS retrieval requires network access.

## Launch and demonstrate

```powershell
Set-Location 'C:\Users\Nadelta\Documents\5G DL V1.2'
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-Studio.ps1
```

Open [5G Planning Studio](http://127.0.0.1:8766). The launcher builds the frontend on its first run or when it finds an earlier UI version, then serves its static files and the API together on loopback. Look for the CPU/model status indicator.

1. From **Home**, choose **Apply Segmentation**.
2. Choose **Use demo image** or drop a PNG/JPEG. Check the filename, dimensions and preview, then choose **Run segmentation**.
3. Use **Compare** to pan the original and prediction together. **Mask** shows class boundaries. **1:1** switches to native pixel size. Adjust class visibility or opacity for the overlay.
4. Inspect the per-class pixel counts. Download individual exports or **Download all (.zip)**. Reset the workspace to discard the active image and prediction.
5. Choose **Analyze Obstacle Density** to inspect or export zones from the same prediction.
6. Choose **Analyze line of sight**, click a paved observation pixel and inspect individual target rays.
7. Open **Dataset**, **Analytics** and **Architecture** to explore partition counts, training and Test evidence, and the original project diagrams.

Press **Ctrl+C** in the launch window to shut down. Closing a browser tab leaves the server running. The server holds one active scene in memory. Replacing it, resetting the workspace or stopping the process releases that scene. Multiple tabs share the same workspace. Downloads go to the location selected by your browser.

## Input limits and scientific interpretation

The service accepts single-frame PNG and JPEG files up to 12 MiB, 4,194,304 pixels total and 8,192 pixels on either side. It checks and decodes the content before replacing the active scene. The model receives RGB at the original resolution. The verified pipeline normalizes with ImageNet statistics, pads incomplete 128 × 128 tiles by repeating edge pixels, predicts each tile in evaluation/inference mode, then trims padding during reconstruction. A single active operation, a batch size of one and up to four CPU threads bound resource use.

Buildings are blue (#2776D2), trees and low vegetation share green (#28A65A), and roads and paved surfaces are gray (#888F99). Pixel counts come from the reconstructed class IDs. External imagery has unknown accuracy without matching ground truth. Resolution, viewpoint, image compression and regional differences can change predictions. An area measurement needs a verified ground sampling distance. Radio coverage and propagation require additional measurements and modelling.

## Local HTTP API

The machine-readable [OpenAPI contract](http://127.0.0.1:8766/openapi.json) is served locally. All routes below are relative to `/api`. Supply an opaque scene ID returned by upload or demo selection. If another tab replaces the active scene, its previous ID expires.

| Method and route | Input or response |
| --- | --- |
| GET /health | App/model versions, CPU device, model availability, initialization count and recovery message |
| POST /scenes?filename=demo.png | Raw PNG/JPEG bytes as the request body. Returns HTTP 201 and an ID, sanitized display filename, dimensions and original byte count |
| POST /demo | Select the bundled aerial image and return the same image contract |
| GET /scenes/{id}/original | Native-resolution RGB preview as PNG |
| POST /scenes/{id}/run | Start one real inference job. Returns HTTP 202 |
| GET /scenes/{id} | Stage, completed/total tiles and any error. On completion the result contains elapsed seconds, device, model fingerprint, image details and class counts/percentages |
| DELETE /scenes/{id} | Release the active scene and mask. Returns HTTP 204 |
| GET /scenes/{id}/exports/{kind} | Choose raw, color, overlay, csv, json or zip. Set download=false for inline use |
| GET /science | Read release metrics, scene counts, class contract, training history, model metadata and demo provenance |
| GET /dataset/{partition} | Archived paired sample PNG for train, val or test |
| GET /active | Current scene status and result, or JSON null |
| GET /scenes/{id}/density | Native grid counts, dimensions, settings, aggregate distributions, minimum/maximum cell indices, interpolation palette and calculation duration |
| GET /scenes/{id}/density/{kind} | Native PNG for weighted, combined (raw), building, vegetation, paved or overlay. Other formats are csv, json and zip |
| GET /diagrams/{name}/{format} | architecture and workflow support xml and svg. toolchain supports its archived svg. Set download=true to save |
| GET /demo-image and GET /overview.jpg | Bundled aerial demo and display overview |

The raw PNG is an 8-bit single-channel image with values 0, 1 and 2. All three PNG exports retain the input dimensions. CSV reports per-class pixel counts and percentages. JSON also includes source image information, model version and SHA-256, inference device, elapsed seconds and overlay settings. The ZIP contains those five files. Set `opacity` from 0 to 1 and `visible` from 0 to 7 for overlay export. Visibility is a bit mask with bits 1, 2 and 4 representing buildings, vegetation and paving. The default overlay uses 0.45 opacity and all classes. Export settings leave the underlying class IDs and statistics intact.

HTTP 409 signals an operation in progress or a requested result that is not ready. Errors for unsupported formats, oversized data or undecodable content include a description. HTTP 503 on inference means the release needs attention. Check the health response and restart after restoring the weights.

## Weighted obstacle density

Select a preset or custom grid size (8–1024 px). Blocks start at the top left and include every original pixel exactly once. For each cell, the weighted index is 100 × (wb Nb + wv Nv + wp Np) / N. Default weights are 1.0 for buildings, 0.4 for vegetation and 0.0 for paving. Raw obstacle occupancy remains 100 × (Nb + Nv) / N. Global indices use the original class totals. Partial boundary cells contribute their actual pixel count. These coefficients are engineering heuristics. Vegetation includes both grass and trees.

Density requests accept `size`, `low`, `mid`, `high`, `wb`, `wv` and `wp`. Require 0 ≤ wp ≤ wv ≤ wb ≤ 1. The default classification cutoffs are 25%, 50% and 75% of the weighted index. Each cutoff belongs to the higher category. Cell IDs are row-major. Coordinates start at zero and exclude the right and bottom edges. Schema version 2 exports coefficients, raw occupancy, weighted and class-specific statistics, bounds and provenance. The ZIP includes five native heatmaps, the overlay, CSV and JSON. Overlay controls are `mode`, `opacity`, `lines` and `line_opacity`.

## Probable LoS — 2D Geometric Analysis

Choose **Line of Sight** from Home, Segmentation or Obstacle Density. Click a paved pixel, then click a target to inspect its exact ray and the classes encountered. Choose **Place observer** to move it. Changing radius or sampling step clears stale results. **Recalculate** reuses your observer. Replacing the image invalidates the previous scene ID.

| GET route relative to /api/scenes/{id} | Output |
| --- | --- |
| /los/view | Native paletted map as a PNG data URL, class counts, evaluated and unevaluated pixels, ray count, duration, parameters and model provenance |
| /los/ray | Ordered touched pixels, encountered semantic class IDs and exact target classification |
| /los/map, /los/overlay | Native color map or overlay PNG |
| /los/csv, /los/json, /los/zip | Class statistics and analysis parameters, or the complete four-file bundle |

All LoS routes take zero-based integer observer coordinates `x`, `y`, a Euclidean `radius` (1–4096 px, default 128) and a sampling `step` (1–256 px, default 8). The ray endpoint also requires `tx`, `ty`. Overlay opacity ranges from zero to one. Invalid observations or excessive work return 422, a stale scene returns 404, and incomplete segmentation returns 409.

Integer supercover traversal includes both endpoints and both neighboring pixels at exact diagonal corner crossings. A building anywhere blocks the ray. Otherwise vegetation marks it vegetation-affected. Paving alone is potentially clear. The paved origin has a clear zero-length path. Density weights have no role in tracing.

Step 1 evaluates every in-range pixel. A larger step samples centers of blocks in the image-clipped analysis bounding box. When a block center lies outside the disk, its nearest in-block point to the observer represents the in-range portion. The map applies the sample classification to that portion and enforces each pixel’s actual endpoint class. The exact selected-target ray can differ from the coarse estimate. Pixels outside the disk are unevaluated. Percentages use evaluated pixel counts. Native map PNG indices 0–3 denote clear, vegetation-affected, building-obstructed and unevaluated. A conservative four-million-visit limit rejects expensive maps and asks for an explicit change in step or radius.

RGB supplies no obstacle height, antenna or terrain elevation, or frequency-dependent propagation inputs. This model cannot establish 3D LoS, Fresnel clearance, signal strength, coverage, RSRP, SINR or measured attenuation. The ITU references describe physical building blockage and vegetation effects. The coefficients in Studio are user-selected heuristics. [ITU-R P.1410-6, §§2.1 and 4.1](https://www.itu.int/rec/R-REC-P.1410-6-202308-I/en) · [ITU-R P.833-10, Attenuation in vegetation](https://www.itu.int/rec/R-REC-P.833-10-202109-I/en)

## Analytics

The single dashboard shows five release KPIs, V2.1 loss and Validation mIoU, six absolute learning rates, V1 versus V2.1 Test scores and a confusion matrix. Epoch filters affect the training charts. Scene filters affect Test charts. The top KPIs retain their published global population. Matrix row percentages use the full ground-truth row denominator. Charts offer series toggles and filtered CSV/SVG downloads.

Epoch 23 is the selected checkpoint. Original observations end at 34, epoch 35 is missing, and Kaggle epochs 36–40 retain display precision. The later learning rates are explicitly scheduled from the training implementation. V2 has no independent Test result.

## Original diagrams

The network and presentation workflow tabs read the two original Draw.io XML files. The bundled SVGs were rendered by decoding the original mxGraph model with the official diagrams.net viewer, preserving labels, edges and layout. An additional tab displays the original published VS Code/GitHub/Colab toolchain SVG. The archive has no editable XML for this third diagram. The app serves all three offline. [Architecture XML](../docs/diagrams/VGGNET%20Architecture.xml) · [Workflow XML](../docs/diagrams/workflow_pipeline_5g.drawio.xml) · [Toolchain SVG](../docs/diagrams/workflow-preview.svg)

To reproduce the two renderings with an existing official viewer bundle and Edge, run `node app/frontend/render-diagrams.cjs C:/path/to/viewer-static.min.js`. The bundle used here had SHA-256 `fa771ed674e879aaea50a9fe3fb5133c1be084c3943e8186313d28734b84ddce`. The offline viewer serves the generated SVGs directly and offers both source and rendered downloads.

## Implementation and extension point

```text
Start-Studio.ps1
app/
  README.md, VERIFICATION.md, requirements.txt
  assets/                  demo imagery, rendered diagrams, V1 checkpoint history
  backend/
    inference.py           release verification, active scene, prediction and exports
    density.py             native grid, categories, heatmaps and serialization
    los.py                 native supercover geometry, statistics and exports
    schemas.py             typed health, image, status and result contracts
    science.py             archived evidence readers
    main.py                FastAPI routes, admission and static serving
  frontend/
    package.json, package-lock.json, index.html
    tsconfig.json, vite.config.ts, playwright.config.ts
    public/studio.svg
    src/
      main.tsx, data.ts, studio.css
      components/          shared UI, charts, map viewport and segmentation inspector
      pages/               seven application pages
    tests/studio.spec.ts
  tests/                   release, inference, HTTP and export acceptance tests
  screenshots/             browser captures of all pages, dashboard views and original diagrams
```

The inference adapter calls the release's `segmentation.evaluation.load_best` and `predict`, and `segmentation.image_viewer.stitch`. Its canonical result is the native-resolution class-index array. The density service consumes these IDs directly. Future planning modules can consume the versioned grid metadata and raw mask with their source provenance. Presentation layers and export styling are separate.

The demo is a byte-identical copy of the tracked Potsdam training tile identified in [demo.json](assets/demo.json). The overview is a reduced display mosaic from Potsdam training scene 5_12. The Dataset page uses the saved paired preparation previews. Benchmark panels use archived V1 and V2.1 Test evidence. The V2 candidate is attributed to the project record. Recovered V2.1 training rows retain their original numerical precision and the missing epoch is explicit. [Release audit](../docs/release_audit.md)

## Development and verification

After editing frontend sources, run `npm.cmd --prefix app/frontend run build` and refresh. Alternatively, run `npm.cmd --prefix app/frontend run dev` alongside the backend and use the Vite address on port 5173. The dev server proxies API requests to port 8766. Restart the launcher after editing backend code.

The remaining roadmap starts with antenna placement, shadow-based height estimation, architecture comparison and final integration.

For acceptance commands, screenshots, measured CPU timings and working-set observations, see the [verification record](VERIFICATION.md).
