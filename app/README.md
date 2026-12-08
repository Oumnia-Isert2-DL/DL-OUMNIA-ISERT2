# 5G Planning Studio V1.0

Studio runs the released V2.1 Potsdam model on aerial imagery and lets you inspect the three predicted land-cover classes around potential radio sites. The browser UI and model run on the same Windows computer. A warmed server needs only a browser for the classroom demonstration.

## First installation on Windows

Open PowerShell in the project. Use Python 3.11, Git LFS and Node.js with npm (tested with Node 24.11.1). These commands reuse the project's Python environment.

```powershell
Set-Location 'C:\Users\Nadelta\Documents\5G DL'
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
Set-Location 'C:\Users\Nadelta\Documents\5G DL'
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-Studio.ps1
```

Open [5G Planning Studio](http://127.0.0.1:8765). The launcher builds the frontend on its first run, then serves its static files and the API together on loopback. Look for the CPU/model status indicator.

1. From **Overview**, open **Segmentation**.
2. Choose **Use demo image** or drop a PNG/JPEG. Check the filename, dimensions and preview, then choose **Run segmentation**.
3. Use **Compare** to pan the original and prediction together. **Mask** shows class boundaries. **1:1** switches to native pixel size. Adjust class visibility or opacity for the overlay.
4. Inspect the per-class pixel counts. Download individual exports or **Download all (.zip)**. Reset the workspace to discard the active image and prediction.
5. Open **Dataset**, **Experiments** and **Architecture** to inspect the partition, saved results and tensor shapes.

Press **Ctrl+C** in the launch window to shut down. Closing a browser tab leaves the server running. The server holds one active scene in memory. Replacing it, resetting the workspace or stopping the process releases that scene. Multiple tabs share the same workspace. Downloads go to the location selected by your browser.

## Input limits and scientific interpretation

The service accepts single-frame PNG and JPEG files up to 12 MiB, 4,194,304 pixels total and 8,192 pixels on either side. It checks and decodes the content before replacing the active scene. The model receives RGB at the original resolution. The verified pipeline normalizes with ImageNet statistics, pads incomplete 128 × 128 tiles by repeating edge pixels, predicts each tile in evaluation/inference mode, then trims padding during reconstruction. A single active operation, a batch size of one and up to four CPU threads bound resource use.

Buildings are blue (#2776D2), trees and low vegetation share green (#28A65A), and roads and paved surfaces are gray (#888F99). Pixel counts come from the reconstructed class IDs. External imagery has unknown accuracy without matching ground truth. Resolution, viewpoint, image compression and regional differences can change predictions. An area measurement needs a verified ground sampling distance. Radio coverage and propagation require additional measurements and modelling.

## Local HTTP API

The machine-readable [OpenAPI contract](http://127.0.0.1:8765/openapi.json) is served locally. All routes below are relative to `/api`. Supply an opaque scene ID returned by upload or demo selection. If another tab replaces the active scene, its previous ID expires.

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
| GET /examples/{release}/{example} | Archived evaluation sheet or one panel selected with panel=rgb, gt, prediction or overlay. Release and example keys come from /science |
| GET /demo-image and GET /overview.jpg | Bundled aerial demo and display overview |

The raw PNG is an 8-bit single-channel image with values 0, 1 and 2. All three PNG exports retain the input dimensions. CSV reports per-class pixel counts and percentages. JSON also includes source image information, model version and SHA-256, inference device, elapsed seconds and overlay settings. The ZIP contains those five files. Set `opacity` from 0 to 1 and `visible` from 0 to 7 for overlay export. Visibility is a bit mask with bits 1, 2 and 4 representing buildings, vegetation and paving. The default overlay uses 0.45 opacity and all classes. Export settings leave the underlying class IDs and statistics intact.

HTTP 409 signals an operation in progress or a requested result that is not ready. Errors for unsupported formats, oversized data or undecodable content include a description. HTTP 503 on inference means the release needs attention. Check the health response and restart after restoring the weights.

## Implementation and extension point

```text
Start-Studio.ps1
app/
  README.md, VERIFICATION.md, requirements.txt
  assets/                  demo RGB, provenance, overview image
  backend/
    inference.py           release verification, active scene, prediction and exports
    schemas.py             typed health, image, status and result contracts
    science.py             archived evidence readers
    main.py                FastAPI routes, admission and static serving
  frontend/
    package.json, package-lock.json, index.html
    tsconfig.json, vite.config.ts, playwright.config.ts
    public/studio.svg
    src/
      main.tsx, data.ts, studio.css
      components/          shared UI, gallery and native-resolution inspector
      pages/               overview, segmentation and research pages
    tests/studio.spec.ts
  tests/                   release, inference, HTTP and export acceptance tests
  screenshots/             five real browser captures
```

The inference adapter calls the release's `segmentation.evaluation.load_best` and `predict`, and `segmentation.image_viewer.stitch`. Its canonical result is the native-resolution class-index array. A later planning component can consume that array or the raw PNG, using the result contract for class counts and provenance. Presentation layers and export styling are separate.

The demo is a byte-identical copy of the tracked Potsdam training tile identified in [demo.json](assets/demo.json). The overview is a reduced display mosaic from Potsdam training scene 5_12. The Dataset page uses the saved paired preparation previews. Benchmark panels use archived V1 and V2.1 Test evidence. The V2 candidate is attributed to the project record. Recovered V2.1 training rows retain their original numerical precision and the missing epoch is explicit. [Release audit](../docs/release_audit.md)

## Development and verification

After editing frontend sources, run `npm.cmd --prefix app/frontend run build` and refresh. Alternatively, run `npm.cmd --prefix app/frontend run dev` alongside the backend and use the Vite address on port 5173. The dev server proxies API requests to port 8765. Restart the launcher after editing backend code.

For acceptance commands, screenshots, measured CPU timings and working-set observations, see the [verification record](VERIFICATION.md).
