# 5G Planning Studio V3.0.7

Studio runs segmentation Model V2.1 locally. The analysis tools reuse one native prediction. [Current screenshots](../README.md#studio)

LoS and placement reuse one segmentation. LoS traces geometric rays. Placement marks one eligible rooftop near the paved-area barycenter on the original image. [Earlier geospatial evaluation](archive/geospatial.md) · [Historical verification](archive/verification.md)

## Docker deployment

Use Git LFS and Docker Compose v2 with Linux containers on x86-64. The build needs network access to obtain base images and packages. The running service needs no cloud API, GPU or dataset. Clone without downloading the historical dataset using the following shell commands.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2.git
cd DL-OUMNIA-ISERT2
git config --local lfs.fetchinclude models/releases/v2.1/best.pt
git lfs pull
docker compose up --build
```

For an existing checkout use `git lfs pull --include="models/releases/v2.1/best.pt" --exclude=""` to fetch just the release. The local fetch filter above persists in that clone. Remove it with `git config --local --unset lfs.fetchinclude` before fetching other LFS objects.

Open [Studio](http://localhost:8769) after startup. Check [health](http://localhost:8769/api/health) for `available=true`, CPU and one model load. Use `docker compose ps` to inspect health and `docker compose down` to stop. Set `STUDIO_PORT` to change the loopback port. The service listens on 0.0.0.0:8769 inside its container. The Node stage builds the UI and the Python stage verifies the 74,313,813-byte checkpoint against the pinned SHA-256. Startup checks the model, selected epoch and manifest again. The container uses a non-root UID, read-only root filesystem, temporary memory-backed /tmp and in-memory scenes. Downloads go to the browser. Rebuilding never requires the training dataset.

**Historical reference.** The Compose override still mounts `app/reference` read-only for reproducing V3.0.3. Neither active feature uses DSM/nDSM or shadow-derived heights, even for the demo.

For a disposable smoke test use `docker compose up --build -d --wait`, then `python app/tests/container_smoke.py` on the host from the repository root. This uploads the demo into an empty instance and checks CPU inference, exports, diagrams and placement. The [container workflow](../.github/workflows/studio.yml) repeats it on Ubuntu and records size, memory and health.

## First installation on Windows

Open PowerShell in the project. Use Python 3.11, Git LFS and Node.js with npm (tested with Node 24.11.1). These commands reuse the project's Python environment.

```powershell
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
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-Studio.ps1
```

Open [5G Planning Studio](http://127.0.0.1:8769). The launcher builds the frontend on its first run or when it finds an earlier UI version, then serves its static files and the API together on loopback. Look for the CPU/model status indicator.

1. From **Home**, choose **Apply Segmentation**.
2. Choose **Use demo image** or drop a PNG/JPEG. Check the filename, dimensions and preview, then choose **Run segmentation**.
3. Use **Compare** to pan the original and prediction together. **Mask** shows class boundaries. **1:1** switches to native pixel size. Adjust class visibility or opacity for the overlay.
4. Inspect the per-class pixel counts. Download individual exports or **Download all (.zip)**. Reset the workspace to discard the active image and prediction.
5. Choose **Analyze Obstacle Density** to inspect or export zones from the same prediction.
6. Open **Line of Sight**. Choose the three heights, select a paved pixel or roof, then click a target. Editing the building height automatically updates the map and selected ray. Use **Recalculate** after changing the mount or receiver. [Example](screenshots/line_of_sight.png)
7. Open **Antenna Placement** and select **Run placement**. Inspect the [single rooftop marker](screenshots/antenna_placement.png) and its coordinates or download the result.
8. Open **Analytics** and **Architecture** for training and Test evidence and the original project diagrams.

Studio defaults to dark mode. Use the sun or moon in the header to switch themes. The browser stores the preference locally. Map colors are identical in both themes.

Press **Ctrl+C** in the launch window to shut down. Closing a browser tab leaves the server running. The server holds one active scene in memory. Replacing it, resetting the workspace or stopping the process releases that scene. Multiple tabs share the same workspace. Downloads go to the location selected by your browser.

## Input limits and scientific interpretation

The service accepts single-frame PNG and JPEG files up to 12 MiB, 4,194,304 pixels total and 8,192 pixels on either side. It checks and decodes the content before replacing the active scene. The model receives RGB at the original resolution. The verified pipeline normalizes with ImageNet statistics, pads incomplete 128 × 128 tiles by repeating edge pixels, predicts each tile in evaluation/inference mode, then trims padding during reconstruction. A single active operation, a batch size of one and up to four CPU threads bound resource use.

Buildings are blue (#2776D2), trees and low vegetation share green (#28A65A), and roads and paved surfaces are gray (#888F99). Pixel counts come from the reconstructed class IDs. External imagery has unknown accuracy without matching ground truth. Resolution, viewpoint, image compression and regional differences can change predictions. An area measurement needs a verified ground sampling distance. Radio coverage and propagation require additional measurements and modelling.

## Local HTTP API

The machine-readable [OpenAPI contract](http://127.0.0.1:8769/openapi.json) is served locally. All routes below are relative to `/api`. Supply an opaque scene ID returned by upload or demo selection. If another tab replaces the active scene, its previous ID expires.

| Method and route | Input or response |
| --- | --- |
| GET /scenes/{id}/placement/{kind} | view, png, csv, json or zip. Uses the active scene and paved-area barycenter. The recommendation is null when no eligible roof exists. |
| GET /health | App/model versions, CPU device, model availability, initialization count and recovery message |
| POST /scenes?filename=demo.png | Raw PNG/JPEG bytes as the request body. Returns HTTP 201 and an ID, sanitized display filename, dimensions and original byte count |
| POST /demo | Select the bundled aerial image and return the same image contract |
| GET /scenes/{id}/original | Native-resolution RGB preview as PNG |
| POST /scenes/{id}/run | Start one real inference job. Returns HTTP 202 |
| GET /scenes/{id} | Stage, completed/total tiles and any error. On completion the result contains elapsed seconds, device, model fingerprint, image details and class counts/percentages |
| DELETE /scenes/{id} | Release the active scene and mask. Returns HTTP 204 |
| GET /scenes/{id}/exports/{kind} | Choose raw, color, overlay, csv, json or zip. Set download=false for inline use |
| GET /science | Read release metrics, scene counts, class contract, training history, model metadata and demo provenance |
| GET /active | Current scene status and result, or JSON null |
| GET /scenes/{id}/density | Native grid counts, dimensions, settings, aggregate distributions, minimum/maximum cell indices, interpolation palette and calculation duration |
| GET /scenes/{id}/density/{kind} | Native PNG for weighted, combined (raw), building, vegetation, paved or overlay. Other formats are csv, json and zip |
| GET /diagrams/{name}/{format} | architecture and workflow support xml and svg. toolchain supports its archived svg. Set download=true to save |
| GET /demo-image and GET /overview.jpg | Bundled aerial demo and display overview |

The raw PNG is an 8-bit single-channel image with values 0, 1 and 2. All three PNG exports retain the input dimensions. CSV reports per-class pixel counts and percentages. JSON also includes source image information, model version and SHA-256, inference device, elapsed seconds and overlay settings. The ZIP contains those five files. Set `opacity` from 0 to 1 and `visible` from 0 to 7 for overlay export. Visibility is a bit mask with bits 1, 2 and 4 representing buildings, vegetation and paving. The default overlay uses 0.45 opacity and all classes. Export settings leave the underlying class IDs and statistics intact.

HTTP 409 signals an operation in progress or a requested result that is not ready. Errors for unsupported formats, oversized data or undecodable content include a description. HTTP 503 on inference means the release needs attention. Check the health response and restart after restoring the weights.

## Weighted obstacle density

Select a preset or custom grid size (8–1024 px). Blocks start at the top left and include every original pixel exactly once. For each cell, the weighted index is 100 × (wb Nb + wv Nv + wp Np) / N. Default weights are 1.0 for buildings, 0.4 for vegetation and 0.0 for paving. Raw obstacle occupancy remains 100 × (Nb + Nv) / N. Global indices use the original class totals. Partial boundary cells contribute their actual pixel count. These coefficients are engineering heuristics. Vegetation includes both grass and trees.

The [density dashboard](screenshots/obstacle_density.png) shows global indices, the heatmap and selected zone. Detailed grid statistics remain in the exports.

Density requests accept `size`, `low`, `mid`, `high`, `wb`, `wv` and `wp`. Require 0 ≤ wp ≤ wv ≤ wb ≤ 1. The default classification cutoffs are 25%, 50% and 75% of the weighted index. Each cutoff belongs to the higher category. Cell IDs are row-major. Coordinates start at zero and exclude the right and bottom edges. Schema version 2 exports coefficients, raw occupancy, weighted and class-specific statistics, bounds and provenance. The ZIP includes five native heatmaps, the overlay, CSV and JSON. Overlay controls are `mode`, `opacity`, `lines` and `line_opacity`.

## Retired features

V3.0.5 removes the standalone shadow-based Building Height Estimation and Dataset pages and their inspection, export and sample endpoints. Historical research, dataset splits and evaluation records remain intact. The [V3.0.4 release](https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2/tree/app-v3.0.4) documents the former tools. LoS still uses assumed building heights. Placement retains fixed height assumptions in export metadata.

## Height-aware geometry

All images use flat ground at 0 m. Each building pixel remaining after automatic transient suppression receives the same assumed height H (default 15 m). Roads, paving and suppressed vehicles cannot block the ray. Vegetation remains at ground level because its height is unknown. Real trees can obstruct paths classified clear here.

**Line of Sight** accepts `building_height`, `mount` and `receiver` in metres. Each must be finite, positive and at most 1,000. The default Tx mount is 10 m above the observer base. Ray analysis displays effective Tx above ground. A rooftop transmitter starts at H + mount (25 m by default), a paved observer at mount (10 m). Rx defaults to 1.5 m above ground.

For each touched pixel, project its center onto the segment to obtain fractional progress t. The geometric ray height is **z(t) = (1 − t) × z_tx + t × z_rx**. A building at or above that height obstructs the ray, including the initial roof if the ray descends through it. Exact inspection shows the first blocking pixel and its assumed height alongside the ray height. Both maps and inspection use the same comparison.

## Line of sight

Choose **Line of Sight** from Home, Segmentation or Obstacle Density. Click a roof or paved pixel, then click a target to inspect its exact ray and the first obstruction. Choose **Place observer** to move it. **Recalculate** reuses the observer and inspected target. Replacing the image invalidates the previous scene ID.

| GET route relative to /api/scenes/{id} | Output |
| --- | --- |
| /los/view | Native paletted map as a PNG data URL, class counts, evaluated and unevaluated pixels, ray count, duration, parameters and model provenance |
| /los/ray | Ordered touched pixels, encountered semantic class IDs and exact target classification |
| /los/map, /los/overlay | Native color map or overlay PNG |
| /los/csv, /los/json, /los/zip | Class statistics and analysis parameters, or the complete four-file bundle |

All LoS routes use zero-based integer observer coordinates `x`, `y`. The app covers the image diagonal and automatically selects a sample step within the ray budget. API clients may override `radius` (1–12000 px) and `step` (1–512 px). The ray endpoint also requires `tx`, `ty`. Overlay opacity ranges from zero to one.

Line of Sight uses the CPU tracer in `backend/visibility.py`, compiled by Numba. Supercover traversal includes both side contacts at corners. Grazing the corner of a paved pixel does not by itself end rooftop relaxation. The sampling step controls the ray statistics. The demo map independently evaluates native target pixels, so a single blocked sample cannot paint an entire block red. On large frames LoS reconstructs the regular display grid using categorical nearest neighbors at the native pixel coordinates. The reporting grid is separate. The nearest sample sets the display color only. Unknown samples, out-of-radius locations and excluded rooftop targets remain transparent. The API reports the display stride. Reconstructed pixels add no observations to the statistics or suitability score. Selecting a target traces a fresh exact ray, which may differ from its approximate display color near a boundary.

RGB supplies no obstacle height, antenna or terrain elevation, or frequency-dependent propagation inputs. This model cannot establish 3D LoS, Fresnel clearance, signal strength, coverage, RSRP, SINR or measured attenuation. The ITU references describe physical building blockage and vegetation effects. Grid-density coefficients are adjustable heuristics. Placement uses the separate rule below. [ITU-R P.1410-6, §§2.1 and 4.1](https://www.itu.int/rec/R-REC-P.1410-6-202308-I/en) · [ITU-R P.833-10, Attenuation in vegetation](https://www.itu.int/rec/R-REC-P.833-10-202109-I/en)

## Antenna placement

Select **Run placement** to show one marker at the recommended pixel on the original image. Coordinates are zero-based, with x increasing to the right and y down from the top left. Zoom, pan and fullscreen keep the marker anchored to that pixel. If no roof qualifies, the image stays unmarked.

**Automatic analysis.** Placement reuses the completed segmentation. SciPy labels eight-connected building components and computes a Euclidean distance transform with the image boundary treated as exterior. The heuristics scale with image dimensions via **s = max(0.5, √(W × H) / 512)**. Lengths use pixels and areas use pixel counts. This adjusts thresholds relative to the frame. Cropping, image scale and viewpoint can change which structures qualify. There is no assumed ground sampling distance.

**Rooftop eligibility.** A connected building must cover at least 1,200s² pixels and contain a point at least 11s pixels from the exterior. Its interior clearance is the larger of 9s and 38% of its peak interior distance. Each connected interior must retain at least 48s² pixels. A rejected structure can still obstruct a ray.

**Transient objects.** The model has no vehicle class. On a separate analysis mask, the initial building-shape filter flags objects meeting all these conditions.

- The component is fully inside the frame, covers 20s²–950s² pixels and has peak interior distance 2s–10s.
- Its longest bounding-box side is at most 48s, its box fill is at least 32%, and its principal-axis ratio is 1.3–3.5.
- In its bounding box expanded by ⌈6s⌉ pixels, excluding the component, at least 80% is paved and at most 5% is building.

Both features use a filtered copy. A suppressed vehicle does not add paved service pixels. The native segmentation and independent density viewer remain intact.

**Search.** Each original predicted paved pixel has equal weight as a service-area proxy. Its coordinates carry no measured traffic or population information. The target barycenter is the mean of those pixel coordinates. If none exist, the image center ((W − 1)/2, (H − 1)/2) is used and recorded in the export. Every eligible roof interior pixel p competes on **J(p) = (x − x_c)² + (y − y_c)²**. Mean squared distance to all targets differs from J only by a constant. Equal costs favor greater roof-edge clearance, then smaller y and smaller x. Exports report distance in pixels. No eligible roof means no pin.

**Interpretation.** V3.0.6 removes the radial margin and the colored placement layer. The marker indicates a candidate for inspection. It does not establish installation feasibility, visibility or RF coverage. To check a path, use the red and green visualization in **Line of Sight**.

**Exports.** The placement routes use the active scene without extra settings. `/placement/view` returns the recommendation without a map. `/placement/png` marks the original image at its native resolution. `/placement/csv` and `/placement/json` report the coordinates, barycenter or fallback center, pixel distance and roof-edge clearance. The fixed 15 m building, 10 m mount and 1.5 m receiver remain metadata independent of the LoS controls. They do not determine the site. `/placement/zip` contains just `antenna-placement.png`, `antenna-placement.csv` and `antenna-placement.json`. Exports no longer include a clearance raster, maximum image distance, margin or effective radius.

## Historical measured-elevation result

The [V3.0.3 release](https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2/tree/app-v3.0.3) used the aligned Potsdam 6_10 DSM/nDSM, initial host relaxation and **100 × [0.75 L + 0.25 (1 − D)]** scoring. Its [recorded recommendation](archive/screenshots/placement.png) was (161, 252), 171 of 201 clear rays (85.07%) and 77.68/100. The reference file, importer, legacy `placement.evaluate` and regression check remain available for reproduction. The current placement objective is distance alone.

## Analytics

The single dashboard shows five release KPIs, V2.1 loss and Validation mIoU, six absolute learning rates, V1 versus V2.1 Test scores and a confusion matrix. Epoch filters affect the training charts. Scene filters affect Test charts. The top KPIs retain their published global population. Matrix row percentages use the full ground-truth row denominator. Charts offer series toggles and filtered CSV/SVG downloads.

Epoch 23 is the selected checkpoint. Original observations end at 34, epoch 35 is missing, and Kaggle epochs 36–40 retain display precision. The later learning rates are explicitly scheduled from the training implementation. V2 has no independent Test result.

## Original diagrams

In **Architecture → Segmentation workflow**, Studio V3.0.7 displays the [English SVG](assets/workflow.svg) at its native 1456 × 796 dimensions. The planning branches show weighted obstacle density, line of sight and one rooftop recommendation. **Original XML** downloads the [editable Draw.io source](../docs/diagrams/Segmentation_Workflow.drawio.xml). **Download SVG** saves the same vector file used by the viewer. Keep these two files together when updating the workflow.

The [model architecture](../docs/diagrams/VGGNET%20Architecture.xml) retains its original diagrams.net rendering. The [development toolchain](../docs/diagrams/workflow-preview.svg) is a separate SVG-only archive. All three diagrams work offline.

The historical renderer `app/frontend/render-diagrams.cjs` regenerates both previews using Edge and the diagrams.net viewer bundle (SHA-256 `fa771ed674e879aaea50a9fe3fb5133c1be084c3943e8186313d28734b84ddce`). Running it overwrites the supplied workflow SVG. No regeneration is needed to build or run Studio.

## Implementation and extension point

```text
Start-Studio.ps1
app/
  README.md, requirements.txt
  archive/                 historical tests, geospatial studies and superseded screenshots
  assets/                  demo imagery, rendered diagrams, V1 checkpoint history
  backend/
    inference.py           release verification, active scene, prediction and exports
    density.py             native grid, categories, heatmaps and serialization
    elevation.py           demo pixel matching and verified local DSM/nDSM cache
    heights.py             metric geometry for elevation calculations
    visibility.py          geometric CPU tracer and native map
    los.py                 native supercover geometry, statistics and exports
    placement.py           automatic roof screening, geometric recommendation and exports
    schemas.py             typed health, image, status and result contracts
    science.py             archived evidence readers
    main.py                FastAPI routes, admission and static serving
  frontend/
    package.json, package-lock.json, index.html
    tsconfig.json, vite.config.ts, playwright.config.ts
    public/studio.svg
    src/
      main.tsx, data.ts, studio.css, theme.css
      components/          shared UI, charts, map viewport and segmentation inspector
      pages/               seven application pages
    tests/studio.spec.ts
  tests/                   release, inference, HTTP and export acceptance tests
  screenshots/             reference captures of the current workspaces
```

The inference adapter calls the release's `segmentation.evaluation.load_best` and `predict`, and `segmentation.image_viewer.stitch`. Its canonical result is the native-resolution class-index array. The density service consumes these IDs directly. Future planning modules can consume the versioned grid metadata and raw mask with their source provenance. Presentation layers and export styling are separate.

The demo is a byte-identical copy of the tracked Potsdam training tile identified in [demo.json](assets/demo.json). The overview is a reduced display mosaic from Potsdam training scene 5_12. Benchmark panels use archived V1 and V2.1 Test evidence. The V2 candidate is attributed to the project record. Recovered V2.1 training rows retain their original numerical precision and the missing epoch is explicit. [Release audit](../docs/release_audit.md)

## Development and verification

After editing frontend sources, run `npm.cmd --prefix app/frontend run build` and refresh. Alternatively, run `npm.cmd --prefix app/frontend run dev` alongside the backend and use the Vite address on port 5173. The dev server proxies API requests to port 8769. Restart the launcher after editing backend code.

Alternative architecture comparison was not implemented. The dashboard compares published results for the same model family.

See the [verification guide](../docs/verification.md) for current test commands. The [historical record](archive/verification.md) preserves earlier screenshots, timings and memory observations.
