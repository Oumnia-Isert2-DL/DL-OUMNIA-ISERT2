# 5G Planning Studio V3.0.3 — Final Release

Studio runs segmentation Model V2.1 locally. The eight services reuse a single native prediction. [Screenshots and checks](VERIFICATION.md)

The [geospatial evaluation](GEOSPATIAL.md) explains why Studio retains its relative shadow survey and shared visibility engine. No additional packages or inputs are required. LoS and placement JSON (including ZIP) record `geometry.method` and `geometry.mode`. Height JSON records `method`.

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

**Reference elevations.** The published `compose.override.yaml` mounts `app/reference` read-only at `/studio/app/.cache`. Run standard `docker compose` commands from the repository root to include this override. The bundled elevation crop applies only to the exact Potsdam demo. Other uploads use assumed heights automatically.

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
6. Open **Building Height Estimation**. Click a roof for the measured length, index and profile quality.
7. Open **Line of Sight**. Place an observer on paving or a rooftop, then click a target to inspect the exact ray.
8. Open **Antenna Placement** and select **Run placement**. The single pin identifies the recommended rooftop pixel. Toggle **Show probable LoS** or export the result.
9. Open **Dataset**, **Analytics** and **Architecture** to explore partition counts, training and Test evidence, and the original project diagrams.

Press **Ctrl+C** in the launch window to shut down. Closing a browser tab leaves the server running. The server holds one active scene in memory. Replacing it, resetting the workspace or stopping the process releases that scene. Multiple tabs share the same workspace. Downloads go to the location selected by your browser.

## Input limits and scientific interpretation

The service accepts single-frame PNG and JPEG files up to 12 MiB, 4,194,304 pixels total and 8,192 pixels on either side. It checks and decodes the content before replacing the active scene. The model receives RGB at the original resolution. The verified pipeline normalizes with ImageNet statistics, pads incomplete 128 × 128 tiles by repeating edge pixels, predicts each tile in evaluation/inference mode, then trims padding during reconstruction. A single active operation, a batch size of one and up to four CPU threads bound resource use.

Buildings are blue (#2776D2), trees and low vegetation share green (#28A65A), and roads and paved surfaces are gray (#888F99). Pixel counts come from the reconstructed class IDs. External imagery has unknown accuracy without matching ground truth. Resolution, viewpoint, image compression and regional differences can change predictions. An area measurement needs a verified ground sampling distance. Radio coverage and propagation require additional measurements and modelling.

## Local HTTP API

The machine-readable [OpenAPI contract](http://127.0.0.1:8769/openapi.json) is served locally. All routes below are relative to `/api`. Supply an opaque scene ID returned by upload or demo selection. If another tab replaces the active scene, its previous ID expires.

| Method and route | Input or response |
| --- | --- |
| GET /scenes/{id}/heights/{kind} | view, inspect (pixel x and y), png, csv, json or zip. |
| GET /scenes/{id}/placement/{kind} | view, png, csv, json or zip. Uses the active scene and fixed scoring. The recommendation is null when no suitable roof or outdoor target exists. |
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

## Automatic relative building heights

Studio automatically examines the active RGB image and mask. An adaptive Otsu luminance split on predicted paving requires contrast with the bright population. HSV saturation and value filters exclude strongly colored or bright pixels. Roof, vegetation and suppressed building-like vehicle pixels are excluded from dark ground. Opening removes small isolated pixels and closing bridges weak gaps only. Connected regions must have one roof owner, enough boundary contact and no clipping, fragmentation or competing roof contacts. Long thin strips and inconsistent profiles are rejected. Asphalt, vehicle paint and shadows can remain visually indistinguishable.

Each candidate contributes one direction from its roof contact centroid toward its dark-region centroid. A common direction requires coherent votes with at least two agreeing associations and 65% within 20° of the mean. The angle is clockwise from image right. Up to 96 starts per roof are traced along this direction. At least five and 60% must reach a shadow run of at least three pixels followed by two light ground samples. At least 75% of complete runs must agree within one pixel or 20% of the median. Quality reports profile agreement. At least two roofs must survive.

The inlier median is a **length in pixels**. The relative index is 100 × length / longest accepted length in the same image. Use only for approximately flat scenes under consistent illumination. A single roof, merged silhouettes, oblique views and missing endpoints can prevent a reliable estimate. The map and inspector include only accepted roofs and their associated shadows. Rejected roofs retain their original color, stay out of the picker and return no inspection result. Audit exports retain their IDs and reasons, with blank CSV measurements and JSON nulls. PNG combines the layers. ZIP also contains the shadow layer and both data exports. Neither the angle nor the index supplies metric geometry.

## Automatic placement and verified elevation

**Automatic** selects verified elevations on an exact RGB match with a valid local elevation pair. Other images use **Assumed heights**. Neither mode depends on the relative shadow survey. Docker includes the reference mount. For native Windows use, copy the bundled file once with `New-Item -ItemType Directory -Force app/.cache | Out-Null` followed by `Copy-Item app/reference/potsdam-6_10-elevation.bin app/.cache/` before opening the demo.

To regenerate the reference from its source files, obtain the official [ISPRS Potsdam archive](https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/default.aspx) and extract the two files below from `1_DSM_normalisation.zip`. Follow the dataset terms. Only the optional importer requires laspy and lazrs.

```powershell
.\.venv\Scripts\python -m pip install laspy lazrs
$dir = 'C:\data\Potsdam\1_DSM_normalisation'
.\.venv\Scripts\python -m app.prepare_elevation "$dir\dsm_potsdam_06_10.laz" "$dir\dsm_potsdam_06_10_normalized_ownapproach.jpg"
```

The importer checks both source hashes, every crop coordinate against the RGB world file and the final crop hash. The local, Git-ignored file `app/.cache/potsdam-6_10-elevation.bin` contains two 512 × 512 little-endian signed 16-bit arrays, DSM centimetres then nDSM decimetres. Reopen the demo after installing. Missing or corrupt data disables reference selection. Filenames, similar imagery and altered crops cannot activate it. Shadow estimation remains independent.

## Height-aware geometry

Open **Advanced Settings** on either page to change the shared analysis mode, mount (10 m above the local roof or ground) and receiver (1.5 m above target ground). The panel starts collapsed. After editing, **Recalculate** updates the LoS map and selected ray. **Run placement** searches the eligible roofs again using the active segmentation.

- **Verified elevations** use the aligned reference for the matching image.
- **Assumed heights** set ground to zero and assign one editable height (default 10 m) to the filtered building footprints. Paving, suppressed vehicles and vegetation have zero height. Trees may block real paths even when the scenario shows clear. The mount is a separate modelling input. A 10 m building with a 5 m mount places the transmitter at 15 m.
- **2D** checks subsequent building footprints without using heights.

Both APIs default to `mode=auto`. Use `mode=assumed` on an unmatched upload or `mode=2d` for comparison. Heights (`mount`, `receiver`, and `building_height` for assumed scenarios) must be finite, greater than zero and at most 1,000 m. JSON and PNG metadata identify the resolved geometry. Height-aware CSV exports include the elevation basis and input heights. ZIP contains the corresponding files.

In reference mode ground is DSM minus nDSM. To reduce isolated terrain artifacts at receivers, values differing by more than 0.5 m from the local 21 × 21 median use that median. Obstacle comparisons retain the original DSM. The transmitter is the surface elevation at the rooftop plus mount, or local ground plus mount for a paved observer. The receiver is local ground at the target plus receiver height. Each filtered building or vegetation pixel uses its own DSM surface. Paving is excluded from obstacle intersections. The reference is an automatically generated surface estimate, subject to ground-filtering, JPEG and class-boundary errors.

The horizontal projection of a touched pixel center onto the ray gives fractional progress t. **Ztx = Zbase + mount**, **Zrx = Zground(target) + receiver**, and **Zray = (1 − t) × Ztx + t × Zrx**. After the initial host segment, a building or vegetation surface blocks only when it reaches or exceeds the ray. Inspect a target for Tx, Rx, first intersection coordinates and elevation. A placement search with entirely unassessable elevations can fall back to explicitly labeled 2D.

## Probable LoS

Choose **Line of Sight** from Home, Segmentation or Obstacle Density. Click a roof or paved pixel, then click a target to inspect its exact ray and the classes encountered. Choose **Place observer** to move it. **Recalculate** reuses the observer and inspected target. Replacing the image invalidates the previous scene ID.

| GET route relative to /api/scenes/{id} | Output |
| --- | --- |
| /los/view | Native paletted map as a PNG data URL, class counts, evaluated and unevaluated pixels, ray count, duration, parameters and model provenance |
| /los/ray | Ordered touched pixels, encountered semantic class IDs and exact target classification |
| /los/map, /los/overlay | Native color map or overlay PNG |
| /los/csv, /los/json, /los/zip | Class statistics and analysis parameters, or the complete four-file bundle |

All LoS routes use zero-based integer observer coordinates `x`, `y`. The app covers the image diagonal and automatically selects a sample step within the ray budget. API clients may override `radius` (1–12000 px) and `step` (1–512 px). The ray endpoint also requires `tx`, `ty`. Overlay opacity ranges from zero to one.

The two features share the CPU tracer in `backend/visibility.py`, compiled by Numba. Supercover traversal includes both side contacts at corners. Grazing the corner of a paved pixel does not by itself end rooftop relaxation. The sampling step controls the ray statistics. The demo map independently evaluates native target pixels, so a single blocked sample cannot paint an entire block red. On large frames both maps reconstruct the regular display grid using categorical nearest neighbors at the native pixel coordinates. The reporting grid is separate. The nearest sample sets the display color only. Unknown samples, out-of-radius locations and excluded rooftop targets remain transparent. The API reports the display stride. Reconstructed pixels add no observations to the statistics or suitability score. Selecting a target traces a fresh exact ray, which may differ from its approximate display color near a boundary.

RGB supplies no obstacle height, antenna or terrain elevation, or frequency-dependent propagation inputs. This model cannot establish 3D LoS, Fresnel clearance, signal strength, coverage, RSRP, SINR or measured attenuation. The ITU references describe physical building blockage and vegetation effects. Grid-density coefficients are adjustable heuristics. Placement uses the fixed coefficients below. [ITU-R P.1410-6, §§2.1 and 4.1](https://www.itu.int/rec/R-REC-P.1410-6-202308-I/en) · [ITU-R P.833-10, Attenuation in vegetation](https://www.itu.int/rec/R-REC-P.833-10-202109-I/en)

## Antenna placement

Studio assumes rooftop-only urban macrocell placement. ITU-R M.2101 describes macro urban antennas at or above the roofline. 3GPP TR 38.901 describes urban macro base stations above surrounding rooftops. The rooftop-only constraint, inset and scoring rule are project choices. [ITU-R M.2101-0, p. 8](https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.2101-0-201702-I%21%21PDF-E.pdf#page=8) · [3GPP TR 38.901 V15.0.0, §6.2](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/15.00.00_60/tr_138901v150000p.pdf#page=13)

**Automatic analysis.** Placement reuses the completed segmentation. SciPy labels eight-connected building components and computes a Euclidean distance transform with the image boundary treated as exterior. The heuristics scale with image dimensions via **s = max(0.5, √(W × H) / 512)**. Lengths use pixels and areas use pixel counts. This adjusts thresholds relative to the frame. Cropping, image scale and viewpoint can change which structures qualify. There is no assumed ground sampling distance.

**Rooftop eligibility.** A connected building must cover at least 1,200s² pixels and contain a point at least 11s pixels from the exterior. Its interior clearance is the larger of 9s and 38% of its peak interior distance. Each connected interior must retain at least 48s² pixels. A rejected structure can still obstruct a ray.

**Transient objects.** The model has no vehicle class. On a separate analysis mask, the initial building-shape filter flags objects meeting all these conditions.

- The component is fully inside the frame, covers 20s²–950s² pixels and has peak interior distance 2s–10s.
- Its longest bounding-box side is at most 48s, its box fill is at least 32%, and its principal-axis ratio is 1.3–3.5.
- In its bounding box expanded by ⌈6s⌉ pixels, excluding the component, at least 80% is paved and at most 5% is building.

Both visibility features use the filtered copy. The native segmentation and independent density viewer remain intact.

**Search and visibility.** Every eligible interior contributes a deepest point, even if several roofs share a coarse grid cell. The search also samples up to 49 coarse cells, refines around each interior’s leader, then refines the overall leader down to one pixel. Only the best evaluated site is returned. Ties favor more assessed rays, then smaller y and smaller x. Without an eligible roof or outdoor target, the app reports the reason.

The fixed radius **R = √(W² + H²)** covers the full image. A single uniform grid supplies identical outdoor targets to all sites. Each occupied cell, including a partial edge cell, contributes the outdoor point nearest its center. Sampling uses at most 1,024 scoring targets and a 24-million-pixel visit budget estimate. Rooftop observers assess outdoor targets. Roads, paving, crosswalks and suspected vehicles cannot block a ray. The independent density page and original model output remain unchanged.

**Permanent obstacles.** Both viewers suppress an entire isolated non-paved component if the shape filter flagged part of a vehicle. On the verified 5 cm reference they also check compact mixed building/vegetation components with paved surroundings, low median nDSM and limited interquartile height spread. Nearby low fragments up to 0.5 m away require at least 70% pavement in their context. These checks can miss vehicles or suppress small patches of real vegetation. They do not consult annotations.

**Host roof.** Only the initial roof is relaxed. Narrow connections are separated using eroded roof interiors and nearest-interior assignment. Crossing a region boundary, exiting the roof, a supported 1 m height step or a 1 m valley and rebound ends relaxation. On the verified reference, a 5 × 5 median surface is used solely to detect splits more than 1 m inside the footprint. Elevated notches within 0.2 m of a roof can preserve continuity. Grazing just the outer 0.2 m of the same roof cannot establish re-entry. Deeper re-entry and other structures remain eligible blockers. These are geometric assumptions. Semantic segmentation provides no reliable building instance identities.

**Score.** Clear fraction L = clear rays / (clear + obstructed rays). The common sample grid includes partial edge cells. Unassessed counts are recorded separately. A site without any assessed rays is ineligible. D = (building pixels + 0.4 × vegetation pixels) / total analysis pixels. The score is **100 × [0.75 L + 0.25 (1 − D)]**. This geometric heuristic cannot establish diffraction, Fresnel clearance, coverage, RSRP or SINR.

**Maps and exports.** Both indexed maps have two visible values, green (0) for clear and red (2) for obstructed. Index 3 is transparent. A road target may be red if another object blocks the path. Color area and sampled percentages can differ. Placement PNG combines RGB, the overlay and a single pin. CSV and JSON record the site's ray counts, fractions and score. ZIP includes the native indexed map. [Numerical and browser checks](VERIFICATION.md)

All modes estimate geometric rooftop suitability. Physical separation, installation feasibility and RF coverage require independent verification.

## Analytics

The single dashboard shows five release KPIs, V2.1 loss and Validation mIoU, six absolute learning rates, V1 versus V2.1 Test scores and a confusion matrix. Epoch filters affect the training charts. Scene filters affect Test charts. The top KPIs retain their published global population. Matrix row percentages use the full ground-truth row denominator. Charts offer series toggles and filtered CSV/SVG downloads.

Epoch 23 is the selected checkpoint. Original observations end at 34, epoch 35 is missing, and Kaggle epochs 36–40 retain display precision. The later learning rates are explicitly scheduled from the training implementation. V2 has no independent Test result.

## Original diagrams

The Model architecture and Segmentation workflow tabs read the two original Draw.io XML files. The bundled SVGs were rendered by decoding the original mxGraph model with the official diagrams.net viewer, preserving labels, edges and layout. An additional tab displays the original published VS Code/GitHub/Colab toolchain SVG. The archive has no editable XML for this third diagram. The app serves all three offline. [Architecture XML](../docs/diagrams/VGGNET%20Architecture.xml) · [Workflow XML](../docs/diagrams/Segmentation_Workflow.drawio.xml) · [Toolchain SVG](../docs/diagrams/workflow-preview.svg)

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
    elevation.py           demo pixel matching and verified local DSM/nDSM cache
    heights.py             relative shadow survey and separate metric geometry
    visibility.py          shared binary CPU tracer and native map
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
      main.tsx, data.ts, studio.css
      components/          shared UI, charts, map viewport and segmentation inspector
      pages/               nine application pages
    tests/studio.spec.ts
  tests/                   release, inference, HTTP and export acceptance tests
  screenshots/             browser captures of all pages, dashboard views and original diagrams
```

The inference adapter calls the release's `segmentation.evaluation.load_best` and `predict`, and `segmentation.image_viewer.stitch`. Its canonical result is the native-resolution class-index array. The density service consumes these IDs directly. Future planning modules can consume the versioned grid metadata and raw mask with their source provenance. Presentation layers and export styling are separate.

The demo is a byte-identical copy of the tracked Potsdam training tile identified in [demo.json](assets/demo.json). The overview is a reduced display mosaic from Potsdam training scene 5_12. The Dataset page uses the saved paired preparation previews. Benchmark panels use archived V1 and V2.1 Test evidence. The V2 candidate is attributed to the project record. Recovered V2.1 training rows retain their original numerical precision and the missing epoch is explicit. [Release audit](../docs/release_audit.md)

## Development and verification

After editing frontend sources, run `npm.cmd --prefix app/frontend run build` and refresh. Alternatively, run `npm.cmd --prefix app/frontend run dev` alongside the backend and use the Vite address on port 5173. The dev server proxies API requests to port 8769. Restart the launcher after editing backend code.

Alternative architecture comparison was not implemented. The dashboard compares published results for the same model family.

For acceptance commands, screenshots, measured CPU timings and working-set observations, see the [verification record](VERIFICATION.md).
