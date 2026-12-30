# 5G Planning Studio V3.0.2 verification

> Historical experiment. See the [current Studio guide](../README.md) for the active pages and planning assumptions.

[Shadow and viewshed comparison](geospatial.md)

## Final screenshots

[Home](screenshots/home.png) · [Segmentation](screenshots/segmentation.png) · [Obstacle Density](screenshots/density.png) · [Line of Sight](screenshots/los.png) · [Antenna Placement](screenshots/placement.png) · [Building Height Estimation](screenshots/heights.png) · [Dataset](screenshots/dataset.png) · [Analytics](screenshots/analytics.png) · [Architecture](screenshots/architecture.png)

[Reference ray](screenshots/reference-ray.png) · [Controlled shadows](screenshots/synthetic-heights.png) · [Synthetic 2D fallback](screenshots/fallback.png) · [Workflow](screenshots/workflow.png) · [Toolchain](screenshots/toolchain.png)

The two diagram captures show the refreshed V3.0.2 sources. Other captures document the unchanged V3.0.1 workflow.

## Final local checks

- Both downloaded XML files matched the supplied originals byte for byte. The smoke test compares SVG previews and both download formats with the checkout. Edge inspection covered both diagrams at fit and at 196% in fullscreen. The large model diagram needs zoom for individual layer labels.
- The fresh service with verified elevation returned (161, 252), 171/201 clear and S = 77.68. A separate service without the cache returned (45, 255), 173/201 clear and S = 78.27. Each loaded one V2.1 checkpoint. The local Docker VM had 1.92 GiB available.


- 75 application tests and 5 live HTTP tests passed. Regression cases cover continuous clear and blocked strips, partial boundaries, transparent exclusions and independent sample counts at 512 × 512, 1035 × 711, 1500 × 840 and 701 × 1499.
- An additional browser run on a local 1035 × 711 aerial image checked both maps, zoom, pan, fullscreen, exact inspection and mask preservation. A paved observer used 759 reporting rays. Nearest-neighbor display covered the frame while 185,167 unique evaluated pixels contributed to pixel statistics. The high predicted building fraction made visibility sensitive to observer position. No private imagery is included.
- One Edge walkthrough exercised all nine pages including upload, a single inference request, shadow inspection, full-image analysis, single-marker alignment, layer changes, pan, zoom, resize, fullscreen, downloads, scene replacement and mobile navigation. No console errors or unexpected external requests were observed.
- Ruff, Python compilation, TypeScript and Vite checks passed. Vite warned about the main JavaScript chunk and left the FastAPI overview URL to resolve at runtime.
- The local Windows Docker build used cached dependencies, with the V3.0.2 lockfile reinstalled offline. The [Studio container workflow](https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2/actions/workflows/studio.yml) independently builds the published source on Linux and records health, inference and resource usage.

## Shadow geometry and reference evidence

The isolated synthetic fixture has two known shadow-bearing roofs. The browser fixture also includes a rejected roof between their IDs. Without solar inputs the survey recovered 30 and 15 px and relative indices 100 and 50. Rotation tests covered four image orientations. Synthetic checks also covered fragmentation, truncation, conflicting directions, vegetation and insufficient contrast. They establish software behavior only.

**Potsdam reference check.** The [ISPRS Potsdam benchmark](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) describes the DSM and automatically normalized DSM. The [official data archive](https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/default.aspx) includes both. The source 6_10 RGB tile and its normalized DSM JPEG each measure 6,000 × 6,000. The source world file gives +0.05 and −0.05 m per column and row with no rotation. The crop starting at column 1,536 and row 3,584 matched every RGB value of the 512 × 512 demo.

The official normalization archive's README identifies the LAZ as the original DSM and specifies 0.1 m per nDSM intensity unit with clipping at 25.5 m. The selected `ownapproach` raster uses the nearest classified ground point. Its maximum in the crop was 21.9 m. The DSM point at local (x, y) maps to column 1536 + x and row 3584 + y. Its expected pixel center in metres is (366976.525 + 0.05 × column, 5807362.575 − 0.05 × row). All 262,144 LAZ samples matched within 0.005001 m per axis, allowing for centimetre quantization. The [importer](../prepare_elevation.py) and [runtime checks](../backend/elevation.py) pin the data and decoded RGB fingerprints.

**Real shadow accuracy remains unverified.** The Potsdam training demo had 0 evaluable and 11 non-evaluable building components. No solar input, assumed height or annotation filled the missing estimates. The verified elevation pair independently supports metric LoS.

## Full-image comparison on the Potsdam demo

| Geometry | Pixel (x, y) | Clear | Obstructed | Unassessed samples | L | D | Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ISPRS DSM + nDSM, 10 m mount | (161, 252) | 171 | 30 | 0 | 85.07% | 44.49% | 77.68 |
| Prior 2 m mount regression | (160, 251) | 167 | 34 | 0 | 83.08% | 44.49% | 76.19 |
| 2D footprint comparison | (45, 255) | 173 | 28 | 0 | 86.07% | 45.13% | 78.27 |

The selected site maps to source (1697, 3836). Local ground 31.84 m + rooftop 14.60 m + mount 10 m gives 56.44 m. Receivers are 1.5 m above local ground. At target (4, 0), the building at (75, 113) reaches 49.83 m versus 43.97 m on the ray. Toward (46, 15), vegetation at (77, 80) reaches 47.04 m versus 39.81 m. Both are blocked. The native reference map contains 135,665 clear, 19,212 obstructed and 107,267 transparent pixels. Standalone LoS and placement maps were identical at the recommended observer. The 201 sampled outdoor targets determine the score. The reference supports additional vehicle filtering, so D can differ from the 2D comparison.

## Historical V2.2 obstruction diagnostics at 2 m

### Why some pavement targets appeared red

At the former site (60, 319), 71 of 87 blocked samples followed apparent height breaks within the connected roof, five followed apparent exits and re-entry, and 11 involved predicted vegetation. Raw eave transitions, segmentation gaps and mixed vehicle fragments produced false obstructions. The previous map also spread a sample across neighboring pixels. These example paths now clear from the original observer.

| Target | Former blocking pixel and evidence |
| --- | --- |
| (385, 230) | A narrow notch caused host re-entry at (190, 283), surface 46.28 m versus ray 42.98 m. |
| (418, 232) | The eave at (186, 289) produced a false roof split, 44.90 m versus 43.74 m. |
| (60, 450) | One paved pixel preceded host re-entry at (60, 390), 43.28 m versus 41.25 m. |
| (325, 418) | Predicted vegetation on a vehicle at (323, 417), 34.65 m versus 33.33 m. |
| (356, 418) | A second fragment at (334, 410), 34.83 m versus 34.57 m. |

The shared tracer now checks roof continuity, supported interior transitions and mixed transient objects on the analysis copy. See [the assumptions](../README.md#antenna-placement). The original segmentation and DSM are preserved.

### Remaining red bands at the selected site

Of the 34 blocked scoring rays, 15 first hit predicted buildings and 19 hit vegetation. [Standalone ray inspection](screenshots/reference-ray.png) uses the same trace. Examples below use local pixels and elevations in metres.

| Target | First hit | Predicted class | Height above ground | DSM | Ray |
| --- | --- | --- | ---: | ---: | ---: |
| (356, 201) | (221, 235) | Building | 12.90 | 44.88 | 43.72 |
| (241, 362) | (233, 350) | Vegetation | 3.20 | 35.40 | 34.90 |
| (190, 410) | (187, 394) | Vegetation | 2.90 | 34.70 | 34.67 |
| (449, 170) | (229, 232) | Building boundary | 12.90 | 44.88 | 44.865 |

At (160, 251) both exported 512 × 512 maps matched pixel for pixel with full-image settings. There were 131,036 green, 23,841 red and 107,267 transparent pixels. The native map traces outdoor targets individually. The score uses the smaller uniform sample above. All 23,841 first hits were retained building or vegetation pixels with DSM at least as high as the independently recomputed ray. No hit was a filtered transient or classified pavement.

For diagnostics only, the paired training annotation identified 5,897 car, 94 impervious and 12 low-vegetation pixels among 6,003 suppressed pixels. No first hit landed on an annotated car. For 626 red targets the first hit disagreed with an impervious annotation. Of those rays, 69 encountered a later surface supported by both prediction and annotation at or above the ray, including the building at (230, 231) toward (449, 170). For 557 targets this check found no such corroboration. Boundary errors and centimetre-scale elevation differences can still yield false obstructions. Runtime decisions use no annotations. These are geometric estimates and do not verify physical coverage.

## Historical V2.1 baseline

The 512 × 512 demo selected **(147, 50)** inside the large roof. The full-image radius was 724.08 px. Of 201 shared outdoor rays, 68 were clear (33.83%). The placement mask treated 1,935 suspected transient pixels as pavement. Global weighted density was 45.28% and suitability was 39.05/100. The placement pass took 3.09 s in a local CPU run, including the display layer.

The 1,500 × 840 Potsdam overview and a local 1,035 × 711 external image each produced one location inside a predicted building. The original mask PNG was byte-identical before and after placement for all three scenes. The external image had 94.90% predicted weighted density, so the result is sensitive to classification quality. These checks verify software behavior. Physical rooftop suitability and RF performance require field evidence.

A 301 × 187 crop produced one site and a 61 × 49 crop returned no suitable roof. Synthetic cases covered isolated transient-like shapes, narrow obstacles, vegetation, cropped structures, multiple roofs in a single coarse cell, common outdoor sampling, host re-entry, ties, no outdoor pixels and export consistency.

## Historical V1.2 measurements

Verified on Windows with an Intel Core i5-8350U, Python 3.11 and PyTorch 2.14.1+cpu. The local service loaded the V2.1 model once. The model SHA-256 matched the published release record, `e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6`.

### CPU measurements

These are single runs on the bundled Potsdam training image and two native crops. Density used 64 px grid cells. Probable LoS used a 128 px radius, an 8 px sampling step and a paved observer near the image center. Inference and analysis timings exclude upload, export and browser rendering. RSS measures the server working set. The live test sampled it about every 5 ms during each LoS request and can miss transient peaks.

| Input | Segmentation | Weighted density | LoS rays | Evaluated pixels | LoS calculation | Server RSS before → peak during LoS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 3.934 s | 3.49 ms | 858 | 51,433 | 85.11 ms | 481.0 → 481.4 MiB |
| 301 × 187 | 1.681 s | 3.37 ms | 450 | 27,471 | 40.81 ms | 480.4 → 480.4 MiB |
| 61 × 49 | 0.194 s | 0.56 ms | 56 | 2,989 | 3.37 ms | 481.6 → 481.6 MiB |

On the 512 × 512 image the reconstructed mask had 109,934 building, 26,738 vegetation and 125,472 paved pixels. This gave **46.02% weighted obstacle index** with the default coefficients and **52.14% raw obstacle occupancy**. Changing the grid and coefficients preserved all three counts. The live tests compared ZIP metadata, raster sizes, percentages and stale scene responses.

## Reproduce

Start the [Windows launcher](../README.md) from the repository root. Use a disposable scene on port 8769 because the live HTTP tests replace the image. Playwright launches a separate local server. For a custom launcher port, set `$env:STUDIO_TEST_PORT` to that port before the live tests. Install the [reference cache](../README.md#historical-measured-elevation-result) for the real DSM path. With no cache the tests exercise the fallback.

```powershell
.\.venv\Scripts\python -m pytest -q app/tests/test_heights.py app/tests/test_placement.py app/tests/test_los.py app/tests/test_density.py app/tests/test_services.py
.\.venv\Scripts\python -m pytest -q -s app/tests/test_live.py
.\.venv\Scripts\python -m ruff check app
.\.venv\Scripts\python -m compileall -q app/backend app/tests
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend test
```
