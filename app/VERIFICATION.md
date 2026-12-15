# 5G Planning Studio V1.1 verification

Windows, Intel Core i5-8350U, Python 3.11, PyTorch 2.14.1+cpu, one server worker and four model threads. The app started from the V1.0 release commit `1901f657d23ac1c8a0558d62cdf7ad07489e770f`. The serving process verified the V2.1 release SHA-256 `e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6` and loaded one model.

## Measured CPU performance

The first image is the bundled 512 × 512 Potsdam training tile. The second and third are native crops. The boundary case repeats that genuine tile horizontally to exercise the maximum accepted width and pixel count. It measures processing cost on those dimensions. All four went through the live model. Grid time includes native ID aggregation and construction of the grid response object. It excludes HTTP transfer, browser rendering and ZIP compression.

| Input | Inference tiles | Inference | Density grid | Cell count | Density calculation | Highest sampled inference RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 16 | 2.147 s | 64 px | 64 | 2.52 ms | 494.2 MiB |
| 301 × 187 | 6 | 0.924 s | 64 px | 15 | 1.28 ms | 493.6 MiB |
| 61 × 49 | 1 | 0.149 s | 64 px | 1 | 0.32 ms | 493.1 MiB |
| 8,192 × 512 | 256 | 44.693 s | 8 px | 65,536 | 293.48 ms | 528.1 MiB |

On the 512 × 512 tile, class counts were **109,934 buildings, 26,738 vegetation and 125,472 paved pixels**. Global combined density was **52.14%**. The counts matched segmentation at both 64 px and 31 px. For the 512 × 512 case, server RSS was 494.1 MiB before and after the 64 px density request. For the maximum-size density request, it rose from 496.8 MiB to a sampled peak of 518.1 MiB. These are single Windows working-set observations. The inference sampling intervals were approximately 50–100 ms. The maximum-size density request was sampled at approximately 10 ms. Browser memory and peaks between samples are outside these measurements.

## Acceptance checks

| Check | Result and coverage |
| --- | --- |
| Project regression suite | 135 passed, 5 skipped. Real validation-batch integration enabled. All five skips require CUDA, including AMP and determinism cases. |
| App backend and live HTTP | 23 passed, including 16 new mathematical and scientific acceptance cases. All existing app checks passed. |
| Browser acceptance | One real Edge end-to-end test exercised six pages, segmentation, active-scene transfer, density analysis, downloads, replacement and invalidation. |
| Static checks | Repository Ruff, Python compilation, TypeScript checks and Vite production build passed. |
| Browser runtime | Zero console errors, uncaught page errors or non-local requests in the acceptance workflow. Desktop tested at 1440 × 1000 and six-page navigation checked at 390 px wide. |

The numerical tests check pure classes, known mixtures, a partial right/bottom boundary, complete non-overlapping coverage, thresholds including 100%, invalid inputs, grid weighting, native output shape and heatmap color. Tests also compare grid totals to genuine model predictions, inspect the ZIP and confirm that segmentation metadata survives grid changes. Browser instrumentation observed **one** model-run POST through grid changes, layer changes, cell inspection and export. Loading another image invalidated the old scene ID.

The Analytics checks compared the six absolute learning-rate values for each epoch to the optimizer's zero-based schedule. The archived values cover epochs 1–34. Epochs 35–40 in the learning-rate chart are explicitly scheduled. The independent metric history has a gap at 35, and epochs 36–40 retain their recovered display precision. The dashboard test exercised the V2 missing-Test state, filtered epoch/series CSV, SVG export, fullscreen inspection, and raw and true-class-normalized confusion counts on scene 3_14. The V1 history extract is tied to the SHA-256 recorded in the V1 Test report.

Architecture checks displayed both original XML renderings and the archived toolchain SVG. The browser read the original XML, downloaded local SVGs and exercised zoom, pan, fit and fullscreen. The toolchain overview is available in the release as SVG only.

## Browser captures

| Page or interaction | Screenshot |
| --- | --- |
| Overview | [Project overview](screenshots/overview.png) |
| Segmentation | [Live prediction and exports](screenshots/segmentation.png) |
| Obstacle Density | [Grid overlay and global statistics](screenshots/density.png) · [Selected vegetation zone](screenshots/density-zone.png) |
| Dataset | [Partition inventory and contract](screenshots/dataset.png) |
| Analytics | [Performance Overview](screenshots/analytics-overview.png) · [Training Dynamics](screenshots/analytics-training.png) · [Test Evaluation](screenshots/analytics-test.png) · [Training Configuration & Efficiency](screenshots/analytics-config.png) |
| Architecture | [Original VGG16-BN U-Net](screenshots/architecture.png) · [Original segmentation workflow](screenshots/workflow.png) · [Archived development toolchain](screenshots/toolchain.png) |

## Reproduce

Start Studio using the [Windows launcher instructions](README.md). Open a second PowerShell window in this worktree. The live Python tests replace the scene on port 8765. Run those checks in a disposable session. The browser test starts and stops its own loopback server on port 18765.

```powershell
$env:POTSDAM_MODEL_INTEGRATION = '1'
.\.venv\Scripts\python -m pytest -q -rs tests
.\.venv\Scripts\python -m pytest -q -s app/tests
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m compileall -q app/backend app/tests
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend test
```

The optional real validation-batch test needs its materialized validation example. External segmentation, density analysis and the browser demonstration work with the checked-in demo and the released model. The browser suite defaults to installed Microsoft Edge, refreshes the screenshots and accepts `$env:STUDIO_BROWSER='chrome'` for a local Chrome installation. Vite reports its chart-bundle size advisory and leaves the locally served overview-image URL for runtime resolution.

## Change inventory

| Area | Files |
| --- | --- |
| Guidance | Root README, version-aware Start-Studio.ps1, app README and this verification record |
| Service | New app/backend/density.py. Updated inference.py, main.py and science.py |
| Evidence for presentation | New app/assets/architecture.svg, workflow.svg and baseline-history.json. Existing source XML, benchmark reports, diagrams and weights are retained at the baseline revision |
| Frontend | Updated playwright.config.ts, index.html, package.json, package-lock.json, data.ts, main.tsx and studio.css. Added analysis.css and render-diagrams.cjs |
| Components | Added MapView.tsx and Plot.tsx. Removed the archived prediction gallery from UI.tsx |
| Pages | Updated Overview.tsx and Workspace.tsx. Moved the retained Dataset page out of Research.tsx. Added Density.tsx, Analytics.tsx and Architecture.tsx. Retired Research.tsx and the older dashboard screenshot |
| Tests and captures | New test_density.py, extended test_live.py and studio.spec.ts, and the twelve browser captures linked above |

V1.1 exposes native class-index masks, row-major cell counts, half-open pixel bounds and versioned export metadata for a future V1.2 analysis. The evidence here validates two-dimensional land cover and grid arithmetic. Radio LoS and RF performance require additional inputs and independent validation.
