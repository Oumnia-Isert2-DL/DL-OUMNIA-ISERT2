# 5G Planning Studio V1.2 verification

Verified on Windows with an Intel Core i5-8350U, Python 3.11 and PyTorch 2.14.1+cpu. The local service loaded the V2.1 model once. The model SHA-256 matched the published release record, `e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6`.

## CPU measurements

These are single runs on the bundled Potsdam training image and two native crops. Density used 64 px grid cells. Probable LoS used a 128 px radius, an 8 px sampling step and a paved observer near the image center. Inference and analysis timings exclude upload, export and browser rendering. RSS measures the server working set. The live test sampled it about every 5 ms during each LoS request and can miss transient peaks.

| Input | Segmentation | Weighted density | LoS rays | Evaluated pixels | LoS calculation | Server RSS before → peak during LoS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 3.934 s | 3.49 ms | 858 | 51,433 | 85.11 ms | 481.0 → 481.4 MiB |
| 301 × 187 | 1.681 s | 3.37 ms | 450 | 27,471 | 40.81 ms | 480.4 → 480.4 MiB |
| 61 × 49 | 0.194 s | 0.56 ms | 56 | 2,989 | 3.37 ms | 481.6 → 481.6 MiB |

On the 512 × 512 image the reconstructed mask had 109,934 building, 26,738 vegetation and 125,472 paved pixels. This gave **46.02% weighted obstacle index** with the default coefficients and **52.14% raw obstacle occupancy**. Changing the grid and coefficients preserved all three counts. The live tests compared ZIP metadata, raster sizes, percentages and stale scene responses.

## Checks and browser captures

| Check | Result |
| --- | --- |
| Project regressions and app numerical/service tests | 161 passed, 5 skipped. All five skips require CUDA. Real validation-batch integration was enabled. |
| Live app HTTP tests | 5 passed using real V2.1 predictions and native-size exports. |
| Edge browser walkthrough | 1 passed across all seven pages. The walkthrough observed one segmentation POST through density recalculation, observer placement, target inspection and ZIP export. |
| Static checks and frontend production build | Repository Ruff, Python compilation, TypeScript including unused-symbol checks, and the Vite build passed. |

Synthetic masks covered pure and mixed classes, invalid coefficients, partial cells, weighted global aggregation, open terrain, vegetation, building walls, exact diagonal corner contacts, invalid observers, endpoint inclusion, radius boundaries, coarse sampling and the calculation budget. Exact-target inspection can differ from a sampled map. The outputs support qualitative 2D analysis. Independent 3D geometry and radio measurements are required for propagation and coverage conclusions.

The production build was inspected at desktop size. The browser test also checked narrow-screen navigation, scientific filters and exports, original diagrams, scene replacement, browser console errors and external requests. The four updated views are [Home](screenshots/home.png), [Analytics](screenshots/analytics.png), [weighted Obstacle Density](screenshots/density.png) and [Probable LoS with a selected ray](screenshots/los.png).

## Reproduce

Start the [Windows launcher](README.md) in the V1.2 worktree. Run live HTTP tests against a disposable scene on port 8766 because those checks upload and replace images. The browser test starts a separate local server. The optional real validation-batch check requires its materialized data pair.

```powershell
$env:POTSDAM_MODEL_INTEGRATION = '1'
.\.venv\Scripts\python -m pytest -q -rs tests app/tests/test_los.py app/tests/test_density.py app/tests/test_services.py
.\.venv\Scripts\python -m pytest -q -s app/tests/test_live.py
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m compileall -q app/backend app/tests
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend test
```

The V1.2 branch starts at recovery commit `40939bdb1631567a600e722b3f6d673d1734c2b5`. Its tree matches the 46 staged V1.1 changes in the original V1.1 worktree. That commit also preserves the previous verification record and screenshots.
