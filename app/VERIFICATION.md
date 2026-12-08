# V1.0 verification record

Verified locally on Windows with an Intel Core i5-8350U, Python 3.11, PyTorch 2.14.1+cpu, four PyTorch CPU threads and one server worker. The server loaded the materialized V2.1 epoch-23 release. Health continued to report one successful model initialization across consecutive requests.

## Real inference and export

The first input was the 512 × 512 RGB training tile from Potsdam scene 6_10. The other inputs were native top-left crops from that same photograph. Each went through a real HTTP upload, CPU model run, export and reset. Times below are from a single run per size. The timer covers source decoding for inference, normalized tile prediction and native-size reconstruction. Upload, export and browser rendering are outside the interval.

| Input | Tiles | CPU inference | Server RSS before run | Highest sampled RSS during run | Building / vegetation / paved pixels |
| --- | ---: | ---: | ---: | ---: | --- |
| 512 × 512 | 16 | 3.001 s | 418.9 MiB | 458.1 MiB | 109,934 / 26,738 / 125,472 |
| 301 × 187 | 6 | 1.004 s | 434.0 MiB | 459.1 MiB | 45,737 / 7,465 / 3,085 |
| 61 × 49 | 1 | 0.190 s | 457.7 MiB | 458.6 MiB | 7 / 2,256 / 726 |

The client sampled the serving process's Windows resident working set while polling for progress, approximately every 50 ms. Sampling can miss short peaks. These figures exclude browser memory and cover the tested sizes. They are single observations on this machine.

For every input, decoded exports were checked against the native RGB and the reconstructed raw mask. Tests verified dimensions, IDs, the three exact class colors, per-pixel overlay alignment, a zero-visibility overlay matching RGB, counts, percentages, CSV rows, JSON provenance and ZIP contents. All five payloads in each ZIP matched the corresponding individual downloads byte for byte. An overlapping run returned HTTP 409. Invalid bytes, a truncated PNG and an excessive pixel count produced errors and preserved the last valid scene.

## Browser walkthrough

The Playwright test used installed Microsoft Edge against the running production build. It selected and reset the bundled demo, uploaded the genuine aerial tile, ran the model, inspected the resulting layers and downloaded the ZIP. It exercised gallery navigation, dataset and experiment selectors, architecture inspection, sidebar persistence and a 390-pixel-wide overview. The tested flow reported zero browser console errors, uncaught page errors or requests outside loopback.

| Screenshot | Captured state |
| --- | --- |
| [Overview](screenshots/overview.png) | Live system status, benchmark summary, archived prediction gallery |
| [Segmentation](screenshots/segmentation.png) | Full page after live inference, with paired RGB/overlay, distribution and downloads |
| [Dataset](screenshots/dataset.png) | Verified partition inventory and label contract with Validation preview selected |
| [Experiments](screenshots/experiments.png) | Full page with V2.1 history, release comparison and V1 evaluation detail selected |
| [Architecture](screenshots/architecture.png) | Interactive encoder/decoder topology with D3 selected |

## Checks

| Check | Result |
| --- | --- |
| Original project suite with real-model integration enabled | 135 passed, 5 CUDA-only cases skipped |
| Studio backend, release and live HTTP acceptance | 7 passed |
| Five-page Playwright workflow in Edge | 1 passed |
| Ruff, Python compilation, package consistency | Passed |
| TypeScript checking and Vite production build | Passed |

The service test checked all encoder, decoder and head tensor shapes on a real CPU forward pass. Scientific-data checks verified scene totals, release availability, the epoch-35 gap, rounded Kaggle observations and the demo fingerprint. The UI distinguishes archived Test results from live image composition. The CPU-only installation provides no CUDA performance measurements.

Run the following commands in a second PowerShell window from the project root while Studio is running. The live and browser checks each use and replace the current scene. Run them sequentially in a disposable local session. Install test tooling once with ` .\.venv\Scripts\python -m pip install -r requirements-ci.txt ` if needed.

```powershell
$env:POTSDAM_MODEL_INTEGRATION = '1'
.\.venv\Scripts\python -m pytest -q -rs tests
.\.venv\Scripts\python -m pytest -q -s app/tests
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m compileall -q app/backend app/tests
.\.venv\Scripts\python -m pip check
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend test
```

The browser test defaults to installed Microsoft Edge and refreshes the screenshot files. With Google Chrome installed, set `$env:STUDIO_BROWSER = 'chrome'` to use it instead. The build's runtime image URL is provided by the local API. Vite also emits a size advisory for the chart-containing JavaScript bundle.

The app branch starts at release commit `8427e4f01733a4ced530b976514883f0d559d01f`. The checked model SHA-256 is `e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6`. Application acceptance used inference and existing evidence only. The benchmark and model records retain their released contents.
