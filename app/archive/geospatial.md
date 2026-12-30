# Studio V3.0.2 geospatial evaluation

> Historical experiment. See the [current Studio guide](../README.md) for the active pages and planning assumptions.

Neither candidate engine qualified for production. Both were evaluated outside the release tree. Studio requires its existing V2.1 weights. It needs no benchmark packages, shadow checkpoint, private images or elevation download. Reuse the existing CPU installation and the [optional verified cache](../README.md#historical-measured-elevation-result).

## S-EO shadow detection

**Provenance.** The [upstream repository at 5936d10](https://github.com/centreborelli/shadow-eo-detection/tree/5936d107ddcba33a2b767cc8fc433d695a3ebd97) describes a public U-Net inference path. The review found no explicit license for redistributing the detector in that revision or for the [released weights](https://huggingface.co/emasquil/shadow-eo/tree/68b866bb9e9f0ccf627f89dd76eb6a79a24089b2). Public access and dataset terms do not establish redistribution permission for either. Obtain explicit permission for both before bundling. The file named `FSDNet-epoch=257-val_loss=0.01.ckpt` had SHA-256 `777d8babe47f1081e088d8c30392e7bc051c015cfc91998c814f1d5505ecc202`. The stored configuration and strict tensor match identified a ResNet-34 U-Net with scSE decoder attention and one output channel.

**Protocol.** The [training imagery](https://github.com/centreborelli/shadow-eo-dataset) uses WorldView-3 pansharpened RGB with 30 cm panchromatic resolution. The [inference helper](https://github.com/centreborelli/shadow-eo-detection/blob/5936d107ddcba33a2b767cc8fc433d695a3ebd97/inference.py) reads Pillow-compatible inputs including PNG and TIFF. Studio accepts single-frame PNG and JPEG. Neither an image extension nor successful decoding establishes matching ground resolution. Potsdam is 5 cm per pixel. The two private images have no verified scale.

A disposable, network-disabled instance of the Studio CPU image used four Torch threads, PyTorch 2.14.1+cpu and torchvision 0.29.1+cpu. Benchmark-only wheels were installed in temporary storage. Upstream uses Lightning, schedulefree and metrics packages. Instead of running training code, the harness used `torch.load(weights_only=True, mmap=True)`, loaded only the model tensors strictly into segmentation-models-pytorch 0.5.0 (timm 1.0.22) and followed the published inference operations. RGB samples were divided by 255, zero padded on the right and bottom to multiples of 32, evaluated without gradients and cropped after sigmoid at threshold 0.5. The threshold was fixed across all cases. Both masks passed through the same paved-pixel eligibility, roof association and reliability logic on frozen V2.1 predictions.

| Scene | Studio survey | S-EO survey | Studio / S-EO peak RSS | Evaluable buildings, Studio / S-EO |
| --- | ---: | ---: | ---: | ---: |
| Potsdam 512 × 512 | 0.081 s | 1.191 s | 135 / 736 MiB | 0 / 0 of 11 |
| Casablanca 1035 × 711 | 0.232 s | 3.206 s | 162 / 1,080 MiB | 0 / 0 of 4 |
| Second external image 1179 × 1149 | 0.492 s | 10.472 s tiled | 206 / 747 MiB tiled | 0 / 0 of 31 |
| Two known synthetic shadows | 0.017 s | 0.637 s | 122 / 607 MiB | 2 / 0 of 2 |

These are single observations on a shared 1.92 GiB Docker VM. Wall times include detection and association, excluding the earlier semantic segmentation and the 3.84 s S-EO load. RSS is the process high-water mark through each case including imports. It is not incremental memory or the total cost of serving both models. The larger external frame exhausted the 1,120 MiB container limit in the original sequence. The separate retry used 384 px cores with up to 64 px context on each side. Tile boundaries may affect this result.

The S-EO masks contained zero foreground pixels before semantic filtering. A probability check confirmed finite maxima of 0.274 on Potsdam, 0.157 on Casablanca and 0.447 on the tiled external image. These observations apply to the tested inputs and configuration only.

**Manual review.** The diagonal pavement and roof frontage in Potsdam offer no convincing pair of complete, independent shadow endpoints. The divided roadway near (454, 378) in Casablanca is dark pavement. On the second external image, the dark patch around (390, 192) belongs to a tree, while the wedge behind the lower roof near (590, 850) is a plausible building shadow. Both probes were classified as vegetation by segmentation. Neither qualifies as open ground for an attached-shadow measurement. A dark area near (1085, 825) merges with the right boundary and has no secure roof-specific endpoint. No real association was accepted by either pipeline, so these cases cannot establish real-world accuracy or improved precision.

The [controlled fixture](../tests/browser_fixture.py) supplied two unambiguous attached shadows of 30 and 15 px. Studio recovered both lengths and relative indices 100 and 50. S-EO accepted neither. Both pipelines rejected the clipped, vegetation-overlap, detached dark patch and uniform variants. Rejected roofs stay in the CSV and JSON audit only. The production estimate remains relative within one image and cannot supply metric visibility heights.

## GDAL viewshed

The [GDAL documentation](https://gdal.org/en/stable/programs/gdal_viewshed.html) specifies height offsets above the input raster for both endpoints. It warns that input NoData receives no special handling. The comparison used the GDAL 3.9.3 C API from Rasterio 1.4.3 on Windows, in an isolated benchmark environment. Settings were GVM_Edge, normal binary output, curvature coefficient 0, unlimited distance and no resampling. The same full-resolution V2.1 mask and transient suppression were used for both engines.

**Alignment.** The [verified importer](../prepare_elevation.py) checks the LAZ grid against RGB pixel centers within 0.005001 m, converts centimetres and decimetres, and verifies the exact 512 × 512 crop. For the benchmark we assigned the Potsdam projected grid ETRS89 / UTM 33N (EPSG:25833) as a working CRS. The cache contains no independent datum tag. No reprojection was performed. The top-left pixel corner is (367053.30, 5807183.40) m, with 0.05 m columns and −0.05 m rows. Input and output transforms, dimensions and projected CRS matched. Pixel (161, 252) round-tripped at (367061.375, 5807170.775) m, approximately 13.04605° E, 52.39861° N.

Both runs started 10 m above the 46.44 m roof surface, giving Tx = 56.44 m. The effective GDAL surface used the verified DSM on permanent obstacles and Studio's terrain on paving. Only paved endpoints were compared on Potsdam, so +1.5 m measured from the target ground in both engines. Including canopy endpoints would put GDAL receivers above foliage. Studio ignores pavement and the initial host segment as blockers. GDAL can still obstruct on the host and terrain and propagates a raster horizon instead of tracing each touched cell.

| Scene | Studio and GDAL comparison |
| --- | --- |
| Open 41 × 21 raster | All 861 cells clear, including the opposite edge and corner |
| 25 m wall at x = 20 | Both saw 420 paved cells and blocked the other 420 |
| 12 m roof through x = 29 | Studio cleared all 231 outdoor cells after leaving the host. GDAL blocked all 231 |
| Missing obstacle strip at x = 20 | At (40, 10) and (40, 0) Studio returned unassessed and GDAL returned visible with input NoData −9999 |
| Potsdam 6_10 | 99,824 both clear, 7,944 both obstructed, 23,504 Studio-only clear and 203 GDAL-only clear |

Synthetic runs used (0, 10), +2 m mount and +1.5 m receiver. On Potsdam, 23,707 of 131,475 comparable cells differed. A single timed map took 35 ms for GDAL including output closure and 1.72 s for the Studio raster after warm-up. Input preparation was excluded. This is a compatibility check, not a ground-truth accuracy test.

Exact Studio inspections agreed with the native map. At (217, 308) Rx was 33.41 m and Studio cleared the path while GDAL blocked it. At (179, 429) Rx was 32.47 m. Vegetation at (176, 400) reached 36.80 m against a 36.398 m ray, which Studio blocked and GDAL cleared. Both blocked (457, 76), where a building at (310, 163) reached 45.02 m against 45.015 m. Both cleared (162, 371). GDAL comparisons use the corresponding output cell, as the viewshed does not return a first-hit trace.

**Decision.** Neither height-backed visibility nor site ranking switches to GDAL. Both retain the same host-relaxed supercover engine and exact target inspection. Missing endpoint heights stay unassessed and serialize as null. Unknown obstacles without a confirmed blocker leave the ray unassessed. Unsupported RGB uploads use 2D automatically. The display keeps two colors and transparent exclusions. Only assessed rays enter the fixed 75% visibility and 25% openness score. These estimates do not measure RF coverage.
