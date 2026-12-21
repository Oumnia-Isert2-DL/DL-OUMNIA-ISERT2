import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

test("nine local pages and real upload through export", async ({
  page,
  request,
  baseURL,
}) => {
  let runs = 0;
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/run")) runs++;
  });
  const errors: string[] = [],
    external: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("request", (r) => {
    if (!r.url().startsWith(baseURL + "/") && !r.url().startsWith("data:"))
      external.push(r.url());
  });
  const shot = async (name: string) => {
    if (
      ![
        "home",
        "segmentation",
        "architecture",
        "dataset",
        "fallback",
        "workflow",
        "toolchain",
        "analytics",
        "density",
        "los",
        "placement",
        "heights",
        "height-aware",
        "reference-ray",
        "synthetic-heights",
      ].includes(name)
    )
      return;
    await page.evaluate(async () => {
      await document.fonts.ready;
      window.scrollTo(0, 0);
      await Promise.all(
        [...document.images].map((im) => im.decode().catch(() => {})),
      );
    });
    await page.screenshot({
      path: resolve(
        process.env.STUDIO_SCREENSHOTS || "../screenshots",
        name + ".png",
      ),
      fullPage: [
        "segmentation",
        "architecture",
        "dataset",
        "fallback",
        "workflow",
        "toolchain",
        "analytics",
        "los",
        "density",
        "placement",
        "heights",
        "height-aware",
        "reference-ray",
        "synthetic-heights",
      ].includes(name),
      animations: "disabled",
    });
  };
  const nav = (name: string) =>
    page
      .getByRole("navigation")
      .getByRole("button", { name, exact: true })
      .click();
  await expect
    .poll(
      async () => {
        try {
          return (await request.get("/api/health")).ok();
        } catch {
          return false;
        }
      },
      { timeout: 60000 },
    )
    .toBe(true);
  const synthetic = await (await request.get("/api/active")).json();
  expect(synthetic.image.filename).toBe("synthetic-known-shadows.png");
  await page.goto("/#building-height-estimation");
  await expect(page.getByLabel("Building height layer")).toBeVisible();
  await expect(page.getByRole("spinbutton")).toHaveCount(0);
  const picker = page.getByLabel("Inspect building");
  await expect(picker.locator("option")).toHaveText(["#1", "#3"]);
  await picker.selectOption("3");
  await expect(page.getByText("15.00 px", { exact: true })).toBeVisible();
  await expect(page.getByText("50.0 / 100", { exact: true })).toBeVisible();
  const rejected = await request.get(
    "/api/scenes/" + synthetic.image.id + "/heights/inspect?x=155&y=56",
  );
  expect(await rejected.json()).toBeNull();
  await expect(
    page.getByText(/Not evaluable|profiles|fragmented/i),
  ).toHaveCount(0);
  const heightMap = page.getByRole("img", { name: "Building height map" });
  const pixel = await heightMap.evaluate((el) => {
    const pt = new DOMPoint(32.5, 36.5).matrixTransform(
      el.querySelector("g")!.getScreenCTM()!,
    );
    return [pt.x, pt.y];
  });
  await page.mouse.click(pixel[0], pixel[1]);
  await expect(page.getByText("100.0 / 100")).toBeVisible();
  await expect(page.getByText("30.00 px")).toBeVisible();
  await shot("synthetic-heights");
  const layer = page.getByLabel("Height map layer");
  await layer.selectOption("Original RGB");
  await expect(page.getByLabel("Detected shadow layer")).toHaveCount(0);
  await expect(page.getByLabel("Building height layer")).toHaveCount(0);
  await layer.selectOption("Detected shadows");
  await expect(page.getByLabel("Detected shadow layer")).toBeVisible();
  await layer.selectOption("Relative height index");
  await expect(page.getByLabel("Detected shadow layer")).toHaveCount(0);
  await expect(page.getByLabel("Building height layer")).toBeVisible();
  await nav("Antenna Placement");
  await expect(
    page.getByText(
      /Assumed heights · Buildings 10 m · Mount 10 m · Receiver 1.5 m/,
    ),
  ).toBeVisible();
  const advanced = page.locator("main details.advanced:visible");
  const runPlacement = page.getByRole("button", { name: "Run placement" });
  await expect(advanced).not.toHaveAttribute("open", "");
  await runPlacement.click();
  await expect(
    page.getByRole("table", { name: "Mode comparison" }),
  ).toContainText("Assumed heights", { timeout: 30000 });
  await advanced.locator("summary").click();
  const mode = advanced.getByLabel("Analysis mode");
  const building = advanced.getByLabel("Assumed building height (m)");
  const mount = advanced.getByLabel("Mount above base (m)");
  const receiver = advanced.getByLabel("Receiver height above ground (m)");
  for (const field of [mount, receiver, building]) {
    const previous = await field.inputValue();
    for (const bad of ["", "-1", "0", "1001"]) {
      await field.fill(bad);
      await expect(runPlacement).toBeDisabled();
      await expect(
        page.locator('[aria-label="Best rooftop antenna"]'),
      ).toHaveCount(0);
    }
    await field.fill(previous);
  }
  await mode.selectOption("2d");
  await expect(building).toHaveCount(0);
  await expect(page.getByText("2D · Building footprints")).toBeVisible();
  await advanced.locator("summary").click();
  await page.getByRole("button", { name: "Run placement" }).click();
  await expect(page.locator('[aria-label="Best rooftop antenna"]')).toHaveCount(
    1,
    { timeout: 30000 },
  );
  await expect(
    page.getByRole("table", { name: "Mode comparison" }),
  ).toHaveCount(0);
  await expect(
    page.getByText(/Clear rays ·/).filter({ visible: true }),
  ).toBeVisible();
  await shot("fallback");
  const viewport = page.getByRole("img", { name: "Interactive LoS map" });
  const clickPixel = async (x: number, y: number) => {
    const pos = await viewport.evaluate(
      (el, p) => {
        const g = el.querySelector("g")!;
        const pt = new DOMPoint(p[0] + 0.5, p[1] + 0.5).matrixTransform(
          g.getScreenCTM()!,
        );
        return [pt.x, pt.y];
      },
      [x, y],
    );
    await page.mouse.click(pos[0], pos[1]);
  };
  await advanced.locator("summary").click();
  await mode.selectOption("assumed");
  await building.fill("5");
  await runPlacement.click();
  await expect(page.locator('[aria-label="Best rooftop antenna"]')).toHaveCount(
    1,
  );
  await nav("Line of Sight");
  await advanced.locator("summary").click();
  await expect(building).toHaveValue("5");
  await viewport.scrollIntoViewIfNeeded();
  await clickPixel(7, 39);
  await expect(page.getByLabel("Sampled visibility")).toBeVisible();
  await clickPixel(83, 39);
  const decision = page.locator(".ray-info h3");
  await expect(decision).toHaveText("Obstructed");
  for (const [field, value, expected] of [
    [mount, "30", "Clear"],
    [mount, "10", "Obstructed"],
    [receiver, "12", "Clear"],
    [building, "15", "Obstructed"],
  ] as const) {
    await field.fill(value);
    await expect(page.getByRole("link", { name: "LoS PNG" })).toHaveCount(0);
    await page.getByRole("button", { name: "Recalculate" }).click();
    await expect(decision).toHaveText(expected);
    await expect(page.getByText("Exact ray to (83, 39)")).toBeVisible();
  }
  expect(runs).toBe(0);

  expect((await request.delete("/api/scenes/" + synthetic.image.id)).ok()).toBe(
    true,
  );
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Apply Segmentation", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Prediction explorer" }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", {
      name: /Architecture Comparison/,
    }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("region", { name: "Studio services" }).getByRole("button"),
  ).toHaveCount(8);
  await page
    .getByRole("main")
    .getByRole("button", { name: "Antenna Placement", exact: true })
    .click();
  await expect(
    page.getByRole("heading", {
      name: "Segment an image to find a rooftop",
    }),
  ).toBeVisible();
  await nav("Home");
  await shot("home");
  await page.getByRole("button", { name: "Apply Segmentation" }).click();
  await page.getByRole("button", { name: "Use demo image" }).click();
  await expect(page.getByRole("heading", { name: /6_10_1536/ })).toBeVisible();
  await page.getByRole("button", { name: "Reset workspace" }).click();
  await page
    .getByLabel("Upload aerial image")
    .setInputFiles(resolve("../assets/demo.png"));
  await expect(page.getByRole("heading", { name: "demo.png" })).toBeVisible();
  await page
    .getByRole("button", { name: "Run segmentation", exact: true })
    .click();
  await expect(
    page.getByText("Segmentation complete", { exact: false }).first(),
  ).toBeVisible({ timeout: 90000 });
  await expect(
    page.getByRole("heading", { name: "Land-cover distribution" }),
  ).toBeVisible();
  await expect(
    page.locator('canvas[aria-label="Semantic prediction"]'),
  ).toBeVisible();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await page.getByRole("button", { name: "Reset view" }).click();
  await page.getByRole("button", { name: "Full-size inspection" }).click();
  await page.keyboard.press("Escape");
  await page.getByLabel("Overlay opacity").press("ArrowRight");
  await page.getByRole("checkbox", { name: "Vegetation" }).uncheck();
  await page.getByRole("checkbox", { name: "Vegetation" }).check();
  const dl = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download all (.zip)" }).click();
  expect((await dl).suggestedFilename()).toBe("demo_results.zip");
  await shot("segmentation");
  const current = await (await request.get("/api/active")).json();
  await page.getByRole("button", { name: "Analyze Obstacle Density" }).click();
  await expect(
    page.getByRole("heading", { name: "Selected zone · R1C1" }),
  ).toBeVisible();
  await page.getByLabel("Grid size", { exact: true }).fill("63");
  await page.getByLabel("Density metric").selectOption({ label: "Vegetation" });
  await page.getByLabel("Map layer").selectOption("Heatmap");
  const map = page.getByRole("img", { name: "Interactive density map" });
  await expect(map).toBeVisible();
  await expect(page.getByText("Vegetation · 9 × 9 cells")).toBeVisible();
  const box = await map.boundingBox();
  await map.click({ position: { x: box!.width / 2, y: box!.height / 2 } });
  await expect(
    page.getByRole("heading", { name: "Selected zone · R5C5" }),
  ).toBeVisible();
  await shot("density-zone");
  await page
    .getByLabel("Density metric")
    .selectOption({ label: "Weighted obstacle index" });
  await page.getByLabel("Map layer").selectOption("Overlay");
  await page.getByLabel("Threshold 1").fill("20");
  await page.getByLabel("Grid size", { exact: true }).fill("64");
  await expect(
    page.getByRole("heading", { name: "Selected zone · R1C1" }),
  ).toBeVisible();
  await page.getByLabel("Sort cells").selectOption("Highest first");
  await page.getByRole("button", { name: "Next", exact: true }).click();
  const dz = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await dz).suggestedFilename()).toMatch(/density_64_zip/);
  expect(runs).toBe(1);
  await page.getByLabel("Vegetation coefficient").press("ArrowRight");
  await expect(page.getByLabel("Vegetation coefficient")).toHaveValue("0.45");
  await page.getByRole("button", { name: "Reset coefficients" }).click();
  await expect(
    page.getByRole("heading", { name: "Density map" }),
  ).toBeVisible();
  await shot("density");
  await page.getByRole("button", { name: "Analyze line of sight" }).click();
  const observer = await page.evaluate(async (id) => {
    const image = new Image();
    image.src = "/api/scenes/" + id + "/exports/raw?download=false";
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.width;
    canvas.height = image.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(image, 0, 0);
    const pixels = ctx.getImageData(0, 0, image.width, image.height).data;
    for (let y = 190; y < 340; y++)
      for (let x = 190; x < 340; x++)
        if (pixels[4 * (y * image.width + x)] === 2) return [x, y];
    throw Error("Missing paved demo pixel");
  }, current.image.id);
  await clickPixel(observer[0], observer[1]);
  await expect(page.getByLabel("Sampled visibility")).toBeVisible({
    timeout: 30000,
  });
  // The two images must share the same transform in every viewing state.
  const checkAlignment = async () => {
    const aligned = await viewport.evaluate((el) => {
      const [rgb, overlay] = el.querySelectorAll("image");
      if (!overlay) return false;
      const a = rgb.getBoundingClientRect(),
        b = overlay.getBoundingClientRect();
      return (
        a.width > 0 &&
        a.height > 0 &&
        a.x === b.x &&
        a.y === b.y &&
        a.width === b.width &&
        a.height === b.height &&
        getComputedStyle(overlay).imageRendering === "pixelated"
      );
    });
    expect(aligned).toBe(true);
  };
  await checkAlignment();
  await page.getByRole("button", { name: "Zoom in", exact: true }).click();
  const rect = (await viewport.boundingBox())!;
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
  await page.mouse.down();
  await page.mouse.move(
    rect.x + rect.width / 2 + 47,
    rect.y + rect.height / 2 + 21,
    { steps: 4 },
  );
  await page.mouse.up();
  await checkAlignment();
  await page.getByRole("button", { name: "Fullscreen viewer" }).click();
  await expect
    .poll(() => page.evaluate(() => !!document.fullscreenElement))
    .toBe(true);
  await checkAlignment();
  await page.evaluate(() => document.exitFullscreen());
  await page.getByRole("button", { name: "Fit to screen" }).click();
  await checkAlignment();
  await clickPixel(observer[0] + 65, observer[1] + 30);
  await expect(page.getByText(/Exact ray to/)).toBeVisible();
  await shot("los");
  const losFile = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await losFile).suggestedFilename()).toBe("demo_los_zip.zip");
  expect(runs).toBe(1);
  await nav("Antenna Placement");
  const hasRef = current.image.reference_available;
  if (hasRef) {
    const settings = page.locator("main details.advanced:visible");
    await expect(settings).not.toHaveAttribute("open", "");
    await settings.locator("summary").click();
    await expect(
      settings.getByLabel("Assumed building height (m)"),
    ).toHaveCount(0);
    await expect(settings.getByLabel("Mount above base (m)")).toHaveValue("10");
    await expect(
      settings.getByLabel("Receiver height above ground (m)"),
    ).toHaveValue("1.5");
    await settings.locator("summary").click();
  }
  const placementResponse = page.waitForResponse((r) =>
    r.url().includes("/placement/view?mode=auto"),
  );
  await page.getByRole("button", { name: "Run placement" }).click();
  const { recommendation } = await (await placementResponse).json();
  const antenna = page.locator('[aria-label="Best rooftop antenna"]');
  const checkMarker = async (activeSite = recommendation) => {
    const layer = page.locator(".rooftop .map-surface > g");
    await expect(antenna).toHaveCount(1);
    await expect(antenna.locator(".antenna-pin")).toHaveCount(1);
    await expect(antenna.locator("svg")).toBeVisible();
    await expect(layer.locator(":scope > :not(image)")).toHaveCount(1);
    await expect(
      layer.locator(":scope > :last-child [aria-label='Best rooftop antenna']"),
    ).toHaveCount(1);
    // Compare the pin tip to the rendered RGB pixel, independently of the map transform.
    await expect
      .poll(() =>
        antenna.evaluate((el, site) => {
          const svg = el.closest(".map-surface")!;
          const rgb = svg.querySelector("image")!;
          const image = rgb.getBoundingClientRect();
          const viewport = svg.getBoundingClientRect();
          const pin = el.querySelector<SVGPathElement>(".antenna-pin")!;
          const tip = pin
            .getPointAtLength(0)
            .matrixTransform(pin.getScreenCTM()!);
          const box = pin.getBoundingClientRect();
          return (
            Math.abs(
              tip.x -
                (image.left +
                  ((site.x + 0.5) * image.width) / rgb.width.baseVal.value),
            ) < 1 &&
            Math.abs(
              tip.y -
                (image.top +
                  ((site.y + 0.5) * image.height) / rgb.height.baseVal.value),
            ) < 1 &&
            box.top >= viewport.top &&
            box.bottom <= viewport.bottom &&
            box.left >= viewport.left &&
            box.right <= viewport.right &&
            Math.abs(box.height - 50) < 1
          );
        }, activeSite),
      )
      .toBe(true);
  };
  await checkMarker();
  const overlay = page.locator('[aria-label="Full-image probable LoS"]');
  await expect(overlay).toBeVisible();
  await expect(overlay).not.toHaveAttribute("clip-path", /.+/);
  const rooftop = page.locator(".rooftop");
  await expect(
    rooftop.locator(
      "table:not([aria-label='Mode comparison']), input[type=number], input[type=range], [data-site-rank]",
    ),
  ).toHaveCount(0);
  await expect(
    rooftop.getByRole("button", { name: /vehicle|candidate|undo|clear/i }),
  ).toHaveCount(0);
  await expect(rooftop.getByRole("checkbox")).toHaveCount(1);
  await expect(rooftop.locator(".kpi-strip strong")).toHaveCount(4);
  await expect(rooftop.getByText("Weighted obstacle density")).toBeVisible();
  await expect(rooftop.getByText("Recommended position (x, y)")).toBeVisible();
  await rooftop.getByRole("button", { name: "Zoom in" }).click();
  await checkMarker();
  const surface = rooftop.locator(".map-surface");
  const bounds = await surface.boundingBox();
  const center = {
    x: bounds!.x + bounds!.width / 2,
    y: bounds!.y + bounds!.height / 2,
  };
  await page.mouse.move(center.x, center.y);
  await page.mouse.down();
  await page.mouse.move(center.x + 60, center.y + 80, { steps: 4 });
  await page.mouse.up();
  await checkMarker();
  await rooftop.getByRole("button", { name: "Fit to screen" }).click();
  await rooftop.getByRole("button", { name: "Zoom out" }).click();
  await checkMarker();
  await rooftop.getByRole("button", { name: "Fit to screen" }).click();
  await rooftop.getByRole("button", { name: "Fullscreen viewer" }).click();
  await expect
    .poll(() => page.evaluate(() => !!document.fullscreenElement))
    .toBe(true);
  await checkMarker();
  await page.evaluate(() => document.exitFullscreen());
  await page.getByRole("checkbox", { name: "Show probable LoS" }).uncheck();
  await expect(overlay).toHaveCount(0);
  await checkMarker();
  await page.getByRole("checkbox", { name: "Show probable LoS" }).check();
  await expect(overlay).toBeVisible();
  await checkMarker();
  await page.setViewportSize({ width: 390, height: 844 });
  await checkMarker();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await checkMarker();
  await shot("placement");
  for (const format of ["PNG", "CSV", "JSON", "ZIP"]) {
    const file = page.waitForEvent("download");
    await page.getByRole("link", { name: format, exact: true }).click();
    expect((await file).suggestedFilename()).toBe(
      "demo_antenna_placement." + format.toLowerCase(),
    );
  }
  expect(runs).toBe(1);
  await nav("Building Height Estimation");
  await expect(
    page.getByText("No reliable building shadows detected.", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByLabel("Building height map").locator("image"),
  ).toHaveCount(1);
  await expect(page.getByLabel("Inspect building")).toHaveCount(0);
  await expect(page.getByLabel("Height map layer")).toHaveCount(0);
  await expect(page.getByText("Building inspection")).toHaveCount(0);
  await shot("heights");
  const heightFile = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await heightFile).suggestedFilename()).toBe("demo_heights.zip");
  await nav("Antenna Placement");
  const verticalResponse = page.waitForResponse((r) =>
    r.url().includes("/placement/view?mode=auto"),
  );
  await page.getByRole("button", { name: "Run placement" }).click();
  const vertical = await (await verticalResponse).json();
  if (hasRef) {
    expect(vertical.geometry.source).toBe("reference");
    expect(vertical.recommendation).toEqual(recommendation);
    expect(vertical.geometry.mount).toBe(10);
    expect(vertical.comparison_2d.total_rays).toBe(recommendation.total_rays);
    expect(vertical.recommendation.total_rays).toBe(recommendation.total_rays);
    const site = vertical.recommendation;
    expect(site.clear_rays + site.obstructed_rays).toBe(site.total_rays);
    expect(site.los_fraction).toBeCloseTo(site.clear_rays / site.total_rays);
    await expect(
      page.getByText("Clear visibility", { exact: true }),
    ).toBeVisible();
    await expect(page.locator(".rooftop .los-legend span")).toHaveText([
      "Clear",
      "Obstructed",
    ]);
    await expect(page.getByText(/RF coverage unverified/)).toBeVisible();
    await expect(
      page.getByRole("table", { name: "Mode comparison" }),
    ).toBeVisible();
    await expect(
      page.getByText(/Clear rays ·/).filter({ visible: true }),
    ).toBeVisible();
    await expect(page.getByText(/Obstructed rays ·/)).toBeVisible();
    await expect(overlay).toBeVisible();
    await checkMarker(vertical.recommendation);
    await shot("height-aware");
  } else {
    await expect(
      page.getByText(
        /Assumed heights · Buildings 10 m · Mount 10 m · Receiver 1.5 m/,
      ),
    ).toBeVisible();
    await checkMarker();
  }
  await expect(antenna).toHaveCount(1);
  await expect(page.getByText(/assessed of/)).toBeVisible();
  await nav("Line of Sight");
  if (hasRef) {
    await expect(page.getByLabel("Radius (px)")).toHaveCount(0);
    await clickPixel(vertical.recommendation.x, vertical.recommendation.y);
    await expect(
      page.getByText(/Clear rays ·/).filter({ visible: true }),
    ).toBeVisible();
    await expect(page.locator(".los-legend:visible span")).toHaveText([
      "Clear",
      "Obstructed",
    ]);
    await clickPixel(325, 418);
    await expect(page.locator(".ray-info h3")).toHaveText("Clear");
    await clickPixel(46, 15);
    await expect(page.getByText(/First hit .*Surface/)).toBeVisible();
    await shot("reference-ray");
  } else {
    await clickPixel(observer[0], observer[1]);
    await expect(
      page.getByText(/Clear rays ·/).filter({ visible: true }),
    ).toBeVisible();
    await clickPixel(observer[0] + 65, observer[1] + 30);
  }
  await expect(page.getByText(/Exact ray to/)).toBeVisible();
  expect(runs).toBe(1);
  await nav("Dataset");
  await page.getByLabel("Sample partition").selectOption("val");
  await expect(
    page.getByRole("heading", { name: "Scene-disjoint partition" }),
  ).toBeVisible();
  await shot("dataset");
  await nav("Analytics");
  await expect(page.getByText("80.8332%").first()).toBeVisible();
  await shot("analytics");
  await page.getByLabel("First epoch").fill("3");
  await page.getByLabel("Learning-rate axis").selectOption("Linear");
  const lrPlot = page.locator("section.plot").filter({
    has: page.getByRole("heading", { name: "Layer-wise learning rates" }),
  });
  const csvFile = page.waitForEvent("download");
  await lrPlot.getByTitle("Export filtered CSV").click();
  const fs = await import("node:fs/promises");
  const csv = await fs.readFile((await (await csvFile).path())!, "utf8");
  expect(csv).toContain("decoder_head_decay");
  expect(csv).toContain("Scheduled");
  expect(csv.split("\r\n")[1]).toContain('"3"');
  await lrPlot.getByRole("button", { name: "Encoder E3", exact: true }).click();
  await expect(
    lrPlot.getByRole("button", { name: "Encoder E3", exact: true }),
  ).toHaveAttribute("aria-pressed", "false");
  await lrPlot.getByRole("button", { name: "Encoder E3", exact: true }).click();
  await lrPlot.getByTitle("Fullscreen chart").click();
  await expect
    .poll(() => page.evaluate(() => !!document.fullscreenElement))
    .toBe(true);
  await page.evaluate(() => document.exitFullscreen());
  const svgFile = page.waitForEvent("download");
  await lrPlot.getByTitle("Export chart SVG").click();
  const chartSvg = await fs.readFile((await (await svgFile).path())!, "utf8");
  expect(chartSvg).toContain("Selected 23");
  expect(chartSvg).toContain("<path");
  expect(
    await page.evaluate(
      (svg) =>
        new DOMParser()
          .parseFromString(svg, "image/svg+xml")
          .querySelector("parsererror") === null,
      chartSvg,
    ),
  ).toBe(true);
  await page.getByLabel("Test scene").selectOption("3_14");
  const evidence = await (await request.get("/api/science")).json();
  const counts =
    evidence.reports["v2.1"].per_scene["3_14"].confusion_gt_rows_pred_cols[0];
  const diagonal = page.locator(".matrix-cell").first();
  await expect(diagonal).toHaveText(
    (
      (100 * counts[0]) /
      counts.reduce((a: number, b: number) => a + b, 0)
    ).toFixed(2) + "%",
  );
  await page.getByLabel("Confusion units").selectOption("Raw count");
  await expect(diagonal).toHaveText(counts[0].toLocaleString("en-US"));
  await nav("Architecture");
  for (const [name, slug] of [
    ["Model architecture", "architecture"],
    ["Segmentation workflow", "workflow"],
    ["Development toolchain", "toolchain"],
  ]) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(page.getByRole("img", { name, exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Zoom in", exact: true }).click();
    await page.getByRole("button", { name: "Fit to screen" }).click();
    await page.getByRole("button", { name: "Fullscreen viewer" }).click();
    await expect
      .poll(() => page.evaluate(() => !!document.fullscreenElement))
      .toBe(true);
    await page.evaluate(() => document.exitFullscreen());
    const img = page.getByRole("img", { name, exact: true });
    const rect = await img.boundingBox();
    await page.mouse.move(rect!.x + 60, rect!.y + 90);
    await page.mouse.down();
    await page.mouse.move(rect!.x + 95, rect!.y + 110);
    await page.mouse.up();
    await page.getByRole("button", { name: "Fit to screen" }).click();
    const download = page.waitForEvent("download");
    await page.getByRole("link", { name: "Download SVG" }).click();
    expect((await download).suggestedFilename()).toMatch(/\.svg$/);
    if (slug !== "toolchain") {
      const source =
        slug === "architecture"
          ? "VGGNET Architecture.xml"
          : "Segmentation_Workflow.drawio.xml";
      const pending = page.waitForEvent("download");
      await page.getByRole("link", { name: "Original XML" }).click();
      const xml = await pending;
      expect(xml.suggestedFilename()).toBe(source);
      expect(readFileSync(await xml.path())).toEqual(
        readFileSync(resolve("../../docs/diagrams", source)),
      );
    }
    await shot(slug);
  }
  await nav("Segmentation");
  await page
    .getByLabel("Upload aerial image")
    .setInputFiles(resolve("../assets/potsdam-overview.jpg"));
  await expect(
    page.getByRole("heading", { name: "potsdam-overview.jpg" }),
  ).toBeVisible();
  await nav("Obstacle Density");
  await expect(
    page.getByRole("heading", {
      name: "Segment an image to inspect its zones",
    }),
  ).toBeVisible();
  expect(
    (
      await request.get("/api/scenes/" + current.image.id + "/density")
    ).status(),
  ).toBe(404);
  expect(runs).toBe(1);
  await nav("Antenna Placement");
  await expect(antenna).toHaveCount(0);
  await expect(overlay).toHaveCount(0);
  await expect(
    page.getByRole("heading", {
      name: "Segment an image to find a rooftop",
    }),
  ).toBeVisible();
  expect(
    (
      await request.get("/api/scenes/" + current.image.id + "/placement/view")
    ).status(),
  ).toBe(404);
  await page.getByTitle("Toggle sidebar").click();
  await page.reload();
  await expect(page.locator(".shell")).toHaveClass(/collapsed/);
  await page.getByTitle("Toggle sidebar").click();
  await page.setViewportSize({ width: 390, height: 844 });
  for (const view of [
    "Home",
    "Line of Sight",
    "Antenna Placement",
    "Building Height Estimation",
    "Architecture",
    "Analytics",
    "Dataset",
    "Obstacle Density",
    "Segmentation",
  ]) {
    await nav(view);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
      view + " mobile overflow",
    ).toBeTruthy();
  }
  expect(errors).toEqual([]);
  expect(external).toEqual([]);
  expect((await request.get("/api/health")).ok()).toBeTruthy();
});
