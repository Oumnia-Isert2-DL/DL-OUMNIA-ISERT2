import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

test("seven local pages and real upload through export", async ({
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
  async function switchTheme(next: "light" | "dark") {
    await page
      .getByRole("button", { name: "Switch to " + next + " theme" })
      .click();
    await expect(page.locator("html")).toHaveCSS("color-scheme", next);
    await expect(page.locator("body")).toHaveCSS(
      "background-color",
      next === "light" ? "rgb(243, 246, 250)" : "rgb(11, 17, 27)",
    );
  }
  const shot = async (name: string) => {
    if (
      ![
        "home",
        "segmentation",
        "architecture",
        "workflow",
        "toolchain",
        "analytics",
        "density",
        "los",
        "placement",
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
        "workflow",
        "toolchain",
        "analytics",
        "los",
        "density",
        "placement",
      ].includes(name),
      animations: "disabled",
    });
    await switchTheme("light");
    const card = page.locator(".card:visible").first();
    if (await card.count())
      await expect(card).toHaveCSS("background-color", "rgb(255, 255, 255)");
    if (process.env.STUDIO_SCREENSHOTS)
      await page.screenshot({
        path: resolve(process.env.STUDIO_SCREENSHOTS, name + "-light.png"),
        fullPage: true,
        animations: "disabled",
      });
    await switchTheme("dark");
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
  expect(synthetic.image.filename).toBe("synthetic-roofs.png");
  for (const hash of ["building-height-estimation", "dataset"]) {
    await page.goto("/#" + hash);
    await expect(
      page.getByRole("region", { name: "Studio services" }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Building Height Estimation|Dataset/ }),
    ).toHaveCount(0);
  }
  const html = page.locator("html");
  await expect(html).toHaveAttribute("data-theme", "dark");
  await expect(
    page.locator("header .model-tag, header .header-meta"),
  ).toHaveCount(0);
  await switchTheme("light");
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "light");
  await switchTheme("dark");
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "dark");
  await nav("Antenna Placement");
  const runPlacement = page.getByRole("button", { name: "Run placement" });
  const noPlacementSettings = async () => {
    await expect(page.getByText("Advanced Settings")).toHaveCount(0);
    await expect(page.getByRole("spinbutton")).toHaveCount(0);
    await expect(page.getByRole("combobox")).toHaveCount(0);
  };
  await noPlacementSettings();
  await runPlacement.click();
  await expect(page.getByLabel("Best rooftop antenna")).toHaveCount(1);
  await expect(page.locator(".rooftop .kpi-strip strong")).toHaveCount(1);
  await nav("Line of Sight");
  const building = page.getByLabel("Building height (m)", { exact: true });
  const mount = page.getByLabel("Mount above base — Tx (m)");
  const receiver = page.getByLabel("Receiver height — Rx (m)");
  const defaults = async () => {
    await expect(page.getByRole("spinbutton")).toHaveCount(3);
    await expect(page.getByText("Advanced Settings")).toHaveCount(0);
    await expect(page.getByLabel("Analysis mode")).toHaveCount(0);
    await expect(
      page.getByText("Height-aware · Assumed building heights"),
    ).toBeVisible();
    await expect(building).toHaveValue("15");
    await expect(mount).toHaveValue("10");
    await expect(receiver).toHaveValue("1.5");
  };
  await defaults();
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
  await viewport.scrollIntoViewIfNeeded();
  await clickPixel(7, 39);
  await expect(page.getByLabel("Sampled visibility")).toBeVisible({
    timeout: 60000,
  });
  await clickPixel(83, 39);
  const decision = page.locator(".ray-info h3");
  await expect(decision).toHaveText("Obstructed");
  await expect(page.getByText("Tx: 10 m above ground")).toBeVisible();
  const moveObserver = async (x: number) => {
    await page.getByRole("button", { name: "Place observer" }).click();
    await clickPixel(x, 39);
    await expect(page.getByText("Exact ray to (83, 39)")).toBeVisible();
  };
  await moveObserver(32);
  await expect(page.getByText("Tx: 25 m above ground")).toBeVisible();
  await expect(page.getByText("Rx: 1.5 m above ground")).toBeVisible();
  await expect(decision).toHaveText("Obstructed");
  await building.fill("5");
  await expect(page.getByText("Tx: 15 m above ground")).toBeVisible();
  await expect(decision).toHaveText("Clear");
  await expect(page.getByText("Exact ray to (83, 39)")).toBeVisible();
  await moveObserver(7);
  await expect(page.getByText("Tx: 10 m above ground")).toBeVisible();
  await expect(decision).toHaveText("Obstructed");
  await building.fill("2");
  await expect(decision).toHaveText("Clear");
  await expect(page.getByText("Tx: 10 m above ground")).toBeVisible();
  await building.fill("15");
  await expect(decision).toHaveText("Obstructed");
  for (const field of [mount, receiver, building]) {
    const previous = await field.inputValue();
    for (const bad of ["", "-1", "0", "1001"]) {
      await field.fill(bad);
      await expect(
        page.getByRole("button", { name: "Recalculate" }),
      ).toBeDisabled();
      await expect(page.getByRole("alert")).toBeVisible();
    }
    await field.fill(previous);
  }
  for (const [field, value, expected] of [
    [mount, "20", "Obstructed"],
    [receiver, "20", "Clear"],
    [building, "21", "Obstructed"],
    [building, "5", "Clear"],
    [receiver, "1.5", "Clear"],
    [mount, "10", "Obstructed"],
  ] as const) {
    await field.fill(value);
    await expect(page.getByRole("link", { name: "LoS PNG" })).toHaveCount(0);
    if (field !== building)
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
  ).toHaveCount(6);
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
  await expect(
    page.getByRole("heading", { name: /Grid.cell statistics/i }),
  ).toHaveCount(0);
  await expect(page.getByLabel("Sort cells")).toHaveCount(0);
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
  await defaults();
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
  await expect(page.getByText("Rx: 1.5 m above ground")).toBeVisible();
  await expect(page.getByText("Tx: 10 m above ground")).toBeVisible();
  await shot("los");

  const losFile = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await losFile).suggestedFilename()).toBe("demo_los_zip.zip");
  expect(runs).toBe(1);
  await building.fill("23");
  await mount.fill("4");
  await nav("Antenna Placement");
  await noPlacementSettings();
  const placementResponse = page.waitForResponse((r) =>
    r.url().includes("/placement/view"),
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
  const overlay = page.locator('[aria-label="Full-image planning zone"]');
  await expect(overlay).toBeVisible();
  await expect(overlay).not.toHaveAttribute("clip-path", /.+/);
  const rooftop = page.locator(".rooftop");
  await expect(
    rooftop.locator(
      "table, input[type=number], input[type=range], [data-site-rank]",
    ),
  ).toHaveCount(0);
  await expect(
    rooftop.getByRole("button", { name: /vehicle|candidate|undo|clear/i }),
  ).toHaveCount(0);
  await expect(rooftop.getByRole("checkbox")).toHaveCount(0);
  await expect(rooftop.locator(".kpi-strip strong")).toHaveCount(1);
  await expect(
    rooftop.getByText("Estimated planning zone", { exact: true }),
  ).toBeVisible();
  await expect(rooftop.locator(".los-legend span")).toHaveText([
    "Within estimated planning zone",
    "Outside estimated planning zone",
  ]);
  await expect(
    rooftop.getByText(
      /suitability score|clear visibility|Distance to paved|Effective antenna|Roof edge|Assumed roofs|Mount 10 m/i,
    ),
  ).toHaveCount(0);
  const zone = await overlay.evaluate(async (el) => {
    const image = new Image();
    image.src = el.getAttribute("href")!;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.width;
    canvas.height = image.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(image, 0, 0);
    const pixels = ctx.getImageData(0, 0, image.width, image.height).data;
    let red = 0,
      green = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i] === 43 && pixels[i + 1] === 169 && pixels[i + 2] === 112)
        green++;
      if (pixels[i] === 215 && pixels[i + 1] === 76 && pixels[i + 2] === 78)
        red++;
    }
    return { red, green };
  });
  expect(zone.red).toBeGreaterThan(0);
  expect(zone.green).toBeGreaterThan(zone.red);
  expect(zone.red + zone.green).toBe(512 * 512);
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
  await nav("Home");
  await nav("Antenna Placement");
  const verticalResponse = page.waitForResponse((r) =>
    r.url().includes("/placement/view"),
  );
  await page.getByRole("button", { name: "Run placement" }).click();
  const vertical = await (await verticalResponse).json();
  expect(vertical.recommendation).toEqual(recommendation);
  expect(vertical.geometry.building_height).toBe(15);
  expect(vertical.geometry.mount).toBe(10);
  expect(vertical.geometry.receiver).toBe(1.5);
  await checkMarker();
  await nav("Line of Sight");
  await expect(building).toHaveValue("23");
  await expect(mount).toHaveValue("4");
  await building.fill("15");
  await mount.fill("10");
  await viewport.scrollIntoViewIfNeeded();
  await clickPixel(recommendation.x, recommendation.y);
  await expect(page.getByText("Tx: 25 m above ground")).toBeVisible();
  await expect(page.locator(".los-legend:visible span")).toHaveText([
    "Clear",
    "Obstructed",
  ]);
  await clickPixel(46, 15);
  await expect(page.getByText(/Exact ray to/)).toBeVisible();
  expect(runs).toBe(1);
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
    "Architecture",
    "Analytics",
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
