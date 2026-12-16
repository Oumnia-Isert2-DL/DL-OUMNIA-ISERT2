import { test, expect } from "@playwright/test";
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
  const shot = async (name: string) => {
    if (!["home", "analytics", "density", "los"].includes(name)) return;
    await page.evaluate(async () => {
      await document.fonts.ready;
      window.scrollTo(0, 0);
      await Promise.all(
        [...document.images].map((im) => im.decode().catch(() => {})),
      );
    });
    await page.screenshot({
      path: resolve("../screenshots/" + name + ".png"),
      fullPage: ["analytics", "los", "density"].includes(name),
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
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Apply Segmentation", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Prediction explorer" }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: /Unavailable.*Antenna Placement/ }),
  ).toBeDisabled();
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
  const viewport = page.getByRole("img", { name: "Interactive LoS map" });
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
  await clickPixel(observer[0], observer[1]);
  await expect(
    page.getByRole("heading", { name: "Estimated grid" }),
  ).toBeVisible();
  await clickPixel(observer[0] + 65, observer[1] + 30);
  await expect(page.getByText(/Exact ray to/)).toBeVisible();
  await shot("los");
  const losFile = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await losFile).suggestedFilename()).toBe("demo_los_zip.zip");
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
  const lrPlot = page
    .locator("section.plot")
    .filter({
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
    ["VGG16-BN U-Net", "architecture"],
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
      const xml = await request.get("/api/diagrams/" + slug + "/xml");
      expect(await xml.text()).toContain("<mxGraphModel");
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
  await page.getByTitle("Toggle sidebar").click();
  await page.reload();
  await expect(page.locator(".shell")).toHaveClass(/collapsed/);
  await page.getByTitle("Toggle sidebar").click();
  await page.setViewportSize({ width: 390, height: 844 });
  for (const view of [
    "Home",
    "Line of Sight",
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
