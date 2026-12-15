import { test, expect } from "@playwright/test";
import { resolve } from "node:path";

test("six local pages and real upload through export", async ({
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
    if (
      !r.url().startsWith(baseURL + "/") &&
      !r.url().startsWith("data:")
    )
      external.push(r.url());
  });
  const shot = async (name: string) => {
    await page.evaluate(async () => {
      await document.fonts.ready;
      window.scrollTo(0, 0);
      await Promise.all(
        [...document.images].map((im) => im.decode().catch(() => {})),
      );
    });
    await page.screenshot({
      path: resolve("../screenshots/" + name + ".png"),
      fullPage: name === "segmentation" || name === "density",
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
    page.getByRole("heading", { name: "Project overview" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Prediction explorer" }),
  ).toHaveCount(0);
  await shot("overview");
  await page
    .getByRole("button", { name: "Open segmentation workspace" })
    .click();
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
    .selectOption({ label: "Combined obstacles" });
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
  await shot("density");
  await nav("Dataset");
  await page.getByLabel("Sample partition").selectOption("val");
  await expect(
    page.getByRole("heading", { name: "Scene-disjoint partition" }),
  ).toBeVisible();
  await shot("dataset");
  await nav("Analytics");
  await expect(page.getByText("80.8332%").first()).toBeVisible();
  await shot("analytics-overview");
  await page.getByLabel("Model version").selectOption("V2");
  await expect(page.getByText("Not evaluated").first()).toBeVisible();
  await page
    .getByRole("button", { name: "Test Evaluation", exact: true })
    .click();
  await expect(
    page.getByText("V2 has no independent Test evaluation."),
  ).toBeVisible();
  await page.getByRole("button", { name: "Reset filters" }).click();
  await page
    .getByRole("button", { name: "Training Dynamics", exact: true })
    .click();
  await page.getByLabel("Model version").selectOption("V2.1");
  await page.getByLabel("Learning-rate groups").selectOption("Encoder only");
  await page.getByLabel("First epoch").fill("3");
  await page.getByLabel("Y axis").selectOption("Linear");
  const csvFile = page.waitForEvent("download");
  await page.getByTitle("Export filtered CSV").first().click();
  const fs = await import("node:fs/promises");
  const csv = await fs.readFile((await (await csvFile).path())!, "utf8");
  expect(csv).toContain("encoder_5_decay");
  expect(csv).not.toContain("decoder_head_decay");
  expect(csv.split("\r\n")[1]).toContain('"3"');
  expect(csv).toContain("Scheduled");
  await page.getByRole("button", { name: "Reset filters" }).click();
  const lrPlot = page.locator("section.plot").first();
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
  await shot("analytics-training");
  await page
    .getByRole("button", { name: "Test Evaluation", exact: true })
    .click();
  await page.getByLabel("Test scene").selectOption("3_14");
  await page.getByLabel("Semantic class").selectOption("Buildings");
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
  await page.getByRole("button", { name: "Reset filters" }).click();
  await shot("analytics-test");
  await page
    .getByRole("button", {
      name: "Training Configuration & Efficiency",
      exact: true,
    })
    .click();
  await shot("analytics-config");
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
    "Overview",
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
