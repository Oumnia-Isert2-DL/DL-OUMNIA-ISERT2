import { test, expect } from "@playwright/test";
import { resolve } from "node:path";

test("five local pages and real upload through export", async ({
  page,
  request,
}) => {
  const errors: string[] = [],
    external: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("request", (r) => {
    if (
      !r.url().startsWith("http://127.0.0.1:8765/") &&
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
      fullPage: name === "segmentation" || name === "experiments",
      animations: "disabled",
    });
  };
  const nav = (name: string) =>
    page
      .getByRole("navigation")
      .getByRole("button", { name, exact: true })
      .click();
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Project overview" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Next example" }).click();
  await page.getByRole("button", { name: "Previous example" }).click();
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
  await nav("Dataset");
  await page.getByLabel("Sample partition").selectOption("val");
  await expect(
    page.getByRole("heading", { name: "Scene-disjoint partition" }),
  ).toBeVisible();
  await shot("dataset");
  await nav("Experiments");
  await page.getByLabel("Training series").selectOption("Class IoU");
  await page.getByLabel("Evaluation release").selectOption("v1");
  await page.getByRole("button", { name: "Next example" }).click();
  await page.getByLabel("Training series").selectOption("Mean IoU");
  await shot("experiments");
  await nav("Architecture");
  await page.getByRole("button", { name: /DECODER D3/ }).click();
  await expect(page.locator(".stage-detail")).toContainText("E3");
  await shot("architecture");
  await page.getByTitle("Toggle sidebar").click();
  await page.reload();
  await expect(page.locator(".shell")).toHaveClass(/collapsed/);
  await page.getByTitle("Toggle sidebar").click();
  await page.setViewportSize({ width: 390, height: 844 });
  await nav("Overview");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  expect(errors).toEqual([]);
  expect(external).toEqual([]);
  expect((await request.get("/api/health")).ok()).toBeTruthy();
});
