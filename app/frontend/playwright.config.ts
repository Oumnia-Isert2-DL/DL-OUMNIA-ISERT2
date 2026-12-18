import { defineConfig } from "@playwright/test";
import { resolve } from "node:path";

const port = 18765;
const baseURL = `http://127.0.0.1:${port}`;
const root = resolve(import.meta.dirname, "../..");
const python = resolve(
  root,
  ".venv",
  process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
);
export default defineConfig({
  webServer: {
    command: `"${python}" -m uvicorn app.tests.browser_fixture:create_app --factory --host 127.0.0.1 --port ${port} --workers 1`,
    cwd: root,
    url: baseURL + "/api/health",
    reuseExistingServer: false,
    timeout: 90000,
  },
  testDir: "./tests",
  workers: 1,
  timeout: 120000,
  use: {
    baseURL,
    channel: process.env.STUDIO_BROWSER || "msedge",
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
    acceptDownloads: true,
  },
});
