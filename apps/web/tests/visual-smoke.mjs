
import { chromium } from "playwright";
import fs from "node:fs/promises";

const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 1 });
  const pageErrors = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  const failedResponses = [];
  page.on("response", response => {
    if (response.status() >= 400) failedResponses.push(`${response.status()} ${response.url()}`);
  });
  await page.goto("http://127.0.0.1:8765/", { waitUntil: "networkidle" });
  await page.waitForFunction(() => {
    const status = document.querySelector("#status")?.textContent || "";
    return status.startsWith("Loaded 3 meshes");
  }, { timeout: 90000 });
  const state = await page.evaluate(() => ({
    debug: {
      meshCount: window.__SLHEAD_DEBUG__?.meshCount,
      sessionReady: window.__SLHEAD_DEBUG__?.sessionReady,
      vertexCount: window.__SLHEAD_DEBUG__?.vertexCount,
      bounds: window.__SLHEAD_DEBUG__?.bounds,
    },
    status: document.querySelector("#status")?.textContent,
    canvas: Boolean(document.querySelector("#viewer canvas")),
    canvasSize: {
      width: document.querySelector("#viewer canvas")?.width,
      height: document.querySelector("#viewer canvas")?.height,
    },
    controls: document.querySelectorAll('#controls input[type="range"]').length,
  }));
  if (!state.debug.sessionReady || state.debug.meshCount !== 3 || state.debug.vertexCount <= 0) {
    throw new Error(`Native head geometry did not populate the viewport: ${JSON.stringify(state)}`);
  }
  if (!state.canvas || state.canvasSize.width < 200 || state.canvasSize.height < 200) {
    throw new Error(`Three.js viewport did not initialize: ${JSON.stringify(state)}`);
  }
  if (state.controls <= 0) throw new Error("No native avatar Morph sliders were rendered");
  if (state.debug.bounds.size.some(value => !Number.isFinite(value) || value <= 0)) {
    throw new Error(`Head geometry bounds are invalid: ${JSON.stringify(state.debug.bounds)}`);
  }
  if (pageErrors.length || failedResponses.length) {
    throw new Error(`Browser errors: ${pageErrors.join("; ")}; HTTP errors: ${failedResponses.join("; ")}`);
  }
  await page.screenshot({ path: "slhead-visual-smoke.png", fullPage: true });
  console.log(JSON.stringify({ ok: true, ...state }, null, 2));
} finally {
  await browser.close();
}
