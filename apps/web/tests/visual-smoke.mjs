import { chromium } from "playwright";

const browser = await chromium.launch({ headless: true, args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"] });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 1 });
  const pageErrors = [];
  const consoleErrors = [];
  const failedRequests = [];
  const failedResponses = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  page.on("console", message => { if (message.type() === "error") consoleErrors.push(message.text()); });
  page.on("requestfailed", request => failedRequests.push(request.url() + " " + (request.failure()?.errorText || "")));
  page.on("response", response => { if (response.status() >= 400) failedResponses.push(response.status() + " " + response.url()); });
  await page.goto("http://127.0.0.1:8765/", { waitUntil: "networkidle" });
  try {
    await page.waitForFunction(() => {
      const status = document.querySelector("#status")?.textContent || "";
      return status.startsWith("Loaded 3 meshes") || status.includes("error") || status.includes("unavailable");
    }, null, { timeout: 90000 });
  } catch (error) {
    const diagnostic = await page.evaluate(async () => {
      let manifest = null;
      let manifestError = null;
      try { manifest = await (await fetch("/api/default-avatar")).json(); }
      catch (err) { manifestError = String(err); }
      return {
        status: document.querySelector("#status")?.textContent,
        title: document.title,
        debug: window.__SLHEAD_DEBUG__ ? { meshCount: window.__SLHEAD_DEBUG__.meshCount, vertexCount: window.__SLHEAD_DEBUG__.vertexCount, sessionReady: window.__SLHEAD_DEBUG__.sessionReady } : null,
        manifest, manifestError, diagnostics: document.querySelector("#diagnostics")?.innerText,
      };
    });
    await page.screenshot({ path: "slhead-visual-smoke-failure.png", fullPage: true }).catch(() => {});
    throw new Error("Editor did not load the built-in head: " + JSON.stringify({ diagnostic, pageErrors, consoleErrors, failedRequests, failedResponses, waitError: error.message }));
  }
  const state = await page.evaluate(() => ({
    debug: {
      meshCount: window.__SLHEAD_DEBUG__?.meshCount,
      sessionReady: window.__SLHEAD_DEBUG__?.sessionReady,
      vertexCount: window.__SLHEAD_DEBUG__?.vertexCount,
      bounds: window.__SLHEAD_DEBUG__?.bounds,
      meshInfo: window.__SLHEAD_DEBUG__?.meshInfo,
      camera: window.__SLHEAD_DEBUG__?.camera,
    },
    status: document.querySelector("#status")?.textContent,
    canvas: Boolean(document.querySelector("#viewer canvas")),
    canvasSize: { width: document.querySelector("#viewer canvas")?.width, height: document.querySelector("#viewer canvas")?.height },
    controls: document.querySelectorAll('#controls input[type="range"]').length,
  }));
  if (!state.debug.sessionReady || state.debug.meshCount !== 4 || state.debug.vertexCount <= 0) throw new Error("Native head geometry did not populate the viewport: " + JSON.stringify(state));
  if (!state.canvas || state.canvasSize.width < 200 || state.canvasSize.height < 200) throw new Error("Three.js viewport did not initialize: " + JSON.stringify(state));
  if (state.controls <= 0) throw new Error("No native avatar Morph sliders were rendered");
  if (state.debug.bounds.size.some(value => !Number.isFinite(value) || value <= 0)) throw new Error("Head geometry bounds are invalid: " + JSON.stringify(state.debug.bounds));
  const baselineChecksum = await page.evaluate(() => window.__SLHEAD_DEBUG__.geometryChecksum);
  const headGroup = page.locator("#controls details").filter({ hasText: "shape_head" });
  if (await headGroup.count() !== 1) throw new Error("Expected the shape_head Morph group");
  const morphSlider = headGroup.locator('input[type="range"]').first();
  if (await morphSlider.count() !== 1) throw new Error("Expected a slider in the shape_head group");
  const defaultValue = await morphSlider.inputValue();
  const minValue = await morphSlider.getAttribute("min");
  const maxValue = await morphSlider.getAttribute("max");
  const targetValue = Math.abs(Number(maxValue) - Number(defaultValue)) > 1e-8 ? maxValue : minValue;
  await morphSlider.evaluate((input, value) => {
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, targetValue);
  try {
    await page.waitForFunction(checksum => window.__SLHEAD_DEBUG__.geometryChecksum !== checksum, baselineChecksum, { timeout: 30000 });
  } catch (error) {
    const morphDiagnostic = await page.evaluate(() => ({
      status: document.querySelector("#status")?.textContent,
      values: [...document.querySelectorAll("#controls details")].map(group => ({ group: group.querySelector("summary")?.textContent, sliders: [...group.querySelectorAll('input[type="range"]')].slice(0, 2).map(input => ({ value: input.value, min: input.min, max: input.max })) })),
      checksum: window.__SLHEAD_DEBUG__?.geometryChecksum,
    }));
    throw new Error("Morph UI did not update preview geometry: " + JSON.stringify({ morphDiagnostic, error: error.message, failedResponses }));
  }
  const morphedChecksum = await page.evaluate(() => window.__SLHEAD_DEBUG__.geometryChecksum);
  await morphSlider.evaluate((input, value) => {
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, defaultValue);
  await page.waitForFunction(checksum => Math.abs(window.__SLHEAD_DEBUG__.geometryChecksum - checksum) < 1e-8, baselineChecksum, { timeout: 30000 });
  if (pageErrors.length || consoleErrors.length || failedRequests.length || failedResponses.length) throw new Error("Browser errors: " + JSON.stringify({ pageErrors, consoleErrors, failedRequests, failedResponses }));
  await page.screenshot({ path: "slhead-visual-smoke.png", fullPage: true });
  console.log(JSON.stringify({ morphUiChangedGeometry: morphedChecksum !== baselineChecksum }, null, 2));
  console.log(JSON.stringify({ ok: true, ...state }, null, 2));
} finally {
  await browser.close();
}
