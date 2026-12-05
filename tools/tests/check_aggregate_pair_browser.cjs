// Optional proof with existing Chromium/Chrome and Node >=22 (built-in WebSocket).
// Run against the owned fabricated pair only. CDP traffic stays on loopback.
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { mkdtemp, readFile, rm } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { join, resolve } = require("node:path");
const { pathToFileURL } = require("node:url");
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const [browser, file] = process.argv.slice(2);
  assert(browser && file);
  const profile = await mkdtemp(join(tmpdir(), "sentinel-pair-browser-"));
  const child = spawn(browser, ["--headless", "--disable-background-networking",
    "--disable-sync", "--disable-component-update", "--no-first-run", "--no-default-browser-check",
    "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0", "--user-data-dir=" + profile,
    "about:blank"], { stdio: "ignore" });
  const closed = new Promise(r => child.once("close", r));
  let socket, sessionId, id = 0;
  const pending = new Map(), requests = [];
  const watchdog = setTimeout(() => { child.kill(); process.exitCode = 1; }, 30000);
  function send(method, params = {}, session = sessionId) {
    const key = ++id;
    return new Promise((resolve, reject) => {
      pending.set(key, { resolve, reject });
      socket.send(JSON.stringify({ id: key, method, params, ...(session ? { sessionId: session } : {}) }));
    });
  }
  async function evaluate(expression) {
    const result = await send("Runtime.evaluate", { expression, returnByValue: true });
    assert(!result.exceptionDetails);
    return result.result.value;
  }
  async function key(key, code, virtualKeyCode) {
    for (const type of ["rawKeyDown", "keyUp"])
      await send("Input.dispatchKeyEvent", { type, key, code, windowsVirtualKeyCode: virtualKeyCode,
        nativeVirtualKeyCode: virtualKeyCode });
  }
  try {
    let lines;
    for (let i = 0; i < 100; i++) {
      try { lines = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).trim().split(/\r?\n/); break; }
      catch { await sleep(100); }
    }
    assert(lines && /^\d+$/.test(lines[0]) && /^\/devtools\/browser\/[a-f0-9-]+$/.test(lines[1]));
    socket = new WebSocket("ws://127.0.0.1:" + lines[0] + lines[1]);
    socket.addEventListener("message", event => {
      const message = JSON.parse(event.data);
      if (message.id && pending.has(message.id)) {
        const { resolve, reject } = pending.get(message.id);
        pending.delete(message.id);
        message.error ? reject(new Error("browser command failed")) : resolve(message.result);
      } else if (message.method === "Network.requestWillBeSent") requests.push(message.params.request.url);
    });
    socket.addEventListener("close", () => { for (const p of pending.values()) p.reject(new Error("browser closed")); });
    await new Promise((resolve, reject) => {
      socket.addEventListener("open", resolve, { once: true });
      socket.addEventListener("error", reject, { once: true });
    });
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    ({ sessionId } = await send("Target.attachToTarget", { targetId, flatten: true }));
    await send("Page.enable");
    await send("Network.enable");
    await send("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
    await send("Emulation.setScriptExecutionDisabled", { value: true });
    await send("Emulation.setDeviceMetricsOverride", { width: 320, height: 720, deviceScaleFactor: 1, mobile: false });
    const url = pathToFileURL(resolve(file)).href;
    await send("Page.navigate", { url });
    for (let i = 0; i < 60; i++) {
      if (await evaluate("document.title") === "Restricted aggregate count comparison") break;
      await sleep(100);
    }
    assert.equal(await evaluate("document.title"), "Restricted aggregate count comparison");
    assert.equal(await evaluate("document.querySelectorAll('tbody tr').length"), 5);
    assert.deepEqual(await evaluate("[...document.querySelector('tbody tr').children].map(e=>e.textContent)"),
      ["Changed recorded state", "0", "2", "+2"]);
    for (const width of [320, 375, 768]) {
      await send("Emulation.setDeviceMetricsOverride", { width, height: 720, deviceScaleFactor: 1, mobile: false });
      assert(await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth && document.querySelector('table').scrollWidth<=document.querySelector('table').clientWidth"));
    }
    await send("Emulation.setDeviceMetricsOverride", { width: 320, height: 720, deviceScaleFactor: 1, mobile: false });
    await key("Tab", "Tab", 9);
    assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#counts");
    assert(await evaluate("document.activeElement.matches(':focus-visible')"));
    await key("Enter", "Enter", 13);
    assert.equal(await evaluate("document.activeElement.id"), "counts");
    await key("Tab", "Tab", 9);
    assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
    assert(await evaluate("document.activeElement.matches(':focus-visible')"));
    await key(" ", "Space", 32);
    assert(await evaluate("document.querySelector('details').open"));
    await key("Tab", "Tab", 9);
    await key("Enter", "Enter", 13);
    assert.equal(await evaluate("document.activeElement.id"), "top");
    assert(requests.every(request => request === url), "unexpected network or subresource request");
    console.log("PASS: 320/375/768 px reflow, keyboard-only journey, no page network/subresource requests.");
    await send("Browser.close", {}, null).catch(() => {});
  } finally {
    clearTimeout(watchdog);
    socket?.close();
    child.kill();
    await closed;
    await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
