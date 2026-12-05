// Optional maintainer proof with an already available Chromium and Node.
// Run with network isolated; no project/runtime dependencies or browser install.
// unshare -Urn -- node tools/tests/check_reviewer_first_look_fa_browser.mjs \
//   /path/to/existing/chromium docs/reviewer-first-look.fa.html
// The disposable browser disables its sandbox only for the owned fabricated static page.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, basename, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [browser, file] = process.argv.slice(2);
assert(browser && file && basename(file) === "reviewer-first-look.fa.html");
const profile = await mkdtemp(join(tmpdir(), "sentinel-fa-browser-"));
const child = spawn(browser, [
  "--headless", "--no-sandbox", "--disable-background-networking",
  "--disable-dev-shm-usage", "--no-first-run", "--remote-debugging-pipe",
  "--user-data-dir=" + profile, "about:blank"
], {stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"]});
const closed = new Promise(resolve => child.once("close", resolve));
const pending = new Map();
const requests = [];
let buffer = "", id = 0, sessionId;
const watchdog = setTimeout(() => { child.kill(); process.exitCode = 1; }, 30000);
child.stdio[4].setEncoding("utf8");
child.stdio[4].on("data", chunk => {
  buffer += chunk;
  let index;
  while ((index = buffer.indexOf("\0")) >= 0) {
    const message = JSON.parse(buffer.slice(0, index));
    buffer = buffer.slice(index + 1);
    if (message.id && pending.has(message.id)) {
      const {resolve, reject} = pending.get(message.id);
      pending.delete(message.id);
      message.error ? reject(new Error("browser command failed: " + message.error.message)) : resolve(message.result);
    } else if (message.method === "Network.requestWillBeSent") requests.push(message.params.request.url);
  }
});
child.on("exit", () => { for (const p of pending.values()) p.reject(new Error("browser exited")); });
child.on("error", () => { for (const p of pending.values()) p.reject(new Error("browser unavailable")); });
function send(method, params = {}, session = sessionId) {
  const key = ++id;
  return new Promise((resolve, reject) => {
    pending.set(key, {resolve, reject});
    child.stdio[3].write(JSON.stringify({id:key, method, params, ...(session ? {sessionId:session} : {})}) + "\0");
  });
}
async function evaluate(expression) {
  const result = await send("Runtime.evaluate", {expression, returnByValue:true});
  assert(!result.exceptionDetails, "evaluation failed");
  return result.result.value;
}
async function key(key, code, virtualKeyCode) {
  for (const type of ["rawKeyDown", "keyUp"]) {
    await send("Input.dispatchKeyEvent", {type, key, code, windowsVirtualKeyCode:virtualKeyCode, nativeVirtualKeyCode:virtualKeyCode});
  }
}
const tab = () => key("Tab", "Tab", 9);
const enter = () => key("Enter", "Enter", 13);
const space = () => key(" ", "Space", 32);
try {
  const {targetId} = await send("Target.createTarget", {url:"about:blank"});
  ({sessionId} = await send("Target.attachToTarget", {targetId, flatten:true}));
  await send("Page.enable");
  await send("Network.enable");
  await send("Emulation.setScriptExecutionDisabled", {value:true});
  await send("Emulation.setDeviceMetricsOverride", {width:320,height:700,deviceScaleFactor:1,mobile:false});
  const url = pathToFileURL(resolve(file)).href;
  await send("Page.navigate", {url});
  for (let i=0; i<60; i++) {
    if (await evaluate("document.documentElement.lang") === "fa") break;
    await new Promise(r => setTimeout(r,100));
  }
  assert.equal(await evaluate("document.documentElement.lang"), "fa");
  for (const width of [320,375,768]) {
    await send("Emulation.setDeviceMetricsOverride", {width,height:700,deviceScaleFactor:1,mobile:false});
    assert.equal(await evaluate(`(() => {
      const root=document.documentElement;
      return getComputedStyle(root).direction==="rtl" && root.scrollWidth<=root.clientWidth
        && [...document.querySelectorAll(".example,bdi")].every(e =>
          getComputedStyle(e).direction==="ltr" && e.getBoundingClientRect().left>=0 &&
          e.getBoundingClientRect().right<=root.clientWidth)
        && [...document.querySelectorAll("table")].every(t => t.scrollWidth<=t.clientWidth);
    })()`), true, "RTL/overflow at " + width);
  }
  await send("Emulation.setDeviceMetricsOverride", {width:320,height:700,deviceScaleFactor:1,mobile:false});
  // No pointer interaction: skip link, then the native disclosures and links.
  await tab();
  assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#journey");
  assert.equal(await evaluate("document.activeElement.matches(':focus-visible')"), true);
  await enter();
  assert.equal(await evaluate("document.activeElement.id"), "journey");
  for (const next of ["#unavailable","#not-comparable","#takeaway"]) {
    await tab();
    assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
    assert.equal(await evaluate("document.activeElement.matches(':focus-visible')"), true);
    await space();
    assert.equal(await evaluate("document.activeElement.parentElement.open"), true);
    await tab();
    assert.equal(await evaluate("document.activeElement.getAttribute('href')"), next);
    await enter();
    assert.equal(await evaluate("location.hash"), next);
    assert.equal(await evaluate("document.activeElement.id"), next.slice(1));
  }
  await tab();
  assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
  await space();
  assert.equal(await evaluate("document.activeElement.parentElement.open"), true);
  await tab(); await enter();
  assert.equal(await evaluate("document.activeElement.id"), "top");
  assert.equal(await evaluate("document.querySelectorAll('details[open]').length"), 4);
  assert(requests.every(request => request === url), "unexpected subresource request");
  console.log("PASS: file URL, 320/375/768 px RTL and isolated English, keyboard journey, no subresource requests.");
} finally {
  clearTimeout(watchdog);
  child.kill();
  await closed;
  await rm(profile, {recursive:true, force:true});
}
