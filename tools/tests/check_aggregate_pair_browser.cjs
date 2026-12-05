// Optional proof with existing Chromium/Chrome and Node >=22 (built-in WebSocket).
// Run against the owned fabricated pair only. CDP traffic stays on loopback.
const assert = require("node:assert/strict");
const { spawn, spawnSync } = require("node:child_process");
const { mkdtemp, readFile, writeFile, rm } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { join, resolve } = require("node:path");
const { pathToFileURL } = require("node:url");
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const [browser, file, mode, explanation, mismatch] = process.argv.slice(2);
  assert(mode === undefined || mode === "--exercise" || mode === "--candidate" || mode === "--handoff" || mode === "--triage");
  const exercise = mode === "--exercise";
  const candidate = mode === "--candidate";
  const handoff = mode === "--handoff";
  const title = handoff ? "Sentinel | Review-only candidate" : candidate ? "Sentinel | Candidate offline review" : exercise ? "Sentinel | Independent offline review" : "Restricted aggregate count comparison";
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
      if (await evaluate("document.title") === title && await evaluate("document.readyState") === "complete") break;
      await sleep(100);
    }
    assert.equal(await evaluate("document.title"), title);
    assert.equal(await evaluate("document.readyState"), "complete");
    if (handoff) {
      assert(explanation && mismatch);
      const reviewSession = sessionId;
      const reviewKey = await evaluate("document.querySelector('#handoff-code').textContent");
      assert.match(reviewKey, /^[0-9A-F]{8}(?:-[0-9A-F]{8}){3}$/);
      assert.equal(await evaluate("document.querySelectorAll('details').length"), 0);
      assert.equal(await evaluate("document.querySelectorAll('tbody tr').length"), 5);
      assert.deepEqual(await evaluate("[...document.querySelector('tbody tr').children].map(e=>e.textContent)"),
        ["Changed recorded state", "2", "Not established", "Not established"]);
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#observe");
      await key("Enter", "Enter", 13);
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.id"), "note-a");
      assert(await evaluate("document.activeElement.matches(':focus-visible')"));
      const template = "Sentinel fabricated reviewer note v1\nHandoff code: " + reviewKey + "\nPre-reveal judgment:\n";
      assert.equal(await evaluate("document.activeElement.value"), template);
      for (const type of ["rawKeyDown", "keyUp"])
        await send("Input.dispatchKeyEvent", { type, key: "End", code: "End", windowsVirtualKeyCode: 35, modifiers: 2 });
      assert(await evaluate("document.activeElement.selectionStart===document.activeElement.value.length && document.activeElement.selectionEnd===document.activeElement.value.length"));
      const judgment = "Zero presence counts, one withheld; no difference.";
      const note = template + judgment;
      await send("Input.insertText", { text: judgment });
      for (const type of ["rawKeyDown", "keyUp"])
        await send("Input.dispatchKeyEvent", { type, key: "a", code: "KeyA", windowsVirtualKeyCode: 65, modifiers: 2 });
      assert(await evaluate("document.activeElement.selectionStart===0 && document.activeElement.selectionEnd===document.activeElement.value.length"));
      const selectedNote = await evaluate("document.activeElement.value.slice(document.activeElement.selectionStart, document.activeElement.selectionEnd)");
      assert.equal(selectedNote, note);
      // Simulate the documented clipboard-to-local-editor Save As with the
      // exact keyboard-selected text; never touch the system clipboard.
      const noteFile = join(profile, "fabricated reviewer note.txt");
      await writeFile(noteFile, selectedNote, { encoding: "utf8", flag: "wx" });
      const wrongKey = "DB4C5D62-130CA47D-6581C3CC-807EDE39";
      for (const [key, expected] of [[reviewKey, 0], [wrongKey, 1]]) {
        const checked = spawnSync("python", ["-I", "-S", "-B", join(__dirname, "..", "reviewer_note.py"),
          "--check", noteFile, "--handoff-code", key], { encoding: "utf8", timeout: 15000 });
        assert.equal(checked.status, expected, checked.stderr);
        assert(!((checked.stdout || "") + (checked.stderr || "")).includes(judgment));
        if (expected) assert.equal(checked.stdout, "");
      }
      assert.equal(await readFile(noteFile, "utf8"), note);
      async function reflow() {
        for (const width of [320, 375, 768]) {
          await send("Emulation.setDeviceMetricsOverride", { width, height: 720, deviceScaleFactor: 1, mobile: false });
          assert(await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth && [...document.querySelectorAll('table,textarea')].every(e=>e.scrollWidth<=e.clientWidth)"));
        }
      }
      await reflow();
      const allowed = [url];
      // Open the separately supplied files only after the note was entered.
      for (const [path, matches] of [[mismatch, false], [explanation, true]]) {
        const { targetId: answerTarget } = await send("Target.createTarget", { url: "about:blank" }, null);
        ({ sessionId } = await send("Target.attachToTarget", { targetId: answerTarget, flatten: true }, null));
        await send("Page.enable");
        await send("Network.enable");
        await send("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
        await send("Emulation.setScriptExecutionDisabled", { value: true });
        const answerUrl = pathToFileURL(resolve(path)).href;
        allowed.push(answerUrl);
        await send("Page.navigate", { url: answerUrl });
        for (let i = 0; i < 60; i++) {
          if (await evaluate("document.title") === "Sentinel | Separate candidate explanation" &&
              await evaluate("document.readyState") === "complete") break;
          await sleep(100);
        }
        assert.equal(await evaluate("document.title"), "Sentinel | Separate candidate explanation");
        assert.equal(await evaluate("document.readyState"), "complete");
        await reflow();
        await key("Tab", "Tab", 9);
        assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#observe");
        await key("Enter", "Enter", 13);
        assert.equal(await evaluate("document.activeElement.id"), "observe");
        const answerKey = await evaluate("document.querySelector('#handoff-code').textContent");
        assert.equal(answerKey === reviewKey, matches);
        if (!matches) assert.equal(answerKey, wrongKey);
        assert.equal(await evaluate("document.querySelector('details').open"), false);
        assert(await evaluate("document.body.textContent.includes('do not use the explanation')"));
        if (matches) {
          await key("Tab", "Tab", 9);
          assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
          await key(" ", "Space", 32);
          assert.equal(await evaluate("document.querySelector('details').open"), true);
          assert(await evaluate("document.querySelector('details').innerText.includes('Draft claim: NOT_COMPARABLE')"));
        }
        // Wrong pair: leave disclosure closed and close the local tab.
        await send("Target.closeTarget", { targetId: answerTarget }, null);
      }
      sessionId = reviewSession;
      await send("Target.activateTarget", { targetId }, null);
      assert.equal(await evaluate("document.querySelector('textarea').value"), note);
      assert.equal(await readFile(noteFile, "utf8"), note);
      assert(requests.every(request => allowed.includes(request)), "unexpected network or subresource request");
      console.log("PASS: keyboard-selected pre-reveal note saved locally in test, matching/mismatched note checks before answer, mismatched code refused without reveal, matching code keyboard reveal, retained note, 320/375/768 px reflow, no page network/subresource requests.");
      await send("Browser.close", {}, null).catch(() => {});
      return;
    }
    if (exercise || candidate) {
      assert.equal(await evaluate("document.querySelectorAll('tbody tr').length"), candidate ? 5 : 15);
      if (candidate) {
        assert.deepEqual(await evaluate("[...document.querySelector('tbody tr').children].map(e=>e.textContent)"),
          ["Changed recorded state", "2", "Not established", "Not established"]);
        assert.equal(await evaluate("document.querySelectorAll('details').length"), 1);
        assert.equal(await evaluate("document.querySelectorAll('textarea').length"), 1);
      }
      assert.equal(await evaluate("document.querySelectorAll('details[open]').length"), 0);
      for (const width of [320, 375, 768]) {
        await send("Emulation.setDeviceMetricsOverride", { width, height: 720, deviceScaleFactor: 1, mobile: false });
        assert(await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth && [...document.querySelectorAll('table,textarea')].every(e=>e.scrollWidth<=e.clientWidth)"));
      }
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#observe");
      await key("Enter", "Enter", 13);
      assert.equal(await evaluate("document.activeElement.id"), "observe");
      const notes = candidate ? ["Zero presence counts, one withheld; no difference."] : ["+2 count difference, not item transitions.", "No established counts or differences.", "Zero presence counts, one withheld; no difference."];
      for (const [index, id] of (candidate ? ["note-a"] : ["note-a", "note-b", "note-c"]).entries()) {
        await key("Tab", "Tab", 9);
        assert.equal(await evaluate("document.activeElement.id"), id);
        assert(await evaluate("document.activeElement.matches(':focus-visible')"));
        await send("Input.insertText", { text: notes[index] });
        assert.equal(await evaluate("document.activeElement.value"), notes[index]);
        assert.equal(await evaluate("document.querySelectorAll('details[open]').length"), 0);
      }
      // Keyboard selection for manual copy, without touching the system clipboard.
      for (const type of ["rawKeyDown", "keyUp"])
        await send("Input.dispatchKeyEvent", { type, key: "a", code: "KeyA", windowsVirtualKeyCode: 65, modifiers: 2 });
      assert(await evaluate("document.activeElement.selectionStart===0 && document.activeElement.selectionEnd===document.activeElement.value.length"));
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#explain");
      await key("Enter", "Enter", 13);
      assert.equal(await evaluate("document.activeElement.id"), "explain");
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
      await key(" ", "Space", 32);
      assert.equal(await evaluate("document.querySelectorAll('details[open]').length"), 1);
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#note-a");
      if (candidate) {
        await key("Enter", "Enter", 13);
        assert.equal(await evaluate("document.activeElement.id"), "note-a");
        assert.deepEqual(await evaluate("[...document.querySelectorAll('textarea')].map(e=>e.value)"), notes);
        assert(requests.every(request => request === url), "unexpected network or subresource request");
        console.log("PASS: candidate note before reveal, keyboard return and retained note, 320/375/768 px reflow, no page network/subresource requests.");
        await send("Browser.close", {}, null).catch(() => {});
        return;
      }
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.tagName"), "SUMMARY");
      await key(" ", "Space", 32);
      assert.equal(await evaluate("document.querySelectorAll('details[open]').length"), 2);
      await key("Tab", "Tab", 9);
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#note-c");
      await key("Enter", "Enter", 13);
      assert.equal(await evaluate("document.activeElement.id"), "note-c");
      assert.deepEqual(await evaluate("[...document.querySelectorAll('textarea')].map(e=>e.value)"), notes);
      assert(requests.every(request => request === url), "unexpected network or subresource request");
      console.log("PASS: three notes before reveal, keyboard selection, retained notes, 320/375/768 px reflow, no page network/subresource requests.");
      await send("Browser.close", {}, null).catch(() => {});
      return;
    }
    if (mode === "--triage") {
      for (const width of [320, 375, 768]) {
        await send("Emulation.setDeviceMetricsOverride", { width, height: 720, deviceScaleFactor: 1, mobile: false });
        assert(await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth && [...document.querySelectorAll('table')].every(e=>e.scrollWidth<=e.clientWidth)"));
      }
      await key("Tab", "Tab", 9);
      assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#counts");
      await key("Enter", "Enter", 13);
      for (const [index, category, count] of [[1, "changed", 5], [2, "missing", 2], [3, "not-comparable", 1]]) {
        assert.equal(await evaluate("document.activeElement.id"), "counts");
        for (let i = 0; i < index; i++) await key("Tab", "Tab", 9);
        assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#triage-" + category);
        assert(await evaluate("document.activeElement.matches(':focus-visible')"));
        await key("Enter", "Enter", 13);
        assert.equal(await evaluate("document.activeElement.id"), "triage-" + category);
        assert.equal(await evaluate("document.activeElement.parentElement.querySelectorAll('tbody tr').length"), count);
        await key("Tab", "Tab", 9);
        assert.equal(await evaluate("document.activeElement.getAttribute('href')"), "#counts");
        await key("Enter", "Enter", 13);
      }
      assert(requests.every(request => request === url), "unexpected network or subresource request");
      console.log("PASS: all three triage links and returns, 320/375/768 px reflow, no page network/subresource requests.");
      await send("Browser.close", {}, null).catch(() => {});
      return;
    }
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
