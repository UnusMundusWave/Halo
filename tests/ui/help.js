// Author: UnusMundusWave
// What both sets of page tests use. Every wait is on a state of the page, never on a time.
globalThis.until = async (what, test, ms = 15000) => { const end = performance.now() + ms; while (!test()) { if (performance.now() > end) throw new Error(`nothing after ${ms} ms: ${what}`); await new Promise(r => setTimeout(r, 25)); } };
globalThis.id = n => document.getElementById(n);
globalThis.lit = c => { const g = c.getContext("2d"), d = g.getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return n; };
globalThis.ask = async text => { await until("engine ready", () => !id("send").disabled && !id("send").hidden); const before = document.querySelectorAll(".message.assistant").length; id("prompt").value = text; id("composer").requestSubmit(); await until("start of the answer", () => document.querySelectorAll(".message.assistant").length > before && document.querySelector(".message.assistant:last-child i")); };
globalThis.opened = async () => { jasmine.DEFAULT_TIMEOUT_INTERVAL = 40000; await until("module loaded", () => globalThis.haloView); await until("state received", () => haloView.store.kinds.length === 40); };
