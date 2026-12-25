// Author: UnusMundusWave
// What the directions of the states mean: the study made by C++, asked once, and the sky of words that the comet and the well share.
import { color, el, n0, rgb } from "/base.js";
import { VOCABULARY, store } from "/store.js";

export const sense = { study: null, sky: null, state: "none", done: 0, total: 0, error: "", strengths: [0, 0, 0, 0], galaxy: null, starry: "none", districts: null, shares: null, sorting: false };
export const light = h => rgb(h).map(x => x / 255);
/// The five families of analogies, then the words that only serve the axes.
export const families = [color.blue, color.orange, color.aqua, color.yellow, color.magenta, color.other], hues = families.map(light), white = [0.91, 0.93, 0.95];
/// Same order as the block kinds, and what follows the mixer.
export const pushes = { gdp: { name: "GDP mixer", color: color.blue }, mqa: { name: "attention", color: color.orange }, experts: { name: "experts", color: color.aqua }, ffn: { name: "dense FFN", color: color.yellow } };
/// Those this model has, in the same order.
export const pushesOf = () => { const v = new Set(store.kinds.flatMap((k, b) => k === 3 || k === 5 ? [pushOf(b * 2)] : [pushOf(b * 2), pushOf(b * 2 + 1)])); return Object.values(pushes).filter(p => v.has(p)); };
export const pushOf = k => { const kind = store.kinds[k >> 1]; return k & 1 ? (kind < 2 ? pushes.experts : pushes.ffn) : kind === 1 || kind > 3 ? pushes.mqa : pushes.gdp; };

let bridge = null; const waiting = new Set(); export function join(b) { bridge = b; }
export async function wantSky() { if (sense.sky || !store.kinds.length) return; sense.sky = { ids: [], words: [], groups: [], points: [] }; const t = await bridge.sky(); if (t.startsWith("error")) { sense.sky = null; return; } sense.sky = JSON.parse(t); }
export async function wantStudy() { if (sense.state !== "none" || !store.kinds.length) return; sense.state = "running"; sense.error = ""; const t = await bridge.study(); if (t) { sense.state = "none"; sense.error = t; } else await take(); }
async function take() { const t = await bridge.sense(); if (!t) return; sense.study = JSON.parse(t); sense.state = "done"; for (const f of waiting) f(sense.study); }
export function whenStudied(f) { waiting.add(f); if (sense.study) f(sense.study); }
export function onStudy(e) { sense.done = e.done; sense.total = e.total; if (!e.over) { sense.state = "running"; return; } if (e.error) { sense.state = "none"; sense.error = e.error; } else take(); }
/// The words of the galaxy, read once the study is over; `block` 255: the best one for the analogies.
const watching = new Set(); export function whenStarry(f) { watching.add(f); if (sense.galaxy) f(sense.galaxy); }
export async function wantStars(block = 255) { if (sense.starry === "running" || sense.state !== "done") return; sense.starry = "running"; sense.error = ""; sense.done = sense.total = 0; const t = await bridge.stars(block); if (t) { sense.starry = "failed"; sense.error = t; } else if (!sense.galaxy) await gather(); }
async function gather() { const t = await bridge.galaxy(); if (!t) return; sense.galaxy = JSON.parse(t); sense.starry = "done"; for (const f of watching) f(sense.galaxy); }
export function onStars(e) { sense.done = e.done; sense.total = e.total; if (!e.over) sense.starry = "running"; else if (e.error) { sense.starry = "failed"; sense.error = e.error; } else gather(); }
/// The kinds of text: read once, the first time the view is open.
export async function wantDomains() { if (sense.sorting || sense.shares || !store.kinds.length) return; sense.sorting = true; const t = await bridge.domains(); if (t) { setTimeout(() => { sense.sorting = false; }, 2000); return; } await sorted(); }
async function sorted() { const t = await bridge.districts(); if (!t) return; sense.districts = JSON.parse(t); sense.shares = await bridge.shares(); }
export function onDomains(e) { if (!e.over) return; if (e.error) sense.sorting = false; else sorted(); }
export const shot = (kind, i) => bridge.shot(kind, i);
/// Panel shown over a view until the study is there, and the galaxy too when `stars` is true.
export function gate(what, stars = false) {
    const bar = el("progress", { max: 1, value: 0 }), text = el("p", {}), go = el("button", { type: "button", class: "primary", onclick: () => sense.state === "done" ? wantStars() : wantStudy() }, "Run the study"), box = el("div", { class: "gate" }, el("h2", {}, "Study of meaning"), el("p", {}, what), text, bar, go);
    return { box, draw() { if (!store.meaning) { box.hidden = true; return false; } const read = sense.state === "done", on = !read || (stars && sense.starry !== "done"); box.hidden = !on; if (!on) return false; if (stars && read && sense.starry === "none") wantStars(); const run = read ? sense.starry === "running" : sense.state === "running"; bar.hidden = !run; go.hidden = run; go.disabled = !store.kinds.length; bar.value = sense.total ? sense.done / sense.total : 0; text.textContent = run ? `${read ? "The engine reads the words of the galaxy" : "The engine reads the texts of the study, one by one"}: ${n0(sense.done)} out of ${n0(sense.total)}.` : sense.error ? `The study did not finish. ${sense.error}` : "The engine will read about 240 words and short sentences. The current conversation is then read again."; return true; } };
}
/// Place of words in the common basis; undefined until it comes.
const places = new Map(), asked = new Set(); let busy = false;
export function place(id) { const p = places.get(id); if (p || id >= VOCABULARY) return p; asked.add(id); if (!busy && sense.sky?.ids.length) { busy = true; queueMicrotask(async () => { try { while (asked.size) { const ids = [...asked].slice(0, 512); for (const i of ids) asked.delete(i); const v = await bridge.places(Uint32Array.from(ids)); ids.forEach((i, k) => places.set(i, [v[k * 3], v[k * 3 + 1], v[k * 3 + 2]])); } } catch { /* asked again later */ } busy = false; }); } return undefined; }
export async function steer(k) { const r = await bridge.steer(Float32Array.from(k)); if (!r) { sense.strengths = k; store.steering = k.some(x => x !== 0); } return r; }

/// Label in the overlay of a scene, on a dark plate so that it stays readable over the light.
export function label(g, text, x, y, { tone = color.text, size = 13, weight = 600, align = "left", plate = true, mark = null } = {}) {
    g.font = `${weight} ${size}px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif`; const w = g.measureText(text).width, l = align === "center" ? x - w / 2 : align === "right" ? x - w : x; if (plate) { g.fillStyle = "#0c1119cc"; g.beginPath(); g.roundRect(l - 6, y - size * 0.8 - 3, w + 12, size + 9, 5); g.fill(); } if (mark) { g.fillStyle = mark; g.beginPath(); g.roundRect(l - 2, y + size * 0.2 + 5, w + 4, 2.5, 1.2); g.fill(); } g.fillStyle = tone; g.textAlign = "left"; g.fillText(text, l, y + size * 0.22); return [l - 6, y - size * 0.8 - 3, w + 12, size + 9];
}
/// Keeps labels from covering one another: returns false when the box meets one already placed.
export function free(boxes, x, y, w, h) { for (const b of boxes) if (x < b[0] + b[2] && x + w > b[0] && y < b[1] + b[3] && y + h > b[1]) return false; boxes.push([x, y, w, h]); return true; }
/// Point at `t` (0 to 1) of a smooth curve through `n` points of a flat array, starting at `from`.
export function along(v, from, n, t) {
    const x = Math.max(0, Math.min(n - 1, t * (n - 1))), i = Math.min(n - 2, Math.floor(x)), f = x - i, at = k => from + Math.max(0, Math.min(n - 1, k)) * 3, o = [0, 0, 0];
    for (let a = 0; a < 3; ++a) { const p = v[at(i - 1) + a], q = v[at(i) + a], r = v[at(i + 1) + a], s = v[at(i + 2) + a]; o[a] = q + 0.5 * f * (r - p + f * (2 * p - 5 * q + 4 * r - s + f * (3 * (q - r) + s - p))); } return o;
}
