// Author: UnusMundusWave
// View "Strands". Every word written is a strand: its lead over its best rival after each write of the model, from the first block to the last.
import { calm, color, el, fit, hover, kinds, n0, n1, shown, ticks } from "/base.js";
import { Camera, Scene, start } from "/gl.js";
import { CAP, LENS, indexOf, known, learned, measured, store, word } from "/store.js";
import { free, label, light, pushOf, white } from "/sense.js";
import { after, before, clamp, keep, mix, spot } from "/ink.js";

const SHOWN = 40, LONG = 4.3, HIGH = 1.3, DEEP = 3.4, luck = "#a3adbd", TICKS = [0, 1, 3, 10, 30, 100];
/// Lead of a word over the best of the nine others after each write; `lead`: the write from which it stays ahead, -1 when it is not ahead at the end.
export function strandOf(p, id) {
    const k = p.goals.indexOf(id), n = p.blocks * 2; if (k < 0) return null; const y = new Float32Array(n), rival = new Int32Array(n); let lead = -1;
    for (let h = 0; h < n; ++h) { let top = -Infinity; for (let q = 0; q < LENS; ++q) if (q !== k && p.pulls[q * n + h] > top) { top = p.pulls[q * n + h]; rival[h] = p.goals[q]; } y[h] = p.pulls[k * n + h] - top; }
    for (let h = n - 1; h >= 0 && y[h] > 0; --h) lead = h; return { id, y, rival, lead, n };
}
export function create(root) {
    const main = el("div", { class: "plot" }), canvas = el("canvas"), over = el("canvas", { class: "over" }), empty = el("div", { class: "empty" }, "Send a message: every word written becomes a strand, and crosses the line where it takes the lead."), title = el("h2"), about = el("p", { class: "note" }), depth = el("canvas", { class: "small" }), said = el("p", { class: "note" }), side = el("aside", { class: "side" });
    side.append(el("div", {}, title, about), el("h2", {}, "Where the words take the lead"), depth, said, el("h2", {}, "How to read this view"), el("p", { class: "note" }, "A strand is a word of the answer. From left to right, the blocks of the model; the height is its score less that of its best rival, read as if the model stopped there. Above the line, it is ahead of the nine other words that were still likely at the end. The colour tells where it gets ahead for good: blue early, orange late. A grey strand never does: the model preferred another word, and the draw took this one. The scale is tightened far from the line."));
    main.append(canvas, over, empty); root.append(main, side); root.classList.add("with-side"); const camera = new Camera(-0.36, 0.27, 6.9); camera.attach(main); const gl = start(canvas), scene = gl && new Scene(gl); let rows = [], top = 10, token = -1, spots = [], tag = "", end = null; const placed = new Map();
    const strand = keep(i => { const p = store.paths.get(i), j = after(i); if (!p || j < 0) return null; const s = strandOf(p, store.id[j % CAP]); return s && { ...s, i, j }; });
    const tone = s => s.lead < 0 ? luck : mix(color.blue, color.orange, (s.lead / (s.n - 1) - 0.35) / 0.65), where = h => `block ${h >> 1}, ${pushOf(h).name}`;
    /// The strand of the token shown: the last one whose word is known.
    function followed() { let i = measured(store.paths); for (let k = 0; k < 12 && i >= 0 && known(i); ++k, --i) if (store.paths.has(i) && strand(i)) return i; return -1; }
    function gather(i) { const r = [], run = store.run[i % CAP]; for (let k = i; k >= 0 && k > i - 400 && known(k) && store.run[k % CAP] === run && r.length < SHOWN; --k) if (store.paths.has(k)) { const s = strand(k); if (s) r.push(s); } return r; }
    const X = (h, n) => (h / (n - 1) - 0.56) * LONG, Y = v => HIGH * Math.asinh(v) / Math.asinh(top), Z = k => DEEP * (0.42 - k / SHOWN);
    function draw(dt, now) {
        const i = followed(); if (i !== token) { token = i; tag = ""; } empty.hidden = i >= 0 || !gl; if (!gl) return; camera.drift(dt, now, false); scene.begin(r => camera.matrix(r), camera.home[2]); const { g, w } = fit(over); spots = []; end = null; if (i < 0) { rows = []; scene.end(); panel(); return; }
        rows = gather(i); const near = calm ? 1 : 1 - Math.exp(-dt / 140), n = rows[0].n; let goal = 4; for (const s of rows) for (const v of s.y) goal = Math.max(goal, Math.abs(v)); top += (goal - top) * near;
        const floor = light("#1c3350"), line = light("#48628a"), back = Z(SHOWN), front = Z(-1); for (const b of ticks(store.blocks)) scene.beam([X(b * 2 + 1, n), 0, back], [X(b * 2 + 1, n), 0, front], 1.2, floor, 0.35, 0.8); for (let k = 0; k <= 8; ++k) { const z = back + (front - back) * k / 8; scene.beam([X(0, n), 0, z], [X(n - 1, n), 0, z], k === 8 ? 2.4 : 1.2, k === 8 ? line : floor, k === 8 ? 0.9 : 0.6); }
        for (let b = 0; b < store.blocks; ++b) scene.beam([X(b * 2, n), 0, front + 0.05], [X(b * 2 + 1, n), 0, front + 0.05], 5, light(kinds[store.kinds[b]]?.color ?? color.other), 0.55);
        const ends = [], alive = new Set(); rows.forEach((s, k) => {
            alive.add(s.i); const z = placed.get(s.i) ?? -1, at = z + (k - z) * near; placed.set(s.i, at); const main_ = k === 0, far = 1 - 0.8 * Math.max(0, at) / SHOWN, c = light(tone(s)), wide = main_ ? 5.5 : 2.6; let last = null; const step = main_ || n < 40 ? 1 : 2;
            for (let h = 0; h < n; h = h === n - 1 ? n : Math.min(n - 1, h + step)) { const p = [X(h, n), Y(s.y[h]), Z(at)], lit = s.y[h] > 0 ? 1 : 0.34; if (last) scene.beam(last, p, wide, main_ ? c.map(x => 0.55 * x + 0.45) : c, far * lit * (main_ ? 1.1 : 0.62)); last = p; }
            if (s.lead >= 0) scene.dot([X(s.lead, n), Y(s.y[s.lead]), Z(at)], main_ ? 30 : 13, main_ ? white : c, far); scene.dot(last, main_ ? 34 : 12, main_ ? white : c, far); ends.push([last, s, main_ ? 100 : 40 - k, far]); if (main_) end = last;
        }); for (const k of placed.keys()) if (!alive.has(k)) placed.delete(k); scene.end();
        const boxes = []; for (const [p, s, rank] of ends) { const [x, y, q] = scene.on(p); if (q <= 0) continue; const size = rank === 100 ? 20 : 12.5, text = shown(word(s.id)).trim() || "␣"; g.font = `600 ${size}px "Segoe UI"`; const wide = g.measureText(text).width + 14, put = Math.min(w - wide - 6, x + 12); if (free(boxes, put, y - size, wide, size + 9)) label(g, text, put + 6, y, { size, tone: rank === 100 ? "#fff" : mix(color.text, tone(s), 0.6) }); spots.push([x, y, s]); }
        const s = rows[0]; if (s.lead >= 0) { const [x, y, q] = scene.on([X(s.lead, n), Y(s.y[s.lead]), Z(placed.get(s.i))]); if (q > 0 && free(boxes, x - 90, y - 44, 180, 24)) label(g, `ahead for good: ${where(s.lead)}`, x, y - 28, { align: "center", size: 14, tone: "#fff", weight: 500 }); }
        for (const v of TICKS.filter(v => v <= top)) for (const e of v ? [1, -1] : [1]) { const [x, y, q] = scene.on([X(0, n), Y(e * v), front]); if (q > 0 && free(boxes, x - 60, y - 10, 52, 19)) label(g, v ? `${e > 0 ? "+" : "−"}${v}` : "level", x - 12, y, { align: "right", size: 12, tone: v ? color.soft : color.text, weight: 500, plate: false }); }
        label(g, "Block 0", ...scene.on([X(0, n), 0, front + 0.3]).slice(0, 2), { size: 13, tone: color.soft, align: "center", weight: 500 }); label(g, `Block ${store.blocks - 1}`, ...scene.on([X(n - 1, n), 0, front + 0.3]).slice(0, 2), { size: 13, tone: color.soft, align: "center", weight: 500 }); panel();
    }
    function panel() {
        const key = `${token}:${learned()}:${store.paths.size >> 2}`; if (key === tag) return; tag = key; if (!rows.length) { title.textContent = "No word yet"; about.textContent = said.textContent = ""; fit(depth); return; } const s = rows[0], n = s.n, name = `“${shown(word(s.id)).trim() || "␣"}”`; title.textContent = name;
        about.textContent = s.lead === 0 ? "This word was ahead from the first write." : s.lead > 0 ? `It takes the lead for good at ${where(s.lead)}. Just before, “${shown(word(s.rival[s.lead - 1])).trim()}” was ahead. At the end, it leads by ${n1(s.y[n - 1])}.` : `It was not the model's first choice: “${shown(word(s.rival[n - 1])).trim()}” was ahead by ${n1(-s.y[n - 1])}. The draw took it.`;
        const run = store.run[token % CAP], bins = new Uint32Array(store.blocks); let count = 0, late = 0, drawn = 0, out = 0; for (const i of store.paths.keys()) { if (!known(i) || store.run[i % CAP] !== run || after(i) < 0) continue; const x = strand(i); if (!x) { ++out; continue; } ++count; if (x.lead < 0) { ++drawn; continue; } ++bins[x.lead >> 1]; late += x.lead >= 0.75 * n; }
        const { g, w, h } = fit(depth), most = Math.max(...bins, 1), cw = w / store.blocks; bins.forEach((v, b) => { g.fillStyle = mix(color.blue, color.orange, (b / (store.blocks - 1) - 0.35) / 0.65); const high = v / most * (h - 16); g.fillRect(b * cw, h - 14 - high, cw - 1, high); }); g.fillStyle = color.soft; g.font = `11px "Segoe UI"`; g.textAlign = "left"; g.fillText("0", 0, h - 2); g.textAlign = "right"; g.fillText(`${store.blocks - 1}`, w, h - 2); g.textAlign = "left";
        said.textContent = `Over ${n0(count)} words of this text: ${n0(late)} take the lead in the last quarter of the model, ${n0(count - late - drawn)} earlier, ${n0(drawn)} were taken by the draw.${out ? ` ${n0(out)} more were not among the ten likeliest words, and have no strand.` : ""}`;
    }
    hover(main, (x, y) => { if (camera.held) return null; const f = spots.find(s => Math.hypot(s[0] - x, s[1] - y) < 18); return f ? `“${shown(word(f[2].id))}”\n${f[2].lead < 0 ? "taken by the draw" : `ahead for good: ${where(f[2].lead)}`}` : null; });
    return { name: "Strands", inks: { text: "The colour of a word tells where it takes the lead for good over its rivals. The heavier, the later. In grey, a word the draw took.", ramp: [`${color.blue},${color.orange}`, "first blocks", "last blocks"] },
        ink(i) { const s = strand(before(i)); if (!s) return null; const k = clamp((s.lead / (s.n - 1) - 0.35) / 0.65); return s.lead < 0 ? [luck, 0.5, 0] : [tone(s), 0.45 + 0.55 * k, k]; }, links: () => rows.length && end ? [{ i: rows[0].j, at: spot(scene, end), tone: tone(rows[0]), key: "now", dir: -1 }] : [],
        levels: () => ["path", "words"], focus: () => rows.length ? [token, rows[0].j] : [-1, -1], select() { tag = ""; }, reset() { rows = []; token = -1; tag = ""; placed.clear(); strand.clear(); }, draw, seen: () => rows[0] ?? null,
        table() { const s = rows[0]; if (!s) return null; return { caption: `Lead of “${shown(word(s.id))}” over its best rival`, head: ["Block", "Write", "Lead", "Best rival"], rows: Array.from(s.y, (v, h) => [h >> 1, pushOf(h).name, n1(v), shown(word(s.rival[h]))]) }; } };
}
