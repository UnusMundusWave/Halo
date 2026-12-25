// Author: UnusMundusWave
// View 3. The strongest units of one block, how they come back along the tokens, the memory of a GDP block, and the positions the indexer keeps.
import { color, css, el, fit, font, heat, hover, mono, n0, n3, shown } from "/base.js";
import { CAP, seen, store, word } from "/store.js";
import { clamp } from "/ink.js";

const HEADS = 24, LINES = 64;
export function create(root, open, changed) {
    const pick = { units: -1, gdp: -1, indexer: -1 }, select = (key, name) => el("select", { "aria-label": name, onchange: e => { pick[key] = +e.target.value; if (key === "units") { shownUnits.clear(); store.units = null; store.rain.length = 0; } if (key === "gdp") { store.gdp = null; smooth.fill(0); } if (key === "indexer") store.kept = null; changed(); } });
    const units = select("units", "Block whose units are shown"), gdp = select("gdp", "GDP block"), indexer = select("indexer", "Attention block"), bars = el("canvas"), rain = el("canvas"), state = el("canvas"), strip = el("canvas"), indexed = el("span", { class: "note" });
    const block = (title, note, control, canvas) => { const plot = el("div", { class: "plot" }, canvas); return el("section", {}, el("div", { class: "title" }, el("h2", {}, title), control, typeof note === "string" ? el("span", { class: "note" }, note) : note), plot); };
    root.classList.add("quad"); root.append(block("Most active units", "The 32 strongest units of this block's dense network, at the last token received.", units, bars), block("GDP memory", "24 heads × 64 rows. The lighter a row, the more it holds.", gdp, state), block("Units that come back", "One line per update, the latest on top. Each dot is a unit.", null, rain), block("Positions read by attention", indexed, indexer, strip));
    const shownUnits = new Map(), smooth = new Float32Array(HEADS * LINES); let top = 1, reach = 1, cells = null, list = [], first = true;
    function fill() { const add = (s, ok, key) => { const v = store.kinds.flatMap((k, b) => ok(k, b) ? [b] : []); s.replaceChildren(...v.map(b => el("option", { value: b }, `block ${b}`))); if (!v.includes(pick[key])) pick[key] = v[Math.floor(v.length / 2)] ?? -1; s.value = pick[key]; }; add(units, (k, b) => store.units_[b] > 0, "units"); add(gdp, k => store.probes.has("state") && k !== 1 && k < 4, "gdp"); add(indexer, k => store.probes.has("indexer") && k === 1, "indexer"); for (const [c, key] of [[state, "gdp"], [strip, "indexer"]]) c.closest("section").hidden = pick[key] < 0; }
    const tone = v => v < 0 ? color.blue : color.red;
    function drawBars(dt) {
        const { g, w, h } = fit(bars), u = store.units, row = (h - 14) / 32; if (!u) { wait(g, w, h); return; } const near = 1 - Math.exp(-dt / 90); let goal = 1e-6; for (const v of u.values) goal = Math.max(goal, Math.abs(v)); top += (goal - top) * near; const now = new Set();
        u.ids.forEach((id, r) => { now.add(id); const s = shownUnits.get(id) ?? { y: 33, v: 0, a: 0 }; s.y += (r - s.y) * near; s.v += (u.values[r] - s.v) * near; s.a += (1 - s.a) * near; shownUnits.set(id, s); }); for (const [id, s] of shownUnits) if (!now.has(id)) { s.a *= 1 - near; s.y += near; if (s.a < 0.03) shownUnits.delete(id); }
        g.textBaseline = "middle"; const left = 62, wide = w - left - 78; list = []; for (const [id, s] of shownUnits) { const y = 6 + (s.y + 0.5) * row, x = Math.min(1, Math.abs(s.v) / top) * wide; g.globalAlpha = s.a; g.fillStyle = tone(s.v); g.beginPath(); g.roundRect(left, y - row * 0.32, Math.max(2, x), row * 0.64, [0, 4, 4, 0]); g.fill(); g.font = mono(Math.min(12, row * 0.95)); g.fillStyle = color.soft; g.textAlign = "right"; g.fillText(id, left - 8, y); g.textAlign = "left"; if (s.y < 3.5 || row > 13) { g.fillStyle = color.text; g.fillText(n3(s.v), left + x + 7, y); } list.push([y, id, s.v]); } g.globalAlpha = 1; g.textBaseline = "alphabetic";
    }
    /// Units of the dense network of the block shown.
    const wide = () => store.units_[pick.units] ?? 1;
    const wait = (g, w, h) => { g.fillStyle = color.soft; g.font = font(13); g.textAlign = "center"; g.fillText("waiting for a token", w / 2, h / 2); g.textAlign = "left"; };
    function drawRain() {
        const { g, w, h } = fit(rain), rows = store.rain, step = 5; if (!rows.length) { wait(g, w, h); return; } g.globalCompositeOperation = "lighter"; let y = 4; for (let k = rows.length - 1; k >= 0 && y < h - 22; --k, y += step) { const u = rows[k], a = Math.exp(-(rows.length - 1 - k) / 60); u.ids.forEach((id, r) => { const v = Math.abs(u.values[r]) / top; g.globalAlpha = a * Math.min(1, 0.25 + v); g.fillStyle = tone(u.values[r]); g.fillRect(16 + id / wide() * (w - 32) - 1.5, y, 3, step - 1); }); }
        g.globalCompositeOperation = "source-over"; g.globalAlpha = 1; g.fillStyle = color.faint; g.font = font(11); g.fillText("unit 0", 16, h - 7); g.textAlign = "right"; g.fillText(n0(wide() - 1), w - 16, h - 7); g.textAlign = "left";
    }
    const tile = document.createElement("canvas"); tile.width = LINES; tile.height = HEADS;
    function drawState(dt) {
        const { g, w, h } = fit(state), s = store.gdp; if (!s) { wait(g, w, h); return; } const near = 1 - Math.exp(-dt / 110), sorted = Float32Array.from(s.values).sort(), goal = Math.max(1e-6, sorted[Math.floor(sorted.length * 0.98)]); reach += (goal - reach) * near; const c = tile.getContext("2d"), d = c.createImageData(LINES, HEADS);
        for (let k = 0; k < smooth.length; ++k) { smooth[k] += (s.values[k] - smooth[k]) * near; const t = Math.round(Math.max(0, Math.min(1, smooth[k] / reach)) * 255) * 3; d.data[k * 4] = heat[t]; d.data[k * 4 + 1] = heat[t + 1]; d.data[k * 4 + 2] = heat[t + 2]; d.data[k * 4 + 3] = 255; } c.putImageData(d, 0, 0);
        cells = { x: 40, y: 8, w: (w - 56) / LINES, h: (h - 42) / HEADS }; g.imageSmoothingEnabled = false; g.drawImage(tile, cells.x, cells.y, cells.w * LINES, cells.h * HEADS); g.fillStyle = color.faint; g.font = font(11); g.textAlign = "right"; for (const k of [0, 6, 12, 18, 23]) g.fillText(k, cells.x - 6, cells.y + (k + 0.5) * cells.h + 4); g.textAlign = "left"; g.fillText("row 0", cells.x, h - 18);
        for (let k = 0; k < 90; ++k) { g.fillStyle = css(heat, k / 89); g.fillRect(w - 146 + k, h - 26, 1.5, 8); } g.fillStyle = color.soft; g.textAlign = "right"; g.fillText("0", w - 151, h - 18); g.textAlign = "left"; g.fillText(n3(reach), w - 52, h - 18);
    }
    function drawStrip() {
        const { g, w, h } = fit(strip), k = store.kept; if (!k) { indexed.textContent = store.count ? "Below 2,048 positions, attention reads them all." : "Beyond 2,048 positions, the indexer keeps 2,048."; g.fillStyle = color.panel; g.beginPath(); g.roundRect(16, h / 2 - 20, w - 32, 40, 6); g.fill(); if (store.count) { g.fillStyle = "#1b4e86"; g.beginPath(); g.roundRect(16, h / 2 - 20, w - 32, 40, 6); g.fill(); g.fillStyle = color.text; g.font = font(12.5); g.textAlign = "center"; g.fillText("all positions", w / 2, h / 2 + 4); g.textAlign = "left"; } return; }
        const total = store.pos[k.token % CAP] + 1; indexed.textContent = `2,048 positions kept out of ${n0(total)}.`; const bins = Math.max(1, Math.floor((w - 32) / 4)), v = new Float32Array(bins); for (const p of k.positions) if (p < total) ++v[Math.floor(p / total * bins)]; const most = total / bins; for (let b = 0; b < bins; ++b) { const f = Math.min(1, v[b] / most), y = f * (h - 40); g.fillStyle = color.line; g.fillRect(16 + b * 4, 8, 3, h - 40); g.fillStyle = color.blue; g.fillRect(16 + b * 4, h - 32 - y, 3, y); } g.fillStyle = color.faint; g.font = font(11); g.fillText("start of the context", 16, h - 12); g.textAlign = "right"; g.fillText("maintenant", w - 16, h - 12); g.textAlign = "left";
    }
    hover(bars, (x, y) => { let b = null; for (const l of list) if (!b || Math.abs(l[0] - y) < Math.abs(b[0] - y)) b = l; return b && Math.abs(b[0] - y) < 14 ? `Unit ${b[1]} of block ${pick.units}\nvalue ${n3(b[2])}` : null; });
    hover(state, (x, y) => { if (!cells || !store.gdp) return null; const c = Math.floor((x - cells.x) / cells.w), r = Math.floor((y - cells.y) / cells.h); return c >= 0 && r >= 0 && c < LINES && r < HEADS ? `Head ${r}, row ${c}\nroot mean square ${n3(store.gdp.values[r * LINES + c])}` : null; });
    let known_ = new Map(), counted = null; const strongest = i => { const last = store.rain.at(-1); if (last !== counted) { counted = last; known_ = new Map(store.rain.map(u => [u.token, u])); } const u = known_.get(i); return u ? { u, v: u.values[0], k: clamp(Math.abs(u.values[0]) / top) } : null; };
    return {
        inks: { text: "A word has the colour of its strongest unit in the block shown: the heavier, the harder it fires. Its line in “Units that come back” has the same colours. Plain words fell between two updates.", items: [{ name: "positive", color: color.red }, { name: "negative", color: color.blue }] },
        ink(i) { const s = strongest(i); return s ? [tone(s.v), 0.25 + 0.75 * s.k, s.k] : null; }, focus: () => [store.units?.token ?? -1],
        /// The last words read, each to its line of units.
        links() { const n = store.rain.length; return [0, 1, 2, 3, 4].filter(d => d < n && store.rain[n - 1 - d].token < seen()).map(d => { const u = store.rain[n - 1 - d], s = strongest(u.token); return { i: u.token, on: rain, at: [16 + u.ids[0] / wide() * (rain.clientWidth - 32), 6 + d * 5], tone: tone(s.v), k: 0.9 - 0.17 * d, key: `d${d}` }; }); },
        name: "Activations", levels: () => { if (first && store.kinds.length) { fill(); first = false; } return [["units", pick.units], ["state", pick.gdp], ["indexer", pick.indexer]].filter(([, b]) => b >= 0).map(([k, b]) => `${k}=${b}`); }, select() {}, reset() { shownUnits.clear(); smooth.fill(0); first = true; },
        draw(dt) { if (first && store.kinds.length) { fill(); first = false; } drawBars(dt); drawRain(); if (pick.gdp >= 0) drawState(dt); if (pick.indexer >= 0) drawStrip(); },
        table() { const u = store.units; if (!u) return null; return { caption: `Most active units of block ${pick.units} for “${shown(word(store.id[u.token % CAP]))}”`, head: ["Rank", "Unit", "Value"], rows: Array.from(u.ids, (id, r) => [r + 1, id, n3(u.values[r])]) }; },
    };
}
