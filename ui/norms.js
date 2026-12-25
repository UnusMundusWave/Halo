// Author: UnusMundusWave
// View 2. The size of the hidden state after each block: one curve per block along the tokens, or a map; beside it, the profile of one token through the blocks.
import { choice, color, css, el, fit, font, heat, hover, kinds, kindsOf, legend, n3, shown } from "/base.js";
import { STREAMS, CAP, NORMS, current, has, normsOf, oldest, seen, store, word } from "/store.js";
import { clamp, keep, shade } from "/ink.js";

export function create(root, open) {
    const main = el("div", { class: "plot" }), canvas = el("canvas"), empty = el("div", { class: "empty" }, "Send a message: one curve per block will follow the size of the states, token after token."), side = el("aside", { class: "side" }), profile = el("canvas", { style: "height:300px" }), title = el("h2"), about = el("p", { class: "note" });
    let mode = "relief", place = null, near = null, glide = 0; const mean = [], tints = [color.blue, color.orange, color.aqua, color.magenta]; let flows = []; const keys = el("div"), sorts = el("div"), what = el("p", { class: "note" });
    const say = () => { what.textContent = mode === "relief" ? "Each curve follows a block, from the first (bottom) to the last (top). Its height tells how much larger or smaller the state is than the average of that block." : "Each row is a block, each column a token. The lighter, the larger the norm (log scale)."; };
    main.append(canvas, el("div", { class: "controls" }, choice([["relief", "Curves"], ["map", "Map"]], mode, m => { mode = m; say(); })), empty); say();
    side.append(el("div", {}, title, about), profile, keys, el("p", { class: "note" }, "Root mean square of each residual stream after each block, log scale."), el("h2", {}, "How to read this view"), what, sorts); root.append(main, side); root.classList.add("with-side");

    const ticks = () => { const n = store.blocks, step = n > 24 ? 10 : 4, v = []; for (let b = 0; b < n - step / 2; b += step) v.push(b); return [...v, n - 1]; };
    const span = w => Math.max(60, Math.min(260, Math.floor(w / 4.5))), LEFT = 52, TOP = 62, BOTTOM = 26;
    function columns() { const last = seen() - 1; let first = last; while (first > oldest() && last - first < CAP && has(first - 1, NORMS)) --first; return has(last, NORMS) ? [first, last] : null; }
    const level = (i, b) => Math.log2(Math.max(1e-9, normsOf(i)[b * (STREAMS + 1) + STREAMS]));
    function relief(g, w, h, from, to, n) {
        const rows = store.blocks, gap = (h - TOP - BOTTOM) / (rows + 1.5), step = (w - LEFT - 16) / (n - 1), x = i => w - 16 - (to - i + glide) * step; place = { from, to, x, step, row: y => rows - 1 - Math.floor((y - TOP - gap * 0.6) / gap), y: b => TOP + gap * (rows - b + 0.5) };
        for (let b = rows - 1; b >= 0; --b) {
            const base = place.y(b), k = kinds[store.kinds[b]]; let m = 0; for (let i = from; i <= to; ++i) m += level(i, b); m /= to - from + 1; mean[b] = mean[b] === undefined ? m : mean[b] + (m - mean[b]) * 0.06; const y = i => base - Math.max(-0.8, Math.min(3.4, (level(i, b) - mean[b]) * 2.6)) * gap;
            g.beginPath(); g.moveTo(x(from), base + gap * 0.9); for (let i = from; i <= to; ++i) g.lineTo(x(i), y(i)); g.lineTo(x(to), base + gap * 0.9); g.closePath(); g.fillStyle = color.back; g.globalAlpha = 0.86; g.fill(); g.globalAlpha = near && near.b !== b ? 0.35 : 1;
            g.beginPath(); for (let i = from; i <= to; ++i) i === from ? g.moveTo(x(i), y(i)) : g.lineTo(x(i), y(i)); g.strokeStyle = k.color; g.lineWidth = near?.b === b ? 2.4 : 1.4; g.lineJoin = "round"; g.stroke(); g.beginPath(); g.arc(x(to), y(to), 2.3, 0, 7); g.fillStyle = k.color; g.fill(); g.globalAlpha = 1;
            if (b % 5 === 0 || b === rows - 1) { g.fillStyle = color.soft; g.font = font(11.5); g.textAlign = "right"; g.fillText(`block ${b}`, LEFT - 8, base + 3); g.textAlign = "left"; }
        }
    }
    /// Size of a state against the usual one: the mean, over the blocks, of its distance to the average of each block, in standard deviations of the text.
    const raw = keep(i => { if (!has(i, NORMS)) return null; let s = 0; for (let b = 0; b < store.blocks; ++b) s += level(i, b); return [s / store.blocks]; }); let habit = null, habitAt = -99;
    function size(i) { const v = raw(i); if (!v) return null; const n = seen(); if (n - habitAt > 12 || n < habitAt || !habit) { habitAt = n; let c = 0, m = 0, q = 0; for (let j = Math.max(oldest(), n - 600); j < n; ++j) { const x = raw(j); if (x) { ++c; m += x[0]; q += x[0] ** 2; } } m /= Math.max(1, c); habit = [m, Math.sqrt(Math.max(1e-9, q / Math.max(1, c) - m * m))]; } return clamp(0.5 + (v[0] - habit[0]) / habit[1] / 4); }
    const sheet = document.createElement("canvas");
    function map(g, w, h, from, to, n) {
        const rows = store.blocks, high = (h - TOP - BOTTOM) / rows, step = (w - LEFT - 16) / n, count = to - from + 1; let lo = 1e9, hi = -1e9; for (let i = from; i <= to; ++i) for (let b = 0; b < rows; ++b) { const v = level(i, b); lo = Math.min(lo, v); hi = Math.max(hi, v); }
        sheet.width = count; sheet.height = rows; const c = sheet.getContext("2d"), d = c.createImageData(count, rows); for (let i = 0; i < count; ++i) for (let b = 0; b < rows; ++b) { const v = Math.round((level(from + i, b) - lo) / Math.max(1e-6, hi - lo) * 255) * 3, o = ((rows - 1 - b) * count + i) * 4; d.data[o] = heat[v]; d.data[o + 1] = heat[v + 1]; d.data[o + 2] = heat[v + 2]; d.data[o + 3] = 255; } c.putImageData(d, 0, 0);
        const left = w - 16 - count * step; g.imageSmoothingEnabled = false; g.drawImage(sheet, left, TOP, count * step, rows * high); place = { from, to, step, x: i => left + (i - from + 0.5) * step, row: y => rows - 1 - Math.floor((y - TOP) / high), y: b => TOP + (rows - 1 - b + 0.5) * high };
        for (let b = 0; b < rows; ++b) { g.fillStyle = kinds[store.kinds[b]].color; g.fillRect(left - 7, place.y(b) - high / 2 + 0.5, 4, high - 1); if (b % 5 === 0 || b === rows - 1) { g.fillStyle = color.soft; g.font = font(11.5); g.textAlign = "right"; g.fillText(`${b}`, left - 12, place.y(b) + 4); g.textAlign = "left"; } }
        for (let k = 0; k < 90; ++k) { g.fillStyle = css(heat, k / 89); g.fillRect(w - 200 + k, 20, 1.5, 9); } g.fillStyle = color.soft; g.font = font(11.5); g.textAlign = "right"; g.fillText(n3(2 ** lo), w - 206, 29); g.textAlign = "left"; g.fillText(n3(2 ** hi), w - 104, 29);
    }
    function side_(i) {
        const { g, w, h } = fit(profile); title.textContent = i >= 0 ? `Profile of “${shown(word(store.id[i % CAP]))}”` : "No token"; if (!has(i, NORMS)) { about.textContent = i >= 0 ? "The norms of this token were not measured." : ""; return; } about.textContent = `Position ${store.pos[i % CAP]}, across the ${store.blocks} blocks.`;
        const EDGE = 44, v = normsOf(i); let lo = 1e9, hi = -1e9; for (let b = 0; b < store.blocks; ++b) for (let f = 0; f < STREAMS; ++f) { const y = Math.log2(Math.max(1e-6, v[b * (STREAMS + 1) + f])); lo = Math.min(lo, y); hi = Math.max(hi, y); } lo = Math.floor(lo); hi = Math.ceil(hi + 0.01); const x = b => EDGE + b / (store.blocks - 1) * (w - EDGE - 8), y = z => 8 + (hi - z) / (hi - lo) * (h - 32), every = Math.max(1, Math.ceil((hi - lo) / 6));
        g.font = font(11); for (let z = lo; z <= hi; z += every) { g.strokeStyle = color.line; g.lineWidth = 1; g.beginPath(); g.moveTo(EDGE, y(z)); g.lineTo(w, y(z)); g.stroke(); g.fillStyle = color.faint; g.textAlign = "right"; g.fillText(z < -3 ? `1/${2 ** -z}` : n3(2 ** z), EDGE - 6, y(z) + 4); } g.textAlign = "center"; for (const b of ticks()) if (b < store.blocks) g.fillText(b, x(b), h - 8); g.textAlign = "left";
        flows.forEach((f, k) => { g.beginPath(); for (let b = 0; b < store.blocks; ++b) { const p = [x(b), y(Math.log2(Math.max(1e-6, v[b * (STREAMS + 1) + k])))]; b ? g.lineTo(...p) : g.moveTo(...p); } g.strokeStyle = f.color; g.lineWidth = 2; g.lineJoin = "round"; g.stroke(); });
    }
    const find = (x, y) => { if (!place) return null; const i = Math.round(mode === "map" ? place.from + (x - place.x(place.from)) / place.step : place.to - (place.x(place.to) - x) / place.step), b = place.row(y); return i >= place.from && i <= place.to && b >= 0 && b < store.blocks ? { i, b } : null; };
    hover(canvas, (x, y) => { near = find(x, y); if (!near) return null; const v = normsOf(near.i); return `“${shown(word(store.id[near.i % CAP]))}”, position ${store.pos[near.i % CAP]}\nblock ${near.b} (${kinds[store.kinds[near.b]].name})\nnorm ${n3(v[near.b * (STREAMS + 1) + STREAMS])}`; }, (x, y) => { const p = find(x, y); if (p) open(p.i); }); canvas.addEventListener("pointerleave", () => { near = null; });
    let before = 0;
    return {
        inks: { text: "The lighter and heavier a word, the larger its state in the network, compared with the rest of the text.", ramp: [[0.35, 0.5, 0.65, 0.8, 1].map(shade).join(), "small state", "large state"] },
        ink(i) { const t = store.norms ? size(i) : null; return t === null ? null : [shade(0.35 + 0.65 * t), 0.35 + 0.65 * t, t]; }, focus: () => near ? [near.i] : null,
        /// The last column, or the one under the pointer.
        links() { if (!place) return []; const i = near?.i ?? (store.chosen >= 0 ? current() : place.to); if (i < place.from || i > place.to) return []; const t = size(i) ?? 0.5, b = near?.b ?? store.blocks - 1; return [{ i, at: [place.x(i), place.y(b)], tone: shade(0.45 + 0.55 * t), key: near ? "near" : "now" }]; },
        name: "Norms", levels: () => ["norms"], select() {}, reset() { mean.length = 0; near = place = null; flows = Array.from({ length: STREAMS }, (_, k) => ({ name: `stream ${k + 1}`, color: tints[k % tints.length] })); keys.replaceChildren(legend(flows, true)); sorts.replaceChildren(legend(kindsOf(store.kinds))); },
        draw(dt) {
            const { g, w, h } = fit(canvas), c = store.norms && columns(); empty.hidden = !!c; side_(store.norms ? current() : -1); if (!c) { place = null; return; } const n = span(w), to = c[1], from = Math.max(c[0], to - n + 1); glide = Math.max(0, Math.min(3, glide + (to - before)) * Math.exp(-dt / 70)); before = to; (mode === "map" ? map : relief)(g, w, h, from, to, n); const i = current(); if (i >= from && i <= to && store.chosen >= 0) { g.fillStyle = color.orange; g.fillRect(place.x(i) - 1, TOP - 6, 2, h - TOP - BOTTOM + 10); }
            g.fillStyle = color.soft; g.font = font(11.5); g.textAlign = "right"; g.fillText(`${to - from + 1} last tokens →`, w - 16, h - 8); g.textAlign = "left";
        },
        table() { const i = current(); if (!has(i, NORMS)) return null; const v = normsOf(i); return { caption: `Norms of “${shown(word(store.id[i % CAP]))}”, position ${store.pos[i % CAP]}`, head: ["Block", "Kind", ...flows.map(f => f.name), "Norm"], rows: store.kinds.map((k, b) => [b, kinds[k].name, ...Array.from({ length: STREAMS + 1 }, (_, f) => n3(v[b * (STREAMS + 1) + f]))]) }; },
    };
}
