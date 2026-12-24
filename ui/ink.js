// Author: UnusMundusWave
// The links between the words and the view on screen. The ink: each word, in the answer and in the live ribbon, takes the colour and the weight of what the view measures on it. The threads: a line of light joins a word to its place in the scene. The flight: a word the scene has just decided flies to its place in the text. The ghosts: words refused or beaten show above the one written.
//
// A view may give: `inks` { text, items, ramp: [css, low, high] }, what the colours say; `ink(i)` → [colour, strength, weight] of a token, or null; `links()` → [{ i, at: [x, y], tone, k, key, on, fly }]; `ghosts()` → [{ i, words: [{ text, tone, gone, t }] }].
import { $, calm, color, el, fit, heat, legend, rgb } from "/base.js";
import { CAP, indexOf, known, store } from "/store.js";

/// Two places that are not tokens: the end of the text, where the next word will be written, and the end of the other road.
export const CARET = -2, FORK = -3;
export const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const hex = v => `#${v.map(x => Math.round(clamp(x, 0, 255)).toString(16).padStart(2, "0")).join("")}`;
export const mix = (a, b, t) => { const p = rgb(a), q = rgb(b); return hex(p.map((x, i) => x + (q[i] - x) * clamp(t))); };
/// Colour of a magnitude, on the ramp of the maps.
export const shade = t => { const k = Math.round(clamp(t) * 255) * 3; return hex([heat[k], heat[k + 1], heat[k + 2]]); };
/// Colour of a direction: a wheel of equal lightness (OKLCH), so that no side looks stronger than another.
export function wheel(turn, chroma = 0.14, l = 0.74) { const a = chroma * Math.cos(turn), b = chroma * Math.sin(turn), [x, y, z] = [l + 0.3963377774 * a + 0.2158037573 * b, l - 0.1055613458 * a - 0.0638541728 * b, l - 0.0894841775 * a - 1.291485548 * b].map(v => v ** 3); return hex([4.0767416621 * x - 3.3077115913 * y + 0.2309699292 * z, -1.2684380046 * x + 2.6097574011 * y - 0.3413193965 * z, -0.0041960863 * x - 0.7034186147 * y + 1.707614701 * z].map(v => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055))); }
/// Where a point of a scene is in its canvas; null behind the camera.
export const spot = (scene, p) => { if (!p || !scene?.box) return null; const [x, y, q] = scene.on(p); return q > 0 ? [x, y] : null; };
const beside = d => i => i >= 0 && known(i) && store.pos[i % CAP] + d >= 0 ? indexOf(store.run[i % CAP], store.pos[i % CAP] + d) : -1;
/// The token read just before this one: that is where this word was decided. And the one written after.
export const before = beside(-1), after = beside(1);
/// The label of a word in a scene wears what the word wears in the text: its colour, its weight, its underline.
export const as = v => v ? { tone: mix(color.text, v[0], 0.55 * v[1]), weight: 450 + Math.round(5 * clamp(v[2] ?? 0)) * 50, mark: v[0] } : {};
/// Remembers what a view found on a token, as long as the place still holds the same one.
export function keep(f) { const m = new Map(), g = i => { if (i < 0 || !known(i)) return null; const run = store.run[i % CAP], old = m.get(i); if (old && old[0] === run) return old[1]; const v = f(i); if (v) { if (m.size > 6000) m.clear(); m.set(i, [run, v]); } return v; }; g.clear = () => m.clear(); return g; }

export function create(talk, chips) {
    const canvas = $("threads"), bar = $("inks"), on = $("links"), eased = new Map(); let shown = null, said = null, painted = -1e9, wet = false; const strip = $("tokens");
    function dress(node, v, chip) {
        const s = v ? clamp(v[1]) : 0, w = v ? clamp(v[2] ?? 0) : 0, key = s > 0.03 ? `${v[0]}:${Math.round(s * 20)}:${Math.round(w * 6)}` : ""; if (node.ink === key) return; node.ink = key; node.classList.toggle("inked", !!key); if (!key) { node.style.cssText = ""; return; }
        node.style.cssText = `--ink:${v[0]};color:${mix("#9aa7b8", mix(v[0], "#ffffff", 0.16), 0.25 + 0.75 * s)};font-weight:${400 + Math.round(w * 6) * 50}${s > 0.72 ? `;text-shadow:0 0 ${Math.round(12 * s)}px ${v[0]}88` : ""}${chip ? `;background:${mix("#121926", v[0], 0.08 + 0.26 * s)};box-shadow:inset 0 -${(1 + 3 * s).toFixed(1)}px 0 ${v[0]}` : ""}`;
    }
    /// The ribbon makes its buttons again at each token: they are dressed at birth.
    const chip = (node, i, view) => dress(node, view?.ink?.(i) ?? null, true);
    function paint(view, now) {
        const k = view.inks ?? null; if (view !== shown) { shown = view; painted = -1e9; eased.clear(); } if (k !== said) { said = k; bar.hidden = !k; if (k) bar.replaceChildren(el("p", {}, k.text), ...(k.items ? [legend(k.items)] : []), ...(k.ramp ? [el("div", { class: "ramp" }, el("span", {}, k.ramp[1]), el("i", { style: `background:linear-gradient(90deg,${k.ramp[0]})` }), el("span", {}, k.ramp[2]))] : [])); }
        if (now - painted < 90) return; painted = now; talk.each((span, i) => dress(span, i >= 0 ? view.ink?.(i) ?? null : null)); for (const [i, b] of chips()) dress(b, view.ink?.(i) ?? null, true);
    }
    const inside = (r, b) => r && r.right > b.left + 2 && r.left < b.right - 2 && r.bottom > b.top + 3 && r.top < b.bottom - 3;
    function chipOf(i) { const b = chips().get(i); if (!b) return null; const r = b.getBoundingClientRect(); return inside(r, strip.getBoundingClientRect()) ? r : null; }
    const point = (p, u) => { const v = 1 - u, a = v * v * v, b = 3 * v * v * u, c = 3 * v * u * u, d = u * u * u; return [p[0] * a + p[2] * b + p[4] * c + p[6] * d, p[1] * a + p[3] * b + p[5] * c + p[7] * d]; };
    /// From the word to the scene: out of the right side of the text, or up from the ribbon.
    function curve(r, to, low) {
        if (low) { const x = (r.left + r.right) / 2, y = r.top, h = y - to[1]; return [x, y, x, y - h * 0.5, to[0], to[1] + h * 0.45, ...to]; }
        const x = r.right + 1, y = (r.top + r.bottom) / 2, w = to[0] - x; return [x, y, x + w * 0.42, y, to[0] - w * 0.4, to[1], ...to];
    }
    function thread(g, p, tone, k, now, dir, quiet) {
        const line = (wide, a) => { const q = g.createLinearGradient(p[0], p[1], p[6], p[7]), h = x => Math.round(clamp(x) * 255).toString(16).padStart(2, "0"); q.addColorStop(0, tone + h(a * 0.28)); q.addColorStop(clamp(quiet, 0, 0.8), tone + h(a * 0.28)); q.addColorStop(clamp(quiet + 0.08), tone + h(a)); q.addColorStop(1, tone + h(a)); g.strokeStyle = q; g.lineWidth = wide; g.beginPath(); g.moveTo(p[0], p[1]); g.bezierCurveTo(p[2], p[3], p[4], p[5], p[6], p[7]); g.stroke(); };
        line(9, 0.09 * k); line(3.6, 0.2 * k); line(1.3, 0.85 * k); if (calm) return; for (let j = 0; j < 3; ++j) { const u = (now * 0.00062 + j / 3) % 1, [x, y] = point(p, dir < 0 ? 1 - u : u), a = Math.sin(u * Math.PI) * k * (Math.abs(x - p[0]) < quiet * Math.abs(p[6] - p[0]) ? 0.4 : 1); g.fillStyle = tone; g.globalAlpha = 0.28 * a; g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill(); g.globalAlpha = a; g.fillStyle = "#fff"; g.beginPath(); g.arc(x, y, 1.8, 0, 7); g.fill(); } g.globalAlpha = 1;
    }
    function frame(g, r, tone, k) { g.strokeStyle = tone; g.fillStyle = tone; g.beginPath(); g.roundRect(r.left - 2, r.top - 1, r.right - r.left + 4, r.bottom - r.top + 2, 4); g.globalAlpha = 0.16 * k; g.fill(); g.globalAlpha = 0.9 * k; g.lineWidth = 1.4; g.stroke(); g.globalAlpha = 1; }
    const face = (size, weight) => `${weight} ${size}px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif`;
    function plate(g, text, x, y, size, tone, { fill = "#0c1119e6", alpha = 1, strike = false } = {}) { g.font = face(size, 600); const w = g.measureText(text).width; g.globalAlpha = alpha; g.fillStyle = fill; g.beginPath(); g.roundRect(x - w / 2 - 6, y - size * 0.8, w + 12, size * 1.6, 5); g.fill(); g.fillStyle = tone; g.fillText(text, x - w / 2, y + size * 0.33); if (strike) { g.strokeStyle = tone; g.lineWidth = 1.6; g.beginPath(); g.moveTo(x - w / 2 - 2, y + 1); g.lineTo(x + w / 2 + 2, y + 1); g.stroke(); } g.globalAlpha = 1; return w; }
    /// Draws the threads over the whole page. An end stays on its point when the scene moves, and glides when it changes word, so that the eye can follow a token every 20 ms.
    function draw(view, dt, now) {
        paint(view, now); const list = on.checked ? view.links?.() ?? [] : [], ghosts = on.checked ? view.ghosts?.() ?? [] : []; if (!list.length && !ghosts.length) { if (wet) fit(canvas); wet = false; return; } wet = true; const { g } = fit(canvas), near = calm ? 1 : 1 - Math.exp(-dt / 65), live = new Set(), flying = [];
        for (const l of list) {
            const b = (l.on ?? view.root.querySelector(".plot")).getBoundingClientRect(); if (!l.at || !isFinite(l.at[0] + l.at[1])) continue; const goal = [clamp(b.left + l.at[0], b.left + 6, b.right - 6), clamp(b.top + l.at[1], b.top + 6, b.bottom - 6)], tone = l.tone ?? color.blue, k = l.k ?? 1;
            for (const low of [false, true]) {
                const r = low ? (l.i < 0 ? null : chipOf(l.i)) : l.i === CARET ? talk.caret() : l.i === FORK ? talk.side() : talk.rect(l.i); if (!r) continue; const key = `${l.key ?? l.i}:${low}`, now_ = curve(r, goal, low), was = eased.get(key), jump = was && was.i !== l.i ? was.p.map((x, q) => x - now_[q]) : was?.off, off = !jump || Math.hypot(jump[6], jump[7]) > 500 ? null : jump.map(x => x * (1 - near)), p = off ? now_.map((x, q) => x + off[q]) : now_; eased.set(key, { i: l.i, p, off }); live.add(key);
                g.globalCompositeOperation = "lighter"; thread(g, p, tone, k * (low ? 0.6 : 1), now, l.dir ?? 1, low ? 0.3 : clamp((b.left - p[0]) / Math.max(1, p[6] - p[0]))); g.globalCompositeOperation = "source-over"; frame(g, r, tone, k); if (l.fly && l.fly.t > 0 && l.fly.t < 1) flying.push([now_, l.fly, tone, low]);
            }
            g.strokeStyle = tone; g.globalAlpha = 0.9 * k; g.lineWidth = 1.5; g.beginPath(); g.arc(goal[0], goal[1], 6, 0, 7); g.stroke(); g.globalAlpha = 1;
        }
        for (const key of eased.keys()) if (!live.has(key)) eased.delete(key);
        for (const { i, words } of ghosts) { const r = talk.rect(i); if (!r) continue; words.slice(0, 3).forEach((x, q) => { const t = x.gone ? clamp(x.t ?? 0) : 0; plate(g, x.text, Math.max(46, (r.left + r.right) / 2 + (x.gone ? -14 * t : 0)), r.top - 12 - q * 19 + 16 * t * t, 12, x.tone, { alpha: 1 - t * t, strike: x.gone }); }); }
        if (!calm) for (const [p, f, tone, low] of flying) { const u = f.t * f.t * (3 - 2 * f.t), size = (f.size ?? 20) * (1 - u) + 14 * u; g.globalCompositeOperation = "lighter"; for (let q = 1; q < 16; ++q) { const v = u - q * 0.018; if (v < 0) break; const [x, y] = point(p, 1 - v); g.fillStyle = tone; g.globalAlpha = 0.3 * (1 - q / 16); g.beginPath(); g.arc(x, y, 9 * (1 - q / 18), 0, 7); g.fill(); } g.globalAlpha = 1; g.globalCompositeOperation = "source-over"; if (low) continue; const [x, y] = point(p, 1 - u); plate(g, f.text, x, y, size, "#180800", { fill: tone, alpha: u > 0.93 ? (1 - u) / 0.07 : 1 }); }
    }
    return { draw, chip, again: () => { painted = -1e9; } };
}
