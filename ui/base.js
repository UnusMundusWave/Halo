// Author: UnusMundusWave
// Small tools shared by the views: elements, French numbers, colours, sharp canvases, tooltip.
export const $ = id => document.getElementById(id);
export function el(tag, props = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (k === "style") e.style.cssText = v; else if (k in e && k !== "list") e[k] = v; else e.setAttribute(k, v);
    e.append(...children.filter(c => c != null)); return e;
}
/// 1st, 2nd, 3rd, 4th…
export const ordinal = n => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }), short = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 }), fine = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
export const n0 = x => whole.format(x), n1 = x => short.format(x), n3 = x => fine.format(x), pct = x => `${x < 0.0995 ? short.format(100 * x) : whole.format(100 * x)} %`;
export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

export const color = { blue: "#338ced", orange: "#e76624", aqua: "#00a888", yellow: "#d28e05", magenta: "#e24d8b", green: "#0aac23", violet: "#9887ef", red: "#eb6263", other: "#5b6778", back: "#070a10", panel: "#0c1119", line: "#1d2736", text: "#e9edf3", soft: "#98a5b6", faint: "#6d7a8c" };
export const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
/// Block kinds, in the fixed order of the palette.
export const kinds = [{ name: "GDP + experts", color: color.blue }, { name: "attention + experts", color: color.orange }, { name: "GDP + FFN", color: color.aqua }, { name: "GDP only", color: color.yellow }, { name: "attention + FFN", color: color.magenta }, { name: "attention only", color: color.violet }];
/// The blocks named on an axis, out of n.
export const ticks = n => { const step = n > 24 ? 10 : 4, v = []; for (let b = 0; b < n - step / 2; b += step) v.push(b); return [...v, n - 1]; };
/// What this model calls its recurrent part.
export const nameMemory = name => { ["+ experts", null, "+ FFN", "only"].forEach((end, k) => { if (end) kinds[k].name = `${name} ${end}`; }); };
/// Those a model has: the legends name no other.
export const kindsOf = list => [...new Set(list)].sort().map(k => kinds[k]);
function ramp(stops) { const t = new Uint8ClampedArray(256 * 3); for (let i = 0; i < 256; ++i) { const x = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k, a = rgb(stops[k]), b = rgb(stops[k + 1]); for (let c = 0; c < 3; ++c) t[i * 3 + c] = a[c] + (b[c] - a[c]) * f; } return t; }
/// Magnitudes: one hue, from the surface to the light.
export const heat = ramp(["#0b1420", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e4f0fe"]);
export const css = (t, x) => { const i = Math.max(0, Math.min(255, Math.round(x * 255))) * 3; return `rgb(${t[i]},${t[i + 1]},${t[i + 2]})`; };

/// Sizes a canvas to its box; returns its 2D context, in CSS pixels.
export function fit(canvas) {
    const r = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight; if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
    const g = canvas.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); return { g, w, h };
}
export const font = (size, weight = 400) => `${weight} ${size}px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif`;
export const mono = size => `${size}px "Cascadia Mono", Consolas, monospace`;
/// Shows spaces and line ends of a token.
export const shown = s => s.replaceAll("\n", "↵").replaceAll("\t", "⇥") || "∅";

const tip = $("tip");
export function hint(event, text) {
    if (!text) { tip.hidden = true; return; } tip.textContent = text; tip.hidden = false; const b = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(6, Math.min(innerWidth - b.width - 8, event.clientX + 16))}px`; tip.style.top = `${event.clientY + 20 + b.height > innerHeight ? event.clientY - b.height - 12 : event.clientY + 20}px`;
}
/// `find` receives the position in the element, in CSS pixels, and returns the text of the tooltip, or nothing.
export function hover(target, find, click) {
    const at = e => { const b = target.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    target.addEventListener("pointermove", e => { const t = find(...at(e), e); hint(e, t); target.style.cursor = t && click ? "pointer" : ""; }); target.addEventListener("pointerleave", e => hint(e)); if (click) target.addEventListener("click", e => click(...at(e), e));
}
export const legend = (items, lines) => el("div", { class: lines ? "legend lines" : "legend" }, ...items.map(i => el("span", { style: `--c:${i.color}` }, i.name)));
export const figure = label => { const b = el("b", {}, "–"); const e = el("div", { class: "figure" }, b, el("span", {}, label)); e.set = v => { if (b.textContent !== v) b.textContent = v; }; return e; };
export function choice(options, value, change) { const e = el("div", { class: "group", role: "group" }); const pick = v => { for (const b of e.children) b.setAttribute("aria-pressed", b.value === v); }; for (const [v, name] of options) e.append(el("button", { type: "button", value: v, onclick: () => { pick(v); change(v); } }, name)); pick(value); e.pick = pick; return e; }
