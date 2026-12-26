// Author: UnusMundusWave
// View 1. Every point is an expert, layer after layer. Those the router chooses light up and fade; the path of a token joins its experts from layer to layer.
import { calm, choice, color, el, figure, fit, font, hover, kinds, legend, n0, pct, shown } from "/base.js";
import { Camera, buffer, layout, program, project, refill, resize, start } from "/gl.js";
import { CAP, EXPERTS, PER, ROUTES, current, expertsOf, has, known, oldest, seen, store, weightsOf, word } from "/store.js";
import { clamp, mix } from "/ink.js";

const POINTS = `layout(location=0) in vec3 tower; layout(location=1) in vec3 plan; layout(location=2) in float energy; layout(location=3) in float usage;
uniform mat4 view; uniform float flat_, size, ratio, compare, close; out vec3 tint;
void main() { vec3 p = mix(tower, plan, flat_); gl_Position = view * vec4(p, 1.); float e = min(energy, 2.5);
  vec3 cold = vec3(.035,.07,.12), blue = vec3(.20,.55,.93), hot = vec3(.93,.97,1.);
  vec3 lit = mix(blue * min(e * 1.4, 1.), hot, clamp((e - .9) * .8, 0., 1.)); vec3 used = blue * usage * .55;
  vec3 both = usage >= 0. ? vec3(.92,.38,.39) * usage : vec3(.20,.55,.93) * -usage;
  tint = compare > .5 ? vec3(.05,.055,.065) + both * 1.35 : cold + used + lit; float grow = compare > .5 ? .8 + abs(usage) * 1.1 : .8 + min(e, 1.6) * .75;
  gl_PointSize = clamp(size * grow * ratio / mix(gl_Position.w, close, flat_), 1.5 * ratio, 60. * ratio); }`;
const POINT = `in vec3 tint; out vec4 o; void main() { vec2 d = gl_PointCoord * 2. - 1.; float r = dot(d, d); if (r > 1.) discard; float core = smoothstep(.42, .2, r), halo = pow(1. - r, 3.) * .5; o = vec4(tint * (core + halo * length(tint)), 1.); }`;
const STRANDS = `layout(location=0) in vec2 corner; layout(location=1) in vec3 a0; layout(location=2) in vec3 b0; layout(location=3) in vec3 a1; layout(location=4) in vec3 b1; layout(location=5) in vec2 heavy;
uniform mat4 view; uniform float flat_, time, ratio; uniform vec2 screen; out vec2 at; out float force;
vec3 way(vec3 p, vec3 q, float t) { vec3 bend = mix(vec3(0., (q.y - p.y) * .5, 0.), vec3((q.x - p.x) * .1, (q.y - p.y) * .1, 0.), flat_); vec3 u = p + bend, v = q - bend; float s = 1. - t; return s*s*s*p + 3.*s*s*t*u + 3.*s*t*t*v + t*t*t*q; }
void main() { vec3 p = mix(a0, a1, flat_), q = mix(b0, b1, flat_); vec4 c = view * vec4(way(p, q, corner.x), 1.), n = view * vec4(way(p, q, min(corner.x + .02, 1.02)), 1.);
  vec2 d = normalize((n.xy / n.w - c.xy / c.w) * screen + vec2(1e-5, 0.)); float w = (1.2 + 5. * heavy.x) * ratio; c.xy += vec2(-d.y, d.x) * corner.y * w / screen * c.w; gl_Position = c; at = vec2(corner.x + heavy.y, corner.y); force = heavy.x; }`;
const STRAND = `in vec2 at; in float force; uniform float time, fade; out vec4 o; void main() { float edge = 1. - at.y * at.y, pulse = pow(fract(at.x * .5 - time * .55), 6.); vec3 c = mix(vec3(.91,.40,.14), vec3(1.,.86,.72), pulse); o = vec4(c * edge * (.10 + force * .85 + pulse * (.15 + force)) * fade, 1.); }`;

export function create(root, open, changed, bridge) {
    const main = el("div", { class: "plot" }), canvas = el("canvas"), over = el("canvas", { class: "over" }), empty = el("div", { class: "empty" }, "Send a message: the experts chosen for each token will light up here."), side = el("aside", { class: "side" });
    let mode = "tower", flat = 0, picked = null, compare = [0, 0]; const camera = new Camera(0.62, 0.3, 8.4); camera.attach(main);
    const modes = choice([["tower", "Tower"], ["plan", "Plan"]], mode, m => { mode = m; }); main.append(canvas, over, el("div", { class: "controls" }, modes), empty); root.append(main, side); root.classList.add("with-side");
    const gl = start(canvas); if (!gl) { empty.textContent = "This browser has no WebGL2. The “Table” button gives the same data."; }

    // --- side panel ---
    const touched = figure("experts chosen so far"), half = figure("experts for half of the choices"), shared = figure("experts shared with the previous token"), title = el("h2"), about = el("p", { class: "note" }), bars = el("canvas", { style: "height:92px" }), layerPick = el("select", { onchange: () => { layer = +layerPick.value; } }), who = el("div", { style: "display:grid;gap:8px" }), a = el("select", { onchange: () => { compare[0] = +a.value; } }), b = el("select", { onchange: () => { compare[1] = +b.value; } });
    let recording = false; const saved = el("p", { class: "note" }, "Writes a localmind.routes file: the experts and the positions, no text and no weights."), record = el("button", { type: "button", onclick: async () => { const r = await bridge.record(!recording); if (r.startsWith("error")) { saved.textContent = r; return; } recording = !recording; record.textContent = recording ? "Stop recording" : "Record the routes"; saved.textContent = recording ? `Recording to ${r}` : `Recording done: ${r}.`; } }, "Record the routes");
    let layer = -1; side.append(el("div", {}, title, about), el("div", { class: "figures" }, touched, half, shared), el("div", { style: "display:grid;gap:7px" }, el("h2", {}, "Use of the experts"), layerPick, bars), who, el("div", { style: "display:grid;gap:7px" }, el("h2", {}, "Compare two requests"), a, b, legend([{ name: "mostly the first", color: color.blue }, { name: "mostly the second", color: color.red }])), el("div", { style: "display:grid;gap:7px" }, el("h2", {}, "Keep the routes"), record, saved));

    let energy, usage, tower, plan, gpu, done = 0, wasRuns = "", drawnPath = -2, pathCount = 0, matrix = null, box = { w: 1, h: 1 };
    function build() {
        const n = store.layers * EXPERTS; energy = new Float32Array(n); usage = new Float32Array(n); tower = new Float32Array(n * 3); plan = new Float32Array(n * 3); done = seen(); const rows = Math.ceil(store.layers / 7);
        for (let l = 0; l < store.layers; ++l) for (let e = 0; e < EXPERTS; ++e) { const o = (l * EXPERTS + e) * 3, x = e % 32, y = e >> 5; tower[o] = (x - 15.5) * 0.074; tower[o + 1] = (l - (store.layers - 1) / 2) * Math.min(0.158, 4.42 / store.layers); tower[o + 2] = (y - 7.5) * 0.098; plan[o] = ((l % 7) - 3) * 1.16 + (x - 15.5) * 0.0325; plan[o + 1] = ((rows - 1) / 2 - Math.floor(l / 7)) * 0.98 - (y - 7.5) * 0.0465 - 0.1; }
        layerPick.replaceChildren(el("option", { value: -1 }, "All layers"), ...store.moe.map((block, l) => el("option", { value: l }, `Layer ${l} (block ${block})`))); if (!gl) return;
        const corners = []; for (let i = 0; i <= 14; ++i) corners.push(i / 14, -1, i / 14, 1); const g = gpu = { dots: program(gl, POINTS, POINT), strands: program(gl, STRANDS, STRAND), energy: buffer(gl, energy), usage: buffer(gl, usage), path: buffer(gl, new Float32Array(14)) };
        g.points = layout(gl, [[0, 3, buffer(gl, tower)], [1, 3, buffer(gl, plan)], [2, 1, g.energy], [3, 1, g.usage]]); const c = buffer(gl, new Float32Array(corners)); g.ribbon = layout(gl, [[0, 2, c], [1, 3, g.path, 1, 14, 0], [2, 3, g.path, 1, 14, 3], [3, 3, g.path, 1, 14, 6], [4, 3, g.path, 1, 14, 9], [5, 2, g.path, 1, 14, 12]]);
    }
    function path(i) {
        if (!has(i, ROUTES)) { pathCount = 0; return; } const x = expertsOf(i), w = weightsOf(i), v = []; let top = 1e-6; for (const k of w) top = Math.max(top, k);
        for (let l = 0; l + 1 < store.layers; ++l) for (let r = 0; r < PER; ++r) { const p = (l * EXPERTS + x[l * PER + r]) * 3, q = ((l + 1) * EXPERTS + x[(l + 1) * PER + r]) * 3; v.push(tower[p], tower[p + 1], tower[p + 2], tower[q], tower[q + 1], tower[q + 2], plan[p], plan[p + 1], plan[p + 2], plan[q], plan[q + 1], plan[q + 2], Math.sqrt((w[l * PER + r] + w[(l + 1) * PER + r]) / 2 / top) * (r < 3 ? 1 : 0.55), l); } pathCount = v.length / 14; refill(gl, gpu.path, new Float32Array(v));
    }
    const comparing = () => compare[0] && compare[1] && compare[0] !== compare[1] && store.runs.has(compare[0]) && store.runs.has(compare[1]);
    const totals = () => { const o = new Uint32Array(store.layers * EXPERTS); for (const r of store.runs.values()) for (let k = 0; k < o.length; ++k) o[k] += r.usage[k]; return o; };
    let all = null, allAt = 0;
    function measure(now) {
        if (now - allAt < 250 && all) return; allAt = now; all = totals();
        if (comparing()) { const [p, q] = compare.map(n => store.runs.get(n)), kp = 1 / Math.max(1, p.routed), kq = 1 / Math.max(1, q.routed); for (let k = 0; k < usage.length; ++k) { const d = q.usage[k] * kq - p.usage[k] * kp; usage[k] = Math.sign(d) * Math.sqrt(Math.min(1, Math.abs(d) * 2.2)); } }
        else { let top = 1; for (const v of all) top = Math.max(top, v); for (let k = 0; k < usage.length; ++k) usage[k] = Math.sqrt(all[k] / top); } if (gl) refill(gl, gpu.usage, usage);
        const of = layer < 0 ? all : all.subarray(layer * EXPERTS, (layer + 1) * EXPERTS), sorted = Array.from(of).sort((x, y) => y - x); let sum = 0, acc = 0, count = 0, used = 0; for (const v of sorted) { sum += v; used += v > 0; } while (acc < sum / 2) acc += sorted[count++]; touched.set(sum ? `${n0(used)}` : "–"); half.set(sum ? n0(count) : "–");
        const i = current(); let common = 0; const ok = has(i, ROUTES) && has(i - 1, ROUTES); if (ok) { const x = expertsOf(i), y = expertsOf(i - 1); for (let l = 0; l < store.layers; ++l) { const s = new Set(y.subarray(l * PER, (l + 1) * PER)); for (let r = 0; r < PER; ++r) common += s.has(x[l * PER + r]); } } shared.set(ok ? pct(common / store.layers / PER) : "–");
        const names = [...store.runs.values()].filter(r => r.routed).map(r => `${r.n}:${r.label}`).join("|"); if (names !== wasRuns) { wasRuns = names; for (const [s, k, none] of [[a, 0, "First request…"], [b, 1, "Second request…"]]) { s.replaceChildren(el("option", { value: 0 }, none), ...[...store.runs.values()].filter(r => r.routed).map(r => el("option", { value: r.n }, r.label.length > 34 ? `${r.label.slice(0, 33)}…` : r.label))); s.value = store.runs.has(compare[k]) ? compare[k] : 0; } }
        histogram(of);
    }
    function histogram(of) {
        const { g, w, h } = fit(bars), sums = layer < 0 ? new Uint32Array(EXPERTS) : of; if (layer < 0) for (let k = 0; k < of.length; ++k) sums[k % EXPERTS] += of[k]; const groups = Math.min(128, EXPERTS), v = new Float32Array(groups); for (let e = 0; e < EXPERTS; ++e) v[Math.floor(e * groups / EXPERTS)] += sums[e]; const top = Math.max(1, ...v), step = w / groups;
        for (let k = 0; k < groups; ++k) { const y = v[k] / top * (h - 18); g.fillStyle = color.blue; g.fillRect(k * step, h - 16 - y, Math.max(1, step - 0.7), y); } g.fillStyle = color.faint; g.font = font(11); g.fillText("0", 0, h - 3); g.textAlign = "right"; g.fillText("expert 511", w, h - 3); g.textAlign = "left";
    }
    function nearest(x, y) { if (!matrix) return null; let best = 13 * 13, found = null; const p = flat > 0.5 ? plan : tower; for (let k = 0; k < energy.length; ++k) { const [u, v, q] = project(matrix, p[k * 3], p[k * 3 + 1], p[k * 3 + 2], box.w, box.h); if (q <= 0) continue; const d = (u - x) ** 2 + (v - y) ** 2 - (energy[k] > 0.2 ? 30 : 0); if (d < best) { best = d; found = k; } } return found; }
    const place = k => { const l = Math.floor(k / EXPERTS), block = store.moe[l]; return `Layer ${l} (block ${block}, ${kinds[store.kinds[block]].name})\nExpert ${k % EXPERTS}`; };
    hover(main, (x, y, e) => { if (e.target.closest?.(".controls") || camera.held || !all) return null; const k = nearest(x, y); return k === null ? null : `${place(k)}\nchosen ${n0(all[k])} times`; }, (x, y, e) => { if (e.target.closest(".controls") || camera.moved > 5) return; picked = nearest(x, y); expert(); });
    /// The tokens that chose the expert one clicked on.
    function expert() {
        who.replaceChildren(); if (picked === null) return; const l = Math.floor(picked / EXPERTS), x = picked % EXPERTS, found = []; for (let i = seen() - 1; i >= oldest() && found.length < 40; --i) if (has(i, ROUTES)) { const s = expertsOf(i).subarray(l * PER, (l + 1) * PER), r = s.indexOf(x); if (r >= 0) found.push([i, weightsOf(i)[l * PER + r]]); }
        who.append(el("h2", {}, `Expert ${x}, layer ${l}`), el("p", { class: "note" }, found.length ? "Last tokens that chose it:" : "No token in memory chose it."), el("div", { class: "chips" }, ...found.map(([i, w]) => el("button", { type: "button", title: `weight ${pct(w)}`, onclick: () => open(i) }, shown(word(store.id[i % store.id.length]))))));
    }
    function labels() {
        const { g, w, h } = fit(over); if (!matrix || !store.count) return; g.font = font(11.5); g.textBaseline = "middle";
        if (flat > 0.6) { g.globalAlpha = (flat - 0.6) / 0.4; for (let l = 0; l < store.layers; ++l) { const o = l * EXPERTS * 3, [x, y] = project(matrix, plan[o], plan[o + 1] + 0.085, 0, w, h); g.fillStyle = color.soft; g.fillText(`Layer ${l}`, x + 1, y); g.fillStyle = kinds[store.kinds[store.moe[l]]].color; g.fillRect(x - 8, y - 4, 4, 8); } }
        else if (flat < 0.4) { g.globalAlpha = 1 - flat / 0.4; g.textAlign = "right"; let edge = -1e9; for (let l = 0; l < store.layers; l += 3) { let x = 1e9, y = 0; for (const e of [0, 31, EXPERTS - 32, EXPERTS - 1]) { const o = (l * EXPERTS + e) * 3, q = project(matrix, tower[o], tower[o + 1], tower[o + 2], w, h); if (q[0] < x) [x, y] = q; } if (Math.abs(y - edge) < 13) continue; edge = y; g.fillStyle = color.soft; g.fillText(`layer ${l}`, x - 12, y); } g.textAlign = "left"; }
        g.globalAlpha = 1; if (picked !== null) { const p = flat > 0.5 ? plan : tower, [x, y] = project(matrix, p[picked * 3], p[picked * 3 + 1], p[picked * 3 + 2], w, h); g.strokeStyle = color.text; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, 8, 0, 7); g.stroke(); }
    }
    // --- the words that take the same way as the current one ---
    let mark = null, common = new Map(), common_ = [0, 1], likeAt = -2, likeTo = 0, near = [];
    function alike(now) {
        const i = now, to = seen(); if (i === likeAt && to === likeTo) return; if (i !== likeAt) { common = new Map(); likeAt = i; likeTo = Math.max(oldest(), to - 900); mark = null; } if (!has(i, ROUTES)) { likeTo = to; return; } if (!mark) { mark = new Uint8Array(store.layers * EXPERTS); const x = expertsOf(i); for (let l = 0; l < store.layers; ++l) for (let r = 0; r < PER; ++r) mark[l * EXPERTS + x[l * PER + r]] = 1; }
        for (let j = likeTo; j < to; ++j) if (j !== i && has(j, ROUTES)) { const x = expertsOf(j); let n = 0; for (let l = 0; l < store.layers; ++l) for (let r = 0; r < PER; ++r) n += mark[l * EXPERTS + x[l * PER + r]]; common.set(j, n / store.layers / PER); } likeTo = to; const v = [...common.values()].sort((a, b) => a - b); common_ = [v[v.length >> 1] ?? 0, v[Math.floor(v.length * 0.99)] ?? 1]; near = [...common].filter(([j]) => store.run[j % CAP] === store.run[i % CAP]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    }
    /// A place on the road of the current word: its strongest expert in a layer, among those the other word also takes.
    function step(i, l, other) { if (!matrix || !has(i, ROUTES)) return null; const x = expertsOf(i), y = other === undefined ? null : new Set(expertsOf(other).subarray(l * PER, (l + 1) * PER)), w = weightsOf(i); let best = -1; for (let r = 0; r < PER; ++r) if ((!y || y.has(x[l * PER + r])) && (best < 0 || w[l * PER + r] > w[l * PER + best])) best = r; if (best < 0) return null; const o = (l * EXPERTS + x[l * PER + best]) * 3, p = [0, 1, 2].map(a => tower[o + a] * (1 - flat) + plan[o + a] * flat), [u, v, q] = project(matrix, ...p, box.w, box.h); return q > 0 ? [u, v] : null; }
    return {
        inks: { text: "In orange, the word whose path is drawn. The brighter and heavier another word, the more experts it shares with it.", items: [{ name: "path drawn", color: color.orange }, { name: "same experts", color: color.blue }] }, focus: () => [current()],
        ink(i) { alike(current()); if (i === current()) return [color.orange, 1, 1]; const s = common.get(i); if (s === undefined) return null; const k = clamp((s - common_[0]) / Math.max(0.02, common_[1] - common_[0])); return [mix(color.blue, "#cfe6ff", k * 0.6), 0.1 + 0.9 * k, k]; },
        links() { const i = current(); if (comparing() || !has(i, ROUTES)) return []; alike(i); return [{ i, at: step(i, store.layers - 1), tone: color.orange, key: "now" }, ...near.map(([j], k) => ({ i: j, at: step(i, Math.round(store.layers * [0.75, 0.5, 0.25][k]), j) ?? step(i, Math.round(store.layers * [0.75, 0.5, 0.25][k])), tone: color.blue, k: 0.5, key: `like${k}` }))]; },
        name: "Routes", levels: () => ["routes"], select: () => { drawnPath = -2; }, reset() { energy = null; all = null; picked = null; compare = [0, 0]; wasRuns = ""; who.replaceChildren(); },
        draw(dt, now) {
            if (!store.experts) return; if (!energy || energy.length !== store.layers * EXPERTS) { build(); } empty.hidden = store.count > 0 || !gl; const fade = Math.exp(-dt / 420); for (let k = 0; k < energy.length; ++k) energy[k] *= fade;
            const to = seen(); for (let i = Math.max(done, to - 600, oldest()); i < to; ++i) if (has(i, ROUTES)) { const x = expertsOf(i), w = weightsOf(i); for (let l = 0; l < store.layers; ++l) { let all = 1e-9; for (let r = 0; r < PER; ++r) all += w[l * PER + r]; /* the ten weights do not add up to one */ for (let r = 0; r < PER; ++r) energy[l * EXPERTS + x[l * PER + r]] += 0.25 + 2.5 * w[l * PER + r] / all; } } done = to; measure(now); const i = current();
            title.textContent = comparing() ? "Comparison of two requests" : i >= 0 ? `Path of “${shown(word(store.id[i % store.id.length]))}”` : "No token"; about.textContent = comparing() ? "The colour shows how differently the two requests use each expert." : has(i, ROUTES) ? `Position ${store.pos[i % store.id.length]}. ${PER} experts per layer; the thickness follows their weight.` : i >= 0 ? "The routes of this token were not measured." : "The layers go from bottom to top."; if (!gl) return;
            const key = comparing() ? -1 : i; if (key !== drawnPath) { drawnPath = key; path(key); } const goal = mode === "plan" ? 1 : 0; flat = calm ? goal : flat + (goal - flat) * Math.min(1, dt / 170); if (Math.abs(goal - flat) < 0.002) flat = goal; camera.drift(dt, now, !calm && flat < 0.5);
            box = resize(gl); const wide = Math.max(1, 2.02 / (box.w / box.h)) /* the seven columns must hold in the width */, save = camera.distance; if (flat > 0) camera.distance = save * (1 - flat) + 5.6 * wide * flat; matrix = camera.matrix(box.w / box.h, flat); const close = camera.distance; camera.distance = save;
            gl.clearColor(0.027, 0.039, 0.063, 1); gl.clear(gl.COLOR_BUFFER_BIT); refill(gl, gpu.energy, energy); gl.useProgram(gpu.dots.p); const u = gpu.dots.at; gl.uniformMatrix4fv(u("view"), false, matrix); gl.uniform1f(u("flat_"), flat); gl.uniform1f(u("size"), 38 + flat * 4); gl.uniform1f(u("ratio"), box.r); gl.uniform1f(u("close"), close); gl.uniform1f(u("compare"), comparing() ? 1 : 0); gl.bindVertexArray(gpu.points); gl.drawArrays(gl.POINTS, 0, energy.length);
            if (pathCount) { gl.useProgram(gpu.strands.p); const s = gpu.strands.at; gl.uniformMatrix4fv(s("view"), false, matrix); gl.uniform1f(s("flat_"), flat); gl.uniform1f(s("time"), calm ? 0 : now / 1000); gl.uniform1f(s("ratio"), box.r); gl.uniform1f(s("fade"), known(store.chosen) ? 1 : 0.55); gl.uniform2f(s("screen"), gl.canvas.width / 2, gl.canvas.height / 2); gl.bindVertexArray(gpu.ribbon); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 30, pathCount); } labels();
        },
        table() { const i = current(); if (!has(i, ROUTES)) return null; const x = expertsOf(i), w = weightsOf(i); return { caption: `Experts chosen for “${shown(word(store.id[i % store.id.length]))}”, position ${store.pos[i % store.id.length]}, from strongest to weakest`, head: ["Layer", "Block", ...Array.from({ length: PER }, (_, r) => `${r + 1}`)], rows: store.moe.map((block, l) => [l, block, ...Array.from({ length: PER }, (_, r) => `${x[l * PER + r]} (${pct(w[l * PER + r])})`)]) }; },
    };
}
