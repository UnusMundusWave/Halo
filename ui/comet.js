// Author: UnusMundusWave
// View "Comet". The state of one token travels from block to block; each half block pushes it aside. The stars are words, placed by the direction that makes the model say them.
import { calm, choice, color, el, fit, font, hover, legend, n0, n3, pct, shown, ticks } from "/base.js";
import { Camera, Scene, start } from "/gl.js";
import { CAP, LENS, VOCABULARY, followed, indexOf, known, learned, live, measured, store, word } from "/store.js";
import { along, free, hues, label, light, pushOf, pushes, pushesOf, sense, wantSky, white } from "/sense.js";
import { after, as, clamp, keep, spot } from "/ink.js";

export function create(root, open) {
    const causes = el("div", { class: "controls low" }), main = el("div", { class: "plot" }), canvas = el("canvas"), over = el("canvas", { class: "over" }), empty = el("div", { class: "empty" }, "Send a message: each token will launch a comet through the blocks."), side = el("aside", { class: "side" });
    let own = false, shownToken = -1, clock = 0, scale = 0, spread = 0; const past = []; const flip = v => { own = v === "own"; scale = 0; past.length = 0; say(); }, pick = choice([["common", "Shared axes"], ["own", "Token's own axes"]], "common", flip), replay = el("button", { type: "button", onclick: () => { clock = 0; } }, "Replay");
    main.append(canvas, over, el("div", { class: "controls" }, pick, replay), empty, causes); root.append(main, side); root.classList.add("with-side");
    const title = el("h2"), about = el("p", { class: "note" }), list = el("ol", { class: "words" }), bars = el("canvas", { style: "height:270px" }), read = el("p", { class: "note" }); side.append(el("div", {}, title, about), list, el("h2", {}, "Push of each half block"), bars, el("h2", {}, "How to read this view"), read);
    const say = () => { read.textContent = own ? "The axes follow this token: they are the three along which its state moves most. The stars are the ten likeliest words, in their true direction." : "The axes are fixed and shared by all texts. They come from the words of the study. A star sits in the direction that makes the model say its word: the closer the comet, the likelier the word."; read.textContent += " During an answer the tokens come faster than the eye: the view follows one to the end, then jumps to the last one measured."; }; say();
    const camera = new Camera(0.6, 0.3, 4.4); camera.attach(main); const gl = start(canvas), scene = gl && new Scene(gl); if (!gl) empty.textContent = "This browser has no WebGL2. The “Table” button gives the pushes.";
    const TIME = calm ? 1 : 2600, QUICK = calm ? 1 : 1000, points = p => own ? p.own : p.comet; let rows = [], spots = [], headed = null, usualAt = -1, means = null; const sorts = Object.values(pushes);
    const radius = (v, n) => { let s = 0; for (let k = 0; k < n; ++k) s = Math.max(s, Math.hypot(v[k * 3], v[k * 3 + 1], v[k * 3 + 2])); return s; };

    /// Scale of the pushes: the first blocks of the real model push several times harder than all the others.
    const usual = p => { const v = [...p.jumps].slice(1).sort((a, b) => a - b); return Math.max(1e-9, v[Math.floor(v.length * 0.95)]); };
    /// Which kind of half block pushed a token harder than it pushes the others.
    const work = keep(i => { const p = store.paths.get(i); if (!p) return null; const s = [0, 0, 0, 0]; for (let k = 1; k < p.blocks * 2; ++k) s[sorts.indexOf(pushOf(k))] += p.jumps[k]; return s; });
    function ink(i) {
        const s = work(i); if (!s) return null; if (store.walked - usualAt > 24 || store.walked < usualAt || !means) { usualAt = store.walked; means = [0, 0, 0, 0]; for (const j of store.paths.keys()) work(j)?.forEach((x, q) => { means[q] += x; }); means = means.map(x => x / Math.max(1, store.paths.size)); }
        const r = s.map((x, q) => means[q] > 0 ? x / means[q] : 0), top = r.indexOf(Math.max(...r)), k = clamp((r[top] - 1) / 0.35); return [sorts[top].color, 0.3 + 0.7 * k, k];
    }
    function comet(p, head, k, tail = 1) {
        const v = points(p), n = p.blocks * 2, at = t => along(v, 0, n, t).map(x => x * scale), pieces = Math.max(2, Math.round(head * 260)); let a = at(0);
        for (let i = 1; i <= pieces; ++i) { const t = i / pieces * head, b = at(t), fresh = Math.exp(-(head - t) * 5.5 / tail), tone = light(pushOf(Math.min(n - 1, Math.round(t * (n - 1)))).color); scene.beam(a, b, 1.6 + 5 * fresh, tone, k * (0.16 + 0.9 * fresh)); a = b; }
        return a;
    }
    function jets(p, head, k) { // each half block lights a thruster on the side it pushes from
        const v = points(p), n = p.blocks * 2, now = head * (n - 1); const most = usual(p);
        for (let i = 1; i < n; ++i) { if (i > now + 0.5) break; const age = Math.max(0, now - i), glow = Math.exp(-age * 0.55) + 0.1, a = [0, 1, 2].map(c => v[(i - 1) * 3 + c] * scale), d = [0, 1, 2].map(c => (v[i * 3 + c] - v[(i - 1) * 3 + c]) * scale), l = Math.hypot(...d) || 1, s = (0.05 + 0.3 * Math.min(1.5, p.jumps[i] / most)) / l, tone = light(pushOf(i).color); scene.beam(a, a.map((x, c) => x - d[c] * s), 7, tone, k * glow * 0.9, 0, 1); }
    }
    function draw(dt, now) {
        wantSky(); const i = followed(store.paths, shownToken, clock, QUICK + 350), p = store.paths.get(i); empty.hidden = !!p || !gl; headed = null; if (!gl) return;
        if (i !== shownToken) { if (shownToken >= 0 && store.paths.has(shownToken)) { past.push({ i: shownToken, at: now }); if (past.length > 3) past.shift(); } shownToken = i; clock = 0; } clock = Math.min(clock + dt, TIME + 2500); const head = Math.min(1, clock / (live() ? QUICK : TIME));
        camera.drift(dt, now, !calm); scene.begin(r => camera.matrix(r), camera.home[2]); const o = fit(over), g = o.g; spots = []; const sky = sense.sky;
        if (p) { const want = 1.25 / Math.max(1e-6, own ? radius(p.own, p.blocks * 2) : radius(p.comet, p.blocks * 2)); scale = scale ? scale + (want - scale) * Math.min(1, dt / 500) : want; }
        for (let k = 0; k < 260; ++k) { const a = k * 2.399963, z = 1 - (k + 0.5) / 130, q = Math.sqrt(1 - z * z); scene.dot([9 * q * Math.cos(a), 9 * z, 9 * q * Math.sin(a)], 5, white, 0.1 + 0.1 * Math.sin(now * 0.001 + k), 1); } const boxes = [];
        if (!own && sky?.ids.length) { spread ||= 1.35 / Math.max(1e-6, radius(sky.points, sky.ids.length)); sky.ids.forEach((id, k) => { const q = [0, 1, 2].map(a => sky.points[k * 3 + a] * spread); scene.dot(q, 15, hues[sky.groups[k]], 0.55); spots.push([q, id, sky.groups[k]]); }); }
        if (own && p) { const last = p.goals; let far = 1e-6; for (let k = 0; k < LENS; ++k) far = Math.max(far, Math.hypot(...[0, 1, 2].map(a => p.places[k * 3 + a]))); const l = store.lens.get(i); for (let k = 0; k < LENS; ++k) { if (last[k] >= VOCABULARY) break; const q = [0, 1, 2].map(a => p.places[k * 3 + a] / far * 1.5), prob = l ? Math.exp(l.values[(p.blocks - 1) * LENS + k]) : 0.1; scene.dot(q, 14 + 44 * Math.sqrt(prob), light(color.magenta), 0.5 + 0.6 * prob); spots.push([q, last[k], -1, prob]); } }
        for (const x of past) { const q = store.paths.get(x.i), age = (now - x.at) / 5000; if (q && age < 1 && x.i !== i) comet(q, 1, 0.14 * (1 - age), 6); }
        if (p) {
            jets(p, head, 1); const tip = comet(p, head, 1); headed = { p: tip, head, tone: pushOf(Math.min(p.blocks * 2 - 1, Math.round(head * (p.blocks * 2 - 1)))).color, late: clock - (live() ? QUICK : TIME) }; const pulse = 1 + 0.12 * Math.sin(now * 0.012); scene.dot(tip, 58 * pulse, white, 0.9); scene.dot(tip, 120 * pulse, light(pushOf(Math.min(p.blocks * 2 - 1, Math.round(head * (p.blocks * 2 - 1)))).color), 0.5, 0); scene.end();
            const v = points(p), n = p.blocks * 2; for (const b of ticks(p.blocks)) { const [x, y, q] = scene.on([0, 1, 2].map(a => v[(b * 2 + 1) * 3 + a] * scale)); if (q > 0 && b / p.blocks <= head) { g.fillStyle = color.soft; g.beginPath(); g.arc(x, y, 2.5, 0, 7); g.fill(); g.font = font(11.5); g.fillText(`block ${b}`, x + 7, y - 6); } }
            const [x, y, q] = scene.on(tip), l = store.lens.get(i), b = Math.min(p.blocks - 1, Math.floor(head * n / 2)), id = l?.ids[b * LENS]; if (q > 0) boxes.push(label(g, id === undefined ? shown(word(store.id[i % CAP])) : `“${shown(word(id))}”`, x + 18, y - 14, { size: 16, mark: headed.tone }));
        } else scene.end();
        const mark = spots.map(([q, id, f, prob]) => [scene.on(q), id, f, prob]).filter(s => s[0][2] > 0).sort((a, b) => a[0][2] - b[0][2]); let most = 0; for (const [[x, y], id, f] of mark) { const t = shown(word(id)).trim(); g.font = font(12); const w = g.measureText(t).width; if (most < 46 && free(boxes, x + 8, y - 9, w + 8, 17)) { ++most; g.fillStyle = color.soft; g.fillText(t, x + 10, y + 4); } } spots = mark;
        panel(i, p, head);
    }
    let key = ""; function panel(i, p, head) {
        const l = store.lens.get(i), k = `${i}:${!!l}:${learned()}`; if (k !== key) { key = k; title.textContent = p ? `After “${shown(word(store.id[i % CAP]))}”` : "No token"; list.replaceChildren(...(l ? [0, 1, 2, 3, 4].map(q => { const x = (store.blocks - 1) * LENS + q; return el("li", {}, el("span", {}, shown(word(l.ids[x]))), el("b", {}, pct(Math.exp(l.values[x])))); }) : [])); }
        if (!p) { about.textContent = ""; return; } about.textContent = own ? `These three axes show ${pct(p.share)} of the path, position ${n0(store.pos[i % CAP])}.` : `Position ${n0(store.pos[i % CAP])}. The axes show ${pct(sense.sky?.share ?? 0)} of the spread between the words of the study.`;
        const { g, w, h } = fit(bars), n = p.blocks * 2; const most = usual(p), step = (h - 18) / p.blocks, x0 = 24; rows = []; for (let b = 0; b < p.blocks; ++b) { const y = h - 14 - (b + 1) * step; for (const half of [0, 1]) { const q = b * 2 + half, v = p.jumps[q]; if (q === 0 || v <= 0) continue; const on = q <= head * (n - 1); g.globalAlpha = on ? 1 : 0.25; g.fillStyle = pushOf(q).color; const long = Math.min(1, v / most); g.fillRect(x0, y + half * step / 2, (w - x0 - 12) * long, Math.max(1, step / 2 - 0.5)); if (v > most) { g.fillStyle = color.text; g.fillRect(w - 10, y + half * step / 2, 6, Math.max(1, step / 2 - 0.5)); } /* longer than the scale: said by a white end */ rows.push([y + half * step / 2, step / 2, q, v]); } g.globalAlpha = 1; if (b % 10 === 0 || b === p.blocks - 1) { g.fillStyle = color.faint; g.font = font(11); g.fillText(b, 0, y + step); } }
    }
    hover(bars, (x, y) => { const r = rows.find(r => y >= r[0] && y < r[0] + r[1]); return r ? `Block ${r[2] >> 1}, ${pushOf(r[2]).name}\nlength of the push: ${n3(r[3])}` : null; });
    hover(main, (x, y) => { if (camera.held) return null; let best = 18 * 18, f = null; for (const s of spots) { const d = (s[0][0] - x) ** 2 + (s[0][1] - y) ** 2; if (d < best) { best = d; f = s; } } return f ? `“${shown(word(f[1]))}”${f[3] ? ` : ${pct(f[3])}` : ""}${f[2] >= 0 && sense.study ? `\n${sense.study.groups[f[2]] ?? "axes of the compass"}` : ""}` : null; });
    /// A thread takes the word read into the scene; at the end of the flight, the word written comes back to the text.
    function links() {
        if (!headed) return []; const { p, head, tone, late } = headed, at = spot(scene, p), j = after(shownToken); if (head < 1 || j < 0) return [{ i: shownToken, at, tone, key: "now" }]; return [{ i: j, at, tone: color.orange, key: "out", dir: -1, fly: { text: shown(word(store.id[j % CAP])).trim() || "␣", t: late / (live() ? 340 : 800) } }];
    }
    return { name: "Comet", ink, links, inks: { text: "The colour of a word is the kind of computation that pushed its state harder than usual. The stronger the colour, the larger the difference.", get items() { return pushesOf(); } }, focus: () => [shownToken, after(shownToken)], levels: () => ["path", "words"], select() { clock = 0; shownToken = -1; }, reset() { causes.replaceChildren(legend(pushesOf())); past.length = 0; shownToken = -1; key = ""; }, draw,
        table() { const i = measured(store.paths), p = store.paths.get(i); return p ? { caption: `Length of each push for “${shown(word(store.id[i % CAP]))}”`, head: ["Block", "Mixer", "Push", "Then", "Push"], rows: store.kinds.map((_, b) => [b, pushOf(b * 2).name, n3(p.jumps[b * 2]), pushOf(b * 2 + 1).name, n3(p.jumps[b * 2 + 1])]) } : null; } };
}
