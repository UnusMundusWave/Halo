// Author: UnusMundusWave
// What the page keeps of the measurements: the last tokens in flat arrays, and per run what its experts did. Memory only.
export const CAP = 8192, LENS = 10, THREADS = 8, PUSHES = 14;
/// The shape of the model, given by C++ when it is ready. STREAMS: its residual streams; HEADS: those of its attention.
export let PER = 10, EXPERTS = 512, VOCABULARY = 262144, STREAMS = 3, HEADS = 16, MEM_HEADS = 24, MEM_LINES = 64;
export const store = {
    layers: 28, blocks: 40, kinds: [], units_: [], probes: new Set(), memory: "GDP", meaning: true, count: 0, visible: 0, chosen: -1, missed: 0, lost: 0, last: 0,
    run: new Uint32Array(CAP), pos: new Uint32Array(CAP), id: new Uint32Array(CAP), measured: new Uint8Array(CAP), steered: new Uint8Array(CAP), steering: false, experts: null, weights: null, norms: null,
    runs: new Map(), lens: new Map(), steps: [], units: null, expertUnits: null, gdp: null, kept: null, rain: [], cloud: null, where: new Map(), paths: new Map(), threads: new Map(), choices: new Map(), pushes: new Map(), cycles: [], walked: -1,
};
const words = new Map(), wanted = new Set(); let asking = false, ask = null, ahead = VOCABULARY;
/// Grows each time words arrive: a list drawn before that must be drawn again.
export const learned = () => words.size;
export function wordsFrom(f) { ask = f; }
/// Learns the whole vocabulary in the background: during an answer the views show thousands of new words per second.
export function learnAll() { if (words.size < VOCABULARY) { ahead = 0; fetchWords(); } }
function fetchWords() {
    if (asking || !ask) return; asking = true;
    queueMicrotask(async () => {
        try {
            for (;;) { // the words on screen first, then the next slice of the vocabulary
                const ids = [...wanted].slice(0, 4096); for (const i of ids) wanted.delete(i); while (ids.length < 4096 && ahead < VOCABULARY) { if (!words.has(ahead)) ids.push(ahead); ++ahead; }
                if (!ids.length) break; const t = await ask(Uint32Array.from(ids)); ids.forEach((i, k) => words.set(i, t[k]));
            }
        } catch { /* the bridge is gone: the words will be asked again */ } asking = false;
    });
}
/// Text of a token; "…" until it comes from C++.
export function word(id) { const w = words.get(id); if (w !== undefined) return w; if (!(id >= 0 && id < VOCABULARY)) return "…"; /* no token yet */ wanted.add(id); fetchWords(); return "…"; }

/// `d`: the state of the program, once the model is loaded.
export function shape(d) {
    const kinds = d.kinds; PER = d.chosen; EXPERTS = d.experts; VOCABULARY = d.words; STREAMS = d.streams; HEADS = d.heads; MEM_HEADS = d.memoryHeads || 24; MEM_LINES = d.memoryLines || 64; store.memory = d.memory || "memory"; store.units_ = d.units; store.probes = new Set(d.probes.split(",")); store.meaning = d.meaning; words.clear(); wanted.clear();
    store.kinds = kinds; store.blocks = kinds.length; store.moe = kinds.flatMap((k, i) => k < 2 ? [i] : []); store.layers = store.moe.length;
    store.experts = new Uint16Array(CAP * store.layers * PER).fill(0xffff); store.weights = new Float32Array(CAP * store.layers * PER); store.norms = new Float32Array(CAP * store.blocks * (STREAMS + 1)); forget();
}
export function forget() { Object.assign(store, { count: 0, visible: 0, chosen: -1, units: null, expertUnits: null, gdp: null, kept: null, cloud: null, walked: -1 }); store.paths.clear(); store.threads.clear(); store.choices.clear(); store.pushes.clear(); store.cycles.length = 0; store.runs.clear(); store.lens.clear(); store.where.clear(); store.steps.length = store.rain.length = 0; }
export const slot = i => i % CAP;
/// Index of the first token still kept.
export const oldest = () => Math.max(0, store.count - CAP);
export const known = i => i >= oldest() && i < store.count;
const key = (run, pos) => run * 0x100000 + pos;
export const indexOf = (run, pos) => { const i = store.where.get(key(run, pos)); return i !== undefined && known(i) ? i : -1; };
export function runOf(n) { let r = store.runs.get(n); if (!r) { r = { n, label: `request ${n}`, tokens: 0, routed: 0, prompt: 0, usage: new Uint32Array(store.layers * EXPERTS) }; store.runs.set(n, r); } return r; }
/// The token every view shows: the one chosen, else the last one played.
export const seen = () => Math.floor(store.visible);
export const current = () => known(store.chosen) ? store.chosen : seen() - 1;
export const expertsOf = i => store.experts.subarray(slot(i) * store.layers * PER, (slot(i) + 1) * store.layers * PER);
export const weightsOf = i => store.weights.subarray(slot(i) * store.layers * PER, (slot(i) + 1) * store.layers * PER);
export const normsOf = i => store.norms.subarray(slot(i) * store.blocks * (STREAMS + 1), (slot(i) + 1) * store.blocks * (STREAMS + 1));
export const ROUTES = 1, NORMS = 2;
export const has = (i, what) => known(i) && (store.measured[slot(i)] & what) !== 0;

export function onSteps(head, tokens, steps, experts, weights, norms, stages, times, unitIds, unitValues, expertUnitIds, expertUnitValues, gdp, kept, choiceTokens, choiceIds, choiceValues, refused, lensTokens, lensIds, lensValues, pushTokens, pushIds, pushValues) {
    const [number, lost, layers, blocks, n, m] = head; if (!store.experts || layers !== store.layers || blocks !== store.blocks) return;
    if (store.last && number > store.last + 1) store.missed += number - store.last - 1; store.last = number; store.lost = lost; const e = layers * PER, b = blocks * (STREAMS + 1);
    for (let k = 0; k < n; ++k) {
        const i = store.count++, s = slot(i), run = tokens[k * 3], pos = tokens[k * 3 + 1]; store.where.delete(key(store.run[s], store.pos[s])); store.run[s] = run; store.pos[s] = pos; store.id[s] = tokens[k * 3 + 2]; store.steered[s] = store.steering ? 1 : 0; store.where.set(key(run, pos), i); store.lens.delete(i - CAP);
        store.experts.set(experts.subarray(k * e, (k + 1) * e), s * e); store.weights.set(weights.subarray(k * e, (k + 1) * e), s * e); store.norms.set(norms.subarray(k * b, (k + 1) * b), s * b);
        const routed = e > 0 && experts[k * e] !== 0xffff, r = runOf(run); store.measured[s] = (routed ? ROUTES : 0) | (norms[k * b + STREAMS] > 0 ? NORMS : 0); ++r.tokens; if (routed) { ++r.routed; for (let l = 0; l < layers; ++l) for (let j = 0; j < PER; ++j) ++r.usage[l * EXPERTS + experts[(k * layers + l) * PER + j]]; }
    }
    const w = stages.length, now = performance.now(); for (let k = 0; k < m; ++k) { const o = k * 9; store.steps.push({ run: steps[o], pos: steps[o + 1], read: steps[o + 2], kept: steps[o + 3], speculative: steps[o + 4] === 1, rows: steps.slice(o + 5, o + 9), stages, times: times.slice(k * w, (k + 1) * w), at: now }); } if (store.steps.length > 1200) store.steps.splice(0, store.steps.length - 1200);
    const last = store.count - 1; if (unitIds.length) { store.units = { token: last, ids: unitIds, values: unitValues }; store.rain.push(store.units); if (store.rain.length > 400) store.rain.shift(); } if (expertUnitIds.length) store.expertUnits = { token: last, ids: expertUnitIds, values: expertUnitValues };
    if (gdp.length) store.gdp = { token: last, values: gdp }; store.kept = kept.length ? { token: last, positions: kept } : null;
    for (let k = 0; k < choiceTokens.length / 2; ++k) { const i = indexOf(choiceTokens[k * 2], choiceTokens[k * 2 + 1]); if (i >= 0) store.choices.set(i, { ids: choiceIds.slice(k * LENS, (k + 1) * LENS), values: choiceValues.slice(k * LENS, (k + 1) * LENS) }); } while (store.choices.size > 6000) store.choices.delete(store.choices.keys().next().value);
    for (let k = 0; k < m; ++k) { const o = k * 9; if (steps[o + 4] !== 1) continue; const no = []; for (let q = 0; q < refused.length; q += 3) if (refused[q] === k) no.push(refused[q + 2]); store.cycles.push({ run: steps[o], pos: steps[o + 1], read: steps[o + 2], kept: steps[o + 3], refused: no, ms: times.slice(k * w, (k + 1) * w).reduce((a, x) => a + x, 0), at: now }); } if (store.cycles.length > 1500) store.cycles.splice(0, store.cycles.length - 1500);
    for (let k = 0; k < lensTokens.length / 2; ++k) { const i = indexOf(lensTokens[k * 2], lensTokens[k * 2 + 1]), z = blocks * LENS; if (i >= 0) store.lens.set(i, { ids: lensIds.slice(k * z, (k + 1) * z), values: lensValues.slice(k * z, (k + 1) * z) }); } while (store.lens.size > 3000) store.lens.delete(store.lens.keys().next().value);
    for (let k = 0; k < pushTokens.length / 2; ++k) { const i = indexOf(pushTokens[k * 2], pushTokens[k * 2 + 1]), z = blocks * PUSHES, y = blocks * (PUSHES + 1); if (i >= 0) store.pushes.set(i, { ids: pushIds.slice(k * z, (k + 1) * z), values: pushValues.slice(k * y, (k + 1) * y) }); } while (store.pushes.size > 3000) store.pushes.delete(store.pushes.keys().next().value); if (late.length) settle();
}
export function onCloud(head, tokens, points, shares) { store.cloud = { version: head[0], block: head[1], frozen: head[2] === 1, tokens, points, shares, count: tokens.length / 3 }; }
/// Steps arrive in another message than their tokens: what comes first waits for the other in `late`.
const late = [];
export function onPaths(head, tokens, jumps, comet, own, share, goals, places, pulls, needles, field, threadTokens, sources, threads) {
    const [, blocks, n, m] = head, z = blocks * 6, q = blocks * 4; for (let k = 0; k < n; ++k) late.push([store.paths, tokens[k * 2], tokens[k * 2 + 1], { blocks, jumps: jumps.slice(k * blocks * 2, (k + 1) * blocks * 2), comet: comet.slice(k * z, (k + 1) * z), own: own.slice(k * z, (k + 1) * z), share: share[k], goals: goals.slice(k * LENS, (k + 1) * LENS), places: places.slice(k * LENS * 3, (k + 1) * LENS * 3), pulls: pulls.slice(k * LENS * blocks * 2, (k + 1) * LENS * blocks * 2), needles: needles.length === n * q ? needles.slice(k * q, (k + 1) * q) : null, field: field.length === n * blocks * 2 ? field.slice(k * blocks * 2, (k + 1) * blocks * 2) : null }]);
    for (let k = 0; k < m; ++k) late.push([store.threads, threadTokens[k * 3], threadTokens[k * 3 + 1], { block: threadTokens[k * 3 + 2], sources: sources.slice(k * HEADS * THREADS, (k + 1) * HEADS * THREADS), values: threads.slice(k * HEADS * THREADS * 4, (k + 1) * HEADS * THREADS * 4) }]); settle();
}
function settle() { for (let k = 0; k < late.length;) { const [to, run, pos, v] = late[k], i = indexOf(run, pos); if (i < 0) { ++k; continue; } to.set(i, v); if (to === store.paths) store.walked = Math.max(store.walked, i); late.splice(k, 1); } if (late.length > 64) late.splice(0, late.length - 64); for (const m of [store.paths, store.threads]) while (m.size > 1500) m.delete(m.keys().next().value); }
/// Place of a token in its cycle: 0 when the model always computes it, 1 and more when it was guessed and accepted; undefined without drafts.
let rolls = new Map(), rolled = null; export function guess(i) { const c = store.cycles.at(-1); if (c !== rolled) { rolled = c; rolls = new Map(); for (const x of store.cycles) for (let k = 0; k < x.kept; ++k) rolls.set(key(x.run, x.pos + k), k); } return known(i) ? rolls.get(key(store.run[i % CAP], store.pos[i % CAP])) : undefined; }
/// How open the choice after a token was: the number of words really competing, 1 when the model has no doubt. Computed on the ten likeliest words.
export function openness(c) { let s = 0, e = 0; for (const v of c.values) s += Math.exp(v); for (const v of c.values) { const p = Math.exp(v) / s; if (p > 1e-9) e -= p * Math.log(p); } return Math.exp(e); }
/// The measured token a view shows: the one chosen, or the nearest measured one before it (a cycle with drafts measures its first token only).
export function measured(map) { let i = current(); for (let k = 0; k < 6 && i >= 0; ++k, --i) if (map.has(i)) return i; return -1; }
/// During an answer a token comes every 50 ms or so. An animation keeps its token for `time` ms, long enough to be seen whole, then jumps to the last one measured.
export const live = () => store.chosen < 0 && document.body.classList.contains("busy");
export const followed = (map, token, clock, time) => live() && clock < time && map.has(token) && known(token) ? token : measured(map);
/// Messages bring several tokens at once; they are played one after the other over about 90 ms, so the eye follows them.
export function play(dt) { const left = store.count - store.visible; if (left <= 0) return; store.visible = Math.min(store.count, store.visible + Math.max(left > 400 ? left * 0.1 : 0, left * Math.min(1, dt / 90), 0.12)); if (store.count - store.visible < 0.02) store.visible = store.count; }
