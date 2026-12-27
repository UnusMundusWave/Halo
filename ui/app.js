// Author: UnusMundusWave
// Joins the page to C++, the tabs, the ribbon of tokens, and one drawing loop: only the view on screen is drawn, and only its probes run.
import { $, el, hint, n0, n1, nameMemory, pct, shown } from "/base.js";
import { CAP, current, forget, indexOf, known, learnAll, oldest, onCloud, onPaths, onSteps, play, seen, shape, store, word, wordsFrom } from "/store.js";
import * as routes from "/routes.js";
import * as norms from "/norms.js";
import * as activations from "/activations.js";
import * as latent from "/latent.js";
import * as engine from "/engine.js";
import * as comet from "/comet.js";
import * as compass from "/compass.js";
import * as steering from "/steering.js";
import * as well from "/well.js";
import * as loom from "/loom.js";
import * as galaxy from "/galaxy.js";
import * as race from "/race.js";
import * as duel from "/duel.js";
import * as forks from "/forks.js";
import * as districts from "/districts.js";
import * as drafts from "/drafts.js";
import * as strands from "/strands.js";
import * as roads from "/roads.js";
import * as accordion from "/accordion.js";
import { join, onDomains, onStars, onStudy, pushes, sense, wantSky, wantStudy } from "/sense.js";
import * as chat from "/chat.js";
import * as ink from "/ink.js";

const call = name => (...a) => webFront.cppFunction(`halo.${name}`)(...a);
const bridge = Object.fromEntries(["status", "send", "stop", "look", "drafts", "freeze", "words", "record", "study", "sense", "sky", "places", "steer", "stars", "galaxy", "shot", "domains", "districts", "shares", "branch", "roads", "parting", "maps"].map(n => [n, call(n)])); wordsFrom(bridge.words); join(bridge);

// --- one token for every view ---
function open(i) { if (!known(i)) return; store.chosen = i; $("follow").setAttribute("aria-pressed", "false"); talk.mark(store.run[i % CAP], store.pos[i % CAP]); for (const v of views) v.select(); ribbon(true); }
function follow() { store.chosen = -1; $("follow").setAttribute("aria-pressed", "true"); talk.mark(-1, -1); for (const v of views) v.select(); ribbon(true); }
$("follow").addEventListener("click", follow);

// --- views ---
let active = 0, asked = ""; const views = [], tabs = [];
function look() { const v = $("keep").checked ? views.flatMap(x => x.levels()) : views[active].levels(), s = [...new Set(v)].join(","); if (!store.kinds.length || s === asked) return; asked = s; bridge.look(s).then(r => { if (r) problem(r); }).catch(() => { asked = ""; }); }
// the order of the tabs: the machine, then the meaning, then the choice of the words
const MODULES = [routes, norms, activations, latent, engine, comet, compass, steering, well, loom, galaxy, race, forks, districts, drafts, duel, strands, roads, accordion], ORDER = [[0, 13, 18, 1, 2, 4, 14], [10, 3, 5, 6, 7, 9], [8, 11, 16, 15, 12, 17]];
MODULES.forEach((m, k) => { const root = el("div", { class: "view", role: "tabpanel", hidden: true }); $("views").append(root); const v = m.create(root, open, look, bridge); v.root = root; v.attach?.(); views.push(v); tabs.push(el("button", { type: "button", role: "tab", onclick: () => show(k) }, v.name)); });
ORDER.forEach((group, g) => group.forEach((k, i) => { if (g && !i) tabs[k].classList.add("apart"); $("tabs").append(tabs[k]); }));
/// What each view needs from the probes of the model. The study of the directions, the drafts and the domains are asked apart.
const NEEDS = [["routes"], ["norms"], ["units"], ["latent", "words"], [], ["path", "words"], ["path"], ["path"], ["words"], ["attention"], ["path"], ["words"], ["choices"], ["routes"], [], ["path", "words", "choices"], ["path", "words"], ["path", "choices"], [["pushes", "routes"]]], STUDIED = [6, 7, 10, 13], DRAFTS = 14;
const fits = k => NEEDS[k].every(n => [n].flat().some(x => store.probes.has(x))) && (status.meaning || !STUDIED.includes(k)) && (status.drafts > 0 || k !== DRAFTS);
function fit() { tabs.forEach((t, k) => { t.hidden = !fits(k); }); if (!fits(active)) show(ORDER.flat().find(fits)); }
function show(k) { active = k; views.forEach((v, i) => { v.root.hidden = i !== k; tabs[i].setAttribute("aria-selected", i === k); tabs[i].tabIndex = i === k ? 0 : -1; }); hint(); look(); paper(true); }
$("tabs").addEventListener("keydown", e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const o = ORDER.flat().filter(k => !tabs[k].hidden); show(o[(o.indexOf(active) + d + o.length) % o.length]); tabs[active].focus(); } }); $("keep").addEventListener("change", look);
const talk = chat.create(bridge, open, () => { forget(); follow(); }); talk.attach(); const chips = new Map(), links = ink.create(talk, () => chips); views[3].answers(talk.prompt); views[7].again(talk.again);

// --- the same data as a table ---
let paperAt = 0; $("table").addEventListener("click", () => { const on = $("sheet").hidden; $("sheet").hidden = !on; $("table").setAttribute("aria-pressed", on); paper(true); });
function paper(now) { if ($("sheet").hidden || (!now && performance.now() - paperAt < 700)) return; paperAt = performance.now(); const t = store.experts ? views[active].table() : null; $("sheet").replaceChildren(t ? el("table", {}, el("caption", {}, t.caption), el("thead", {}, el("tr", {}, ...t.head.map(x => el("th", {}, x)))), el("tbody", {}, ...t.rows.map(r => el("tr", {}, ...r.map(x => el("td", {}, String(x))))))) : el("p", { class: "note" }, "No measurement yet for this token in this view.")); }

// --- ribbon ---
let drawn = ""; const strip = $("tokens");
function ribbon(now) {
    const chosen = store.chosen, last = known(chosen) ? Math.min(seen() - 1, chosen + 24) : seen() - 1, tag = `${last}:${chosen}`; if (!now && tag === drawn) return; drawn = tag; const out = []; chips.clear(); let waiting = false; for (let i = last; i > last - 70 && i >= oldest(); --i) { const s = i % CAP, w = word(store.id[s]); waiting ||= w === "…"; const b = el("button", { type: "button", role: "option", tabIndex: -1, class: store.pos[s] >= talk.prompt(store.run[s]) ? "answer" : "", title: `position ${store.pos[s]}` }, shown(w)); b.setAttribute("aria-selected", i === chosen); b.dataset.i = i; links.chip(b, i, views[active]); chips.set(i, b); out.push(b); } strip.replaceChildren(...out.reverse()); if (waiting) drawn = "";
}
strip.addEventListener("click", e => { const b = e.target.closest("button"); if (b) open(+b.dataset.i); }); strip.addEventListener("keydown", e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); open(Math.max(oldest(), Math.min(seen() - 1, current() + d))); } else if (e.key === "Escape") follow(); });

// --- state ---
let status = null, linked = false, kinds = "", bad = "";
function problem(t) { bad = t; paint(); }
function paint() {
    const s = $("state"), d = status; let text = "connecting…", wrong = false; if (!linked) { wrong = !!d; text = d ? "disconnected" : "connecting…"; } else if (d) { if (d.error) { text = d.error; wrong = true; } else if (!d.ready) text = d.total ? `loading ${d.done}/${d.total}` : "opening the model…"; else if (bad) { text = bad; wrong = true; } else text = d.busy ? "computing" : "ready"; } s.textContent = text; s.className = wrong ? "bad" : "";
    if (!d) return; $("model").textContent = d.ready && !d.simulated ? [d.model, d.device, ...(d.gib > 0 ? [`${n1(d.gib)} GiB`] : [])].join(" · ") : d.model; $("simulated").hidden = !d.simulated; talk.ready(linked && d.ready); const limit = [...$("drafts").options]; for (const o of limit) o.disabled = +o.value > d.drafts; $("drafts").closest("label").hidden = d.ready && !d.drafts;
}
function onStatus(json) { status = JSON.parse(json); const k = [status.model, ...status.kinds].join(); if (status.ready && k !== kinds) { kinds = k; shape(status); nameMemory(status.memory); talk.chats(status.chats); pushes.gdp.name = status.memory === "GDP" ? "GDP mixer" : status.memory; for (const v of views) v.reset(); fit(); asked = ""; look(); wantSky(); learnAll(); } paint(); }
let headAt = 0; function head(now) { if (now - headAt < 250) return; headAt = now; const r = views[4].speed(); $("rate").textContent = r ? `${n1(r)} t/s` : "–"; const v = store.steps.slice(-80).filter(s => s.speculative), p = v.reduce((a, s) => a + s.read - 1, 0); $("accepted").textContent = p ? pct(v.reduce((a, s) => a + s.kept - 1, 0) / p) : "–"; const i = seen() - 1; $("context").textContent = i >= 0 ? `${n0(store.pos[i % CAP] + 1)} / ${n0(status?.ctx ?? 0)}` : "–"; const lost = []; if (store.lost) lost.push(`${n0(store.lost)} steps not read`); if (store.missed) lost.push(`${n0(store.missed)} updates skipped`); $("losses").textContent = lost.join(", "); }

let before = performance.now(); function loop(now) { const dt = Math.min(100, now - before); before = now; try { play(dt); const on = store.kinds.length > 0; if (on) views[active].draw(dt, now); talk.bare(now); ribbon(); if (on) { const focus = views[active].focus?.() ?? null; talk.trace(focus); talk.fork(views[active].fork?.() ?? null); for (const [i, b] of chips) { b.classList.toggle("read", !!focus && i === focus[0]); b.classList.toggle("written", !!focus && i === (focus[1] ?? -1)); } links.draw(views[active], dt, now); } head(now); paper(); } catch (e) { console.error(e); problem(`view: ${e.message}`); } requestAnimationFrame(loop); }
globalThis.haloPage = { onStatus, onSteps, onCloud, onPaths, onThoughts: (...a) => views[10].onThoughts(...a), onText: (...a) => talk.onText(...a), onEvent: j => { const e = JSON.parse(j); if (e.kind === "study") onStudy(e); else if (e.kind === "stars") onStars(e); else if (e.kind === "domains") onDomains(e); else if (e.kind === "branch") views[12].onBranch(e); else if (e.kind === "roads") views[17].onRoads(e); else if (e.kind === "maps") views[18].onMaps(e); else { talk.onEvent(e); } } };
globalThis.haloView = { store, sense, wantStudy, views, show, open, follow, indexOf, current, seen };   // read by the tests of the page
show(0); requestAnimationFrame(loop);
webFront.reconnect = true; const link = () => { linked = webFront.connection === "connected"; if (linked) { asked = ""; bridge.status().then(onStatus).catch(() => {}); } paint(); }; webFront.onConnectionChange?.(link);
try { await webFront.ready; linked = true; onStatus(await bridge.status()); } catch (e) { problem(`no connection: ${e.message}`); }
