// Author: UnusMundusWave
// The page on the shapes of other architectures: which views it offers, and what they draw.
/* global haloView, until, id, lit, ask, opened */
const NAMES = ["Routes", "Norms", "Activations", "Latent space", "Engine", "Comet", "Compass", "Steering", "Well", "Tapestry", "Galaxy", "Race", "Crossroads", "Districts", "Drafts", "Duel", "Strands", "Two roads", "Accordion"];
const SHAPES = { 12: { blocks: 12, heads: 12, streams: 1, chosen: 0, layers: 0, offered: [1, 2, 3, 4, 5, 8, 9, 11, 12, 15, 16, 17, 18] }, 48: { blocks: 48, heads: 24, streams: 4, chosen: 10, layers: 48, offered: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] } };
describe("the page on another architecture", () => {
    let shape, tabs, errors = []; const store = () => haloView.store, view = () => document.querySelector("#views .view:not([hidden])");
    beforeAll(async () => { addEventListener("error", e => errors.push(e.message)); await opened(); shape = SHAPES[store().blocks]; tabs = [...document.querySelectorAll("#tabs button")]; if (store().meaning) { haloView.wantStudy(); await until("the study", () => haloView.sense.state === "done", 30000); } });

    it("offers only the views this model can fill", () => { expect(shape).toBeDefined(); const offered = tabs.filter(t => !t.hidden).map(t => t.textContent.trim()); expect(offered.length).toBe(shape.offered.length); for (const k of shape.offered) expect(offered.some(t => t.includes(NAMES[k]))).withContext(NAMES[k]).toBeTrue(); expect(view()).not.toBeNull(); });

    it("reads the sizes of the model", async () => { const m = await import("/store.js"); expect([m.HEADS, m.STREAMS, m.PER, store().layers]).toEqual([shape.heads, shape.streams, shape.chosen, shape.layers]); });

    it("asks a model that only goes on with a text for a beginning, and starts it with some chance", () => {
        const talks = shape.blocks !== 12; expect(id("temperature").value).toBe(talks ? "0" : "0.8"); expect(id("messages").textContent.includes("goes on with a text")).toBe(!talks); expect(document.querySelectorAll("#messages .hint button").length).toBe(3);
    });

    for (let k = 0; k < NAMES.length; ++k) it(`fills the view ${NAMES[k]}, or does not offer it`, async () => {
        if (!shape.offered.includes(k)) { expect(tabs.filter(t => t.textContent.includes(NAMES[k])).every(t => t.hidden)).toBeTrue(); return; }
        errors = []; haloView.show(k); if (k === 10) await until("the galaxy", () => haloView.sense.galaxy, 30000); await ask(`Question for ${NAMES[k]}`); await until("the end of the answer", () => !id("send").hidden, 30000); await until("something drawn", () => [...view().querySelectorAll("canvas")].some(c => { const g = c.getContext("webgl2") ?? null; return !g && lit(c) > 200; }));
        id("table").click(); await until("the table", () => document.querySelectorAll("#sheet tbody tr").length > 3); const cells = [...document.querySelectorAll("#sheet td, #sheet th")].map(c => c.textContent); expect(cells.filter(t => /undefined|NaN|null/.test(t))).toEqual([]); id("table").click();
        expect(view().innerText).not.toMatch(/undefined|NaN|GDP|Run the study/); const parts = [...view().querySelectorAll(":scope > section")].filter(s => !s.hidden).map(s => s.getBoundingClientRect().bottom), end = view().getBoundingClientRect().bottom; if (parts.length) expect(Math.max(...parts)).toBeCloseTo(end, -1); for (const c of view().querySelectorAll("canvas")) { const g = c.getContext("webgl2"); if (g) expect(g.getError()).toBe(0); } expect(errors).toEqual([]);
    });

    it("gives the norm of the state after every block, whatever the number of streams", async () => {
        const { normsOf, seen, STREAMS } = await import("/store.js"); haloView.show(1); await ask("Norms"); await until("the end of the answer", () => !id("send").hidden, 30000); const v = normsOf(seen() - 1); expect(v.length).toBe(shape.blocks * (STREAMS + 1)); for (let b = 0; b < shape.blocks; ++b) expect(v[b * (STREAMS + 1) + STREAMS]).toBeCloseTo(v[b * (STREAMS + 1)] * 78, 1);
    });
});
