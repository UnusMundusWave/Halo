// Author: UnusMundusWave
// The page itself, in its window, on simulated data.
/* global haloView, until, id, lit, ask, opened */
describe("the Halo page", () => {
    beforeAll(opened);

    it("says that the data are simulated", () => { expect(id("simulated").hidden).toBeFalse(); expect(id("simulated").textContent).toContain("Simulated"); });

    it("shows an answer and links each word to its token", async () => {
        haloView.show(0); await ask("Hello"); await until("measured tokens", () => haloView.seen() > 30); await until("measured word", () => { document.querySelectorAll(".message.assistant i")[3]?.click(); return haloView.store.chosen >= 0; });
        const i = haloView.store.chosen, s = document.querySelectorAll(".message.assistant i")[3]; expect(haloView.store.pos[i % 8192]).toBe(+s.dataset.pos); expect(s.classList.contains("chosen")).toBeTrue(); expect(id("follow").getAttribute("aria-pressed")).toBe("false"); id("follow").click(); expect(haloView.store.chosen).toBe(-1);
    });

    it("draws the routes and lists the tokens of an expert", async () => {
        haloView.show(0); await until("routes", () => haloView.store.runs.size > 0 && [...haloView.store.runs.values()][0].routed > 20); const used = [...haloView.store.runs.values()][0].usage; expect(used.length).toBe(28 * 512); expect(used.reduce((a, b) => a + b, 0) % 280).toBe(0);
        const c = document.querySelector("#views .view:not([hidden]) canvas"); expect(c.getContext("webgl2").getError()).toBe(0);
    });

    for (const [k, name] of [[1, "Norms"], [2, "Activations"], [3, "Latent space"], [4, "Engine"]]) it(`draws the view ${name}`, async () => {
        haloView.show(k); await ask(`Question for ${name}`); await until("path", () => [...document.querySelectorAll("#views .view:not([hidden]) canvas")].some(c => c.getContext("2d") && lit(c) > 500)); expect(id("state").classList.contains("bad")).toBeFalse(); await until("fin", () => !id("send").hidden);
    });

    it("knows every word in advance", async () => { const { learned, word } = await import("/store.js"); await until("vocabulaire", () => learned() === 262144); expect(word(262143)).not.toBe("…"); });

    it("follows the words of each block", async () => { haloView.show(3); await ask("Again"); await until("words", () => haloView.store.lens.size > 5); const l = [...haloView.store.lens.values()][0]; expect(l.ids.length).toBe(400); await until("nuage", () => haloView.store.cloud?.count > 20 && haloView.store.cloud.shares[3] > 0); expect(haloView.store.cloud.shares[3]).toBeGreaterThan(0); await until("fin", () => !id("send").hidden); });

    it("gives the same data as a table", async () => { for (const [k, rows] of [[0, 28], [1, 40], [3, 40]]) { haloView.show(k); await ask("Table"); await until("mesure", () => haloView.views[k].table()); if (id("sheet").hidden) id("table").click(); await until("lignes", () => document.querySelectorAll("#sheet tbody tr").length === rows); id("table").click(); await until("fin", () => !id("send").hidden); } expect(id("sheet").hidden).toBeTrue(); });

    it("stops an answer on demand", async () => { await ask("Long answer"); id("stop").click(); await until("stop", () => !id("send").hidden); expect(document.querySelector(".message.assistant:last-child .foot").textContent).toContain("stopped"); });

    it("counts the losses instead of hiding them", () => { expect(haloView.store.missed).toBeGreaterThanOrEqual(0); expect(id("losses").textContent === "" || /not read|skipped/.test(id("losses").textContent)).toBeTrue(); });
});
