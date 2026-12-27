// Author: UnusMundusWave
// The views of meaning and of the choice of the words, on simulated data.
/* global haloView, until, id, lit, ask, opened */
describe("the views of the Halo page", () => {
    beforeAll(opened);

    it("runs the study of meaning once and says so", async () => { haloView.show(10); expect(document.querySelector(".atlas .gate").hidden).toBeFalse(); document.querySelector(".atlas .gate button").click(); await until("study", () => haloView.sense.state === "done"); await until("liste", () => document.querySelectorAll(".fifty button").length === 65); expect(haloView.sense.study.simulated).toBeTrue(); await until("panel removed", () => document.querySelector(".atlas .gate").hidden); });

    for (const [k, name] of [[5, "Comet"], [6, "Compass"], [7, "Steering"], [8, "Well"], [9, "Tapestry"], [10, "Galaxy"]]) it(`draws the view ${name}`, async () => {
        haloView.show(k); await ask(`Question for ${name}`); const store = haloView.store; if (k < 10) await until("mesure", () => (k === 8 ? store.lens : k === 9 ? store.threads : store.paths).size > 5); await until("labels", () => [...document.querySelectorAll("#views .view:not([hidden]) canvas.over")].some(c => lit(c) > 300));
        for (const o of document.querySelectorAll("#views .view:not([hidden]) canvas.over")) { const g = o.previousElementSibling?.getContext?.("webgl2"); if (g) expect(g.getError()).toBe(0); } expect(id("state").classList.contains("bad")).toBeFalse(); id("table").click(); await until("tableau", () => document.querySelectorAll("#sheet tbody tr").length > 3); id("table").click(); await until("fin", () => !id("send").hidden);
    });

    it("steers the answers, says so, and goes back to zero", async () => { haloView.show(7); const s = document.querySelector(".knobs input"); s.value = 2; s.dispatchEvent(new Event("input")); await until("strength received", () => haloView.sense.strengths[0] === 2); await ask("With current"); const store = haloView.store; await until("marked tokens", () => store.steered[(store.count - 1) % 8192] === 1); await until("fin", () => !id("send").hidden); s.value = 0; s.dispatchEvent(new Event("input")); await until("back to zero", () => haloView.sense.strengths[0] === 0); });

    it("applies the current before asking the question again", async () => {
        haloView.show(7); const store = haloView.store, s = document.querySelector(".knobs input"), from = store.count; s.value = 1.5; s.dispatchEvent(new Event("input")); [...document.querySelectorAll("#views .view:not([hidden]) button")].find(b => b.textContent === "Ask the last question again").click();
        await until("answer", () => store.count > from + 10); for (let i = from; i < from + 10; ++i) expect(store.steered[i % 8192]).toBe(1); await until("fin", () => !id("send").hidden); s.value = 0; s.dispatchEvent(new Event("input")); await until("back to zero", () => haloView.sense.strengths[0] === 0 && !store.steering);
    });

    it("keeps a token long enough to show it, then jumps to the last one", async () => {
        const { followed, live, measured, store } = await import("/store.js"); haloView.show(5); haloView.follow(); await ask("A long answer"); await until("mesures", () => live() && store.paths.size > 30); const old = [...store.paths.keys()].at(-20);
        expect(followed(store.paths, old, 100, 1000)).toBe(old); expect(followed(store.paths, old, 1001, 1000)).toBe(measured(store.paths)); await until("fin", () => !id("send").hidden); expect(followed(store.paths, old, 100, 1000)).toBe(measured(store.paths));
    });

    it("turns the galaxy from one view to another and draws an analogy at its true distances", async () => {
        const v = haloView.views[10]; haloView.show(10); const dist = (a, b) => Math.hypot(...a.at.map((x, i) => x - b.at[i])); await v.choose(3, 10); await until("the turn is over", () => v.seen().mix === 1); const s = v.seen(), [a, b, c, p, d] = s.view.own; expect(s.to.length).toBe(s.words.length * 4); expect(Math.abs(dist(a, b) - dist(p, c))).toBeLessThan(1e-3); expect(d.word).toBeGreaterThanOrEqual(0); expect(s.view.second).toBeGreaterThan(0);
        await v.choose(1, 1); expect(v.seen().view.second).toBe(12); await v.choose(2, 0); expect(haloView.sense.galaxy.relations[0].cosine).toBeGreaterThan(haloView.sense.galaxy.relations[0].mixed);
    });

    it("shows the state of the model among the words, during an answer", async () => { const v = haloView.views[10]; haloView.show(10); await v.choose(0, 0); await ask("Fly"); await until("a thought in this view", () => { const s = v.seen(); return s.thought && s.thought.view === s.view.id && s.thought.points.length >= 6 && s.thought.near.length === 5; }); await until("end", () => !id("send").hidden); });

    it("puts around the well the very words of the list, with the same numbers", async () => {
        haloView.show(8); await ask("Same words"); const well = haloView.views[8], list = () => [...well.root.querySelectorAll(".words.long li")].map(l => [+l.querySelector("i").textContent, l.querySelector("span").textContent]); await until("ten words", () => well.around().length === 10 && list().length === 10);
        for (let k = 0; k < 12; ++k) { await new Promise(r => requestAnimationFrame(r)); expect(well.around()).toEqual(list()); } await until("end", () => !id("send").hidden); await until("the word written, marked in the list and in the answer", () => well.focus()[1] < 0 || document.querySelectorAll(".message i.written").length === 1);
    });

    it("runs the race of the words to the word the last block gives", async () => {
        haloView.show(11); await ask("Race"); const v = haloView.views[11]; await until("runners", () => v.seen()?.runners.length > 3); const r = v.seen(), l = haloView.store.lens.get(r.i); expect(r.leaders.length).toBe(40); expect(r.leaders[39]).toBe(l.ids[390]); for (let b = r.lead; b < 40; ++b) expect(l.ids[b * 10]).toBe(l.ids[390]); if (r.lead > 0) expect(l.ids[(r.lead - 1) * 10]).not.toBe(l.ids[390]); expect(r.runners[0].id).toBe(l.ids[390]); expect(v.table().rows.length).toBe(40); await until("end", () => !id("send").hidden);
    });

    it("shares the gap between two words out among the half blocks", async () => {
        haloView.show(15); await ask("Duel"); const v = haloView.views[15]; await until("a duel", () => v.seen()); const d = v.seen(), p = haloView.store.paths.get(d.i); expect(d.push.length).toBe(80); expect(d.push.reduce((a, x) => a + x, 0)).toBeCloseTo(d.gap[79], 2); expect(d.gap[79]).toBeCloseTo(p.pulls[79] - p.pulls[159], 3); expect(d.a).toBe(p.goals[0]); await until("the bars", () => v.root.querySelectorAll(".pull").length === 4); await until("end", () => !id("send").hidden);
    });

    it("follows how far each word is ahead of its rivals", async () => {
        haloView.show(16); await ask("Strands"); const v = haloView.views[16]; await until("end", () => !id("send").hidden); await until("strands", () => v.seen()); const { strandOf } = await import("/strands.js"), store = haloView.store, s = v.seen(), p = store.paths.get(s.i), n = p.goals.length, w = p.pulls.length / n, k = p.goals.indexOf(s.id); expect(k).toBeGreaterThanOrEqual(0);
        for (let h = 0; h < w; ++h) { let best = -Infinity; for (let r = 0; r < n; ++r) if (r !== k) best = Math.max(best, p.pulls[r * w + h]); expect(s.y[h]).toBeCloseTo(p.pulls[k * w + h] - best, 3); } if (s.lead >= 0) { for (let h = s.lead; h < w; ++h) expect(s.y[h]).toBeGreaterThan(0); if (s.lead > 0) expect(s.y[s.lead - 1]).not.toBeGreaterThan(0); } else expect(s.y[w - 1]).not.toBeGreaterThan(0); expect(strandOf(p, -1)).toBeFalsy();
    });

    it("writes the two roads that leave one place, and compares them with chance", async () => {
        haloView.show(17); await ask("Two roads"); const v = haloView.views[17]; await until("end", () => !id("send").hidden); await until("close calls", () => v.seen().calls.length > 0); const x = v.seen().calls[0]; await v.write(x); await until("the comparison", () => v.seen().pair?.data || v.seen().pair?.error, 30000); const p = v.seen().pair; expect(p.error).toBe("");
        expect(p.words.map(w => w[0].id)).toEqual([x.id, x.other]); expect(p.words.every(w => w.length >= 3)).toBeTrue(); expect(new Set(p.runs).size).toBe(2); await until("both texts and the graph", () => v.root.querySelectorAll(".road").length >= 2 && v.root.querySelector("canvas")); expect(v.table().rows.length).toBeGreaterThan(3); expect(v.root.innerText).not.toMatch(/undefined|NaN/);
    });

    it("opens the book at a page, with what the model used most on it", async () => {
        haloView.show(18); await ask("Pages"); const v = haloView.views[18]; await until("end", () => !id("send").hidden); await until("the pages", () => v.seen().maps && v.seen().head, 30000); v.turnTo(3); await until("the page", () => v.seen().page === 3 && v.table().rows.length > 3); expect(v.seen().maps.count).toBeGreaterThan(3); expect(v.seen().maps.kept.every(x => x > 0 && x <= 1)).toBeTrue(); expect(v.root.innerText).not.toMatch(/undefined|NaN/);
    });

    it("draws the hesitations as crossroads, and takes another road on demand", async () => {
        haloView.show(12); await ask("Roads"); const v = haloView.views[12]; await until("end", () => !id("send").hidden); await until("a fork", () => v.seen().road.some(x => x.o > 1.6 && x.others.length)); const road = v.seen().road, k = road.findIndex(x => x.o > 1.6 && x.others.length), x = road[k]; expect(x.others.every(o => o[0] !== x.id && o[1] > 0.04)).toBeTrue();
        await v.take({ i: x.i, id: x.others[0][0], k }); await until("the other road", () => v.seen().branch.over); expect(v.seen().branch.error).toBe(""); await until("its words", () => v.seen().branch.words.length > 10); expect(v.seen().road[k].i).toBe(x.i); await until("its text", () => v.root.querySelector(".whatif p").textContent.length > 20); expect(v.root.querySelector(".whatif").hidden).toBeFalse(); expect(id("send").hidden).toBeFalse();
    });

    it("places the experts by kind of text and shows which ones wake up", async () => {
        haloView.show(13); await until("the kinds", () => haloView.sense.shares); expect(haloView.sense.districts.domains.length).toBe(6); await ask("Experts"); const v = haloView.views[13]; await until("a balance", () => v.seen().now); expect(v.seen().now.reduce((a, x) => a + x, 0)).toBeCloseTo(1, 3); await until("the bars", () => v.root.querySelectorAll(".district").length === 6); await until("end", () => !id("send").hidden);
    });

    it("replays the guesses, with the refused words", async () => {
        haloView.show(14); await ask("Guesses"); await until("end", () => !id("send").hidden); await until("refused words", () => haloView.store.cycles.some(c => c.refused.length)); expect(haloView.store.cycles.every(c => c.kept >= 1 && c.refused.length === c.read - c.kept)).toBeTrue(); await until("a cycle on screen", () => haloView.views[14].seen()); expect(haloView.views[14].table().rows.length).toBeGreaterThan(5);
    });
});
