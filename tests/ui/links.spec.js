// Author: UnusMundusWave
// What ties the words to the scene, on simulated data: same instant, same colour, threads, the other road written in the answer.
/* global haloView, until, id, lit, ask, opened */
describe("the links between the words and the views", () => {
    beforeAll(async () => { await opened(); haloView.show(10); await until("panel", () => document.querySelector(".atlas .gate button")); document.querySelector(".atlas .gate button").click(); await until("study", () => haloView.sense.state === "done" && haloView.sense.starry === "done"); haloView.show(13); await until("the kinds", () => haloView.sense.shares); });

    it("shows a word in the text at the moment the ribbon receives it", async () => {
        haloView.show(12); await ask("Same instant"); let hidden = 0; const box = document.querySelector(".message.assistant:last-child"); while (id("send").hidden) { for (const s of box.querySelectorAll("i")) { hidden += s.classList.contains("ahead"); } await new Promise(r => requestAnimationFrame(r)); }
        await until("every word shown", () => !document.querySelector(".message i.ahead")); expect(hidden).toBeGreaterThan(0); expect(box.textContent.length).toBeGreaterThan(100);
    });

    it("gives the words the ink of each view, in the text and in the ribbon, and ties them to the scene", async () => {
        const keep = id("keep"); keep.checked = true; keep.dispatchEvent(new Event("change")); haloView.show(5); await ask("Every ink"); await until("end", () => !id("send").hidden); await until("every word shown", () => !document.querySelector(".message i.ahead")); const threads = id("threads"), text = () => [...document.querySelectorAll(".message.assistant:last-child i.inked")], strip = () => [...document.querySelectorAll("#tokens button.inked")];
        for (let k = 0; k < haloView.views.length; ++k) {
            const v = haloView.views[k]; haloView.show(k); await until(`${v.name}: its caption`, () => id("inks").textContent.includes(v.inks.text)); await until(`${v.name}: its ink in the text`, () => text().length > 2); await until(`${v.name}: its ink in the ribbon`, () => strip().length > 2); expect(id("inks").hidden).toBeFalse();
            const b = strip().at(-1), ink = v.ink(+b.dataset.i); expect(b.style.getPropertyValue("--ink")).withContext(v.name).toBe(ink[0]); await until(`${v.name}: a thread`, () => v.links().some(l => l.at && isFinite(l.at[0] + l.at[1])) && lit(threads) > 300);
        }
        id("links").checked = false; await until("no thread any more", () => lit(threads) === 0); id("links").checked = true; keep.checked = false; keep.dispatchEvent(new Event("change"));
    });

    it("gives the two words of a pair one colour, and leads each to its star", async () => {
        const v = haloView.views[10]; haloView.show(10); await until("the pairs", () => { if (v.seen().view?.id !== 2000) v.choose(2, 0); return v.seen().view?.id === 2000 && v.seen().mix === 1; }); await ask("say France Paris Japan Tokyo now"); const ink = w => [...document.querySelectorAll("#tokens button")].find(b => b.textContent.trim() === w)?.style.getPropertyValue("--ink");
        await until("the pairs in the ribbon", () => ink("France") && ink("Paris") && ink("Japan") && ink("Tokyo")); expect(ink("France")).toBe(ink("Paris")); expect(ink("Japan")).toBe(ink("Tokyo")); expect(ink("France")).not.toBe(ink("Japan")); await until("four threads and the state", () => v.links().filter(l => l.w !== undefined).length === 4);
        await v.choose(0, 0); await until("end", () => !id("send").hidden);
    });

    it("writes the other road at its place in the answer", async () => {
        haloView.show(12); await ask("Two roads"); const v = haloView.views[12]; await until("end", () => !id("send").hidden); await until("a fork", () => v.seen().road.some((x, k) => k > 4 && x.o > 1.6 && x.others.length)); const road = v.seen().road, k = road.findIndex((x, k) => k > 4 && x.o > 1.6 && x.others.length), x = road[k];
        await v.take({ i: x.i, id: x.others[0][0], k }); await until("the other road in the text", () => (document.querySelector(".message.assistant:last-child .fork")?.textContent.length ?? 0) > 20); const f = document.querySelector(".message .fork"); expect(+f.previousElementSibling.dataset.pos).toBe(x.pos); await until("over", () => v.seen().branch.over && !id("send").hidden);
    });
});
