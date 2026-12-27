// Author: UnusMundusWave
// The conversation. Each piece of an answer keeps the position of its token, so that a click shows what the model did for it.
import { $, el, n0, n1, pct } from "/base.js";
import { CAP, indexOf, known, runOf, seen, store, word } from "/store.js";

const IDEAS = ["Explain in five sentences why the sky is blue.", "Write a C++ function that computes the Fibonacci sequence.", "Tell a story about sailors in ten sentences."];
/// For a model that does not answer, but goes on with a text.
const STARTS = ["The old sailor looked at the sea and said that the storm would", "The queen of France was", "In the year 2050, scientists discovered that"];
export function create(bridge, open, cleared) {
    const box = $("messages"), form = $("composer"), text = $("prompt"), history = [], asks = new Map(), runs = new Map(), spans = new Map(), order = []; let bared = 0, forked = null, live = null, ready = false, chats = true, warm = false; $("temperature").addEventListener("input", () => { warm = true; });
    function hint() { box.replaceChildren(el("div", { class: "hint" }, el("p", {}, `${chats ? "Ask a question. While the model answers" : "This model does not answer questions: it goes on with a text. Give it a beginning. While it writes"}, the views on the right show what it computes. Click a word to follow its token.`), ...(chats ? IDEAS : STARTS).map(t => el("button", { type: "button", onclick: () => { text.value = t; text.focus(); } }, t)))); }
    const bottom = () => box.scrollHeight - box.scrollTop - box.clientHeight < 60; function buttons() { $("send").hidden = !!live; $("stop").hidden = !live; $("send").disabled = !ready; $("clear").disabled = !!live; document.body.classList.toggle("busy", !!live); }
    async function send() {
        const content = text.value.trim(); if (!content || live || !ready) return; if (!history.length) box.replaceChildren(); history.push({ role: "user", content }); text.value = ""; const asked = el("div", { class: "message user" }, content); box.append(asked); const node = el("div", { class: "message assistant" }), think = el("div", { class: "think", hidden: true }), body = el("div"), foot = el("div", { class: "foot" }, "reading the message…"); node.append(think, body, foot); box.append(node); box.scrollTop = box.scrollHeight;
        live = { content, asked, tries: 0, node, think, body, foot, answer: "", ask: 0 }; buttons(); await bridge.drafts(+$("drafts").value); const request = { messages: history, temperature: +$("temperature").value || 0, max_tokens: Math.max(1, +$("max").value || 800) }; if ($("effort").value) request.reasoning_effort = $("effort").value; let r; try { r = await bridge.send(JSON.stringify(request)); } catch (e) { r = `error: ${e.message}`; }
        if (r.startsWith("error")) { fail(r); return; } if (live) { live.ask = +r; asks.set(+r, live); if (live.stopping) bridge.stop(); }
    }
    function fail(why) { live.foot.textContent = why; live.foot.classList.add("bad"); history.pop(); live = null; buttons(); }
    form.addEventListener("submit", e => { e.preventDefault(); send(); }); text.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } }); $("stop").addEventListener("click", () => { if (live) live.stopping = true; bridge.stop(); });
    $("clear").addEventListener("click", () => { history.length = 0; asks.clear(); runs.clear(); spans.clear(); order.length = bared = 0; forked = null; hint(); cleared(); }); hint(); buttons(); let marked = null; const traced = [null, null], find = i => i >= 0 && known(i) ? spans.get(`${runs.get(store.run[i % CAP])?.ask}:${store.pos[i % CAP]}`) ?? null : null;
    /// Cuts the question into the tokens the model read, so that its words take part too. Left whole when the pieces do not give its text back.
    function split(a) {
        if (a.cut || !a.run || a.tries > 60) return; ++a.tries; const parts = []; let t = ""; for (let p = runs.get(a.run).prompt - 1; p >= 0 && t.length < a.content.length + 600; --p) { const i = indexOf(a.run, p); if (i < 0) break; const w = word(store.id[i % CAP]); if (w === "…") return; t = w + t; parts.unshift([p, w]); }
        const at = t.lastIndexOf(a.content), end = at + a.content.length; if (at < 0) return; a.cut = true; let c = 0; const out = []; for (const [p, w] of parts) { const from = c; c += w.length; if (c <= at || from >= end) continue; const s = el("i", {}, w.slice(Math.max(0, at - from), end - from)); s.dataset.ask = a.ask; s.dataset.pos = p; spans.set(`${a.ask}:${p}`, s); order.push({ a, pos: p, s, at: 0 }); out.push(s); } a.asked.replaceChildren(...out);
    }
    /// Where a word is on the page, or null when it is scrolled away.
    function seenAt(s) { const r = s?.getClientRects()[0]; if (!r) return null; const b = box.getBoundingClientRect(); return r.bottom > b.top + 4 && r.top < b.bottom - 4 ? r : null; }
    return {
        /// Without chance, a model that only goes on with a text soon repeats itself: it starts at 0.8, unless another value was chosen.
        chats(on) { if (chats === on) return; chats = on; text.placeholder = on ? "Write a message. Enter to send, Shift+Enter for a new line." : "Write the beginning of a text. Enter to send."; if (!warm) $("temperature").value = on ? 0 : 0.8; if (!history.length && !live) hint(); },
        ready(on) { if (ready !== on) { ready = on; buttons(); } },
        /// Asks the last question again, alone, so that two answers can be compared.
        again() { const last = history.findLast(m => m.role === "user"); if (!last || live) return; const kept = last.content; history.length = 0; text.value = kept; send(); history.length = 0; history.push({ role: "user", content: kept }); },
        prompt: run => runs.get(run)?.prompt ?? Infinity,
        onText(ask, positions, kinds, pieces) {
            const a = asks.get(ask) ?? live; if (!a) return; const stick = bottom(); pieces.forEach((t, k) => { const pos = positions[k], s = el("i", { class: "ahead" }, t); s.dataset.ask = ask; s.dataset.pos = pos; if (kinds[k]) { a.think.hidden = false; a.think.append(s); } else { a.answer += t; a.body.append(s); } spans.set(`${ask}:${pos}`, s); order.push({ a, pos, s, at: performance.now() }); }); a.foot.textContent = ""; if (stick) box.scrollTop = box.scrollHeight;
        },
        onEvent(e) {
            const a = asks.get(e.ask) ?? live; if (!a) return; if (e.kind === "start") { a.run = e.run; runs.set(e.run, { prompt: e.prompt, ask: e.ask }); runOf(e.run).label = a.content; return; }
            if (e.error) { fail(`error: ${e.error}`); return; } const why = { stop: "", length: " Maximum length reached.", abort: " Answer stopped." }[e.stop] ?? ""; history.push({ role: "assistant", content: a.answer }); a.foot.textContent = `${n0(e.generated)} tokens at ${n1(e.generated / Math.max(e.genS, 1e-9))} per second. Read ${n0(e.prompt - e.reused)} tokens in ${n1(e.promptS)} s${e.reused ? `, ${n0(e.reused)} already read` : ""}.${e.drafted ? ` Drafts accepted: ${pct(e.accepted / e.drafted)}.` : ""}${why}`; live = null; buttons();
        },
        mark(run, pos) { marked?.classList.remove("chosen"); marked = spans.get(`${runs.get(run)?.ask}:${pos}`) ?? null; marked?.classList.add("chosen"); if (marked && !live) marked.scrollIntoView({ block: "nearest" }); },
        /// The word a view is following, and the one written after it: the same two words are marked in the answer.
        trace(focus) { const now = focus ? [find(focus[0]), find(focus[1] ?? -1)] : [null, null]; ["read", "written"].forEach((c, k) => { if (traced[k] === now[k]) return; traced[k]?.classList.remove(c); now[k]?.classList.add(c); traced[k] = now[k]; }); },
        /// Shows the words at the very moment the ribbon and the scene receive them; after half a second, in any case.
        bare(now) { while (bared < order.length) { const { a, pos, s, at } = order[bared], i = a.run ? indexOf(a.run, pos) : -1; if ((i < 0 || i >= seen()) && now - at < 500) return; ++bared; if (!s.classList.contains("ahead")) continue; s.className = "new"; setTimeout(() => s.classList.remove("new"), 160); } },
        each(f) { if (live?.ask) split(live); for (let k = Math.max(0, order.length - 1200); k < order.length; ++k) { const x = order[k]; f(x.s, x.a.run ? indexOf(x.a.run, x.pos) : -1); } },
        rect(i) { const s = find(i); return s && !s.classList.contains("ahead") ? seenAt(s) : null; },
        side: () => { const r = [...(forked?.getClientRects() ?? [])].at(-1), b = box.getBoundingClientRect(); return r && r.bottom > b.top + 4 && r.top < b.bottom - 4 ? r : null; },
        /// The end of the text being written.
        caret() { const e = live && bared ? order[bared - 1] : null, r = e?.a === live ? seenAt(e.s) : null; return r ? { left: r.right + 2, right: r.right + 9, top: r.top + 1, bottom: r.bottom - 1 } : null; },
        /// The other road of the crossroads, written at its place in the answer: the words of the first road fade behind it.
        fork(b) { if (!b) { forked?.remove(); forked = null; return; } if (forked?.tag !== b.tag) { forked?.remove(); forked = null; const s = find(b.i); if (!s) return; forked = el("span", { class: "fork" }); forked.tag = b.tag; s.after(forked); forked.scrollIntoView({ block: "center" }); } if (forked.textContent !== b.text) forked.textContent = b.text; },
        attach() { box.addEventListener("click", e => { const s = e.target.closest("i"); if (!s) return; const a = asks.get(+s.dataset.ask), i = a ? indexOf(a.run, +s.dataset.pos) : -1; if (i >= 0) open(i); }); },
    };
}
