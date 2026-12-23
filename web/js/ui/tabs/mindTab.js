// Mind tab (docs/mind-design.md): what Somni thinks, wants and does on its own, and your say over it.
// Thinking needs no approval; acting on your home is earned one kind of action at a time (Autonomy).

import { el, fmt } from "../../core/dom.js";
import { api } from "../../net/api.js";
import { busy, button, card, input, para, row, select, statusLine } from "./widgets.js";

const LABELS = { useful: "Useful", interesting: "Interesting", meh: "Meh", wrong: "Wrong" };
const CLASS_NAMES = { lights: "Lights", media: "Music and TV", schedule: "Schedules and reminders",
  devices: "Naming and adding devices", memory: "Tidying memories", connections: "Fixing connections" };

export class MindTab {
  title = "Mind";

  constructor({ hud, refresh }) {
    this.hud = hud;
    this.refresh = refresh;
    this.showAll = false;
    this.audit = {};
  }

  async render(body) {
    const [data, over, folder, senses] = await Promise.all([api.mind(this.showAll ? null : "kept"), api.mindOverview(),
      api.folder().catch(() => ({ files: [], total_bytes: 0 })), api.sensesDevices().catch(() => null)]);
    body.appendChild(para("When you are away and nothing is using the graphics card, Somni thinks about what has "
      + "been happening, sets itself goals, checks things, learns, and saves things to tell you. It never needs you "
      + "to think; acting on your home it earns one kind of action at a time (Autonomy, below)."));
    body.appendChild(this.#top(data));
    if (senses) body.appendChild(this.#senses(senses));
    body.appendChild(this.#drives(over));
    body.appendChild(this.#goals(over));
    body.appendChild(this.#queue(over));
    body.appendChild(this.#thoughts(data));
    body.appendChild(this.#ladder(over));
    body.appendChild(this.#skills(over));
    body.appendChild(this.#folder(folder));
    body.appendChild(this.#rest(over));
  }

  /** Which camera and microphone Somni may use (mind.webcam, mind.microphone); None switches that sense off. */
  #senses(d) {
    const on = [d.webcam && "camera", d.microphone && "microphone"].filter(Boolean);
    const box = card("Senses", on.length ? on.join(" and ") : "off");
    box.body.appendChild(para("A camera lets Somni notice when someone is there and who it is; a microphone lets it hear "
      + "the kind of sound in the room. Nothing is recorded or kept, and it all stays on this computer."));
    if (!d.ffmpeg) {
      box.body.appendChild(para("ffmpeg is not installed, so Somni can't use a camera or microphone yet: run setup.ps1 again."));
      return box.root;
    }
    const pick = (names, current) => select([{ value: "", label: "None" },
      ...[...new Set([...names, ...(current ? [current] : [])])].map((n) => ({ value: n, label: n }))], current || "");
    const cam = pick(d.cameras, d.webcam);
    const mic = pick(d.microphones, d.microphone);
    const save = this.#act(button("Save"), () => api.saveSettings({ mind: { webcam: cam.value, microphone: mic.value } }),
      "Saving…");
    box.body.appendChild(row(el("span", { text: "Camera" }), cam));
    box.body.appendChild(row(el("span", { text: "Microphone" }), mic));
    box.body.appendChild(row(save));
    return box.root;
  }

  #folder(folder) {
    const box = card("Its folder", `${folder.files.length} files`);
    box.body.appendChild(para("What Somni made on its own in free time: notes, pictures, small programs. It can only write "
      + "here. Files open read-only, with any scripts in them switched off."));
    if (!folder.files.length) box.body.appendChild(para("Nothing yet."));
    for (const f of folder.files.slice(0, 60)) {
      const link = el("a", { text: f.path, attrs: { href: `/api/folder/file?path=${encodeURIComponent(f.path)}`,
        target: "_blank", rel: "noopener" } });
      const when = new Date(f.modified * 1000).toLocaleString();
      const size = f.bytes < 1024 ? `${f.bytes} B` : `${(f.bytes / 1024).toFixed(1)} KB`;
      box.body.appendChild(row(link, el("span", { className: "muted", text: `${size}, ${when}` })));
    }
    return box.root;
  }

  #act(btn, action, label) {
    btn.addEventListener("click", () => busy(btn, this.hud, async () => { await action(); await this.refresh(); }, label));
    return btn;
  }

  #top(data) {
    const top = card("Thinking on its own", data.enabled ? "on" : "off");
    const toggle = this.#act(button(data.enabled ? "Switch off" : "Switch on", { primary: !data.enabled }),
      () => api.saveSettings({ mind: { enabled: !data.enabled } }));
    const now = button("Think now");
    now.title = "One thought now, without waiting for you to be away";
    now.addEventListener("click", () => busy(now, this.hud, async () => {
      const out = await api.thinkNow();
      if (!out.thought) this.hud.toast(`No thought: ${out.state}`, "info");
      else this.hud.toast(`${out.thought.intent || "thought"}: ${out.thought.status}`, "good");
      await this.refresh();
    }, "Thinking…"));
    top.body.appendChild(statusLine(data.state === "thinking" ? "busy" : data.enabled ? "ready" : "idle", data.state));
    const r = data.ratings;
    const share = r.useful_share == null ? "no ratings yet" : `${Math.round(r.useful_share * 100)}% useful or interesting`;
    top.body.appendChild(para(`${r.kept} thoughts kept, ${r.rated} rated (${share}).`));
    top.body.appendChild(row(toggle, now));
    return top.root;
  }

  #drives(over) {
    const box = card("Needs", "what makes it want things");
    for (const [name, d] of Object.entries(over.drives)) {
      const pull = Math.min(1, d.level * d.weight);
      const bar = el("span", { className: "mind-bar" }, [el("span")]);
      bar.firstChild.style.width = `${Math.round(pull * 100)}%`;
      const line = el("div", { className: "mind-drive" }, [el("span", { text: name }), bar,
        el("span", { className: "tool-sub", text: `×${d.weight}` })]);
      line.title = d.why;
      box.body.appendChild(line);
    }
    box.body.appendChild(para("A need above half way makes it look for a goal. How strongly each pulls is learned "
      + "from your reactions."));
    return box.root;
  }

  #goals(over) {
    const box = card("Goals", `${over.agenda.length} active`);
    const ul = el("ul", { className: "tool-list" });
    const shown = over.goals.filter((g) => ["active", "parked"].includes(g.status)).reverse().slice(0, 12);
    for (const g of shown) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = g.status === "active" ? "ready" : "idle";
      const last = g.progress.length ? g.progress[g.progress.length - 1][1] : "not started";
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: g.text }),
        el("span", { className: "tool-sub", text: [g.drive, g.status, g.pinned && "pinned", fmt.truncate(last, 120)]
          .filter(Boolean).join(" · ") })]),
      row(this.#act(button(g.pinned ? "Unpin" : "Pin"), () => api.changeGoal(g.id, { pinned: !g.pinned })),
        g.status === "parked" ? this.#act(button("Resume"), () => api.changeGoal(g.id, { status: "active" })) : null,
        this.#act(button("Veto", { danger: true }), () => api.changeGoal(g.id, { status: "vetoed" }))));
      ul.appendChild(li);
    }
    if (shown.length) box.body.appendChild(ul);
    else box.body.appendChild(para("No goals yet. Somni sets its own; you can give it one too."));
    const text = input("text", "", { placeholder: "Give it a goal, e.g. learn which bulb is which" });
    const add = this.#act(button("Add goal", { primary: true }), async () => {
      if (text.value.trim()) await api.addGoal(text.value.trim());
    });
    box.body.appendChild(row(text, add));
    return box.root;
  }

  #queue(over) {
    const box = card("Waiting to bring up", `${over.queue.filter((i) => i.status === "waiting").length}`);
    if (!over.queue.length) {
      box.body.appendChild(para("Nothing. What it wants to tell you is said after you next talk to it, a few times a "
        + "day at most, never while you game or at night."));
      return box.root;
    }
    const ul = el("ul", { className: "tool-list" });
    for (const i of over.queue.slice().reverse()) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = i.status === "waiting" ? "ready" : "idle";
      const answers = i.kind === "propose" ? [["accept", "Yes, do it"], ["decline", "No"]]
        : i.memory_id ? [["accept", "Right"], ["decline", "Not right"]] : [["liked", "Useful"], ["disliked", "Not interesting"]];
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: i.text }),
        el("span", { className: "tool-sub", text: [i.kind, i.status, i.request && `would run: ${i.request}`]
          .filter(Boolean).join(" · ") })]),
      row(...answers.map(([r, label]) => this.#act(button(label), () => api.answerMind(i.id, r))),
        this.#act(button("Drop", { danger: true }), () => api.dropMindItem(i.id))));
      ul.appendChild(li);
    }
    box.body.appendChild(ul);
    return box.root;
  }

  #thoughts(data) {
    const list = card(this.showAll ? "All thoughts" : "Thoughts kept", `${data.thoughts.length}`);
    const flip = button(this.showAll ? "Kept only" : "Show dropped and failed too");
    flip.addEventListener("click", async () => { this.showAll = !this.showAll; await this.refresh(); });
    list.body.appendChild(row(flip));
    if (!data.thoughts.length) {
      list.body.appendChild(para(data.enabled ? "Nothing yet. Somni thinks after you have been away for a while."
        : "Switch it on, or press Think now."));
      return list.root;
    }
    const ul = el("ul", { className: "tool-list" });
    for (const t of data.thoughts) ul.appendChild(this.#thought(t, data.rating_choices));
    list.body.appendChild(ul);
    return list.root;
  }

  #thought(t, choices) {
    const li = el("li", { className: "tool-row" });
    li.dataset.state = t.status === "kept" ? "ready" : t.status === "invalid" ? "error" : "idle";
    const when = new Date(t.ts * 1000);
    const text = t.text || (t.reason ? `(${t.reason})` : `(${t.status})`);
    const main = el("span", { className: "tool-main" }, [
      el("span", { className: "tool-title", text }),
      el("span", { className: "tool-sub", text: [`${when.toLocaleDateString()} ${fmt.time(when)}`, t.intent || t.strategy,
        t.status !== "kept" && t.status, t.text && t.reason && fmt.truncate(t.reason, 100),
        t.rating && `rated ${LABELS[t.rating] || t.rating}`].filter(Boolean).join(" · ") }),
    ]);
    const buttons = [];
    if (t.status === "kept") {
      for (const choice of choices) {
        buttons.push(this.#act(button(LABELS[choice] || choice, { primary: t.rating === choice }),
          () => api.rateThought(t.id, t.rating === choice ? null : choice)));
      }
    }
    buttons.push(this.#act(button("Delete", { danger: true }), () => api.deleteThought(t.id)));
    li.append(el("span", { className: "status-dot" }), main, row(...buttons));
    return li;
  }

  #ladder(over) {
    const box = card("Autonomy", "what it may do without asking");
    box.body.appendChild(para("Every kind of action starts at Suggest. Ask means it acts after your yes. Act and tell "
      + "unlocks after 20 approved actions and an audit of five past ones, picked at random. Messages, buying, locks "
      + "and alarms are never its to do."));
    const ul = el("ul", { className: "tool-list" });
    for (const [cls, rec] of Object.entries(over.ladder)) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = rec.level >= 2 ? "ready" : "idle";
      const opts = Object.entries(over.levels).map(([v, label]) => ({ value: v, label }))
        .filter((o) => o.value !== "2" || rec.level >= 2 || (rec.approved >= 20 && rec.audit_passed));
      const pick = select(opts, String(rec.level));
      pick.addEventListener("change", () => busy(pick, this.hud, async () => {
        await api.setAutonomy(cls, Number(pick.value));
        await this.refresh();
      }));
      const audit = button("Audit");
      audit.addEventListener("click", () => busy(audit, this.hud, async () => {
        this.audit[cls] = (await api.auditSample(cls)).actions;
        await this.refresh();
      }));
      const main = el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: CLASS_NAMES[cls] || cls }),
        el("span", { className: "tool-sub", text: `${rec.approved} approved · ${rec.declined} declined · `
          + `${rec.reverted} undone${rec.audit_passed ? " · audit passed" : ""}` })]);
      const sample = this.audit[cls];
      if (sample) {
        if (!sample.length) main.appendChild(el("span", { className: "tool-sub", text: "No actions to audit yet." }));
        for (const a of sample) {
          main.appendChild(el("span", { className: "tool-sub", text: `${new Date(a.at * 1000).toLocaleString()}: ${a.request}` }));
        }
        if (sample.length) {
          main.appendChild(row(
            this.#act(button("All right", { primary: true }), async () => { await api.auditDone(cls, true); delete this.audit[cls]; }),
            this.#act(button("Something was wrong", { danger: true }), async () => { await api.auditDone(cls, false); delete this.audit[cls]; })));
        }
      }
      li.append(el("span", { className: "status-dot" }), main, row(pick, audit));
      ul.appendChild(li);
    }
    box.body.appendChild(ul);
    return box.root;
  }

  #skills(over) {
    const box = card("Skills", `${over.skills.filter((s) => s.status === "active").length}`);
    if (!over.skills.length) {
      box.body.appendChild(para("None yet. When it solves something, the steps are kept as a skill and checked now and then."));
      return box.root;
    }
    const ul = el("ul", { className: "tool-list" });
    for (const s of over.skills) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = s.status !== "active" ? "idle" : s.last_ok >= s.last_checked ? "ready" : "error";
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: s.name }),
        el("span", { className: "tool-sub", text: `${s.successes}/${s.attempts} checks passed · ${s.status}` })]),
      s.status === "active" ? row(this.#act(button("Retire", { danger: true }), () => api.retireSkill(s.id))) : el("span"));
      ul.appendChild(li);
    }
    box.body.appendChild(ul);
    return box.root;
  }

  #rest(over) {
    const wrap = el("div");
    const hand = card("For a bigger agent", `${over.handoffs.length}`);
    if (!over.handoffs.length) hand.body.appendChild(para("Nothing. Tasks it cannot do itself wait here until a bigger agent is connected."));
    for (const h of over.handoffs.slice().reverse()) {
      hand.body.appendChild(row(el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: h.goal }),
        el("span", { className: "tool-sub", text: [h.status, h.done_when && `done when: ${h.done_when}`].filter(Boolean).join(" · ") })]),
      h.status.startsWith("waiting") ? this.#act(button("Cancel", { danger: true }), () => api.cancelHandoff(h.id)) : null));
    }
    wrap.appendChild(hand.root);

    const pred = card("Looking ahead", `${over.predictions.filter((p) => p.status === "open").length} open`);
    if (!over.predictions.length) pred.body.appendChild(para("Nothing yet. Requests you make most days at about the same time are predicted, and checked."));
    for (const p of over.predictions.slice().reverse().slice(0, 8)) {
      pred.body.appendChild(para(`${p.status === "hit" ? "✓" : p.status === "miss" ? "✗" : "…"} “${p.text}” around ${p.hour}:00`));
    }
    wrap.appendChild(pred.root);

    const ways = card("Ways of thinking", "improved from your reactions");
    for (const s of over.strategies.filter((x) => x.status === "active")) {
      const rate = s.trials ? `${Math.round((s.wins / s.trials) * 100)}% of ${s.trials}` : "not scored yet";
      ways.body.appendChild(para(`${s.focus}: ${s.text} (${rate})`));
    }
    wrap.appendChild(ways.root);

    const talk = card("When to talk", over.moment ? `now: ${over.moment.context}, ${over.moment.daypart}` : "");
    if (over.moment && over.moment.camera && over.moment.camera !== "off") {
      talk.body.appendChild(para(`Webcam: ${over.moment.camera}. It only measures movement; no picture is kept.`));
    }
    talk.body.appendChild(para("Somni starts conversations on its own when it can reach you (Studio open, or a "
      + "notification while you use the PC), never during a game or at night. It learns which moments get a reply."));
    const moments = Object.entries(over.timing || {}).sort((a, b) => b[1].chance - a[1].chance);
    for (const [key, m] of moments.slice(0, 8)) {
      const [context, part] = key.split("|");
      talk.body.appendChild(para(`${context}, ${part}: ${Math.round(m.chance * 100)}% chance of a reply`
        + (m.yes + m.no ? ` (${m.yes} replied, ${m.no} not)` : " (not tried yet)")));
    }
    wrap.appendChild(talk.root);

    const value = card("Value this week", over.ledger.total != null ? `${over.ledger.total}` : "");
    const by = Object.entries(over.ledger.by_signal || {});
    value.body.appendChild(para(by.length ? by.map(([k, v]) => `${k.replace(/_/g, " ")} ${v.count}`).join(" · ")
      : "No reactions yet. Your ratings and answers are how it learns what helps you."));
    wrap.appendChild(value.root);
    return wrap;
  }

  onEvent(type) {
    if (type === "chat.done") this.refresh();
  }
}
