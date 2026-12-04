// Workspace tab (docs/sentient-design.md): Somni's centers, what is on its stage, how it feels, who it knows,
// its stream of thought, and why it did what it did. Everything here is read from /api/workspace.

import { el } from "../../core/dom.js";
import { api } from "../../net/api.js";
import { busy, button, card, para, row, statusLine } from "./widgets.js";

const CENTER_NAMES = { senses: "Senses", body: "Body", drives: "Wants", affect: "Feelings", memory: "Memory",
  people: "People", habits: "Habits", jobs: "Time" };
const REFRESH_MS = 2500;
const CENTER_ROLES = {
  senses: "Everything that happens (devices, the camera, tools, connections, your words) and how unusual it is for "
    + "this hour.",
  body: "Somni's own body: the model, the graphics card, how long since it slept and how much is waiting to be slept on.",
  drives: "Its needs (to talk, to learn, to tidy, to check on the house) and how far each is from where it wants it.",
  affect: "How things are going, how much is going on and how well its acts land, with the causes; and the dials "
    + "that come from them.",
  memory: "Memories that come to mind by meaning from what is on the stage, and memories with feeling attached.",
  people: "A model of each person it knows: when they are usually around, what it remembers about them, how things "
    + "have gone with them.",
  habits: "Requests done the same way often enough to become routines.",
  jobs: "Scheduled jobs and reminders coming up.",
};

function kv(obj, depth = 0) {
  const grid = el("div", { className: "ws-kv" });
  for (const [k, v] of Object.entries(obj ?? {})) {
    let text;
    if (v === null || v === undefined) text = "—";
    else if (typeof v === "number") text = Number.isInteger(v) ? String(v) : v.toFixed(3);
    else if (typeof v === "string" || typeof v === "boolean") text = String(v);
    else if (Array.isArray(v)) text = v.length ? v.slice(0, 6).map((x) => (typeof x === "object" ? JSON.stringify(x) : x)).join("; ") : "none";
    else text = depth ? JSON.stringify(v) : null;
    grid.appendChild(el("span", { text: k.replace(/_/g, " ") }));
    if (text === null) grid.appendChild(kv(v, depth + 1));
    else grid.appendChild(el("span", { text: text.length > 400 ? `${text.slice(0, 400)}…` : text }));
  }
  return grid;
}

function bar(value, { signed = false } = {}) {
  const b = el("span", { className: "mind-bar" }, [el("span")]);
  const v = signed ? (value + 1) / 2 : value;
  b.firstChild.style.width = `${Math.round(Math.max(0, Math.min(1, v)) * 100)}%`;
  return b;
}

function meter(name, value, note = "", opts = {}) {
  const line = el("div", { className: "mind-drive" }, [el("span", { text: name }), bar(value, opts),
    el("span", { className: "tool-sub", text: opts.signed ? (value >= 0 ? "+" : "") + value.toFixed(2) : value.toFixed(2) })]);
  if (note) line.title = note;
  return line;
}

function ago(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return `${Math.round(s)} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}

function list(items) {
  const ul = el("ul", { className: "tool-list" });
  for (const it of items) ul.appendChild(it);
  return ul;
}

function item(title, sub = "", { faint = false, crossed = false } = {}) {
  const li = el("li", { className: "tool-row" }, [el("div", { className: "tool-main" }, [
    el("span", { className: "tool-title", text: title }), sub ? el("span", { className: "tool-sub", text: sub }) : null,
  ].filter(Boolean))]);
  if (faint) li.classList.add("ws-faint");
  if (crossed) li.classList.add("ws-crossed");
  return li;
}

export class WorkspaceTab {
  title = "Workspace";

  constructor({ hud, refresh }) {
    this.hud = hud;
    this.refresh = refresh;
    this.timer = null;
    this.open = new Set();
    this.center = null;
  }

  /** Open on one center's card (clicked in the 3D view). */
  showCenter(id) {
    this.center = id;
  }

  hide() {
    clearTimeout(this.timer);
    this.timer = null;
  }

  onEvent(type) {
    if (type !== "workspace.broadcast" || this.timer) return;
    this.timer = setTimeout(() => { this.timer = null; this.refresh(); }, REFRESH_MS);
  }

  async render(body) {
    const [ws, settings] = await Promise.all([api.workspace(), api.settings()]);
    const s = settings.settings?.workspace ?? {};
    body.appendChild(para("Somni has many centers and one stage: senses, body, wants, feelings, memory, people, "
      + "habits and time each propose what matters; the strongest takes the stage and is shared with all of them. "
      + "The feelings are control signals with causes, not claims of feeling."));
    if (ws.enabled && this.center) body.appendChild(this.#center(ws, this.center));
    body.appendChild(this.#top(ws, s));
    if (!ws.enabled) return;
    body.appendChild(this.#stage(ws));
    body.appendChild(this.#feelings(ws));
    body.appendChild(this.#stream(ws));
    body.appendChild(this.#people(ws));
    body.appendChild(this.#self(ws));
    body.appendChild(this.#habits(ws));
    body.appendChild(this.#why(ws));
  }

  #center(ws, id) {
    const box = card(CENTER_NAMES[id] ?? id, "center");
    box.body.appendChild(para(CENTER_ROLES[id] ?? ""));
    const offering = (ws.proposals ?? []).filter((p) => p.center === id);
    box.body.appendChild(el("div", { className: "tool-sub", text: "Offering the stage right now" }));
    box.body.appendChild(offering.length ? list(offering.map((p) => item(p.content, `${p.kind} · strength ${p.salience}`
      + (ws.focus?.content === p.content ? " · ON THE STAGE" : ""))))
      : para("Nothing: it has nothing that matters enough this moment."));
    const wins = (ws.broadcasts ?? []).filter((b) => b.item.center === id).slice(0, 5);
    if (wins.length) {
      box.body.appendChild(el("div", { className: "tool-sub", text: "Recently won the stage" }));
      box.body.appendChild(list(wins.map((b) => item(b.item.content, `${b.score} · ${ago(b.ts)}`))));
    }
    box.body.appendChild(el("div", { className: "tool-sub", text: "Its state" }));
    box.body.appendChild(kv(ws.centers?.[id] ?? {}));
    const back = button("Show all centers");
    back.addEventListener("click", () => { this.center = null; this.refresh(); });
    box.body.appendChild(row(back));
    return box.root;
  }

  #toggle(label, key, on, help) {
    const b = button(`${label}: ${on ? "on" : "off"}`, { primary: !on });
    b.title = help;
    b.addEventListener("click", () => busy(b, this.hud, async () => {
      await api.saveSettings({ workspace: { [key]: !on } });
      await this.refresh();
    }));
    return b;
  }

  #top(ws, s) {
    const top = card("Global workspace", ws.enabled ? (ws.running ? "running" : "starting") : "off");
    top.body.appendChild(statusLine(ws.enabled ? "ready" : "idle", ws.enabled
      ? `${ws.ticks ?? 0} ticks, ${ws.tick_ms ?? 0} ms each on average (max ${ws.tick_ms_max ?? 0} ms)`
      : "Off: Somni works exactly as before."));
    top.body.appendChild(row(
      this.#toggle("Workspace", "enabled", !!s.enabled, "Centers, stage and broadcast; the mind thinks about what is on the stage"),
      this.#toggle("Awareness in answers", "awareness_note", !!s.awareness_note, "A short note of what is on its mind in every answer"),
    ));
    top.body.appendChild(row(
      this.#toggle("Primed recall", "priming", !!s.priming, "Answers may use memories that are on its mind and fit the question"),
      this.#toggle("Routines", "habits", !!s.habits, "Requests done the same way 5+ times run without the model"),
    ));
    top.body.appendChild(row(
      this.#toggle("Tone of voice", "tone", !!s.tone, "Loudness, pace and pitch movement against your own usual voice"),
      this.#toggle("Learned feelings", "concepts", !!s.concepts, "Name the learned state it is in (found from its own history)"),
      this.#toggle("Camera reflexes", "reflexes", !!s.reflexes, "Look more often when alert; a camera arrival takes the stage at once"),
    ));
    return top.root;
  }

  #stage(ws) {
    const box = card("On the stage", ws.focus ? CENTER_NAMES[ws.focus.center] ?? ws.focus.center : "empty");
    if (ws.focus) {
      box.body.appendChild(el("div", { className: "ws-focus", text: ws.focus.content }));
      box.body.appendChild(meter("strength", ws.focus_strength ?? 0));
    } else {
      box.body.appendChild(para("Nothing is strong enough right now; when it stays quiet, Somni may muse."));
    }
    if (ws.working?.length) {
      box.body.appendChild(el("div", { className: "tool-sub", text: "Working memory" }));
      box.body.appendChild(list(ws.working.map((w) => item(w.content, `${CENTER_NAMES[w.center] ?? w.center} · ${w.strength}`))));
    }
    const centers = el("div", { className: "ws-centers" });
    for (const [id, name] of Object.entries(CENTER_NAMES)) {
      if (!(id in (ws.centers ?? {}))) continue;
      centers.appendChild(el("span", { className: "tool-tag", text: name }));
    }
    box.body.appendChild(centers);
    return box.root;
  }

  #feelings(ws) {
    const a = ws.centers?.affect;
    const box = card("Feelings and dials", a ? "" : "—");
    if (!a) return box.root;
    box.body.appendChild(para(a.in_words ?? ""));
    const lv = a.levels ?? {};
    box.body.appendChild(meter("valence", lv.valence ?? 0, "how things are going", { signed: true }));
    box.body.appendChild(meter("alertness", lv.arousal ?? 0, "how much is going on"));
    box.body.appendChild(meter("confidence", lv.confidence ?? 0, "how well its acts have been landing"));
    const d = a.dials ?? {};
    box.body.appendChild(el("div", { className: "tool-sub", text: "Dials" }));
    box.body.appendChild(meter("learning", d.learning_rate ?? 0, "how much one outcome teaches"));
    box.body.appendChild(meter("alertness", d.alertness ?? 0, "how often it looks"));
    box.body.appendChild(meter("patience", d.patience ?? 0, "how sure a remark must be before it speaks"));
    box.body.appendChild(meter("sociable", d.sociability ?? 0, "how much it wants to talk"));
    const c = ws.concepts;
    if (c) {
      const fit = c.last_fit ?? {};
      const kept = c.concepts?.length ? `${c.concepts.length} learned states` : "no learned states yet";
      box.body.appendChild(para(`${kept}; ${c.logged} moments logged.` + (fit.why ? ` Last try: ${fit.why}.` : "")
        + (fit.kept ? ` Last fit predicted reactions ${fit.accuracy} vs ${fit.base} without them.` : "")));
      if (c.current) box.body.appendChild(para(`Now closest to: ${c.current.name}.`));
    }
    const t = ws.tone;
    if (t) box.body.appendChild(para(t.ready ? `Your voice last time: ${t.last?.words ?? "not read yet"}.`
      : `Tone: learning your usual voice (${t.utterances} of 5 utterances).`));
    const recent = (a.recent ?? []).slice(0, 5);
    if (recent.length) box.body.appendChild(list(recent.map((r) => item(`${r.appraisal} (${r.strength})`, r.cause))));
    return box.root;
  }

  #stream(ws) {
    const box = card("Stream of thought", `${ws.stream?.length ?? 0}`);
    const rows = (ws.stream ?? []).slice(0, 30).map((e) => item(e.text || e.kind,
      `${e.kind}${e.reason ? ` · ${e.reason}` : ""} · ${ago(e.ts)}`,
      { faint: !!e.faint || e.kind === "noticed", crossed: !!e.crossed }));
    box.body.appendChild(rows.length ? list(rows) : para("Nothing yet."));
    return box.root;
  }

  #people(ws) {
    const people = ws.centers?.people?.people ?? [];
    const box = card("People it knows", `${people.length}`);
    box.body.appendChild(list(people.map((p) => {
      const bits = [];
      if (p.present) bits.push("here now");
      if (p.usual_hours?.length) bits.push(`usually around ${p.usual_hours.join(", ")}h`);
      bits.push(`${p.memory_count} memories`);
      if (p.mood?.reading) bits.push(`seems ${p.mood.reading}`);
      if (p.relation) bits.push(`relationship ${p.relation >= 0 ? "+" : ""}${p.relation}`);
      return item(p.label, bits.join(" · ") + (p.memories?.[0] ? ` · latest: ${p.memories[0].text}` : ""));
    })));
    return box.root;
  }

  #self(ws) {
    const body = ws.centers?.body ?? {};
    const box = card("Itself", body.model ?? "");
    box.body.appendChild(meter("sleep pressure", body.sleep_pressure ?? 0,
      `${body.unslept_conversations ?? 0} conversations not slept on`));
    box.body.appendChild(para(`GPU: ${body.gpu ?? "?"}. Tools this hour: ${body.tool_calls_hour ?? 0} `
      + `(${body.tool_failures_hour ?? 0} failed).`));
    const cal = ws.calibration;
    if (cal) {
      box.body.appendChild(para(cal.brier == null ? "Calibration: no outcomes scored yet."
        : `Calibration (Brier, lower is better; 0.25 is a coin): ${cal.brier} over ${cal.n} predictions.`));
    }
    const chapters = (ws.stream ?? []).filter((e) => e.kind === "chapter").slice(0, 1);
    if (chapters.length) box.body.appendChild(para(`Latest chapter: ${chapters[0].text}`));
    return box.root;
  }

  #habits(ws) {
    const h = ws.centers?.habits ?? {};
    const box = card("Habits", `${h.routines?.length ?? 0} routines`);
    const rows = [...(h.routines ?? []).map((r) => item(`routine: ${r.request}`, `${r.times} times`)),
      ...(h.forming ?? []).slice(0, 5).map((f) => item(f.request, `${f.times} good turns, ${f.corrected} corrections`, { faint: true }))];
    box.body.appendChild(rows.length ? list(rows) : para("No habits yet."));
    return box.root;
  }

  #why(ws) {
    const box = card("Why? Recent broadcasts", `${ws.broadcasts?.length ?? 0}`);
    const ul = el("ul", { className: "tool-list" });
    for (const b of (ws.broadcasts ?? []).slice(0, 20)) {
      const li = item(b.item.content, `${CENTER_NAMES[b.item.center] ?? b.item.center} won with ${b.score}`
        + `${b.replaced ? ` · took over from "${b.replaced.slice(0, 50)}"` : ""} · ${ago(b.ts)}`);
      li.style.cursor = "pointer";
      const detail = el("div", { className: "ws-why" });
      const show = () => {
        detail.replaceChildren(...(b.competitors.length ? b.competitors.map((c) => el("div", { className: "tool-sub",
          text: `${CENTER_NAMES[c.center] ?? c.center}: ${c.content} (${c.salience})` }))
          : [el("div", { className: "tool-sub", text: "Nothing else competed." })]));
      };
      if (this.open.has(b.id)) show();
      li.addEventListener("click", () => {
        if (this.open.has(b.id)) { this.open.delete(b.id); detail.replaceChildren(); } else { this.open.add(b.id); show(); }
      });
      li.firstChild.appendChild(detail);
      ul.appendChild(li);
    }
    box.body.appendChild(ul);
    return box.root;
  }
}
