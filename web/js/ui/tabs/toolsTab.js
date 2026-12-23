// Tools tab: everything the assistant can do, whether it is ready, and how it is used.

import { cloneTemplate, el, fill } from "../../core/dom.js";
import { api } from "../../net/api.js";
import { busy, button, card, para, row } from "./widgets.js";

const INVOCATION = {
  automatic: "used automatically",
  user: "you start it",
  planned: "not yet used by the assistant",
};

export class ToolsTab {
  title = "Tools";

  constructor({ hud, refresh }) {
    this.hud = hud;
    this.refresh = refresh;
  }

  async render(body) {
    const { tools } = await api.tools();
    body.appendChild(para("What the assistant can do. Memory recall and learning run on every conversation. "
      + "Tools from connections are wired up and tested here; letting the assistant call them on its own is the "
      + "next step."));
    const groups = new Map();
    for (const t of tools) {
      if (!groups.has(t.group)) groups.set(t.group, []);
      groups.get(t.group).push(t);
    }
    for (const [group, list] of groups) {
      const ready = list.filter((t) => t.ready).length;
      const box = card(group, `${ready}/${list.length} ready`);
      const ul = el("ul", { className: "tool-list" });
      for (const t of list) {
        const li = fill(cloneTemplate("tpl-tool-row"), {
          title: t.title, sub: t.ready ? t.description : `${t.description} Needs: ${t.needs}.`,
          tag: INVOCATION[t.invocation] ?? t.invocation,
        });
        li.dataset.state = t.ready ? "ready" : "not_configured";
        li.querySelector(".tool-tag").dataset.kind = t.invocation;
        li.title = t.name;
        ul.appendChild(li);
      }
      box.body.appendChild(ul);
      body.appendChild(box.root);
    }
    await this.#teacher(body);
    await this.#programs(body);
  }

  // What Somni asked the teacher for, and the tools the teacher wrote (teacher/workshop.py). A tool that only
  // reads went live by itself; one that changes things waits here for an OK.
  async #teacher(body) {
    let work;
    try {
      work = await api.teacher();
    } catch {
      return;                                        // an older studio without the teacher
    }
    const open = work.requests.filter((r) => r.status === "queued" || r.status === "working");
    if (!work.tools.length && !open.length) return;
    const waiting = work.tools.filter((t) => t.status === "waiting_ok").length;
    const box = card("From the teacher", waiting ? `${waiting} waiting for your OK` : `${work.tools.length} tools`);
    const ul = el("ul", { className: "tool-list" });
    for (const r of open) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = "not_configured";
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: r.status === "working" ? "Being worked on" : "Queued" }),
        el("span", { className: "tool-sub", text: r.need }),
      ]));
      ul.appendChild(li);
    }
    for (const t of work.tools) ul.appendChild(this.#taughtRow(t));
    box.body.appendChild(ul);
    body.appendChild(box.root);
  }

  // Programs Somni wrote and wants to run in a window (tools/programs.py). A program can do anything on the PC, so
  // the first run of each version waits for an OK here (unless full access is on).
  async #programs(body) {
    let p;
    try {
      p = await api.programs();
    } catch {
      return;
    }
    if (!p.waiting.length && !p.running.length) return;
    const box = card("Somni's programs", p.waiting.length ? `${p.waiting.length} waiting for your OK` : `${p.running.length} running`);
    const ul = el("ul", { className: "tool-list" });
    for (const w of p.waiting) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = "not_configured";
      const ok = button("Allow", { primary: true });
      ok.addEventListener("click", () => busy(ok, this.hud, async () => {
        await api.judgeProgram(w.id, "approve");
        this.hud.toast(`Somni can run ${w.path} now (ask it again)`, "good");
        await this.refresh();
      }));
      const no = button("Don't allow", { danger: true });
      no.addEventListener("click", () => busy(no, this.hud, async () => {
        await api.judgeProgram(w.id, "reject");
        await this.refresh();
      }));
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: w.path }),
        el("span", { className: "tool-sub", text: "Wants to run in a window. A program can do anything on this PC "
          + "(deleting outside its folder, passwords, messages and payments stay blocked). Read it in Somni's folder first." }),
      ]), row(ok, no));
      ul.appendChild(li);
    }
    for (const r of p.running) {
      const li = el("li", { className: "tool-row" });
      li.dataset.state = "ready";
      li.append(el("span", { className: "status-dot" }), el("span", { className: "tool-main" }, [
        el("span", { className: "tool-title", text: r }), el("span", { className: "tool-sub", text: "Running" }),
      ]));
      ul.appendChild(li);
    }
    if (p.running.length) {
      const stop = button("Stop them", { danger: true });
      stop.addEventListener("click", () => busy(stop, this.hud, async () => { await api.stopPrograms(); await this.refresh(); }));
      box.body.append(ul, row(stop));
    } else {
      box.body.appendChild(ul);
    }
    body.appendChild(box.root);
  }

  #taughtRow(t) {
    const li = el("li", { className: "tool-row" });
    li.dataset.state = t.status === "live" ? "ready" : "not_configured";
    const tests = t.tests ? `${t.tests.passed}/${t.tests.total} tests passed` : "";
    const why = t.status === "waiting_ok" ? `Needs your OK: ${(t.acting || []).join("; ")}` :
      t.status === "rejected" ? "Rejected" : "Live (only reads)";
    li.title = `${t.name}\n${t.code}`;
    const main = el("span", { className: "tool-main" }, [
      el("span", { className: "tool-title", text: t.title }),
      el("span", { className: "tool-sub", text: t.description }),
      el("span", { className: "tool-sub", text: [why, tests, `code: ${t.code}`].filter(Boolean).join(" · ") }),
    ]);
    const buttons = [];
    if (t.status === "waiting_ok") {
      const ok = button("Approve", { primary: true });
      ok.addEventListener("click", () => busy(ok, this.hud, async () => {
        await api.judgeTool(t.name, "approve");
        this.hud.toast(`Somni can use “${t.title}” now`, "good");
        await this.refresh();
      }));
      buttons.push(ok);
    }
    if (t.status !== "rejected") {
      const no = button(t.status === "live" ? "Remove" : "Reject", { danger: true });
      no.addEventListener("click", () => busy(no, this.hud, async () => {
        await api.judgeTool(t.name, "reject");
        this.hud.toast(`“${t.title}” is off`, "good");
        await this.refresh();
      }));
      buttons.push(no);
    }
    li.append(el("span", { className: "status-dot" }), main, row(...buttons));
    return li;
  }

  onEvent(type) {
    if (type === "connection") this.refresh();       // a connection's tools became ready (or not)
    if (type === "chat.done") this.refresh();        // the teacher's work is said in the chat when it is done
  }
}
