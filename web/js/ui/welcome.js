// First start (api/routes/welcome.py): what to call the user and what Somni is for, kept as memories; what Somni may
// do on its own (thinking, the workspace, a camera and microphone: settings, each the user's choice); then a short
// tour of what each part of the screen is for. The tour can be replayed from the "?" button in the top bar.

import { $ } from "../core/dom.js";
import { api } from "../net/api.js";

// Each stop: what it points at and what it is for, in the user's words.
const STOPS = [
  { at: "#canvas-host", title: "Somni's memory",
    text: "Everything Somni knows is drawn here. Each dot is a memory, and lines join memories that belong " +
          "together. Click a dot to read it; drag to turn the view, scroll to zoom." },
  { at: "#chat", title: "Chat",
    text: "Talk to Somni here, by typing or by voice. Tell it things to remember (\"remember that my sister is " +
          "Ana\") and ask it to do things for you." },
  { at: "#engine-toggle", title: "Load the model",
    text: "Somni thinks with a language model on your graphics card. Load it to chat; unload it to give the card " +
          "back, for a game for example." },
  { at: "#sleep-toggle", title: "Sleep",
    text: "Sleep is how Somni learns: it trains what it picked up into its own model, then checks that it got " +
          "no worse before keeping it. It uses the whole graphics card and can take a few hours; it pauses for " +
          "games and carries on after." },
  { at: "#daydream-toggle", title: "Daydream",
    text: "Lets Somni think for itself right now, without waiting for you to be away. It keeps going until you " +
          "press it again, and steps aside for games, sleep and your messages." },
  { at: '[data-tab="brain"]', title: "Brain",
    text: "Back to the memory view and chat from any other tab." },
  { at: '[data-tab="model"]', title: "Model",
    text: "Which model Somni thinks with: one installed on this computer, or another server." },
  { at: '[data-tab="sleep"]', title: "Sleep and review",
    text: "Watch a sleep as it works, and in the morning approve or reject what it learned." },
  { at: '[data-tab="voice"]', title: "Voice",
    text: "Have Somni speak its answers, and choose its voice and speed." },
  { at: '[data-tab="connections"]', title: "Connect",
    text: "Link what Somni can reach: your smart home, Home Assistant, web search and email." },
  { at: '[data-tab="tools"]', title: "Tools",
    text: "Everything Somni can do, and whether each one is ready." },
  { at: '[data-tab="schedule"]', title: "Schedule",
    text: "What you asked Somni to do later or regularly (\"turn the lights on at 6pm every weekday\"). Run one " +
          "now or cancel it here." },
  { at: '[data-tab="mind"]', title: "Mind",
    text: "What Somni thinks and wants on its own, and your say over what it may do. Switch its own thinking on or " +
          "off here, and choose the camera and microphone it may use." },
  { at: '[data-tab="workspace"]', title: "Workspace",
    text: "A look inside: what Somni is paying attention to, how it feels, who it knows, and why it did what it did. " +
          "Switch it on here to see its centers as clouds in the brain." },
  { at: "#search", title: "Search",
    text: "Find a memory, tag or file. Press / to jump here." },
  { at: "#open-settings", title: "Settings",
    text: "Every setting in one place. The ? button next to it replays this tour." },
];

export class Welcome {
  #dialog = $("#welcome");
  #step = "name";
  #ring = $("#tour-ring");
  #card = $("#tour-card");
  #stops = [];
  #at = 0;

  constructor({ hud }) {
    this.hud = hud;
    $("#open-tour").addEventListener("click", () => this.tour());
    $("#welcome-next").addEventListener("click", () => this.#next());
    $("#welcome-back").addEventListener("click", () => this.#show(this.#step === "life" ? "uses" : "name"));
    $("#welcome-skip").addEventListener("click", () => this.#skip());
    this.#dialog.addEventListener("cancel", (e) => { e.preventDefault(); this.#skip(); });
    $("#welcome-form").addEventListener("submit", (e) => { e.preventDefault(); this.#next(); });
    $("#tour-next").addEventListener("click", () => this.#go(this.#at + 1));
    $("#tour-back").addEventListener("click", () => this.#go(this.#at - 1));
    $("#tour-end").addEventListener("click", () => this.#end());
    document.addEventListener("keydown", (e) => {
      if (this.#card.hidden) return;
      if (e.key === "Escape") this.#end();
      else if (e.key === "ArrowRight") this.#go(this.#at + 1);
      else if (e.key === "ArrowLeft") this.#go(this.#at - 1);
    });
    window.addEventListener("resize", () => { if (!this.#card.hidden) this.#place(); });
  }

  /** A new install: the welcome, then the tour. Anything else: nothing. */
  async start() {
    try {
      const { needed } = await api.welcome();
      if (!needed) return;
    } catch { return; }
    this.#show("name");
    this.#dialog.showModal();
    $("#welcome-name").focus();
  }

  #show(step) {
    this.#step = step;
    for (const s of this.#dialog.querySelectorAll(".welcome-step")) s.hidden = s.dataset.step !== step;
    $("#welcome-back").hidden = step === "name";
    $("#welcome-next").textContent = step === "life" ? "Done" : "Next";
    $("#welcome-error").textContent = "";
  }

  async #next() {
    if (this.#step === "name") { this.#show("uses"); return; }
    if (this.#step === "uses") { this.#show("life"); this.#devices(); return; }
    const answers = {
      name: $("#welcome-name").value.trim(),
      uses: [...$("#welcome-uses").querySelectorAll("input:checked")].map((i) => i.value),
      other: $("#welcome-other").value.trim(),
    };
    try {
      await api.saveSettings({
        mind: { enabled: $("#welcome-mind").checked, webcam: $("#welcome-camera").value,
                microphone: $("#welcome-mic").value },
        workspace: { enabled: $("#welcome-workspace").checked },
      });
      if (!answers.name && !answers.uses.length && !answers.other) { await this.#skip(); return; }
      await api.answerWelcome(answers);
      this.#dialog.close();
      this.hud.toast(answers.name ? `Nice to meet you, ${answers.name}.` : "Thanks, I'll remember that.", "good");
      this.tour();
    } catch (err) {
      $("#welcome-error").textContent = err.message;
    }
  }

  /** The cameras and microphones this PC has, for the last step (nothing is opened, only listed). */
  async #devices() {
    const note = $("#welcome-senses-note");
    note.textContent = "Looking for a camera and microphone…";
    try {
      const d = await api.sensesDevices();
      for (const [id, names] of [["#welcome-camera", d.cameras], ["#welcome-mic", d.microphones]]) {
        const sel = $(id);
        sel.replaceChildren(new Option("None", ""));
        for (const n of names) sel.appendChild(new Option(n, n));
      }
      note.textContent = !d.ffmpeg ? "ffmpeg is not installed, so I can't use a camera or microphone yet: run setup.ps1 again."
        : (d.cameras.length || d.microphones.length) ? "Nothing is recorded or kept: I only notice movement, faces I've been told, and the kind of sound."
        : "I couldn't find a camera or microphone. You can add one later in the Mind tab.";
    } catch {
      note.textContent = "I couldn't look for a camera or microphone. You can add one later in the Mind tab.";
    }
  }

  async #skip() {
    try { await api.skipWelcome(); } catch { /* asked again next start */ }
    this.#dialog.close();
    this.tour();
  }

  /** The tour, from the first stop; stops whose element is not on screen are left out. */
  tour() {
    this.#stops = STOPS.filter((s) => { const el = $(s.at); return el && el.getClientRects().length; });
    if (!this.#stops.length) return;
    this.#card.hidden = false;
    this.#ring.hidden = false;
    this.#go(0);
  }

  #go(i) {
    if (i >= this.#stops.length) { this.#end(); return; }
    this.#at = Math.max(0, i);
    const s = this.#stops[this.#at];
    $("#tour-title").textContent = s.title;
    $("#tour-text").textContent = s.text;
    $("#tour-count").textContent = `${this.#at + 1} of ${this.#stops.length}`;
    $("#tour-back").disabled = this.#at === 0;
    $("#tour-next").textContent = this.#at === this.#stops.length - 1 ? "Finish" : "Next";
    this.#place();
    $("#tour-next").focus();
  }

  #place() {
    const el = $(this.#stops[this.#at].at);
    const r = el.getBoundingClientRect();
    const pad = 6;
    Object.assign(this.#ring.style, {
      left: `${r.left - pad}px`, top: `${r.top - pad}px`, width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px`,
    });
    // The card beside the target: right of it if there is room, else left, else below; always on screen.
    const c = this.#card.getBoundingClientRect();
    const vw = window.innerWidth, vh = window.innerHeight, gap = 14;
    let left, top;
    if (r.width > vw * 0.6 && r.height > vh * 0.6) {          // the whole view: the card in its middle
      left = (vw - c.width) / 2; top = vh * 0.25;
    } else if (r.right + gap + c.width < vw) {
      left = r.right + gap; top = r.top;
    } else if (r.left - gap - c.width > 0) {
      left = r.left - gap - c.width; top = r.top;
    } else {
      left = r.left; top = r.bottom + gap;
    }
    left = Math.min(Math.max(8, left), vw - c.width - 8);
    top = Math.min(Math.max(8, top), vh - c.height - 8);
    Object.assign(this.#card.style, { left: `${left}px`, top: `${top}px` });
  }

  #end() {
    this.#card.hidden = true;
    this.#ring.hidden = true;
  }
}
