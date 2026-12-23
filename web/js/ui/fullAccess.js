// The danger switch, top right (2026-12-23, the user: "a danger button in the top right ... turned off by default").
// Off by default. On: Somni may run any code and any command and start its programs without asking, for a set
// time, then it turns itself off. Deleting files outside its folder, passwords and logins, messages as you and
// payments stay blocked (somni_studio/full_access.py).
import { $ } from "../core/dom.js";
import { api } from "../net/api.js";

const WHAT = "While it is on, Somni may run any code and any command on this PC and start the programs it writes "
  + "without asking you first, and the mind acts on the home without waiting for your approvals. Still blocked: "
  + "deleting or changing files outside its own folder, passwords and logins, sending messages as you, payments. "
  + "It turns itself off after the time you pick.";

export class FullAccessButton {
  constructor() {
    this.button = $("#full-access");
    this.text = $("#full-access-text");
    this.pop = $("#full-access-pop");
    this.button.addEventListener("click", () => this.click());
    $("#full-access-what").textContent = WHAT;
    for (const b of this.pop.querySelectorAll("[data-minutes]")) {
      b.addEventListener("click", () => this.turnOn(Number(b.dataset.minutes)));
    }
    $("#full-access-cancel").addEventListener("click", () => this.pop.hidden = true);
    this.refresh();
    setInterval(() => this.refresh(), 20000);
  }

  async refresh() {
    try { this.show(await api.fullAccess()); } catch { /* the server is away; keep what is shown */ }
  }

  show(s) {
    this.on = !!s.on;
    this.button.classList.toggle("on", this.on);
    this.text.textContent = this.on ? `Full access · ${Math.ceil(s.minutes_left)}m` : "Full access";
    this.button.title = this.on ? "Full access is ON. Click to turn it off now." : "Give Somni full access for a while (off by default)";
  }

  async click() {
    if (this.on) {
      this.show(await api.fullAccessOff());
      return;
    }
    this.pop.hidden = !this.pop.hidden;
  }

  async turnOn(minutes) {
    this.pop.hidden = true;
    this.show(await api.fullAccessOn(minutes));
  }
}
