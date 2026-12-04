// Schedule tab: what Somni was asked to do later or regularly. Jobs are made by asking Somni
// ("turn the office lights on at 6pm every weekday", "brief me every morning at 7"); here they can be
// seen, run once now, or cancelled.

import { el, fmt } from "../../core/dom.js";
import { api } from "../../net/api.js";
import { busy, button, card, para, row } from "./widgets.js";

export class ScheduleTab {
  title = "Schedule";

  constructor({ hud, refresh }) {
    this.hud = hud;
    this.refresh = refresh;
  }

  async render(body) {
    const { jobs } = await api.jobs();
    body.appendChild(para("Things Somni was asked to do later or regularly. To add one, just ask: "
      + "“turn the office lights on at 6pm on weekdays” or “brief me every morning at 7”."));
    if (!jobs.length) {
      const box = card("Nothing scheduled", "");
      box.body.appendChild(para("Ask Somni to remind you of something, or to do something at a time."));
      body.appendChild(box.root);
      return;
    }
    const box = card("Scheduled", `${jobs.length}`);
    const ul = el("ul", { className: "tool-list" });
    for (const job of jobs) ul.appendChild(this.#row(job));
    box.body.appendChild(ul);
    body.appendChild(box.root);
  }

  #row(job) {
    const li = el("li", { className: "tool-row job-row" });
    li.dataset.state = "ready";
    const main = el("span", { className: "tool-main" }, [
      el("span", { className: "tool-title", text: job.name }),
      el("span", { className: "tool-sub", text: `${job.kind === "reminder" ? "Remind: " : ""}${job.what}` }),
      el("span", { className: "tool-sub", text: [job.when, job.next && `next ${job.next}`,
        job.deliver && `on ${job.deliver}`].filter(Boolean).join(" · ") }),
    ]);
    if (job.last_result) {
      main.appendChild(el("span", { className: "tool-sub job-last",
        text: `Last run ${job.last}: ${fmt.truncate(job.last_result, 140)}` }));
    }
    const run = button("Run now");
    run.title = "Run it once now; the schedule stays as it is";
    run.addEventListener("click", () => busy(run, this.hud, async () => {
      await api.runJob(job.id);
      this.hud.toast(`Running “${job.name}”: the answer appears in the chat`, "good");
    }, "Running…"));
    const cancel = button("Cancel", { danger: true });
    cancel.addEventListener("click", () => busy(cancel, this.hud, async () => {
      await api.cancelJob(job.id);
      this.hud.toast(`Cancelled “${job.name}”`, "good");
      await this.refresh();
    }));
    li.append(el("span", { className: "status-dot" }), main, row(run, cancel));
    return li;
  }

  onEvent(type) {
    if (type === "chat.done") this.refresh();        // asking Somni may have added or cancelled a job
  }
}
