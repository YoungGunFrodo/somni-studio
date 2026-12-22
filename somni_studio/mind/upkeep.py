"""Housekeeping that needs no model: predictions, schedules worth offering, skill checks and strategy variants. A mixin
of Mind (mind/loop.py)."""
from __future__ import annotations

import logging
from . import drives, strategies
from .journal import Event, Thought
from .rules import IGNORED_AFTER_S, READ_ONLY_TOOLS, THINK_TIMEOUT_S

log = logging.getLogger('somni_studio.mind.loop')


HOUSEKEEPING_S = 600
SKILL_CHECK_EVERY_S = 6 * 3600
VARIANT_EVERY_S = 86400


class Upkeep:
    """Part of Mind (mind/loop.py): housekeeping that needs no model: predictions, schedules worth offering, skill
    checks and strategy variants."""

    def housekeeping(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_housekeeping < HOUSEKEEPING_S:
            return
        self._last_housekeeping = now
        try:
            drives.check_predictions(self.journal, self.predictions, self.env.ledger)
            for p in drives.predict(self.journal, self.predictions):
                if p.kind == "sense":
                    self.journal.add_event(Event("prediction", p.id, f"'{p.text}' will probably happen again around "
                                                 f"{p.hour}:00 (seen on several days)", "self"))
                    continue
                self.journal.add_event(Event("prediction", p.id, f"the user will probably ask '{p.text}' around "
                                             f"{p.hour}:00", "self"))
            hits = [p for p in self.predictions.all() if p.status == "hit" and p.kind == "request"]
            self._offer_schedules(hits)
            self.goals.tidy()
            self._bring_up_missed()
            for item in self.queue.all():
                if item.status == "said" and now - item.said_at > IGNORED_AFTER_S:
                    self.queue.update(item.id, status="ignored")
                    t = self._thought(item.thought_id)
                    self._signal("remark_ignored", item.thought_id, None, t.strategy if t else None, item.kind)
            self._check_a_skill()
            self.timing.expire()
            self.self_model = drives.self_model(self.journal, self.env.ledger, self.skills, self.self_model_path)
            self.journal.prune()
        except Exception:
            log.exception("mind housekeeping failed")
        self._remember_own_life()

    def _remember_own_life(self) -> None:
        """2026-12-08: what it did becomes memories (doings.py), and ended conversations are read into memories
        while awake (somni/awake_formation.py), in the background: reading several conversations takes minutes."""
        if self.env.doings is not None:
            try:
                self.env.doings(self.goals)
            except Exception:
                log.exception("remembering its own doings failed")
        if self.env.form_awake is not None and not getattr(self, "_forming", None):
            import threading

            def run():
                try:
                    self.env.form_awake()
                finally:
                    self._forming = None
            self._forming = threading.Thread(target=run, name="awake-formation", daemon=True)
            self._forming.start()

    def _offer_schedules(self, hits: list) -> None:
        """A request the user makes at the same time every day, predicted right twice: offer to schedule it."""
        by_text: dict[str, list] = {}
        for p in hits:
            by_text.setdefault(" ".join(p.words), []).append(p)
        for _, ps in by_text.items():
            p = ps[-1]
            if len(ps) < 2 or any(i.request.endswith(p.text) for i in self.queue.all() if i.kind == "propose"):
                continue
            request = f"every day at {p.hour}:00, {p.text}"
            t = self.journal.add_thought(Thought(f"prediction:{p.id}", "look-ahead",
                                                 f"You often ask '{p.text}' around {p.hour}:00. Shall I do it "
                                                 "automatically every day?", "kept", intent="propose",
                                                 cites=[f"E{i}" for i in p.evidence]))
            self._enqueue("propose", t, {"user"}, None, value=0.8, request=request, action_class="schedule")

    def _check_a_skill(self) -> None:
        if self.env.run_tool is None:
            return
        due = [s for s in self.skills.all() if s.status == "active" and s.check.get("tool") in READ_ONLY_TOOLS
               and self.clock() - s.last_checked >= SKILL_CHECK_EVERY_S]
        if not due:
            return
        s = due[0]
        try:
            ok, summary = self.env.run_tool(s.check["tool"], s.check.get("args") or {})
        except Exception as exc:
            ok, summary = False, str(exc)
        ok = ok and (not s.check.get("expect") or s.check["expect"].lower() in str(summary).lower())
        failed_before = s.last_checked > s.last_ok
        self.skills.update(s.id, attempts=s.attempts + 1, successes=s.successes + int(ok), last_checked=self.clock(),
                           last_ok=self.clock() if ok else s.last_ok)
        if ok and failed_before and self.env.ledger is not None:
            self.env.ledger.add("fix_verified", kind="skill", note=s.name)
        if not ok:
            self.journal.add_event(Event("skill-failed", s.name[:80], str(summary)[:400], "tool", failure=True))

    def _maybe_variant(self) -> bool:
        """Now and then, write a new variant of the best strategy (one thought's worth of model time)."""
        if self.clock() - self._last_variant < VARIANT_EVERY_S:
            return False
        for focus in strategies.DEFAULTS:
            parent = strategies.wants_variant(self.strategies, focus)
            if parent is None:
                continue
            self._last_variant = self.clock()
            failures = [t.text for t in self.journal.thoughts(limit=50) if t.strategy == parent.id and
                        t.rating in ("meh", "wrong")]
            try:
                text = self._think(strategies.variant_prompt(parent, failures), 120, lambda: False).result(
                    timeout=THINK_TIMEOUT_S)
            except Exception:
                return True
            v = strategies.add_variant(self.strategies, parent, text or "")
            self.journal.add_thought(Thought(f"strategy:{parent.id}", "self-improvement",
                                             f"New way of thinking for {focus}: {v.text}" if v else "",
                                             "kept" if v else "invalid", intent="improve",
                                             reason="" if v else "the new instruction was refused"))
            return True
        self._last_variant = self.clock()
        return False
