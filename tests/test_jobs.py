"""Scheduled jobs: asking Somni to do something later or regularly."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio import jobs
from somni_studio.jobs import JobBook, JobRunner, ScheduleError, days_of, one_time
from somni_studio.tools import catalog
from somni_studio.tools.catalog import ToolContext, run_tool

TZ = dt.timezone(dt.timedelta(hours=-6))
MONDAY_8AM = dt.datetime(2026, 11, 23, 8, 0, tzinfo=TZ)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class TimesTest(unittest.TestCase):
    def test_one_off_times(self):
        self.assertEqual(one_time("in 20 minutes", MONDAY_8AM), MONDAY_8AM + dt.timedelta(minutes=20))
        self.assertEqual(one_time("in an hour", MONDAY_8AM), MONDAY_8AM + dt.timedelta(hours=1))
        self.assertEqual(one_time("6pm", MONDAY_8AM).hour, 18)
        self.assertEqual(one_time("7am", MONDAY_8AM).date(), MONDAY_8AM.date() + dt.timedelta(days=1), "7am passed")
        tomorrow = one_time("tomorrow at 9am", MONDAY_8AM)
        self.assertEqual((tomorrow.day, tomorrow.hour), (24, 9))
        self.assertEqual(one_time("tonight", MONDAY_8AM).hour, 20)
        for bad in ("soonish", "25:00", "in 90 days"):
            with self.assertRaises(ScheduleError):
                one_time(bad, MONDAY_8AM)

    def test_a_day_by_name(self):
        """'friday at noon' was 'not a time' (2026-11-29)."""
        at = lambda w: (one_time(w, MONDAY_8AM).strftime("%a"), one_time(w, MONDAY_8AM).day,  # noqa: E731
                        one_time(w, MONDAY_8AM).hour)
        self.assertEqual(at("friday at noon"), ("Fri", 27, 12))
        self.assertEqual(at("on Wednesday at 9am"), ("Wed", 25, 9))
        self.assertEqual(at("9am next tuesday"), ("Tue", 24, 9))
        self.assertEqual(at("thursday"), ("Thu", 26, 8), "no time: the morning, as tomorrow")
        self.assertEqual(at("monday at 7am"), ("Mon", 30, 7), "today's has passed: next week")
        self.assertEqual(at("monday at 6pm"), ("Mon", 23, 18), "today, later")
        self.assertEqual(one_time("in 2 days", MONDAY_8AM), MONDAY_8AM + dt.timedelta(days=2))
        self.assertEqual(one_time("in a week", MONDAY_8AM), MONDAY_8AM + dt.timedelta(days=7))

    def test_today_words_that_have_passed_are_not_tomorrow(self):
        late = MONDAY_8AM.replace(hour=20, minute=39)
        for w in ("tonight", "this evening", "today at 9am"):
            with self.assertRaises(ScheduleError, msg=w):
                one_time(w, late)
        self.assertEqual(one_time("this afternoon", MONDAY_8AM).hour, 15)
        self.assertEqual(one_time("today at 10pm", late).hour, 22)
        self.assertEqual(one_time("7pm", late).day, 24, "a plain time that passed: tomorrow, as before")

    def test_days(self):
        self.assertEqual(days_of("weekdays"), ["mon", "tue", "wed", "thu", "fri"])
        self.assertEqual(days_of("Saturdays and Sundays"), ["sat", "sun"])
        self.assertEqual(days_of("every day"), [])
        self.assertEqual(days_of("at sunset"), [], "sunset is not Sunday")


class BookTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock(MONDAY_8AM)
        self.book = JobBook(Path(self.dir.name) / "jobs.json", self.clock)

    def tearDown(self):
        self.dir.cleanup()

    def test_repeating_job_runs_on_its_days_and_moves_on(self):
        job = self.book.add(do="give me a briefing", when="7am", days="weekdays", deliver="Kitchen speaker")
        self.assertEqual(job.next_at, "2026-11-24T07:00:00-06:00", "Monday 7am has passed: Tuesday")
        self.clock.now = dt.datetime(2026, 11, 24, 7, 0, 30, tzinfo=TZ)
        [(due, on_time)] = self.book.due()
        self.assertTrue(on_time)
        self.assertEqual(due.do, "give me a briefing")
        self.assertEqual(self.book.jobs()[0].next_at, "2026-11-25T07:00:00-06:00")
        self.clock.now = dt.datetime(2026, 11, 28, 7, 0, 5, tzinfo=TZ)       # Saturday: not a weekday...
        self.assertEqual(len(JobBook(self.book.path, self.clock).jobs()), 1, "kept on disk")

    def test_one_off_leaves_the_book_and_a_late_one_is_missed(self):
        self.book.add(say="check the oven", when="in 20 minutes")
        self.clock.now = MONDAY_8AM + dt.timedelta(minutes=21)
        [(job, on_time)] = self.book.due()
        self.assertTrue(on_time)
        self.assertEqual(self.book.jobs(), [])
        self.book.add(do="turn on the office lights", when="6pm")
        self.clock.now = MONDAY_8AM + dt.timedelta(hours=14)                 # Somni was off until 10pm
        [(job, on_time)] = self.book.due()
        self.assertFalse(on_time, "four hours late: reported, not done")

    def test_cancel(self):
        self.book.add(do="turn on the office lights", when="6pm")
        self.book.add(say="call mom", when="tomorrow at 5pm")
        self.assertEqual([j.say for j in self.book.remove("call mom")], ["call mom"])
        self.assertEqual(len(self.book.jobs()), 1)

    def test_runner_sends_requests_to_the_engine_and_reminders_to_the_chat(self):
        ran, reminded = [], []
        runner = JobRunner(self.book, ran.append, lambda job, missed: reminded.append((job.say, missed)))
        self.book.add(do="turn on the office lights", when="in 5 minutes")
        self.book.add(say="check the oven", when="in 5 minutes")
        self.clock.now = MONDAY_8AM + dt.timedelta(minutes=6)
        runner.tick()
        self.assertEqual([j.do for j in ran], ["turn on the office lights"])
        self.assertEqual(reminded, [("check the oven", False)])


def context(question, book):
    return ToolContext(integration_config=lambda _id: {}, integration_ready=lambda i: i == "home_assistant",
                       allowed_domains=frozenset({"light"}), question=question, jobs=book)


class ScheduleToolTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.book = JobBook(Path(self.dir.name) / "jobs.json", Clock(MONDAY_8AM))

    def tearDown(self):
        self.dir.cleanup()

    def test_asked_for_later(self):
        out = run_tool("schedule", {"action": "create", "do": "turn on the office lights", "when": "6pm"},
                       context("turn the office lights on at 6pm", self.book))
        self.assertTrue(out.ok, out.error)
        self.assertIn("turn on the office lights", out.summary())
        self.assertIn("1 scheduled", run_tool("schedule_list", {}, context("what's scheduled?",
                                                                                  self.book)).summary())

    def test_a_reminder_is_its_own_tool_and_says_it(self):
        """2026-11-26: with "do" and "remind" both on schedule, every reminder was saved as a request to carry out."""
        out = run_tool("reminder", {"what": "check the oven", "when": "in 20 minutes"},
                       context("remind me in 20 minutes to check the oven", self.book))
        self.assertTrue(out.ok, out.error)
        job = self.book.jobs()[0]
        self.assertEqual((job.say, job.do), ("check the oven", ""))
        listed = run_tool("schedule_list", {}, context("what's scheduled?", self.book))
        self.assertIn("check the oven", json.dumps(listed.result))
        self.assertTrue(run_tool("schedule_cancel", {"which": "oven"},
                                 context("cancel the oven reminder", self.book)).ok)
        self.assertEqual(self.book.jobs(), [])

    def test_a_cancel_that_matches_nothing_shows_the_ids_to_cancel_by(self):
        """2026-11-26 replay: "the 1pm office lights" never matched "(every day at 13:00)", twice, with no id shown."""
        run_tool("schedule", {"do": "turn on the office lights", "when": "1pm", "days": "every day"},
                 context("turn the office lights on every day at 1pm", self.book))
        job = self.book.jobs()[0]
        miss = run_tool("schedule_cancel", {"which": "the 1pm office lights"}, context("stop it", self.book))
        self.assertFalse(miss.ok)
        self.assertIn(job.id, miss.error)
        listed = run_tool("schedule_list", {}, context("what's scheduled?", self.book)).result
        self.assertEqual(listed["scheduled"][0]["id"], job.id)
        self.assertTrue(run_tool("schedule_cancel", {"which": job.id}, context("stop it", self.book)).ok)
        self.assertEqual(self.book.jobs(), [])

    def test_a_job_keeps_the_conversation_it_was_made_in(self):
        """2026-11-22: 'turn them back on' ran at 1pm with no conversation to say what 'them' was. A word rule then
        refused any job with 'them' in it; now the job keeps the turns it came from and runs with them."""
        ctx = context("turn them back on every day at 1pm", self.book)
        ctx.recent = [{"role": "user", "content": "turn the office lights off"},
                      {"role": "assistant", "content": "Both office lights are off."}]
        out = run_tool("schedule", {"action": "create", "do": "turn them back on", "when": "1pm", "days": "every day"},
                       ctx)
        self.assertTrue(out.ok, out.error)
        job = self.book.jobs()[0]
        self.assertEqual([m["content"] for m in job.context],
                         ["turn the office lights off", "Both office lights are off.",
                          "turn them back on every day at 1pm"])
        self.assertEqual(JobBook(self.book.path).jobs()[0].context, job.context, "kept on disk")

    def test_the_now_part_of_a_request_is_not_refused(self):
        """2026-11-25: "turn the office lights off, then turn them back on in half an hour" had its 'off' refused
        by a time-word rule ("use the schedule tool"), and nothing happened. The model splits now and later; the
        schedule tool says how, and it is always offered on llama.cpp (catalog.offered_tools)."""
        with mock.patch.object(catalog.HOME, "call", return_value={"state": "off"}):
            out = run_tool("home_control", {"entity_id": "light.office", "action": "turn_off"},
                           context("turn the office lights off, then turn them back on in half an hour", self.book))
        self.assertTrue(out.ok, out.error)
        self.assertIn("schedule the turning on", catalog.BY_NAME["schedule"].description)

    def test_a_running_job_does_not_make_jobs_and_does_act(self):
        jobs._running.name = "Office lights at 6"
        try:
            self.assertFalse(catalog.BY_NAME["schedule"].available(context("x", self.book)))
            with mock.patch.object(catalog.HOME, "call", return_value={"state": "on"}):
                out = run_tool("home_control", {"entity_id": "light.office", "action": "turn_on"},
                               context("turn on the office lights at 6pm", self.book))
            self.assertTrue(out.ok, out.error)
        finally:
            jobs._running.name = None


class BriefingTest(unittest.TestCase):
    def test_gathers_weather_top_stories_and_the_user_s_topics(self):
        from somni_studio.integrations import news
        stories = {"": [{"title": "Top story", "source": "BBC", "when": "1 hour ago"}],
                   "AMD": [{"title": "New Radeon card", "source": "Tom's", "when": "2 hours ago"}]}
        with mock.patch.object(news, "headlines", side_effect=lambda topic, n: stories.get(topic, [])), \
                mock.patch.object(catalog.WEB, "weather", return_value={"place": "Springfield", "now": {"t": 5},
                                                                        "forecast": [{"high": 9}]}):
            out = run_tool("briefing", {"place": "Springfield", "topics": "AMD, Home Assistant"},
                           context("give me a briefing", None))
        self.assertTrue(out.ok, out.error)
        self.assertEqual(out.result["for_the_user"]["AMD"][0]["title"], "New Radeon card")
        self.assertEqual(out.result["weather"]["place"], "Springfield")
        self.assertEqual(out.summary(), "briefing gathered")


if __name__ == "__main__":
    unittest.main()
