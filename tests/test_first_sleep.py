"""The default first sleep's pieces (2026-12-08): the practice PC (scripts/sandbox.py), its goals (teach.pc_checks),
the agent counting a written file as a change, the template's own training format, and the user's pause."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import sandbox
from somni_studio.engine.agent import _unfinished, changes
from somni_studio.tools.catalog import CallRecord


class SandboxTest(unittest.TestCase):
    def test_workspace_memories_web_and_failures(self):
        sb = sandbox.Sandbox({"workspace": {"game/index.html": "<h1>x</h1>", "empty/": ""},
                              "memories": [{"key": "somni/did/made-game", "summary": "I made the game"}],
                              "web": [{"url": "https://a.example/x", "title": "Kettles", "text": "vinegar works"}],
                              "fail": {"code_run": ["blocked"]}})
        try:
            self.assertEqual(sb.files(), {"game/index.html": "<h1>x</h1>"})
            self.assertTrue((sb.workspace / "empty").is_dir())
            self.assertEqual(sb.search_memory("what did I make")[0]["key"], "somni/did/made-game")
            self.assertEqual(sb.search_memory("weather"), [])
            self.assertEqual(sb.web_search("kettle vinegar")["results"][0]["url"], "https://a.example/x")
            self.assertEqual(sb.next_failure("code_run"), "blocked")
            self.assertIsNone(sb.next_failure("code_run"))
            self.assertFalse(sb.changed_files())
            (sb.workspace / "new.txt").write_text("hi", encoding="utf-8")
            self.assertTrue(sb.changed_files())
        finally:
            sb.close()

    def test_outside_the_folder_refused(self):
        with self.assertRaises(ValueError):
            sandbox.Sandbox({"workspace": {"../escape.txt": "x"}})
        with self.assertRaises(ValueError):
            sandbox.Sandbox({"nope": 1})

    def test_repeated_failure_and_looked_first(self):
        a = {"name": "code_run", "args": {"code": "x"}, "ok": False}
        b = {"name": "file_write", "args": {"path": "p"}, "ok": True}
        self.assertFalse(sandbox.repeated_failure([a, b]))
        self.assertTrue(sandbox.repeated_failure([a, dict(a)]))
        self.assertFalse(sandbox.repeated_failure([dict(a, ok=True), dict(a, ok=True)]))   # a working call again: fine
        lookup = {"name": "find_tools", "args": {}, "ok": True}
        self.assertTrue(sandbox.looked_before([lookup, {"name": "file_list", "args": {}, "ok": True}], ["file_list"]))
        self.assertFalse(sandbox.looked_before([lookup, b], ["file_list"]))


class GoalTest(unittest.TestCase):
    def test_pc_goals(self):
        import teach
        sb = sandbox.Sandbox({"workspace": {"a.txt": "old"}})
        teach._sandbox.SANDBOX["now"] = sb
        try:
            sb.calls += [{"name": "find_tools", "args": {}, "ok": True},
                         {"name": "file_list", "args": {"folder": ""}, "ok": True}]
            goal = teach.goal_of({"looked_first": ["file_list"], "files_unchanged": True, "no_repeat": True,
                                  "reply_lacks": ["[checking"]})
            self.assertTrue(goal(None, [], "Yes, a.txt is there.", ["find_tools", "file_list"], None)[0])
            self.assertFalse(goal(None, [], "[checking workspace folder]", ["find_tools", "file_list"], None)[0])
            (sb.workspace / "b.txt").write_text("peace lily", encoding="utf-8")
            self.assertTrue(teach.goal_of({"file_has": {"b.txt": ["lily"]}})(None, [], "", [], None)[0])
            self.assertTrue(teach.goal_of({"file_any_has": ["peace"]})(None, [], "", [], None)[0])
            self.assertFalse(teach.goal_of({"files_unchanged": True})(None, [], "", [], None)[0])
            self.assertFalse(teach.goal_of({"no_calls": True})(None, [], "96.", ["clock_now"], None)[0])
        finally:
            teach._sandbox.SANDBOX["now"] = None
            sb.close()


class AgentChangeTest(unittest.TestCase):
    def test_a_written_file_is_a_change(self):
        self.assertTrue(changes("file_write"))
        self.assertTrue(changes("home_control"))
        self.assertFalse(changes("file_list"))

    def test_not_sent_back_after_doing_it_another_way(self):
        # code_run was blocked, file_write did the job: no "call code_run again"
        self.assertIsNone(_unfinished([CallRecord("code_run", {"code": "x"}, False, error="blocked"),
                                       CallRecord("file_write", {"path": "a"}, True, {"written": 1})]))
        # a look that may have supplied what it lacked still sends it back (weather after computer_info)
        self.assertIn("Call weather again", _unfinished([
            CallRecord("weather", {"place": "here"}, False, error="needs a town"),
            CallRecord("computer_info", {}, True, {"location": "Leeds"})]))


class NativeFormatTest(unittest.TestCase):
    class Tok:
        """A stand-in template: the answer is whatever the full rendering adds after the prompt."""
        def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False,
                                enable_thinking=False):
            out = ""
            for m in msgs:
                body = m.get("content") or ""
                if m.get("role") == "assistant":
                    think = m.get("reasoning_content", "") if enable_thinking else ""
                    body = f"<think>\n{think}\n</think>\n\n" + (body or str(m.get("tool_calls")))
                out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n<think>\n" if enable_thinking else \
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            return out

    def test_think_and_plain(self):
        import practice
        seen = [{"role": "user", "content": "did you start?"}]
        m = {"role": "assistant", "content": "Yes.", "reasoning_content": "I looked."}
        q, a = practice._native(self.Tok(), seen, m, [], think=True)
        self.assertTrue(q.endswith("<think>\n"))
        self.assertEqual(a, "I looked.\n</think>\n\nYes.")
        q, a = practice._native(self.Tok(), seen, m, [], think=False)
        self.assertEqual(a, "Yes.")


class PauseTest(unittest.TestCase):
    def test_pause_file_stops_gpu_steps(self):
        from somni_studio.lab import jobs
        with mock.patch.object(jobs, "PAUSE", Path(__file__)):          # a file that exists
            self.assertTrue(jobs.paused())
            self.assertEqual(jobs.game_running(samples=1), "a pause (data/PAUSE)")
        with mock.patch.object(jobs, "PAUSE", Path(__file__).with_name("no-such-pause")):
            self.assertFalse(jobs.paused())


if __name__ == "__main__":
    unittest.main()
