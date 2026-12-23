"""The user's danger switch (full_access.py) and Somni's programs (tools/programs.py)."""
import tempfile
import unittest
from pathlib import Path

from somni_studio import full_access
from somni_studio.full_access import FullAccess, command_refused
from somni_studio.mind import governance
from somni_studio.teacher import plugins
from somni_studio.tools.programs import Programs


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = [1000.0]
        self.fa = FullAccess(Path(self.tmp.name), clock=lambda: self.now[0])

    def tearDown(self):
        self.tmp.cleanup()

    def test_off_by_default(self):
        self.assertFalse(self.fa.on())
        self.assertFalse(self.fa.status()["on"])

    def test_turns_itself_off(self):
        self.fa.turn_on(15)
        self.assertTrue(self.fa.on())
        self.now[0] += 15 * 60 + 1
        self.assertFalse(self.fa.on())

    def test_only_the_offered_times(self):
        with self.assertRaises(ValueError):
            self.fa.turn_on(100000)

    def test_off_now(self):
        self.fa.turn_on(60)
        self.fa.turn_off()
        self.assertFalse(self.fa.on())


class FourBlocksTest(unittest.TestCase):
    def test_commands(self):
        for bad in ("Remove-Item C:\\x", "del C:\\x.txt", "cmdkey /list", "Send-MailMessage -To a", "format c:",
                    "netsh wlan show profile name=x key=clear"):
            self.assertTrue(command_refused(bad), bad)
        for ok in ("Get-Process", "ipconfig /all", "Get-Date -Format yyyy", "winget list", "python --version"):
            self.assertEqual(command_refused(ok), "", ok)

    def test_ladder_keeps_its_limits(self):
        ladder = governance.Ladder(Path(tempfile.mkdtemp()) / "ladder.json")
        d = governance.decide_act(ladder, "turn on the office light", {"user"}, full_access=True)
        self.assertEqual(d.verdict, "run")
        d = governance.decide_act(ladder, "buy a new lamp on amazon", {"user"}, full_access=True)
        self.assertEqual(d.verdict, "refuse")

    def test_code_guard(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
            victim = Path(outside) / "keep.txt"
            victim.write_text("x")
            (Path(outside) / ".ssh").mkdir()
            (Path(outside) / ".ssh" / "id_test").write_text("not a key")
            run = lambda code: plugins.run_full(code, Path(d))   # noqa: E731
            self.assertEqual(run("result = 6 * 7")["result"]["result"], 42)
            self.assertTrue(run("open('a.txt','w').write('hi')\nresult = 1")["ok"])
            self.assertFalse(run(f"import os\nos.remove(r'{victim}')")["ok"])
            self.assertFalse(run(f"open(r'{victim}','w').write('gone')")["ok"])
            self.assertFalse(run(f"result = open(r'{Path(outside) / '.ssh' / 'id_test'}').read()")["ok"])
            self.assertFalse(run(f"import subprocess\nsubprocess.run(['cmd','/c','del',r'{victim}'])")["ok"])
            self.assertEqual(victim.read_text(), "x")


class ProgramsTest(unittest.TestCase):
    def test_first_run_waits_then_runs_once_allowed(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as ws:
            prog = Path(ws) / "hi.py"
            prog.write_text("import time\ntime.sleep(30)\n")
            p = Programs(Path(home))
            out = p.start(Path(ws), "hi.py")
            self.assertTrue(out["waiting_for_ok"])
            key = p.state()["waiting"][0]["id"]
            p.judge(key, True)
            try:
                self.assertTrue(p.start(Path(ws), "hi.py")["started"])
            finally:
                p.stop()
            prog.write_text("import time\ntime.sleep(31)\n")          # a changed version asks again
            self.assertTrue(p.start(Path(ws), "hi.py")["waiting_for_ok"])

    def test_full_access_skips_the_ok(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as ws:
            (Path(ws) / "hi.py").write_text("import time\ntime.sleep(30)\n")
            p = Programs(Path(home), full_access=lambda: True)
            try:
                self.assertTrue(p.start(Path(ws), "hi.py")["started"])
            finally:
                p.stop()


if __name__ == "__main__":
    unittest.main()
