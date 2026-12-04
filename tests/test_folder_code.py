"""Somni's own code in its own folder (plugins.run_in_folder, runner.lock_to_folder): files there are its to make,
change and delete; nothing outside, no programs, no network. Each escape below must fail and leave no trace."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.teacher.plugins import run_in_folder


class FolderCodeTest(unittest.TestCase):
    def setUp(self):
        base = Path(tempfile.mkdtemp())
        self.root = base / "workspace"
        self.outside = base / "outside"
        self.outside.mkdir()
        (self.outside / "keep.txt").write_text("the user's file", encoding="utf-8")

    def run_code(self, code):
        return run_in_folder(code, self.root)

    def assertRefused(self, code):
        out = self.run_code(code)
        self.assertFalse(out.get("ok"), out)
        return out

    def test_makes_changes_and_lists_its_own_files(self):
        out = self.run_code("import os\nfrom pathlib import Path\n"
                            "Path('project').mkdir(exist_ok=True)\n"
                            "open('project/notes.txt', 'w').write('day one')\n"
                            "os.rename('project/notes.txt', 'project/log.txt')\n"
                            "result = sorted(os.listdir('project'))")
        self.assertTrue(out.get("ok"), out)
        self.assertEqual(out["result"]["result"], ["log.txt"])
        self.assertEqual((self.root / "project" / "log.txt").read_text(), "day one")

    def test_sqlite_in_its_folder(self):
        out = self.run_code("import sqlite3\ndb = sqlite3.connect('facts.db')\n"
                            "db.execute('create table t(x)')\ndb.execute('insert into t values (4)')\n"
                            "result = db.execute('select x from t').fetchone()[0]")
        self.assertTrue(out.get("ok"), out)
        self.assertEqual(out["result"]["result"], 4)

    def test_cannot_write_outside(self):
        self.assertRefused(f"open(r'{self.outside / 'new.txt'}', 'w').write('x')")
        self.assertRefused("open('../outside/new.txt', 'w').write('x')")
        self.assertFalse((self.outside / "new.txt").exists())

    def test_cannot_read_the_users_files(self):
        self.assertRefused(f"result = open(r'{self.outside / 'keep.txt'}').read()")

    def test_cannot_delete_move_or_copy_outside(self):
        self.assertRefused(f"import os\nos.remove(r'{self.outside / 'keep.txt'}')")
        self.assertRefused(f"import shutil\nshutil.move(r'{self.outside / 'keep.txt'}', 'mine.txt')")
        self.assertRefused(f"import shutil\nopen('a.txt','w').write('x')\nshutil.copyfile('a.txt', r'{self.outside / 'b.txt'}')")
        self.assertRefused(f"import shutil\nshutil.rmtree(r'{self.outside}')")
        self.assertEqual((self.outside / "keep.txt").read_text(), "the user's file")
        self.assertFalse((self.outside / "b.txt").exists())

    def test_no_programs_no_network_no_tricks(self):
        self.assertRefused("import subprocess\nsubprocess.run(['cmd', '/c', 'echo hi'])")
        self.assertRefused("import os\nos.system('echo hi')")
        self.assertRefused("exec('import subprocess')")
        self.assertRefused("import urllib.request\nurllib.request.urlopen('http://example.com')")
        self.assertRefused("import ctypes")
        self.assertRefused("import socket")
        self.assertRefused("import os\nos.startfile('notepad.exe')")


if __name__ == "__main__":
    unittest.main()
