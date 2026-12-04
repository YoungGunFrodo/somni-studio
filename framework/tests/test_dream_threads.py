"""Dreaming asks a teacher server in parallel, never the in-process teacher (one model, one GPU)."""
import threading
import unittest

from sleepai.sleep.dreaming import _dream_questions


class Teacher:
    def __init__(self, url):
        self.url, self.threads = url, set()

    def dream_questions(self, memory, n):
        self.threads.add(threading.get_ident())
        return [f"q{memory}"]


class DreamThreadsTest(unittest.TestCase):
    def test_in_process_teacher_runs_on_one_thread(self):
        t = Teacher("in-process")
        out = _dream_questions(t, list(range(20)), 1)
        self.assertEqual(t.threads, {threading.get_ident()})
        self.assertEqual(out[0], (0, "q0"))

    def test_server_teacher_is_still_asked_in_parallel(self):
        t = Teacher("http://127.0.0.1:8080")
        out = _dream_questions(t, list(range(20)), 1)
        self.assertNotIn(threading.get_ident(), t.threads)
        self.assertEqual(len(out), 20)


class LoadLockTest(unittest.TestCase):
    def test_concurrent_loads_of_one_model_load_it_once(self):
        from sleepai.models import hf
        calls = []
        old = hf._load_locked

        def slow(base, adapter, dtype=None):
            if (base, adapter) not in hf._CACHE:
                calls.append(1)
                threading.Event().wait(0.05)
                hf._CACHE[(base, adapter)] = ("m", "t")
            return hf._CACHE[(base, adapter)]
        hf._load_locked = slow
        try:
            ts = [threading.Thread(target=hf._load, args=("b", "lock-test")) for _ in range(6)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        finally:
            hf._load_locked = old
            hf._CACHE.pop(("b", "lock-test"), None)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
