import unittest

from somni_studio.engine import working_memory as wm


def task(n_steps: int) -> list[dict]:
    """A request and n tool steps, each with a thought, a long argument and a long result."""
    out = [{"role": "system", "content": "sys"}, {"role": "user", "content": "do the job"}]
    for i in range(n_steps):
        out.append({"role": "assistant", "content": "", "reasoning_content": f"thought {i}",
                    "tool_calls": [{"id": f"c{i}", "type": "function",
                                    "function": {"name": "file_write",
                                                 "arguments": {"path": f"f{i}.txt", "content": "x" * 1000}}}]})
        out.append({"role": "tool", "tool_call_id": f"c{i}", "name": "file_write", "content": f"r{i}:" + "y" * 1000})
    return out


class WorkingMemoryTest(unittest.TestCase):
    def test_short_tasks_are_shown_whole(self):
        for n in range(wm.KEEP_FULL + wm.FOLD_EVERY):
            m = task(n)
            self.assertIs(wm.view(m), m)

    def test_old_steps_become_one_note_and_recent_stay_whole(self):
        n = wm.KEEP_FULL + wm.FOLD_EVERY
        m = task(n)
        v = wm.view(m)
        self.assertEqual(v[:2], m[:2])                    # the request is never shortened
        note = v[2]
        self.assertEqual(note["role"], "system")
        self.assertTrue(note["content"].startswith(wm.NOTES_HEAD))
        lines = note["content"].splitlines()[1:]
        self.assertEqual(len(lines), wm.FOLD_EVERY)       # one line a step, its call and its result
        self.assertIn("file_write(path=\"f0.txt\"", lines[0])
        self.assertIn("-> r0:", lines[0])
        self.assertTrue(all(len(x) < wm.ARG_CHARS + wm.RESULT_CHARS + 40 for x in lines))
        self.assertEqual(v[3:], m[2 + 2 * wm.FOLD_EVERY:])  # the newest steps exactly as they were, thoughts too

    def test_twenty_steps_stay_small(self):
        whole = sum(len(str(x)) for x in task(20))
        seen = sum(len(str(x)) for x in wm.view(task(20)))
        self.assertLess(seen, whole / 2.5)

    def test_pure_and_input_untouched(self):
        m = task(20)
        before = repr(m)
        self.assertEqual(wm.view(m), wm.view(m))
        self.assertEqual(repr(m), before)

    def test_prefix_changes_only_when_a_block_folds(self):
        changes = 0
        for n in range(1, 21):
            a, b = wm.view(task(n - 1)), wm.view(task(n))
            if b[:len(a)] != a:
                changes += 1
        self.assertEqual(changes, wm.folded_count(20) // wm.FOLD_EVERY)

    def test_notes_keep_own_notes_and_words(self):
        m = task(1) + [{"role": "system", "content": "(My own thought, not something the user said: x failed)"},
                       {"role": "assistant", "content": "working on it"}]
        text = wm.notes(m[2:])
        self.assertIn("x failed", text)
        self.assertIn("I said: working on it", text)


if __name__ == "__main__":
    unittest.main()
