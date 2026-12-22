"""The workspace holds the notes Somni saves for the user (file_write: "when the user asks you to write, save, note
down"), so file_read's "your own files ... you or the teacher wrote" was wrong about what it reads (2026-12-13: on
the model's own lookup queries, an accurate description raised meaning lookup 61% -> 71% on held-back requests).
Applied after round 3, so the rounds kept one set of descriptions."""
from pathlib import Path
p = Path(__file__).resolve().parents[2] / "somni_studio" / "tools" / "catalog.py"
s = p.read_text(encoding="utf-8")
old_read = ('''"Read one of your own files (in your workspace): notes, lists, code, documents "
         "you or the teacher wrote."''')
new_read = ('''"Read a file in your workspace: the notes, lists, diaries, plans and documents "
         "kept there (the ones you saved for the user and your own), and code."''')
old_list = '''"List the files in your workspace (or one folder of it)."'''
new_list = '''"List the files in your workspace (or one folder of it): the notes, lists and documents kept there."'''
if old_read in s:
    s = s.replace(old_read, new_read)
if old_list in s:
    s = s.replace(old_list, new_list)
p.write_text(s, encoding="utf-8")
print("file_read:", new_read in s, "file_list:", new_list in s)
