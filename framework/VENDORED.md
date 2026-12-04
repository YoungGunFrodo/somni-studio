# The framework, inside Somni Studio

A copy of the Somni sleep-learning framework (`sleepai`), taken on 2026-12-02 from the user's framework repository at
commit `0b188d4` ("Lists and how-tos are looked up, never trained; a lookup-reading gate guards them").

Only this copy is edited (the user, 2026-12-02: "edit the version that lives inside this somni studio project"); the
user's own framework folder is never changed. Studio imports `sleepai` from here (settings `somni.framework`); the
Python environment and the llama.cpp tools still come from the framework folder (`somni.repo`), read-only.

Changes made here since the copy are listed in `CHANGES.md`, each with its reason and test, so they can be offered
back to the original framework later.
