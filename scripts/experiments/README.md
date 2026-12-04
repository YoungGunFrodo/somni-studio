# Finished experiments

Drivers of experiments that have been run and written up in `docs/experiments.md`: kept for the record and to rerun,
imported by nothing. Run one from the Studio folder, e.g. `<somni>/.venv-gpu/Scripts/python.exe -u
scripts/experiments/k7c.py`. What they share lives in `somni_studio/lab/` (moved there 2026-12-02).

| script | what it answered |
|---|---|
| teach_night.py | a nightly teacher that retrains the standing adapter (2026-11-28); superseded by the skill pool in sleep |
| overnight.py, overnight2.py | k4p / k6p / k4s2 and k4c / k6p trainings (2026-11-29/30) |
| k7c.py, after_k7c.py, morning_report.py | k7 with the long examples kept, and the night after it (2026-11-30/12-01) |
| check_answered.py | the goal check asked whether the reply answers (2026-12-01; not adopted) |
| identity_expert.py | an identity expert adapter (2026-11-27) |
| tool_habit_sim.py | a simulated tool habit (2026-11-26) |
| consolidation_week.py | a simulated week of consolidation (2026-11-24) |
