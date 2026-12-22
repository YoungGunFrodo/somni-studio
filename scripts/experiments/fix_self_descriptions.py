"""Make the self tools' lookup words and descriptions say what each really reports (2026-12-15; applied between
tests, never during one). Found by the self-look test: asked about disk space, RAM or the operating system, the
lookup offered system_status (it said "use it for questions about yourself" and was tagged "memory", but reports
Somni's own systems: model, memories, connections) and computer_info (tagged "hardware cpu", but reports location
and time), never look_at_myself, whose description already covers the computer; free disk was 0/25 and the OS
4/25 untrained, 0/8 each in practice, so there was nothing to learn from. Same kind of fix as the file tools'
descriptions (12-14, 70 -> 75 untrained). Run once: python scripts/experiments/fix_self_descriptions.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EDITS = {
    ROOT / "somni_studio" / "tools" / "lookup.py": [
        ('"look_at_myself": "myself who what am i my body brain model computer graphics card hardware history how was i "\n'
         '                      "made built design my mind sleeps runs crashed",',
         '"look_at_myself": "myself who what am i my body brain model computer graphics card hardware history how was i "\n'
         '                      "made built design my mind sleeps runs crashed disk drive space free storage ram gb "\n'
         '                      "processor cpu cores operating system windows mac linux os conversations talked times",'),
        ('"system_status": "status system model gpu memory connected working version health you yourself can do "',
         '"system_status": "status system model gpu memories connected working version health you yourself can do "'),
        ('"computer_info": "computer pc location where town city machine hardware cpu",',
         '"computer_info": "computer pc location where town city time zone date",'),
    ],
    ROOT / "somni_studio" / "tools" / "catalog.py": [
        ('"connected, voice and listening, sleep, and the graphics card. Use it for questions about yourself.",',
         '"connected, voice and listening, sleep, and the graphics card. For the computer itself (its disk, '
         'memory (RAM), operating system, processor), your model and your history, look_at_myself.",'),
    ],
}

for path, pairs in EDITS.items():
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        assert text.count(old) == 1, (path.name, old[:60])
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
print("applied")
