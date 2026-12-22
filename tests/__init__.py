"""Tests never read the user's own studio.json (2026-12-04: test_sleep_runner picked up the live
somni.skills_in_sleep and ran a skills phase): settings come from a file that does not exist, so defaults."""
import os
import tempfile
from pathlib import Path

os.environ["SOMNI_STUDIO_CONFIG"] = str(Path(tempfile.gettempdir()) / "somni-studio-tests-no-settings.json")
