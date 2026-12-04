"""tools.agent and mind.adapters: settings with checked values (were environment switches only)."""
import unittest

from somni_studio.settings import MindSettings, SettingsError, ToolSettings


class AgentSettingTest(unittest.TestCase):
    def test_defaults_and_checked_values(self):
        self.assertEqual(ToolSettings().agent, "loop")
        self.assertFalse(MindSettings().adapters)
        ToolSettings(agent="planner").validate()
        with self.assertRaises(SettingsError):
            ToolSettings(agent="react").validate()


if __name__ == "__main__":
    unittest.main()
