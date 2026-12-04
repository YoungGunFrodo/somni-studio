"""What news the user cares about: learned from what they ask, muted when they say so."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.integrations import news
from somni_studio.news_taste import HALF_LIFE_DAYS, NewsTaste
from somni_studio.tools.catalog import ToolContext, run_tool


def ctx(taste, question):
    return ToolContext(integration_config=lambda _id: {}, integration_ready=lambda _id: True,
                       allowed_domains=frozenset(), question=question, news_taste=taste)


STORIES = [{"title": "Local team wins in overtime", "source": "A", "when": ""},
           {"title": "AMD launches a new graphics card", "source": "B", "when": ""},
           {"title": "Celebrity gossip roundup", "source": "C", "when": ""}]


class TasteTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.now = [1_000_000.0]
        self.taste = NewsTaste(Path(self.dir.name) / "taste.json", clock=lambda: self.now[0])

    def tearDown(self):
        self.dir.cleanup()

    def test_asking_makes_it_a_favourite_that_fades(self):
        self.taste.like("AMD")
        self.assertEqual(self.taste.favourites(), ["amd"])
        self.now[0] += 86400 * HALF_LIFE_DAYS * 2           # two half-lives, not asked again
        self.assertEqual(self.taste.favourites(), [])

    def test_muted_topics_are_left_out_and_it_persists(self):
        self.taste.less("celebrity gossip")
        again = NewsTaste(Path(self.dir.name) / "taste.json")
        self.assertEqual([s["title"] for s in again.keep(STORIES)][:2],
                         ["Local team wins in overtime", "AMD launches a new graphics card"])
        self.assertEqual(len(again.keep(STORIES)), 2)
        again.more("celebrity gossip")
        self.assertEqual(len(again.keep(STORIES)), 3, "asking for more unmutes it")

    def test_the_news_tool_counts_only_the_users_own_topics(self):
        with mock.patch.object(news, "headlines", return_value=STORIES):
            run_tool("news", {"topic": "AMD"}, ctx(self.taste, "any news on AMD?"))
            run_tool("news", {"topic": "the economy"}, ctx(self.taste, "what's in the news?"))
        self.assertEqual(self.taste.favourites(), ["amd"], "a topic the model picked is not the user's")

    def test_less_needs_the_user_to_say_so(self):
        from somni_studio.tools.catalog import BY_NAME
        self.assertTrue(BY_NAME["news"].needs_asking({"topic": "sports", "preference": "less"}),
                        "a taste changes only when asked (the agent's check)")
        done = run_tool("news", {"topic": "sports", "preference": "less"},
                        ctx(self.taste, "stop telling me about sports"))
        self.assertTrue(done.ok)
        self.assertEqual(self.taste.muted, ["sports"])

    def test_the_briefing_adds_favourites_and_drops_muted(self):
        self.taste.like("AMD")
        self.taste.like("AMD")
        self.taste.less("gossip")
        asked = []

        def headlines(topic="", limit=6):
            asked.append(topic)
            return STORIES
        with mock.patch.object(news, "headlines", side_effect=headlines):
            record = run_tool("briefing", {"place": "", "topics": "Home Assistant"}, ctx(self.taste, "brief me"))
        self.assertTrue(record.ok)
        self.assertEqual(asked, ["", "Home Assistant", "amd"])
        self.assertNotIn("Celebrity gossip roundup", [s["title"] for s in record.result["top_stories"]])
        self.assertIn("gossip", record.result["not_wanted"])


if __name__ == "__main__":
    unittest.main()
