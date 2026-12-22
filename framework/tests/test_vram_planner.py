"""Training steps sized from measured VRAM per token, never by running out (resources.VramPlanner, CHANGES 17)."""
import unittest

from sleepai.resources import VramPlanner

GB, MB = 2 ** 30, 2 ** 20


class VramPlannerTest(unittest.TestCase):
    def test_before_measuring_only_small_steps(self):
        p = VramPlanner(8 * GB)
        self.assertTrue(p.fits(1, 256))
        self.assertFalse(p.fits(1, 3500))          # a long example is never tried blind
        self.assertFalse(p.fits(4, 256))
        self.assertEqual(p.micro_batch(4, 3500), 0)

    def test_measured_cost_decides(self):
        p = VramPlanner(8 * GB)                     # plans to stay under 6 GB
        p.observe(1, 512, 512 * 2 * MB)             # 2 MB a token at 512
        self.assertTrue(p.fits(1, 1024))            # 1024 x 2 MB x 2 (longer than measured) = 4 GB
        self.assertFalse(p.fits(1, 2048))           # 2048 x 2 MB x 4 = 16 GB
        p.observe(1, 2048, 2048 * 2 * MB)           # measured: it really is 2 MB a token at 2048
        self.assertFalse(p.fits(1, 3500))           # 3500 x 2 MB x 1.7 = 11.7 GB
        self.assertTrue(p.fits(1, 2048))

    def test_a_flat_measured_trend_lets_longer_lengths_through(self):
        p = VramPlanner(4 * GB)                     # plans to stay under 3 GB
        p.observe(1, 256, 256 * 0.9 * MB)
        self.assertFalse(p.fits(1, 2048))           # one measurement: assume cost per token doubles per doubling
        p.observe(1, 512, 512 * 0.9 * MB)           # measured flat
        self.assertTrue(p.fits(1, 1024))            # 1024 x 0.9 MB x 1.25 (safety) = 1.1 GB
        self.assertTrue(p.fits(1, 2048))            # 2048 x 0.9 MB x 1.56 = 2.9 GB
        self.assertFalse(p.fits(1, 4096))           # 4096 x 0.9 MB x 1.95 = 7 GB

    def test_cost_is_the_worst_seen(self):
        p = VramPlanner(8 * GB)
        p.observe(1, 512, 512 * 4 * MB)
        p.observe(1, 512, 512 * 1 * MB)
        self.assertEqual(p.per_token, 4 * MB)

    def test_grows_gradually(self):
        p = VramPlanner(8 * GB)
        p.observe(1, 256, 256 * 1 * MB)             # 1 MB a token: 6 GB would hold ~6000 tokens
        self.assertEqual(p.allowed_tokens, 384)    # but only 1.5x more next time
        self.assertEqual(p.micro_batch(4, 256), 1)
        for _ in range(5):
            p.observe(1, 256, 256 * 1 * MB)
        self.assertGreaterEqual(p.micro_batch(4, 256), 4)

    def test_backs_down_when_others_take_memory(self):
        p = VramPlanner(8 * GB)
        for _ in range(8):
            p.observe(1, 512, 512 * 1 * MB)
        self.assertEqual(p.micro_batch(8, 512), 8)
        self.assertTrue(p.update_room(1 * GB))     # a game took the card
        self.assertLessEqual(p.micro_batch(8, 512), 1)
        self.assertEqual(p.micro_batch(8, 2048), 0)

    def test_over_the_line_backs_down_at_once(self):
        p = VramPlanner(4 * GB)                     # plans to stay under 3 GB
        p.observe(1, 1024, 4 * GB)                  # a step that went over
        self.assertFalse(p.fits(1, 1024))
        self.assertLessEqual(p.allowed_tokens, 1024)

    def test_ladder_doubles_to_the_longest(self):
        self.assertEqual(VramPlanner(GB).ladder(3500), [256, 512, 1024, 2048, 3500])
        self.assertEqual(VramPlanner(GB).ladder(100), [100])

    def test_a_fixed_cost_is_not_charged_to_every_token(self):
        # The 9B (2026-12-04): ~240 MB of gradients whatever the length, ~0.5 MB a token on top. Dividing the whole
        # peak by 64 tokens read as 4.3 MB a token and capped training at 128 tokens.
        p = VramPlanner(1.6 * GB)                   # plans to stay under 1.2 GB
        p.observe(1, 64, 240 * MB + 64 * 0.5 * MB)
        p.observe(1, 128, 240 * MB + 128 * 0.5 * MB)
        self.assertAlmostEqual(p.fixed / MB, 240, delta=1)
        self.assertAlmostEqual(p.per_token / MB, 0.5, delta=0.01)
        self.assertTrue(p.fits(1, 512))             # 240 + 512 x 0.5 x 1.25^2 MB ~ 640 MB
        self.assertFalse(p.fits(1, 4096))

    def test_a_cost_growing_faster_than_length_gets_no_fixed_part(self):
        p = VramPlanner(8 * GB)
        p.observe(1, 256, 256 * 256 * 8 * 1024)    # grows with the square of the length
        p.observe(1, 512, 512 * 512 * 8 * 1024)
        self.assertEqual(p.fixed, 0.0)
        self.assertGreaterEqual(p.predict(1, 1024), 1024 * 1024 * 8 * 1024)   # never under the true cost

    def test_the_fixed_part_never_takes_the_whole_step(self):
        p = VramPlanner(8 * GB)
        p.observe(1, 64, 100 * MB)
        p.observe(1, 128, 100 * MB)                 # flat: all of it looks fixed
        self.assertLessEqual(p.fixed, 90 * MB)
        self.assertGreater(p.per_token, 0)

    def test_distrust_after_running_out(self):
        p = VramPlanner(4 * GB)
        p.observe(1, 512, 512 * MB)
        before = p.predict(1, 512)
        p.distrust(1.5)
        self.assertAlmostEqual(p.predict(1, 512), before * 1.5)
        p.observe(1, 512, 512 * MB)                 # a later measurement does not undo it
        self.assertAlmostEqual(p.predict(1, 512), before * 1.5)


if __name__ == "__main__":
    unittest.main()
