import unittest

from sleepai.lookup import recall_left

DOG = "The user's dog Losa is 5 years old and is scared of mirrors."


class RecallLeftTest(unittest.TestCase):
    def test_naming_one_detail_to_ask_another_is_kept(self):
        self.assertTrue(recall_left("How old is the user's dog Losa?", DOG, "user/dog"))
        self.assertTrue(recall_left("What is the user's dog called?", DOG, "user/dog"))

    def test_giving_everything_away_is_dropped(self):
        self.assertFalse(recall_left("Is the user's dog Losa 5 years old and scared of mirrors?", DOG, "user/dog"))
        self.assertFalse(recall_left("I know the user has a friend named Sam. What's the name of that friend?",
                                     "The user has a friend named Sam.", "user/friend"))


if __name__ == "__main__":
    unittest.main()
