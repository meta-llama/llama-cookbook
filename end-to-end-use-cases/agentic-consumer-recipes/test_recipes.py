import unittest
from recipes import story, concierge, scripted


class RecipeTests(unittest.TestCase):
    def test_scripted(self):
        self.assertEqual(len(story(scripted)["story"]), 2)
        self.assertEqual(concierge(scripted)["total_minor"], 1800)
        self.assertEqual(concierge(scripted)["external_actions"], [])

    def test_unknown_character(self):
        with self.assertRaises(ValueError):
            story(lambda *_: {"scenes": [{"title": "x", "summary": "y", "characters": ["unknown"]}]})

    def test_constraints(self):
        for ids in (["gallery"], ["cinema", "cinema"], ["unknown"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                concierge(lambda *_: {"activity_ids": ids})


if __name__ == "__main__":
    unittest.main()
