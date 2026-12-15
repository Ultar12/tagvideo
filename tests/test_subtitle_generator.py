import unittest

from subtitle_generator import _group_words_into_captions


class SubtitleGroupingTests(unittest.TestCase):
    def test_keeps_standalone_punctuation_with_previous_word(self):
        words = [
            {"word": "Keep", "start": 0.0, "end": 0.2},
            {"word": "this", "start": 0.2, "end": 0.4},
            {"word": "sentence", "start": 0.4, "end": 0.7},
            {"word": ".", "start": 0.7, "end": 0.72},
            {"word": "Next", "start": 0.9, "end": 1.1},
        ]
        captions = _group_words_into_captions(words, is_vertical=False)
        self.assertEqual(captions[0]["text"], "Keep this sentence.")
        self.assertAlmostEqual(captions[0]["start"], 0.06)
        self.assertAlmostEqual(captions[0]["end"], 0.82)
        self.assertNotEqual(captions[1]["text"], ".")


if __name__ == "__main__":
    unittest.main()
