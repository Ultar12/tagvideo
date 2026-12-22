import unittest

from beat_montage import _select_spaced_cut_times


class BeatCadenceTests(unittest.TestCase):
    def test_selects_strongest_real_hit_in_each_two_to_three_second_window(self):
        peaks = [
            (1.2, 9.0), (2.1, 1.0), (2.4, 5.0), (2.8, 3.0),
            (4.6, 2.0), (5.0, 8.0), (5.4, 1.0), (7.6, 7.0),
        ]
        cuts = _select_spaced_cut_times(peaks)
        self.assertEqual(cuts, [2.4, 5.0, 7.6])
        gaps = [right - left for left, right in zip([0.0, *cuts], cuts)]
        self.assertTrue(all(2.0 <= gap <= 3.0 for gap in gaps))

    def test_does_not_invent_cut_when_no_real_hit_falls_in_window(self):
        self.assertEqual(_select_spaced_cut_times([(1.0, 10.0), (3.2, 4.0)]), [])


if __name__ == "__main__":
    unittest.main()
