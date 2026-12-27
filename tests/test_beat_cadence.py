import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from beat_montage import (
    _build_montage_cut_boundaries,
    _select_spaced_cut_times,
    build_beat_montage,
)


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

    def test_zero_detected_beats_still_schedule_every_album_photo(self):
        boundaries = _build_montage_cut_boundaries(12.0, [], fps=30, minimum_segments=4)
        self.assertEqual(len(boundaries) - 1, 4)
        self.assertEqual(boundaries[0], 0.0)
        self.assertEqual(boundaries[-1], 12.0)
        self.assertTrue(all(round(point * 30) == point * 30 for point in boundaries))

    def test_sparse_beats_are_preserved_and_filled_to_photo_count(self):
        boundaries = _build_montage_cut_boundaries(12.0, [4.0], fps=30, minimum_segments=4)
        self.assertGreaterEqual(len(boundaries) - 1, 4)
        self.assertIn(4.0, boundaries)
        self.assertEqual(boundaries[0], 0.0)
        self.assertEqual(boundaries[-1], 12.0)

    def test_existing_beats_are_not_replaced_when_they_are_sufficient(self):
        boundaries = _build_montage_cut_boundaries(12.0, [3.0, 6.0, 9.0], fps=30, minimum_segments=3)
        self.assertEqual(boundaries, [0.0, 3.0, 6.0, 9.0, 12.0])

    def test_zero_beats_renders_each_album_photo_instead_of_only_the_first(self):
        images = ["first.jpg", "second.jpg", "third.jpg", "fourth.jpg"]
        rendered_images = []

        def record_render(media, *args, **kwargs):
            rendered_images.append(media)

        with tempfile.TemporaryDirectory(prefix="tagvideo-sparse-beats-") as temp_dir:
            with patch("beat_montage.prepare_music_track", return_value=12.0), \
                 patch("beat_montage.detect_bass_beats", return_value=[]), \
                 patch("beat_montage._render_beat_segment", side_effect=record_render), \
                 patch("beat_montage._run"):
                result = build_beat_montage(
                    images,
                    "music.m4a",
                    str(Path(temp_dir) / "out.mp4"),
                    work_dir=str(Path(temp_dir) / "work"),
                    add_reverb=False,
                    width=320,
                    height=180,
                    fps=30,
                )

        self.assertEqual(rendered_images[:len(images)], images)
        self.assertEqual(result["beat_cuts"], len(images) - 1)


if __name__ == "__main__":
    unittest.main()
