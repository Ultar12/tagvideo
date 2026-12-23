import unittest
from unittest.mock import patch

from beat_montage import _render_beat_segment


class AspectPreservationTests(unittest.TestCase):
    def test_photo_montage_segment_fits_and_pads_source(self):
        with patch("beat_montage._run") as run:
            _render_beat_segment("photo.jpg", "out.mp4", 2.0, 2560, 1440, 30)

        command = run.call_args.args[0]
        video_filter = command[command.index("-vf") + 1]
        self.assertIn("force_original_aspect_ratio=decrease", video_filter)
        self.assertIn("pad=2560:1440", video_filter)
        self.assertNotIn("crop=2560:1440", video_filter)

    def test_video_montage_fits_and_pads_before_motion_crop(self):
        with patch("beat_montage._get_duration", return_value=8.0), patch("beat_montage._run") as run:
            _render_beat_segment("clip.mp4", "out.mp4", 2.0, 2560, 1440, 30)

        command = run.call_args.args[0]
        video_filter = command[command.index("-vf") + 1]
        scale = video_filter.index("force_original_aspect_ratio=decrease")
        pad = video_filter.index("pad=2560:1440")
        motion_crop = video_filter.index("crop=w=2560:h=1440")
        self.assertLess(scale, pad)
        self.assertLess(pad, motion_crop)


if __name__ == "__main__":
    unittest.main()
