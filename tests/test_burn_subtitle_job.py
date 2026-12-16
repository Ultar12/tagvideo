import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from remote_worker import burn_subtitle_job


class BurnSubtitleJobTests(unittest.TestCase):
    def test_burns_supplied_ass_without_transcription(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "input.video").write_bytes(b"video")
            (job_dir / "captions.ass").write_text("[Script Info]\n", encoding="utf-8")

            with patch("remote_worker.run_ffmpeg") as run_ffmpeg:
                output = burn_subtitle_job(
                    job_dir,
                    {"input": "input.video", "captions": "captions.ass"},
                    {},
                )

            self.assertEqual(output.name, "captioned.mp4")
            command = run_ffmpeg.call_args.args[0]
            self.assertIn(str(job_dir / "input.video"), command)
            self.assertTrue(any("captions.ass" in arg for arg in command))

    def test_rejects_non_ass_caption_upload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "input.video").write_bytes(b"video")
            (job_dir / "captions.srt").write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "ASS"):
                burn_subtitle_job(
                    job_dir,
                    {"input": "input.video", "captions": "captions.srt"},
                    {},
                )


if __name__ == "__main__":
    unittest.main()
