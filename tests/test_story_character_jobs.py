"""Unit tests for the TG_TAG-delegated story/character/story_cues jobs.

TG_TAG (Heroku) plans; tagvideo (EC2) renders. These tests patch the
actual Remotion/Whisper calls so they run without Node or a Whisper model.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from remote_worker import _canvas_from_options, character_job, story_cues_job, story_job
from story_video import StoryJobResult


class CanvasFromOptionsTests(unittest.TestCase):
    def test_named_canvas(self):
        canvas = _canvas_from_options({"canvas": "16:9"})
        self.assertEqual((canvas.width, canvas.height), (1920, 1080))

    def test_explicit_dimensions(self):
        canvas = _canvas_from_options({"width": 720, "height": 1280})
        self.assertEqual((canvas.width, canvas.height), (720, 1280))

    def test_default_is_vertical(self):
        canvas = _canvas_from_options({})
        self.assertEqual((canvas.width, canvas.height), (1080, 1920))


class StoryJobTests(unittest.TestCase):
    def test_requires_audio_plan_and_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "master.mp3").write_bytes(b"audio")
            with self.assertRaisesRegex(RuntimeError, "plan"):
                story_job(job_dir, {"audio": "master.mp3"}, {})
            with self.assertRaisesRegex(RuntimeError, "image"):
                story_job(
                    job_dir, {"audio": "master.mp3"},
                    {"plan": {"scenes": [{"start": 0, "end": 1}]}, "image_files": {}},
                )

    def test_renders_from_plan(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "master.mp3").write_bytes(b"audio")
            (job_dir / "bg.png").write_bytes(b"png")
            (job_dir / "police.png").write_bytes(b"png")
            plan = {"scenes": [{"start": 0.0, "end": 2.0, "characters": []}]}
            fake_result = StoryJobResult(
                video_path=str(job_dir / "story_video.mp4"), engine="remotion",
                duration=2.0, scene_count=1, line_count=0, character_count=0,
                width=1080, height=1920, audio_source="uploaded",
            )
            with patch("remote_worker.render_story_from_plan", return_value=fake_result) as render:
                output = story_job(
                    job_dir, {"audio": "master.mp3"},
                    {
                        "plan": plan,
                        "image_files": {"background": "bg.png", "police_talk": "police.png"},
                        "timed_lines": [{"speaker": "Policeman", "text": "Hi", "start": 0, "end": 2}],
                        "canvas": "16:9",
                    },
                )
            self.assertEqual(output.name, "story_video.mp4")
            kwargs = render.call_args.kwargs
            self.assertEqual(set(kwargs["images"]), {"background", "police_talk"})
            self.assertEqual((kwargs["canvas"].width, kwargs["canvas"].height), (1920, 1080))


class CharacterJobTests(unittest.TestCase):
    def test_requires_plan_beats(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "master.mp3").write_bytes(b"audio")
            with self.assertRaisesRegex(RuntimeError, "beats"):
                character_job(job_dir, {"audio": "master.mp3"}, {"plan": {}})

    def test_renders_with_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "master.mp3").write_bytes(b"audio")
            (job_dir / "char.png").write_bytes(b"png")
            with patch("remote_worker.probe_media_duration", return_value=4.0), \
                    patch("remote_worker.render_with_remotion") as render:
                output = character_job(
                    job_dir, {"audio": "master.mp3", "image": "char.png"},
                    {
                        "plan": {"beats": [{"at": 0, "kind": "enter"}]},
                        "cues": [{"start": 0.1, "end": 1.0, "text": "hello"}],
                        "canvas": "16:9",
                    },
                )
            self.assertEqual(output.name, "character_video.mp4")
            kwargs = render.call_args.kwargs
            self.assertEqual((kwargs["width"], kwargs["height"]), (1920, 1080))
            self.assertEqual(kwargs["cues"], [(0.1, 1.0, "hello")])


class StoryCuesJobTests(unittest.TestCase):
    def test_writes_json_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            (job_dir / "master.mp3").write_bytes(b"audio")
            fake = [{"start": 0.0, "end": 1.5, "text": "hello there"}]
            with patch("remote_worker.transcribe_story_cues", return_value=fake):
                output = story_cues_job(job_dir, {"audio": "master.mp3"}, {})
            self.assertEqual(output.name, "story_cues.json")
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"cues": fake})


if __name__ == "__main__":
    unittest.main()
