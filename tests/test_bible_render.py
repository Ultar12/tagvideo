import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from photo_video import (
    BIBLE_XFADE_TRANSITIONS,
    build_bible_photo_video_ffmpeg_command,
    build_bible_video_montage_ffmpeg_command,
)
from remote_worker import load_visual_plan, render_job
from visual_matcher import build_visual_plan


class BibleRenderCommandTests(unittest.TestCase):
    def test_visual_matching_repeats_only_after_unique_images_are_used(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-visual-match-") as temp_dir:
            root = Path(temp_dir)
            image_paths = []
            for index in range(3):
                path = root / f"image-{index}.jpg"
                path.touch()
                image_paths.append(str(path))
            cues = [
                {"start": index * 5, "end": (index + 1) * 5, "text": f"scene {index}"}
                for index in range(6)
            ]
            plan = build_visual_plan(image_paths, cues, duration_seconds=30, seed=7)
            media = [entry["media"] for entry in plan]
            self.assertGreaterEqual(len(media), 3)
            self.assertEqual(len(set(media[:3])), 3)
            self.assertTrue(all("query" in entry and "slot" in entry for entry in plan))
            for index, item in enumerate(media):
                if item in media[:index]:
                    self.assertEqual(set(media[:index]), {Path(path).name for path in image_paths})
                    break

    def test_visual_plan_holds_short_visuals_for_random_seven_to_eight_seconds(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-visual-plan-") as temp_dir:
            root = Path(temp_dir)
            for name in ("one.jpg", "two.jpg", "three.jpg"):
                (root / name).touch()
            plan_path = root / "plan.json"
            plan_path.write_text(
                '[{"media":"one.jpg","start":0,"end":2},'
                '{"media":"two.jpg","start":2,"end":4},'
                '{"media":"three.jpg","start":4,"end":12}]',
                encoding="utf-8",
            )
            segments = load_visual_plan(
                root, plan_path.name, [str(root / name) for name in ("one.jpg", "two.jpg", "three.jpg")], 12,
            )
            self.assertGreaterEqual(segments[0][2], 7.0)
            self.assertLessEqual(segments[0][2], 8.0)
            self.assertAlmostEqual(sum(item[2] for item in segments), 12.0)

    def test_unused_uploads_fill_remaining_slots_before_repeats(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-unique-slots-") as temp_dir:
            root = Path(temp_dir)
            names = [f"image-{index}.jpg" for index in range(5)]
            for name in names:
                (root / name).touch()
            plan_path = root / "plan.json"
            plan_path.write_text(
                '[{"media":"image-0.jpg","start":0,"end":2}]',
                encoding="utf-8",
            )
            segments = load_visual_plan(
                root, plan_path.name, [str(root / name) for name in names], 30,
            )
            selected = [Path(segment[0]).name for segment in segments]
            self.assertEqual(selected[:5], names)

    def test_command_has_slow_motion_calm_transitions_and_ducked_mix(self):
        command = build_bible_photo_video_ffmpeg_command(
            ["one.jpg", "two.jpg", "three.jpg"],
            "bible.mp4",
            "voice.wav",
            "music.wav",
            duration_seconds=900,
            subtitle_path="voice.ass",
            transition_picker=lambda choices: "dissolve",
        )
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("zoompan=z='1+0.20*on/431'", graph)
        self.assertIn("xfade=transition=dissolve:duration=2.500000", graph)
        self.assertNotIn("sidechaincompress", graph)
        self.assertIn("[voicemix][music]amix=inputs=2", graph)
        self.assertIn("volume=1.0800", graph)
        self.assertIn("acompressor=threshold=0.08:ratio=2.5", graph)
        self.assertIn("afade=t=out:st=900.000000:d=3.000000", graph)
        self.assertIn("duration=longest", graph)
        self.assertIn("[50:a:0]aresample=48000", graph)
        self.assertIn("[51:a:0]aresample=48000", graph)
        self.assertIn("ass=filename='voice.ass'", graph)
        self.assertIn("scale=1280:720:force_original_aspect_ratio=increase", graph)
        self.assertIn("crop=1280:720", graph)
        self.assertNotIn("scale=3724:2095", graph)
        self.assertIn("-b:v", command)
        self.assertIn("1500k", command)
        self.assertIn("s=1280x720:fps=24", graph)
        self.assertIn("voice.wav", command)
        self.assertIn("music.wav", command)
        self.assertIn("-stream_loop", command)
        self.assertGreater(command.count("one.jpg"), 1)
        output_duration_index = command.index("-t", command.index("-filter_complex"))
        self.assertEqual(command[output_duration_index + 1], "903.000000")
        self.assertGreaterEqual(len(BIBLE_XFADE_TRANSITIONS), 18)
        self.assertIn("wipeleft", BIBLE_XFADE_TRANSITIONS)
        self.assertIn("circleopen", BIBLE_XFADE_TRANSITIONS)

    def test_rejects_empty_images_or_invalid_audio_levels(self):
        with self.assertRaises(ValueError):
            build_bible_photo_video_ffmpeg_command(
                [], "out.mp4", "voice.wav", "music.wav", duration_seconds=20, subtitle_path="c.ass"
            )
        with self.assertRaises(ValueError):
            build_bible_photo_video_ffmpeg_command(
                ["one.jpg"], "out.mp4", "voice.wav", "music.wav", duration_seconds=20,
                subtitle_path="c.ass", music_volume=1.5,
            )

    def test_keeps_all_images_for_short_narration(self):
        image_paths = [f"image-{index}.jpg" for index in range(12)]
        command = build_bible_photo_video_ffmpeg_command(
            image_paths,
            "out.mp4",
            "voice.wav",
            "music.wav",
            duration_seconds=30,
            subtitle_path="c.ass",
        )
        # All supplied images remain in the command; the renderer adapts the
        # crossfade duration instead of dropping images.
        self.assertEqual(sum(path in command for path in image_paths), len(image_paths))

    def test_video_segments_fill_16_9_without_padding_or_second_zoom(self):
        command = build_bible_video_montage_ffmpeg_command(
            [("source.mp4", 0.0, 12.0, True)],
            "out.mp4",
            "voice.wav",
            "music.wav",
            duration_seconds=12,
            subtitle_path="captions.ass",
            width=1920,
            height=1080,
        )
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("scale=1920:1080:force_original_aspect_ratio=increase", graph)
        self.assertIn("crop=1920:1080", graph)
        self.assertNotIn("pad=1920:1080", graph)
        self.assertNotIn("crop=w='iw/(1+", graph)
        self.assertIn("afade=t=out:st=12.000000:d=3.000000", graph)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class BibleRenderFFmpegTests(unittest.TestCase):
    def test_renders_story_video_for_full_voiceover_with_music_and_subtitles(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-bible-render-") as temp_dir:
            root = Path(temp_dir)
            image_paths = []
            for index, color in enumerate(("red", "blue")):
                image_path = root / f"image{index + 1}.jpg"
                result = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                     "-i", f"color=c={color}:s=320x180:d=0.1", "-frames:v", "1", str(image_path)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-500:])
                image_paths.append(image_path)

            voice_path = root / "voice.wav"
            music_path = root / "music.wav"
            for path, frequency, duration in ((voice_path, 440, 3), (music_path, 180, 1)):
                result = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                     f"sine=frequency={frequency}:sample_rate=48000:duration={duration}", str(path)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-500:])

            subtitle_path = root / "voice.ass"
            subtitle_path.write_text(
                "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n"
                "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
                "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n"
                "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
                "Dialogue: 0,0:00:00.20,0:00:02.50,Default,,0,0,0,,The Lord is my shepherd.\n",
                encoding="utf-8",
            )
            output = root / "bible.mp4"
            job_dir = root / "job"
            job_dir.mkdir()
            for index, image in enumerate(image_paths, start=1):
                shutil.copy(image, job_dir / image.name)
            shutil.copy(voice_path, job_dir / voice_path.name)
            shutil.copy(music_path, job_dir / music_path.name)
            shutil.copy(subtitle_path, job_dir / subtitle_path.name)
            result = render_job(
                job_dir,
                {
                    "input": image_paths[0].name,
                    "voiceover": voice_path.name,
                    "background_music": music_path.name,
                    "subtitles": subtitle_path.name,
                },
                {
                    "media": [path.name for path in image_paths],
                    "bible_mode": True,
                    "voiceover": True,
                    "captions": True,
                    "max_output_seconds": 30,
                    "width": 320,
                    "height": 180,
                    "transition_seconds": 0.5,
                },
            )
            self.assertEqual(result, job_dir / "output.mp4")
            self.assertGreater(result.stat().st_size, 0)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(result)],
                capture_output=True, text=True, timeout=20, check=True,
            )
            self.assertAlmostEqual(float(probe.stdout.strip()), 6.0, delta=0.35)
            streams = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(result)],
                capture_output=True, text=True, timeout=20, check=True,
            )
            self.assertIn("video", streams.stdout)
            self.assertIn("audio", streams.stdout)


if __name__ == "__main__":
    unittest.main()
