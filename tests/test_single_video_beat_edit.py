import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beat_montage import build_single_video_beat_edit, _render_original_video_segment
from remote_worker import render_job


def _make_media(path: Path, source: str) -> None:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source,
         "-c:a", "pcm_s16le", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise AssertionError(result.stderr[-1000:])


class SingleVideoOffsetFallbackTests(unittest.TestCase):
    def test_source_segments_progress_monotonically_without_highlight_replay(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-no-repeat-offsets-") as temp_dir:
            temp = Path(temp_dir)
            with patch("beat_montage._get_duration", return_value=10.0), \
                 patch("beat_montage.prepare_music_track", return_value=10.0), \
                 patch("beat_montage.detect_percussive_beats", return_value=[2.0, 4.0, 6.0]), \
                 patch("beat_montage._find_highlight_offsets", return_value=[1.0]), \
                 patch("beat_montage._render_original_video_segment") as render_segment, \
                 patch("beat_montage._run"):
                build_single_video_beat_edit(
                    "source.mp4",
                    "music.mp3",
                    str(temp / "output.mp4"),
                    work_dir=str(temp / "work"),
                    loop_audio=True,
                    width=320,
                    height=180,
                    fps=30,
                )

        source_starts = [call.args[2] for call in render_segment.call_args_list]
        # Sequential slice-and-join: each slice starts where the previous
        # ended PLUS a visible forward jump (one beat interval here),
        # wrapping at the source end. 10s @30fps, beats 2/4/6s:
        # slice lens 60/60/60/120 frames, skip 75 frames (2.5s) per cut.
        self.assertEqual(source_starts, [0, 135, 270, 105])
        # Every cut visibly advances (jump > 0), pieces stay in order.
        self.assertEqual(len(source_starts), len(set(source_starts)))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class SingleVideoBeatEditTests(unittest.TestCase):
    def test_single_video_keeps_full_duration_and_uses_hard_beat_cuts(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-single-beat-") as temp_dir:
            temp = Path(temp_dir)
            video = temp / "source.mp4"
            music = temp / "music.wav"
            video_result = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=19",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(video_result.returncode, 0, video_result.stderr[-1000:])
            _make_media(music, "sine=frequency=70:sample_rate=48000:duration=2.0")

            beat_times = [2.03, 4.51, 7.04, 9.52, 12.04, 14.52, 17.04]
            with patch("beat_montage.detect_percussive_beats", return_value=beat_times) as detect:
                output = temp / "edited.mp4"
                result = build_single_video_beat_edit(
                    str(video),
                    str(music),
                    str(output),
                    str(temp / "work"),
                    music_speed=1.0,
                    add_reverb=False,
                    loop_audio=True,
                    width=320,
                    height=180,
                    fps=15,
                )

            self.assertGreaterEqual(result["beat_cuts"], len(beat_times))
            self.assertEqual(result["cut_mode"], "sequential_beat_slice")
            self.assertIn("joined back in order", result["transition"])
            detect.assert_called_once_with(str(temp / "work" / "timeline_audio.m4a"))
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                    "-show_entries", "format=duration", "-of", "json", str(output),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr[-1000:])
            metadata = json.loads(probe.stdout)
            video_stream = next(stream for stream in metadata["streams"] if stream["codec_type"] == "video")
            self.assertEqual((video_stream["width"], video_stream["height"]), (320, 180))
            self.assertIn("audio", [stream["codec_type"] for stream in metadata["streams"]])
            self.assertAlmostEqual(float(metadata["format"]["duration"]), 19.0, delta=0.2)

    def test_source_segment_render_has_no_zoom_or_flash_filter(self):
        with patch("beat_montage._get_duration", return_value=10.0), patch("beat_montage._run") as run:
            _render_original_video_segment("source.mp4", "segment.mp4", 0, 30, 320, 180, 30)

        command = run.call_args.args[0]
        video_filter = command[command.index("-vf") + 1]
        self.assertNotIn("zoom", video_filter.lower())
        self.assertNotIn("brightness", video_filter.lower())
        self.assertIn("crop=320:180", video_filter)

    def test_worker_routes_single_video_to_full_duration_beat_editor(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-worker-beat-") as temp_dir:
            temp = Path(temp_dir)
            video = temp / "source.mp4"
            audio = temp / "music.mp3"
            video.write_bytes(b"source video placeholder")
            audio.write_bytes(b"music placeholder")
            output = temp / "output.mp4"

            def fake_editor(video_path, audio_path, output_path, **options):
                Path(output_path).write_bytes(b"rendered")
                return {"duration_sec": 19.0, "beat_cuts": 8}

            with patch("remote_worker.build_single_video_beat_edit", side_effect=fake_editor) as editor:
                result = render_job(
                    temp,
                    {"input": "source.mp4", "audio": "music.mp3"},
                    {"media": ["source.mp4"], "single_video_beat_edit": True, "width": 1080, "height": 1920},
                )

            self.assertEqual(result, output)
            self.assertEqual(output.read_bytes(), b"rendered")
            editor.assert_called_once()
            self.assertEqual(editor.call_args.args[:2], (str(video), str(audio)))
            self.assertEqual(editor.call_args.kwargs["loop_audio"], True)
            self.assertEqual(editor.call_args.kwargs["music_speed"], 1.0)
            self.assertFalse(editor.call_args.kwargs["add_reverb"])

    def test_worker_extracts_video_audio_for_beat_analysis_when_music_is_skipped(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-source-audio-") as temp_dir:
            temp = Path(temp_dir)
            video = temp / "source.mp4"
            video.write_bytes(b"video with audio placeholder")
            output = temp / "output.mp4"

            def fake_extract(command):
                Path(command[-1]).write_bytes(b"extracted source audio")

            def fake_editor(video_path, audio_path, output_path, **options):
                Path(output_path).write_bytes(b"rendered full video")
                return {"duration_sec": 19.0, "beat_cuts": 8}

            with patch("remote_worker.run_ffmpeg", side_effect=fake_extract) as extract, patch(
                "remote_worker.build_single_video_beat_edit", side_effect=fake_editor
            ) as editor:
                result = render_job(
                    temp,
                    {"input": "source.mp4"},
                    {
                        "media": ["source.mp4"],
                        "single_video_beat_edit": True,
                        "keep_source_audio": True,
                        "width": 1080,
                        "height": 1920,
                    },
                )

            self.assertEqual(result, output)
            extract.assert_called_once()
            self.assertIn("source_audio.wav", extract.call_args.args[0][-1])
            self.assertEqual(editor.call_args.args[1], str(temp / "source_audio.wav"))
            self.assertFalse(editor.call_args.kwargs["loop_audio"])
            self.assertEqual(editor.call_args.kwargs["music_speed"], 1.0)


if __name__ == "__main__":
    unittest.main()
