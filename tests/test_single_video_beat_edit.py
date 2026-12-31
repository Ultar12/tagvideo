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
            with patch("beat_montage._get_duration", side_effect=[10.0, 10.0]), \
                 patch("beat_montage.prepare_music_track", return_value=10.0), \
                 patch("beat_montage._resolve_pattern_cuts", return_value=(
                     [2.0, 4.0, 6.0],
                     {"pattern_mode": "grid_downbeats", "bpm": 120.0, "loop_sec": None, "pattern_confidence": 0.0},
                 )), \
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
        # Pattern cuts at 2/4/6s, forward jump capped at 0.5s (15 frames)
        # per cut. Source is 300 frames, timeline 300 - 3*15 = 255 frames.
        # Slice starts: 0, 60+15=75, 120+15+15=150... wait, slice lengths are
        # the timeline intervals 60/60/60/75, so starts are
        # 0, 75, 150, 225 - strictly increasing, never wrapping/repeating.
        self.assertEqual(source_starts, [0, 75, 150, 225])
        self.assertEqual(source_starts, sorted(source_starts))
        self.assertEqual(len(source_starts), len(set(source_starts)))
        # Last slice ends exactly at the source end (225 + 75 = 300).
        last_count = render_segment.call_args_list[-1].args[3]
        self.assertEqual(source_starts[-1] + last_count, 300)

    def test_pattern_cuts_are_organized_not_every_percussive_hit(self):
        from beat_montage import _resolve_pattern_cuts

        # 120 BPM grid (0.5s beats). Every beat is a percussive hit, bass
        # hits land on bar 1 of every 4 beats, motif confident at 2s.
        grid_beats = [round(0.5 * i, 3) for i in range(1, 41)]
        with patch("beat_montage.analyze_beat_grid", return_value={
                     "bpm": 120.0, "beats": grid_beats, "downbeats": grid_beats[::4]}), \
             patch("beat_montage.detect_percussive_beats", return_value=grid_beats), \
             patch("beat_montage.detect_bass_beats", return_value=[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]), \
             patch("beat_montage.find_repeating_music_cuts", return_value={
                 "loop_sec": 2.0, "pattern_confidence": 0.9,
                 "cut_times": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]}):
            cuts, info = _resolve_pattern_cuts("music.mp3")

        # Organized phrase starts only - far fewer than every 0.5s hit.
        self.assertEqual(info["pattern_mode"], "motif_phrase")
        self.assertEqual(cuts, [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0])
        self.assertLess(len(cuts), len(grid_beats) // 2)

    def test_grid_downbeats_chosen_when_no_confident_motif(self):
        from beat_montage import _resolve_pattern_cuts

        grid_beats = [round(0.5 * i, 3) for i in range(1, 41)]
        with patch("beat_montage.analyze_beat_grid", return_value={
                     "bpm": 120.0, "beats": grid_beats, "downbeats": grid_beats[::4]}), \
             patch("beat_montage.detect_percussive_beats", return_value=grid_beats), \
             patch("beat_montage.detect_bass_beats", return_value=[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]), \
             patch("beat_montage.find_repeating_music_cuts", return_value={
                 "loop_sec": None, "pattern_confidence": 0.1, "cut_times": []}):
            cuts, info = _resolve_pattern_cuts("music.mp3")

        # Bar downbeats (every 4th beat, phase aligned to bass), not
        # every percussive hit.
        self.assertEqual(info["pattern_mode"], "grid_downbeats")
        self.assertTrue(cuts)
        self.assertTrue(all(abs(c - round(c)) < 1e-6 for c in cuts))
        self.assertLess(len(cuts), len(grid_beats))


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

            # Pattern resolver decides the cuts now (organized beats, not
            # every hit). Feed it a fixed organized pattern to verify the
            # slicing/joining pipeline end-to-end.
            beat_times = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
            with patch("beat_montage._resolve_pattern_cuts", return_value=(
                    beat_times,
                    {"pattern_mode": "grid_phrase", "bpm": 120.0,
                     "loop_sec": 8.0, "pattern_confidence": 0.9},
                 )) as resolve:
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

            # Timeline is shortened by the forward jumps, so pattern
            # beats beyond the new end are not reached - but every cut
            # that remains lands exactly on a pattern beat.
            self.assertGreaterEqual(result["beat_cuts"], 5)
            self.assertLess(result["beat_cuts"], len(beat_times))
            self.assertTrue(all(b in beat_times for b in result["beats"]))
            self.assertEqual(result["cut_mode"], "pattern_sequential_slice")
            self.assertEqual(result["pattern_mode"], "grid_phrase")
            self.assertIn("joined back in order", result["transition"])
            self.assertIn("never repeats", result["transition"])
            resolve.assert_called_once_with(str(temp / "work" / "prepared_audio.m4a"))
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
            # 19s source minus the forward jumps: no wrap/repeat, output
            # ends when the source ends and is shorter than the source.
            self.assertAlmostEqual(float(metadata["format"]["duration"]), result["duration_sec"], delta=0.3)
            self.assertLess(result["duration_sec"], 19.0)
            self.assertGreater(result["duration_sec"], 12.0)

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
