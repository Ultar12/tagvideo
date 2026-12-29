import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from remote_worker import build_continuous_video_command, build_static_photo_audio_command, render_job


class NoBeatRenderTests(unittest.TestCase):
    def test_continuous_video_command_maps_source_and_music_without_cut_filters(self):
        command = build_continuous_video_command(
            "source.mp4",
            "output.mp4",
            audio_path="music.mp3",
            width=2560,
            height=1440,
            youtube_canvas=True,
        )
        joined = " ".join(command)
        self.assertIn("-map [vout]", joined)
        self.assertIn("-map 1:a:0", joined)
        self.assertIn("-shortest", command)
        self.assertIn("2560:1440", joined)
        self.assertIn("force_original_aspect_ratio=decrease", joined)
        self.assertIn("force_original_aspect_ratio=increase", joined)
        self.assertIn("gblur=sigma=32:steps=2", joined)
        self.assertIn("overlay=(W-w)/2:(H-h)/2", joined)
        self.assertIn("-filter_complex", command)
        self.assertIn("-map", command)
        self.assertIn("[vout]", command)
        self.assertIn("crop=trunc(iw*0.80/2)*2:trunc(ih*0.80/2)*2", joined)
        self.assertIn("brightness=0.035:contrast=1.10:saturation=1.12", joined)
        self.assertIn("unsharp=5:5:0.45", joined)
        self.assertIn("-profile:v main", joined)
        self.assertIn("-ac 2", joined)
        self.assertIn("-af", command)
        self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", joined)
        self.assertIn("acompressor=threshold=-20dB:ratio=2", joined)
        self.assertNotIn("atrim", joined)
        self.assertNotIn("-ss", command)

    def test_worker_routes_single_video_through_continuous_renderer(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-no-beat-video-") as temp_dir:
            temp = Path(temp_dir)
            (temp / "source.mp4").write_bytes(b"source")
            (temp / "music.mp3").write_bytes(b"music")

            def fake_ffmpeg(command):
                Path(command[-1]).write_bytes(b"rendered continuously")

            with patch("remote_worker.run_ffmpeg", side_effect=fake_ffmpeg) as ffmpeg, patch(
                "remote_worker.probe_media_duration", side_effect=(10.0, 20.0),
            ) as probe, patch(
                "remote_worker.build_single_video_beat_edit", side_effect=AssertionError("beat editor called")
            ), patch("remote_worker.build_beat_montage", side_effect=AssertionError("beat montage called")):
                result = render_job(
                    temp,
                    {"input": "source.mp4", "audio": "music.mp3"},
                    {
                        "media": ["source.mp4"],
                        "no_beat_cut": True,
                        "single_video_beat_edit": True,
                        "width": 1920,
                        "height": 1080,
                    },
                )

            self.assertEqual(result, temp / "output.mp4")
            self.assertEqual(result.read_bytes(), b"rendered continuously")
            command = ffmpeg.call_args.args[0]
            self.assertIn("-map", command)
            self.assertIn("1:a:0", command)
            self.assertIn("setpts=PTS*2.000000000", " ".join(command))
            self.assertIn("-t", command)
            self.assertIn("20.000000", command)
            self.assertNotIn("-shortest", command)
            self.assertEqual(probe.call_args_list[0].args[0], str(temp / "source.mp4"))
            self.assertEqual(probe.call_args_list[1].args[0], str(temp / "music.mp3"))

    def test_worker_routes_photo_album_to_full_length_animated_slideshow(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-no-beat-photos-") as temp_dir:
            temp = Path(temp_dir)
            (temp / "photo.jpg").write_bytes(b"photo")
            (temp / "photo2.jpg").write_bytes(b"photo two")
            (temp / "music.mp3").write_bytes(b"music")

            def fake_ffmpeg(command):
                Path(command[-1]).write_bytes(b"slideshow")

            with patch("remote_worker.run_ffmpeg", side_effect=fake_ffmpeg) as ffmpeg, patch(
                "remote_worker.build_beat_montage", side_effect=AssertionError("beat montage called")
            ), patch("remote_worker.probe_media_duration", return_value=42.0) as probe:
                result = render_job(
                    temp,
                    {"input": "photo.jpg", "audio": "music.mp3"},
                    {"media": ["photo.jpg", "photo2.jpg"], "no_beat_cut": True, "width": 1440, "height": 2560},
                )

            self.assertEqual(result.read_bytes(), b"slideshow")
            command = ffmpeg.call_args.args[0]
            joined = " ".join(command)
            probe.assert_called_once_with(str(temp / "music.mp3"))
            self.assertIn("zoompan", joined)
            self.assertIn("xfade=transition=fade", joined)
            self.assertNotIn("-stream_loop", command)
            self.assertEqual(command.count("21.125000"), 2)
            self.assertIn("2:a:0", command)
            self.assertIn("1440:2560", joined)
            self.assertIn("force_original_aspect_ratio=increase", joined)
            self.assertIn("crop=1440:2560", joined)
            self.assertIn("-profile:v main", joined)
            self.assertIn("-ac 2", joined)
            self.assertIn("-shortest", command)

    def test_photo_audio_command_has_slow_zoom_and_fade_transitions(self):
        with patch("remote_worker.probe_media_duration", return_value=18.0):
            command = build_static_photo_audio_command(
                ["photo.jpg", "photo2.jpg"], "output.mp4", audio_path="voice.wav", width=1440, height=2560
            )
        joined = " ".join(command)
        self.assertIn("9.125000", command)
        self.assertIn("zoompan=z='1+0.06*on/273'", joined)
        self.assertIn("xfade=transition=fade:duration=1.500:offset=7.625000", joined)
        self.assertIn("settb=expr=1/30,setpts=PTS-STARTPTS,fps=30,format=yuv420p", joined)
        self.assertIn("-fps_mode cfr", joined)
        self.assertNotIn("-stream_loop", command)
        self.assertIn("1440:2560", joined)
        self.assertIn("-profile:v main", joined)

    def test_fifty_photo_slideshow_restores_fps_after_each_setpts_for_xfade(self):
        images = [f"photo-{index}.jpg" for index in range(50)]
        with patch("remote_worker.probe_media_duration", return_value=30.0):
            command = build_static_photo_audio_command(
                images, "output.mp4", audio_path="voice.wav", fps=24, width=64, height=64,
            )

        graph = command[command.index("-filter_complex") + 1]
        self.assertEqual(graph.count("xfade=transition="), 49)
        self.assertEqual(graph.count("settb=expr=1/24"), 99)
        self.assertEqual(graph.count("setpts=PTS-STARTPTS,fps=24,format=yuv420p"), 99)
        self.assertIn("settb=expr=1/24,setpts=PTS-STARTPTS,fps=24,format=yuv420p", graph)
        self.assertIn("-fps_mode", command)
        self.assertEqual(command[command.index("-fps_mode") + 1], "cfr")

    def test_youtube_canvas_photo_slideshow_uses_blurred_fill_and_contained_foreground(self):
        with patch("remote_worker.probe_media_duration", return_value=18.0), patch(
            "remote_worker.probe_media_dimensions", side_effect=[(1080, 1920), (1920, 1080)]
        ):
            command = build_static_photo_audio_command(
                ["portrait.jpg", "landscape.jpg"],
                "output.mp4",
                audio_path="voice.wav",
                width=2560,
                height=1440,
                youtube_canvas=True,
            )
        joined = " ".join(command)
        self.assertIn("gblur=sigma=32:steps=2", joined)
        self.assertIn("overlay=(W-w)/2:(H-h)/2:shortest=1", joined)
        self.assertIn("scale=2560:1440:force_original_aspect_ratio=increase", joined)
        self.assertIn("zoompan", joined)

    def test_continuous_video_source_audio_is_preserved_without_music(self):
        command = build_continuous_video_command(
            "source.mp4",
            "output.mp4",
            keep_source_audio=True,
        )
        self.assertIn("0:a:0?", command)
        self.assertIn("-af", command)
        self.assertIn("apad,equalizer=f=100", " ".join(command))
        self.assertIn("loudnorm=I=-16:TP=-1.5:LRA=11", " ".join(command))
        self.assertNotIn("-an", command)


if __name__ == "__main__":
    unittest.main()
