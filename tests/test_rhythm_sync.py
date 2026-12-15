import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rhythm_sync import _extract_pause_candidates, _plan_rhythm_timeline


class RhythmSyncPlanningTests(unittest.TestCase):
    def test_extracts_cut_inside_natural_speech_pause(self):
        words = [
            {"word": "first", "start": 0.0, "end": 0.5},
            {"word": "next", "start": 1.0, "end": 1.4},
        ]
        pauses = _extract_pause_candidates(words, 1.5)
        self.assertEqual(len(pauses), 1)
        self.assertAlmostEqual(pauses[0][0], 0.675)
        self.assertAlmostEqual(pauses[0][1], 0.5)

    def test_planner_accounts_for_transition_overlaps_and_keeps_segments_positive(self):
        starts = (
            [index * 0.5 for index in range(15)]
            + [7.75 + index * 0.5 for index in range(14)]
            + [14.9 + index * 0.5 for index in range(10)]
        )
        words = [
            {"word": f"word{index}", "start": start, "end": start + 0.35}
            for index, start in enumerate(starts)
        ]
        plan = _plan_rhythm_timeline(
            [8.0, 8.0, 8.0], 20.0, words, transition_budget=1.1
        )
        self.assertEqual(len(plan), 3)
        self.assertTrue(all(item["target_dur"] > 0 for item in plan))
        self.assertAlmostEqual(
            sum(item["target_dur"] for item in plan), 22.3, places=2
        )
        self.assertAlmostEqual(plan[0]["target_dur"], 7.49, places=2)
        self.assertAlmostEqual(
            sum(item["target_dur"] for item in plan[:2]), 14.705, places=2
        )
        self.assertTrue(all(item["pause_after"] > 0 for item in plan[:-1]))

    def test_empty_clip_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "At least one clip"):
            _plan_rhythm_timeline([], 10.0, [])


class VoiceoverJoinRoutingTests(unittest.TestCase):
    def test_join_uses_rhythm_sync_when_voiceover_exists(self):
        import remote_worker

        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            for name in ("clip1.mp4", "clip2.mp4", "narration.wav"):
                (job_dir / name).touch()
            with patch("remote_worker.stitch_rhythm_movie", return_value=job_dir / "joined.mp4") as sync:
                output = remote_worker.join_job(
                    job_dir,
                    {"clips": ["clip1.mp4", "clip2.mp4"], "voiceover": "narration.wav"},
                    {"mode": "story", "output_format": "yt", "mute_audio": True},
                )
            self.assertEqual(output, job_dir / "joined.mp4")
            sync.assert_called_once()
            self.assertTrue(sync.call_args.kwargs["keep_ambient"] is False)
            self.assertEqual(sync.call_args.kwargs["mode"], "story")

    def test_join_keeps_existing_flow_without_voiceover(self):
        import remote_worker

        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir)
            for name in ("clip1.mp4", "clip2.mp4"):
                (job_dir / name).touch()
            with (
                patch("remote_worker.stitch_clips_join"),
                patch("remote_worker.burn_dialogue_subtitles"),
            ):
                output = remote_worker.join_job(
                    job_dir, {"clips": ["clip1.mp4", "clip2.mp4"]}, {"mode": "action"}
                )
            self.assertEqual(output, job_dir / "joined.mp4")


if __name__ == "__main__":
    unittest.main()
