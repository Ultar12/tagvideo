import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from photo_video import (
    BIBLE_XFADE_TRANSITIONS,
    _capcut_layout_graph,
    build_bible_photo_video_ffmpeg_command,
    build_bible_video_montage_ffmpeg_command,
)
from remote_worker import (
    load_visual_plan,
    merge_ai_scene_directions,
    render_job,
    retime_still_segments,
    validate_ai_scene_directions,
)
from photo_video import render_bible_video_chunked
from visual_matcher import (
    _capcut_story_beats,
    _slot_queries,
    build_capcut_visual_plan,
    build_visual_plan,
    choose_visual_slot_count,
    visual_slot_timeline,
)


class BibleRenderCommandTests(unittest.TestCase):
    @staticmethod
    def _directions(first_end=5.0, second_start=5.0):
        return {
            "version": 1,
            "story_thesis": "A faithful promise",
            "beats": [
                {"start": 0, "end": first_end, "layout": "inset_blur", "motion": "pan_left",
                 "transition": "fade", "grade": "warm"},
                {"start": second_start, "end": 10, "layout": "split_detail", "motion": "pull_out",
                 "transition": "dissolve", "grade": "cool"},
            ],
        }

    def test_ai_scene_direction_contract_is_strict_and_allowlisted(self):
        directions = self._directions(first_end=7, second_start=3)
        self.assertEqual(validate_ai_scene_directions(directions)["version"], 1)
        invalid_payloads = []
        bad_layout = self._directions()
        bad_layout["beats"][0]["layout"] = "drawtext=text=unsafe"
        invalid_payloads.append(bad_layout)
        bad_type = self._directions()
        bad_type["beats"][0]["motion"] = []
        invalid_payloads.append(bad_type)
        extra_key = self._directions()
        extra_key["beats"][0]["prompt"] = "raw ffmpeg"
        invalid_payloads.append(extra_key)
        bad_time = self._directions()
        bad_time["beats"][0]["start"] = float("nan")
        invalid_payloads.append(bad_time)
        wrong_version = self._directions()
        wrong_version["version"] = True
        invalid_payloads.append(wrong_version)
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                self.assertIsNone(validate_ai_scene_directions(payload))

    def test_ai_directions_merge_by_overlap_with_scene_midpoint_tiebreak(self):
        segments = [("first.jpg", 0.0, 5.0, False), ("second.jpg", 0.0, 5.0, False)]
        merged = merge_ai_scene_directions(segments, self._directions(first_end=7, second_start=3))
        self.assertEqual([entry[0] for entry in merged], ["first.jpg", "second.jpg"])
        self.assertEqual(merged[0][4]["layout"], "inset_blur")
        self.assertEqual(merged[1][4]["layout"], "split_detail")
        self.assertEqual(merged[1][4]["transition"], "dissolve")

    def test_still_retiming_preserves_scene_directions(self):
        segments = merge_ai_scene_directions(
            [("first.jpg", 0.0, 6.0, False), ("second.jpg", 0.0, 6.0, False)],
            self._directions(first_end=6, second_start=6),
        )
        retimed = retime_still_segments(segments, duration=12.0, hold_seconds=6.0)
        self.assertEqual([segment[0] for segment in retimed], ["first.jpg", "second.jpg"])
        self.assertEqual([segment[4]["motion"] for segment in retimed], ["pan_left", "pull_out"])

    def test_widened_calm_transitions_validate_and_render(self):
        directions = self._directions(first_end=7, second_start=3)
        directions["beats"][0]["transition"] = "smoothleft"
        directions["beats"][1]["transition"] = "fadewhite"
        validated = validate_ai_scene_directions(directions)
        self.assertIsNotNone(validated)
        self.assertEqual(validated["beats"][0]["transition"], "smoothleft")
        self.assertEqual(validated["beats"][1]["transition"], "fadewhite")
        bad = self._directions()
        bad["beats"][0]["transition"] = "circlecrop"
        self.assertIsNone(validate_ai_scene_directions(bad))

    def test_llm_image_assignment_replaces_segment_media_and_survives_retime(self):
        directions = self._directions(first_end=6, second_start=6)
        directions["beats"][0]["image"] = 1
        directions["beats"][1]["image"] = 0
        validated = validate_ai_scene_directions(directions)
        self.assertEqual([b["image"] for b in validated["beats"]], [1, 0])
        segments = merge_ai_scene_directions(
            [("first.jpg", 0.0, 6.0, False), ("second.jpg", 0.0, 6.0, False)],
            validated,
            image_paths=["first.jpg", "second.jpg"],
        )
        self.assertEqual([s[0] for s in segments], ["second.jpg", "first.jpg"])
        retimed = retime_still_segments(segments, duration=12.0, hold_seconds=6.0)
        self.assertEqual([s[0] for s in retimed], ["second.jpg", "first.jpg"])
        self.assertEqual([s[4]["motion"] for s in retimed], ["pan_left", "pull_out"])

    def test_image_assignment_out_of_range_or_null_keeps_matcher_segment(self):
        directions = self._directions(first_end=6, second_start=6)
        directions["beats"][0]["image"] = 99
        directions["beats"][1]["image"] = None
        validated = validate_ai_scene_directions(directions)
        # Validator keeps any non-negative int (it doesn't know the still
        # count); the range check happens at merge time below.
        self.assertEqual([b["image"] for b in validated["beats"]], [99, None])
        segments = merge_ai_scene_directions(
            [("first.jpg", 0.0, 6.0, False), ("second.jpg", 0.0, 6.0, False)],
            validated, image_paths=["first.jpg", "second.jpg"],
        )
        self.assertEqual([s[0] for s in segments], ["first.jpg", "second.jpg"])
        # Without image_paths (old callers) assignment is ignored safely.
        segments2 = merge_ai_scene_directions(
            [("first.jpg", 0.0, 6.0, False)], validate_ai_scene_directions(
                {**self._directions(first_end=6, second_start=6),
                 "beats": [{**self._directions()["beats"][0], "image": 0}]}),
        )
        self.assertEqual(segments2[0][0], "first.jpg")

    def test_ai_render_uses_llm_chosen_smooth_fade(self):
        segments = [
            ("first.jpg", 0.0, 6.0, False,
             {"layout": "full_bleed", "motion": "push_in", "transition": "fade", "grade": "natural"}),
            ("second.jpg", 0.0, 6.0, False,
             {"layout": "full_bleed", "motion": "pull_out", "transition": "smoothleft", "grade": "natural"}),
        ]
        commands = []

        class Result:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(command, **kwargs):
            commands.append(command)
            return Result()

        with tempfile.TemporaryDirectory(prefix="tagvideo-ai-fade-") as temp_dir:
            with patch("photo_video.subprocess.run", side_effect=fake_run):
                render_bible_video_chunked(
                    segments, str(Path(temp_dir) / "out.mp4"), "voice.wav", "music.wav",
                    duration_seconds=12, subtitle_path="captions.ass", work_dir=temp_dir,
                    width=320, height=180, ai_director=True,
                )
        joined = "".join(str(c) for c in commands)
        self.assertIn("xfade=transition=smoothleft", joined)

    def test_ai_render_options_use_fixed_layout_motion_grade_and_transition_filters(self):
        segments = [
            ("first.jpg", 0.0, 6.0, False,
             {"layout": "inset_blur", "motion": "pan_left", "transition": "fade", "grade": "warm"}),
            ("second.jpg", 0.0, 6.0, False,
             {"layout": "split_detail", "motion": "pull_out", "transition": "dissolve", "grade": "cool"}),
        ]
        commands = []

        class Result:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(command, **kwargs):
            commands.append(command)
            return Result()

        with tempfile.TemporaryDirectory(prefix="tagvideo-ai-director-") as temp_dir:
            with patch("photo_video.subprocess.run", side_effect=fake_run):
                render_bible_video_chunked(
                    segments, str(Path(temp_dir) / "out.mp4"), "voice.wav", "music.wav",
                    duration_seconds=12, subtitle_path="captions.ass", work_dir=temp_dir,
                    width=320, height=180, ai_director=True,
                )
        first_graph = commands[0][commands[0].index("-filter_complex") + 1]
        self.assertIn("gblur", first_graph)
        self.assertIn("colorbalance=rs=0.04", first_graph)
        self.assertIn("x='(iw-iw/zoom)*(1-", first_graph)
        self.assertIn("d=1:s=320x180", first_graph)
        self.assertIn("-loop", commands[0])
        joined_graph = commands[2][commands[2].index("-filter_complex") + 1]
        self.assertIn("xfade=transition=dissolve", joined_graph)
        self.assertNotIn("drawtext", "".join(commands[0]))

    def test_photo_segments_use_variable_sentence_aligned_holds(self):
        # Boundaries at 2s/12s: first hold runs 0-12s (first boundary at/after
        # the 5s minimum), second is the 12s tail — no fixed 8s grid.
        segments = [
            ("one.jpg", 0.0, 2.0, False),
            ("two.jpg", 0.0, 10.0, False),
            ("three.jpg", 0.0, 12.0, False),
        ]
        retimed = retime_still_segments(segments, duration=24.0)
        self.assertEqual([segment[0] for segment in retimed], ["two.jpg", "three.jpg"])
        self.assertEqual([segment[2] for segment in retimed], [12.0, 12.0])

    def test_retime_holds_never_exceed_max_or_dip_below_min(self):
        segments = [("one.jpg", 0.0, 60.0, False)]
        retimed = retime_still_segments(segments, duration=60.0)
        lengths = [segment[2] for segment in retimed]
        self.assertEqual(lengths, [15.0, 15.0, 15.0, 15.0])
        self.assertTrue(all(5.0 <= length <= 15.0 for length in lengths))

    def test_retime_follows_narration_sentence_ends_from_cues(self):
        segments = [("one.jpg", 0.0, 20.0, False), ("two.jpg", 0.0, 20.0, False)]
        cues = [
            {"start": 0, "end": 3, "text": "Too early."},
            {"start": 3, "end": 9, "text": "First real sentence."},
            {"start": 9, "end": 17, "text": "Second sentence here."},
            {"start": 17, "end": 40, "text": "Tail."},
        ]
        retimed = retime_still_segments(segments, duration=40.0, cues=cues)
        self.assertEqual([segment[2] for segment in retimed], [9.0, 8.0, 15.0, 8.0])

    def test_mixed_video_segments_are_not_retimed(self):
        segments = [("clip.mp4", 0.0, 3.0, True), ("photo.jpg", 0.0, 5.0, False)]
        self.assertEqual(retime_still_segments(segments, duration=8.0), segments)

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
            with patch("visual_matcher._get_model", side_effect=RuntimeError("offline")):
                plan = build_visual_plan(image_paths, cues, duration_seconds=30, seed=7)
            media = [entry["media"] for entry in plan]
            self.assertGreaterEqual(len(media), 3)
            self.assertEqual(len(set(media[:3])), 3)
            self.assertTrue(all("query" in entry and "slot" in entry for entry in plan))
            for index, item in enumerate(media):
                if item in media[:index]:
                    self.assertEqual(set(media[:index]), {Path(path).name for path in image_paths})
                    break

    def test_visual_plan_preserves_uploaded_narration_boundaries(self):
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
            self.assertAlmostEqual(segments[0][2], 2.0)
            self.assertEqual(sum(item[2] for item in segments), 12.0)
            self.assertEqual([item[2] for item in segments], [2.0, 2.0, 8.0])

    def test_capcut_groups_short_transcript_cues_into_sentence_beats(self):
        cues = [
            {"start": 0.0, "end": 4.0, "text": "Look closely at this moment."},
            {"start": 4.0, "end": 8.0, "text": "The story changes here."},
            {"start": 8.0, "end": 14.0, "text": "John 3:16 describes the promise."},
        ]
        beats = _capcut_story_beats(cues, 14.0)
        # Variable holds: the 4s sentence is under the 5s minimum, so the
        # first beat runs to the 8s sentence end; the 6s tail stands alone.
        self.assertEqual(len(beats), 2)
        self.assertEqual((beats[0]["start"], beats[0]["end"]), (0.0, 8.0))
        self.assertIn("Look closely", beats[0]["text"])
        self.assertEqual((beats[1]["start"], beats[1]["end"]), (8.0, 14.0))

    def test_capcut_plan_assigns_narration_roles_and_varied_layouts(self):
        cues = [
            {"start": 0.0, "end": 4.0, "text": "Look closely at this moment."},
            {"start": 4.0, "end": 8.0, "text": "The story changes here."},
            {"start": 8.0, "end": 14.0, "text": "John 3:16 describes the promise."},
        ]
        with tempfile.TemporaryDirectory(prefix="tagvideo-capcut-plan-") as temp_dir:
            root = Path(temp_dir)
            image_paths = []
            for name, color in (("one.jpg", "red"), ("two.jpg", "blue")):
                path = root / name
                Image.new("RGB", (320, 320), color).save(path)
                image_paths.append(str(path))
            with patch("visual_matcher._get_model", side_effect=RuntimeError("offline")):
                plan = build_capcut_visual_plan(image_paths, cues, duration_seconds=14.0, seed=7)
            self.assertEqual([entry["section_type"] for entry in plan], ["hook", "scripture"])
            self.assertEqual([entry["layout"] for entry in plan], ["inset_blur", "split_detail"])
            self.assertTrue(all(entry["beat_text"] for entry in plan))

    def test_visual_plan_can_preserve_capcut_layout_metadata(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-capcut-metadata-") as temp_dir:
            root = Path(temp_dir)
            image = root / "one.jpg"
            image.touch()
            plan_path = root / "plan.json"
            plan_path.write_text(
                '[{"media":"one.jpg","start":0,"end":5,"layout":"inset_blur"}]',
                encoding="utf-8",
            )
            segments = load_visual_plan(
                root, plan_path.name, [str(image)], 5, include_layout=True,
            )
            self.assertEqual(segments, [(str(image), 0.0, 5.0, False, "inset_blur")])

    def test_capcut_layout_graphs_create_inset_and_split_compositions(self):
        inset = _capcut_layout_graph("inset_blur", 1920, 1080, 24, 120, is_video=False)
        split = _capcut_layout_graph("split_detail", 1920, 1080, 24, 120, is_video=False)
        self.assertIn("gblur", inset)
        self.assertIn("overlay", inset)
        self.assertIn("hstack=inputs=2", split)
        self.assertIn("zoompan", split)
        self.assertIsNone(_capcut_layout_graph("full_bleed", 1920, 1080, 24, 120, is_video=False))

    def test_raw_plan_is_shifted_before_rebuilding_the_audible_timeline(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-trimmed-plan-") as temp_dir:
            root = Path(temp_dir)
            names = ["before-audio.jpg", "scene-one.jpg", "scene-two.jpg"]
            for name in names:
                (root / name).touch()
            plan_path = root / "plan.json"
            plan_path.write_text(
                '[{"media":"before-audio.jpg","start":0,"end":6},'
                '{"media":"scene-one.jpg","start":6,"end":12},'
                '{"media":"scene-two.jpg","start":12,"end":18}]',
                encoding="utf-8",
            )
            segments = load_visual_plan(
                root, plan_path.name, [str(root / name) for name in names], 12,
                timeline_offset=6,
            )
            self.assertEqual([Path(segment[0]).name for segment in segments], names[1:])
            self.assertEqual([segment[2] for segment in segments], [6.0, 6.0])
            self.assertEqual(sum(segment[2] for segment in segments), 12.0)

    def test_unmatched_uploads_do_not_fill_visual_plan_gaps(self):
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
            self.assertEqual(selected, [names[0], names[0]])
            self.assertEqual([segment[2] for segment in segments], [2.0, 28.0])

    def test_explicit_even_slots_still_cover_the_full_duration(self):
        slots = visual_slot_timeline(28, 4)
        self.assertEqual(len(slots), 4)
        self.assertTrue(all(abs((end - start) - 7.0) < 1e-9 for start, end in slots))
        self.assertEqual(slots[0][0], 0.0)
        self.assertAlmostEqual(slots[-1][1], 28.0)
        for previous, current in zip(slots, slots[1:]):
            self.assertAlmostEqual(previous[1], current[0])

    def test_voiceover_timeline_is_one_slot_without_cues(self):
        self.assertEqual(choose_visual_slot_count(565), 1)
        slots = visual_slot_timeline(565)
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0], (0.0, 565.0))
        self.assertAlmostEqual(slots[-1][1], 565.0)

    def test_any_positive_narration_duration_is_renderable(self):
        self.assertEqual(choose_visual_slot_count(16), 1)
        self.assertEqual(visual_slot_timeline(16), [(0.0, 16.0)])

    def test_visual_timeline_matches_voiceover_cue_boundaries_exactly(self):
        cues = [
            {"start": 0.0, "end": 3.25, "text": "first scene"},
            {"start": 3.25, "end": 11.8, "text": "second scene"},
        ]
        self.assertEqual(
            visual_slot_timeline(11.8, cues=cues),
            [(0.0, 3.25), (3.25, 11.8)],
        )

    def test_scene_queries_use_only_overlapping_narration_cues(self):
        cues = [
            {"start": 0.0, "end": 7.0, "text": "Daniel speaks with his neighbors."},
            {"start": 7.0, "end": 14.0, "text": "Proverbs 4:23; guard your heart."},
        ]
        first, second = _slot_queries(cues, 14, 2)
        self.assertIn("Daniel speaks", first[2])
        self.assertNotIn("Proverbs", first[2])
        self.assertIn("Proverbs", second[2])
        self.assertNotIn("Daniel speaks", second[2])

        straddling = [{"start": 6.5, "end": 7.5, "text": "the bridge scene"}]
        left, right = _slot_queries(straddling, 14, 2)
        self.assertIn("bridge scene", left[2])
        self.assertIn("bridge scene", right[2])

    def test_global_semantic_matching_assigns_each_still_to_its_narration_scene(self):
        class FakeClip:
            def encode(self, items, **kwargs):
                if isinstance(items[0], Image.Image):
                    vectors = []
                    for image in items:
                        red, green, blue = image.convert("RGB").getpixel((0, 0))
                        vectors.append([1.0, 0.0] if red > blue else [0.0, 1.0])
                    return np.asarray(vectors)
                return np.asarray([
                    [1.0, 0.0] if "red scene" in text else [0.0, 1.0]
                    for text in items
                ])

        with tempfile.TemporaryDirectory(prefix="tagvideo-semantic-match-") as temp_dir:
            root = Path(temp_dir)
            blue = root / "blue.jpg"
            red = root / "red.jpg"
            Image.new("RGB", (320, 320), (0, 0, 255)).save(blue)
            Image.new("RGB", (320, 320), (255, 0, 0)).save(red)
            cues = [
                {"start": 0.0, "end": 6.0, "text": "red scene"},
                {"start": 6.0, "end": 12.0, "text": "blue scene"},
            ]
            with patch("visual_matcher._get_model", return_value=FakeClip()):
                plan = build_visual_plan(
                    [str(blue), str(red)], cues, duration_seconds=12,
                    require_semantic_match=True,
                )
                ordered_plan = build_visual_plan(
                    [str(red), str(blue)], cues, duration_seconds=12,
                    require_semantic_match=True,
                )
            self.assertEqual([entry["media"] for entry in plan], ["red.jpg", "blue.jpg"])
            self.assertEqual([entry["media"] for entry in ordered_plan], ["red.jpg", "blue.jpg"])
            self.assertTrue(all(entry["matched"] for entry in plan))
            self.assertEqual([entry["end"] - entry["start"] for entry in plan], [6.0, 6.0])

    def test_unmatched_upload_is_skipped_and_best_matching_still_can_repeat(self):
        class RedSceneClip:
            def encode(self, items, **kwargs):
                if isinstance(items[0], Image.Image):
                    return np.asarray([
                        [1.0, 0.0] if image.convert("RGB").getpixel((0, 0))[0] > 200 else [0.0, 1.0]
                        for image in items
                    ])
                return np.asarray([[1.0, 0.0] for _ in items])

        with tempfile.TemporaryDirectory(prefix="tagvideo-unused-visual-") as temp_dir:
            root = Path(temp_dir)
            matching = root / "matching.jpg"
            unrelated = root / "unrelated.jpg"
            Image.new("RGB", (320, 320), (255, 0, 0)).save(matching)
            Image.new("RGB", (320, 320), (0, 0, 255)).save(unrelated)
            cues = [
                {"start": 0.0, "end": 6.0, "text": "red scene"},
                {"start": 6.0, "end": 12.0, "text": "red scene continues"},
            ]
            with patch("visual_matcher._get_model", return_value=RedSceneClip()):
                plan = build_visual_plan(
                    [str(matching), str(unrelated)], cues, duration_seconds=12,
                    require_semantic_match=True,
                )
            self.assertEqual([entry["media"] for entry in plan], ["matching.jpg", "matching.jpg"])
            self.assertTrue(all(entry["matched"] for entry in plan))

    def test_bible_strict_mode_uses_random_fallback_when_matcher_is_unavailable(self):
        with tempfile.TemporaryDirectory(prefix="tagvideo-strict-match-") as temp_dir:
            image = Path(temp_dir) / "one.jpg"
            Image.new("RGB", (320, 320), "red").save(image)
            with patch("visual_matcher._get_model", side_effect=RuntimeError("model offline")):
                plan = build_visual_plan(
                    [str(image)], [{"start": 0, "end": 12, "text": "Daniel walks"}],
                    duration_seconds=12, require_semantic_match=True,
                )
            self.assertEqual([entry["media"] for entry in plan], ["one.jpg"])
            self.assertTrue(all(entry["matched"] is False for entry in plan))
            self.assertTrue(all("matcher_error" in entry for entry in plan))

    def test_weak_matches_use_nonhuman_preferred_fallback(self):
        class WeakClip:
            def encode(self, items, **kwargs):
                if isinstance(items[0], Image.Image):
                    return np.asarray([
                        [0.0, 1.0] if image.convert("RGB").getpixel((0, 0))[2] > 200 else [1.0, 0.0]
                        for image in items
                    ])
                if "no people" in items[0]:
                    return np.asarray([[1.0, 0.0], [0.0, 1.0]])
                return np.asarray([[-1.0, 0.0] for _ in items])

        with tempfile.TemporaryDirectory(prefix="tagvideo-fallback-") as temp_dir:
            root = Path(temp_dir)
            scenic = root / "scenic.jpg"
            person = root / "person.jpg"
            Image.new("RGB", (320, 320), "green").save(scenic)
            Image.new("RGB", (320, 320), "blue").save(person)
            with patch("visual_matcher._get_model", return_value=WeakClip()):
                plan = build_visual_plan(
                    [str(person), str(scenic)],
                    [{"start": 0, "end": 12, "text": "unrelated narration"}],
                    duration_seconds=12, seed=3, require_semantic_match=True,
                )
            self.assertEqual([entry["media"] for entry in plan], ["scenic.jpg"])
            self.assertTrue(all(entry["matched"] is False for entry in plan))

    def test_command_has_slow_motion_calm_transitions_and_ducked_mix(self):
        command = build_bible_photo_video_ffmpeg_command(
            ["one.jpg", "two.jpg", "three.jpg"],
            "bible.mp4",
            "voice.wav",
            "music.wav",
            duration_seconds=900,
            subtitle_path="voice.ass",
            transition_picker=lambda choices: "fade",
        )
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("zoompan=z='1+0.20*on/431'", graph)
        self.assertIn("xfade=transition=fade:duration=7.941176", graph)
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
        self.assertEqual(BIBLE_XFADE_TRANSITIONS, ("fade", "fadeblack", "dissolve"))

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
            for path, frequency, duration in ((voice_path, 440, 12), (music_path, 180, 1)):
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
                "Dialogue: 0,0:00:00.20,0:00:11.50,Default,,0,0,0,,The Lord is my shepherd.\n",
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
            plan_path = job_dir / "visual_plan.json"
            plan_path.write_text(
                '[{"media":"image1.jpg","start":0,"end":6},'
                '{"media":"image2.jpg","start":6,"end":12}]',
                encoding="utf-8",
            )
            result = render_job(
                job_dir,
                {
                    "input": image_paths[0].name,
                    "voiceover": voice_path.name,
                    "background_music": music_path.name,
                    "subtitles": subtitle_path.name,
                    "visual_plan": plan_path.name,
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
            self.assertAlmostEqual(float(probe.stdout.strip()), 15.0, delta=0.35)
            streams = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(result)],
                capture_output=True, text=True, timeout=20, check=True,
            )
            self.assertIn("video", streams.stdout)
            self.assertIn("audio", streams.stdout)


if __name__ == "__main__":
    unittest.main()
