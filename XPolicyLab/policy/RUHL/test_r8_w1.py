"""RGB replays and geometry probes. No simulated contact or score claims."""

import unittest
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import digits, motion, packing, policy, skills, stacking, tower
from .arm import TIP, chain, unwrap
from .eyes import Camera
from .test_engine import observation
from .test_hl_a import Replay, agent, execute
from .vision import VERTS, Item, proposals


def replay(row, name="r2_failures"):
    c = Replay(0)
    path = Path(__file__).resolve().parents[3] / "diag" / (name + ".jpg")
    image = cv2.imread(str(path))
    c.rgb = cv2.resize(image[240 * row : 240 * (row + 1), :320, ::-1], (640, 480))
    c.rgb[:46] = (120, 75, 50)

    c.wrist_metric_patch = unseen
    return c


def unseen(side, xy, z, half, ppm, with_mask):
    n = round(half * ppm) * 2 + 1
    return np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)


def item(width=0.04, length=0.12, height=0.025):
    return Item(
        np.zeros(2), width, length, height, 0, np.array([32, 64, 214]), 1, None, 1
    )


def glyph(value, angle, font=0, stroke=6):
    mask = np.zeros((96, 96), np.uint8)
    cv2.putText(mask, str(value), (24, 71), font, 2, 1, stroke)
    return cv2.warpAffine(
        mask,
        cv2.getRotationMatrix2D((48, 48), angle, 1),
        (96, 96),
        flags=cv2.INTER_NEAREST,
    )


def wrist_glyph(value, angle, font=0):
    mask = glyph(value, angle, font)
    x, y, w, h = cv2.boundingRect(mask)
    rgb = np.full((97, 97, 3), [120, 80, 60], np.uint8)
    i, j = 48 - h // 2, 48 - w // 2
    rgb[i : i + h, j : j + w][mask[y : y + h, x : x + w] > 0] = [35, 58, 209]
    return rgb, np.full(rgb.shape[:2], 255, np.uint8)


def digit_scene(values, table=(130, 82, 55), face=(36, 64, 206), masked=True):
    c = Replay()
    c.org = np.array([0.0, -0.10, 0.9])
    c.R = np.diag([1.0, -1.0, -1.0])
    c.P = np.array([[885, 0, 500], [0, 885, 320], [0, 0, 1]]) @ c.R.T
    c.inv = np.linalg.inv(c.P)
    c.rgb = np.full((640, 1000, 3), table, np.uint8)
    c.mask = np.zeros(c.rgb.shape[:2], np.uint8)
    for i in range(len(values)):
        x = (i - (len(values) - 1) / 2) * 0.073
        u, v = np.rint(c.project([x, 0, 0.003])).astype(int)
        cv2.circle(c.rgb, (u, v), 31, (225, 202, 156), -1)
    centers = [
        (-0.38, -0.25),
        (0.38, -0.25),
        (-0.10, -0.11),
        (0.08, -0.12),
        (0.41, -0.08),
    ]
    for d, xy, angle in zip(values, centers, (-25, 30, 0, -10, 20)):
        u, v = np.rint(c.project([*xy, 0.015])).astype(int)
        # Rotate about the center of the upright bounds. For a 7 this is
        # several mm away from the center of the rotated bounding box.
        mask = glyph(d, 0)
        x, y, w, h = cv2.boundingRect(mask)
        center = (x + (w - 1) / 2, y + (h - 1) / 2)
        transform = cv2.getRotationMatrix2D(center, angle, 1)
        transform[:, 2] += 48 - np.array(center)
        rotated = cv2.warpAffine(mask, transform, (96, 96), flags=cv2.INTER_NEAREST)
        c.rgb[v - 48 : v + 48, u - 48 : u + 48][rotated > 0] = face
    for u in (76, 924):
        cv2.rectangle(c.rgb, (u - 11, 448), (u + 11, 492), (18, 18, 20), -1)
        if masked:
            cv2.circle(c.mask, (u, 470), 82, 255, -1)
    c.wrist_metric_patch = unseen
    return c, centers[: len(values)]


class TestPolicyWiring(unittest.TestCase):
    def run_instruction(self, c, text, releases):
        a = agent(c)
        a.obs = {"instruction": text}
        labels = [step.label for step in execute(a, a.run())]
        self.assertEqual(labels.count("release"), releases)
        self.assertEqual(labels[-1], "home")
        return labels

    def test_stack_avoids_shadow(self):
        c = replay(0, "r1_random_failures")
        with patch.object(policy, "transfer", wraps=motion.transfer) as move:
            self.run_instruction(c, "stack the blocks", 3)
        cubes = [call.args[1].obj for call in move.call_args_list]
        pixels = [
            c.project([*a.xy, a.h / 2]) / 2
            for a in sorted(cubes, key=lambda a: a.xy[0])
        ]
        np.testing.assert_allclose(pixels, [[84, 116], [224, 140], [241, 112]], atol=4)

    def test_pack_uses_two_floor_lanes_and_their_supports(self):
        c = replay(6)
        # This legacy camera exercises the floor-only planner. A table
        # handoff adds a release, but does not consume a carton lane.
        route = stacking.carton_routes(c, skills.pack(c, proposals(c)))
        jobs = [j for j in route if j.mode == "pack"]
        self.assertEqual([j.pack_role for j in jobs], ["shoe", "car", "hammer", "brush"])
        a = agent(c)
        for j in route:
            steps = execute(a, motion.transfer(a, j))
            self.assertEqual(sum(s.label == "release" for s in steps), 1)
        self.assertGreater(np.linalg.norm(jobs[0].dst - jobs[1].dst), 0.05)
        for lower, upper in zip(jobs[:2], jobs[2:], strict=True):
            self.assertAlmostEqual(lower.z, 0.005)
            self.assertAlmostEqual(upper.z, lower.z + lower.obj.h)
            # Handles are inset from the wall, over the same support.
            self.assertLess(np.linalg.norm(upper.dst - lower.dst), lower.obj.w / 2)

    def test_tower_only_unloads_roof_and_cap(self):
        labels = self.run_instruction(replay(8), "build a tower using wooden boards", 8)
        releases = [i for i, label in enumerate(labels) if label == "release"]
        self.assertEqual(
            [labels[i - 1] for i in releases], ["land"] * 6 + ["unload"] * 2
        )

    def test_wrist_ocr_resorts_and_snaps_turns(self):
        c = replay(10)
        unseen = c.wrist_metric_patch
        scans = iter(
            [
                wrist_glyph(2, 89),
                wrist_glyph(7, -89, cv2.FONT_HERSHEY_DUPLEX),
                wrist_glyph(4, 1, cv2.FONT_HERSHEY_TRIPLEX),
                wrist_glyph(3, 179),
            ]
        )

        def wrist(side, xy, z, half, ppm, with_mask):
            if half == 0.048:
                return next(scans)
            return unseen(side, xy, z, half, ppm, with_mask)

        c.wrist_metric_patch = wrist
        with patch.object(motion, "transfer", wraps=motion.transfer) as move:
            self.run_instruction(c, "arrange the largest number", 4)
        jobs = [call.args[1] for call in move.call_args_list]
        self.assertEqual([j.digit for j in jobs], [7, 4, 3, 2])
        self.assertTrue(np.all(np.diff([j.dst[0] for j in jobs]) > 0))
        np.testing.assert_allclose(
            np.rad2deg([j.turn for j in jobs]) % 360, [90, 0, 180, 270]
        )


class TestBlocks(unittest.TestCase):
    def test_central_triple_over_shape_and_size_outliers(self):
        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = [110, 70, 30]
        centers = [[-0.18, -0.04], [0.01, -0.07], [0.18, -0.04]]
        for xy, w in zip(
            centers + [[0.33, 0.035], [-0.31, 0.035], [0.09, 0.08]],
            [0.045, 0.045, 0.045, 0.054, 0.025, 0.062],
        ):
            uv = c.project([*xy, c.z] + VERTS * w)
            cv2.fillConvexPoly(
                c.rgb, cv2.convexHull(np.int32(uv.round())), (38, 175, 200)
            )
        group = sorted(stacking.blocks(c, proposals(c)), key=lambda a: a.xy[0])
        np.testing.assert_allclose([a.xy for a in group], centers, atol=0.003)
        np.testing.assert_allclose([a.h for a in group], 0.045, atol=0.002)

    def test_random_shadow(self):
        c = replay(0, "r1_random_failures")
        group = stacking.blocks(c, proposals(c))
        pixels = sorted(
            [c.project([*a.xy, a.h / 2]) / 2 for a in group], key=lambda xy: xy[0]
        )
        np.testing.assert_allclose(pixels, [[84, 116], [224, 140], [241, 112]], atol=4)

    def test_wrist_over_pick_and_top(self):
        c = Camera(observation(np.zeros(3)))
        job = skills.stack(c, proposals(c), "stack blocks")[0]
        dst = job.dst.copy()
        with patch.object(
            motion,
            "wrist_servo_refine",
            side_effect=lambda c, s, xy, z, w, j, *args: (xy + [0.003, 0], w, j),
        ) as servo:
            a = agent(c)
            path = execute(a, motion.transfer(a, job))
        self.assertEqual(servo.call_count, 2)
        self.assertEqual(servo.call_args.args[-1], True)
        self.assertIn("center", [s.label for s in path])
        np.testing.assert_array_equal(job.dst, dst)

    def test_ambiguous_repair_is_suppressed(self):
        c = Camera(observation(np.zeros(3)))
        jobs = skills.stack(c, proposals(c), "stack blocks")
        dst = jobs[0].dst
        spare = replace(jobs[-1].obj, xy=dst + [0.08, 0], quality=1)
        with (
            patch.object(stacking, "top_center", return_value=dst + [0.005, 0]),
            patch.object(stacking, "legacy_blocks", return_value=[spare]) as pool,
        ):
            extra = stacking.repair(c, jobs, jobs)
            np.testing.assert_array_equal(extra.dst, dst)
            pool.return_value.append(replace(spare, xy=dst - [0.08, 0]))
            self.assertIsNone(stacking.repair(c, jobs, jobs))


class TestDigits(unittest.TestCase):
    def test_2160_skewed_glyphs(self):
        for font in (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        ):
            for stroke in (4, 5, 6, 7):
                for angle in range(-45, 45, 5):
                    for d in range(10):
                        with self.subTest(font=font, stroke=stroke, d=d, angle=angle):
                            value, yaw = digits.recognize(glyph(d, angle, font, stroke))
                            self.assertEqual(value, d)
                            self.assertAlmostEqual(np.rad2deg(yaw), angle, delta=10)

    def test_front_corners_and_colored_table(self):
        for values, table, face in (
            ([1, 2, 8, 7], (130, 82, 55), (36, 64, 206)),
            ([1, 9, 4, 7, 2], (60, 141, 164), (243, 214, 58)),
            ([4, 7, 2, 1, 9], (28, 128, 100), (27, 54, 190)),
        ):
            for masked in (False, True):
                with self.subTest(values=values, masked=masked):
                    c, centers = digit_scene(values, table, face, masked)
                    items = proposals(c)
                    with patch.object(
                        digits, "_contrast_tiles", wraps=digits._contrast_tiles
                    ) as fallback:
                        found = digits.numbers(c, items)
                    self.assertEqual(fallback.called, masked)
                    self.assertEqual(
                        [d for _, _, d in found], sorted(values, reverse=True)
                    )
                    for obj, _, value in found:
                        np.testing.assert_allclose(
                            obj.xy, centers[values.index(value)], atol=0.004
                        )
                    self.assertTrue(
                        np.all(np.diff([p[0] for _, p, _ in found]) > 0.065)
                    )

    def test_masked_replay_rejects_wood_grain(self):
        for row, expected in [(10, [8, 7, 2, 0]), (11, [7, 3, 1, 0])]:
            c = replay(row)
            baseline = digits.numbers(c, proposals(c))
            c.mask[:, :225] = 255
            c.mask[:, 415:] = 255
            c.mask[273:] = 255
            found = digits.numbers(c, proposals(c))
            self.assertEqual([v for _, _, v in found], expected)
            np.testing.assert_allclose(
                [a.xy for a, _, _ in found], [a.xy for a, _, _ in baseline], atol=0.005
            )

    def test_stroke_center_and_directed_landing(self):
        for value in (1, 7, 2, 4, 9):
            for angle in (-35, 0, 35):
                mask = glyph(value, angle)
                d, obj = digits.glyph_pose(item(height=0.014), mask, [48, 48], 1000)
                self.assertEqual(d, value)
                self.assertLess(np.linalg.norm(obj.grasp_offset), 0.008)
                x, y = np.rint(48 + (obj.xy + obj.grasp_offset) * [1000, -1000]).astype(
                    int
                )
                self.assertTrue(np.all(mask[y - 1 : y + 2, x - 1 : x + 2]))
                c = Replay()
                a = agent(c)
                side = -1 if value in (1, 7) else 1
                source = replace(obj, xy=np.array([0.38 * side, -0.25]))
                job = skills.Job(
                    source,
                    np.array([-0.105 * side, -0.01]),
                    0.003,
                    "digit",
                    -obj.jaw,
                    digit=d,
                )
                steps = execute(a, digits._place(a, job))
                self.assertEqual(steps[-1].label, "withdraw")
                for label, xy in (
                    ("pinch", source.xy + source.grasp_offset),
                    ("land", job.dst + motion.drop_offset(job, source.grasp_offset)),
                ):
                    step = next(s for s in steps if s.label == label)
                    arm, (q, _) = next(iter(step.goals.items()))
                    p, R = chain(q, c.robot[arm])[-1]
                    np.testing.assert_allclose((p + TIP * R[:, 0])[:2], xy, atol=0.0004)

    def test_wrist_ik_and_transfer_preflight_fallbacks(self):
        c = Replay()
        c.wrist_metric_patch = unseen
        a = agent(c)
        tile = replace(
            item(height=0.014), xy=np.array([0.38, -0.25]), grasp_offset=np.zeros(2)
        )
        down = motion.down

        def low_only(camera, side, xy, height, *args):
            if height < 0.1:
                return down(camera, side, xy, height, *args)

        with patch.object(motion, "down", side_effect=low_only):
            steps = execute(a, digits._read_source(a, tile))
        self.assertEqual(steps[-1].label, "read digit")
        self.assertIn("right", steps[-1].goals)

        def blocked_roll(camera, side, xy, height, jaw, *args):
            if abs(np.sin(jaw)) > 0.5:
                return down(camera, side, xy, height, jaw, *args)

        job = skills.Job(tile, np.array([0.1, -0.02]), 0.003, "digit", digit=4)
        with patch.object(motion, "down", side_effect=blocked_roll):
            steps = execute(a, digits._place(a, job))
        self.assertEqual(sum(s.label == "pinch" for s in steps), 1)
        self.assertEqual(steps[-1].label, "withdraw")

    def test_failed_lift_refreshes_pose_and_bounds_release(self):
        c = Replay()
        c.wrist_metric_patch = lambda *args: wrist_glyph(7, 30)
        a = agent(c)
        tile = replace(
            item(height=0.014), xy=np.array([-0.38, -0.25]), grasp_offset=np.zeros(2)
        )
        job = skills.Job(tile, np.array([-0.10, -0.01]), 0.003, "digit", digit=7)

        with (
            patch.object(a, "aperture", side_effect=[0.0, 0.23, 0.23]),
            patch.object(motion, "transfer", wraps=motion.transfer) as move,
        ):
            steps = execute(a, digits._place(a, job))
        self.assertEqual(sum(s.label == "pinch" for s in steps), 2)
        self.assertEqual(sum(s.label == "release" for s in steps), 1)
        retry = move.call_args.args[1]
        self.assertAlmostEqual(np.rad2deg(retry.turn), -30, delta=3)
        self.assertGreater(np.linalg.norm(retry.obj.xy - tile.xy), 0.003)
        np.testing.assert_array_equal(retry.dst, job.dst)
        for step in steps[-2:]:
            self.assertAlmostEqual(step.goals["left"][1], 0.45)

    def test_wait_and_rescan_before_ranking(self):
        initial, _ = digit_scene([1, 9, 4, 7, 2])
        # The rightmost front tile is genuinely covered on the first view.
        initial.rgb[430:510, 840:920] = (18, 18, 20)
        visible, _ = digit_scene([1, 9, 4, 7, 2])
        a = agent(initial)
        a.jobs.extend(skills.plan(initial, proposals(initial), "largest number"))
        self.assertEqual(len(a.jobs), 4)
        with patch.object(motion, "transfer", wraps=motion.transfer) as move:
            steps = execute(a, digits.scan_digits(a, a.jobs), [visible])
        self.assertEqual(steps[0].label, "clear view")
        self.assertNotIn("home", [step.label for step in steps])
        self.assertEqual(sum(s.label == "release" for s in steps), 5)
        jobs = sorted(
            (call.args[1] for call in move.call_args_list), key=lambda j: j.dst[0]
        )
        self.assertEqual([j.digit for j in jobs], [9, 7, 4, 2, 1])
        self.assertLess(a.frames, 1050)

    def test_offset_release_precedes_at_risk_neighbor(self):
        tile = replace(item(), grasp_offset=np.zeros(2))
        left = skills.Job(tile, np.zeros(2), mode="digit", digit=8)
        right = skills.Job(
            replace(tile, grasp_offset=np.array([-0.013, 0])),
            np.array([0.069, 0]),
            mode="digit",
            digit=0,
        )
        self.assertEqual(digits._placement_order([left, right]), [right, left])
        # A second descent on the left could now hit the neighboring zero.
        self.assertIsNone(digits.pad_correction(Replay(), "left", left, [right]))

    def test_cardinal_and_skew(self):
        for font in (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_PLAIN,
            cv2.FONT_HERSHEY_COMPLEX_SMALL,
        ):
            for angle in (0, 90, 180, 270, 30, -40):
                for d in range(10):
                    with self.subTest(font=font, d=d, angle=angle):
                        value, yaw = digits.recognize(glyph(d, angle, font))
                        self.assertEqual(value, d)
                        self.assertLessEqual(
                            abs(unwrap(np.rad2deg(yaw), angle, 360) - angle), 10
                        )

    def test_real_head_fallback_and_home(self):
        for row, expected in [(10, [8, 7, 2, 0]), (11, [7, 3, 1, 0])]:
            c = replay(row)
            numbers = digits.numbers(c, proposals(c))
            self.assertEqual([v for _, _, v in numbers], expected)
            self.assertTrue(np.all(np.diff([p[0] for _, p, _ in numbers]) > 0.055))
            a = agent(c)
            a.obs = {"instruction": "Arrange the largest number"}
            steps = execute(a, a.run())
            self.assertEqual(sum(s.label == "release" for s in steps), 4)
            self.assertEqual(steps[-1].label, "home")
            self.assertTrue(all(g == 1 for q, g in steps[-1].goals.values()))
            self.assertLess(a.frames, 1050)

    def test_wrist_value_and_orientation(self):
        c = Replay()
        for d, angle in [(6, -30), (9, 30), (2, 90), (7, 180)]:
            image = wrist_glyph(d, angle)
            c.wrist_metric_patch = lambda *args, image=image: image
            value, a = digits.read_wrist(c, "left", item(height=0.014))
            self.assertEqual(value, d)
            self.assertAlmostEqual(
                unwrap(np.rad2deg(a.jaw), angle, 360), angle, delta=8
            )

    def test_wrist_repair_and_abstention(self):
        c = Replay()
        job = skills.Job(item(height=0.014), np.zeros(2), 0.003, "digit", digit=6)
        for angle, shift in [(0, 0), (24, 0), (0, 7), (180, 0)]:
            m = glyph(6, angle)
            x, y, w, h = cv2.boundingRect(m)
            patch_rgb = np.full((93, 93, 3), 210, np.uint8)
            i, j = 46 - h // 2, 46 - w // 2 + shift
            patch_rgb[i : i + h, j : j + w][m[y : y + h, x : x + w] > 0] = job.obj.color
            valid = np.full((93, 93), 255, np.uint8)
            c.wrist_metric_patch = lambda *args, rgb=patch_rgb, v=valid: (rgb, v)
            fix = digits.pad_correction(c, "left", job)
            if angle or shift:
                self.assertEqual(fix.digit, 6)
                self.assertAlmostEqual(
                    unwrap(np.rad2deg(fix.turn), -angle, 360), -angle, delta=6
                )
                self.assertAlmostEqual(fix.obj.xy[0], shift / 1000, delta=0.003)
            else:
                self.assertIsNone(fix)
            valid[:] = 0
            self.assertIsNone(digits.pad_correction(c, "left", job))


class TestTower(unittest.TestCase):
    def test_wood_deck_touching_white_support(self):
        c = Replay()
        c.rgb[:] = [103, 55, 34]
        xy = np.array([0.008, -0.005])
        yaw = 0.11
        corners = cv2.boxPoints((tuple(xy), (0.24, 0.057), np.rad2deg(yaw)))
        cv2.fillConvexPoly(c.rgb, c.pixels(corners, 0.062), (234, 220, 181))
        corners = cv2.boxPoints(((-0.056, -0.057), (0.04, 0.046), 0))
        cv2.fillConvexPoly(c.rgb, c.pixels(corners, 0.062), (245, 245, 245))
        center, angle = tower.deck_pose(c, np.zeros(2), 0.062, 0.24)
        np.testing.assert_allclose(center, xy, atol=0.003)
        self.assertAlmostEqual(angle, yaw, delta=0.03)

    def test_cap_base_and_gentle_release(self):
        for angle in (0.13, -0.9, 1.5):
            triangle = np.array([[-25, 0], [25, 0], [0, 36]]) @ np.array(
                [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
            )
            jaw = tower.base_jaw(triangle, 0)
            self.assertAlmostEqual(
                unwrap(jaw - np.pi / 2, angle, np.pi), angle, places=5
            )
        for row in (8, 9):
            c = replay(row)
            jobs = skills.tower(c, proposals(c))
            self.assertEqual(len(jobs), 8)
            a = agent(c)
            for job in jobs[-2:]:
                steps = execute(a, tower.transfer(a, job))
                sequence = [step.label for step in steps]
                self.assertEqual(
                    sequence[-4:], ["land", "unload", "release", "withdraw"]
                )
                self.assertGreaterEqual(steps[-2].minimum, 7)

    def test_sliding_roof_stops_cap(self):
        c = replay(8)
        job = skills.tower(c, proposals(c))[-2]
        a = agent(c)
        a.jobs.append(skills.Job(item(), np.zeros(2), mode="cap"))
        result = []

        def attempt():
            result.append((yield from tower.transfer(a, job)))

        with patch.object(
            tower,
            "_placed_pose",
            side_effect=[(np.zeros(2), 0), (np.array([0.008, 0]), 0)],
        ):
            execute(a, attempt())
        self.assertEqual(result, [False])


class TestPacking(unittest.TestCase):
    def test_bulkier_end_is_front_under_reflection(self):
        c = Replay()
        for sign in (-1, 1):
            for head, handle in [(0.023, 0.005), (0.020, 0.015), (0.014, 0.008)]:
                pts = np.array(
                    [
                        [-0.06, -handle],
                        [0.032, -handle],
                        [0.032, -head],
                        [0.06, -head],
                        [0.06, head],
                        [0.032, head],
                        [0.032, handle],
                        [-0.06, handle],
                    ]
                ) * [sign, 1]
                a = replace(item(), jaw=-np.pi / 2)
                a.contour = c.pixels(pts, a.h * 0.57)[:, None]
                np.testing.assert_allclose(
                    packing.front_axis(c, a), [sign, 0], atol=1e-6
                )

    def test_slot_geometry(self):
        for widths in ((0.04, 0.035, 0.025, 0.014), (0.064, 0.054, 0.04, 0.018)):
            layout = packing.slots([item(w) for w in widths])
            self.assertEqual(len(layout), 4)
            for a, y, z in layout:
                self.assertLess(abs(y) + a.w / 2, 0.135 / 2)
                self.assertLess(z + a.h, 0.105)
            for (a, y, z), (b, v, w) in combinations(layout, 2):
                self.assertTrue(
                    abs(y - v) > (a.w + b.w) / 2 or w >= z + a.h or z >= w + b.h
                )

    def test_diagnostic_boxes_and_directed_turns(self):
        for row in (6, 7):
            c = replay(row)
            items = proposals(c)
            _, axis, _ = packing.locate_box(c, items)
            jobs = packing.pack(c, items)
            self.assertEqual(len(jobs), 4)
            for job in jobs:
                front = packing.front_axis(c, job.obj)
                ct, st = np.cos(job.turn), np.sin(job.turn)
                np.testing.assert_allclose(
                    np.array([[ct, -st], [st, ct]]) @ front, -axis, atol=1e-6
                )
                a = agent(c)
                steps = execute(a, motion.transfer(a, job))
                self.assertEqual(steps[-1].label, "withdraw")
