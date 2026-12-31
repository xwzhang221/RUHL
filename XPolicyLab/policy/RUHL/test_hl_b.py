"""Contrast probes for the eight RGB skills, with no simulator dependency.

The JPEG sheets have no original camera matrices. Their replay uses a nominal
pinhole camera and no projected arms, so it tests proposals and planned motion
only. A useful follow-up when a dry run succeeds but contact fails is to
measure the tool tip through interpolation, including the approach. These
checks cannot establish object retention or actual contact forces.
"""

import unittest
from collections import deque
from dataclasses import replace
from math import pi
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from . import arm, assembly, coin, generalization, long_horizon, memory_skills, pens
from . import precision_skills as precision
from .motion import interpolate
from .policy import Agent
from .test_engine import Camera, observation
from .vision import proposals


def crop(round_number, row, column=0):
    file = {
        3: "r3_wave3a_failures.jpg",
        4: "r4_contrast.jpg",
        5: "r5_contrast_a.jpg",
    }[round_number]
    sheet = cv2.imread(str(Path(__file__).resolve().parents[3] / "diag" / file))
    top, left = 240 * row, 320 * column
    rgb = cv2.resize(sheet[top : top + 240, left : left + 320, ::-1], (640, 480))
    obs = observation(np.zeros(3))
    head = obs["vision"]["cam_head"]
    head["color"] = rgb
    head["intrinsic_matrix"][0, 0] = head["intrinsic_matrix"][1, 1] = 574
    t = head["extrinsic_matrix"]
    t[:3, 3] = [0, -0.815, 1.579]
    a = 0.81
    t[:3, :3] = [[1, 0, 0], [0, np.sin(a), -np.cos(a)], [0, np.cos(a), np.sin(a)]]
    camera = Camera(obs)
    camera.robot_mask_head = lambda: np.zeros(rgb.shape[:2], np.uint8)
    return camera


def replay(camera, instruction, openings=(), trace=None):
    """Static RGB and ideal nonempty grips. Charge observation barriers too."""
    agent = Agent()
    agent.obs = {"instruction": instruction}
    agent._camera = camera
    agent.home = {k: v.copy() for k, v in camera.state.items() if "joint" in k}
    agent.hold = agent.home.copy()
    grips = iter(openings)
    agent.aperture = lambda side: next(grips, 0.54)
    steps = []
    for step in agent.run():
        if step is None:
            agent.frames += 8 - agent.frames % 8
            continue
        steps.append(step.label)
        for _ in interpolate(agent.hold, step):
            agent.frames += 1
            if trace is not None:
                for side, (_, g) in step.goals.items():
                    p, r = arm.chain(agent.joints(side), camera.robot[side])[-1]
                    tip = p + arm.TIP * r[:, 0] - [0, 0, camera.z]
                    trace.setdefault(step.label, []).append((tip, r, g))
    return steps, agent.frames


def wrist(image):
    return SimpleNamespace(
        wrist_metric_patch=lambda *args: (
            image,
            np.full(image.shape[:2], 255, np.uint8),
        )
    )


def t_patch(color, yaw, shift=(0, 0)):
    # Top-face geometry in millimetres. Image rows increase toward -Y.
    y, x = np.mgrid[73:-74:-1, -73:74]
    x, y = x - shift[0], y - shift[1]
    u = np.cos(yaw) * x + np.sin(yaw) * y
    v = -np.sin(yaw) * x + np.cos(yaw) * y
    face = (abs(u) <= 40) & (abs(v) <= 30) & ((u >= 20) | (abs(v) <= 10))
    rgb = np.full((147, 147, 3), (122, 77, 55), np.uint8)
    rgb[face] = (249, 54, 74) if color == "red" else (51, 49, 251)
    return rgb, np.full(face.shape, 255, np.uint8)


class SwapTTests(unittest.TestCase):
    def test_cover_blocks_protected_source(self):
        import hashlib
        import inspect

        protected = (
            memory_skills.primaries,
            memory_skills.yellow_cups,
            memory_skills.cover,
        )
        original = "b34a5e32a95d60e3fd3528578769c4f193cbe1c0817b5d78620ce9aafe3ba608"
        self.assertEqual(
            hashlib.sha256(
                "".join(map(inspect.getsource, protected)).encode()
            ).hexdigest(),
            original,
        )

    def test_agent_dispatches_swap_t(self):
        agent = Agent()
        agent.obs = {"instruction": "Swap the two T-shaped blocks"}
        camera = agent._camera = Camera(observation(np.zeros(3)))
        step = object()
        with patch.object(memory_skills, "swap_program", return_value=[step]) as program:
            self.assertIs(next(agent.run()), step)
            program.assert_called_once_with(agent, camera)

    def test_swap_wrist_directed_pose(self):
        for color, (obj, _) in memory_skills.detect_ts(crop(3, 0)).items():
            for angle in (0, pi / 2, pi, 3.94, 6.20):
                image, valid = t_patch(color, angle, (7, -5))
                camera = wrist(image)
                camera.wrist_metric_patch = unittest.mock.Mock(
                    return_value=(image, valid)
                )
                guess = (obj, arm.unwrap(angle + 0.2, 0))
                result = memory_skills.wrist_t(camera, "right", color, guess)
                camera.wrist_metric_patch.assert_called_once_with(
                    "right", obj.xy, obj.h, 0.073, 1000, True
                )
                refined, yaw = result
                np.testing.assert_allclose(
                    refined.xy, obj.xy + [0.007, -0.005], atol=0.001
                )
                self.assertLess(abs(arm.unwrap(yaw, angle) - angle), np.deg2rad(2))
                self.assertAlmostEqual(refined.jaw, yaw + pi / 2)
                self.assertLess(refined.grasp_offset @ memory_skills.direction(yaw), 0)
                self.assertAlmostEqual(
                    refined.grasp_offset @ memory_skills.direction(refined.jaw), 0
                )
                valid.fill(0)
                self.assertIsNone(memory_skills.wrist_t(camera, "right", color, guess))

    def test_swap_wrist_rejects_false_corrections(self):
        obj, _ = memory_skills.detect_ts(crop(3, 0))["red"]
        image, _ = t_patch("red", 0)
        for color, prior in (("blue", 0), ("red", pi)):
            self.assertIsNone(
                memory_skills.wrist_t(wrist(image), "left", color, (obj, prior))
            )
        image[:, 92:] = 0  # Only the shaft remains visible.
        self.assertIsNone(memory_skills.wrist_t(wrist(image), "left", "red", (obj, 0)))

    def test_swap_close_pair_and_mirrored_colors(self):
        c = crop(3, 0)
        template = memory_skills.detect_ts(c)["red"][0]

        def pose(x, angle):
            a = replace(template, w=0.060, l=0.080)
            return memory_skills._stem(a, np.array([x, -0.13]), angle, a.l)

        left, right = pose(-0.043, -pi / 2), pose(0.043, pi)
        boxes = memory_skills._t_boxes
        gap = min(memory_skills._gap(a, b) for a in boxes(left) for b in boxes(right))
        self.assertTrue(0 < gap < 0.03)
        for clear, crowded in (("blue", "red"), ("red", "blue")):
            seen = {clear: right, crowded: left}
            mem = {}
            with patch.object(memory_skills, "detect_ts", return_value=seen):
                jobs = memory_skills.swap(c, mem, narrow=True)
            self.assertEqual(mem["order"], (clear, crowded))
            self.assertLess(mem["opening"], 0.64)
            np.testing.assert_allclose(jobs[0].obj.xy, right[0].xy)
            np.testing.assert_allclose(jobs[1].dst, right[0].xy)
            np.testing.assert_allclose(jobs[2].dst, left[0].xy)
            for obj, _ in (left, right):
                self.assertGreater(np.linalg.norm(mem["stage"] - obj.xy), 0.115)
            self.assertAlmostEqual(np.cos(jobs[0].obj.jaw - right[1]), 0)
            self.assertAlmostEqual(jobs[0].turn + jobs[1].turn + jobs[2].turn, 0)
            self.assertGreater(
                memory_skills._approach(right, left, mem["opening"])[1],
                memory_skills._approach(left, right, mem["opening"])[1],
            )

    def test_swap_sliding_pinch_and_narrower_fingers(self):
        template = memory_skills.detect_ts(crop(3, 0))["red"][0]
        a = replace(template, w=0.060, l=0.080)
        left = memory_skills._stem(a, np.zeros(2), 0, a.l)
        right = memory_skills._stem(a, np.array([0.045, 0.045]), 3 * pi / 4, a.l)
        _, wide = memory_skills._approach(left, right, 0.64)
        chosen, narrow = memory_skills._approach(left, right, 0.50)
        self.assertGreater(narrow, wide + 0.003)
        self.assertLess(chosen.grasp_offset[0], left[0].grasp_offset[0])
        self.assertGreater(chosen.grasp_offset[0] - 0.012, -0.040)
        self.assertAlmostEqual(chosen.grasp_offset[1], 0)

    def test_swap_drift_threshold_and_wrap(self):
        obj, _ = memory_skills.detect_ts(crop(3, 1))["red"]
        goal = obj.xy.copy(), np.deg2rad(359)
        for dx, degrees, expected in (
            (0.006, 6, False),
            (0.0061, 0, True),
            (0, 6.1, True),
            (0.07, 0, False),
        ):
            seen = replace(obj, xy=obj.xy + [dx, 0]), np.deg2rad(degrees - 1)
            job = memory_skills._correction(seen, goal)
            self.assertEqual(job is not None, expected)
            if expected:
                np.testing.assert_allclose(job.dst, goal[0])
                self.assertAlmostEqual(job.turn, -np.deg2rad(degrees))
                self.assertFalse(np.shares_memory(job.dst, goal[0]))

    def test_swap_late_refresh_keeps_last_transfer(self):
        c = crop(3, 0)
        mem = {}
        jobs = memory_skills.swap(c, mem)
        first, second = mem["order"]
        targets = mem["t_poses"]
        yaw = targets[first][1] + 0.15
        seen = {
            first: (
                replace(jobs[2].obj, xy=mem["stage"] + [0.009, 0]),
                targets[first][1] + jobs[0].turn,
            ),
            second: (
                replace(jobs[1].obj, xy=jobs[1].dst + [0.012, 0], jaw=yaw + pi / 2),
                yaw,
            ),
        }
        self.assertIsNotNone(memory_skills._correction(seen[second], targets[first]))
        mem["barrier"] = 264
        todo = deque(jobs[-1:])
        with patch.object(memory_skills, "detect_ts", return_value=seen):
            memory_skills.refresh_sources(c, todo, mem)
        self.assertEqual(len(todo), 1)
        np.testing.assert_allclose(todo[0].obj.xy, seen[first][0].xy)
        np.testing.assert_allclose(todo[0].dst, targets[second][0])

    def test_swap_wrist_program_and_return_budget(self):
        from .motion import clear_view, reset

        for drift in (None, "red", "blue", "miss"):
            c = crop(3, 0)
            seen = memory_skills.detect_ts(c)
            first, second = "red", "blue"
            alpha, beta = seen[first][1], seen[second][1]
            with patch.object(memory_skills, "detect_ts", return_value=seen):
                jobs = memory_skills.swap(c, {}, narrow=True)
            stage_yaw = alpha + jobs[0].turn
            images = [
                t_patch(first, alpha, (3, -2)),
                t_patch(second, beta, (-2, 3)),
                t_patch(first, stage_yaw, (4, 0)),
                t_patch(second, beta, (2, 0)),
                t_patch(second, alpha, (9, 0) if drift == second else (0, 0)),
            ]
            if drift == second:
                images.append(t_patch(second, alpha))
            images.extend(
                [
                    t_patch(first, stage_yaw),
                    t_patch(first, beta + (0.18 if drift == first else 0)),
                ]
            )
            if drift == first:
                images.append(
                    t_patch(first, beta + 0.18)
                )  # Still off, no second repair.
            if drift == "miss":
                images.insert(2, t_patch(first, alpha, (1, 0)))
            c.wrist_metric_patch = unittest.mock.Mock(side_effect=images)
            agent = Agent()
            agent._camera = c
            agent.home = {k: v.copy() for k, v in c.state.items() if "joint" in k}
            agent.hold = agent.home.copy()
            agent.aperture = unittest.mock.Mock(
                side_effect=([0] if drift == "miss" else []) + [0.22] * 3
            )

            def run(agent, c):
                yield clear_view(agent)
                yield None
                yield from memory_skills.swap_program(agent, c)
                yield reset(agent)

            releases = []
            with patch.object(memory_skills, "detect_ts", return_value=seen):
                for step in run(agent, c):
                    if step is None:
                        agent.frames += 8 - agent.frames % 8
                        continue
                    agent.frames += len(list(interpolate(agent.hold, step)))
                    if step.label == "release":
                        side, (q, g) = next(iter(step.goals.items()))
                        p, r = arm.chain(q, c.robot[side])[-1]
                        releases.append((p + arm.TIP * r[:, 0])[:2])
                        self.assertEqual(g, agent.mem["opening"])
            self.assertEqual(c.wrist_metric_patch.call_count, len(images))
            corrected = [drift] if drift in (first, second) else []
            self.assertEqual(agent.mem.get("corrected", []), corrected)
            self.assertEqual(len(releases), 3 + len(corrected))
            for name, shift in ((first, [0.003, -0.002]), (second, [-0.002, 0.003])):
                expected = seen[name][0].xy + shift
                np.testing.assert_allclose(
                    agent.mem["t_poses"][name][0], expected, atol=0.001
                )
                index = -1 if name == second else (2 if drift == second else 1)
                np.testing.assert_allclose(releases[index], expected, atol=0.003)
            self.assertLessEqual(agent.frames, 388)
            for key, original in agent.home.items():
                np.testing.assert_allclose(agent.hold[key], original)


class ContrastTests(unittest.TestCase):
    def test_coin_wrist_face_and_slot_transfer(self):
        # Rotate the rim independently of the head estimate. Its long
        # axis is the coin plane, so the grip must close across that axis.
        rgb = np.full((127, 127, 3), (123, 74, 47), np.uint8)
        box = cv2.boxPoints(((70, 58), (43, 5), 29))
        cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), (229, 178, 48))
        for row in (17, 18):
            c = crop(5, row)
            piece, slot = coin.coin_scene(c)
            refined = coin.edge_pose(wrist(rgb), piece)
            xy = piece.xy + np.array([7, 5]) / 1500
            np.testing.assert_allclose(refined.xy, xy, atol=0.001)
            trace = {}
            with patch.object(coin, "edge_pose", return_value=refined):
                steps, n = replay(c, "deposit coin", [0.035], trace)
            self.assertLessEqual(n, 300)
            self.assertEqual(steps.count("pinch"), 1)
            self.assertGreaterEqual(len(trace["pinch"]), 12)
            self.assertEqual(steps[-1], "home")
            center, rotation, g = trace["pinch"][-1]
            np.testing.assert_allclose(center, [*xy, 0.019], atol=0.0004)
            self.assertEqual(g, 0)
            self.assertLess(
                abs(
                    rotation[:2, 1] @ [np.cos(np.deg2rad(29)), -np.sin(np.deg2rad(29))]
                ),
                0.04,
            )
            for p, _, g in trace["extract"] + trace["lift coin"]:
                np.testing.assert_allclose(p[:2], xy, atol=0.003)
                self.assertEqual(g, 0)
            self.assertGreaterEqual(p[2] - center[2], 0.12)
            normal = [np.cos(slot.jaw), np.sin(slot.jaw)]
            for p, r, g in trace["insert"]:
                np.testing.assert_allclose(p[:2], slot.xy, atol=0.001)
                self.assertGreater(abs(r[:2, 1] @ normal), 0.999)
                self.assertEqual(g, 0)
            missed, _ = replay(c, "deposit coin", [0])
            self.assertIn("miss", missed)
            self.assertNotIn("over slot", missed)

    def test_coin_and_slot(self):
        # Absolute brown merged into the table on ep1. A wrist reflection
        # near the gripper competes with the dark holder on ep0.
        for row, coin_uv, slot_uv in [
            (6, (88, 126), (247, 118)),
            (7, (69, 126), (261, 122)),
        ]:
            c = crop(4, row)
            piece, slot = coin.coin_scene(c)
            for item, z, uv in [(piece, 0.021, coin_uv), (slot, 0.108, slot_uv)]:
                np.testing.assert_allclose(
                    c.project([*item.xy, c.z + z]) / 2, uv, atol=4
                )
            steps, n = replay(c, "deposit coin")
            self.assertEqual(steps.count("insert"), 1)
            self.assertLessEqual(n, 300)

    def test_occluded_bank_needs_wrist_confirmation(self):
        blank = np.full((111, 111, 3), 210, np.uint8)
        slot = SimpleNamespace(xy=np.array([0.24, -0.08]), jaw=pi / 2, quality=0)
        self.assertIsNone(coin.slot_pose(wrist(blank), "right", slot))
        cv2.rectangle(blank, (48, 41), (82, 46), (33, 23, 12), -1)
        p, yaw = coin.slot_pose(wrist(blank), "right", slot)
        np.testing.assert_allclose(p, slot.xy + [0.010, 0.0115], atol=0.001)
        self.assertAlmostEqual(yaw, pi / 2)

    def test_four_pens_and_reachable_station(self):
        for row in (11, 12):
            c = crop(4, row)
            holder, tools = pens.pen_scene(c)
            self.assertEqual(len(tools), 4)
            self.assertGreater(holder[0], 0)
            steps, n = replay(c, "fill pen holder")
            self.assertEqual(steps.count("insert"), 4)
            self.assertLess(steps.index("brace holder"), steps.index("insert"))
            self.assertLessEqual(n, 1100)

    def test_holder_and_pen_miss_recovery(self):
        steps, n = replay(crop(4, 11), "fill pen holder", [0.15, 0.8, 0.0])
        self.assertEqual(steps.count("miss"), 2)
        self.assertEqual(steps.count("inspect rim"), 2)
        self.assertEqual(steps.count("insert"), 4)
        self.assertLessEqual(n, 1100)

    def test_pen_end_in_both_directions(self):
        # Core scan along a horizontal pen, then mirror just the pen.
        class View:
            z = 0

            def project(self, p):
                return p[..., :2] * [1000, -1000] + [100, 30]

        c = View()
        for kind in ("gold", "white", "black", "marker"):
            img = np.full((61, 201, 3), (141, 82, 58), np.uint8)
            col = (26, 24, 23) if kind in ("gold", "black") else (238, 237, 234)
            img[22:39, 30:171] = col
            if kind == "gold":
                img[23:31, 134:167] = (255, 192, 26)
            elif kind == "white":
                img[22:39, 30:42] = 20
            elif kind == "black":
                img[22:39, 35:57] = 239
            else:
                img[22:39, 30:171] = (105, 209, 245)
                img[22:39, 132:136] = (12, 89, 120)
            obj = SimpleNamespace(xy=np.zeros(2), l=0.14, w=0.016, jaw=-pi / 2)
            for sign in (1, -1):
                c.rgb = img[:, ::sign].copy()
                self.assertGreater(sign * pens.pen_end(c, obj)[0], 0.99, kind)

    def test_fasten_all_three(self):
        # Check which end is the loose nut, not just the pairing count.
        for row, nut_centers in (
            (13, [(61, 141), (185, 145), (231, 118)]),
            (14, [(76, 123), (108, 117), (162, 113)]),
        ):
            c = crop(4, row)
            jobs = sorted(assembly.fasteners(c), key=lambda j: j.obj.xy[0])
            uv = [c.project([*j.obj.xy, c.z + 0.009]) / 2 for j in jobs]
            np.testing.assert_allclose(uv, nut_centers, atol=4)
            steps, n = replay(c, "fasten screws")
            self.assertEqual(steps.count("thread"), 81)
            self.assertEqual(steps.count("start bore"), 3)
            self.assertLessEqual(n, 1900)

    def test_pale_purple_and_white_coexist(self):
        c = crop(4, 13)
        for colors in [
            ((233, 192, 225), (225, 225, 224), (12, 179, 42)),
            ((235, 220, 32), (211, 18, 12), (35, 47, 197)),
        ]:
            c.rgb[:] = (146, 84, 50)
            for x, col in zip((200, 320, 440), colors):
                cv2.circle(c.rgb, (x, 270), 10, col, -1)
                cv2.circle(c.rgb, (x, 270), 4, (60, 40, 30), -1)
                cv2.ellipse(c.rgb, (x, 225), (9, 13), 0, 0, 360, col, -1)
            jobs = assembly.fasteners(c)
            self.assertEqual(len(jobs), 3)
            for j in jobs:
                np.testing.assert_allclose(j.obj.color, j.target.color)
                self.assertLess(j.obj.xy[1], j.dst[1])

    def test_bolt_top_over_foot(self):
        rgb = np.full((83, 83, 3), 54, np.uint8)
        cv2.circle(rgb, (46, 37), 19, (115, 115, 115), -1)
        cv2.circle(rgb, (46, 37), 9, (219, 219, 219), -1)
        job = SimpleNamespace(dst=np.array([0.15, -0.12]), z=0.042)
        np.testing.assert_allclose(
            assembly.bolt_center(wrist(rgb), "right", job),
            job.dst + [0.005, 0.004],
            atol=0.001,
        )

    def test_proportional_row(self):
        widths = np.array([0.03, 0.046, 0.067, 0.094, 0.117])
        row = generalization.doll_slots(widths)
        np.testing.assert_allclose(row[[0, -1]], [-0.26, 0.26])
        self.assertTrue(
            np.all(np.diff(row) - (widths[1:] + widths[:-1]) / 2 >= 0.022 - 1e-9)
        )
        self.assertGreater(row[4] - row[3], row[1] - row[0] + 0.01)
        for i in (6, 7):
            c = crop(3, i)
            jobs = generalization.order_dolls(c, proposals(c))
            final = {}
            for j in jobs:
                final[j.obj.w] = j.dst
            self.assertEqual(len(final), 5)
            points = np.array([final[k] for k in sorted(final)])
            self.assertTrue(np.all(np.diff(points[:, 0]) > 0.055))
            self.assertLess(np.ptp(points[:, 1]), 0.035)

    def test_doll_background_change(self):
        c = crop(3, 6)
        hsv = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV)
        background = (hsv[:, :, 0] < 16) & (hsv[:, :, 2] > 70)
        c.rgb[background] = (67, 100, 140)
        self.assertEqual(len(generalization.dolls(c, [])), 5)

    def test_doll_depth_reverses_pixel_order(self):
        c = crop(5, 12)
        theta = np.linspace(0, 2 * pi, 96)
        ring = np.column_stack([np.cos(theta), np.sin(theta)])
        widths = [0.040, 0.063, 0.069, 0.087, 0.101]
        xs = [-0.32, -0.10, 0.03, 0.16, 0.32]
        for near, far in ((-0.21, 0.10), (0.10, -0.21)):
            c.rgb[:] = (135, 80, 61)
            pixels = []
            for x, y, w in zip(xs, [-0.09, near, far, -0.12, -0.06], widths):
                rings = []
                for height, radius in ((0, 0.23), (0.66, 0.5), (1.32, 0.2)):
                    xy = [x, y] + ring * w * radius
                    rings.append(np.c_[xy, np.full(len(xy), c.z + w * height)])
                uv = c.project(np.vstack(rings))
                hull = cv2.convexHull(np.int32(np.rint(uv)))
                cv2.fillConvexPoly(c.rgb, hull, (234, 221, 28))
                pixels.append(cv2.contourArea(hull))
            self.assertEqual(pixels[1] > pixels[2], near < far)
            group = generalization.dolls(c, [])
            np.testing.assert_allclose([a.w for a in group], widths, atol=0.003)
            np.testing.assert_allclose([a.xy[0] for a in group], xs, atol=0.004)

    def test_last_doll_crossing_and_carry_height(self):
        for row in (11, 12, 13):
            c = crop(5, row)
            jobs = generalization.order_dolls(c, proposals(c))
            final = {job.obj.w: i for i, job in enumerate(jobs)}
            self.assertEqual(len(final), 5)
            placements = [final[w] for w in sorted(final)]
            self.assertLess(placements[4], placements[3])
            trace = {}
            steps, n = replay(c, "nesting dolls", trace=trace)
            self.assertEqual(steps.count("release"), len(jobs))
            self.assertLessEqual(n, 1050)
            self.assertGreaterEqual(min(p[2] for p, _, _ in trace["carry"]), 0.175)

    def test_staging_breaks_blocked_slot_cycle(self):
        c = crop(5, 13)
        group = generalization.dolls(c, [])
        # A cycle between dolls 2 and 4 previously kept shuttling doll 1.
        positions = np.array(
            [
                [-0.1808, -0.2277],
                [0.1166, 0.0004],
                [0.2685, -0.1398],
                [-0.2278, -0.0254],
                [0.244, 0.0784],
            ]
        )
        parts = [replace(a, xy=p.copy()) for a, p in zip(group, positions)]
        with patch.object(generalization, "dolls", return_value=parts):
            jobs = generalization.order_dolls(c, [])
        for job in jobs:
            i = [a.w for a in group].index(job.obj.w)
            for j, a in enumerate(group):
                if i != j:
                    gap = np.linalg.norm(job.dst - positions[j]) - (job.obj.w + a.w) / 2
                    self.assertGreater(gap, 0.005)
            positions[i] = job.dst
        self.assertTrue(np.all(np.diff(positions[:, 0]) > 0.03))
        self.assertLess(np.ptp(positions[:, 1]), 0.035)

    def test_wrist_shaft_servo_and_retry(self):
        rgb = np.full((129, 129, 3), (135, 86, 49), np.uint8)
        cv2.line(rgb, (36, 64), (114, 48), (250, 213, 165), 4)
        cv2.rectangle(rgb, (95, 35), (109, 87), (204, 204, 205), -1)
        center, head = precision.shaft_pose(
            wrist(rgb), "left", np.zeros(2), np.array([-0.044, 0])
        )
        self.assertAlmostEqual(center[1], 0.00575, delta=0.001)
        np.testing.assert_allclose((center - head) / 0.044, [0.98, 0.201], atol=0.02)
        for row in (14, 15, 16):
            c = crop(5, row)
            _, grasp, ball = precision.xylophone(c)
            trace = {}
            steps, n = replay(c, "mallet xylophone", [0, 0.06], trace)
            self.assertEqual(steps.count("miss"), 1)
            self.assertEqual(steps.count("strike"), 8)
            self.assertLessEqual(n, 500)
            p, r, g = trace["pinch"][-1]
            self.assertEqual(g, 0)
            self.assertGreaterEqual(len(trace["pinch"]), 24)
            np.testing.assert_allclose(p, [*grasp, 0.008], atol=0.0004)
            self.assertLess(abs(r[:2, 1] @ (grasp - ball)), 0.0001)
            lift = trace["lift mallet"][-1][0]
            np.testing.assert_allclose(lift - p, [0, 0, 0.05], atol=0.0004)
            missed, _ = replay(c, "mallet xylophone", [0, 0])
            self.assertEqual(missed.count("pinch"), 2)
            self.assertNotIn("strike", missed)

    def test_mallet_reacquires_shifted_shaft_on_retry(self):
        c = crop(5, 15)
        _, grasp, ball = precision.xylophone(c)
        shift = np.array([0.002, 0.006])
        trace = {}
        with patch.object(
            precision,
            "shaft_pose",
            side_effect=[(grasp, ball), (grasp + shift, ball + shift)],
        ) as observe:
            steps, n = replay(c, "mallet xylophone", [0, 0.06], trace)
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(steps.count("strike"), 8)
        self.assertLessEqual(n, 500)
        np.testing.assert_allclose(
            trace["pinch"][-1][0][:2], grasp + shift, atol=0.0004
        )

    def test_shaft_and_strike_centers(self):
        for row in (2, 3):
            c = crop(3, row)
            keys, grasp, ball = precision.xylophone(c)
            self.assertTrue(np.all(np.diff(keys[:, 0]) > 0.021))
            self.assertLess(grasp[row - 2], ball[row - 2])
            path = precision.mallet_path(c, "left", np.zeros(6), keys, grasp, ball, 0)

            def frame(step, base=c.robot["left"]):
                return arm.chain(step.goals["left"][0], base)[-1]

            rel = frame(path[1])[1].T @ np.r_[ball - grasp, 0.003]
            heads = []
            for step in path:
                if step.label in ("strike", "rebound"):
                    p, r = frame(step)
                    heads.append(p + r @ ([0.145, 0, 0] + rel))
                    self.assertLess((r @ rel)[2], -0.015)
            heads = np.asarray(heads)
            np.testing.assert_allclose(heads[::2, :2], keys, atol=0.0025)
            self.assertTrue(np.all(heads[1::2, 2] - heads[::2, 2] > 0.04))
            self.assertLessEqual(replay(c, "mallet xylophone")[1], 500)

    def test_rack_holes_and_straight_insertion(self):
        for row in (4, 5):
            c = crop(3, row)
            bodies, holes = precision.tubes(c)
            self.assertEqual(len(bodies), 3)
            self.assertTrue(np.all(np.diff(np.array(holes)[:, 0]) > 0.05))
            tube = bodies[0]
            side = "left"
            path = precision.tube_path(c, side, np.zeros(6), tube, holes[0])
            base = c.robot[side]
            for step, z in zip(path[:4], [0.127, 0.011, 0.011, 0.127]):
                p, r = arm.chain(step.goals[side][0], base)[-1]
                np.testing.assert_allclose(
                    p + arm.TIP * r[:, 0], [*tube[0], c.z + z], atol=0.0004
                )
            self.assertEqual(path[1].goals[side][1], 0.62)
            self.assertEqual(path[4].speed, 0.068)
            r = arm.chain(path[1].goals[side][0], base)[-1][1]
            axis = r.T @ np.r_[np.cos(tube[1]), np.sin(tube[1]), 0]
            hold = {
                "left_arm_joint_state": path[4].goals[side][0],
                "left_ee_joint_state": np.zeros(1),
            }
            for step in path[5:]:
                for _ in interpolate(hold, step):
                    p, r = arm.chain(hold["left_arm_joint_state"], base)[-1]
                    self.assertGreater((r @ axis)[2], 0.999)
                    tip = p + r @ ([0.145, 0, 0] - tube[2] * axis)
                    np.testing.assert_allclose(tip[:2], holes[0], atol=0.0015)
                if step.label == "insert":
                    self.assertAlmostEqual(tip[2] - c.z, 0.004, delta=0.0004)
                    self.assertGreaterEqual(step.minimum, 8)
            steps, n = replay(c, "tubes rack")
            self.assertEqual(steps.count("insert"), 3)
            self.assertEqual(steps.count("withdraw"), 3)
            self.assertLessEqual(n, 500)

    def test_wrist_two_holes_recover_third(self):
        rgb = np.full((219, 219, 3), 190, np.uint8)
        holes = [np.array([x, 0.04]) for x in (-0.064, 0, 0.064)]
        for x in (45, 173):
            cv2.circle(rgb, (x + 11, 115), 12, (71, 47, 36), -1)
        out = precision.refine_holes(wrist(rgb), "left", holes)
        np.testing.assert_allclose(out, np.array(holes) + [0.011, -0.006], atol=0.001)

    def test_partial_rack_and_wrist_yaw(self):
        rack = SimpleNamespace(xy=np.zeros(2), jaw=-pi / 2, w=0.1, l=0.18)
        # Three contiguous holes at the left are only half the desired span.
        partial = [np.array([x, 0.025]) for x in (-0.064, -0.032, 0)]
        holes = precision.rack_row(rack, partial + [np.array([0.01, -0.059])])
        np.testing.assert_allclose(
            holes, [[-0.064, 0.025], [0, 0.025], [0.064, 0.025]], atol=0.002
        )
        rgb = np.full((219, 219, 3), 190, np.uint8)
        for i in (-2, -1, 1, 2):
            cv2.circle(rgb, (115 + 32 * i, 113 - 2 * i), 11, (72, 48, 33), -1)
        out = precision.refine_holes(wrist(rgb), "right", holes)
        np.testing.assert_allclose(
            out,
            [holes[1] + [0.006 + i * 0.032, -0.004 + i * 0.002] for i in (-2, 0, 2)],
            atol=0.001,
        )

    def test_swap_repair_preserves_targets(self):
        c = crop(3, 0)
        mem = {}
        jobs = memory_skills.swap(c, mem)
        todo = deque(jobs[-1:])
        original = jobs[2].dst.copy()
        red = replace(jobs[2].obj, xy=mem["stage"] + [0.012, 0])
        blue = replace(jobs[1].obj, xy=jobs[1].dst + [0.014, 0])
        seen = {"red": (red, 0.22), "blue": (blue, mem["t_poses"]["red"][1] + 0.22)}
        with patch.object(memory_skills, "detect_ts", return_value=seen):
            memory_skills.refresh_sources(c, todo, mem)
        self.assertEqual(len(todo), 2)
        np.testing.assert_allclose(todo[0].dst, jobs[1].dst)
        self.assertAlmostEqual(todo[0].turn, -0.22)
        np.testing.assert_allclose(todo[-1].obj.xy, red.xy)
        np.testing.assert_allclose(todo[-1].dst, original)
        for i in (0, 1):
            steps, n = replay(crop(3, i), "swap t-shaped")
            self.assertEqual(steps.count("release"), 3)
            self.assertLessEqual(n, 400)

    def test_repair_and_return_budget(self):
        for row in (0, 1):
            c = crop(3, row)
            mem = {}
            jobs = memory_skills.swap(c, mem)
            yaw = mem["t_poses"]["red"][1] + 0.22
            blue = replace(jobs[1].obj, xy=jobs[1].dst + [0.014, 0], jaw=yaw + pi / 2)
            seen = {"blue": (blue, yaw), "red": (jobs[2].obj, jobs[2].obj.jaw - pi / 2)}
            with patch.object(
                memory_skills,
                "detect_ts",
                side_effect=[memory_skills.detect_ts(c), seen, seen],
            ):
                steps, n = replay(c, "swap t-shaped")
            self.assertEqual(steps.count("release"), 4)
            self.assertLessEqual(n, 400)

    def test_bottles_recheck_after_drop(self):
        for row in (8, 9):
            c = crop(3, row)
            jobs = long_horizon.collect(c)
            drops = [j for j in jobs if j.mode == "bin"]
            self.assertEqual(len(drops), 4)
            self.assertTrue(all(j.dst[0] < -0.44 for j in drops))
            self.assertTrue(any(j.obj.h < 0.1 for j in drops))
            for j in drops:
                if j.obj.h < 0.1:
                    self.assertAlmostEqual(np.sin(j.obj.jaw + j.turn), 0.0)
            remaining = long_horizon.collect(crop(3, row, 3))
            self.assertEqual(
                sum(j.mode == "bin" for j in remaining), 2 if row == 8 else 3
            )
            steps, n = replay(c, "bottles dustbin")
            self.assertEqual(steps.count("clear view"), 2)
            self.assertLessEqual(n, 700)


if __name__ == "__main__":
    unittest.main()
