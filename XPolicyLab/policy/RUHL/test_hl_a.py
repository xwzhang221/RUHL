"""RGB-only contrast replays. Geometry is approximate, not a physics score."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from . import planar, pouring, vessels
from .arm import chain, unwrap
from .eyes import View, sides
from .motion import interpolate, reset
from .policy import Agent
from .skills import plan
from .vision import proposals


class Replay(View):
    """Approximate head projection for the 320x240 contact-sheet tiles."""

    def __init__(self, row=None, column=0, *, r5=False):
        self.z = 0.0
        self.org = np.array([0, -0.46, 0.56])
        self.R = np.array([[1, 0, 0], [0, -0.8, 0.6], [0, -0.6, -0.8]])
        self.P = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1]]) @ self.R.T
        self.inv = np.linalg.inv(self.P)
        self.robot = {
            s: (np.array([x, -0.45, 0]), np.pi / 2) for s, x in zip(sides, (-0.3, 0.3))
        }
        self.mask = np.zeros((480, 640), np.uint8)
        if row is None:
            y, x = np.indices(self.mask.shape)
            pattern = 12 * np.sin(x / 9 + y / 7) + 9 * np.cos(y / 5)
            self.rgb = np.uint8([63, 118, 132] + pattern[:, :, None])
            return
        name = "r5_contrast_a.jpg" if r5 else "r4_contrast.jpg"
        path = Path(__file__).resolve().parents[3] / "diag" / name
        sheet = cv2.imread(str(path))
        x, y = 320 * column, 240 * row
        self.rgb = cv2.resize(sheet[y : y + 240, x : x + 320, ::-1], (640, 480))
        for edge in (0, 640):
            arm = [
                (0, 240),
                (80, 240),
                (110, 260),
                (148, 238),
                (175, 300),
                (131, 319),
                (125, 480),
                (0, 480),
            ]
            cv2.fillPoly(
                self.mask, [np.int32([(abs(edge - x), y) for x, y in arm])], 255
            )
        self.mask[405:] = 255

    def robot_mask_head(self):
        return self.mask

    def pixels(self, xy, z):
        return np.rint(self.project(np.c_[xy, np.full(len(xy), z)])).astype(np.int32)

    def tee(self, center, angle, pad=False):
        shape = (
            np.array(
                [
                    [-35, -9],
                    [17, -9],
                    [17, -28],
                    [35, -28],
                    [35, 28],
                    [17, 28],
                    [17, 9],
                    [-35, 9],
                ]
            )
            * 0.001
        )
        co, si = np.cos(angle), np.sin(angle)
        xy = center + shape @ [[co, si], [-si, co]]
        cv2.fillPoly(
            self.rgb,
            [self.pixels(xy, 0 if pad else 0.01)],
            (148, 145, 144) if pad else (248, 96, 120),
        )


def agent(c):
    a = Agent()
    a._camera = c
    a.home = {}
    for s, sign in zip(sides, [1, -1]):
        a.home[s + "_arm_joint_state"] = np.array(
            [sign * 0.13, 1.53, 1.36, -0.5, 0.0, 0.0]
        )
        a.home[s + "_ee_joint_state"] = np.ones(1)
    a.hold = a.home.copy()
    a.aperture = lambda s: 0.25
    return a


def execute(a, program, images=()):
    images = iter(images)
    steps = []
    for step in program:
        if step is None:
            a.frames += 8 - a.frames % 8
            a._camera = next(images, a.camera)
        else:
            steps.append(step)
            a.frames += sum(1 for _ in interpolate(a.hold, step))
    a.frames += sum(1 for _ in interpolate(a.hold, reset(a)))
    return steps


class TestPour(unittest.TestCase):
    def test_r5_bottle_axis_and_enclosure(self):
        # In ep2 the dark gray shoulder can pair with the label below.
        # Check the top of the inferred axis against the visible cap.
        for i, cap in enumerate([(123, 109), (197, 65), (100, 62)]):
            with self.subTest(row=i):
                c = Replay(i, r5=True)
                (job,) = plan(c, proposals(c), "pour liquid")
                np.testing.assert_allclose(
                    c.project([*job.obj.xy, job.obj.h]) / 2, cap, atol=3
                )
                a = agent(c)
                openings = iter([0.0, 0.25])
                a.aperture = lambda side, openings=openings: next(openings)
                path = execute(a, pouring.pour(a, job))
                self.assertEqual(sum(s.label == "miss" for s in path), 1)
                self.assertEqual(path[-1].label, "withdraw")
                self.assertLess(a.frames, 400)
                side = next(iter(path[0].goals))
                self.assertEqual(side, "left" if i == 2 else "right")
                for step in path:
                    if step.label not in ("enclose", "pinch"):
                        continue
                    q, g = step.goals[side]
                    self.assertEqual(g, int(step.label == "enclose"))
                    p, r = chain(q, c.robot[side])[-1]
                    center = p + 0.121 * r[:, 0]
                    np.testing.assert_allclose(center[:2], job.obj.xy, atol=0.0004)
                    self.assertTrue(0.060 < center[2] < 0.075)

    def test_r5_vase_centers_and_roll(self):
        # Broad white, narrow black, then white with an offset belly.
        for i, uv in enumerate([(132, 102), (222, 77), (100, 82)], 3):
            with self.subTest(row=i):
                c = Replay(i, r5=True)
                (job,) = plan(c, proposals(c), "pour balls")
                np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, uv, atol=3)
                a = agent(c)
                path = execute(a, pouring.pour(a, job))
                self.assertLess(a.frames, 600)
                side = next(iter(path[0].goals))
                rolls = []
                for step in path:
                    q, _ = step.goals[side]
                    p, r = chain(q, c.robot[side])[-1]
                    if step.label == "pinch":
                        start = r
                    if step.label != "pour":
                        continue
                    up = (r @ start.T)[:, 2]
                    lip = p + 0.121 * r[:, 0] + 0.55 * job.obj.h * up
                    rolls.append(up[2])
                    if up[2] < 0:
                        self.assertTrue(0.025 < lip[2] - job.z < 0.032)
                        self.assertLess(np.linalg.norm(lip[:2] - job.dst), 0.008)
                self.assertTrue(np.all(np.diff(rolls) < 0))
                self.assertLess(rolls[-1], -0.5)
                np.testing.assert_allclose(lip[:2], job.dst, atol=0.0004)
                self.assertEqual(path[-1].label, "withdraw")

    def test_actual_pour_paths(self):
        # R4 ep7/0/1, then marble/white/black. Check both the source and
        # receiver so a valid roll at the wrong object cannot pass.
        cases = [
            (83, 104, 168, 103),
            (129, 127, 152, 93),
            (192, 86, 144, 91),
            (167, 120, 80, 72),
            (220, 130, 132, 102),
            (90, 116, 222, 77),
        ]
        for row, (x, y, u, v) in enumerate(cases):
            with self.subTest(row=row):
                c = Replay(row)
                liquid = row < 3
                (job,) = plan(
                    c, proposals(c), "pour liquid" if liquid else "pour balls"
                )
                np.testing.assert_allclose(
                    c.project([*job.obj.xy, 0.45 * job.obj.h]) / 2, [x, y], atol=4
                )
                np.testing.assert_allclose(
                    c.project([*job.dst, job.z]) / 2, [u, v], atol=4
                )
                a = agent(c)
                path = execute(a, pouring.pour(a, job))
                self.assertLess(a.frames, 400 if liquid else 600)
                self.assertEqual(path[-1].label, "withdraw")
                side = next(iter(path[0].goals))

                def pose(step, side=side, c=c):
                    return chain(step.goals[side][0], c.robot[side])[-1]

                wrist, start = pose(path[4])
                pickup = wrist + 0.121 * start[:, 0]
                neck = job.obj.h - pickup[2]
                ranges = []
                for step in path:
                    if step.label != "pour":
                        continue
                    p, r = pose(step)
                    up = (r @ start.T)[:, 2]
                    lip = p + 0.121 * r[:, 0] + neck * up
                    d = up[:2] / np.linalg.norm(up[:2])
                    offset = job.dst - lip[:2]
                    ranges.append(offset @ d)
                    self.assertGreater(lip[2] - job.z, 0.027)
                    np.testing.assert_allclose(offset, ranges[-1] * d, atol=0.0004)
                    if not liquid and abs(up[2]) < 0.18:
                        np.testing.assert_allclose(
                            lip[:2] + 0.029 * up[2] * d, job.dst, atol=0.001
                        )
                        self.assertGreaterEqual(step.minimum, 5)
                if liquid:
                    self.assertTrue((np.diff(ranges) >= -0.0004).all())
                    self.assertAlmostEqual(ranges[-1], 0.025, delta=0.001)
                else:
                    self.assertAlmostEqual(ranges[-1], 0, delta=0.001)
                    self.assertAlmostEqual(lip[2] - job.z, 0.031, delta=0.001)

    def test_feedback_only_for_new_spills(self):
        for i in range(3):
            c, after = Replay(i), Replay(i, 2)
            (job,) = plan(c, proposals(c), "pour liquid")
            before = pouring._cyan(c.rgb)
            trim = pouring._spill_trim(after, before, job)
            self.assertIsNone(pouring._spill_trim(after, pouring._cyan(after.rgb), job))
            if i == 0:
                self.assertIsNone(trim)
                continue
            self.assertLess(trim @ (job.dst - job.obj.xy), 0)
            self.assertLessEqual(np.linalg.norm(trim), 0.0141)
            lips = []
            for scene in (c, after):
                a = agent(c)
                steps = execute(a, pouring.pour(a, job), [c, scene])
                last = [s for s in steps if s.label == "pour"][-1]
                side = next(iter(last.goals))
                p, r = chain(last.goals[side][0], c.robot[side])[-1]
                lips.append((p + 0.121 * r[:, 0])[:2])
                self.assertLess(a.frames, 400)
            np.testing.assert_allclose(lips[1] - lips[0], trim, atol=0.0005)

    def test_vase_without_proposal(self):
        for i, uv in enumerate([(80, 72), (132, 102), (222, 77)], 3):
            c = Replay(i)
            xy = vessels.vase_opening(c, None, [], np.array([-0.15, -0.12]))
            np.testing.assert_allclose(c.project([*xy, 0.145]) / 2, uv, atol=4)

    def test_changed_table(self):
        # Preserve the two vessel neighborhoods and replace the remaining
        # wood with a patterned surface of very different chromaticity.
        for i, boxes, expected in [
            (1, [(114, 103, 149, 151), (142, 84, 172, 111)], (152, 93)),
            (5, [(76, 102, 105, 129), (202, 66, 236, 108)], (222, 77)),
        ]:
            c, source = Replay(), Replay(i)
            for x, y, u, v in boxes:
                rect = np.s_[2 * y : 2 * v, 2 * x : 2 * u]
                c.rgb[rect] = source.rgb[rect]
            (job,) = plan(c, proposals(c), "pour balls" if i == 5 else "pour liquid")
            np.testing.assert_allclose(
                c.project([*job.dst, job.z]) / 2, expected, atol=5
            )
            np.testing.assert_allclose(
                c.project([*job.obj.xy, 0.45 * job.obj.h]) / 2,
                (90, 116) if i == 5 else (129, 127),
                atol=5,
            )


class TestCloth(unittest.TestCase):
    def test_r5_fold_uses_latest_hem(self):
        for i in (6, 7, 8):
            with self.subTest(row=i):
                c = Replay(i, r5=True)
                images = [Replay(i, j, r5=True) for j in (1, 2)]
                _, _, old, top = planar.garment(c)
                axis = top[1] - top[0]
                axis /= np.linalg.norm(axis)
                points = planar._cloth_points(images[-1])
                hem, shoulders = planar._folded_torso(points, axis, top.mean(0))
                if i != 6:
                    self.assertGreater(np.max(np.linalg.norm(hem - old, axis=1)), 0.05)
                for point in hem:
                    self.assertLess(
                        np.min(np.linalg.norm(points - point, axis=1)), 0.004
                    )
                a = agent(c)
                steps = execute(a, planar.fold(a), images)
                self.assertLessEqual(a.frames, 500)
                final = {s.label: s for s in steps if tuple(s.goals) == sides}
                for label, xy, z, g in [
                    ("pinch", hem, 0.0005, 0),
                    ("raise", hem, 0.046, 0),
                    ("tuck", shoulders, 0.013, 0),
                    ("release", shoulders, 0.013, 0.36),
                    ("withdraw", shoulders, 0.104, 1),
                ]:
                    for side, target in zip(sides, xy):
                        q, grip = final[label].goals[side]
                        self.assertEqual(grip, g)
                        p, r = chain(q, c.robot[side])[-1]
                        if grip:
                            self.assertGreater(z - 0.044 * grip * abs(r[2, 1]), 0.003)
                        np.testing.assert_allclose(
                            p + 0.145 * r[:, 0], [*target, z], atol=0.0004
                        )
                        self.assertAlmostEqual(
                            (xy[1] - xy[0]) @ r[:2, 1], 0, delta=0.001
                        )

    def test_skewed_hem_and_shoulder_line(self):
        x, y = np.mgrid[-0.10:0.101:0.001, -0.25:0.07:0.001]
        inside = (y >= -0.22 + 0.08 * x) & (y <= 0.04 - 0.10 * x)
        points = np.column_stack((x[inside], y[inside]))
        hem, top = planar._folded_torso(points, np.array([1, 0]), np.zeros(2))
        np.testing.assert_allclose(hem[:, 0], [-0.085, 0.085], atol=0.004)
        np.testing.assert_allclose(hem[:, 1], -0.205 + 0.08 * hem[:, 0], atol=0.003)
        np.testing.assert_allclose(top[:, 1], 0.04 - 0.10 * top[:, 0], atol=0.003)

    def test_contrast_landmarks(self):
        for i in (15, 16, 17):
            c = Replay(i)
            cuffs, targets, hem, shoulders = planar.garment(c)
            self.assertGreater(targets[0, 0], targets[1, 0])
            np.testing.assert_allclose(hem[1] - hem[0], shoulders[1] - shoulders[0])
            u, v = c.pixels(np.vstack([cuffs, hem]), 0.004).T
            self.assertTrue(np.all(c.rgb[v, u, 0] > 190))
            self.assertTrue(np.all(c.rgb[v, u, 2] > 80))
            a = agent(c)
            steps = execute(a, planar.fold(a), [Replay(i, 1), Replay(i, 2)])
            pinches = [tuple(s.goals) for s in steps if s.label == "pinch"]
            self.assertEqual(pinches[:2], [("left",), ("right",)])
            self.assertEqual(pinches[-1], sides)
            if i == 15:
                self.assertEqual(len(pinches), 3)
            if i == 16:
                self.assertIn(("left",), pinches[2:-1])
            self.assertTrue(all(g == 1 for q, g in steps[-1].goals.values()))
            self.assertLessEqual(a.frames, 500)

    def test_cloth_on_texture(self):
        for color in [
            (242, 240, 237),
            (214, 194, 154),
            (19, 25, 30),
            (40, 45, 195),
            (235, 77, 64),
        ]:
            c = Replay()
            corners = np.array(
                [
                    [-0.08, 0.05],
                    [0.08, 0.05],
                    [0.25, -0.11],
                    [0.22, -0.16],
                    [0.095, -0.05],
                    [0.10, -0.22],
                    [-0.10, -0.22],
                    [-0.095, -0.05],
                    [-0.22, -0.16],
                    [-0.25, -0.11],
                ]
            )
            cv2.fillPoly(c.rgb, [c.pixels(corners, 0.004)], color)
            cuffs, _, hem, _ = planar.garment(c)
            np.testing.assert_allclose(
                cuffs, [[-0.225, -0.13], [0.225, -0.13]], atol=0.022
            )
            np.testing.assert_allclose(hem[:, 1], -0.206, atol=0.01)


class TestPush(unittest.TestCase):
    def test_r4_contact_and_damped_travel(self):
        c = Replay()
        c.tee(np.array([0.0, -0.08]), 0)
        obj = planar.t_object(c)
        center, yaw, _ = obj
        axis = planar.direction(yaw)
        normal = planar.direction(yaw + np.pi / 2)
        for dist, travel in [(0.20, 0.083), (0.065, 0.025), (0.02, 0.013)]:
            start, end, _ = planar.push_segment(obj, (center + dist * normal, yaw))
            self.assertAlmostEqual((start - center) @ axis, 0.009, delta=0.0001)
            np.testing.assert_allclose(end - start, travel * normal, atol=1e-9)
        for sign in (-1, 1):
            start, end, _ = planar.push_segment(obj, (center + 0.02 * axis, yaw + sign))
            self.assertLess((start - center) @ axis, -0.018)
            np.testing.assert_allclose(end - start, -sign * 0.025 * normal, atol=1e-9)

    def test_stop_on_stall_or_reversal(self):
        for dx in (0.13, 0.16):
            images = []
            for gap in (0.13, dx):
                c = Replay()
                c.tee(np.array([0.0, -0.08]), 0, True)
                c.tee(np.array([-gap, -0.08]), 0)
                images.append(c)
            a = agent(images[0])
            path = execute(a, planar.push(a), images[1:])
            self.assertEqual(sum(s.label == "clear view" for s in path), 1)
            for key in a.home:
                np.testing.assert_allclose(a.hold[key], a.home[key])
        for i in (9, 10):
            a = agent(Replay(i, r5=True))
            path = execute(a, planar.push(a))
            self.assertEqual(sum(s.label == "clear view" for s in path), 1)

    def test_directed_pose(self):
        for angle in np.deg2rad([0, 34, 112, 191, 270, 346]):
            c = Replay()
            for pad in (False, True):
                pos = np.array([0.14 if pad else -0.14, -0.06])
                c.tee(pos, angle, pad)
                p, yaw, _ = planar.t_object(c, pad)
                np.testing.assert_allclose(p, pos, atol=0.004)
                self.assertLess(abs(unwrap(yaw, angle) - angle), np.deg2rad(5))

    def test_tracking_near_fingers(self):
        c = Replay(10, 3)
        prior = c.xy([150, 250], 0.01)
        p, yaw, _ = planar.t_object(c, prior=prior)
        np.testing.assert_allclose(c.project([*p, 0.01]) / 2, [72, 128], atol=4)
        self.assertLess(abs(np.degrees(yaw) - 58), 10)

    def test_colored_light(self):
        for light in ([0.54, 0.65, 1], [1, 0.62, 0.9], [0.69, 1, 1]):
            c = Replay()
            c.mask[:80] = 255
            c.rgb[:80] = 244
            c.tee(np.array([0.14, -0.06]), 1.9, True)
            c.tee(np.array([-0.14, -0.06]), 5.9)
            c.rgb = np.uint8(c.rgb * light)
            for pad, x in [(True, 0.14), (False, -0.14)]:
                p, _, _ = planar.t_object(c, pad)
                np.testing.assert_allclose(p, [x, -0.06], atol=0.004)

    def test_late_rotation_and_translation(self):
        c = Replay(9, 3)
        obj = planar.t_object(c)
        goal = planar.t_object(Replay(9), True)
        start, end, _ = planar.push_segment(obj, goal)
        r = start - obj[0]
        d = end - start
        self.assertGreater((r[0] * d[1] - r[1] * d[0]) * (goal[1] - obj[1]), 0)
        p, yaw, _ = obj
        self.assertIsNone(
            planar.push_segment(obj, (p + [0.006, 0], yaw + np.deg2rad(4)))
        )
        start, end, _ = planar.push_segment(obj, (p + [0.009, 0], yaw))
        self.assertGreater(end[0], start[0])
        self.assertAlmostEqual(end[1], start[1])

    def test_closed_loop_occlusion(self):
        images = []
        for dx, deg in [(0.13, 30), (0.025, 16), (0.012, 0), (0, 0)]:
            c = Replay()
            c.tee(np.array([0.0, -0.08]), 0, True)
            c.tee(np.array([-dx, -0.08]), np.deg2rad(deg))
            images.append(c)
        a = agent(images[0])
        path = execute(a, planar.push(a), images[1:])
        self.assertEqual(sum(step.label == "clear view" for step in path), 3)
        for step in path:
            if step.label == "push":
                side = next(iter(step.goals))
                q, g = step.goals[side]
                p, r = chain(q, c.robot[side])[-1]
                self.assertAlmostEqual((p + 0.145 * r[:, 0])[2], 0.004, delta=0.0004)
                self.assertEqual(g, 0)
        self.assertLess(a.frames, 600)

    def test_budget_reserves_home(self):
        a = agent(Replay(9))
        a.frames = 520
        path = execute(a, planar.push(a))
        self.assertLessEqual(a.frames, 600)
        self.assertLessEqual(sum(step.label == "clear view" for step in path), 1)


if __name__ == "__main__":
    unittest.main()
