"""Offline geometry and contract checks. Run with python -m unittest XPolicyLab.policy.RUHL.test_engine."""

import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import arm
from .eyes import Camera, sides
from .language import ordered
from .model import Model
from .motion import down
from .vision import VERTS, blocks, proposals, wrist_servo_refine


def observation(shift):
    def camera(p, r):
        t = np.eye(4)
        t[:3, :3] = r * [1, -1, -1]
        t[:3, 3] = p + shift
        return {
            "intrinsic_matrix": np.array([[440, 0, 320], [0, 440, 240], [0, 0, 1.0]]),
            "extrinsic_matrix": t,
            "color": np.full((480, 640, 3), (112, 73, 34), np.uint8),
        }

    vision = {
        "cam_head": camera(
            np.array([0, -0.6, 1.565]),
            np.array([[1, 0, 0], [0, -0.8, 0.6], [0, -0.6, -0.8]]),
        )
    }
    state = {}
    for s, sign in zip(sides, [1, -1]):
        state[s + "_arm_joint_state"] = np.array(
            [sign * 0.37, 1.58, 1.21, -1.2, 0.0, 0.0]
        )
        state[s + "_ee_joint_state"] = np.array([1.0])
        vision["cam_" + s + "_wrist"] = camera(np.zeros(3), np.eye(3))
    o = {
        "state": state,
        "vision": vision,
        "instruction": "Stack the three blocks with different textures.",
    }
    track(o, shift)
    c = Camera(o)
    for x, y, col in [
        (-0.17, -0.04, (32, 22, 12)),
        (0.01, -0.08, (240, 233, 128)),
        (0.195, -0.03, (133, 12, 92)),
    ]:
        uv = c.project([x, y, 0.765] + VERTS * 0.025)
        cv2.fillConvexPoly(c.rgb, cv2.convexHull(np.int32(np.round(uv))), col)
    return o


def track(o, shift):
    for s, sign in zip(sides, [1, -1]):
        state = o["state"]
        p = np.array([-0.30 * sign, -0.45, 0.765])
        r = Rotation.from_euler("z", np.pi / 2).as_matrix()
        for i, (offset, q) in enumerate(
            zip(arm.ORIGINS, state[s + "_arm_joint_state"])
        ):
            p += r @ offset
            if i in (2, 5):
                r = r @ Rotation.from_euler("x", np.pi).as_matrix()
            r = r @ Rotation.from_euler("zyyyzx"[i], q).as_matrix()
        quat = Rotation.from_matrix(r).as_quat()
        state[s + "_ee_pose"] = np.r_[p, quat[3], quat[:3]]
        T = o["vision"]["cam_" + s + "_wrist"]["extrinsic_matrix"]
        T[:3, 3] = p + r @ [0.08484, 0, 0.05094] + shift
        T[:3, :3] = np.stack([r[:, 1], r[:, 2], -r[:, 0]], axis=1)


class TestEngine(unittest.TestCase):
    def test_ik(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            q = rng.uniform(
                [-0.8, 0.7, 0.2, -1.66, -0.85, -3.0], [0.8, 2.7, 2.58, 0.15, 0.85, 3.0]
            )
            p, R = arm.fk(q)
            actual = arm.solve_ik((np.zeros(3), 0), p + arm.TIP * R[:, 0], R, q + 0.02)
            self.assertIsNotNone(actual)
            end, frame = arm.fk(actual)
            np.testing.assert_allclose(end, p, atol=0.0004)
            np.testing.assert_allclose(frame, R, atol=0.003)
            self.assertLess(abs(q[5] - actual[5]), 0.1)
        self.assertIsNone(arm.solve_ik((np.zeros(3), 0), [3, 0, 0], arm.R_side(0.1)))

    def test_rig_and_cube(self):
        shift = np.array([4.0, 8.0, 0.1])
        c = Camera(observation(shift))
        np.testing.assert_allclose(c.shift, shift)
        np.testing.assert_allclose(c.robot["left"][0], [-0.30, -0.45, 0.765])
        self.assertTrue(np.any(c.robot_mask_head()))
        w = c.wrists["left"]
        p = w.org + 0.235 * w.R[:, 2]
        np.testing.assert_allclose(c.unproject_plane(c.project(p), p[2] - c.z), p)
        np.testing.assert_allclose(c.triangulate(c.project(p), w, w.project(p)), p)
        group = sorted(blocks(c, proposals(c)), key=lambda a: a.xy[0])
        np.testing.assert_allclose(
            [a.xy for a in group],
            [[-0.17, -0.04], [0.01, -0.08], [0.195, -0.03]],
            atol=0.002,
        )
        np.testing.assert_allclose([a.w for a in group], 0.025, atol=0.002)

    def test_wrist(self):
        o = observation(np.zeros(3))
        center = np.array([-0.22, -0.08])
        q = down(Camera(o), "left", center, 0.11, 0.03, np.zeros(6))
        o["state"]["left_arm_joint_state"] = q
        track(o, np.zeros(3))
        c = Camera(o)
        w = c.wrists["left"]
        pos = center + [0.008, -0.006]
        for rim, width in ((False, 0.025), (True, 0.116)):
            w.rgb[:] = (130, 66, 48)
            if rim:
                angle = np.arange(48) * np.pi / 24
                xy = pos + np.stack([np.cos(angle), np.sin(angle)], 1) * width / 2
                uv = w.project(np.c_[xy, np.full(len(angle), 0.79)])
            else:
                uv = w.project([*pos, c.z] + VERTS * width)
            cv2.fillConvexPoly(w.rgb, cv2.convexHull(np.int32(uv)), (233, 233, 233))
            xy, _, _ = wrist_servo_refine(c, "left", center, 0.025, width, 0.03, rim)
            np.testing.assert_allclose(xy, pos, atol=0.002)

    def test_order(self):
        things = [{"color": x} for x in ((20, 40, 200), (212, 30, 38), (230, 203, 24))]
        seq = ordered(
            "from bottom to top in the order of red, yellow, and blue", things
        )
        self.assertEqual(seq, [things[1], things[2], things[0]])

    def test_batch(self):
        with (
            patch.dict(os.environ, {"RECORD_DIR": ".", "PILOT": ""}),
            patch("builtins.print"),
        ):
            model = Model()
            shifts = [np.array([i * 4.0, i * 2.0, 0.1]) for i in range(10)]
            batch = [observation(s) for s in shifts]
            for k in range(70):
                ids = list(range(10))[:: 1 if k % 2 == 0 else -1]
                model.update_obs_batch([batch[i] for i in ids])
                chunks = model.get_action_batch(ids)
                self.assertEqual(len(chunks), len(ids))
                for i, chunk in zip(ids, chunks):
                    agent = model.agents[i]
                    self.assertEqual(len(chunk), 8)
                    for cmd in chunk:
                        self.assertEqual(set(cmd), set(agent.home))
                        for name, v in cmd.items():
                            self.assertEqual(v.dtype, np.float32)
                            self.assertEqual(v.shape, (1,) if "_ee_" in name else (6,))
                            self.assertTrue(np.isfinite(v).all())
                    batch[i]["state"].update(chunk[-1])
                    for side in sides:
                        key = side + "_ee_joint_state"
                        if i:
                            batch[i]["state"][key] = np.maximum(0.25, chunk[-1][key])
                    track(batch[i], shifts[i])
                if all(agent.done for agent in model.agents.values()):
                    break
            self.assertEqual(model.agents[0].misses, 4)
            self.assertEqual(model.agents[1].misses, 0)
            for agent in model.agents.values():
                self.assertTrue(agent.done)
                for key, value in agent.home.items():
                    np.testing.assert_allclose(agent.hold[key], value, atol=1e-6)


class TestRoundTwo(unittest.TestCase):
    def test_lip_in_world_coordinates(self):
        from .pouring import lip_pose

        dst = np.array([0.05, -0.03])
        for sign in (-1, 1):
            yaw, pitch, angle = 0.75, 0.16, sign * np.deg2rad(132)
            up = (arm.R_side(yaw, pitch, angle) @ arm.R_side(yaw, pitch).T)[:, 2]
            xy, z = lip_pose(dst, 0.083, 0.0765, 0.0935, yaw, pitch, angle)
            mouth = np.r_[xy, z] + 0.0935 * up
            np.testing.assert_allclose(
                mouth[:2] + 0.006 * up[:2] / np.linalg.norm(up[:2]), dst
            )
            self.assertAlmostEqual(mouth[2] - 0.083, 0.028)
            xy, z = lip_pose(dst, 0.145, 0.0414, 0.0506, yaw, pitch, angle, False)
            np.testing.assert_allclose(
                np.r_[xy, z] + 0.0506 * up, np.r_[dst, 0.188], atol=1e-6
            )

    def test_digit_grasp_and_rotation(self):
        from .digits import recognize, stroke_offset
        from .motion import drop_offset, grasp_threshold
        from .skills import Job

        mask = np.zeros((80, 80), np.uint8)
        cv2.ellipse(mask, (40, 40), (14, 21), 0, 0, 360, 1, 7)
        self.assertEqual(recognize(mask)[0], 0)
        self.assertFalse(mask[40, 40])
        offset = stroke_offset(mask, [40, 40])
        x, y = np.rint(offset * [1000, -1000] + 40).astype(int)
        self.assertTrue(mask[y, x])
        job = Job(None, np.array([0.09, 0]), turn=np.pi / 2)
        np.testing.assert_allclose(
            drop_offset(job, offset), [-offset[1], offset[0]], atol=1e-10
        )
        for mode in ("digit", "roof", "pack"):
            self.assertEqual(grasp_threshold(mode), 0.012)

    def test_table_spare_and_stack(self):
        from .skills import plan
        from .stacking import repair

        c = Camera(observation(np.zeros(3)))
        jobs = plan(c, proposals(c), "stack the three blocks")
        self.assertEqual(len(jobs), 2)
        c.rgb[:] = (112, 73, 34)
        dst = jobs[0].dst
        spare = dst + [0.08, -0.03]

        def cube(xy, z, a):
            uv = c.project([*xy, c.z + z] + VERTS * 0.025)
            cv2.fillConvexPoly(
                c.rgb, cv2.convexHull(np.int32(np.round(uv))), tuple(a.color)
            )

        cube(dst, 0, jobs[0].target)
        cube(dst, 0.025, jobs[0].obj)
        self.assertIsNone(repair(c, jobs, jobs))
        cube(spare, 0, jobs[1].obj)
        extra = repair(c, jobs, jobs)
        self.assertIsNotNone(extra)
        np.testing.assert_array_equal(extra.dst, dst)
        np.testing.assert_allclose(extra.obj.xy, spare, atol=0.003)
        self.assertAlmostEqual(extra.z, 0.05, delta=0.003)

    def test_moved_rim(self):
        from .stacking import top_center
        from .vision import Item

        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = (112, 73, 34)
        dst = np.array([0.015, -0.09])
        moved = dst + [0.026, -0.016]
        rim = Item(dst, 0.124, 0.124, 0.052, 0, np.ones(3) * 220, 1, None, 1)
        angles = np.arange(96) * np.pi / 48
        xy = moved + np.stack([np.cos(angles), np.sin(angles)], 1) * 0.062
        uv = c.project(np.c_[xy, np.full(96, c.z + 0.068)])
        cv2.fillConvexPoly(c.rgb, np.int32(np.rint(uv)), (220, 220, 220))
        actual = top_center(c, dst, 0.068, rim, True)
        self.assertIsNotNone(actual)
        np.testing.assert_allclose(actual, moved, atol=0.004)

    def test_carton_exclusion(self):
        from .packing import outside_box
        from .vision import Item

        c = Camera(observation(np.zeros(3)))
        box = np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])
        for x, expected in ((0.01, False), (0.16, False), (0.32, True)):
            # The second rectangle overlaps the expanded footprint despite
            # its center being outside the box.
            xy = np.array([x, 0.0])
            pts = c.project(
                [x, 0, c.z + 0.012]
                + np.array(
                    [[u, v, 0] for u in (-0.052, 0.052) for v in (-0.015, 0.015)]
                )
            )
            obj = Item(xy, 0.03, 0.104, 0.02, 0, None, 1, np.int32(pts[:, None]), 1)
            self.assertEqual(outside_box(c, obj, box), expected)

    def test_tower_finish(self):
        from .skills import finish_tower
        from .tower import deck_height

        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = (114, 68, 42)
        for x, z, w, h, rgb in (
            (-0.30, 0.007, 0.092, 0.041, (202, 162, 95)),
            (0.30, 0.020, 0.056, 0.040, (105, 169, 52)),
            (0, 0.119, 0.192, 0.056, (234, 220, 181)),
        ):
            pts = c.project(
                [
                    [x + i * w / 2, 0.005 + j * h / 2, c.z + z]
                    for i in (-1, 1)
                    for j in (-1, 1)
                ]
            )
            cv2.fillConvexPoly(c.rgb, cv2.convexHull(np.int32(np.rint(pts))), rgb)
        origin = np.array([0.0, 0.005])
        measured = deck_height(c, origin, 0.110)
        self.assertGreater(measured, 0.110)
        jobs = finish_tower(c, [], origin, measured)
        self.assertEqual([j.mode for j in jobs], ["roof", "cap"])
        self.assertAlmostEqual(jobs[1].z, measured + jobs[0].obj.h)
        self.assertLess(jobs[0].obj.xy[0], 0.0)
        self.assertGreater(jobs[1].obj.xy[0], 0.0)


class TestRoundThree(unittest.TestCase):
    def test_all_digits(self):
        from .digits import recognize

        for angle in (0, 30, -40):
            for digit in range(10):
                img = np.zeros((96, 96), np.uint8)
                cv2.putText(
                    img, str(digit), (24, 71), cv2.FONT_HERSHEY_SIMPLEX, 2, 1, 6
                )
                sample = cv2.warpAffine(
                    img,
                    cv2.getRotationMatrix2D((48, 48), angle, 1),
                    (96, 96),
                    flags=cv2.INTER_NEAREST,
                )
                result, yaw = recognize(sample)
                self.assertEqual(result, digit)
                self.assertLessEqual(abs(np.rad2deg(yaw) - angle), 10.01)

    def test_directed_t(self):
        from .memory_skills import t_pose

        x, y = np.meshgrid(
            np.linspace(-0.035, 0.035, 71), np.linspace(-0.026, 0.026, 53)
        )
        m = (x > 0.018) | (abs(y) < 0.008)
        points = np.stack([x[m], y[m]], 1)
        for angle in [0, np.pi, 0.72, 3.94]:
            rotated = points @ arm.rot(2, angle)[:2, :2].T
            center, yaw, _ = t_pose(rotated + [0.12, -0.09])
            self.assertLess(abs(arm.unwrap(yaw, angle) - angle), 0.06)
            np.testing.assert_allclose(center, [0.12, -0.09], atol=0.002)

    def test_color_memory(self):
        from .memory_skills import cover

        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = (112, 73, 34)
        for x, color in zip(
            (-0.15, 0, 0.15), [(20, 242, 32), (41, 31, 250), (252, 40, 30)]
        ):
            uv = c.project([x, -0.075, c.z] + VERTS * 0.025)
            cv2.fillConvexPoly(c.rgb, cv2.convexHull(np.int32(uv)), color)
            uv = c.project([x, -0.18, c.z + 0.036])
            cv2.ellipse(
                c.rgb, tuple(np.int32(uv)), (16, 21), 0, 0, 360, (240, 228, 51), -1
            )
        mem = {}
        jobs = cover(c, mem)
        self.assertEqual(len(jobs), 6)
        self.assertTrue(np.all(np.diff([j.dst[0] for j in jobs[:3]]) > 0))
        for color, j in zip(("red", "green", "blue"), jobs[3:]):
            np.testing.assert_allclose(j.obj.xy, mem["blocks"][color])

    def test_rack_and_mallet_paths(self):
        from .precision_skills import mallet_path, tube_path

        c = Camera(observation(np.zeros(3)))
        side = "left"
        hole = np.array([-0.04, 0.015])
        tube = (np.array([-0.21, -0.09]), np.pi / 2, 0.072)
        path = tube_path(c, side, np.zeros(6), tube, hole)
        self.assertIsNotNone(path)
        for step in path[4:]:
            p, r = arm.chain(step.goals[side][0], c.robot[side])[-1]
            np.testing.assert_allclose((p + 0.145 * r[:, 0])[:2], hole, atol=0.001)
            self.assertGreater(abs(r[2, 2]), 0.999)
        keys = np.stack([np.linspace(-0.17, 0.06, 8), np.zeros(8)], 1)
        grasp = np.array([-0.17, -0.13])
        ball = grasp + [0.049, 0]
        path = mallet_path(c, side, np.zeros(6), keys, grasp, ball, 0.0)
        self.assertIsNotNone(path)
        self.assertEqual(sum(s.label == "strike" for s in path), 8)
        grip_R = arm.chain(path[1].goals[side][0], c.robot[side])[-1][1]
        local = grip_R.T @ np.r_[ball - grasp, 0.003]
        heights = []
        for step in path:
            if step.label in ("strike", "rebound"):
                p, r = arm.chain(step.goals[side][0], c.robot[side])[-1]
                head = p + r @ ([0.145, 0, 0] + local)
                heights.append(head[2])
        self.assertTrue(np.all(np.subtract(heights[1::2], heights[::2]) > 0.025))

    def test_doll_row(self):
        from .generalization import order_dolls

        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = (112, 73, 34)
        for x, w in zip((-0.24, -0.12, 0, 0.12, 0.24), (42, 32, 52, 37, 47)):
            uv = tuple(np.int32(c.project([x, 0.01, c.z + 0.036])))
            cv2.ellipse(
                c.rgb, uv, (w // 2, int(0.65 * w)), 0, 0, 360, (240, 228, 51), -1
            )
        jobs = order_dolls(c, [])
        row = sorted(jobs, key=lambda j: j.dst[0])
        self.assertEqual(len(row), 5)
        self.assertTrue(np.all(np.diff([j.obj.w for j in row]) > 0))
        self.assertTrue(np.all(np.diff([j.dst[0] for j in row]) > 0.12))
        self.assertAlmostEqual(np.ptp([j.dst[1] for j in row]), 0.0)

    def test_bin_relay(self):
        from .long_horizon import collect

        c = Camera(observation(np.zeros(3)))
        c.rgb[:] = (112, 73, 34)
        c.rgb[115:234, :85] = 0
        for x in (-0.18, 0.22):
            u, v = np.int32(c.project([x, -0.07, c.z + 0.027]))
            cv2.rectangle(
                c.rgb, (u - 34, v - 11), (u + 34, v + 11), (210, 220, 240), -1
            )
        jobs = collect(c)
        self.assertEqual([j.mode for j in jobs], ["bin", "relay", "bin"])
        self.assertEqual([j.side for j in jobs], ["left", "right", "left"])
        np.testing.assert_allclose(jobs[1].dst, jobs[2].obj.xy)
        self.assertLess(jobs[2].dst[0], -0.4)

    def test_packing_release_height(self):
        from .motion import _route
        from .skills import Job

        c = Camera(observation(np.zeros(3)))
        side = "left"
        p = np.array([-0.19, -0.12])
        dst = np.array([-0.08, -0.105])
        q = down(c, side, p, 0.011, 0.0, np.zeros(6))
        job = Job(None, dst, 0.13, "pack", clearance=0.22)
        route = _route(c, side, p, dst, 0.0, 0.011, job, q)
        self.assertIsNotNone(route)
        pos, R = arm.chain(route[3], c.robot[side])[-1]
        np.testing.assert_allclose(
            pos + 0.145 * R[:, 0], np.r_[dst, c.z + 0.13], atol=0.0004
        )


class TestRoundFour(unittest.TestCase):
    def setUp(self):
        self.c = Camera(observation(np.zeros(3)))

    def test_world_pour_sign(self):
        from types import SimpleNamespace

        from .pouring import pour_path, roll_sign, tilt_axis
        from .skills import Job

        for sign in (1, -1):
            delta = np.array([0.16 * sign, -0.03])
            for pitch in (0, 0.16, 0.3):
                self.assertEqual(roll_sign(delta, np.pi / 2, pitch), sign)
                for deg in (25, 90, 132):
                    self.assertGreater(
                        tilt_axis(np.pi / 2, pitch, sign * np.deg2rad(deg))[:2] @ delta,
                        0,
                    )
            src = np.array([-0.11 * sign, 0.06])
            job = Job(SimpleNamespace(xy=src, h=0.17), src + delta, 0.083, "pour")
            side = "left" if sign > 0 else "right"
            path = None
            for pitch in (0, 0.16, 0.30):
                path = pour_path(self.c, job, side, np.zeros(6), sign, 0.0, pitch)
                if path:
                    break
            self.assertIsNotNone(path)

            def frame(step, side=side):
                return arm.chain(step.goals[side][0], self.c.robot[side])[-1]

            _, start = frame(path[4])
            for step in path:
                if step.label == "pour":
                    p, R = frame(step)
                    body = p + 0.121 * R[:, 0]
                    lip = body + 0.0935 * (R @ start.T)[:, 2]
                    self.assertGreater((lip[:2] - body[:2]) @ delta, 0)
                    self.assertLess(np.linalg.norm(lip[:2] - job.dst), 0.0065)

    def test_board_turns(self):
        from types import SimpleNamespace

        from .board import choose_cell, play_board
        from .policy import Agent
        from .skills import Job

        self.assertEqual(choose_cell([1, 1, 0, 2, 2, 0, 0, 0, 0]), 2)
        self.assertEqual(choose_cell([0, 0, 0, 0, 0, 0, 2, 2, 0]), 8)
        agent = Agent()
        agent._camera = self.c
        agent.home = self.c.state
        cells = np.arange(18).reshape(9, 2)
        seen = []

        def transfer(a, j):
            self.assertIsInstance(j, Job)
            seen.append(j.dst[0] // 2)
            yield None
            return True

        def occupied(c, centers):
            state = agent.mem["board"].copy()
            free = np.flatnonzero(state == 0)
            if len(free):
                state[free[-1]] = 2
            return state != 0

        with (
            patch(__package__ + ".board.transfer", transfer),
            patch(
                __package__ + ".board.board_scene",
                return_value=(cells, [SimpleNamespace(xy=np.zeros(2))] * 5),
            ),
            patch(__package__ + ".board.occupied", occupied),
            patch(__package__ + ".board.opponent", return_value=np.zeros((3, 3))),
        ):
            list(play_board(agent))
        self.assertEqual(len(set(seen)), 5)
        self.assertEqual(seen[0], 4)
        self.assertEqual(np.count_nonzero(agent.mem["board"] == 2), 4)

    def test_coin_transfer(self):
        from types import SimpleNamespace

        from .coin import handoff

        coin = SimpleNamespace(xy=np.array([-0.24, -0.095]), jaw=np.pi / 2)
        dst = np.array([0.23, -0.13])
        left, right = handoff(
            self.c, coin, dst, np.pi / 2, {s: np.zeros(6) for s in sides}
        )

        def tip(q, side):
            p, r = arm.chain(q, self.c.robot[side])[-1]
            return p + 0.145 * r[:, 0], r

        self.assertGreater(
            tip(left[2], "left")[0][2] - tip(left[1], "left")[0][2], 0.08
        )
        _, r = tip(right[1], "right")
        local = r.T @ [-0.006, 0, 0.008]
        p, r = tip(right[-2], "right")
        np.testing.assert_allclose(
            p + r @ local, np.r_[dst, self.c.z + 0.113], atol=0.0004
        )

    def test_push_contact(self):
        from .planar import push_segment

        x, y = np.meshgrid(np.linspace(-0.039, 0.039, 61), np.linspace(-0.03, 0.03, 41))
        m = (x > 0.017) | (abs(y) < 0.008)
        obj = (np.zeros(2), 0.0, np.stack([x[m], y[m]], 1))
        self.assertIsNone(push_segment(obj, obj))
        start, end, _ = push_segment(obj, (np.array([0.14, 0]), 0))
        self.assertLess(start[0], -0.039)
        self.assertGreater(end[0], start[0])
        start, end, _ = push_segment(obj, (np.zeros(2), 1.0))
        self.assertGreater(start[0] * (end - start)[1] - start[1] * (end - start)[0], 0)

    def test_pen_tip_down(self):
        from .precision_skills import tube_path

        tube = (np.array([-0.18, -0.06]), 0.83, 0.083)
        dst = np.array([0.06, -0.09])
        route = tube_path(self.c, "left", np.zeros(6), tube, dst, 0.107, 0.005)
        self.assertIsNotNone(route)

        def frame(i):
            return arm.chain(route[i].goals["left"][0], self.c.robot["left"])[-1]

        _, start = frame(1)
        p, r = frame(6)
        top = r @ start.T @ [np.cos(tube[1]), np.sin(tube[1]), 0]
        self.assertGreater(top[2], 0.999)
        self.assertLess((p + 0.145 * r[:, 0] - 0.083 * top)[2], self.c.z + 0.107)

    def test_thread_motion(self):
        from .assembly import thread

        xy = np.array([-0.16, -0.12])

        def plan_turn(yaw):
            q = down(self.c, "left", xy, 0.049, yaw, np.zeros(6), 2 * np.pi)
            return thread(self.c, "left", xy, 0.049, yaw, q)

        self.assertIsNone(plan_turn(1.0))
        strokes = plan_turn(2.0)
        self.assertEqual(sum(s.label == "regrip" for s in strokes), 2)
        angles = []
        for s in strokes:
            if s.label == "thread":
                p, r = arm.chain(s.goals["left"][0], self.c.robot["left"])[-1]
                tip = p + 0.145 * r[:, 0]
                np.testing.assert_allclose(tip[:2], xy, atol=0.0004)
                angles.append(np.arctan2(r[1, 1], r[0, 1]))
        self.assertEqual(len(angles), 27)
        self.assertTrue((np.diff(np.unwrap(angles[:9])) < 0).all())
        self.assertLess(tip[2] - self.c.z, 0.04)

    def test_fold_together(self):
        from types import SimpleNamespace

        from .planar import fold_arc

        agent = SimpleNamespace(camera=self.c, joints=lambda side: np.zeros(6))
        path = list(
            fold_arc(
                agent,
                sides,
                np.array([[-0.08, -0.2], [0.08, -0.2]]),
                np.array([[-0.08, -0.02], [0.08, -0.02]]),
            )
        )
        self.assertEqual(len(path), 9)
        for step in path:
            self.assertEqual(set(step.goals), set(sides))
            self.assertEqual(step.goals["left"][1], step.goals["right"][1])

    def test_peg_groups(self):
        from .assembly import toy_jobs

        c = self.c
        c.rgb[:] = (116, 75, 54)

        def rect(x, y, w, h, rgb):
            uv = c.project(
                [
                    [x + i * w / 2, y + j * h / 2, c.z + 0.01]
                    for i in (-1, 1)
                    for j in (-1, 1)
                ]
            )
            cv2.fillConvexPoly(c.rgb, cv2.convexHull(np.int32(uv)), rgb)

        rect(0, -0.175, 0.219, 0.061, (245, 242, 230))
        for i, col in enumerate(
            [(247, 72, 18), (240, 228, 25), (22, 42, 220), (167, 21, 206)]
        ):
            for j in range(i + 1):
                rect(-0.15 + i * 0.1, 0.071 - j * 0.066, 0.045, 0.039, col)
        jobs = toy_jobs(c)
        self.assertEqual(len(jobs), 10)
        _, counts = np.unique([j.dst for j in jobs], axis=0, return_counts=True)
        self.assertEqual(sorted(counts), [1, 2, 3, 4])

    def test_bore_center(self):
        from types import SimpleNamespace

        from .assembly import bore_center

        image = np.zeros((95, 95, 3), np.uint8)
        cv2.rectangle(image, (30, 22), (72, 66), (30, 35, 228), -1)
        cv2.circle(image, (51, 44), 6, (72, 40, 15), -1)
        part = SimpleNamespace(
            xy=np.array([0.1, -0.1]), h=0.016, color=np.array([30, 35, 228])
        )
        with patch.object(
            self.c,
            "wrist_metric_patch",
            return_value=(image, np.ones((95, 95), np.uint8) * 255),
        ):
            np.testing.assert_allclose(
                bore_center(self.c, "right", part), [0.104, -0.097], atol=0.0005
            )

    def test_dark_vase_mouth(self):
        from .vessels import vase_opening

        c = self.c
        c.rgb[:] = [118, 72, 52]
        target = np.array([-0.076, -0.048])
        u, v = np.int32(c.project([*target, c.z + 0.145]))
        cv2.ellipse(c.rgb, (u, v + 20), (35, 38), 0, 0, 360, (220, 222, 223), -1)
        cv2.ellipse(c.rgb, (u, v), (14, 10), 0, 0, 360, (50, 52, 49), -1)
        actual = vase_opening(c, None, [], target + [0.09, 0.035])
        np.testing.assert_allclose(actual, target, atol=0.003)
