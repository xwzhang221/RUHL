"""Offline RGB, turn safety and eight-step action tests for board and dynamic tasks."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from XPolicyLab.policy.RUHL import board
from XPolicyLab.policy.RUHL import dynamic_mem as memory
from XPolicyLab.policy.RUHL.arm import TIP, chain
from XPolicyLab.policy.RUHL.eyes import Camera, sides
from XPolicyLab.policy.RUHL.motion import interpolate
from XPolicyLab.policy.RUHL.policy import Agent
from XPolicyLab.policy.RUHL.test_engine import observation, track


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.obs = observation(np.zeros(3))
        self.obs["instruction"] = "Play tic-tac-toe as the first player."
        self.c = Camera(self.obs)
        self.cells = np.array(
            [[x, y] for y in (0.06, 0, -0.06) for x in (-0.06, 0, 0.06)]
        )
        self.c.rgb[:] = (26, 26, 28)
        for t in (-0.03, 0.03):
            for a, b in (((t, -0.09), (t, 0.09)), ((-0.09, t), (0.09, t))):
                cv2.line(self.c.rgb, self.pixel(a), self.pixel(b), (220, 205, 40), 2)
        self.empty = board.cell_patches(self.c, self.cells)
        self.home = board.opponent(self.c, self.cells)

    def pixel(self, xy, height=0.008):
        return tuple(np.rint(self.c.project([*xy, self.c.z + height])).astype(int))

    def cross(self, cell, color=(56, 51, 17)):
        for y in (-0.013, 0.013):
            delta = np.array([0.014, y])
            a = self.pixel(self.cells[cell] - delta, 0.018)
            b = self.pixel(self.cells[cell] + delta, 0.018)
            cv2.line(self.c.rgb, a, b, color, 2)

    def test_bright_and_shaded_crosses(self):
        self.cross(0, (222, 209, 93))
        self.cross(2)
        self.cross(5)
        seen = board.occupied(self.c, self.cells, self.empty)
        np.testing.assert_array_equal(np.flatnonzero(seen), [0, 2, 5])

    def test_dark_olive_cross_in_each_cell(self):
        background = self.c.rgb.copy()
        for cell in range(9):
            with self.subTest(cell=cell):
                self.c.rgb[:] = background
                self.cross(cell, (28, 25, 6))
                seen = board.occupied(self.c, self.cells, self.empty)
                np.testing.assert_array_equal(np.flatnonzero(seen), [cell])

    def test_static_gold_and_lighting_change(self):
        self.cross(0, (210, 200, 100))
        empty = board.cell_patches(self.c, self.cells)
        self.c.rgb[:] += 19
        self.c.rgb[220:254, 312:328] = 8
        self.assertFalse(board.occupied(self.c, self.cells, empty).any())

    def wait(self, start):
        agent = SimpleNamespace(camera=self.c, frames=start)
        state = np.zeros(9, int)
        state[4] = 1
        return board.wait_for_opponent(agent, self.cells, self.home, self.empty, state)

    def test_already_home_accepts_after_three_still_chunks(self):
        background = self.c.rgb.copy()
        for cell, color in [(0, (222, 209, 93)), (8, (28, 25, 6))]:
            with self.subTest(cell=cell):
                self.c.rgb[:] = background
                self.cross(cell, color)
                waiting = self.wait(120)
                for _ in range(3):
                    self.assertIsNone(next(waiting))
                with self.assertRaises(StopIteration) as done:
                    next(waiting)
                self.assertEqual(done.exception.value, cell)

    def test_changed_candidate_restarts_three_still_chunks(self):
        waiting = self.wait(120)
        background = self.c.rgb.copy()
        self.cross(0)
        for _ in range(3):
            self.assertIsNone(next(waiting))
        self.c.rgb[:] = background
        self.cross(8)
        for _ in range(3):
            self.assertIsNone(next(waiting))
        with self.assertRaises(StopIteration) as done:
            next(waiting)
        self.assertEqual(done.exception.value, 8)

    def test_timeout_before_three_still_chunks(self):
        self.cross(8)
        waiting = self.wait(992)
        for _ in range(3):
            self.assertIsNone(next(waiting))
        with self.assertRaises(StopIteration) as done:
            next(waiting)
        self.assertIsNone(done.exception.value)

    def test_no_new_cell_or_multiple_new_cells_never_grants_turn(self):
        self.cross(4)
        waiting = self.wait(120)
        for _ in range(5):
            self.assertIsNone(next(waiting))
        self.cross(0)
        self.cross(8)
        for _ in range(5):
            self.assertIsNone(next(waiting))

    def test_settle_restarts_after_motion_or_ambiguous_cell(self):
        waiting = self.wait(120)
        self.cross(5)
        still = self.c.rgb.copy()
        for moving in [True] * 30 + [False, True, False]:
            self.c.rgb[:] = still
            if moving:
                self.c.rgb[:100, 275:365] = 210
            self.assertIsNone(next(waiting))
        self.cross(0)
        self.assertIsNone(next(waiting))
        self.c.rgb[:] = still
        self.assertIsNone(next(waiting))
        # Small motion can be near home while failing the inter-frame check.
        self.c.rgb[:20, 310:335] = 160
        self.assertIsNone(next(waiting))
        self.c.rgb[:] = still
        self.assertIsNone(next(waiting))
        self.assertIsNone(next(waiting))
        self.assertIsNone(next(waiting))
        with self.assertRaises(StopIteration) as done:
            next(waiting)
        self.assertEqual(done.exception.value, 5)

    def test_five_moves_with_slow_opponent(self):
        rings = [
            SimpleNamespace(xy=np.array([x, -0.16]), h=0.013)
            for x in (0, -0.085, 0.085, -0.17, 0.17)
        ]
        agent = Agent()

        def advance(waiting=False):
            chunk = agent.act(self.obs)
            self.assertLessEqual(agent.frames, 1100)
            if waiting:
                for action in chunk:
                    for key, value in agent.home.items():
                        np.testing.assert_allclose(action[key], value)
            # Simulate a ring keeping the grasp slightly open at the lift.
            state = self.obs["state"]
            state.update(chunk[-1])
            for side in sides:
                key = side + "_ee_joint_state"
                state[key] = np.maximum(state[key], 0.25)
            track(self.obs, np.zeros(3))

        with patch.object(board, "board_scene", return_value=(self.cells, rings)):
            advance()
            state = agent.mem["board"]
            for turn in range(1, 5):
                while np.count_nonzero(state == 1) < turn or agent.last is not None:
                    advance()
                self.assertEqual(state[4], 1)
                self.assertEqual(np.count_nonzero(state == 2), turn - 1)
                for cell in np.flatnonzero(state == 1):
                    center = self.pixel(self.cells[cell], 0.018)
                    cv2.circle(self.c.rgb, center, 6, (190, 175, 65), 2)
                reply = 5 if turn == 1 else np.flatnonzero(state == 0)[-1]
                self.cross(reply)
                self.c.rgb[:100, 275:365] = 210
                for _ in range(16):
                    advance(waiting=True)
                self.c.rgb[:100, 275:365] = (26, 26, 28)
                for _ in range(3):
                    advance(waiting=True)
                advance()
                self.assertEqual(state[reply], 2)
            while not agent.done:
                advance()

        self.assertEqual(np.count_nonzero(state == 1), 5)
        self.assertEqual(np.count_nonzero(state == 2), 4)
        self.assertEqual(agent.misses, 0)
        for side in sides:
            self.assertEqual(agent.hold[side + "_ee_joint_state"][0], 1.0)
        self.assertTrue(
            any(
                not np.allclose(agent.joints(s), agent.home[s + "_arm_joint_state"])
                for s in sides
            )
        )


class SortingTests(unittest.TestCase):
    def setUp(self):
        self.obs = observation(np.zeros(3))
        self.c = Camera(self.obs)
        self.wood = (129, 79, 53)
        self.c.rgb[:] = self.wood
        self.obs["instruction"] = (
            "Observe the object placement order, remember it, then place "
            "the corresponding objects into the basket in the same order."
        )
        self.order = [3, 0, 2, 4, 1]
        for i, color in enumerate(
            [
                (22, 33, 177),
                (15, 184, 31),
                (216, 218, 223),
                (45, 43, 45),
                (183, 13, 126),
            ]
        ):
            for x, y in [(207 + 44 * i, 150), (221 + 53 * self.order[i], 261)]:
                cv2.rectangle(self.c.rgb, (x, y), (x + 20, y + 24), color, -1)
        self.dst, self.far, self.near = memory.demo_scene(self.c)

    def erase(self, i, color=None):
        cv2.drawContours(self.c.rgb, [self.far[i].contour], -1, color or self.wood, -1)

    def test_no_basket_visible_and_permuted_colors(self):
        self.assertLess(self.dst[0], 0)
        self.assertEqual(len(set(self.near)), 5)
        for a, b in zip(self.far, self.near):
            np.testing.assert_array_equal(a.color, b.color)
        # Identical median colors but different aspect ratios.
        self.c.rgb[:] = self.wood
        for x, y, w, h in [
            (204, 146, 33, 13),
            (286, 146, 20, 21),
            (258, 260, 24, 24),
            (331, 260, 15, 36),
        ]:
            cv2.rectangle(self.c.rgb, (x, y), (x + w, y + h), (40, 100, 210), -1)
        _, far, near = memory.demo_scene(self.c)
        self.assertEqual(len(far), 2)
        for a, b in zip(far, near):
            self.assertEqual(a.l / a.w > 1.6, b.l / b.w > 1.6)

    def test_chronology_after_arm_occlusions_and_partial_visibility(self):
        watcher = memory.SequenceWatcher(self.c, self.far)
        self.c.rgb[:84, 260:380] = 230
        t = 0
        for i in self.order:
            # A white arm covering the full original footprint is not a removal.
            self.erase(i, (226, 226, 226))
            for _ in range(2):
                t += 8
                self.assertFalse(watcher.update(self.c, t))
                self.assertNotIn(i, watcher.order)
            self.erase(i)
            x, y, w, h = cv2.boundingRect(self.far[i].contour)
            self.c.rgb[y : y + h, x : x + w // 2] = 230
            for _ in range(2):
                t += 8
                self.assertFalse(watcher.update(self.c, t))
        self.assertEqual(watcher.order, self.order)
        self.c.rgb[:84, 260:380] = self.wood
        self.assertEqual(
            [watcher.update(self.c, t + k) for k in [8, 16, 24]], [False, False, True]
        )

    def test_delayed_wood_exposure_keeps_pickup_chronology(self):
        watcher = memory.SequenceWatcher(self.c, self.far)
        first, second = [i for i, a in enumerate(self.far) if min(a.color) < 150][:2]
        self.erase(first, (245, 245, 245))
        watcher.update(self.c, 8)
        self.erase(second)
        watcher.update(self.c, 16)
        watcher.update(self.c, 24)
        self.assertEqual(watcher.order, [second])
        self.erase(first)
        watcher.update(self.c, 32)
        watcher.update(self.c, 40)
        self.assertEqual(watcher.order, [first, second])

    def test_stillness_fallback_resets_on_upper_right_motion(self):
        watcher = memory.SequenceWatcher(self.c, self.far[:3])
        for i in (2, 1):
            self.erase(i)
            watcher.update(self.c, 8)
            watcher.update(self.c, 16)
        self.assertEqual(watcher.order, [2, 1])
        for t in range(32, 240, 8):
            if t % 40 == 0:
                self.c.rgb[95:135, 432:489] = t
            self.assertFalse(watcher.update(self.c, t))
        self.assertTrue(any(watcher.update(self.c, t) for t in range(240, 336, 8)))

    def test_deadline_with_dropped_observations_and_no_home_match(self):
        agent = Agent()
        for t in range(0, 584, 8):
            self.c.rgb[60:120, 420:500] = (t % 16) * 30
            for cmd in agent.act(self.obs):
                for k, q in agent.home.items():
                    np.testing.assert_allclose(cmd[k], q, atol=1e-6)
        agent.act(self.obs)
        self.assertEqual(agent.current, "clear view")
        self.assertEqual(len(agent.mem["sequence"]), 5)

    def test_five_releases_in_order_then_open_home(self):
        agent = Agent()
        releases = []
        original = memory.basket_drop

        def observe_drop(agent, obj, dst, remaining):
            result = yield from original(agent, obj, dst, remaining)
            if result:
                releases.append(tuple(obj.color))
            return result

        with patch.object(memory, "basket_drop", observe_drop):
            for t in range(0, 1600, 8):
                if t == 8:
                    self.c.rgb[:84, 260:380] = 230
                if 16 <= t < 216 and (t - 16) % 40 == 0:
                    self.erase(self.order[(t - 16) // 40])
                if t == 216:
                    self.c.rgb[:84, 260:380] = self.wood
                chunk = agent.act(self.obs)
                if t < 216:
                    for cmd in chunk:
                        for key, q in agent.home.items():
                            np.testing.assert_allclose(cmd[key], q, atol=1e-6)
                self.obs["state"].update(chunk[-1])
                for side in sides:
                    key = side + "_ee_joint_state"
                    self.obs["state"][key] = np.maximum(0.21, chunk[-1][key])
                track(self.obs, np.zeros(3))
                if agent.done:
                    break
        self.assertTrue(agent.done)
        self.assertEqual(agent.mem["sequence"], self.order)
        self.assertEqual(releases, [tuple(self.far[i].color) for i in self.order])
        for key, q in agent.home.items():
            np.testing.assert_allclose(agent.hold[key], q, atol=1e-6)

    def test_touching_pair_splits_by_pickup_time(self):
        t = np.int32([[[220, 148]], [[259, 148]], [[259, 168]], [[220, 168]]])
        times = np.zeros(self.c.rgb.shape[:2], np.int16)
        times[148:169, 220:240] = 12
        times[148:169, 240:260] = 5
        _, pieces = memory._split(t, times)
        self.assertEqual([cv2.boundingRect(b)[0] for b in pieces], [240, 220])

    def test_empty_pinch_rescans_then_retries_once(self):
        a = Agent()
        a.obs = self.obs
        a._camera = self.c
        a.home = {k: v for k, v in self.obs["state"].items() if "pose" not in k}
        a.hold = a.home.copy()
        a.mem["sequence"] = []
        item = min(self.near, key=lambda b: b.xy[0])
        moved = replace(item, xy=item.xy + [0.012, 0])
        a.aperture = lambda side: 0.0
        with patch.object(memory, "table_items", return_value=[moved]) as rescan:
            steps = []
            for st in memory.basket_drop(a, item, np.array([-0.28, -0.10]), self.near):
                if st:
                    steps.append(st)
                    list(interpolate(a.hold, st))
            rescan.assert_called_once()
        self.assertEqual([s.label for s in steps].count("miss"), 2)
        self.assertNotIn("release", [s.label for s in steps])
        pinches = [s for s in steps if s.label == "pinch"]
        np.testing.assert_allclose(tip(self.c, pinches[1])[:2], moved.xy, atol=0.0005)


def tip(c, step):
    side = next(iter(step.goals))
    p, r = chain(step.goals[side][0], c.robot[side])[-1]
    return p + TIP * r[:, 0] - [0, 0, c.z]


def draw_belt(c, objects):
    y, x = np.ogrid[:480, :640]
    gray = 70 + np.rint(44 * np.exp(-(((x - 140) / 82) ** 2))) + 12 * (y % 34 < 3)
    c.rgb[:] = gray[:, :, None]
    for label, x in objects:
        if label == "apple":
            cv2.circle(c.rgb, (x, 214), 14, (150, 218, 55), -1)
            cv2.circle(c.rgb, (x, 210), 4, (102, 158, 30), -1)
        elif label == "plate":
            cv2.ellipse(c.rgb, (x, 229), (29, 24), 0, 0, 360, (232, 227, 223), -1)
        elif label == "phone":
            cv2.rectangle(c.rgb, (x - 11, 203), (x + 11, 249), (24, 23, 38), -1)
            cv2.rectangle(c.rgb, (x - 7, 211), (x + 7, 225), (103, 134, 114), -1)
        elif label == "toy":
            cv2.circle(c.rgb, (x, 198), 15, (48, 207, 116), -1)
            cv2.rectangle(c.rgb, (x - 7, 202), (x + 7, 243), (48, 207, 116), -1)


class DynamicBeltTests(unittest.TestCase):
    labels = ("apple", "phone", "plate", "toy")

    def setUp(self):
        self.obs = observation(np.zeros(3))
        self.c = Camera(self.obs)
        draw_belt(self.c, [])
        self.empty = self.c.rgb.copy()

    def test_stripes_and_both_polarities(self):
        self.assertFalse(memory.belt_items(self.c, 0.072))
        draw_belt(self.c, list(zip(self.labels, [350, 148, 440, 239])))
        for bg in (None, self.empty):
            items = memory.belt_items(self.c, 0.072, bg)
            self.assertEqual(len(items), 4)
            centers = sorted(cv2.minAreaRect(a.contour)[0][0] for a in items)
            np.testing.assert_allclose(centers, [148, 239, 350, 440], atol=4)

    def test_reference_does_not_drift_to_merged_silhouette(self):
        tr = memory.BeltTrack()
        for i in range(9):
            draw_belt(self.c, [("phone" if i < 4 else "plate", 480 - 20 * i)])
            a = memory.belt_items(self.c, 0.072, self.empty)[0]
            tr.add(8 * i, a, memory.appearance(self.c, a))
        self.assertLess(memory.similarity_cost(tr.prototype(), tr.samples[0][2]), 0.45)
        self.assertGreater(
            memory.similarity_cost(tr.prototype(), tr.samples[-1][2]), 1.5
        )

    def test_fit_irregular_frames_and_ignore_reacquired_first(self):
        tracker = memory.Conveyor()
        draw_belt(self.c, [("apple", 320)])
        item = memory.belt_items(self.c, 0.072, self.empty)[0]
        for t in [0, 8, 24, 32, 88, 96, 104]:
            x = 0.28 - 0.003 * t
            a = replace(item, xy=np.array([x, -0.05]))
            self.assertIsNone(tracker.observe(self.c, [a], t))
            if t < 24:
                self.assertIsNone(tracker.first)
        np.testing.assert_allclose(tracker.velocity, [-0.003, 0], atol=1e-8)
        self.assertEqual(len(tracker.tracks), 1)
        self.assertIsNot(tracker.reference, tracker.tracks[0])

    def test_new_arrivals_match_only_the_remembered_object(self):
        for target in self.labels:
            with self.subTest(target=target):
                tracker = memory.Conveyor()
                for i in range(6):
                    draw_belt(self.c, [(target, 390 - 17 * i)])
                    self.assertIsNone(tracker.sense(self.c, 0.072, 8 * i))
                for i in range(6, 13):
                    self.c.rgb[:] = self.empty
                    self.assertIsNone(tracker.sense(self.c, 0.072, 8 * i))
                stream = [x for x in self.labels if x != target]
                for i in range(8):
                    draw_belt(
                        self.c,
                        [(x, 295 + 80 * j - 16 * i) for j, x in enumerate(stream)],
                    )
                    self.assertIsNone(tracker.sense(self.c, 0.072, 104 + 8 * i))
                stream.append(target)
                for i in range(8, 11):
                    draw_belt(
                        self.c,
                        [(x, 295 + 80 * j - 16 * i) for j, x in enumerate(stream)],
                    )
                    result = tracker.sense(self.c, 0.072, 104 + 8 * i)
                a, v = result
                self.assertAlmostEqual(cv2.minAreaRect(a.contour)[0][0], 375, delta=4)
                self.assertLess(v[0], -0.0025)

    def test_joint_interpolation_matches_predicted_contact_and_closure(self):
        a = Agent()
        a._camera = self.c
        a.hold = {k: v for k, v in self.obs["state"].items() if "pose" not in k}
        draw_belt(self.c, [("phone", 320)])
        item = memory.belt_items(self.c, 0.072, self.empty)[0]
        for sign, side in [(-1, "right"), (1, "left")]:
            v = np.array([sign * 0.0045, 0.0])
            item.xy = np.array([-sign * 0.33, -0.06])
            chosen, path = memory.intercept_plan(a, item, v, 0.072)
            self.assertEqual(chosen, side)
            elapsed = 0
            for st in path[:3]:
                elapsed += len(list(interpolate(a.hold, st)))
                np.testing.assert_allclose(
                    tip(self.c, st)[:2], item.xy + elapsed * v, atol=0.0005
                )
            self.assertGreater(tip(self.c, path[3])[2] - tip(self.c, path[2])[2], 0.15)

    def test_belt_plane_from_horizontal_rail(self):
        # Simulate a horizontal line at y=.32, z=.095 with two different
        # camera origins. Projection along X leaves the row unchanged.
        def view(origin, slope):
            rgb = np.zeros((480, 640, 3), np.uint8)
            row = round(150 + (origin - 0.32 + slope * 0.095) * 100)
            rgb[row - 7 : row] = (35, 82, 210)
            return SimpleNamespace(
                rgb=rgb,
                xy=lambda uv, z: np.array(
                    [0, origin + slope * z - (uv[1] - 150) / 100]
                ),
            )

        head = view(0.33, -1.0)
        head.wrists = {"left": view(0.24, -2.0), "right": view(0.3, -2.0)}
        self.assertAlmostEqual(memory.belt_height(head), 0.095, delta=0.011)
        head.rgb[:] = 0
        self.assertEqual(memory.belt_height(head), 0.072)

    def test_distractor_in_gripper_while_target_keeps_moving(self):
        draw_belt(self.c, [("apple", 390)])
        item = memory.belt_items(self.c, 0.072, self.empty)[0]
        a = Agent()
        a._camera = self.c
        a.hold = {k: v for k, v in self.obs["state"].items() if "pose" not in k}
        a.aperture = lambda side: 0.45
        tracker = memory.Conveyor()
        a.mem["conveyor"] = tracker
        tracker.first = memory.appearance(self.c, item)
        tracker.deck = self.empty
        draw_belt(self.c, [("apple", 310)])
        downstream = memory.belt_items(self.c, 0.072, self.empty)[0]
        v = (downstream.xy - item.xy) / 48
        prog = memory.intercept(a, item, v, 0.072)
        for _ in range(4):
            next(prog)
        self.assertIsNone(next(prog))
        a.frames = 48
        self.assertEqual(next(prog).label, "miss")
        self.assertFalse(a.holding)

    def test_wide_rim_and_empty_lift_continues_tracking(self):
        draw_belt(self.c, [("plate", 320)])
        item = memory.belt_items(self.c, 0.072, self.empty)[0]
        a = Agent()
        a.obs = self.obs
        a._camera = self.c
        a.hold = {k: v for k, v in self.obs["state"].items() if "pose" not in k}
        a.aperture = lambda side: 0.0
        v = np.array([-0.004, 0])
        with patch.object(
            memory.Conveyor, "sense", side_effect=[(item, v), None]
        ) as sense:
            prog = memory.match_and_pick_from_conveyor(a, self.c)
            steps = [next(prog) for _ in range(4)]
            position = tip(self.c, steps[1])
            self.assertLess(position[1], item.xy[1] - 0.03)
            self.assertIsNone(next(prog))
            self.assertEqual(next(prog).label, "miss")
            self.assertFalse(a.holding)
            while sense.call_count < 2:
                self.assertIsNone(next(prog))


if __name__ == "__main__":
    unittest.main()
