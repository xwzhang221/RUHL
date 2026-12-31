"""RGB-only regression probes. Idealized grasp feedback does not simulate contact."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import assembly, pens, router
from . import desk_sort as desk
from . import dynamic_mem as memory
from . import mugs_sweep as tools
from . import plug_key as precision
from .arm import TIP, chain, unwrap
from .eyes import Camera
from .motion import clear_view, interpolate, reset
from .policy import Agent
from .regions import components
from .test_engine import observation, track

SCOUTS = Path(__file__).resolve().parents[3] / "diag"
PROMPTS = [
    ("Hang all the mugs on the mug rack.", tools.hang_mugs),
    (
        "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.",
        tools.sweep_blocks,
    ),
    ("Plug the charger into the power strip.", precision.plug_in_charger),
    (
        "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.",
        precision.insert_key,
    ),
    (
        "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.",
        desk.organize_table,
    ),
    ("Sort the objects by category into the three baskets.", desk.classify_objects),
    (
        "Wait for the opponent to discard a tile, then declare a kong with the matching tiles.",
        desk.make_kong,
    ),
    (
        "Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.",
        memory.imitate_sorting_sequence,
    ),
    (
        "Remember the first object on the conveyor, then pick the matching object when it appears again.",
        memory.match_and_pick_from_conveyor,
    ),
]


def scene(row=None, file="scout_wave2b", col=0):
    o = observation(np.zeros(3))
    c = Camera(o)
    c.rgb[:] = [129, 79, 53]
    if row is not None:
        image = cv2.imread(str(SCOUTS / (file + ".jpg")))
        rgb = image[row * 240 : (row + 1) * 240, col * 320 : (col + 1) * 320, ::-1]
        c.rgb[:] = cv2.resize(rgb, (640, 480))
        c.rgb[:44] = [130, 79, 53]  # strip the montage caption
        # The JPEG has no intrinsics. Use approximate tabletop corner calibration.
        c.K[:2, :2] *= 1.16
        c.org[:] = [0, -0.68, 1.665]
        c.P = c.K @ c.R.T
        c.inv = np.linalg.inv(c.P)
    a = Agent()
    a.obs = o
    a.home = {k: v for k, v in o["state"].items() if "pose" not in k}
    a.hold = a.home.copy()
    a._camera = c
    return a, c


def run(agent, program, observation_hook=None):
    steps = []
    n = 0
    for st in program:
        if st is None:
            n = (n // 8 + 1) * 8
            agent.obs["state"].update(agent.hold)
            for side in ("left", "right"):
                key = side + "_ee_joint_state"
                agent.obs["state"][key] = np.maximum(0.19, agent.hold[key])
            track(agent.obs, np.zeros(3))
            if observation_hook:
                observation_hook(n)
        else:
            steps.append(st)
            for q, g in st.goals.values():
                np.testing.assert_equal(np.isfinite(q).all(), True)
                assert 0 <= g <= 1
            n += len(list(interpolate(agent.hold, st)))
        agent.frames = n // 8 * 8
        assert n < 1800
    return [s.label for s in steps], n


def marker(c, x, y, color, width=17, height=22):
    mask = np.zeros(c.rgb.shape[:2], np.uint8)
    mask[y : y + height, x : x + width] = 1
    c.rgb[mask > 0] = color
    return next(components(c, mask, 0.018))


class Routing(unittest.TestCase):
    def test_official_prompts(self):
        for index, (prompt, fn) in enumerate(PROMPTS):
            text = prompt.lower()
            with self.subTest(text=text):
                self.assertEqual(router.clear_needed(text), index < 6)
                program = router.dispatch(None, text, None)
                self.assertIs(program.gi_code, fn.__code__)
        for other in (
            "press the xylophone keys",
            "pick from the conveyor according to the image on the board",
            "put toys into the left basket, pens into the middle basket and cars into the right basket",
            "hang the headphones on the stand",
            "sort the nesting dolls by size",
        ):
            self.assertIsNone(router.dispatch(None, other, None))

    def test_wait_chunks_are_identical(self):
        for prompt, _ in PROMPTS[6:]:
            a = Agent()
            o = observation(np.zeros(3))
            o["instruction"] = prompt
            for _ in range(3):
                chunk = a.act(o)
                self.assertEqual(len(chunk), 8)
                for cmd in chunk:
                    for name, q in cmd.items():
                        np.testing.assert_allclose(q, o["state"][name], atol=1e-6)


class Tabletop(unittest.TestCase):
    def test_rack_and_grasp(self):
        for i in [4, 5]:
            a, c = scene(i)
            center, hooks = tools.rack(c)
            self.assertGreaterEqual(len(hooks), 3)
            mugs = tools.mugs(c, center)
            self.assertEqual(len(mugs), 3)
            self.assertTrue(
                any(tools.hook_plan(a, c, mug, h) for mug in mugs for h in hooks)
            )
            labels, n = run(a, tools.hang_mugs(a, c))
            self.assertEqual(labels.count("thread branch"), 3)
            self.assertLess(labels.index("load branch"), labels.index("free rim"))
            self.assertLess(n, 800)

    def test_sweep(self):
        for i in [6, 7]:
            a, c = scene(i)
            pan, brush, blocks = tools.sweep_scene(c)
            self.assertGreater(pan.item.w, brush.item.w)
            self.assertGreaterEqual(len(blocks), 3)
            labels, n = run(a, tools.sweep_blocks(a, c))
            self.assertIn("sweep inward", labels)
            self.assertEqual(labels.count("release tool"), 2)
            positions = []
            for side in ("left", "right"):
                p, r = chain(a.joints(side), c.robot[side])[-1]
                positions.append((p + TIP * r[:, 0])[0])
            self.assertGreater(positions[1] - positions[0], 0.1)
            self.assertLess(n, 1000)

    def test_desktop_and_fence(self):
        for i in (4, 5):
            a, c = scene(i, "scout_wave3")
            jobs, board = desk.desk_scene(c)
            self.assertEqual(len(jobs), 3)
            self.assertGreater(desk.frame_center(c, board)[1], board.xy[1])
            labels, n = run(a, desk.organize_table(a, c))
            self.assertEqual(labels.count("release"), 3)
            self.assertIn("keyboard fence", labels)
            self.assertLess(n, 1000)

    def test_baskets(self):
        for col in range(3):
            a, c = scene(4, "v1_tasks_overview", col)
            bins, items = desk.basket_scene(c)
            self.assertEqual(len(bins), 3)
            self.assertTrue(np.all(np.diff([b.xy[0] for b in bins]) > 0))
            groups = desk.categories(c, bins, items)
            self.assertEqual(len(groups), 3)
            self.assertCountEqual([item for group in groups for item in group], items)
            labels, n = run(a, desk.classify_objects(a, c))
            self.assertIn("release", labels)
            self.assertLess(n, 1100)

    def test_three_visual_groups(self):
        _, c = scene()
        bins = [marker(c, x, 170, (235, 235, 235)) for x in (200, 310, 415)]
        pairs = [
            [marker(c, x, y, col, w, 20) for y in (220, 280)]
            for x, col, w in [
                (205, (210, 40, 18), 8),
                (300, (65, 185, 22), 19),
                (404, (8, 23, 180), 42),
            ]
        ]
        groups = desk.categories(
            c, bins, [item for pair in pairs for item in pair][::-1]
        )
        for found, expected in zip(groups, pairs):
            self.assertCountEqual(found, expected)


class Precision(unittest.TestCase):
    def test_key_and_handover(self):
        for i in (10, 11):
            a, c = scene(i)
            key, slot, axis = precision.key_scene(c)
            self.assertGreater(axis[1], 0.65)
            self.assertLess(key.xy[0] * slot.xy[0], 0)
            labels, n = run(a, precision.insert_key(a, c))
            self.assertTrue(a.holding)
            self.assertIn("handoff", labels)
            self.assertEqual(labels[-1], "turn clockwise")
            side = "left" if slot.xy[0] < 0 else "right"
            p, r = chain(a.joints(side), c.robot[side])[-1]
            np.testing.assert_allclose((p + TIP * r[:, 0])[:2], slot.xy, atol=0.0005)
            self.assertAlmostEqual(
                unwrap(np.arctan2(r[1, 1], r[0, 1]), slot.jaw, np.pi) - slot.jaw,
                -np.pi / 3,
                places=3,
            )
            self.assertLess(n, 300)

    def test_charger(self):
        for i in (8, 9):
            a, c = scene(i)
            plug, strip, _ = precision.charger_scene(c)
            self.assertGreater(strip.l, plug.l * 2)
            labels, n = run(a, precision.plug_in_charger(a, c))
            self.assertLess(labels.index("seat tool"), labels.index("release charger"))
            self.assertFalse(a.holding)
            self.assertLess(n, 400)

    def test_paired_pin_geometry(self):
        center = np.array([0.13, 0.05])
        p, yaw = precision.pin_pair(
            [center + [0, 0.007], center - [0, 0.007], center + [0.08, 0]],
            center,
            np.pi / 2,
        )
        np.testing.assert_allclose(p, center)
        self.assertAlmostEqual(yaw, np.pi / 2)

    def test_missed_key_never_turns(self):
        a, c = scene(10)

        def miss(n):
            for s in ("left", "right"):
                a.obs["state"][s + "_ee_joint_state"] = np.zeros(1)

        labels, _ = run(a, precision.insert_key(a, c), miss)
        self.assertNotIn("turn clockwise", labels)


class R5Contrast(unittest.TestCase):
    """Compare R5 RGB crops and commanded contact poses, without scoring physics."""

    @staticmethod
    def trace(agent, program):
        commands = []

        def record():
            for step in program:
                if step is not None:
                    commands.append(step)
                yield step

        _, frames = run(agent, record())
        return commands, frames

    @staticmethod
    def tip(c, step, side=None, length=TIP):
        side = side or next(iter(step.goals))
        q, _ = step.goals[side]
        p, r = chain(q, c.robot[side])[-1]
        return p + length * r[:, 0] - [0, 0, c.z], r

    def test_parallel_finish_and_upright_figurine(self):
        for row in (0, 1):
            a, c = scene(row, "r5_lh_prec")
            jobs, board = desk.desk_scene(c)
            dst = desk.frame_center(c, board)
            steps, n = self.trace(a, desk.organize_table(a, c))
            self.assertLess(n, 1000)
            labels = [s.label for s in steps]
            self.assertLess(
                labels.index("inspect figurine"), labels.index("keyboard side")
            )
            pinch = [s for s in steps if s.label == "pinch"][-1]
            release = [s for s in steps if s.label == "release"][-1]
            p, r = self.tip(c, release)
            np.testing.assert_allclose(r, self.tip(c, pinch)[1], atol=0.001)
            np.testing.assert_allclose(p[:2], jobs[-1].dst, atol=0.001)
            self.assertLess(p[2] - self.tip(c, pinch)[0][2], 0.009)
            fence = [s for s in steps if s.label == "keyboard fence"]
            for step in fence[-6:-1]:
                left, right = [self.tip(c, step, side)[0] for side in ("left", "right")]
                self.assertAlmostEqual(left[1], right[1], places=4)
                self.assertAlmostEqual((left[0] + right[0]) / 2, dst[0], places=4)

    def test_pen_category_and_low_pinch(self):
        for row in (2, 3):
            a, c = scene(row, "r5_lh_prec")
            bins, items = desk.basket_scene(c)
            groups = desk.categories(c, bins, items)
            tools = [x for x in items if desk.slender(x) and x.l > 0.072]
            self.assertEqual(len(tools), 2)
            self.assertIn(tools, groups)
            dst = bins[groups.index(tools)].xy
            for tool in tools:
                steps, _ = self.trace(a, desk.sort_drop(a, tool, dst, items))
                pinch = next(s for s in steps if s.label == "pinch")
                tip, r = self.tip(c, pinch)
                self.assertAlmostEqual(tip[2], 0.0065, places=4)
                self.assertAlmostEqual(
                    r[:2, 1] @ desk.direction(tool.jaw + np.pi / 2), 0, places=4
                )
                self.assertEqual(next(iter(pinch.goals.values()))[1], 0)

    def test_nine_sorted_before_reset_deadline(self):
        a, c = scene()
        bins, _ = desk.basket_scene(scene(2, "r5_lh_prec")[1])
        items = []
        for i, (width, length, color) in enumerate(
            [
                (32, 38, (246, 238, 222)),
                (18, 20, (45, 48, 32)),
                (6, 67, (221, 225, 235)),
            ]
        ):
            for j in range(3):
                item = marker(c, 180 + i * 120 + 35 * j, 258, color, width, length)
                item.xy = np.array([(i - 1) * 0.215 + (j - 1) * 0.073, -0.125])
                items.append(item)

        def program():
            yield from desk.classify_objects(a, c)
            yield reset(a)

        with patch.object(desk, "basket_scene", return_value=(bins, items)):
            labels, n = run(a, program())
        self.assertEqual(labels.count("release"), 9)
        self.assertLess(n, 1100)

    def test_holder_contact_and_horizontal_retreat(self):
        for row in (7, 8):
            a, c = scene(row, "r5_lh_prec")
            a.aperture = lambda side: 0.5
            steps, n = self.trace(a, pens.fill(a))
            self.assertLess(n, 1100)
            labels = [s.label for s in steps]
            self.assertEqual(labels.count("insert"), 4)

            def contact(step, c=c):
                return self.tip(c, step, length=0.121)

            pick, frame = contact(steps[labels.index("hold cup")])
            self.assertAlmostEqual(frame[2, 0], 0, places=4)
            brace, _ = contact(steps[labels.index("brace holder")])
            land, _ = contact(steps[labels.index("set down")])
            np.testing.assert_allclose(land[:2], brace[:2], atol=0.0002)
            self.assertAlmostEqual(land[2], pick[2], places=4)
            self.assertGreater(brace[2], land[2])
            for step in steps[labels.index("release") : labels.index("clear holder")]:
                p, r = contact(step)
                np.testing.assert_allclose(r, frame, atol=0.001)
                self.assertAlmostEqual(p[2], land[2], places=4)
                self.assertAlmostEqual((p - land) @ frame[:, 1], 0, places=4)
                self.assertEqual(next(iter(step.goals.values()))[1], 1)
            self.assertLess((p - land) @ frame[:, 0], -0.085)

    def test_winning_and_failed_fastener_directions(self):
        for row, pairs in [
            (4, [(193, 78), (199, 114), (258, 234)]),
            (5, [(61, 86), (185, 114), (231, 232)]),
            (6, [(76, 231), (108, 93), (162, 200)]),
        ]:
            a, c = scene(row, "r5_lh_prec")
            jobs = sorted(assembly.fasteners(c), key=lambda j: j.obj.xy[0])
            observed = [
                [
                    c.project([*x.xy, c.z + z])[0] / 2
                    for x, z in [(j.obj, 0.009), (j.target, 0.022)]
                ]
                for j in jobs
            ]
            np.testing.assert_allclose(observed, pairs, atol=4)
            if row == 6:
                steps, _ = self.trace(a, assembly.install(a, jobs[1]))
                labels = [s.label for s in steps]
                self.assertLess(labels.index("seat"), labels.index("thread"))
                contacts = [
                    self.tip(c, steps[labels.index(k)])[0]
                    for k in ("start bore", "touch thread", "seat")
                ]
                self.assertTrue(np.all(np.diff(np.array(contacts)[:, 2]) < 0))
                for p in contacts:
                    np.testing.assert_allclose(p[:2], jobs[1].dst, atol=0.0005)

    def test_rose_violet_and_neutral_pairs(self):
        _, c = scene()
        colors = [(231, 49, 110), (166, 66, 218), (221, 218, 220)]
        # There is only one pair per color family in an episode. Check
        # either side of the extended hue range against red and white.
        for color in colors[:2]:
            c.rgb[:] = (142, 86, 63)
            for x, rgb in zip((220, 320, 420), (color, (218, 27, 20), colors[-1])):
                cv2.circle(c.rgb, (x, 270), 10, rgb, -1)
                cv2.circle(c.rgb, (x, 270), 4, (54, 28, 18), -1)
                cv2.ellipse(c.rgb, (x, 230), (9, 14), 0, 0, 360, rgb, -1)
            jobs = assembly.fasteners(c)
            self.assertEqual(len(jobs), 3)
            for job in jobs:
                np.testing.assert_allclose(job.obj.color, job.target.color)

    def test_visible_prongs_change_the_pickup_plan(self):
        a, c = scene(2, "r5_new_skills")
        plug, strip, _ = precision.charger_scene(c)
        plug.jaw = 0
        rgb = np.full((225, 225, 3), (150, 85, 55), np.uint8)
        cv2.rectangle(rgb, (89, 63), (149, 153), (236, 235, 232), -1)
        c.wrist_metric_patch = lambda *args: (
            rgb,
            np.full(rgb.shape[:2], 255, np.uint8),
        )
        case, axis = precision.charger_pose(c, "left", plug)
        self.assertIsNone(axis)
        np.testing.assert_allclose(case.xy - plug.xy, [7 / 1500, 4 / 1500], atol=0.0005)
        for x in (101, 123):
            cv2.rectangle(rgb, (x - 2, 158), (x + 2, 176), (120, 121, 119), -1)
        case, axis = precision.charger_pose(c, "left", plug)
        np.testing.assert_allclose(axis, [0, -1], atol=0.001)
        labels, n = run(a, precision.insert_tool(a, c, (case, strip, axis), False))
        self.assertIn("handoff", labels)
        self.assertIn("release charger", labels)
        self.assertLess(n, 400)

    def test_off_center_openings_and_shaft(self):
        _, c = scene()
        target = marker(c, 301, 233, (220, 220, 220))
        target.jaw = 0

        def patch_rgb(rgb):
            c.wrist_metric_patch = lambda *args: (
                rgb,
                np.full(rgb.shape[:2], 255, np.uint8),
            )

        rgb = np.full((253, 253, 3), 230, np.uint8)
        for x in (132, 153):
            cv2.rectangle(rgb, (x - 2, 106), (x + 2, 116), (109, 111, 113), -1)
        patch_rgb(rgb)
        found = precision.inspect(c, "left", target, False)
        np.testing.assert_allclose(found.xy - target.xy, [0.011, 0.010], atol=0.0005)
        self.assertAlmostEqual(found.jaw, 0, places=3)
        rgb = np.full((125, 125, 3), (146, 87, 61), np.uint8)
        cv2.rectangle(rgb, (41, 67), (65, 73), (21, 20, 16), -1)
        patch_rgb(rgb)
        found = precision.inspect(c, "left", target, True)
        np.testing.assert_allclose(
            found.xy - target.xy, [-0.006, -0.00533], atol=0.0005
        )
        self.assertAlmostEqual(found.jaw, 0, places=3)
        rgb = np.full((245, 245, 3), (146, 87, 61), np.uint8)
        cv2.line(rgb, (76, 115), (172, 105), (212, 211, 209), 7)
        patch_rgb(rgb)
        target.l = 0.065
        key, axis = precision.shaft_center(c, "left", target, np.array([1.0, 0.0]))
        self.assertAlmostEqual(key.xy[1] - target.xy[1], 0.006, places=3)
        self.assertAlmostEqual(axis[1], 0.104, delta=0.015)

    def test_key_reaches_below_slot_before_turn(self):
        for row in (4, 5):
            a, c = scene(row, "r5_new_skills")
            key, slot, _ = precision.key_scene(c)
            self.assertEqual(slot.h, 0.046)
            steps, n = self.trace(a, precision.insert_key(a, c))
            self.assertLess(n, 300)
            labels = [s.label for s in steps]
            self.assertLess(labels.index("inspect shaft"), labels.index("pinch shaft"))
            p, r = self.tip(c, steps[labels.index("turn clockwise") - 1])
            np.testing.assert_allclose(p[:2], slot.xy, atol=0.0005)
            self.assertLess(p[2] - 0.838 * key.l, slot.h - 0.025)
            self.assertAlmostEqual(r[2, 0], -1, places=4)

    def test_discard_between_observations(self):
        for row in (6, 7):
            a, c = scene(row, "r5_new_skills")
            _, after = scene(row, "r5_new_skills", 1)
            self.assertIsNone(desk.discarded(c))
            self.assertIsNotNone(desk.discarded(after))

            def observe(n, agent=a, post=after):
                if n >= 32:
                    agent._camera = post

            steps, n = run(a, desk.make_kong(a, c), observe)
            self.assertEqual(steps.count("declare kong"), 18)
            self.assertIn("release tile", steps)
            self.assertLess(n, 600)


class RoundNine(unittest.TestCase):
    """RGB detections and commanded geometry only, with idealized contact feedback."""

    tip = staticmethod(R5Contrast.tip)
    trace = staticmethod(R5Contrast.trace)

    @staticmethod
    def contrast(row):
        # Same initial scenes are also in the tracked Round 5 and overview
        # sheets. Exercise them when the local Round 7 replay is absent.
        if (SCOUTS / "r7_lh_contrast.jpg").exists():
            return scene(row, "r7_lh_contrast")
        if row == 4:
            return scene(4, "v1_tasks_overview", 2)
        return scene((0, 1, 3, 2, None, 7, 8)[row], "r5_lh_prec")

    def test_barrel_masks_and_wrist_correction(self):
        _, c = scene()
        colors = [
            (238, 238, 238),
            (97, 33, 170),
            (233, 201, 31),
            (15, 111, 203),
            (40, 36, 41),
        ]
        xs = [190, 252, 312, 372, 425]
        for x, color in zip(xs, colors):
            cv2.rectangle(c.rgb, (x - 4, 219), (x + 4, 277), color, -1)
        found = pens.unique(pens.barrels(c, c.robot_mask_head() == 0), 0.049)
        self.assertEqual(len(found), 5)
        for a, x in zip(sorted(found, key=lambda a: a.xy[0]), xs):
            np.testing.assert_allclose(a.xy, c.xy([x, 248], 0.009), atol=0.005)
            self.assertTrue(desk.slender(a))
        # Horizontal shaft 4 mm above the initial estimate in wrist coordinates.
        rgb = np.full((111, 111, 3), (131, 78, 55), np.uint8)
        rgb[45:58] = 236
        valid = np.full(rgb.shape[:2], 255, np.uint8)
        c.wrist_metric_patch = lambda *args: (rgb, valid)
        tool = (np.zeros(2), 0.0, 0.09)
        corrected = pens.barrel_center(c, "left", tool)
        np.testing.assert_allclose(corrected[0], [0, 0.004], atol=0.0006)
        valid.fill(0)
        self.assertIs(pens.barrel_center(c, "left", tool), tool)

    def test_four_real_shafts_and_shifted_mouth(self):
        for row, centers in [
            (5, [(90, 90), (105, 118), (133, 102), (140, 120)]),
            (6, [(94, 89), (142, 95), (116, 125), (101, 141)]),
        ]:
            _, c = self.contrast(row)
            _, tools = pens.pen_scene(c)
            self.assertEqual(len(tools), 4)
            image_centers = [
                c.project(
                    [*(p - desk.direction(yaw) * length * 0.134 / 0.634), c.z + 0.008]
                )
                / 2
                for p, yaw, length in tools
            ]
            for point in centers:
                self.assertLess(
                    min(np.linalg.norm(uv - point) for uv in image_centers), 4
                )
            # The final views include a much more distant, still visible opening.
            if not (SCOUTS / "r7_lh_contrast.jpg").exists():
                continue
            _, late = scene(row, "r7_lh_contrast", 2)
            rim = pens.rim_center(late)
            np.testing.assert_allclose(
                late.project([*rim, late.z + 0.097]) / 2,
                (189, 85) if row == 5 else (182, 55),
                atol=2,
            )

    def test_brace_observation_changes_the_insertions(self):
        for row in (7, 8):
            a, c = scene(row, "r5_lh_prec")
            _, post = scene(row, "r5_lh_prec")
            post.rgb[:] = (129, 79, 53)
            _, tools = pens.pen_scene(c)
            a.aperture = lambda side: 0.5
            mouth = np.zeros(2)

            def program(a=a, c=c, post=post, mouth=mouth):
                awaiting = False
                for step in pens.fill(a):
                    if step is not None and step.label == "brace holder":
                        mouth[:] = self.tip(c, step, length=0.121)[0][:2] + [
                            0.024,
                            -0.017,
                        ]
                        for radius, color in [
                            (0.039, (242, 145, 43)),
                            (0.031, (148, 72, 23)),
                        ]:
                            uv = c.project(
                                [
                                    [*(mouth + radius * desk.direction(t)), c.z + 0.101]
                                    for t in np.arange(6) * np.pi / 3
                                ]
                            )
                            cv2.fillConvexPoly(post.rgb, np.int32(np.round(uv)), color)
                        awaiting = True
                    yield step
                    if step is None and awaiting:
                        a._camera = post
                        awaiting = False
                yield reset(a)

            commands, n = self.trace(a, program())
            self.assertLess(n, 1100)
            picks = [self.tip(c, st) for st in commands if st.label == "pinch"]
            drops = [self.tip(c, st) for st in commands if st.label == "insert"]
            self.assertEqual(len(picks), 4)
            self.assertEqual(len(drops), 4)
            self.assertEqual(sum(st.label == "turn clear of rim" for st in commands), 4)
            for (p, r), (q, u) in zip(picks, drops):
                src, yaw, length = min(
                    tools, key=lambda t: np.linalg.norm(t[0] - p[:2])
                )
                axis = np.r_[desk.direction(yaw), 0.0]
                self.assertLess(np.linalg.norm(p[:2] - src), 0.026)
                self.assertAlmostEqual(p[2], 0.010, places=4)
                self.assertAlmostEqual(r[:, 1] @ axis, 0, places=4)
                np.testing.assert_allclose(u @ r.T @ axis, [0, 0, 1], atol=0.002)
                self.assertLess(np.linalg.norm(q[:2] - mouth), 0.015)
                self.assertLess(q[2] - length, 0.063)
                self.assertGreater(q[2], 0.106)
            np.testing.assert_allclose(
                np.mean([p[:2] for p, _ in drops], 0), mouth, atol=0.003
            )

    def test_pen_retry_follows_other_three(self):
        a, c = scene(7, "r5_lh_prec")
        feedback = iter([0.53, 0.0])
        a.aperture = lambda side: next(feedback, 0.18)
        steps, n = self.trace(a, pens.fill(a))
        points = [self.tip(c, st)[0] for st in steps if st.label == "pinch"]
        self.assertEqual(len(points), 5)
        self.assertEqual(sum(st.label == "insert" for st in steps), 4)
        self.assertLess(n, 1100)
        self.assertTrue(
            all(np.linalg.norm(p[:2] - points[0][:2]) > 0.04 for p in points[1:4])
        )
        self.assertAlmostEqual(points[-1][2], 0.008, places=4)
        self.assertLess(np.linalg.norm(points[-1] - points[0]), 0.031)

    def test_sorted_montage_including_edge_toys(self):
        # Pixel centers in the three original 320px views, in basket order.
        for row, targets in [
            (
                2,
                [
                    [(54, 131), (142, 139)],
                    [(66, 113), (209, 120)],
                    [(106, 118), (169, 120)],
                ],
            ),
            (
                3,
                [
                    [(58, 121), (94, 121), (261, 130)],
                    [(179, 150), (213, 118)],
                    [(178, 126), (198, 139)],
                ],
            ),
            (
                4,
                [
                    [(72, 125), (139, 132), (157, 121)],
                    [(115, 148), (189, 113), (177, 135)],
                    [(120, 122), (256, 124)],
                ],
            ),
        ]:
            a, c = self.contrast(row)
            bins, items = desk.basket_scene(c)
            groups = desk.categories(c, bins, items)
            self.assertEqual(list(map(len, groups)), list(map(len, targets)))
            for group, expected in zip(groups, targets):
                locations = [
                    np.array(cv2.minAreaRect(obj.contour)[0]) / 2 for obj in group
                ]
                for xy in expected:
                    self.assertLess(min(np.linalg.norm(p - xy) for p in locations), 7)
            labels, n = run(a, desk.classify_objects(a, c))
            self.assertGreaterEqual(labels.count("release"), len(items))
            self.assertLess(n, 1100)

    def test_basket_edge_with_arms_parked(self):
        a, c = self.contrast(3)
        list(interpolate(a.hold, clear_view(a)))
        a.obs["state"].update(a.hold)
        track(a.obs, np.zeros(3))
        bins, items = desk.basket_scene(c)
        groups = desk.categories(c, bins, items)
        self.assertEqual(list(map(len, groups)), [3, 2, 2])
        self.assertTrue(any(x.xy[0] > 0.35 for x in groups[0]))

    def test_sort_skips_miss_then_recovers_hidden_object_once(self):
        a, c = scene()
        bins = [marker(c, x, 174, (225, 225, 225)) for x in (212, 310, 406)]
        toy = marker(c, 240, 258, (56, 191, 30), 23, 29)
        pen = marker(c, 305, 260, (234, 234, 234), 6, 55)
        gadget = marker(c, 373, 258, (25, 27, 33), 26, 20)
        hidden = marker(c, 386, 295, (23, 24, 29), 21, 20)
        first = [toy, pen, gadget]
        self.assertEqual(
            desk.categories(c, bins, first[::-1]), [[toy], [pen], [gadget]]
        )
        self.assertEqual(desk.categories(c, bins, [pen]), [[], [pen], []])
        calls = []

        def drop(agent, item, slot, others):
            calls.append((item.xy.copy(), slot.copy(), item.jaw))
            yield None
            return item is pen or item is gadget

        with (
            patch.object(
                desk, "basket_scene", side_effect=[(bins, first), (bins, [toy, hidden])]
            ),
            patch.object(desk, "sort_drop", drop),
        ):
            run(a, desk.classify_objects(a, c))
        self.assertEqual(len(calls), 5)
        for (xy, dst, _), item, idx in zip(
            calls, first + [toy, hidden], [0, 1, 2, 0, 2]
        ):
            np.testing.assert_allclose(xy, item.xy)
            self.assertLess(np.linalg.norm(dst - bins[idx].xy), 0.045)
        self.assertAlmostEqual(calls[3][2] - calls[0][2], np.pi / 2)

    def test_gray_mouse_and_figurine_stem(self):
        for row, foot, mouse, pad in [
            (0, (65, 135), (237, 113), (266, 105)),
            (1, (81, 119), (255, 133), (258, 94)),
        ]:
            a, c = self.contrast(row)
            jobs, board = desk.desk_scene(c)
            self.assertEqual(len(jobs), 3)
            if row == 0:
                # Remove all purple highlights, leaving the same shell and pad.
                cv2.drawContours(c.rgb, [jobs[1].obj.contour], -1, (62, 62, 62), -1)
                jobs, board = desk.desk_scene(c)
            clock, m, fig = jobs
            self.assertEqual(fig.mode, "figure")
            self.assertGreater(clock.z, 0.15)
            for p, z, target in [
                (m.obj.xy, 0.022, mouse),
                (m.dst, m.z, pad),
                (fig.obj.xy, 0.012, foot),
                (fig.dst, fig.z, (130, 86)),
                (desk.frame_center(c, board), 0, (182, 102)),
            ]:
                np.testing.assert_allclose(c.project([*p, c.z + z]) / 2, target, atol=3)
            steps, n = self.trace(a, desk.organize_table(a, c))
            self.assertLess(n, 960)
            poses = {st.label: self.tip(c, st) for st in steps if len(st.goals) == 1}
            drops = [self.tip(c, st) for st in steps if st.label == "release"]
            np.testing.assert_allclose(drops[1][0][:2], m.dst, atol=0.001)
            self.assertAlmostEqual(drops[1][1][1, 1], 0, places=3)
            np.testing.assert_allclose(poses["pinch"][0][:2], fig.obj.xy, atol=0.001)
            np.testing.assert_allclose(drops[-1][0][:2], fig.dst, atol=0.001)
            np.testing.assert_allclose(drops[-1][1], poses["pinch"][1], atol=0.001)
            self.assertLess(poses["approach stem"][0][1], fig.obj.xy[1] - 0.05)
            self.assertLess(poses["clear stem"][0][1], fig.dst[1] - 0.05)
            self.assertIn("keyboard fence", [st.label for st in steps])


class OpponentAndMemory(unittest.TestCase):
    def test_home_requires_departure_and_stability(self):
        _, c = scene()
        gate = memory.HomeGate(c)
        original = c.rgb.copy()
        for _ in range(4):
            self.assertFalse(gate.update(c))
        c.rgb[:80, 260:384] = 247
        self.assertFalse(gate.update(c))
        c.rgb[:] = original
        self.assertEqual([gate.update(c) for _ in range(3)], [False, False, True])

    def test_triplet(self):
        a = np.full((24, 18, 3), 225, np.uint8)
        b = a.copy()
        a[5:17, 3:7] = [201, 5, 8]
        b[7:12, 3:15] = [10, 90, 30]
        faces = [b] * 4 + [a] * 3 + [b] * 7
        self.assertEqual(desk.matching_triplet(faces, a[::-1, ::-1]), 4)

    def test_kong_wait_and_draw(self):
        for i in (6, 7):
            a, c = scene(i, "scout_wave3")
            self.assertIsNotNone(desk.wall_end(c))
            self.assertEqual(len(desk.tile_row(c)[1]), 14)
            prog = desk.make_kong(a, c)
            home = c.rgb.copy()
            self.assertIsNone(next(prog))
            c.rgb[:85, 260:380] = 0
            c.rgb[197:223, 304:324] = 237
            for _ in range(5):
                self.assertIsNone(next(prog))
            c.rgb[:96] = home[:96]
            self.assertIsNone(next(prog))
            self.assertIsNone(next(prog))
            labels, n = run(a, prog)
            self.assertEqual(labels.count("declare kong"), 18)
            self.assertIn("release tile", labels)
            self.assertLess(n + 64, 600)

    def test_demo_correspondence(self):
        for i in (12, 13):
            a, c = scene(i, "scout_wave3")
            dst, far, own = memory.demo_scene(c)
            self.assertLess(dst[0], 0)
            self.assertEqual(len(set(own)), 5)
            self.assertGreater(
                min(obj.xy[1] for obj in far), max(obj.xy[1] for obj in own)
            )
            prog = memory.imitate_sorting_sequence(a, c)
            self.assertIsNone(next(prog))
            for _ in range(6):
                self.assertIsNone(next(prog))
            self.assertEqual(a.mem["sequence"], [])

    def test_removal_order_not_white_occlusion(self):
        a, c = scene()
        far = [marker(c, x, 164, (5, 51, 225)) for x in range(202, 443, 60)]
        own = [marker(c, x, 262, (5, 51, 225)) for x in range(202, 443, 60)]
        dst = np.array([-0.25, 0.022])
        order = [3, 1, 0, 4, 2]
        calls = []

        def fake_drop(agent, item, slot, others):
            calls.append(own.index(item))
            yield None
            return True

        with (
            patch.object(memory, "demo_scene", return_value=(dst, far, own)),
            patch.object(memory, "basket_drop", fake_drop),
        ):
            prog = memory.imitate_sorting_sequence(a, c)
            self.assertIsNone(next(prog))
            c.rgb[:80, 260:385] = 245
            for i in order:
                for color in [(222, 222, 222), (129, 79, 53)]:
                    cv2.drawContours(c.rgb, [far[i].contour], -1, color, -1)
                    for _ in range(2):
                        self.assertIsNone(next(prog))
                self.assertEqual(calls, [])
            self.assertEqual(a.mem["sequence"], order)
            c.rgb[:80, 260:385] = [129, 79, 53]
            for _ in range(2):
                self.assertIsNone(next(prog))
            self.assertEqual(next(prog).label, "clear view")
            list(prog)
            self.assertEqual(calls, order)


class ConveyorTests(unittest.TestCase):
    def test_dispatch_moving_stream(self):
        # One cycle per object. Only the third is eligible for a grasp.
        a, c = scene()
        o = a.obs
        o["instruction"] = PROMPTS[-1][0]
        agent = Agent()
        for t in range(0, 700, 8):
            c.rgb[:] = [129, 79, 53]
            idx = t // 176
            if idx < 3:
                x = 145 + 2 * (t % 176)
                c.rgb[246:267, x : x + 21] = [
                    (15, 12, 210),
                    (205, 33, 50),
                    (15, 12, 210),
                ][idx]
            chunk = agent.act(o)
            if idx < 2:
                for cmd in chunk:
                    for name, q in cmd.items():
                        np.testing.assert_allclose(q, agent.home[name], atol=1e-6)
            o["state"].update(chunk[-1])
            for side in ("left", "right"):
                key = side + "_ee_joint_state"
                o["state"][key] = np.maximum(0.19, chunk[-1][key])
            track(o, np.zeros(3))
            if agent.done:
                break
        self.assertTrue(agent.holding)
        self.assertEqual(agent.current, "holding")
        self.assertLess(agent.frames, 700)

    def test_velocity_and_first_exclusion(self):
        _, c = scene()
        tracker = memory.Conveyor()

        def observe(t, x, color):
            a = marker(c, 310, 240, color)
            a.xy = np.array([x, -0.04])
            return tracker.observe(c, [a], t)

        red = (251, 5, 5)
        for i in range(7):
            self.assertIsNone(observe(i * 8, -0.3 + i * 0.024, red))
        # Re-observe the first object after a tracking gap.
        for i in range(12, 16):
            self.assertIsNone(observe(i * 8, -0.3 + i * 0.024, red))
        for i in range(5):
            self.assertIsNone(observe(144 + i * 8, -0.3 + i * 0.024, (0, 0, 225)))
        for i in range(3):
            result = observe(240 + i * 8, -0.3 + i * 0.024, red)
        _, v = result
        np.testing.assert_allclose(v, [0.003, 0], atol=1e-6)

    def test_moving_rgb_and_intercept(self):
        a, c = scene()
        prev = c.rgb.copy()
        marker(c, 350, 255, (5, 21, 200), 23, 25)
        objects = memory.moving_items(c, prev, 0.072)
        self.assertTrue(objects)
        self.assertEqual(memory.moving_items(c, c.rgb, 0.072), [])
        v = np.array([0.002, 0])
        labels, n = run(a, memory.intercept(a, objects[0], v, 0.072))
        self.assertEqual(labels[-1], "lift match")
        self.assertTrue(a.holding)
        self.assertLess(n, 80)
        side = next(
            s for s in ("left", "right") if a.hold[s + "_ee_joint_state"][0] == 0
        )
        p, r = chain(a.joints(side), c.robot[side])[-1]
        self.assertGreater((p + TIP * r[:, 0])[2] - c.z - 0.072, 0.12)


if __name__ == "__main__":
    unittest.main()
