"""Round 14 RGB and joint-command probes. No simulator state or recorded frames."""

from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from . import dynamic_mem as mem
from . import motion
from .arm import TIP, chain
from .eyes import Camera, sides
from .motion import interpolate
from .policy import Agent
from .test_engine import observation, track
from .test_hl_d import draw_belt


def rig():
    obs = observation(np.zeros(3))
    agent = Agent()
    agent.obs = obs
    agent._camera = Camera(obs)
    agent.home = {k: v for k, v in obs["state"].items() if "pose" not in k}
    agent.hold = agent.home.copy()
    return agent, agent.camera


def tip(c, side, q):
    p, r = chain(q, c.robot[side])[-1]
    return p + TIP * r[:, 0] - [0, 0, c.z]


@pytest.mark.parametrize(
    "vx,start", [(-0.0045, 0.33), (0.003, -0.33), (-0.0035, 0.147)]
)
def test_every_pinch_command_tracks_belt_then_lifts_vertically(vx, start):
    agent, c = rig()
    draw_belt(c, [])
    bg = c.rgb.copy()
    draw_belt(c, [("phone", 320)])
    (obj,) = mem.belt_items(c, 0.072, bg)
    obj.xy = np.array([start, -0.002 if start == 0.147 else -0.06])
    v = np.array([vx, 0.0])
    side, path = mem.intercept_plan(agent, obj, v, 0.072)
    assert side == ("left" if vx < 0 else "right")
    assert path[0].minimum < 24  # Pre-position immediately, then wait overhead.
    elapsed = 0
    pinch, lift = [], []
    for step in path:
        for label in interpolate(agent.hold, step):
            elapsed += 1
            xyz = tip(c, side, agent.joints(side))
            if label == "track and close":
                np.testing.assert_allclose(xyz[:2], obj.xy + elapsed * v, atol=0.0005)
                pinch.append(xyz)
            if label == "lift match":
                lift.append(xyz)
                assert agent.hold[side + "_ee_joint_state"][0] == 0
    assert len(pinch) == mem.PINCH_STEPS and elapsed - path[0].stay < 80
    assert elapsed < 0.70 / abs(vx)
    assert 0.077 <= pinch[-1][2] <= 0.085
    assert np.max(abs(np.array(lift)[:, :2] - pinch[-1][:2])) < 0.006
    assert lift[-1][2] >= 0.072 + 0.18
    assert lift[-1][2] - pinch[-1][2] >= 0.16


@pytest.mark.parametrize(
    "kind,gap", [("phone", 0.009), ("phone", 0.006 / 0.088), ("cup", 0.74)]
)
def test_hold_through_episode_even_with_similar_downstream_object(kind, gap):
    _, c = rig()
    obs = observation(np.zeros(3))
    obs["instruction"] = "Remember the first object on the conveyor and pick its match."
    draw_belt(c, [])
    bg = c.rgb.copy()
    if kind == "cup":
        cv2.rectangle(c.rgb, (300, 216), (340, 249), (148, 141, 138), -1)
        cv2.ellipse(c.rgb, (320, 210), (26, 22), 0, 0, 360, (225, 222, 217), -1)
    else:
        draw_belt(c, [(kind, 320)])
    obj = mem.belt_items(c, 0.072, bg)[0]
    if kind == "cup":
        assert obj.h > 0.07
    obj.xy = np.array([0.30, -0.065])
    v = np.array([-0.004, 0.0])
    agent = Agent()
    sig = mem.appearance(c, obj)

    def sense(self, camera, height, t):
        self.first = sig
        return obj, v

    def downstream(*args):
        return [replace(obj, xy=obj.xy + v * agent.frames)]

    with (
        patch.object(mem.Conveyor, "sense", sense),
        patch.object(mem, "belt_items", downstream),
        patch.object(mem, "appearance", return_value=sig),
    ):
        for _ in range(88):
            chunk = agent.act(obs)
            obs["state"].update(chunk[-1])
            for s in sides:
                key = s + "_ee_joint_state"
                obs["state"][key] = np.maximum(gap, chunk[-1][key])
            track(obs, np.zeros(3))
            if agent.done:
                assert agent.holding
                for cmd in chunk:
                    assert cmd["left_ee_joint_state"][0] == 0
                    assert tip(c, "left", cmd["left_arm_joint_state"])[2] >= 0.252
    assert agent.current == "holding" and agent.misses == 0


def test_wrist_evidence_distinguishes_empty_pinch():
    agent, c = rig()
    draw_belt(c, [("apple", 320)])
    apple = mem.belt_items(c, 0.072)[0]
    agent.aperture = lambda side: 0
    rgb = np.full((67, 67, 3), 80, np.uint8)
    valid = np.full(rgb.shape[:2], 255, np.uint8)
    with patch.object(c, "wrist_metric_patch", return_value=(rgb, valid)):
        for present in (False, True):
            if present:
                rgb[20:47, 20:47] = apple.color
            path = list(mem.intercept(agent, apple, np.array([0.003, 0]), 0.072))
            assert ("miss" in [s.label for s in path if s]) != present
            assert bool(agent.holding) == present


@pytest.mark.parametrize(
    "base,ink",
    [
        ((18, 20, 32), (145, 170, 170)),
        ((229, 230, 230), (32, 25, 28)),
        ((25, 188, 52), (216, 38, 28)),
    ],
)
def test_first_track_and_recolored_or_reprinted_distractors(base, ink):
    _, c = rig()
    tracker = mem.Conveyor()
    draw_belt(c, [])
    bg = c.rgb.copy()
    for start, paint, stripe in [
        (0, base, 0),
        (112, ink, 0),
        (216, base, 14),
        (320, base, 0),
    ]:
        for dt in range(0, 48, 8):
            x = 430 - 2 * dt
            c.rgb[:] = bg
            cv2.rectangle(c.rgb, (x - 20, 200), (x + 20, 252), paint, -1)
            cv2.rectangle(
                c.rgb, (x - 18, 204 + stripe), (x + 18, 217 + stripe), ink, -1
            )
            result = tracker.sense(c, 0.072, start + dt)
            if start < 320:
                assert result is None
        c.rgb[:] = bg
        for t in range(start + 48, start + 104, 8):
            assert tracker.sense(c, 0.072, t) is None
    obj, v = result
    assert v[0] < 0
    np.testing.assert_allclose(obj.color, base)


WOOD = (129, 79, 53)
PERM = [2, 4, 0, 3, 1]
ORDER = [2, 0, 3, 1, 4]


def sorting_scene():
    _, c = rig()
    c.rgb[:] = WOOD
    # Same silhouettes and body colors. Five distinct print locations.
    for i, (dx, dy) in enumerate([(2, 2), (9, 2), (16, 2), (5, 10), (12, 15)]):
        for x, y in [(208 + 43 * i, 146), (219 + 46 * PERM[i], 266)]:
            cv2.rectangle(c.rgb, (x, y), (x + 23, y + 29), (32, 45, 89), -1)
            cv2.rectangle(
                c.rgb, (x + dx, y + dy), (x + dx + 5, y + dy + 9), (238, 212, 114), -1
            )
    obs = observation(np.zeros(3))
    obs["vision"]["cam_head"]["color"] = c.rgb
    obs["instruction"] = (
        "Observe the object placement order and place objects into the basket in the same order."
    )
    return obs, c


def test_global_print_bijection():
    _, c = sorting_scene()
    _, far, own = mem.demo_scene(c)
    assert len(set(far)) == len(set(own)) == 5
    assert [
        sorted(own, key=lambda a: a.xy[0]).index(b)
        for _, b in sorted(zip(far, own), key=lambda pair: pair[0].xy[0])
    ] == PERM


def test_wait_for_fifth_even_past_deadline_then_require_return_and_settle():
    _, c = sorting_scene()
    _, far, _ = mem.demo_scene(c)
    watcher = mem.SequenceWatcher(c, far)
    c.rgb[:84, 260:380] = 228
    for k, i in enumerate(ORDER):
        cv2.drawContours(c.rgb, [far[i].contour], -1, (236, 236, 236), -1)
        for _ in range(3):
            assert not watcher.update(c, watcher.tick * 8)
            assert i not in watcher.order
        cv2.drawContours(c.rgb, [far[i].contour], -1, WOOD, -1)
        for _ in range(18):
            assert not watcher.update(c, watcher.tick * 8)
        if k == 3:
            c.rgb[:84, 260:380] = WOOD
            for _ in range(12):
                assert not watcher.update(c, watcher.tick * 8)
            c.rgb[:84, 260:380] = 228
    assert watcher.order == ORDER
    c.rgb[:84, 260:380] = WOOD
    assert [watcher.update(c, watcher.tick * 8) for _ in range(3)] == [
        False,
        False,
        True,
    ]


def test_unequal_touching_items_split_on_observed_boundary():
    contour = np.int32([[[220, 140]], [[273, 140]], [[273, 160]], [[220, 160]]])
    times = np.zeros((480, 640), np.int16)
    times[140:161, 220:234] = 14
    times[140:161, 234:274] = 30
    _, pieces = mem._split(contour, times)
    assert [cv2.boundingRect(p) for p in pieces] == [
        (220, 140, 14, 21),
        (234, 140, 40, 21),
    ]


def test_missing_proposal_recovered_from_independent_removal_times():
    _, c = sorting_scene()
    _, far, own = mem.demo_scene(c)
    far.sort(key=lambda a: a.xy[0])
    own.sort(key=lambda a: a.xy[0])
    watcher = mem.SequenceWatcher(c, far[:-1])
    c.rgb[:84, 260:380] = 228
    for i in ORDER:
        cv2.drawContours(c.rgb, [far[i].contour], -1, WOOD, -1)
        for _ in range(5):
            assert not watcher.update(c, watcher.tick * 8)
    c.rgb[:84, 260:380] = WOOD
    for _ in range(3):
        ready = watcher.update(c, watcher.tick * 8)
    assert ready
    c.rgb[:] = watcher.start
    _, paired = mem.pair_items(c, watcher.recovered, own)
    assert [own.index(paired[i]) for i in watcher.order] == [PERM[i] for i in ORDER]


def test_ordered_transfers_recover_two_misses_and_return_open_home():
    obs, c = sorting_scene()
    dst, far, own = mem.demo_scene(c)
    far.sort(key=lambda a: a.xy[0])
    own.sort(key=lambda a: a.xy[0])
    agent = Agent()
    releases, picks, positions = [], [], []
    original = motion.move
    pickups = dict(zip((64, 152, 256, 352, 440), ORDER))

    def record(label, side, q, g, *args, **kwargs):
        if label == "pinch":
            xy = tip(c, side, q)[:2]
            positions.append(xy)
            picks.append(int(np.argmin([np.linalg.norm(a.xy - xy) for a in own])))
            if len(picks) == 2:
                # The missed pinch slides this item six pixels toward its
                # neighbor. The next attempt needs a new head observation.
                x, y, w, h = cv2.boundingRect(own[picks[-1]].contour)
                patch_rgb = c.rgb[y : y + h, x : x + w].copy()
                c.rgb[y : y + h, x : x + w] = WOOD
                c.rgb[y : y + h, x + 6 : x + w + 6] = patch_rgb
        if label == "release":
            assert g == 1
            np.testing.assert_allclose(tip(c, side, q), [*dst, 0.109], atol=0.0005)
            releases.append(picks[-1])
        return original(label, side, q, g, *args, **kwargs)

    with (
        patch.object(motion, "move", record),
        patch.object(mem, "wrist_servo_refine", wraps=mem.wrist_servo_refine) as refine,
    ):
        for t in range(0, 1350, 8):
            if t == 8:
                c.rgb[:84, 260:380] = 225
            if t in pickups:
                cv2.drawContours(c.rgb, [far[pickups[t]].contour], -1, WOOD, -1)
            if t == 520:
                c.rgb[:84, 260:380] = WOOD
            chunk = agent.act(obs)
            if t < 536:
                for cmd in chunk:
                    for k, v in agent.home.items():
                        np.testing.assert_allclose(cmd[k], v, atol=1e-6)
            obs["state"].update(chunk[-1])
            if len(picks) not in (2, 3):
                for s in sides:
                    key = s + "_ee_joint_state"
                    obs["state"][key] = np.maximum(0.21, chunk[-1][key])
            track(obs, np.zeros(3))
            if agent.done:
                break
        assert refine.call_count >= 7
    expected = [PERM[i] for i in ORDER]
    assert picks == expected[:2] + [expected[1]] * 2 + expected[2:]
    assert positions[2][0] - positions[1][0] > 0.008
    assert releases == expected
    assert agent.misses == 2
    assert agent.done and agent.frames <= 1350
    for key, q in agent.home.items():
        np.testing.assert_allclose(agent.hold[key], q, atol=1e-6)


@pytest.mark.parametrize("dropped", [2, 5])
def test_merged_teacher_waits_for_clear_table_then_recovers_bounce(dropped):
    obs, c = sorting_scene()
    # The last item peeks out from behind its neighbor, too little to
    # recover an independent fifth removal from even the temporal mask.
    c.rgb[146:176, 380:404] = WOOD
    c.rgb[154:161, 361:365] = (32, 45, 89)
    cv2.rectangle(c.rgb, (49, 192), (141, 312), (229, 229, 229), -1)
    dst, far, own = mem.demo_scene(c)
    assert (len(far), len(own)) == (4, 5)
    far.sort(key=lambda a: a.xy[0])
    own.sort(key=lambda a: a.xy[0])
    agent = Agent()
    order = [2, 0, 1, 3]
    picks, releases = [], []
    original = motion.move
    bounce = (184, 325)

    def record(label, side, q, g, *args, **kwargs):
        if label == "pinch":
            xy = tip(c, side, q)[:2]
            if len(releases) == dropped:
                np.testing.assert_allclose(
                    xy, c.xy(bounce, own[picks[-1]].h / 2), atol=0.006
                )
                c.rgb[310:341, 172:197] = WOOD
            else:
                nearest = int(np.argmin([np.linalg.norm(a.xy - xy) for a in own]))
                cv2.drawContours(c.rgb, [own[nearest].contour], -1, WOOD, -1)
                picks.append(nearest)
        if label == "release":
            np.testing.assert_allclose(tip(c, side, q), [*dst, 0.109], atol=0.0005)
            assert g == 1
            releases.append(picks[-1])
            if len(releases) == dropped:
                cv2.rectangle(c.rgb, (172, 310), (195, 339), (32, 45, 89), -1)
                dx, dy = (2, 2) if dropped == 2 else (12, 15)
                cv2.rectangle(
                    c.rgb,
                    (172 + dx, 310 + dy),
                    (177 + dx, 319 + dy),
                    (238, 212, 114),
                    -1,
                )
        return original(label, side, q, g, *args, **kwargs)

    with patch.object(motion, "move", record):
        for t in range(0, 1350, 8):
            if t == 8:
                c.rgb[:84, 260:380] = 225
            if t in (64, 144, 240, 344):
                i = order[(64, 144, 240, 344).index(t)]
                cv2.drawContours(c.rgb, [far[i].contour], -1, WOOD, -1)
            if t == 392:
                c.rgb[:84, 260:380] = WOOD
                c.rgb[154:161, 361:365] = (32, 45, 89)  # tiny residue
            chunk = agent.act(obs)
            if t < 420:
                for cmd in chunk:
                    for key, value in agent.home.items():
                        np.testing.assert_allclose(cmd[key], value, atol=1e-6)
            obs["state"].update(chunk[-1])
            for side in sides:
                key = side + "_ee_joint_state"
                obs["state"][key] = np.maximum(0.21, chunk[-1][key])
            track(obs, np.zeros(3))
            if agent.done:
                break
    assert picks == [PERM[i] for i in order + [4]]
    assert releases == picks[:dropped] + picks[dropped - 1 :]
    assert sorted(agent.mem["sequence"]) == list(range(5))
    assert agent.done and agent.frames <= 1350
    for key, value in agent.home.items():
        np.testing.assert_allclose(agent.hold[key], value, atol=1e-6)


def draw_rider(c, name, x, twin=False):
    """Different silhouettes and prints on the same striped, shaded belt."""
    y = 218
    if name == "nokia":
        angle = 32 if twin else -12

        def panel(dx, dy, w, h, rgb):
            co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            center = (x + co * dx - si * dy, y + si * dx + co * dy)
            corners = cv2.boxPoints((center, (w, h), angle))
            cv2.fillConvexPoly(c.rgb, np.rint(corners).astype("i"), rgb)

        panel(0, 0, 22, 48, (157, 162, 180))
        panel(0, 0, 19, 45, (74, 78, 115) if twin else (54, 58, 95))
        panel(0, -10, 14, 12, (121, 147, 137))
        for dx in (-5, 0, 5):
            for dy in (3, 9, 15):
                panel(dx, dy, 2, 2, (199, 207, 212))
    elif name == "tennis":
        cv2.ellipse(c.rgb, (x, y), (14, 12), 0, 0, 360, (178, 222, 58), -1)
        cv2.ellipse(
            c.rgb, (x, y), (10, 8), 65 if twin else 0, 0, 160, (233, 242, 156), 2
        )
    elif name == "cookies":
        cv2.rectangle(c.rgb, (x - 19, y), (x + 19, y + 38), (145, 141, 135), -1)
        cv2.ellipse(c.rgb, (x, y), (25, 21), 0, 0, 360, (223, 219, 210), -1)
        for dx, dy in [(-14, -5), (5, -12), (11, 4), (-9, 10), (0, 2)]:
            cv2.circle(c.rgb, (x + (-dx if twin else dx), y + dy), 2, (51, 39, 30), -1)
    elif name == "canon":
        cv2.rectangle(c.rgb, (x - 30, y - 23), (x + 30, y + 8), (24, 22, 22), -1)
        cv2.circle(c.rgb, (x, y + 11), 19, (16, 18, 20), -1)
        cv2.circle(c.rgb, (x, y + 11), 14, (130, 108, 99), 2)
    elif name == "red bull":
        cv2.rectangle(c.rgb, (x - 15, y - 30), (x + 15, y + 30), (181, 183, 190), -1)
        cv2.rectangle(c.rgb, (x - 14, y - 22), (x + 1, y + 21), (33, 38, 184), -1)
        cv2.circle(c.rgb, (x, y), 6, (184, 20, 29), -1)
    elif name == "frog":
        cv2.rectangle(c.rgb, (x - 7, y - 15), (x + 7, y + 30), (44, 205, 119), -1)
        cv2.circle(c.rgb, (x, y - 15), 14, (44, 205, 119), -1)


@pytest.mark.parametrize("target", ["nokia", "tennis", "cookies"])
def test_rgb_twin_intercept_on_measured_lane(target):
    agent, c = rig()
    draw_belt(c, [])
    bg = c.rgb.copy()
    tracker = mem.Conveyor()
    names = ["nokia", "tennis", "cookies", "canon", "red bull", "frog"]
    stream = [target] + [n for n in names if n != target] + [target]
    deck = 0.072
    for i, name in enumerate(stream):
        for dt in range(0, 48, 8):
            t = 72 * i + dt
            c.rgb[:] = bg
            x = 494 - 2 * dt
            draw_rider(c, name, x, i == len(stream) - 1)
            result = tracker.sense(c, deck, t)
            if i < len(stream) - 1:
                assert result is None, (name, dt)
            elif result:
                break
        if i < len(stream) - 1:
            c.rgb[:] = bg
            for dt in range(48, 72, 8):
                assert tracker.sense(c, deck, 72 * i + dt) is None
    assert result and dt <= 24
    obj, velocity = result
    assert obj.xy[0] > 0.08
    assert {"nokia": 0.014, "tennis": 0.035, "cookies": 0.09}[target] <= obj.h
    assert obj.h <= {"nokia": 0.027, "tennis": 0.075, "cookies": 0.11}[target]
    plane = deck + (obj.h if target == "cookies" else obj.h / 2)
    expected = c.xy([x, 218], plane)
    vx = (c.xy([x - 16, 218], plane)[0] - expected[0]) / 8
    np.testing.assert_allclose(velocity, [vx, 0], atol=0.00015)
    np.testing.assert_allclose(obj.xy, expected, atol=0.006)
    agent.frames = t
    side, path = mem.intercept_plan(agent, obj, velocity, deck)
    assert side == "left"
    elapsed = 0
    close, lift = [], []
    for step in path:
        for label in interpolate(agent.hold, step):
            elapsed += 1
            xyz = tip(c, side, agent.joints(side))
            if label == "track and close":
                close.append(xyz)
                np.testing.assert_allclose(
                    xyz[:2], obj.xy + velocity * elapsed, atol=0.0005
                )
                np.testing.assert_allclose(
                    xyz[:2], expected + [vx * elapsed, 0], atol=0.010
                )
                assert xyz[2] == pytest.approx(
                    deck + min(0.035, 0.45 * obj.h), abs=0.0005
                )
            if label == "lift match":
                lift.append(xyz)
                assert agent.hold["left_ee_joint_state"][0] == 0
    assert len(close) == mem.PINCH_STEPS
    assert lift[-1][2] - close[-1][2] >= 0.18 and t + elapsed < 700
    assert np.max(abs(np.array(lift)[:, :2] - close[-1][:2])) < 0.006


@pytest.mark.parametrize("target", ["nokia", "tennis", "cookies"])
def test_live_rgb_contact_and_hold_across_action_chunks(target):
    agent, c = rig()
    draw_belt(c, [])
    bg = c.rgb.copy()
    obs = agent.obs
    obs["instruction"] = "Remember the first object on the conveyor and pick its match."
    deck = 0.072
    agent = Agent()
    contacts = []
    for t in range(0, 704, 8):
        c.rgb[:] = bg
        # Every frame is a fresh head observation, including the approach.
        # The twin's center is determined independently of the tracker's fit.
        if t < 160:
            draw_rider(c, target, 500 - 2 * t)
        elif 240 <= t < 464:
            draw_rider(c, target, 500 - 2 * (t - 240), twin=True)
        chunk = agent.act(obs)
        if t < 256:
            for cmd in chunk:
                for key, q in agent.home.items():
                    np.testing.assert_allclose(cmd[key], q, atol=1e-6)
        for tick, cmd in enumerate(chunk, t + 1):
            xyz = tip(c, "left", cmd["left_arm_joint_state"])
            gap = cmd["left_ee_joint_state"][0]
            if gap < 0.65 and xyz[2] < deck + 0.036:
                h = {"nokia": 0.0105, "tennis": 0.030, "cookies": 0.092}[target]
                actual = c.xy([500 - 2 * (tick - 240), 218], deck + h)
                np.testing.assert_allclose(xyz[:2], actual, atol=0.010)
                contacts.append(xyz)
            if agent.done:
                assert gap == 0 and xyz[2] >= deck + 0.18
        obs["state"].update(chunk[-1])
        if contacts:
            obs["state"]["left_ee_joint_state"] = np.maximum(
                0.24, chunk[-1]["left_ee_joint_state"]
            )
        track(obs, np.zeros(3))
    assert len(contacts) >= 6
    assert agent.done and agent.holding and agent.misses == 0


@pytest.mark.parametrize("brightness", [139, 228])
def test_basket_visits_separate_adjacent_sources_despite_early_motion(brightness):
    _, c = sorting_scene()
    # A second object touches the first, then settles a few pixels down
    # during the opening grasp. Neither arm nor this shift is a pickup.
    c.rgb[146:176, 232:251] = (32, 45, 89)
    original = c.rgb.copy()
    watcher = mem.SequenceWatcher(c, [])
    for i in (0, 3, 4, 2, 1):
        x = 208 + 43 * i
        c.rgb[:90, 255:385] = brightness
        for _ in range(3):
            assert not watcher.update(c, watcher.tick * 8)
        c.rgb[:90, 255:385] = WOOD
        if i == 0:
            c.rgb[149:179, 251:275] = original[146:176, 251:275]
            c.rgb[146:149, 251:275] = WOOD
        c.rgb[146:179, x : x + (43 if i == 0 else 24)] = WOOD
        c.rgb[:110, 406:476] = brightness
        # Holding over the bin longer must not displace a previous visit.
        for _ in range(11 if i == 3 else 4):
            assert not watcher.update(c, watcher.tick * 8)
        c.rgb[:110, 406:476] = WOOD
    for _ in range(3):
        done = watcher.update(c, watcher.tick * 8)
    assert done
    assert len(watcher.visits) == 5
    assert [cv2.boundingRect(a.contour)[0] for a in watcher.recovered] == [
        208,
        337,
        380,
        294,
        251,
    ]
    assert watcher.order == list(range(5))


def test_cleared_view_preserves_front_handset_and_ignores_wood_glare():
    _, c = rig()
    c.rgb[:] = WOOD
    c.rgb[366:374, 190:470] = (151, 128, 118)
    c.rgb[307:372, 278:304] = (123, 118, 147)
    (phone,) = mem.table_items(c, cleared=True, initial=False)
    uv = cv2.minAreaRect(phone.contour)[0]
    np.testing.assert_allclose(uv, (290.5, 339), atol=1.5)
    assert phone.l > 1.9 * phone.w


def test_protrusion_over_far_rim_is_not_a_bounce_on_wood():
    _, c = rig()
    c.rgb[:] = WOOD
    dst = np.array([-0.36, -0.12])
    before = c.rgb.copy()
    center = np.rint(c.project([*(dst + [-0.04, 0.183]), c.z + 0.02])).astype(int)
    cv2.circle(c.rgb, center, 12, (48, 41, 105), -1)
    (piece,) = mem.table_items(
        c, initial=False, cleared=True, outside=True, before=before
    )
    reference = mem.appearance(c, piece)
    assert mem._outside_drop(c, before, dst, reference, []) is None


def test_overturned_last_toy_on_wood_preserves_footprint():
    _, c = rig()
    c.rgb[:] = WOOD
    cv2.rectangle(c.rgb, (300, 255), (325, 295), (163, 133, 22), -1)
    (toy,) = mem.table_items(c, cleared=True, initial=False)
    ref = mem.appearance(c, toy)
    before = c.rgb.copy()
    c.rgb[:] = WOOD
    cv2.rectangle(c.rgb, (360, 245), (385, 285), (6, 4, 4), -1)
    dst = np.array([-0.4, -0.14])
    recovered = mem._outside_drop(c, before, dst, ref, [])
    assert recovered is not None
    assert recovered.xy[0] > toy.xy[0] + 0.09
    assert mem._outside_drop(c, before, dst, ref, [recovered]) is None


def test_rescan_after_roll_excludes_a_nearer_queued_twin():
    agent, c = rig()
    c.rgb[:] = WOOD
    cv2.rectangle(c.rgb, (335, 236), (358, 272), (48, 45, 45), -1)
    (initial,) = mem.table_items(c, cleared=True, initial=False)
    reference = mem.appearance(c, initial)
    c.rgb[:] = WOOD
    for x, y in [(372, 236), (288, 175)]:
        cv2.rectangle(c.rgb, (x, y), (x + 23, y + 36), (48, 45, 45), -1)
    moved, queued = sorted(
        mem.table_items(c, initial=False, cleared=True, outside=True),
        key=lambda b: b.xy[0],
    )
    assert np.linalg.norm(moved.xy - initial.xy) > np.linalg.norm(
        queued.xy - initial.xy
    )
    agent.mem["queued"] = [queued]
    scan = mem._rescan(agent, initial, reference, displaced=True)
    assert next(scan).label == "clear view"
    assert next(scan) is None
    with pytest.raises(StopIteration) as result:
        next(scan)
    np.testing.assert_allclose(result.value.value.xy, moved.xy)


@pytest.mark.parametrize("missing", [0, 2, 4])
def test_unseen_demonstration_slot_keeps_its_position(missing):
    _, c = sorting_scene()
    _, far, own = mem.demo_scene(c)
    far.sort(key=lambda a: a.xy[0])
    far[ORDER[missing]] = None
    replay = mem._replay_sources(c, c, far, own, ORDER.copy())
    positions = [a.xy[0] for a, _ in replay]
    assert np.argsort(np.argsort(positions)).tolist() == [PERM[i] for i in ORDER]


def test_retry_recenters_between_visible_edges_but_preserves_spine_offset():
    _, c = sorting_scene()
    _, _, own = mem.demo_scene(c)
    a = replace(own[0], jaw=0.0)
    rgb = np.full((149, 149, 3), WOOD, np.uint8)
    rgb[35:90, 66:107] = (30, 24, 25)
    valid = np.full((149, 149), 255, np.uint8)
    with patch.object(c, "wrist_metric_patch", return_value=(rgb, valid)):
        delta = mem._retry_center(c, "right", a) - a.xy
        np.testing.assert_allclose(delta, [0.012, 0], atol=0.001)
        valid[:] = 0
        np.testing.assert_allclose(mem._retry_center(c, "right", a), a.xy)


def test_escape_from_basket_arm_reach_replans_from_observed_position():
    agent, c = rig()
    agent.mem["sequence"] = [0]
    c.rgb[:] = WOOD
    c.rgb[264:314, 441:464] = (55, 55, 70)
    (phone,) = mem.table_items(c, cleared=True, initial=False)
    job = mem.Job(phone, np.array([-0.4, -0.14]), 0.103, "relay", side="left")
    # An empty grasp pushes the handset farther right. The next route
    # must start at its new location and use the nearer arm for pickup.
    c.rgb[:] = WOOD
    c.rgb[269:319, 478:501] = (55, 55, 70)
    (moved,) = mem.table_items(c, cleared=True, initial=False)
    with patch.object(mem, "transfer", return_value=iter(())):
        steps = mem._place(agent, job)
        assert next(steps).label == "clear view"
        assert next(steps) is None
        with pytest.raises(StopIteration) as done:
            next(steps)
        assert done.value.value is False
    np.testing.assert_allclose(phone.xy, moved.xy, atol=0.003)
    route = mem.basket_drop(agent, phone, job.dst, [phone])
    assert "right" in next(route).goals
