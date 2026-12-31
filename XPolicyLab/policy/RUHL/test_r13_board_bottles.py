"""RGB replay with real IK, interpolation and observation barriers.

Object motion and aperture feedback are simulated. These tests measure the
commanded poses and time budget, not contact dynamics or benchmark scores.

R26 ep9 is home at action 640 after four misses. Its final cola has a
red cap below the white collar, but the old fit commanded a standing
grasp. Replay that image separately from the miss schedule. For R27
ep8/3 and successful ep2 the masked opening ends near Y=+10 mm. The
unmasked near lip puts its midpoint at -71 mm. Check the entire path
against the exposed lip since a correct endpoint can hide a bowed arc.
"""

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from . import board, long_horizon, policy
from .arm import TIP, chain
from .eyes import sides
from .motion import interpolate
from .policy import Agent
from .test_engine import observation, track

WOOD = (143, 86, 54)
GOLD = (205, 181, 42)
CELLS = np.array([[x, y] for y in (0.06, 0, -0.06) for x in (-0.06, 0, 0.06)])
RINGS = np.array([[x, -0.16] for x in (-0.16, -0.08, 0, 0.08, 0.16)])


def test_board_source_unchanged():
    # Byte-for-byte invariant against the 86113ce tic-tac-toe policy.
    digest = sha256(Path(board.__file__).read_bytes()).hexdigest()
    assert digest == "638e86c7a0122bda0126802345ef97609a650bee060932b6d803f96504e88424"


def pixels(c, xyz):
    return np.rint(c.project(np.array(xyz) + [0, 0, c.z])).astype(np.int32)


def disc(c, xy, z, radius, color):
    theta = np.arange(48) * np.pi / 24
    pts = np.column_stack((np.cos(theta), np.sin(theta))) * radius + xy
    cv2.fillConvexPoly(c.rgb, pixels(c, np.c_[pts, np.full(len(pts), z)]), color)


def draw_board(c, rings, state, thin=False):
    c.rgb[:] = WOOD
    black = (26, 26, 28)
    corners = [
        [x, y, 0.008]
        for x, y in [(-0.09, -0.09), (0.09, -0.09), (0.09, 0.09), (-0.09, 0.09)]
    ]
    cv2.fillConvexPoly(c.rgb, pixels(c, corners), black)
    for k in (-0.03, 0.03):
        for endpoints in (
            [[k, -0.09, 0.008], [k, 0.09, 0.008]],
            [[-0.09, k, 0.008], [0.09, k, 0.008]],
        ):
            cv2.line(c.rgb, *pixels(c, endpoints), GOLD, 2)
    for xy in rings:
        disc(c, xy, 0.006, 0.021, GOLD)
        disc(c, xy, 0.006, 0.013, WOOD)
    for xy, player in zip(CELLS, state):
        if player == 1:
            disc(c, xy, 0.018, 0.021, GOLD)
            disc(c, xy, 0.018, 0.013, black)
        if player == 2:
            if thin:
                xy = xy + [0.006, 0.004]
            for y in (-0.014, 0.014):
                delta = np.array([0.014, y])
                line = [[*(xy - delta), 0.018], [*(xy + delta), 0.018]]
                cv2.line(c.rgb, *pixels(c, line), (28, 25, 6), 1 if thin else 2)


BLUE_CAP_BODY = (242, 240, 234)


def bottles(c, items):
    c.rgb[:] = WOOD
    corners = [[x, y, 0] for x in (-0.65, -0.37) for y in (-0.24, 0.05)]
    cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, corners)), (4, 4, 4))
    draw_bottles(c, items)


def draw_bottles(c, items):
    for xy, height, yaw, color in items:
        theta = np.arange(48) * np.pi / 24
        if yaw is None:
            offsets = np.column_stack((np.cos(theta), np.sin(theta))) * 0.027
            points = [[*(xy + offset), z] for offset in offsets for z in (0, height)]
        else:
            axis = np.array([np.cos(yaw), np.sin(yaw)])
            normal = axis[::-1] * [-1, 1]
            points = [
                [
                    *(xy + t * axis + height / 2 * np.cos(angle) * normal),
                    height / 2 * (1 + np.sin(angle)),
                ]
                for t in (-0.09, 0.09)
                for angle in theta
            ]
        cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, points)), color)
        if yaw is None and color == BLUE_CAP_BODY:
            cap = [[*(xy + offset), z] for offset in offsets for z in (0.11, height)]
            cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, cap)), (12, 67, 161))
        if yaw is None and max(color) < 30:
            # A bright label and a cap alone are two disconnected fragments.
            label = [[*(xy + offset), z] for offset in offsets for z in (0.07, 0.10)]
            cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, label)), (181, 18, 14))
            disc(c, xy, height, 0.017, (208, 18, 12))


def scene(green_xy, green_yaw):
    return [
        (np.array([-0.21, 0.005]), 0.164, None, (235, 229, 219)),
        (np.array([-0.115, -0.205]), 0.05, 0.27, (238, 45, 143)),
        (np.array(green_xy), 0.054, green_yaw, (28, 154, 56)),
        (np.array([0.245, -0.012]), 0.187, None, (25, 16, 17)),
    ]


def agent_for(text):
    agent = Agent()
    agent.obs = observation(np.zeros(3))
    agent.obs["instruction"] = text
    agent._camera = None
    agent.home = {k: v.copy() for k, v in agent.obs["state"].items() if "joint" in k}
    agent.hold = agent.home.copy()
    return agent


def drive(agent, limit, miss=False):
    """Run the deployment program with feedback only at eight-step boundaries."""
    attempts = 0
    misses = set(miss) if isinstance(miss, tuple) else ({1} if miss else set())
    for step in agent.run():
        if step is None:
            agent.frames += 8 - agent.frames % 8
            state = agent.obs["state"]
            state.update(agent.hold)
            for side in sides:
                key = side + "_ee_joint_state"
                if state[key][0] < 0.01:
                    state[key] = np.array([0.0 if attempts in misses else 0.48])
            track(agent.obs, np.zeros(3))
            agent._camera = None
            yield "observe", None, None
        else:
            attempts += step.label == "pinch"
            agent.frames += len(list(interpolate(agent.hold, step)))
            side = agent.last if step.label == "release" else next(iter(step.goals))
            p, r = chain(agent.joints(side), agent.camera.robot[side])[-1]
            yield step.label, p + TIP * r[:, 0] - [0, 0, agent.camera.z], r
        assert agent.frames <= limit
    assert (agent.frames + 7) // 8 * 8 <= limit


def check_home(agent):
    for key, expected in agent.home.items():
        np.testing.assert_allclose(agent.hold[key], expected, atol=1e-6)


def r13_view(task, row, column):
    """Optional contact sheet replay. Only nominal head calibration is available."""
    path = Path(__file__).resolve().parents[3] / "diag" / f"r13_{task}_hw.jpg"
    if not path.exists():
        pytest.skip("Local R13 sheet unavailable")
    image = cv2.imread(str(path))
    x, y = column * 320, row * 240
    agent = agent_for("")
    head = agent.obs["vision"]["cam_head"]
    head["color"] = cv2.resize(image[y : y + 240, x : x + 320, ::-1], (640, 480))
    head["intrinsic_matrix"][:2, :2] = np.eye(2) * 574
    t = head["extrinsic_matrix"]
    t[:3, 3] = [0, -0.815, 1.579]
    s, c = np.sin(0.81), np.cos(0.81)
    t[:3, :3] = [[1, 0, 0], [0, s, -c], [0, c, s]]
    camera = agent.camera
    # The montage does not include arm states for projection of the arm mask.
    camera.robot_mask_head = lambda: np.zeros(camera.rgb.shape[:2], np.uint8)
    return camera


@pytest.mark.parametrize(
    "row, column, ours, theirs, reply",
    [
        (0, 1, [4], [], 5),  # ep0 success
        (1, 1, [4], [], 2),  # ep7 shadow over the home palm
        (2, 3, [4, 0, 2, 1], [8, 3, 5], 6),  # ep4 last open cell is 7
        (3, 3, [4, 0, 2], [8, 3], 5),  # ep3
    ],
)
def test_r13_reply_as_soon_as_palm_settles(row, column, ours, theirs, reply):
    start = r13_view("play_tic_tac_toe", row, 0)
    cells, _ = board.board_scene(start)
    empty = board.cell_patches(start, cells)
    home = board.opponent(start, cells)
    agent = agent_for("Play tic-tac-toe")
    agent._camera = r13_view("play_tic_tac_toe", row, column)
    state = np.zeros(9, int)
    state[ours], state[theirs] = 1, 2
    seen = board.occupied(agent.camera, cells, empty)
    np.testing.assert_array_equal(np.flatnonzero(seen & (state == 0)), [reply])
    waiting = board.wait_for_opponent(agent, cells, home, empty, state)
    for _ in range(3):
        assert next(waiting) is None
    with pytest.raises(StopIteration) as done:
        next(waiting)
    assert done.value.value == reply


def test_r13_bottle_poses_before_and_after_tipping():
    def sources(row, column):
        c = r13_view("put_bottles_into_dustbin", row, column)
        jobs = long_horizon.collect(c)
        return [j for i, j in enumerate(jobs) if i == 0 or jobs[i - 1].mode != "relay"]

    assert not sources(0, 3)  # ep1 empty table
    starts = [sources(row, 0) for row in range(4)]
    assert all(len(jobs) == 4 for jobs in starts)
    first = starts[1]
    upright = [j.obj for j in first if j.obj.h > 0.1]
    assert len(upright) == 3  # ep0 pink, yellow with a dark label, white
    assert all(0.06 < a.h * 0.48 <= 0.08 for a in upright)
    fallen, white, yellow = sources(1, 3)
    assert white.obj.h < 0.1 and white.obj.xy[1] < -0.32  # by the front mount
    assert fallen.obj.h < 0.1 < yellow.obj.h
    (pink,) = sources(2, 3)
    assert pink.obj.h > 0.1 and pink.mode == "relay"
    (green,) = sources(3, 3)
    assert green.obj.h < 0.1 and green.mode == "relay"
    assert 0.36 < green.obj.xy[0] < 0.44


@pytest.mark.parametrize(
    "thin, waits, limit",
    [
        (False, (0, 13, 8, 10), 750),
        # R13 needed 824 steps in eight-step chunks with these faint replies.
        (True, (0, 4, 11, 9), 680),
    ],
)
def test_five_rings_olive_replies_and_late_return(thin, waits, limit):
    agent = agent_for("Play tic-tac-toe as the first player.")
    state = np.zeros(9, int)
    rings = RINGS.copy()
    draw_board(agent.camera, rings, state)
    moves = []
    waiting = 0
    for label, tip, _ in drive(agent, limit):
        if label == "pinch":
            source = np.argmin(np.linalg.norm(rings - tip[:2], axis=1))
            np.testing.assert_allclose(tip[:2], rings[source], atol=0.006)
            rings = np.delete(rings, source, axis=0)
        elif label == "release":
            dest = int(np.argmin(np.linalg.norm(CELLS - tip[:2], axis=1)))
            assert state[dest] == 0
            np.testing.assert_allclose(tip, [*CELLS[dest], 0.016], atol=0.005)
            state[dest] = 1
            moves.append(dest)
        elif label == "home":
            check_home(agent)
            if len(moves) == 5:
                continue
            # A later pickup must use the new center after an accidental nudge.
            if len(moves) == 1:
                rings[1] += [-0.006, 0.019]
            reply = 2 if len(moves) == 1 else int(np.flatnonzero(state == 0)[-1])
            assert not state[reply]
            state[reply] = 2
            draw_board(agent.camera, rings, state, thin)
            # The first reply is already home. A later one exceeds the timer.
            waiting = waits[len(moves) - 1]
        if waiting:
            assert label in ("home", "observe")
            check_home(agent)
            if label == "observe":
                agent.camera.rgb[:100, 275:365] = 210
                waiting -= 1
        elif label == "observe":
            agent.camera.rgb[:100, 275:365] = WOOD
    assert len(set(moves)) == 5 and len(rings) == 0
    np.testing.assert_array_equal(agent.mem["board"], state)
    check_home(agent)


def test_offset_olive_x_in_every_cell():
    c = agent_for("Play tic-tac-toe").camera
    draw_board(c, RINGS, np.zeros(9))
    cells, _ = board.board_scene(c)
    empty = board.cell_patches(c, cells)
    for cell in range(9):
        state = np.zeros(9, int)
        state[cell] = 2
        draw_board(c, RINGS, state, thin=True)
        np.testing.assert_array_equal(board.occupied(c, cells, empty), state == 2)


def test_quiet_timer_without_visible_departure():
    agent = agent_for("Play tic-tac-toe")
    c = agent.camera
    state = np.zeros(9, int)
    draw_board(c, RINGS, state)
    empty = board.cell_patches(c, CELLS)
    home = board.opponent(c, CELLS)
    waiting = board.wait_for_opponent(agent, CELLS, home, empty, state)
    for _ in range(9):
        assert next(waiting) is None
    with pytest.raises(StopIteration) as done:
        next(waiting)
    assert done.value.value == -1


def test_palm_in_shadow_and_displaced_palm():
    home = np.full((46, 100, 3), 80.0)
    home[24:42, 36:64] = 225
    home[32:35, 42:58] = 65
    shaded = home.copy()
    shaded[:, 34:66] *= 0.65
    assert board.palm_home(shaded, home)
    assert not board.palm_home(np.roll(shaded, 12, axis=1), home)


def test_rest_timeout_never_overrides_motion():
    agent = agent_for("Play tic-tac-toe")
    c = agent.camera
    draw_board(c, RINGS, np.zeros(9))
    home = board.opponent(c, CELLS)
    empty = board.cell_patches(c, CELLS)
    waiting = board.wait_for_opponent(agent, CELLS, home, empty, np.zeros(9, int))
    for i in range(16):
        c.rgb[:100, 275:365] = 210 if i % 2 else WOOD
        assert next(waiting) is None
    c.rgb[:100, 275:365] = WOOD
    for _ in range(3):
        assert next(waiting) is None
    with pytest.raises(StopIteration) as done:
        next(waiting)
    assert done.value.value == -1


def test_policy_dispatches_bottles_into_dustbin():
    agent = agent_for("Put the bottles into the dustbin.")
    bottles(agent.camera, scene((0.075, -0.155), -0.65)[:1])
    labels = []
    with patch.object(
        policy, "put_bottles_into_dustbin", wraps=long_horizon.put_bottles_into_dustbin
    ) as program:
        for label, _, _ in drive(agent, 700):
            labels.append(label)
            if label == "release":
                bottles(agent.camera, [])
    program.assert_called_once()
    assert program.call_args.args[0] is agent
    assert labels.count("release") == 1
    assert "withdraw" in labels and labels[-1] == "home"
    check_home(agent)


@pytest.mark.parametrize("empty_grasp", [False, True])
@pytest.mark.parametrize(
    "green_xy, green_yaw, expected_relays",
    [
        ((0.075, -0.155), -0.65, 1),
        ((0, -0.01), np.pi / 2, 1),  # horizontal barrel pointing at the camera
        ((0.31, -0.215), 0.2, 2),
    ],
)
def test_four_bottles_feedback_and_home(
    empty_grasp, green_xy, green_yaw, expected_relays
):
    check_collection(scene(green_xy, green_yaw), expected_relays, empty_grasp)


@pytest.mark.parametrize(
    "green_xy, yaw, pink_xy, relays, hidden",
    [
        ((0.36, -0.04), -1.18, (0.145, 0.045), 2, False),
        ((0.42, -0.04), -1.18, (0.065, -0.085), 1, False),
        ((0.44, -0.215), 2.08, (0.065, -0.085), 1, False),  # arm mask overlap
        ((0.44, -0.04), -1.18, (0.065, -0.085), 1, True),
    ],
)
def test_upright_thermos_yellow_pink_and_lying_green(
    green_xy, yaw, pink_xy, relays, hidden
):
    items = [
        (np.array([-0.22, 0.015]), 0.19, None, (237, 230, 225)),
        (np.array([-0.135, -0.19]), 0.155, None, (246, 211, 28)),
        (np.array(pink_xy), 0.197, None, (230, 31, 150)),
        (np.array(green_xy), 0.056, yaw, (17, 148, 50)),
    ]
    check_collection(items, relays, True, hidden)


def check_collection(items, expected_relays, empty_grasp, hidden=False, limit=700):
    agent = agent_for("Pick up the bottles and throw them into the dustbin.")
    # Reveal the far-right bottle only after the third drop.
    bottles(agent.camera, items[:-1] if hidden else items)
    carried = None
    drops = retries = relays = scans = 0
    missed = None
    for label, tip, r in drive(agent, limit, empty_grasp):
        if label == "clear view":
            scans += 1
        if label == "pinch":
            assert carried is None
            grip_z = tip[2]
            carried = min(items, key=lambda item: np.linalg.norm(item[0] - tip[:2]))
            if missed is not None:
                # Rescan and try a different bottle before revisiting the miss.
                assert scans == 2 and carried is not missed
                missed = None
            xy, height, yaw, _ = carried
            if xy[0] > 0.25:
                assert agent.last == "right"
            if hidden and xy[0] > 0.4:
                assert scans == 2 and drops == 3
            np.testing.assert_allclose(tip[:2], xy, atol=0.007)
            if yaw is None:
                assert 0.06 < tip[2] <= 0.08
                assert abs(r[2, 1]) < 0.01
            else:
                assert abs(tip[2] - height / 2) < 0.005
                assert abs(r[:2, 1] @ [np.cos(yaw), np.sin(yaw)]) < 0.10
        if label == "miss":
            assert drops == 0
            missed = carried
            carried = None
            retries += 1
        if label == "carry" and empty_grasp:
            assert retries == 1
        if label == "release":
            assert carried is not None
            items = [a for a in items if a is not carried]
            if agent.last == "left":
                np.testing.assert_allclose(tip, [-0.51, -0.095, 0.020], atol=0.005)
                drops += 1
            else:
                assert -0.04 < tip[0] <= 0.02
                assert -0.23 < tip[1] < -0.07
                assert tip[2] - grip_z == pytest.approx(0.015, abs=0.001)
                _, height, yaw, color = carried
                if yaw is not None:
                    assert abs(r[1, 1]) < 0.01
                    yaw = np.arctan2(r[1, 1], r[0, 1]) + np.pi / 2
                items.append((tip[:2], height, yaw, color))
                relays += 1
            carried = None
            bottles(agent.camera, items[:-1] if hidden and drops < 3 else items)
    assert retries == int(empty_grasp)
    assert drops == 4 and relays == expected_relays and not items
    check_home(agent)


def test_r23_cola_against_dark_background():
    from .motion import clear_view

    agent = agent_for("bottles dustbin")
    list(interpolate(agent.hold, clear_view(agent)))
    agent.obs["state"].update(agent.hold)
    track(agent.obs, np.zeros(3))
    c = agent.camera
    center = np.array([0.42, -0.09])
    bottles(c, [(center, 0.197, None, (25, 16, 17))])
    # The shoulder merges with the grey background in the broad dark mask.
    edge = c.rgb[:, 535:]
    edge[np.all(edge == WOOD, axis=2)] = (64, 60, 59)
    (job,) = long_horizon.bottle_jobs(c, observed_only=True)
    assert job.side == "right" and job.mode == "relay" and job.obj.h > 0.1
    np.testing.assert_allclose(job.obj.xy, center, atol=0.006)


@pytest.mark.parametrize("outer_is_cola", [True, False])
def test_r23_two_far_right_relays_with_a_miss(outer_is_cola):
    colors = [(25, 16, 17), BLUE_CAP_BODY]
    if outer_is_cola:
        colors.reverse()
    items = [
        *scene((0.31, -0.215), 0.2)[:2],
        (np.array([0.36, 0.016]), 0.185, None, colors[0]),
        (np.array([0.42, -0.16]), 0.197, None, colors[1]),
    ]
    # Includes a failed lift, two fresh RGB receiving grasps, the final
    # empty-table scan and both open arms back at home.
    check_collection(items, 2, empty_grasp=True, limit=510)


def test_r23_fingers_clear_touching_green_and_pink():
    agent = agent_for("Pick up the bottles and throw them into the dustbin.")
    pink = np.array([-0.035, -0.06])
    green = pink + [0.056, -0.085]
    items = [
        (pink, 0.056, np.pi / 2, (235, 26, 142)),
        (green, 0.056, np.pi / 2, (18, 145, 50)),
    ]
    bottles(agent.camera, items)
    picked = []
    for label, tip, r in drive(agent, 260):
        if label in ("descend", "touch", "pinch"):
            assert abs(r[1, 1]) < 0.04
            if len(items) == 2:
                # The center grasp would push the open right finger through
                # the green cylinder. Clear its end by a fingertip half-width.
                fingers = tip[:2] + np.array([[-0.049], [0.049]]) * r[:2, 1]
                assert np.min(fingers[:, 1]) > green[1] + 0.09 + 0.012
        if label == "pinch":
            xy = items[0][0]
            assert abs(tip[0] - xy[0]) < 0.005
            assert abs(tip[1] - xy[1]) < 0.05
            assert abs(tip[2] - 0.028) < 0.004
            picked.append(tip[:2])
        if label == "release":
            assert agent.last == "left"
            items.pop(0)
            bottles(agent.camera, items)
    assert not items and len(picked) == 2
    np.testing.assert_allclose(picked[1], green, atol=0.006)
    check_home(agent)


def bottle_sheet_agent(row, column, round_number):
    path = (
        Path(__file__).resolve().parents[3]
        / f"diag/r{round_number}_put_bottles_into_dustbin_hw.jpg"
    )
    if not path.exists():
        pytest.skip(f"Local R{round_number} bottle sheet unavailable")
    x, y = column * 320, row * 240
    tile = cv2.imread(str(path))[y : y + 240, x : x + 320, ::-1]
    agent = agent_for("bottles dustbin")
    head = agent.obs["vision"]["cam_head"]
    head["color"] = cv2.resize(tile, (640, 480))
    head["intrinsic_matrix"][:2, :2] = np.eye(2) * 574
    t = head["extrinsic_matrix"]
    t[:3, 3] = [0, -0.815, 1.579]
    s, c = np.sin(0.81), np.cos(0.81)
    t[:3, :3] = [[1, 0, 0], [0, s, -c], [0, c, s]]
    return agent


def bottle_sheet_sources(row, column, round_number=18):
    camera = bottle_sheet_agent(row, column, round_number).camera
    camera.robot_mask_head = lambda: np.zeros(camera.rgb.shape[:2], np.uint8)
    jobs = long_horizon.collect(camera)
    return [j.obj for i, j in enumerate(jobs) if not i or jobs[i - 1].mode != "relay"]


@pytest.mark.parametrize("miss", [False, True])
@pytest.mark.parametrize(
    "row, expected_relays",
    [(0, 0), (1, 2), (2, 1), (3, 2)],
    ids=["ep1", "ep4", "ep8", "ep2"],
)
def test_r24_bottle_budget(row, expected_relays, miss):
    replay_bottle_budget(24, row, expected_relays, miss, 510)


@pytest.mark.parametrize("miss", [False, True], ids=["clean", "one-miss"])
@pytest.mark.parametrize(
    "row, expected_relays",
    [(0, 2), (1, 0), (2, 2), (3, 2)],
    ids=["ep0", "ep7", "ep9", "ep5"],
)
def test_r25_bottle_budget(row, expected_relays, miss):
    frames = replay_bottle_budget(25, row, expected_relays, miss, 470)
    assert frames <= (72 if miss else 59)


@pytest.mark.parametrize("miss", [False, True], ids=["clean", "one-miss"])
def test_r26_ep9_bottle_budget(miss):
    # Two direct picks and two relays. Include the rolled cola, the final
    # empty-table observation, both arms returning home and chunk padding.
    frames = replay_bottle_budget(26, 2, 2, miss, 528 if miss else 430)
    assert frames <= (66 if miss else 54)


def test_ep9_four_misses_and_rolled_cola():
    # A stress schedule, since the trace samples only every 64 actions.
    assert replay_bottle_budget(26, 2, 2, (4, 6, 8, 9), 76 * 8) <= 76


def test_r27_ep0_white_bottle_under_parked_arm():
    agent = bottle_sheet_agent(1, 2, 27)
    for label, tip, r in drive(agent, 160):
        if label == "pinch":
            np.testing.assert_allclose(tip, [-0.322, -0.372, 0.022], atol=0.006)
            assert abs(r[:2, 1] @ long_horizon.direction(-0.31)) < 0.04
            return
    pytest.fail("Missing exposed white barrel")


def test_r26_ep1_direct_budget():
    assert replay_bottle_budget(26, 0, 0, False, 320) <= 40


def replay_bottle_budget(round_number, row, expected_relays, miss, limit):
    """Replay the first head tile. Simulate removal and the relay barrel only."""
    agent = bottle_sheet_agent(row, 0, round_number)
    table = agent.camera.rgb.copy()
    remaining = bottle_sheet_sources(row, 0, round_number)
    assert len(remaining) == 4
    staged = None
    drops = relays = misses = 0
    for label, tip, r in drive(agent, limit, miss):
        if label == "observe":
            # The contact sheet has no synchronized joint state for masking.
            agent.camera.robot_mask_head = lambda: np.zeros(table.shape[:2], np.uint8)
        elif label == "pinch":
            if staged is not None:
                assert agent.last == "left"
                np.testing.assert_allclose(tip[:2], staged, atol=0.008)
                if round_number == 26 and row == 2 and relays == 2:
                    # The cap is now closer to the camera than the red band.
                    assert 0.021 < tip[2] < 0.033 and abs(r[1, 1]) < 0.06
            else:
                held = min(remaining, key=lambda a: np.linalg.norm(a.xy - tip[:2]))
                np.testing.assert_allclose(tip[:2], held.xy, atol=0.008)
            grip_z = tip[2]
        elif label == "miss":
            misses += 1
        elif label == "release":
            if staged is None:
                remaining = [a for a in remaining if a is not held]
                cv2.drawContours(table, [held.contour], -1, WOOD, -1)
                cv2.drawContours(table, [held.contour], -1, WOOD, 12)
            agent.camera.rgb[:] = table
            if agent.last == "left":
                assert tip[0] < -0.45 and abs(tip[2] - 0.020) < 0.002
                staged = None
                drops += 1
            else:
                np.testing.assert_allclose(tip[:2], [-0.04, -0.10], atol=0.006)
                assert tip[2] - grip_z == pytest.approx(0.015, abs=0.001)
                staged = tip[:2]
                yaw = None if held.h > 0.1 else np.pi / 2
                if yaw is not None:
                    assert abs(r[1, 1]) < 0.01
                color = (230, 31, 150) if yaw is None else (22, 135, 48)
                if round_number == 25:
                    color = tuple(int(v) for v in held.color)
                    if color[2] > color[0] + 50:
                        color = BLUE_CAP_BODY
                if round_number == 26 and row == 2 and relays == 1:
                    assert held.h > 0.13 and held.xy[0] > 0.4
                    agent.camera.rgb[:] = bottle_sheet_agent(2, 3, 26).camera.rgb
                else:
                    draw_bottles(agent.camera, [(staged, held.h, yaw, color)])
                relays += 1
    assert not remaining and staged is None
    expected_misses = len(miss) if isinstance(miss, tuple) else int(miss)
    assert (drops, relays, misses) == (4, expected_relays, expected_misses)
    check_home(agent)
    return (agent.frames + 7) // 8


@pytest.mark.parametrize(
    "round_number,row",
    [(26, 3), (27, 2), (27, 3), (27, 0)],
    ids=["r26-ep3", "ep8", "ep3", "ep2"],
)
def test_centered_bin_descent(round_number, row):
    agent = bottle_sheet_agent(row, 0, round_number)
    # The parked arm mask truncates the near half of the opening.
    list(interpolate(agent.hold, long_horizon.clear_view(agent)))
    agent.obs["state"].update(agent.hold)
    track(agent.obs, np.zeros(3))
    c = agent.camera
    jobs = long_horizon.bottle_jobs(c)
    drops = [j for j in jobs if j.mode == "bin"]
    assert len(drops) == 4 and drops[-1].obj.h > 0.13
    # H0% rear/near rim rows and the table-side edge of the opening.
    lip = c.xy([[150, 184], [130, 230], [95, 340]])
    center = np.array([-0.535, -0.071])
    for job in drops:
        assert 0.020 <= -job.dst[0] - 0.514 <= 0.025
        np.testing.assert_allclose(job.dst, center, atol=0.003)
        np.testing.assert_allclose(job.dst[1], lip[[0, 2], 1].mean(), atol=0.004)
        positions = []
        opened = False
        for step in long_horizon.bottle_transfer(agent, job):
            if step is None:
                c.state["left_ee_joint_state"] = np.array([0.48])
                continue
            previous = agent.joints("left")
            for label in interpolate(agent.hold, step):
                q = agent.joints("left")
                assert max(abs(q - previous)) <= 0.20
                previous = q
                if label not in ("lower in bin", "release", "withdraw"):
                    continue
                p, r = chain(q, c.robot["left"])[-1]
                tip = p + TIP * r[:, 0] - [0, 0, c.z]
                # Both open fingers stay in the inner 60% of the opening.
                fingers = tip[:2] + np.array([[-0.049], [0.049]]) * r[:2, 1]
                assert np.all(abs(fingers - center) < 0.60 * np.array([0.142, 0.20]))
                assert fingers[:, 0].max() < lip[1, 0] - 0.10
                np.testing.assert_allclose(tip[:2], job.dst, atol=0.001)
                if label == "lower in bin":
                    assert agent.hold["left_ee_joint_state"][0] == 0
                    assert not positions or tip[2] <= positions[-1][2] + 1e-6
                    positions.append(tip)
                if label == "release":
                    opened = True
                    assert len(positions) >= 3
                    for previous_tip in positions[-3:]:
                        np.testing.assert_allclose(previous_tip, tip, atol=1e-6)
                    assert tip[2] == pytest.approx(0.020, abs=0.001)
                    assert abs(r[2, 1]) < 0.001
        assert opened


def test_r26_ep4_relay_upper_white_then_exposed_tea():
    agent = bottle_sheet_agent(1, 2, 26)
    # Use the later view of the exposed yellow bottle. Remove the white
    # bottle and its shadow there, simulating a successful first pickup.
    table = bottle_sheet_agent(1, 3, 26).camera.rgb.copy()
    table[110:180, 390:520] = WOOD
    picks = []
    drops = 0
    for label, tip, r in drive(agent, 360):
        if label == "pinch":
            if agent.last == "right":
                if not picks:
                    np.testing.assert_allclose(tip, [0.292, -0.021, 0.044], atol=0.009)
                    axis = long_horizon.direction(-0.30)
                    # The inner finger must clear the diagonal lower barrel.
                    fingers = tip[:2] + np.array([[-0.049], [0.049]]) * r[:2, 1]
                    normal = long_horizon.direction(-0.86)
                    assert min(abs((fingers - [0.385, -0.04]) @ normal)) > 0.043
                else:
                    np.testing.assert_allclose(tip, [0.385, -0.040, 0.029], atol=0.009)
                    axis = long_horizon.direction(0.71)
                assert abs(r[:2, 1] @ axis) < 0.08
            else:
                np.testing.assert_allclose(tip[:2], [-0.038, -0.105], atol=0.008)
            picks.append(agent.last)
        if label == "release":
            if agent.last == "right":
                np.testing.assert_allclose(tip[:2], [-0.038, -0.105], atol=0.006)
                if drops:
                    table[180:280, 460:570] = WOOD
                agent.camera.rgb[:] = table
                color = (235, 225, 156) if drops else (235, 230, 230)
                draw_bottles(agent.camera, [(tip[:2], 0.056, np.pi / 2, color)])
            else:
                drops += 1
                agent.camera.rgb[:] = table
    assert drops == 2 and picks == ["right", "left", "right", "left"]
    check_home(agent)


@pytest.mark.parametrize(
    "column, center, axis",
    [
        (0, [-0.178, -0.053], 1.94),
        (0, [0.042, 0.078], 0.16),
        (3, [0.060, 0.151], 0.53),
        (3, [0.007, -0.375], 0.27),
    ],
)
def test_r25_white_barrel_level_pinch(column, center, axis):
    """Ep7 before and after the roll. Check the actual pads at contact."""
    agent = bottle_sheet_agent(1, column, 25)
    c = agent.camera
    c.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
    jobs = long_horizon.bottle_jobs(c, observed_only=True)
    job = min(jobs, key=lambda j: np.linalg.norm(j.obj.xy - center))
    assert job.mode == "bin"
    for step in long_horizon.bottle_transfer(agent, job):
        assert step is not None
        for label in interpolate(agent.hold, step):
            if label not in ("touch", "pinch"):
                continue
            p, r = chain(agent.joints(job.side), c.robot[job.side])[-1]
            tip = p + TIP * r[:, 0] - [0, 0, c.z]
            assert abs(r[:2, 1] @ [np.cos(axis), np.sin(axis)]) < 0.04
            assert abs(r[2, 1]) < 0.01
            assert tip[2] - 0.049 * abs(r[2, 1]) > 0.017
            if label == "pinch":
                np.testing.assert_allclose(tip[:2], center, atol=0.008)
                assert 0.018 <= tip[2] <= 0.022
                return
    pytest.fail("Missing white bottle pinch")


def test_white_bottles_at_opposite_table_edges():
    agent = agent_for("bottles dustbin")
    items = [
        (np.array([0.0, -0.375]), 0.052, 0.27, (236, 233, 231)),
        (np.array([0.055, 0.13]), 0.052, 0.53, (236, 233, 231)),
    ]
    bottles(agent.camera, items)
    for label, tip, r in drive(agent, 220):
        if label == "pinch":
            xy, _, yaw, _ = items[0]
            assert agent.last == "left"
            np.testing.assert_allclose(tip[:2], xy, atol=0.005)
            assert 0.018 <= tip[2] <= 0.022
            assert abs(r[2, 1]) < 0.01
            assert abs(r[:2, 1] @ [np.cos(yaw), np.sin(yaw)]) < 0.04
        if label == "release":
            items.pop(0)
            bottles(agent.camera, items)
    assert not items
    check_home(agent)


def test_touching_blue_and_tea_finger_clearance():
    agent = agent_for("bottles dustbin")
    blue = np.array([0.255, -0.084])
    tea = blue + [0.058, 0.03]  # Only 1 mm between the two cylinders.
    items = [
        (tea, 0.06, np.pi / 2, (235, 225, 156)),
        (blue, 0.185, None, BLUE_CAP_BODY),
    ]
    bottles(agent.camera, items)
    picked = []
    for label, tip, r in drive(agent, 360):
        if label == "pinch":
            held = min(items, key=lambda item: np.linalg.norm(item[0] - tip[:2]))
            np.testing.assert_allclose(tip[:2], held[0], atol=0.007)
            if agent.last == "right":
                if not picked:
                    fingers = tip[:2] + np.array([[-0.049], [0.049]]) * r[:2, 1]
                    assert fingers[:, 0].max() < tea[0] - 0.042
                    assert tip[2] > 0.06
                else:
                    assert abs(r[1, 1]) < 0.04 and abs(tip[2] - 0.03) < 0.004
                picked.append(tip[:2])
        if label == "release":
            items = [item for item in items if item is not held]
            if agent.last == "right":
                items.append((tip[:2], *held[1:]))
            bottles(agent.camera, items)
    np.testing.assert_allclose(picked, [blue, tea], atol=0.007)
    assert not items
    check_home(agent)


@pytest.mark.parametrize("column", [0, 2])
def test_r25_touching_blue_and_tea(column):
    # Ep5. A glint across the cap in the second view connects the two
    # silhouettes. Both views should still lead to the same blue base.
    blue, tea = bottle_sheet_sources(3, column, 25)[-2:]
    assert blue.h > 0.13 and tea.h < 0.07
    np.testing.assert_allclose(blue.xy, [0.254, -0.083], atol=0.007)
    np.testing.assert_allclose(tea.xy, [0.38, -0.067], atol=0.025)
    assert abs(np.sin(tea.jaw)) < 0.2
    fingers = blue.xy + np.array([[-0.049], [0.049]]) * long_horizon.direction(blue.jaw)
    assert (
        min(abs((fingers - tea.xy) @ long_horizon.direction(tea.jaw)))
        > tea.w / 2 + 0.012
    )
    (alone,) = bottle_sheet_sources(3, 3, 25)
    assert alone.h < 0.07
    np.testing.assert_allclose(alone.xy, [0.38, -0.05], atol=0.012)


def test_r25_cola_stops_before_opening():
    """Ep9. Sample every command through the last relay and bin release."""
    agent = bottle_sheet_agent(2, 0, 25)
    c = agent.camera
    c.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
    dst = long_horizon.bin_opening(c, long_horizon.channels(c)[2])
    # At 55% the earlier targets have cleared the center-left stage.
    # Keep the initial bin fit, as the arm now occludes the opening.
    c.rgb[:] = bottle_sheet_agent(2, 2, 25).camera.rgb
    relay, drop = long_horizon.bottle_jobs(c, dst)[-2:]
    assert relay.mode == "relay" and relay.obj.xy[0] > 0.4
    assert drop.mode == "bin" and drop.obj.h > 0.13
    np.testing.assert_allclose(drop.dst, [-0.537, -0.072], atol=0.005)
    for job in (relay, drop):
        settled = []
        opened = False
        side = job.side
        for step in long_horizon.bottle_transfer(agent, job):
            if step is None:
                c.state[side + "_ee_joint_state"] = np.array([0.48])
                continue
            for label in interpolate(agent.hold, step):
                p, r = chain(agent.joints(side), c.robot[side])[-1]
                tip = p + TIP * r[:, 0] - [0, 0, c.z]
                if label == "pinch":
                    grip = tip[2]
                if label in ("land", "lower in bin"):
                    assert agent.hold[side + "_ee_joint_state"][0] == 0
                    settled.append(tip)
                if label == "release":
                    opened = True
                    assert len(settled) >= 3
                    for previous in settled[-3:]:
                        np.testing.assert_allclose(previous, tip, atol=1e-6)
                    target = (
                        [-0.038, -0.105, grip + 0.015]
                        if job is relay
                        else [*drop.dst, 0.020]
                    )
                    np.testing.assert_allclose(tip, target, atol=0.001)
        assert opened


@pytest.mark.parametrize(
    "row, column, center, z",
    [
        (1, 0, (-0.15, 0.08), 0.080),  # ep4 standing green, dark base
        (1, 3, (-0.22, 0.18), 0.027),  # ep4 tipped towards the back corner
        (3, 3, (-0.02, -0.08), 0.027),  # ep2 relayed, neck pointing away
    ],
)
def test_r24_green_grasp_after_tip(row, column, center, z):
    agent = bottle_sheet_agent(row, column, 24)
    for label, tip, r in drive(agent, 100):
        if label == "observe":
            agent.camera.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
        elif label == "pinch":
            assert agent.last == "left"
            np.testing.assert_allclose(tip[:2], center, atol=0.014)
            assert tip[2] == pytest.approx(z, abs=0.003)
            assert tip[2] - 0.05 * abs(r[2, 1]) > 0.009
            return
    pytest.fail("No green bottle grasp")


@pytest.mark.parametrize("flat", [False, True])
def test_green_bottle_with_far_cap_on_same_camera_ray(flat):
    """Keep the narrow neck and center fixed while tipping the barrel."""
    agent = agent_for("bottles dustbin")
    c = agent.camera
    bottles(c, [])
    center = np.array([-0.04, -0.10])
    points = []
    for length, radius in [(0, 0.028), (0.18, 0.028), (0.252, 0.014)]:
        for angle in np.arange(48) * np.pi / 24:
            x, y = radius * np.array([np.cos(angle), np.sin(angle)])
            if flat:
                points.append([*(center + [x, length - 0.126]), 0.028 + y])
            else:
                points.append([*(center + [x, y]), length])
    cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, points)), (18, 134, 43))
    for label, tip, _ in drive(agent, 100):
        if label == "pinch":
            np.testing.assert_allclose(tip[:2], center, atol=0.006)
            assert tip[2] == pytest.approx(0.028 if flat else 0.080, abs=0.003)
            return
    pytest.fail("No tapered bottle grasp")


@pytest.mark.parametrize("yaw", [None, -0.7])
def test_pink_bottle_level_relay_and_settle(yaw):
    """Ep8 reach, with the bottle standing or already tipped at pickup."""
    from .motion import clear_view

    agent = agent_for("bottles dustbin")
    list(interpolate(agent.hold, clear_view(agent)))
    agent.obs["state"].update(agent.hold)
    track(agent.obs, np.zeros(3))
    c = agent.camera
    height = 0.197 if yaw is None else 0.056
    bottles(c, [(np.array([0.15, 0.093]), height, yaw, (230, 31, 150))])
    (job,) = long_horizon.bottle_jobs(c, observed_only=True)
    assert job.mode == "relay" and job.side == "right"
    settled = []
    for step in long_horizon.bottle_transfer(agent, job):
        if step is None:
            agent.obs["state"]["right_ee_joint_state"] = np.array([0.48])
            continue
        for label in interpolate(agent.hold, step):
            q = agent.joints("right")
            p, r = chain(q, c.robot["right"])[-1]
            tip = p + TIP * r[:, 0] - [0, 0, c.z]
            if label == "pinch":
                grip_z, orientation = tip[2], r
            elif label == "land":
                assert agent.hold["right_ee_joint_state"][0] == 0
                settled.append(q.copy())
            elif label == "release":
                # Same pose for arrival, two extra closed ticks and opening.
                assert len(settled) >= 3
                for previous in settled[-3:]:
                    np.testing.assert_allclose(q, previous, atol=1e-6)
                np.testing.assert_allclose(tip[:2], [-0.04, -0.10], atol=0.006)
                assert tip[2] == pytest.approx(grip_z + 0.015, abs=0.001)
                # Under a rigid grasp the bottle rotates only about world Z.
                np.testing.assert_allclose(r[2], orientation[2], atol=0.003)
                if yaw is not None:
                    assert abs(r[1, 1]) < 0.01
                return
    pytest.fail("No relay release")


@pytest.mark.parametrize(
    "row, standing, remaining",
    [
        (0, [True, True, False, False], []),
        (1, [True, True, False, True], [(-0.26, 0.03), (-0.15, 0.18), (0.05, -0.05)]),
        (2, [False, True, True, False], [(0.08, 0.14)]),
        (3, [True, True, False, False], [(-0.01, -0.15), (0.39, 0.03)]),
    ],
)
def test_r18_bottle_rescan(row, standing, remaining):
    # First and last head frames, with nominal calibration. No joint states
    # or ground-truth object poses accompany the montage.
    start = bottle_sheet_sources(row, 0)
    assert [a.h > 0.1 for a in start] == standing
    end = bottle_sheet_sources(row, 3)
    assert len(end) == len(remaining)
    for a, center in zip(end, remaining):
        assert 0.018 < 0.48 * a.h < 0.033
        np.testing.assert_allclose(a.xy, center, atol=0.02)


def test_r18_touching_bottles_after_roll():
    # Ep6 green and pink both point almost along the line of sight. The
    # green neck and black loop are on the camera side of their bodies.
    green, pink, white = bottle_sheet_sources(3, 2)
    assert all(a.h < 0.07 for a in (green, pink, white))
    assert all(abs(np.sin(a.jaw)) < 0.1 for a in (green, pink))
    np.testing.assert_allclose(green.xy, [-0.07, -0.09], atol=0.015)
    np.testing.assert_allclose(pink.xy, [0, -0.12], atol=0.015)


@pytest.mark.parametrize("row, center", [(2, [0.42, -0.09]), (3, [0.37, 0.0])])
def test_r23_last_upright_bottle_at_edge(row, center):
    # Ep9 red label on black glass, ep3 blue cap on white plastic.
    first = bottle_sheet_sources(row, 0, 23)
    assert len(first) == 4
    (last,) = bottle_sheet_sources(row, 3, 23)
    for a in (first[-1], last):
        assert a.h > 0.1
        np.testing.assert_allclose(a.xy, center, atol=0.015)


def test_r23_green_and_pink_after_tipping():
    assert not bottle_sheet_sources(0, 3, 23)  # ep1 empty table
    green, pink, white = bottle_sheet_sources(1, 1, 23)
    assert all(a.h < 0.07 for a in (green, pink, white))
    np.testing.assert_allclose(green.xy, [0.098, -0.152], atol=0.015)
    np.testing.assert_allclose(pink.xy, [0.252, -0.209], atol=0.015)
    pink, green, white = bottle_sheet_sources(1, 3, 23)
    assert all(a.h < 0.07 for a in (green, pink, white))
    np.testing.assert_allclose(pink.xy, [-0.025, -0.022], atol=0.015)
    np.testing.assert_allclose(green.xy, [0.086, -0.148], atol=0.015)


@pytest.mark.parametrize("x", [-0.43, 0.43])
@pytest.mark.parametrize("color", [(90, 51, 27), (24, 18, 12), (238, 231, 228), None])
def test_bottle_at_back_corner(x, color):
    from .motion import clear_view

    agent = agent_for("bottles dustbin")
    list(interpolate(agent.hold, clear_view(agent)))
    agent.obs["state"].update(agent.hold)
    track(agent.obs, np.zeros(3))
    c = agent.camera
    center = np.array([x, 0.10])
    bottles(c, [(center, 0.05, 0.1, color or (188, 145, 118))])
    if color is None:
        # Clear glass with a faint outline and the wood visible through it.
        mask = np.uint8(c.rgb[:, :, 0] == 188)
        c.rgb[cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0] = WOOD
    job = long_horizon.collect(c)[0]
    assert job.side == ("left" if x < 0 else "right")
    np.testing.assert_allclose(job.obj.xy, center, atol=0.009)
    assert abs(np.cos(job.obj.jaw - 0.1)) < 0.1
    assert abs(0.48 * job.obj.h - 0.025) < 0.004


@pytest.mark.parametrize(
    "mirror, three_relays, miss",
    [
        (False, False, True),
        (True, False, True),
        (False, True, False),
        (False, True, True),
    ],
)
def test_bottle_feedback_program(mirror, three_relays, miss):
    """Exercise the bottle generator directly with eight-step RGB barriers."""
    from .motion import clear_view, reset

    agent = agent_for("bottles dustbin")
    items = scene((0.31, -0.215), 0.2)
    if three_relays:
        items = [
            (np.array([-0.198, 0.018]), 0.155, None, (241, 239, 225)),
            (np.array([0.143, 0.031]), 0.20, None, (18, 145, 50)),
            (np.array([0.253, -0.210]), 0.06, -1.0, (245, 45, 147)),
            (np.array([0.32, -0.018]), 0.05, -1.10, (240, 219, 198)),
        ]
    sign = -1 if mirror else 1
    center = np.array([-0.51 * sign, -0.095])

    def redraw():
        bottles(agent.camera, items)
        if mirror:
            agent.camera.rgb[:] = agent.camera.rgb[:, ::-1]

    def program():
        yield clear_view(agent)
        yield None
        yield from long_horizon.collect(agent.camera, agent)
        yield reset(agent)

    redraw()
    budget = (66 * 8 if miss else 430) if three_relays else 700
    drops = relays = 0
    withdrawing = False
    last_z = 0.0
    for step in program():
        if step is None:
            agent.frames += 8 - agent.frames % 8
            state = agent.obs["state"]
            state.update(agent.hold)
            for side in sides:
                key = side + "_ee_joint_state"
                if state[key][0] < 0.01:
                    state[key] = np.array([0.0 if miss else 0.48])
                    miss = False
            track(agent.obs, np.zeros(3))
            agent._camera = None
            continue
        side = next(iter(step.goals))
        dropping = side == ("right" if mirror else "left")
        for label in interpolate(agent.hold, step):
            agent.frames += 1
            p, r = chain(agent.joints(side), agent.camera.robot[side])[-1]
            tip = p + TIP * r[:, 0] - [0, 0, agent.camera.z]
            if label == "carry" and dropping:
                assert tip[2] >= 0.14
            if withdrawing or label == "lower in bin":
                np.testing.assert_allclose(tip[:2], center, atol=0.01)
                if withdrawing:
                    assert label == "withdraw" and tip[2] >= last_z - 1e-5
                    withdrawing = tip[2] < 0.25
                    last_z = tip[2]
        xy = tip[:2] * [sign, 1]
        if label == "pinch":
            held = min(items, key=lambda a: np.linalg.norm(a[0] - xy))
            np.testing.assert_allclose(xy, held[0], atol=0.008)
            if held[2] is not None:
                assert abs(tip[2] - held[1] / 2) < 0.005
        elif label == "release":
            items = [a for a in items if a is not held]
            if dropping:
                np.testing.assert_allclose(tip, [*center, 0.020], atol=0.004)
                drops += 1
                withdrawing = True
                last_z = tip[2]
            else:
                assert abs(xy[0]) < 0.04
                _, height, yaw, color = held
                # The next pickup must follow the observed handoff position.
                if not three_relays:
                    xy = xy + [-0.02, 0.0]
                items.append((xy, height, None if yaw is None else np.pi / 2, color))
                relays += 1
            redraw()
    assert not withdrawing and not items and drops == 4
    assert relays == (3 if three_relays else 2)
    assert (agent.frames + 7) // 8 * 8 <= budget
    check_home(agent)
