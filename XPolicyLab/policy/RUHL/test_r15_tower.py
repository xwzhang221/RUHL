"""Tower RGB, feedback and command probes, with ideal tracking and no contact model.

The successful final ep2 view and the R11 ep0 cross both start with two
separated planks. Check the full carried footprint, since release centres
alone would miss an intersection on approach. When a replay ends early,
vary the measured aperture while holding RGB fixed before attributing a
partial score to the deadline. This only distinguishes control-flow failures.

R15 ep2, ep9 and ep3 all reach the upper deck. To distinguish centering
on a plan from following a released part, perturb just that part after
withdrawal and mask the wrist. Check the command with the next part held.

R19 ep0 and ep8 stop at one pending job. The active job has already
been popped, so inject an empty seventh pinch separately from an empty
eighth. The contact sheets show the head views, not the pickup wrists.
Use projected wrist fixtures to test recentering independently of contact.
When a trace reports only queue depth, replay a miss on either side of
the suspected job boundary before changing the grasp. This distinguishes
the active piece only if the replay uses the same queue semantics.

R23 ep8 reports two misses with the cap pending. Ep4 reaches the cap
release with no miss and the pale deck displaced. On ep6 the generic
detector picked grain at (-239, +70) mm instead of wood at (-310, -60).
Compare head-only proposals with and without generic candidates, then
vary the lift aperture independently of the source image. A successful
lift does not establish deck stability, so also check the loaded path.

R24 ep9 and ep3 reported zero misses, but the pale board ends are absent
over at least one support in the last head image. Ep1 has both ends.
An aperture alone cannot separate a lost board from a tipped landing.
Hold the grip reading fixed, vary source occupancy, then vary the released
footprint. Test the next pinch and elapsed action chunks separately.

R26 ep0/3/4/7/9 are already complete at action 832 and remain so at
1024. At 832 ep1 is pinching the cap. The final ep0/9/4 images show a
tan board and an untouched left cap. The log lacks aperture readings.
Vary the seventh landing gap with a fixed seated board, then remove
the board while keeping that same gap. Check timing only after counting
all eight releases, since an early stop also beats the deadline.

R27 ep9/4 stop by action 768. On the registered final crops the original
source-color rectangle fit returns no face for either. Ep7 is already
complete by action 64. Covering the outer right support with the arm mask
reproduces the empty plan. Neither the gap nor the mask is logged, so
vary each separately and require a visible fourth face and a seated top.

R28 ep9 and ep3 show a left cap still on the table. With held feedback
the original route reaches both, but closing the gap at the seventh land
ends the program without a miss. The log cannot distinguish a lost grip
from a rejected pose. Test both gaps, then shift the final crop by a few
pixels to measure sensitivity to registration at the 12 mm cutoff. Compare
equal offsets along and across the deck before accepting a larger shift.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from . import arm, motion, policy, skills, tower
from .eyes import CORNERS
from .test_hl_a import Replay, agent
from .test_r8_w1 import replay, unseen
from .vision import proposals

INSTRUCTION = "Build a tower using the wooden blocks and wooden boards."
WOOD = (239, 224, 182)
PLANNED = np.array([0.0, 0.005])
CENTER = np.array([0.0, -0.057])


def rectangle(c, xy, dims, height, color=(245, 245, 245), angle=0.0):
    box = cv2.boxPoints((tuple(xy), dims, np.rad2deg(angle)))
    cv2.fillConvexPoly(c.rgb, c.pixels(box, height), color)


def scene():
    c = Replay()
    c.wrist_metric_patch = unseen
    c.rgb[:] = (112, 69, 42)
    for sign in (-1, 1):
        for x in (0.18, 0.255):
            rectangle(c, [sign * x, -0.025], (0.03, 0.05), 0.03)
    for y, length in [(-0.13, 0.30), (-0.22, 0.20)]:
        rectangle(c, [0, y], (length, 0.056), 0.014, WOOD)
    rectangle(c, [-0.34, -0.025], (0.044, 0.09), 0.013, (204, 161, 101))
    rectangle(c, [0.34, -0.025], (0.055, 0.045), 0.02, (125, 184, 35))
    return c


def ordered(c):
    lower, a, b, upper, d, e, roof, cap = skills.tower(c, proposals(c))
    return [a, b, lower.board, d, e, upper.board, roof, cap]


@pytest.mark.parametrize("size", [(0.03, 0.05), (0.04, 0.06)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("both", [False, True])
def test_joined_faces(size, axis, both):
    c = Replay()
    centers = []
    angle = 0.31
    bearing = angle + axis * np.pi / 2
    for sign in (-1, 1):
        spacing = size[axis] if both or sign == 1 else 0.096
        for i in (-0.5, 0.5):
            xy = [sign * 0.22, 0] + i * spacing * skills.direction(bearing)
            rectangle(c, xy, size, size[0], angle=angle)
            centers.append(xy)
    assert cv2.connectedComponents(np.uint8(c.rgb.min(2) > 218))[0] - 1 == 3 - both
    found = tower.supports(c, [], [])
    assert len(found) == 4
    for xy in centers:
        assert min(np.linalg.norm(a.xy - xy) for a in found) < 0.006
    for a in found:
        np.testing.assert_allclose([a.w, a.l], size, atol=0.004)
    grasp = tower.support_grasp(found[-1], found[-2])
    assert abs(np.cos(grasp.jaw - bearing)) < 0.08


def test_no_invented_fourth_face():
    c = Replay()
    for x in [-0.27, -0.15, 0.21]:
        rectangle(c, [x, 0], (0.03, 0.05), 0.03)
    assert len(tower.supports(c, proposals(c), [])) == 3


@pytest.mark.parametrize("length", [0.086, 0.042])
def test_adjacent_colors(length):
    c = scene()
    c.rgb[:] = (112, 69, 42)
    for sign in (-1, 1):
        for x in (0.18, 0.255):
            rectangle(c, [sign * x, 0], (0.03, 0.05), 0.03)
    rectangle(c, [-0.289, 0], (0.042, length), 0.013, (204, 161, 101))
    rectangle(c, [0.294, 0], (0.054, 0.044), 0.02, (125, 184, 35))
    assert len(tower.supports(c, [], [])) == 4
    roof, cap = tower.roof_parts(c, [])
    assert abs(roof.xy[0] + 0.289) < 0.006
    assert abs(cap.xy[0] - 0.294) < 0.006


def rollout(c, empty=(), feedback=None, apertures=None, dropped=(), trace=None):
    """Supply measured lift and landing states to the eight-action scheduler."""
    a = policy.Agent()
    state = agent(c).home
    steps, samples = [], []
    attempts = 0

    def record(hold, step):
        nonlocal attempts
        steps.append(step)
        attempts += step.label == "pinch"
        for label in motion.interpolate(hold, step):
            samples.append((label, hold.copy()))
            yield label
        if feedback:
            feedback(attempts, step.label)

    with (
        patch.object(policy, "Camera", return_value=c),
        patch.object(policy, "interpolate", record),
    ):
        while not a.done and a.frames < 1060:
            actions = a.act({"state": state, "instruction": INSTRUCTION})
            if trace is not None:
                trace[a.frames] = (a.current, len(a.jobs), a.misses)
            for action in actions:
                for side in c.robot:
                    key = side + "_arm_joint_state"
                    assert np.max(abs(action[key] - state[key])) <= 0.2
                state = action
            if a.current in ("lift", "carry", "land"):
                opening = (apertures or {}).get(attempts, 0.35)
                lost = a.current == "land" and attempts in dropped
                state[a.last + "_ee_joint_state"] = np.array(
                    [0.0 if lost or attempts in empty else opening]
                )
    assert a.done and steps[-1].label == "home"
    for key, value in a.home.items():
        np.testing.assert_allclose(state[key], value, atol=1e-6)
    return a.frames, steps, samples


def tip(c, side, q):
    p, r = arm.chain(q, c.robot[side])[-1]
    return p + arm.TIP * r[:, 0], r


def check_boards(c, jobs, samples):
    # Both planks start flat. During a grasp rotate every corner with the
    # tool, then seat the board level on its supports after release.
    planks = {i: jobs[i] for i in (2, 5)}
    corners = {i: CORNERS * [j.obj.l, j.obj.w, j.obj.h] / 2 for i, j in planks.items()}
    poses = {i: corners[i] + [*j.obj.xy, j.obj.h / 2] for i, j in planks.items()}
    index = -1
    previous = None
    for label, state in samples:
        if label == "pinch" and previous != label:
            index += 1
        previous = label
        if index in planks:
            board = planks[index]
            if label == "pinch":
                side = min(c.robot, key=lambda s: state[s + "_ee_joint_state"][0])
                key = side + "_arm_joint_state"
                p, r = tip(c, side, state[key])
                local = (poses[index] - p) @ r
            elif label in ("lift", "carry", "approach landing", "seat", "land"):
                p, r = tip(c, side, state[key])
                poses[index] = local @ r.T + p
            elif label == "release":
                poses[index] = corners[index] + [*board.dst, board.z + board.obj.h / 2]
        # Disjoint world-axis bounds imply disjoint oriented boxes.
        a, b = poses.values()
        assert np.any((a.max(0) < b.min(0)) | (b.max(0) < a.min(0)))
    assert index == 7


def check_scene(c):
    jobs = ordered(c)
    assert [j.mode for j in jobs] == ["pillar", "pillar", "board"] * 2 + ["roof", "cap"]
    assert jobs[2].obj.l > jobs[5].obj.l
    for i in (0, 3):
        left, right, deck = jobs[i : i + 3]
        assert left.obj.xy[0] < 0 < right.obj.xy[0]
        np.testing.assert_allclose((left.dst + right.dst) / 2, PLANNED)
        np.testing.assert_allclose(deck.dst, PLANNED)
    for j in jobs:
        j.dst[1] = CENTER[1]
        # Use the base line as a conservative bound on the mounting plate.
        radius = np.hypot(j.obj.w, j.obj.l) / 2
        assert abs(j.dst[0]) + radius < 0.52
        assert -0.33 + radius < j.dst[1] < 0.31 - radius
        assert j.dst[1] - radius - max(base[0][1] for base in c.robot.values()) >= 0.12
    frames, steps, samples = rollout(c)
    assert frames <= 860
    assert sum(s.label == "clear view" for s in steps) == 3
    assert all(
        len(s.goals) == 1 or s.label in ("transit", "hover", "clear view", "home")
        for s in steps
    )
    lands = [s for s in steps if s.label == "land"]
    releases = [s for s in steps if s.label == "release"]
    picks = [s for s in steps if s.label == "pinch"]
    assert len(picks) == len(lands) == len(releases) == 8
    for j, pick, land, release in zip(jobs, picks, lands, releases):
        side, (q, _) = next(iter(land.goals.items()))
        p, rotation = tip(c, side, q)
        # Compare against the commanded pinch, including the thin-board path.
        grip = tip(c, side, pick.goals[side][0])[0][2]
        if j.mode != "roof":
            assert grip == pytest.approx(motion._grasp(j, side, c, False)[2])
        np.testing.assert_allclose(p[:2], j.dst, atol=0.0004)
        assert 0.002 <= p[2] - j.z - grip <= 0.0031
        if j.mode != "board":
            assert p[2] - j.z - grip == pytest.approx(0.002, abs=1e-6)
        assert land.speed <= 0.025 and land.minimum >= 8
        assert release.minimum >= 7 and release.stay >= 2
        np.testing.assert_allclose(release.goals[side][0], q)
        if j.mode in ("board", "pillar"):
            clear = steps[next(i for i, s in enumerate(steps) if s is release) + 1]
            assert clear.label == "lift clear"
            above, r = tip(c, side, clear.goals[side][0])
            np.testing.assert_allclose(above - p, [0, 0, 0.015], atol=0.0004)
            np.testing.assert_allclose(r, rotation, atol=0.001)
    check_boards(c, jobs, samples)


def test_full_rollout():
    check_scene(scene())


@pytest.mark.parametrize("row", [8, 9])
def test_legacy_tower_views(row):
    check_scene(replay(row))


def contact_tile(name, row, column):
    path = Path(__file__).resolve().parents[3] / "diag" / f"{name}_build_tower_hw.jpg"
    if not path.is_file():
        pytest.skip("Optional local diagnostic sheet unavailable")
    sheet = cv2.imread(str(path))
    y, x = 240 * row, 320 * column
    return sheet[y : y + 240, x : x + 320, ::-1]


def contact_scene(name, row):
    c = Replay()
    if name == "r29":
        # Head calibration from the local X5 sample, relative to the table.
        c.org = np.array([0, -0.41, 0.543])
        c.R = arm.rot(0, np.pi / 6) * [1, -1, -1]
        f = 288.1325
        c.P = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]]) @ c.R.T
        c.inv = np.linalg.inv(c.P)
    c.rgb = cv2.resize(contact_tile(name, row, 0), (640, 480))
    c.rgb[:52] = (112, 69, 42)
    c.mask[405:] = 255
    c.wrist_metric_patch = unseen
    return c


@pytest.mark.parametrize(
    "name,rows", [("final", 4), ("r11", 3), ("r15", 4), ("r19", 4)]
)
def test_contact_sheets(name, rows):
    for row in range(rows):
        check_scene(contact_scene(name, row))


R24 = [
    # H 0% manual annotations in pixels. The wrist tiles show earlier
    # actions, so they cannot supply a calibrated hover or release image.
    ((60, 116), 0.0, (254, 101), [(84, 104), (110, 99), (213, 100), (232, 117)]),
    ((68, 123), -0.14, (235, 120), [(89, 117), (115, 100), (204, 106), (225, 129)]),
    ((265, 126), -0.19, (77, 113), [(93, 105), (117, 111), (206, 118), (235, 107)]),
    ((264, 123), 0.17, (66, 117), [(94, 131), (112, 107), (227, 127), (242, 117)]),
]


def board_replay(
    row,
    missed=None,
    failure=None,
    dropped=(),
    *,
    name="r24",
    final=False,
    occlude=False,
    registration=0,
    trace=None,
):
    """Real initial RGB with explicit, projected pick and release feedback."""
    c = contact_scene(name, row) if name else scene()
    if occlude:
        c.mask[233:405, 475:] = 255
    jobs = ordered(c)
    c.wrists = {side: SimpleNamespace(org=np.array([0, 0, 0.21])) for side in c.robot}
    attempts = {3: 0.65, 6: 0.65, 7: 0.46}
    apertures = {}
    for i, opening in attempts.items():
        apertures[i + int(missed is not None and missed < i)] = opening
        if missed == i:
            apertures[i + 1] = opening
            if failure == "empty":
                apertures[i] = 0.05
    table = (112, 69, 42)

    def feedback(picks, label):
        index = picks - int(missed is not None and picks > missed)
        if index not in attempts:
            return
        j = jobs[index - 1]
        a = j.obj
        if label == "carry":
            if missed == picks and failure in ("table", "hidden"):
                # The arm moved but the board did not. The gripper reports
                # the same gap as a successful lift.
                rectangle(c, [-0.12, 0.09], (0.03, 0.05), 0.03)
                if failure == "hidden":
                    cv2.fillConvexPoly(c.mask, cv2.convexHull(a.contour), 255)
            else:
                rectangle(c, a.xy, (a.w + 0.022, a.l + 0.018), a.h, table, a.jaw)
        if label == "withdraw":
            if final and index == 7:
                # Register the same final crop to the approximate Replay
                # camera for every scene. Preserve all relative pixel offsets
                # between the pale ends, shadow, and released top.
                image = cv2.resize(contact_tile(name, row, 3), (640, 480))
                if failure == "unsupported":
                    # Hide the rear strip at one exposed end of the pale deck.
                    image[172:188, 258:292] = table
                y = c.pixels([CENTER], j.z + a.h)[0, 1] + registration
                c.rgb[y - 40 : y + 80, 200:440] = image[143:263, 200:440]
                c.rgb[:, :200] = image[:, :200]
                return
            if missed == picks and failure == "hidden":
                c.mask[:405] = 0
            elif missed == picks and failure == "tilt":
                rectangle(c, CENTER, (a.l, 0.013), j.z + a.h, WOOD, 0.31)
            else:
                if failure == "slip" and index == 7:
                    rectangle(c, CENTER, (0.22, 0.075), j.z, table)
                if failure == "missing" and index == 7:
                    return
                color = tuple(a.color) if j.mode == "roof" else WOOD
                center = CENTER
                if index == 7 and failure in ("along", "across"):
                    center = CENTER + ([0.020, 0] if failure == "along" else [0, 0.020])
                rectangle(c, center, (a.l, a.w), j.z + a.h, color)

    frames, steps, _ = rollout(
        c, feedback=feedback, apertures=apertures, dropped=dropped, trace=trace
    )
    return c, jobs, steps, frames // 8


# TCP positions in mm replayed on 52fb4c8 with the supplied R26 JPEGs.
# The earlier reference poses differed even before the policy changes.
# Keep the offsets introduced by the measured decks, including ep0's
# height correction and ep9's offset. An ideal centred stack would miss them.
R26_LAND_MM = [
    [
        (-92, -57, 16.19),
        (92, -57, 16.19),
        (0, -57, 40.32),
        (-58.622, -57.222, 63.19),
        (58.622, -57.222, 63.19),
        (0, -57.222, 87.32),
        (0, -57.732, 105.5),
        (0, -58.490, 124.06),
    ],
    [
        (-92, -57, 16.444),
        (92, -57, 16.444),
        (0, -57, 40.911),
        (-63.355, -62.390, 70.027),
        (54.902, -62.390, 70.027),
        (-4.226, -62.390, 100.485),
        (0, -67.810, 118.665),
        (0, -66.363, 135.225),
    ],
    [
        (-92, -57, 16.19),
        (92, -57, 16.19),
        (0, -57, 40.32),
        (-58.302, -62.094, 63.19),
        (59.371, -62.094, 63.19),
        (0.535, -62.094, 87.32),
        (0, -57.732, 105.5),
        (0, -57.444, 124.06),
    ],
    [
        (-92, -57, 16.19),
        (92, -57, 16.19),
        (0, -57, 40.32),
        (-48.087, -56.130, 63.19),
        (68.382, -56.130, 63.19),
        (10.147, -56.130, 87.32),
        (0, -56.212, 105.5),
        (0, -57.444, 124.06),
    ],
]


@pytest.mark.parametrize("row", range(4), ids=["ep1", "ep0", "ep9", "ep4"])
@pytest.mark.parametrize(
    "missed", [None, 3, 6, 7], ids=["clean", "lower", "upper", "tan"]
)
def test_r26_full_build_and_return(row, missed):
    with patch.object(tower, "_seated", wraps=tower._seated) as seated:
        c, jobs, steps, chunks = board_replay(row, missed, "table", name="r26")
    labels = [s.label for s in steps]
    assert labels.count("miss") == int(missed is not None)
    assert labels.count("pinch") == 8 + int(missed is not None)
    assert labels.count("land") == labels.count("release") == 8
    checks = [call.args[1] for call in seated.call_args_list]
    assert [j.mode for j in checks] == ["board"] * 3
    assert checks[0] is not checks[1] and checks[1] is checks[2]
    assert labels[-1] == "home" and chunks <= (100 if missed is None else 114)
    expected = np.array(R26_LAND_MM[row])
    if missed:
        # The retry lowers the pick and matching release by 1.5 mm.
        expected[missed - 1, 2] -= 1.5
    lands = [s for s in steps if s.label == "land"]
    releases = [s for s in steps if s.label == "release"]
    for i, (land, release) in enumerate(zip(lands, releases, strict=True)):
        side, (q, _) = next(iter(land.goals.items()))
        np.testing.assert_allclose(tip(c, side, q)[0] * 1000, expected[i], atol=0.01)
        np.testing.assert_allclose(release.goals[side][0], q, atol=1e-10)
        assert (land.speed, land.minimum, land.stay) == (0.024, 8, 2)
        assert (release.minimum, release.stay) == ((7, 2) if i < 6 else (8, 3))
    for step in steps:
        if step.label == "approach landing":
            assert step.speed == 0.063
        if step.label == "seat":
            assert (step.speed, step.minimum) == (0.063, 4)
        if step.label == "unload":
            assert (step.speed, step.minimum, step.stay) == (0.04, 4, 1)
    cap = next(s for s in reversed(steps) if s.label == "pinch")
    side, (q, _) = next(iter(cap.goals.items()))
    np.testing.assert_allclose(tip(c, side, q)[0][:2], jobs[-1].obj.xy, atol=0.003)
    assert side == ("right" if row == 0 else "left")


@pytest.mark.parametrize("row", range(4), ids=["ep1", "ep0", "ep9", "ep4"])
def test_r26_gap_closes_on_seated_tan_board(row):
    _, _, steps, chunks = board_replay(row, dropped=(7,), name="r26")
    labels = [s.label for s in steps]
    assert labels.count("pinch") == labels.count("release") == 8
    assert "miss" not in labels and chunks <= 100


@pytest.mark.parametrize("gap", [(), (7,)], ids=["held", "closed"])
@pytest.mark.parametrize(
    "name,row,final,occlude",
    [
        ("r27", 0, False, False),
        ("r26", 1, True, False),
        ("r26", 2, True, False),
        ("r26", 3, True, False),
        ("r27", 2, True, False),
        ("r27", 3, True, False),
        ("r27", 1, False, True),
    ],
    ids=["ep1", "ep0", "r26-ep9", "r26-ep4", "ep9", "ep4", "ep7"],
)
def test_cap_after_seated_top(name, row, final, occlude, gap):
    c, jobs, steps, chunks = board_replay(
        row, dropped=gap, name=name, final=final, occlude=occlude
    )
    labels = [s.label for s in steps]
    assert labels.count("pinch") == labels.count("release") == 8
    assert "miss" not in labels and chunks <= 112
    pinch = next(s for s in reversed(steps) if s.label == "pinch")
    side, (q, _) = next(iter(pinch.goals.items()))
    np.testing.assert_allclose(tip(c, side, q)[0][:2], jobs[-1].obj.xy, atol=0.004)
    assert side == ("right" if row == 0 else "left")
    if occlude:
        np.testing.assert_allclose(jobs[1].obj.xy, [0.296, -0.078], atol=0.004)


@pytest.mark.parametrize("gap", [(), (7,)], ids=["held", "closed"])
@pytest.mark.parametrize(
    "name,row,green,top,registration",
    [
        # Green centres in the initial 320 x 240 tile, tan centres in the
        # doubled final tile. Ep1 already has a cap and ep7 has no tower
        # in that tile, so use projected board feedback for those two.
        pytest.param("r26", 0, (254, 101), None, 0, id="r26-ep1"),
        pytest.param("r26", 1, (69, 127), (318, 185), 0, id="r26-ep0"),
        pytest.param("r26", 2, (77, 113), (321, 183), 0, id="r26-ep9"),
        pytest.param("r26", 3, (77, 116), (323, 183), 0, id="r26-ep4"),
        pytest.param("r28", 0, (254, 101), None, 0, id="r28-ep1"),
        pytest.param("r28", 1, (65, 122), None, 0, id="r28-ep7"),
        pytest.param("r28", 2, (77, 113), (324, 178), 0, id="r28-ep9"),
        pytest.param("r28", 3, (66, 117), (323, 180), 0, id="r28-ep3"),
        pytest.param("r28", 2, (77, 113), (324, 178), -3, id="ep9-shift"),
        pytest.param("r28", 3, (66, 117), (323, 180), -3, id="ep3-shift"),
        # Register the pale deck, keeping the tan board's rearward offset.
        # Ep0 already has the cap in the final view.
        pytest.param("r29", 0, (69, 127), None, 0, id="r29-ep0"),
        pytest.param("r29", 1, (66, 117), (323, 180), -7, id="r29-ep3"),
        pytest.param("r29", 2, (77, 116), (320, 183), -9, id="r29-ep4"),
    ],
)
def test_cap_route_from_rgb(name, row, green, top, registration, gap):
    trace = {}
    c, jobs, steps, chunks = board_replay(
        row,
        name=name,
        final=top is not None,
        dropped=gap,
        registration=registration,
        trace=trace,
    )
    assert trace[64][1:] == (6, 0)
    assert trace[chunks * 8] == ("complete", 0, 0)
    assert chunks <= 118
    labels = [s.label for s in steps]
    for label in ("pinch", "lift", "carry", "land", "release", "withdraw"):
        assert labels.count(label) == 8
    start = max(i for i, label in enumerate(labels) if label == "pinch")
    assert labels[start : start + 8] == [
        "pinch",
        "lift",
        "carry",
        "approach landing",
        "land",
        "unload",
        "release",
        "withdraw",
    ]
    side = "left" if green[0] < 160 else "right"
    pinch, lift, carry, _, land, unload, release, withdraw = steps[start : start + 8]
    for step in (pinch, lift, carry, land):
        assert step.goals[side][1] == 0
    xyz, _ = tip(c, side, pinch.goals[side][0])
    np.testing.assert_allclose(
        xyz[:2], c.xy(np.multiply(green, 2), 0.037 * 0.55), atol=0.004
    )
    up, _ = tip(c, side, lift.goals[side][0])
    above, _ = tip(c, side, carry.goals[side][0])
    q, opening = release.goals[side]
    p, rotation = tip(c, side, q)
    np.testing.assert_allclose(up[:2], xyz[:2], atol=0.0004)
    np.testing.assert_allclose(above[:2], p[:2], atol=0.0004)
    assert min(up[2], above[2]) > p[2] + 0.04
    assert abs(rotation[0, 1]) < 0.08
    for step in (land, unload):
        np.testing.assert_allclose(step.goals[side][0], q)
    assert 0 < unload.goals[side][1] < opening == withdraw.goals[side][1]

    # Derive the support plane independently from the seventh tool stroke.
    roof_side = "right" if side == "left" else "left"
    pick = [s for s in steps if s.label == "pinch"][6]
    seat = [s for s in steps if s.label == "land"][6]
    source = tip(c, roof_side, pick.goals[roof_side][0])[0]
    placed = tip(c, roof_side, seat.goals[roof_side][0])[0]
    assert p[2] - xyz[2] == pytest.approx(placed[2] - source[2] + 0.013, abs=0.0011)
    if top is None:
        np.testing.assert_allclose(p[:2], CENTER, atol=0.003)
    else:
        y = c.pixels([CENTER], jobs[6].z + jobs[6].obj.h)[0, 1] + registration
        uv = c.project([*p[:2], p[2] - xyz[2] - 0.002])
        np.testing.assert_allclose(uv - [0, y - 183], top, atol=2)
    if registration:
        assert np.linalg.norm(p[:2] - placed[:2]) > 0.012


@pytest.mark.parametrize("row,shift", [(1, -7), (2, -9)], ids=["ep3", "ep4"])
def test_r29_rearward_roof_needs_both_deck_ends(row, shift):
    _, _, steps, _ = board_replay(
        row, name="r29", final=True, registration=shift, failure="unsupported"
    )
    assert sum(s.label == "pinch" for s in steps) == 7


@pytest.mark.parametrize("name,row", [("r26", 1), ("r28", 0), ("r28", 3)])
def test_partial_arm_mask_preserves_cap_pick(name, row):
    c = contact_scene(name, row)
    cap = ordered(c)[-1]
    tower._refresh_top(c, cap)
    xy, jaw = cap.obj.xy.copy(), cap.obj.jaw
    x, y, w, h = cv2.boundingRect(cap.obj.contour)
    c.mask[y + h - 10 : y + h + 10, x - 5 : x + w + 5] = 255
    tower._refresh_top(c, cap)
    np.testing.assert_allclose(cap.obj.xy, xy, atol=0.001)
    assert cap.obj.jaw == pytest.approx(jaw, abs=0.02)


def test_r28_ep7_masked_support_starts_build():
    trace = {}
    _, jobs, steps, chunks = board_replay(1, name="r28", occlude=True, trace=trace)
    np.testing.assert_allclose(jobs[1].obj.xy, [0.296, -0.079], atol=0.004)
    assert trace[64][1:] == (6, 0)
    assert sum(s.label == "release" for s in steps) == 8
    assert chunks <= 118


@pytest.mark.parametrize("failure,picks", [("along", 8), ("across", 7)])
def test_cap_requires_supported_center(failure, picks):
    _, _, steps, _ = board_replay(0, failure=failure, name=None)
    assert sum(s.label == "pinch" for s in steps) == picks


@pytest.mark.parametrize("failure,picks", [(None, 8), ("missing", 7), ("slip", 7)])
def test_inconsistent_wrist_requires_clear_head_confirmation(failure, picks):
    readings = iter([(np.zeros(2), 0.0), (np.array([0.009, 0.0]), 0.0)])

    def wrist(c, side, job, z=None):
        if job.mode == "roof":
            return next(readings)

    with patch.object(tower, "_placed_pose", wrist):
        _, _, steps, chunks = board_replay(0, failure=failure, name=None)
    assert sum(s.label == "pinch" for s in steps) == picks
    assert chunks <= 112


@pytest.mark.parametrize("failure,picks", [(None, 8), ("missing", 7), ("slip", 7)])
def test_closed_landing_gap_requires_both_boards(failure, picks):
    _, _, steps, chunks = board_replay(0, failure=failure, dropped=(7,), name=None)
    labels = [s.label for s in steps]
    assert labels.count("pinch") == labels.count("release") == picks
    assert chunks <= 100


@pytest.mark.parametrize("row", range(4), ids=["ep1", "ep6", "ep9", "ep3"])
def test_r24_centered_picks_and_seated_layers(row):
    c, jobs, steps, chunks = board_replay(row)
    roof, yaw, cap, supports = R24[row]
    picks = [s for s in steps if s.label == "pinch"]
    lands = [s for s in steps if s.label == "land"]
    assert len(picks) == len(lands) == 8
    assert chunks <= 128
    targets = {2: (160, 141), 5: (160, 167), 6: roof, 7: cap}
    for i, (pick, land, job) in enumerate(zip(picks, lands, jobs)):
        side, (q, _) = next(iter(pick.goals.items()))
        p, r = tip(c, side, q)
        plane = 0.020 if i == 7 else job.obj.h
        pixel = c.project([*p[:2], plane]) / 2
        dst, rotation = tip(c, side, land.goals[side][0])
        if job.mode == "pillar":
            nearest = min(supports, key=lambda xy: np.linalg.norm(pixel - xy))
            np.testing.assert_allclose(pixel, nearest, atol=3)
            supports = [xy for xy in supports if xy != nearest]
            assert np.sign(p[0]) == np.sign(dst[0])
        else:
            np.testing.assert_allclose(pixel, targets[i], atol=2)
            if i != 7:
                axis = skills.direction(yaw if i == 6 else np.pi / 2)
                assert abs(r[:2, 1] @ axis) > 0.998
                assert abs(rotation[2, 2]) * job.obj.l < 0.001
                assert abs(rotation[2, 1]) < 0.34
            assert abs(rotation[0, 1]) < 0.04
        np.testing.assert_allclose(dst[:2], [job.dst[0], CENTER[1]], atol=0.004)
        assert dst[2] - p[2] == pytest.approx(job.z + 0.002, abs=0.006)
    assert not supports


@pytest.mark.parametrize("row", [2, 3], ids=["ep9", "ep3"])
@pytest.mark.parametrize("missed", [3, 6, 7])
@pytest.mark.parametrize("failure", ["empty", "table"])
def test_r24_repick_before_next_layer(row, missed, failure):
    c, _, steps, chunks = board_replay(row, missed, failure)
    labels = [s.label for s in steps]
    assert chunks <= 128
    assert labels.count("miss") == 1
    assert labels.count("release") == labels.count("land") == 8
    picks = [i for i, label in enumerate(labels) if label == "pinch"]
    assert len(picks) == 9
    first, retry = picks[missed - 1 : missed + 1]
    assert "miss" in labels[first:retry] and "land" not in labels[first:retry]
    assert ("carry" in labels[first:retry]) == (failure == "table")
    side, (q, _) = next(iter(steps[first].goals.items()))
    p, _ = tip(c, side, q)
    again, _ = tip(c, side, steps[retry].goals[side][0])
    np.testing.assert_allclose(again[:2], p[:2], atol=0.003)
    assert "release" in labels[retry : picks[missed + 1]]


@pytest.mark.parametrize("row", range(4), ids=["ep1", "ep6", "ep9", "ep3"])
def test_r24_final_head_has_both_middle_board_ends(row):
    c = contact_scene("r24", row)
    deck = ordered(c)[5]
    c.rgb = cv2.resize(contact_tile("r24", row, 3), (640, 480))
    z = deck.z + deck.obj.h
    # Register the approximate replay camera to the ep1 middle board.
    # The same crop and projection are used for all four final images.
    center = c.xy([320, 164], z)
    assert tower._seated(c, deck, center, 0, z) == (row == 0)


@pytest.mark.parametrize("missed,dropped", [(6, ()), (7, ()), (7, (7,))])
def test_board_reappears_after_occluded_carry(missed, dropped):
    c, _, steps, chunks = board_replay(3, missed, "hidden", dropped)
    pinches = [s for s in steps if s.label == "pinch"]
    assert len(pinches) == 9 and chunks <= 128
    side, (q, _) = next(iter(pinches[missed - 1].goals.items()))
    again = pinches[missed].goals[side][0]
    np.testing.assert_allclose(
        tip(c, side, q)[0][:2], tip(c, side, again)[0][:2], atol=0.002
    )
    assert sum(s.label == "release" for s in steps) == 9


@pytest.mark.parametrize("index", [2, 5])
def test_wrist_corrects_both_axes_and_preserves_destination_yaw(index):
    c = scene()
    job = ordered(c)[index]
    a = job.obj
    target = a.xy + [0.009, -0.004]
    desired = job.turn + a.jaw
    yaw = 0.10

    def wrist(side, xy, z, half, ppm, mask):
        rgb, valid = unseen(side, xy, z, half, ppm, mask)
        uv = len(rgb) // 2 + (target - xy) * [ppm, -ppm]
        box = cv2.boxPoints((tuple(uv), (a.l * ppm, a.w * ppm), -np.degrees(yaw)))
        cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), WOOD)
        valid.fill(255)
        return rgb, valid

    c.wrist_metric_patch = wrist
    width = tower._wrist_deck(c, "right", job)
    assert width == pytest.approx(a.w, abs=0.002)
    np.testing.assert_allclose(a.xy, target, atol=0.001)
    assert abs(np.cos(a.jaw - yaw)) < 0.01
    assert job.turn + a.jaw == pytest.approx(desired)


def test_middle_board_displaced_during_roof_release_stops_cap():
    _, _, steps, _ = board_replay(2, failure="slip")
    assert sum(s.label == "pinch" for s in steps) == 7


def test_r24_tipped_middle_board_stops_roof_and_cap():
    _, _, steps, _ = board_replay(1, 6, "tilt")
    assert sum(s.label == "pinch" for s in steps) == 6


@pytest.mark.parametrize(
    "row,center",
    [
        (0, (-0.345, -0.030)),
        (1, (-0.310, -0.060)),
        (2, (-0.347, -0.042)),
        (3, (0.253, 0.011)),
    ],
    ids=["ep1", "ep6", "ep8-left", "ep4-right"],
)
def test_r23_tan_face_and_nudged_retry(row, center):
    c = contact_scene("r23", row)
    for items in ([], proposals(c)):
        roof, cap = tower.roof_parts(c, items)
        np.testing.assert_allclose(roof.xy, center, atol=0.005)
        assert 0.035 < roof.w < 0.049 and 0.076 < roof.l < 0.096
        assert abs(np.sin(roof.jaw)) < 0.20 and cap.xy[0] * center[0] < 0

    # Project a measured tan colour on a wood background that also passes
    # the old RGB ratio test. The raw pickup wrist is absent from the sheet.
    source = np.array(center) + [0.006, -0.004]
    shifted = source + [-0.017, 0.009]
    moved = False

    def feedback(picks, label):
        nonlocal moved
        if picks == 7 and label == "miss":
            moved = True

    def wrist(side, xy, plane, half, ppm, mask):
        rgb, valid = unseen(side, xy, plane, half, ppm, mask)
        if half != 0.079 or np.linalg.norm(xy - source) > 0.04:
            return rgb, valid
        assert plane == pytest.approx(0.013)
        rgb[:] = (185, 139, 115)
        target, yaw = (shifted, -0.20) if moved else (source, 0.15)
        uv = len(rgb) // 2 + (target - xy) * [ppm, -ppm]
        box = cv2.boxPoints((tuple(uv), (40, 82), -np.rad2deg(yaw)))
        cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), tuple(roof.color))
        valid.fill(255)
        return rgb, valid

    c.wrist_metric_patch = wrist
    frames, steps, _ = rollout(c, feedback=feedback, apertures={7: 0.05, 8: 0.45})
    assert moved and frames <= 1050
    labels = [s.label for s in steps]
    assert labels.count("miss") == 1 and labels.count("release") == 8
    touches = [i for i, label in enumerate(labels) if label == "touch"]
    assert len(touches) == 9
    for i, target, yaw, z in zip(
        touches[6:8], (source, shifted), (0.15, -0.20), (0.0095, 0.008)
    ):
        side, (q, g) = next(iter(steps[i].goals.items()))
        assert side == ("left" if center[0] < 0 else "right")
        assert g * 0.088 >= 0.050
        assert labels[i + 1] == "pinch"
        np.testing.assert_allclose(steps[i + 1].goals[side][0], q)
        p, r = tip(c, side, q)
        np.testing.assert_allclose(p[:2], target, atol=0.001)
        assert p[2] == pytest.approx(z, abs=0.0001)
        assert abs(r[:2, 1] @ skills.direction(yaw)) > 0.998
    # The cap can start only after the recovered board has landed.
    assert "carry" not in labels[touches[6] : touches[7]]
    assert "release" in labels[touches[7] : touches[8]]
    assert next(iter(steps[touches[8]].goals)) != side
    release = [s for s in steps if s.label == "release"][6]
    p, r = tip(c, side, release.goals[side][0])
    np.testing.assert_allclose(p[:2], CENTER, atol=0.001)
    assert abs(r[0, 1]) < 0.01


def test_r23_ep1_visible_board_in_left_wrist():
    # LW 35% shows the whole board beside a pillar, before the actual pick.
    # Check image segmentation alone since this tile has no wrist calibration.
    rgb = contact_tile("r23", 0, 4)
    mask = np.uint8(tower._tan(rgb))
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    center, dims, _ = cv2.minAreaRect(max(outlines, key=cv2.contourArea))
    np.testing.assert_allclose(center, [168, 122], atol=3)
    np.testing.assert_allclose(sorted(dims), [34, 64], atol=4)


@pytest.mark.parametrize(
    "row,still_present", [(0, False), (1, True), (2, True), (3, False)]
)
def test_r23_source_at_end_of_episode(row, still_present):
    c = contact_scene("r23", row)
    roof, _ = tower.roof_parts(c, [])
    c.rgb = cv2.resize(contact_tile("r23", row, 3), (640, 480))
    face = tower._tan_face(c, roof, roof.xy, roof.h)
    assert (face is not None) == still_present


@pytest.mark.parametrize("gap", [0.0, 0.05, 1.0])
def test_double_roof_miss_cancels_cap(gap):
    frames, steps, _ = rollout(scene(), apertures={7: gap, 8: gap})
    labels = [s.label for s in steps]
    assert frames <= 1050 and labels.count("miss") == 2
    assert labels.count("pinch") == 8
    assert labels.count("carry") == labels.count("release") == 6


def test_lost_roof_withdraws_before_stopping():
    _, steps, _ = rollout(scene(), dropped=(7,))
    labels = [s.label for s in steps]
    assert labels.count("pinch") == 7
    assert labels[-5:] == ["land", "unload", "release", "withdraw", "home"]


def test_r23_ep6_reacquire_after_table_grain_proposal():
    c = contact_scene("r23", 1)
    roof = ordered(c)[-2]
    intended = roof.obj.jaw + roof.turn
    roof.obj.xy = np.array([-0.239, 0.070])
    roof.obj.w, roof.obj.l = 0.028, 0.103
    roof.obj.jaw = 1.51
    roof.turn = intended - roof.obj.jaw
    tower._refresh_top(c, roof)
    np.testing.assert_allclose(roof.obj.xy, [-0.310, -0.060], atol=0.005)
    assert abs(np.sin(roof.obj.jaw)) < 0.20
    assert roof.obj.jaw + roof.turn == pytest.approx(intended)


@pytest.mark.parametrize("masked", [False, True])
def test_r23_ep6_carry_and_seat_over_two_released_faces(masked):
    c = contact_scene("r23", 1)
    board = ordered(c)[2]
    center = CENTER + [0.005, -0.004]
    yaw = 0.035
    axis = skills.direction(yaw)
    faces = {side: center + sign * 0.092 * axis for side, sign in zip(c.robot, (-1, 1))}
    c.wrists = {
        side: SimpleNamespace(org=np.array([*xy, 0.18])) for side, xy in faces.items()
    }

    def wrist(side, xy, plane, half, ppm, mask):
        rgb, valid = unseen(side, xy, plane, half, ppm, mask)
        if half == 0.077 and abs(plane - board.z) < 0.001:
            uv = len(rgb) // 2 + (faces[side] - xy) * [ppm, -ppm]
            box = cv2.boxPoints((tuple(uv), (30, 50), -np.rad2deg(yaw)))
            cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), (240, 240, 240))
            valid.fill(255)
        return rgb, valid

    def feedback(picks, label):
        if picks == 2 and label == "withdraw":
            for xy in faces.values():
                rectangle(c, xy, (0.030, 0.050), board.z, angle=yaw)
            if masked:
                c.mask[:, 320:] = 255

    c.wrist_metric_patch = wrist
    _, steps, samples = rollout(c, feedback=feedback, apertures={3: 0.63, 6: 0.63})
    land = [s for s in steps if s.label == "land"][2]
    side, (q, _) = next(iter(land.goals.items()))
    p, r = tip(c, side, q)
    np.testing.assert_allclose(p[:2], center, atol=0.0015)
    assert abs(r[:2, 1] @ axis) < 0.012
    assert abs(r[2, 2]) * board.obj.l < 0.001  # long ends level
    picks = 0
    previous = last = None
    for label, state in samples:
        if label == "pinch" and previous != label:
            picks += 1
        previous = label
        if picks in (3, 6):
            point, _ = tip(c, side, state[side + "_arm_joint_state"])
            if label == "carry":
                assert np.linalg.norm(point - last) < 0.031
            if picks == 3 and label in ("approach landing", "seat", "land"):
                np.testing.assert_allclose(point[:2], center, atol=0.002)
            last = point


@pytest.mark.parametrize(
    "row,x,yaw",
    [(3, -0.300, -0.20), (2, 0.248, 0.04), (0, 0.321, -0.07), (None, 0.34, 0.12)],
    ids=["ep0", "ep8", "ep2", "synthetic"],
)
def test_r19_cap_flat_faces_and_nudged_retry(row, x, yaw):
    c = contact_scene("r19", row) if row is not None else scene()
    cap = ordered(c)[-1]
    assert abs(cap.obj.xy[0] - x) < 0.008
    assert abs(np.sin(cap.obj.jaw - yaw - np.pi / 2)) < 0.30
    start = cap.obj.xy + [0.004, 0.006]
    nudged = start + [np.sign(x) * 0.020, -0.004]
    moved = False

    def feedback(picks, label):
        nonlocal moved
        if picks == 8 and label == "miss":
            moved = True
            c.rgb[:] = (112, 69, 42)
            rectangle(c, nudged, (0.044, 0.040), 0.020, (125, 184, 35), yaw)

    def wrist(side, xy, plane, half, ppm, mask):
        rgb, valid = unseen(side, xy, plane, half, ppm, mask)
        if half != 0.079 or np.linalg.norm(xy - start) > 0.05:
            return rgb, valid
        # Project all six prism vertices from a laterally offset wrist.
        # Its two triangular ends are separated along the local Y axis.
        center = nudged if moved else start
        angle = yaw + (0.11 if moved else 0)
        axis = skills.direction(angle)
        normal = skills.direction(angle + np.pi / 2)
        org = xy + 0.051 * axis
        vertices = []
        for end in (-0.020, 0.020):
            for dx, z in [(-0.022, 0), (0.022, 0), (0, 0.037)]:
                point = center + dx * axis + end * normal
                projected = org + (point - org) * (0.161 - plane) / (0.161 - z)
                vertices.append(len(rgb) // 2 + (projected - xy) * [ppm, -ppm])
        hull = cv2.convexHull(np.int32(np.rint(vertices)))
        cv2.fillConvexPoly(rgb, hull, (125, 184, 35))
        valid.fill(255)
        return rgb, valid

    c.wrist_metric_patch = wrist
    frames, steps, _ = rollout(c, empty=(8,), feedback=feedback)
    assert moved and frames < 1060
    assert [s.label for s in steps].count("carry") == 8
    pinches = [s for s in steps if s.label == "pinch"]
    assert len(pinches) == 9
    for s, center, angle in zip(pinches[-2:], (start, nudged), (yaw, yaw + 0.11)):
        side, (q, _) = next(iter(s.goals.items()))
        p, r = tip(c, side, q)
        assert np.linalg.norm(p[:2] - center) < 0.002
        assert 0.010 <= p[2] <= 0.015
        assert abs(r[:2, 1] @ skills.direction(angle)) < 0.035
    carry = [s for s in steps if s.label == "carry"][-1]
    assert tip(c, side, carry.goals[side][0])[0][2] > cap.z + 0.070
    land = [s for s in steps if s.label == "land"][-1]
    p, r = tip(c, side, land.goals[side][0])
    np.testing.assert_allclose(p[:2], CENTER, atol=0.001)
    assert abs(r[0, 1]) < 0.01


def test_r19_ep8_tan_top_and_empty_seventh_pick():
    c = contact_scene("r19", 2)
    roof = ordered(c)[-2]
    np.testing.assert_allclose([roof.obj.w, roof.obj.l], [0.040, 0.083], atol=0.004)
    assert abs(np.sin(roof.obj.jaw - 0.10)) < 0.04
    moved = np.array([-0.328, -0.039])

    def feedback(picks, label):
        if picks == 7 and label == "miss":
            c.rgb[:] = (112, 69, 42)
            rectangle(c, moved, (0.040, 0.082), 0.013, (218, 191, 148), 0.18)

    _, steps, _ = rollout(c, empty=(7,), feedback=feedback)
    pinches = [s for s in steps if s.label == "pinch"]
    assert len(pinches) == 9
    side, (q, _) = next(iter(pinches[7].goals.items()))
    p, r = tip(c, side, q)
    assert np.linalg.norm(p[:2] - moved) < 0.002
    assert abs(r[:2, 1] @ skills.direction(0.18)) > 0.998
    assert len([s for s in steps if s.label == "release"]) == 8


def test_r19_ep1_clear_deck_ends_and_descend_over_both_supports():
    c = contact_scene("r19", 1)
    jobs = ordered(c)
    _, steps, samples = rollout(c)
    picks = [s for s in steps if s.label == "pinch"]
    # The originally scheduled upper picks would close through both ends.
    board = jobs[2]
    board.dst[1] = CENTER[1]

    def intersects(xy, axis):
        fingers = xy + np.array([[-0.049], [0.049]]) * axis
        half = np.array([board.obj.l, board.obj.w]) / 2
        return np.any(np.all(abs(fingers - board.dst) < half, axis=1))

    for i in (3, 4):
        j = jobs[i]
        assert intersects(j.obj.xy, skills.direction(j.obj.jaw))
        side, (q, _) = next(iter(picks[i].goals.items()))
        p, r = tip(c, side, q)
        assert not intersects(p[:2], r[:2, 1])
        np.testing.assert_allclose(p[:2], jobs[i - 3].obj.xy, atol=0.001)

    starts = [
        i
        for i, (label, _) in enumerate(samples)
        if label == "approach landing" and samples[i - 1][0] == "carry"
    ][2:6:3]
    assert len(starts) == 2
    for i, start in zip((2, 5), starts):
        j = jobs[i]
        side, (q, _) = next(iter(picks[i].goals.items()))
        p, r = tip(c, side, q)
        corners = CORNERS * [j.obj.l, j.obj.w, j.obj.h] / 2
        local = (corners + [*j.obj.xy, j.obj.h / 2] - p) @ r
        key = side + "_arm_joint_state"
        above, rotation = tip(c, side, samples[start - 1][1][key])
        carried = local @ rotation.T + above
        assert carried[:, 2].min() >= j.z + 0.050
        np.testing.assert_allclose(carried[:4, 2], carried[4:, 2], atol=0.0005)
        last = above[2]
        unload = None
        for label, state in samples[start:]:
            if label == "release":
                break
            point, r = tip(c, side, state[key])
            if unload is None and state[side + "_ee_joint_state"][0] >= 0.35 - 1e-6:
                unload = (local @ r.T + point)[:, 2].min() - j.z
            assert np.linalg.norm(point[:2] - j.dst) < 0.001
            np.testing.assert_allclose(r, rotation, atol=0.001)
            assert point[2] <= last + 1e-8
            last = point[2]
        assert -0.001 < unload < 0.005


@pytest.mark.parametrize("dz", [-0.005, 0.005])
def test_board_follows_measured_support_pair_before_carry(dz):
    c = scene()
    a = agent(c)
    lower, left, right, *rest = skills.tower(c, proposals(c))
    a.jobs.extend([left, right, *rest])
    board = lower.board
    center = CENTER + [0.006, -0.004]
    yaw = 0.055
    height = board.z + dz
    positions = {}
    c.wrists = {}
    for side, support in zip(c.robot, (left, right)):
        positions[side] = center + support.dst[0] * skills.direction(yaw)
        org = np.array([support.dst[0], CENTER[1], 0.18]) + [0.048, 0.03, 0]
        c.wrists[side] = SimpleNamespace(org=org)

    def wrist(side, xy, plane, half, ppm, mask):
        rgb, valid = unseen(side, xy, plane, half, ppm, mask)
        if half == 0.077:
            org = c.wrists[side].org
            scale = (org[2] - plane) / (org[2] - height)
            apparent = org[:2] + scale * (positions[side] - org[:2])
            uv = len(rgb) // 2 + (apparent - xy) * [ppm, -ppm]
            box = cv2.boxPoints((tuple(uv), (30 * scale, 50 * scale), -np.degrees(yaw)))
            cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), (245, 245, 245))
            valid.fill(255)
        return rgb, valid

    c.wrist_metric_patch = wrist
    for step in tower.transfer(a, lower):
        if step is None:
            continue
        list(motion.interpolate(a.hold, step))
        side = a.last
        if step.label == "withdraw":
            rectangle(c, positions[side], (0.03, 0.05), height, angle=yaw)
        if step.label == "hover" and board.side:
            # The forearm covers the support pair from the board source.
            c.mask.fill(255)
        if step.label == "land" and board.side:
            p, r = tip(c, side, step.goals[side][0])
            np.testing.assert_allclose(p[:2], center, atol=0.0015)
            depth = motion._grasp(board, side, c, False)[2]
            assert p[2] - depth == pytest.approx(height + 0.002, abs=0.0015)
            assert abs(r[:2, 1] @ skills.direction(yaw)) < 0.015
            return
    pytest.fail("Missing board landing")


def test_single_visible_support_cannot_retarget_board():
    c = scene()
    left, right, board = ordered(c)[:3]
    z = board.z
    rectangle(c, left.dst + [0.008, 0.005], (0.03, 0.05), z)
    tower._align_board(c, board, [(left, None), (right, None)])
    np.testing.assert_allclose(board.dst, PLANNED)
    assert board.z == z and abs(board.turn) < 0.001


def test_both_pillar_pairs_clear_before_changing_pitch():
    c = scene()
    jobs = ordered(c)
    _, steps, samples = rollout(c)
    releases = [s for s in steps if s.label == "release"]
    starts = [
        i
        for i, (label, _) in enumerate(samples)
        if label == "lift clear" and samples[i - 1][0] == "release"
    ]
    for pair in (0, 3):
        positions = []
        for index in (pair, pair + 1):
            j = jobs[index]
            side, (q, opening) = next(iter(releases[index].goals.items()))
            p, rotation = tip(c, side, q)
            positions.append(p[:2])
            assert opening == 1
            depth = motion._grasp(j, side, c, False)[2]
            assert p[2] - depth == pytest.approx(j.z + 0.002, abs=1e-6)
            last = p[2]
            for label, state in samples[starts[index] :]:
                if label != "lift clear":
                    break
                xyz, r = tip(c, side, state[side + "_arm_joint_state"])
                assert state[side + "_ee_joint_state"][0] == 1
                assert np.linalg.norm(xyz[:2] - p[:2]) < 0.0007
                assert xyz[2] >= last
                np.testing.assert_allclose(r, rotation, atol=0.001)
                last = xyz[2]
            assert last > j.z + j.obj.h + 0.012
        np.testing.assert_allclose(np.mean(positions, axis=0), CENTER, atol=1e-6)
        np.testing.assert_allclose(np.array(positions)[:, 1], CENTER[1], atol=1e-6)
        assert positions[0][0] < 0 < positions[1][0]


@pytest.mark.parametrize("shift", [(0.008, 0), (0, -0.008), (0, 0)])
def test_live_roof_controls_cap_landing(shift):
    c = scene()
    tan = (204, 161, 101)
    source = np.array([-0.34, -0.025])
    angle = 0.32
    c.rgb[:, :150] = (112, 69, 42)
    rectangle(c, source, (0.030, 0.090), 0.013, tan, angle)
    jobs = ordered(c)
    roof, cap = jobs[-2:]
    deck = CENTER + [0.008, -0.005]
    z = roof.z + 0.006
    placed = deck + shift

    def feedback(picks, label):
        if picks == 6 and label == "clear view":
            rectangle(c, jobs[5].obj.xy, (0.22, 0.07), 0.014, (112, 69, 42))
            rectangle(c, deck, (0.20, 0.056), z, WOOD, 0.07)
        if picks == 7 and label == "withdraw":
            rectangle(c, source, (0.04, 0.10), 0.013, (112, 69, 42), angle)
            rectangle(c, placed, (0.090, 0.030), z + roof.obj.h, tan, 0.12)

    frames, steps, _ = rollout(c, feedback=feedback)
    assert frames <= 880
    assert sum(s.label == "pinch" for s in steps) == 8
    assert sum(s.label == "release" for s in steps) == 8
    pinch = [s for s in steps if s.label == "pinch"][6]
    side, (q, _) = next(iter(pinch.goals.items()))
    xyz, rotation = tip(c, side, q)
    assert np.linalg.norm(xyz[:2] - source) < 0.002
    assert abs(rotation[:2, 1] @ skills.direction(angle)) > 0.998
    for i, (j, target, yaw) in enumerate(((roof, deck, 0.07), (cap, placed, 0.12)), 6):
        k = [k for k, s in enumerate(steps) if s.label == "land"][i]
        land, unload, release, withdraw = steps[k : k + 4]
        assert land.stay >= 2 and land.minimum >= 8
        assert unload.label == "unload" and unload.minimum >= 4
        assert release.label == "release" and release.minimum >= 7
        side, (q, _) = next(iter(land.goals.items()))
        p, rotation = tip(c, side, q)
        assert np.linalg.norm(p[:2] - target) < 0.002
        assert abs(rotation[:2, 1] @ skills.direction(yaw)) < 0.025
        depth = xyz[2] if j.mode == "roof" else motion._grasp(j, side, c, False)[2]
        plane = z if i == 6 else z + roof.obj.h
        assert p[2] - depth == pytest.approx(plane + 0.002, abs=0.002)
        for step in (unload, release):
            np.testing.assert_allclose(step.goals[side][0], q)
        assert 0 < unload.goals[side][1] < release.goals[side][1]
        above, r = tip(c, side, withdraw.goals[side][0])
        np.testing.assert_allclose(above[:2], p[:2], atol=1e-6)
        np.testing.assert_allclose(r, rotation, atol=1e-6)
        assert above[2] - p[2] >= j.obj.h - 1e-6


@pytest.mark.parametrize("height_error", [-0.005, 0.005])
def test_roof_height_from_head_and_wrist_parallax(height_error):
    c = scene()
    roof, cap = ordered(c)[-2:]
    a = agent(c)
    a.jobs.append(cap)
    expected = roof.z + roof.obj.h
    actual = expected + height_error
    center = PLANNED + [0.008, 0]
    org = np.array([0.055, -0.04, 0.21])
    c.wrists = {"left": SimpleNamespace(org=org)}

    def wrist_patch(side, xy, plane, half, ppm, mask):
        rgb, valid = unseen(side, xy, plane, half, ppm, mask)
        if half == 0.077:
            # Project a stationary face to the controller's assumed plane.
            assert plane == pytest.approx(expected)
            scale = (org[2] - plane) / (org[2] - actual)
            apparent = org[:2] + scale * (center - org[:2])
            uv = len(rgb) // 2 + (apparent - xy) * [ppm, -ppm]
            box = cv2.boxPoints((tuple(uv), (90 * scale, 44 * scale), -4.6))
            cv2.fillConvexPoly(rgb, np.int32(np.rint(box)), (204, 161, 101))
            valid.fill(255)
        return rgb, valid

    c.wrist_metric_patch = wrist_patch
    for step in tower.transfer(a, roof):
        if step is None:
            continue
        list(motion.interpolate(a.hold, step))
        if step.label == "home":
            rectangle(c, roof.obj.xy, (0.06, 0.11), 0.013, (112, 69, 42))
            rectangle(c, center, (0.09, 0.044), actual, (204, 161, 101), 0.08)
    assert np.linalg.norm(cap.dst - center) < 0.002
    assert abs(cap.z - actual) < 0.001


@pytest.mark.parametrize("empty,releases", [((3,), 8), ((3, 4), 2), ((4, 5), 3)])
def test_empty_grasp_retries_before_carry(empty, releases):
    frames, steps, _ = rollout(scene(), empty)
    labels = [s.label for s in steps]
    assert labels.count("miss") == len(empty)
    assert labels.count("release") == releases
    assert labels.count("carry") == releases
    for i in (i for i, label in enumerate(labels) if label == "miss"):
        assert labels[i - 1] == "lift"
        j = i + 1
        while labels[j] == "transit":
            assert all(g == 1 for _, g in steps[j].goals.values())
            j += 1
        assert labels[j] in ("hover", "home")
    assert frames < 1060


@pytest.mark.parametrize("axis", [0, 1])
def test_staggered_neighbors(axis):
    c = Replay()
    # Cutting only the longer dimension loses the side-by-side case here.
    centers = [
        [-0.28, 0],
        [-0.16, 0],
        [0.20, 0],
        [0.23, 0.024] if axis == 0 else [0.218, 0.05],
    ]
    for xy in centers:
        rectangle(c, xy, (0.03, 0.05), 0.03)
    found = tower.supports(c, [], [])
    assert len(found) == 4
    for xy in centers:
        assert min(np.linalg.norm(a.xy - xy) for a in found) < 0.006


@pytest.mark.parametrize("wrist", [True, False])
def test_measure_shifted_lower_deck_before_upper_layer(wrist):
    c = scene()
    jobs = skills.tower(c, proposals(c))
    lower, _, _, upper, left, right, _, _ = jobs
    a = agent(c)
    a.jobs.extend(jobs[1:])
    center = CENTER + [0.008, -0.005]
    z = lower.board.z + lower.board.obj.h + 0.008
    yaw = 0 if wrist else 0.07
    if wrist:
        c.wrists = {"right": SimpleNamespace(org=np.array([0, 0, 0.211]))}

        def wrist_patch(side, xy, plane, half, ppm, mask):
            rgb, valid = unseen(side, xy, plane, half, ppm, mask)
            if half == 0.078:
                source = xy[1] < -0.1
                scale = (0.211 - plane) / (0.211 - (0.014 if source else z))
                rows = np.arange(len(rgb)) - len(rgb) // 2
                rgb[abs(rows - scale * (0 if source else 5)) < scale * 28] = WOOD
                valid.fill(255)
            return rgb, valid

        c.wrist_metric_patch = wrist_patch

    for step in tower.transfer(a, lower):
        if step is None:
            continue
        if step.label == "clear view":
            c.rgb[:] = (112, 69, 42)
            rectangle(c, center, (0.30, 0.056), z, WOOD, yaw)
        list(motion.interpolate(a.hold, step))
    np.testing.assert_allclose((left.dst + right.dst) / 2, center, atol=0.002)
    np.testing.assert_allclose(upper.board.dst, center, atol=0.002)
    assert abs(left.z - z) < 0.003 and left.z == right.z
    assert upper.board.z == pytest.approx(left.z + left.obj.h + 0.006)
    dx, dy = right.dst - left.dst
    assert abs(np.arctan2(dy, dx) - yaw) < 0.015
    assert abs(upper.board.turn - yaw) < 0.015


@pytest.mark.parametrize(
    "text,handler",
    [
        ("stack the blocks", "stack"),
        ("pour water", "vessels"),
        ("align three blocks", "alignment"),
        ("pack into the box", "pack"),
        ("largest number", "numbers"),
        ("move the object", "tasks"),
    ],
)
def test_other_skills_bypass_tower(text, handler):
    with (
        patch.object(skills, "tower", side_effect=AssertionError),
        patch.object(skills, handler, return_value=[]) as dispatch,
    ):
        assert skills.plan(None, [], text) == []
        dispatch.assert_called_once()
