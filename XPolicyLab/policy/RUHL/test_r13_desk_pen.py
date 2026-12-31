"""Round 18 RGB and FK probes. Apertures are scripted, contacts are not simulated.

R13 head replay predicted Kong starts 6, 1, 1. The visible face runs
matching the discards start at 6, 3, 0. The old plan also rolled the
clock across the wrist stop and tried to move an already upright cup.
These tests isolate face registration, loaded rotation, reachable grasps
and changes in the next observation after apparent success.

Experiment rule to retest when a refinement changes nothing: project the
target through the actual capture pose and check whether both edges are
in view before tuning matching thresholds. This tests camera coverage,
not contact stability or score.

Live desk runs showed that a nonempty pinch can still leave an upright
figure beside the stand. If a grasp passes the lift check but the item
misses its mark, compare the visible foot at landing against the target
before retuning pickup. This check needs a visible rim and a known
support plane. It cannot distinguish tilt from slip on its own.
"""

import cv2
import numpy as np
import pytest

from . import desk_sort as desk
from . import pens
from .arm import TIP, chain
from .eyes import Camera
from .motion import clear_view, reset
from .test_hl_c import SCOUTS, run, scene


def trace(agent, program, observe=None):
    moves = []

    def record():
        for step in program:
            if step is not None:
                moves.append(step)
            yield step
        yield reset(agent)

    _, n = run(agent, record(), observe)
    for key, value in agent.home.items():
        np.testing.assert_allclose(agent.hold[key], value)
    return moves, n


def tip(c, step, side=None, length=TIP):
    side = side or next(iter(step.goals))
    p, r = chain(step.goals[side][0], c.robot[side])[-1]
    return p + length * r[:, 0] - [0, 0, c.z], r


def select(moves, label):
    return [s for s in moves if s.label == label]


def position(moves, target):
    return next(i for i, step in enumerate(moves) if step is target)


def execute(agent, fn):
    yield clear_view(agent)
    yield None
    yield from fn(agent, agent.camera)


def replay(task, row, col=0):
    name = "r13_" + task + "_hw"
    if not (SCOUTS / (name + ".jpg")).exists():
        pytest.skip("Optional Round 13 local montage")
    return scene(row, name, col)


def check_desk(agent, c):
    # Compute expected targets under the same parked-arm mask as the policy.
    _, start = run(agent, iter([clear_view(agent), None]))
    jobs, board = desk.desk_scene(c)
    clock, mouse, figure = jobs
    assert board.l > 0.24 and figure.mode == "figure"
    assert clock.dst[0] < -0.24 and clock.z >= 0.16
    assert mouse.dst[0] > 0.25
    assert -0.24 < figure.dst[0] < -0.06 and figure.dst[1] > 0.04
    dst = desk.frame_center(c, board)
    moves, n = trace(agent, desk.organize_table(agent, c))
    assert n + start <= 880
    assert select(moves, "inspect mouse")
    assert tip(c, select(moves, "lift clear")[0])[0][2] >= 0.24
    assert figure.z == 0.006  # gray square beside the cabinet
    np.testing.assert_allclose(
        c.project([*figure.dst, c.z + figure.z]) / 2, [130, 86], atol=3
    )
    rise = tip(c, select(moves, "rise")[0])[0]
    np.testing.assert_allclose(rise[:2], figure.dst, atol=0.002)
    assert select(moves, "release")[-1].minimum >= 9
    releases = select(moves, "release")
    grasps = select(moves, "pinch")
    assert len(releases) == len(grasps) == 3
    for job, grasp, drop in zip(jobs, grasps, releases):
        p, r = tip(c, grasp)
        q, u = tip(c, drop)
        np.testing.assert_allclose(p[:2], job.obj.xy, atol=0.014)
        np.testing.assert_allclose(q[:2], job.dst, atol=0.014)
        assert abs(q[2] - p[2] - job.z) < 0.010
        if job is mouse:
            assert abs(u[1, 1]) < 0.01
            np.testing.assert_allclose(u @ r.T @ [0, 0, 1], [0, 0, 1], atol=0.002)
        else:
            np.testing.assert_allclose(u, r, atol=0.001)
            loaded = moves[position(moves, grasp) : position(moves, drop) + 1]
            joints = np.array([st.goals["left"][0] for st in loaded])
            assert np.max(abs(np.diff(joints[:, 5]))) < np.pi / 2
    fence = select(moves, "keyboard fence")[-2]
    left, right = [tip(c, fence, s)[0] for s in c.robot]
    np.testing.assert_allclose(
        (left + right)[:2] / 2, dst - [0, board.w / 2 + 0.010], atol=0.002
    )


@pytest.mark.parametrize("shell", [(239, 239, 236), (64, 64, 64), (230, 30, 38)])
def test_desk_shell_and_green_figure(shell):
    agent, c = scene(0, "r5_lh_prec")
    clock, mouse, _ = desk.desk_scene(c)[0]
    cv2.drawContours(c.rgb, [clock.obj.contour], -1, (241, 238, 228), -1)
    cv2.drawContours(c.rgb, [mouse.obj.contour], -1, shell, -1)
    cv2.ellipse(c.rgb, (100, 232), (48, 24), 0, 0, 360, (87, 164, 46), -1)
    jobs, _ = desk.desk_scene(c)
    assert jobs[-1].obj.h > 0.17
    assert np.linalg.norm(jobs[1].obj.xy - mouse.obj.xy) < 0.022
    check_desk(agent, c)


@pytest.mark.parametrize("row", range(3))
def test_desk_montage(row):
    a, c = replay("organize_table", row)
    jobs, board = desk.desk_scene(c)
    clock, mouse, figure = jobs
    assert figure.obj.xy[0] < -0.30
    if row in (0, 2):
        assert mouse.obj.color.mean() < 115
    if row == 2:
        assert clock.obj.xy[0] < board.xy[0] - board.l / 2
        assert clock.obj.xy[1] < -0.07
    check_desk(a, c)


@pytest.mark.parametrize("height", [0.006, 0.025])
def test_near_arc_finds_displaced_foot(height):
    _, c = scene()
    foot = np.array([-0.37, -0.13])
    prior = foot + [0.017, 0.024]
    theta = np.linspace(0, 2 * np.pi, 80)
    xy = foot + 0.042 * np.column_stack((np.cos(theta), np.sin(theta)))
    rim = np.rint(
        c.project(np.column_stack((xy, np.full(len(xy), c.z + height))))
    ).astype(np.int32)
    c.rgb[:] = (152, 94, 68)
    assert desk.disk_center(c, prior)[1] == 0
    cv2.fillConvexPoly(c.rgb, rim, (40, 30, 26))
    # A leg hides the far rim and pulls the silhouette centroid away.
    cv2.line(
        c.rgb, tuple(rim.mean(0).astype(int)), tuple(rim.min(0) - 25), (40, 30, 26), 11
    )
    center, score = desk.disk_center(c, prior, reach=0.042, height=height)
    assert score > 0.52
    np.testing.assert_allclose(center, foot, atol=0.006)


@pytest.mark.parametrize("bearing", [-2.88, -2.97])
def test_fallen_plant_clears_drawer(bearing):
    """Check the swept path, including the bow between joint targets."""
    from .motion import interpolate

    agent, c = scene()
    source = np.array([-0.43, -0.18])
    stand = np.array([-0.145, 0.193])
    carrying = False
    for step in desk.raise_plant(agent, source, bearing, stand):
        if step is None:
            continue
        if step.label == "pinch pot":
            carrying = True
        if step.label == "free pot":
            assert carrying
            foot = tip(c, step)[0][:2] - [0, 0.021]
            np.testing.assert_allclose(foot, stand, atol=0.001)
            return
        for _ in interpolate(agent.hold, step):
            if carrying:
                q = agent.hold["left_arm_joint_state"]
                p, r = chain(q, c.robot["left"])[-1]
                x, y, z = p + TIP * r[:, 0] - [0, 0, c.z]
                assert x > -0.214 or y < 0.04 or z > 0.286
    pytest.fail("No reachable placement")


def test_loops_keep_their_bin_next_to_a_tipped_car():
    _, c = scene(2, "r5_lh_prec")
    bins, _ = desk.basket_scene(c)
    c.rgb[215:] = (142, 81, 52)
    cv2.circle(c.rgb, (180, 260), 13, (55, 102, 45), 4)
    cv2.circle(c.rgb, (183, 251), 6, (178, 172, 171), -1)
    cv2.circle(c.rgb, (245, 260), 12, (42, 39, 38), 4)
    cv2.rectangle(c.rgb, (300, 248), (330, 268), (33, 32, 29), -1)
    cv2.rectangle(c.rgb, (305, 250), (325, 265), (42, 116, 119), -1)
    _, items = desk.basket_scene(c, bins)
    toys, pens, watches = desk.categories(c, bins, items)
    assert not pens and len(watches) == 2
    assert len(toys) == 1 and toys[0].xy[0] > -0.06


@pytest.mark.parametrize("mirror", [False, True])
def test_plush_and_cars_use_separate_baskets(mirror):
    agent, c = scene(2, "r5_lh_prec")
    bins, _ = desk.basket_scene(c)
    c.rgb[215:] = (142, 81, 52)
    cv2.ellipse(c.rgb, (181, 271), (15, 26), 0, 0, 360, (70, 61, 55), -1)
    cv2.circle(c.rgb, (181, 260), 12, (246, 225, 210), -1)
    cv2.rectangle(c.rgb, (245, 239), (309, 246), (235, 232, 230), -1)
    for x in (343, 412):
        cv2.rectangle(c.rgb, (x, 257), (x + 43, 277), (198, 23, 27), -1)
        cv2.rectangle(c.rgb, (x + 10, 259), (x + 24, 274), (64, 61, 58), -1)
        cv2.rectangle(c.rgb, (x + 4, 256), (x + 13, 260), (240, 226, 225), -1)
    if mirror:
        c.rgb[215:] = c.rgb[215:, ::-1].copy()
    _, items = desk.basket_scene(c, bins)
    groups = desk.categories(c, bins, items)
    assert list(map(len, groups)) == [1, 1, 2]
    assert all(desk.vehicle(c, obj) for obj in groups[2])
    # Mirroring the loose objects should reverse the outside baskets
    # without changing the recognized groups or adding a handoff.
    agent.aperture = lambda _: 0.35
    moves, _ = trace(agent, execute(agent, desk.classify_objects))
    assert not select(moves, "stage")
    drops = select(moves, "release")
    assert len(drops) == 4
    for release, i in zip(drops, (0, 1, 2, 2)):
        basket = bins[2 - i if mirror else i]
        assert np.linalg.norm(tip(c, release)[0][:2] - basket.xy) < 0.065


def test_six_object_routes_and_slip():
    agent, c = scene(2, "r5_lh_prec")
    bins, _ = desk.basket_scene(c)
    start = max(
        cv2.boundingRect(b.contour)[1] + cv2.boundingRect(b.contour)[3] for b in bins
    )
    c.rgb[start:] = (142, 81, 52)
    # Yellow car, two-tone doll, two different pens and two plugs.
    cv2.rectangle(c.rgb, (154, 243), (196, 265), (241, 202, 31), -1)
    cv2.ellipse(c.rgb, (231, 280), (15, 27), 0, 0, 360, (69, 63, 59), -1)
    cv2.circle(c.rgb, (231, 267), 10, (240, 224, 206), -1)
    cv2.rectangle(c.rgb, (269, 238), (329, 244), (234, 233, 232), -1)
    cv2.rectangle(c.rgb, (306, 284), (371, 290), (32, 31, 27), -1)
    for x in (400, 460):
        cv2.rectangle(c.rgb, (x, 247), (x + 28, 269), (34, 34, 30), -1)
    bins, items = desk.basket_scene(c)
    groups = desk.categories(c, bins, items)
    assert list(map(len, groups)) == [2, 2, 2]
    assert all(x.xy[0] < -0.10 for x in groups[0])
    assert all(desk.slender(x) for x in groups[1])
    assert all(x.xy[0] > 0.13 for x in groups[2])
    feedback = iter([0.54, 0.0])
    agent.aperture = lambda side: next(feedback, 0.23)
    moves, n = trace(agent, execute(agent, desk.classify_objects))
    assert n <= 950
    assert len(select(moves, "miss")) == 1
    releases = select(moves, "release")
    assert len(releases) == 6
    for release, b in zip(releases, [bins[i] for i in (0, 1, 1, 2, 2, 0)]):
        assert np.linalg.norm(tip(c, release)[0][:2] - b.xy) < 0.065
    assert "left" in releases[0].goals and "right" in releases[-2].goals


@pytest.mark.parametrize(
    "row,counts", list(enumerate([(2, 2, 2), (4, 1, 0), (4, 2, 0), (3, 3, 2)]))
)
def test_sort_montage(row, counts):
    # The parked finger hides the second black pen in the opening JPEG of ep7.
    a, c = replay("classify_objects", row)
    _, late = replay("classify_objects", row, 3)

    _, start = run(a, iter([clear_view(a), None]))
    bins, _ = desk.basket_scene(c)

    def rescan():
        for step in desk.classify_objects(a, c):
            if step is not None and step.label == "clear view":
                a._camera = late
            yield step

    moves, n = trace(a, rescan())
    n += start
    groups = a.mem["categories"]
    assert tuple(map(len, groups)) == counts
    assert all(desk.slender(i) for i in groups[1])
    assert len(select(moves, "release")) >= sum(counts)
    assert len(select(moves, "clear view")) == 1
    if row in (2, 3):
        # ep6 leaves a right-edge plush, ep2 leaves a thin white pen.
        (item,) = a.mem["outside"]
        assert desk.slender(item) == (row == 3)
        dst = bins[0 if row == 2 else 1].xy
        last = select(moves, "release")[-1]
        assert np.linalg.norm(tip(c, last)[0][:2] - dst) < 0.064
    if row == 2:
        assert any(x.xy[0] > 0.36 and x.l > 0.11 for x in groups[0])
        assert any(x.xy[0] < -0.10 and x.l > 0.11 for x in groups[0])
        assert not groups[2]
    assert n <= 1000


@pytest.mark.parametrize("clipped", [False, True])
def test_live_cleanup_far_plush_and_pen(clipped):
    a, c = scene(2, "r5_lh_prec")
    bins, _ = desk.basket_scene(c)
    start = max(
        cv2.boundingRect(b.contour)[1] + cv2.boundingRect(b.contour)[3] for b in bins
    )
    c.rgb[start:] = (142, 81, 52)
    xy = np.array([0.36, -0.083])
    pt = np.rint(c.project([*xy, c.z + 0.026])).astype(int)
    cv2.ellipse(c.rgb, pt, (15, 26), 0, 0, 360, (88, 81, 79), -1)
    cv2.circle(c.rgb, pt - [0, 10], 10, (226, 204, 185), -1)
    for x in (-4, 4):
        cv2.circle(c.rgb, pt + [x, -10], 2, (42, 30, 29), -1)
    cv2.rectangle(c.rgb, (278, 242), (346, 248), (234, 233, 232), -1)
    cv2.rectangle(c.rgb, (388, 278), (414, 301), (34, 34, 30), -1)
    _, fresh = scene(2, "r5_lh_prec")
    fresh.rgb[start:] = (142, 81, 52)
    cv2.rectangle(fresh.rgb, (278, 242), (346, 248), (234, 233, 232), -1)

    def program():
        for step in execute(a, desk.classify_objects):
            if step and step.label == "clear view" and "categories" in a.mem:
                a._camera = fresh
            if clipped and step and step.label == "verify drops":
                fresh.rgb[start:] = (142, 81, 52)
                cv2.line(fresh.rgb, (502, 372), (517, 401), (232, 231, 230), 7)
            yield step

    moves, n = trace(a, program())
    assert n <= 1000
    (toy,) = a.mem["categories"][0]
    np.testing.assert_allclose(toy.xy, xy, atol=0.013)
    (remaining,) = a.mem["outside"]
    assert desk.slender(remaining)
    drops = select(moves, "release")
    assert len(drops) >= 4
    if clipped:
        assert remaining.xy[1] < -0.32
        pick = tip(c, select(moves, "pinch")[-1])[0]
        np.testing.assert_allclose(pick[:2], remaining.xy, atol=0.004)
    assert np.linalg.norm(tip(c, drops[-1])[0][:2] - bins[1].xy) < 0.06
    assert any(
        np.linalg.norm(tip(c, step)[0][:2] - bins[0].xy) < 0.06 for step in drops
    )
    assert position(moves, drops[-1]) > position(moves, select(moves, "clear view")[-1])


def check_pens(a, c):
    holder, tools = pens.pen_scene(c)
    assert len(tools) == 4
    a.aperture = lambda side: 0.16
    moves, n = trace(a, execute(a, lambda agent, camera: pens.fill(agent)))
    assert n <= 960
    assert select(moves, "inspect rim")
    for label in ("hold cup", "enclose holder", "lift cup", "brace holder", "set down"):
        assert not select(moves, label)
    picks = select(moves, "pinch")
    drops = select(moves, "insert")
    assert len(picks) == len(drops) == 4
    for tool, pick, above, drop, opened in zip(
        tools, picks, select(moves, "vertical"), drops, select(moves, "open")
    ):
        p, r = tip(c, pick)
        q, u = tip(c, drop)
        src, angle, length = tool
        axis = np.r_[desk.direction(angle), 0]
        if np.linalg.norm(src - p[:2]) > 0.023:
            # A far cup requires laying the pen down in shared reach first.
            grip = min(
                select(moves, "relay grip"),
                key=lambda st: np.linalg.norm(tip(c, st)[0][:2] - src),
            )
            lay = select(moves, "relay release")[
                position(select(moves, "relay grip"), grip)
            ]
            np.testing.assert_allclose(tip(c, grip)[0][:2], src, atol=0.002)
            np.testing.assert_allclose(tip(c, lay)[0][:2], p[:2], atol=0.002)
            np.testing.assert_allclose(
                tip(c, lay)[1] @ tip(c, grip)[1].T @ axis, axis, atol=0.002
            )
        np.testing.assert_allclose(u @ r.T @ axis, [0, 0, 1], atol=0.002)
        np.testing.assert_allclose(tip(c, above)[0][:2], q[:2], atol=0.001)
        np.testing.assert_allclose(q[:2], holder, atol=0.002)
        np.testing.assert_allclose(tip(c, opened)[0], q, atol=0.001)
        depth = pens.RIM_Z - (q[2] - length)
        assert length >= 0.060 and 0.0115 <= depth <= 0.0245
        assert q[2] >= pens.RIM_Z + pens.TRANSIT_GAP


@pytest.mark.parametrize("row", [7, 8])
def test_four_tools(row):
    check_pens(*scene(row, "r5_lh_prec"))


@pytest.mark.parametrize("row", range(3))
def test_pen_montage(row):
    a, c = replay("fill_pen_holder", row)
    if row in (0, 1):
        # Both purple markers have their capped ends toward the back.
        _, tools = pens.pen_scene(c)
        assert desk.direction(tools[0][1])[1] > 0.9
    check_pens(a, c)


def test_far_upright_holder():
    a, c = scene(8, "r5_lh_prec")
    c.rgb[130:260, 398:545] = [134, 70, 43]
    center = np.array([0.29, 0.274])
    for radius, color in [(0.043, (245, 130, 23)), (0.032, (126, 49, 4))]:
        points = [
            [*(center + radius * desk.direction(t)), c.z + 0.097]
            for t in np.arange(6) * np.pi / 3
        ]
        cv2.fillConvexPoly(c.rgb, np.rint(c.project(points)).astype("i"), color)
    np.testing.assert_allclose(pens.rim_center(c), center, atol=0.004)
    check_pens(a, c)


def test_right_fallen_holder_and_insert():
    a, c = scene(8, "r5_lh_prec")
    c.rgb[130:260, 398:545] = [134, 70, 43]
    for rear, color in [(0.035, (215, 102, 23)), (-0.060, (109, 44, 8))]:
        xy = np.array([[0.17, -0.09], [0.24, -0.09], [0.24, rear], [0.17, rear]])
        uv = c.project(np.c_[xy, np.full(4, c.z + 0.041)])
        cv2.fillConvexPoly(c.rgb, np.rint(uv).astype("i"), color)
    center, axis = pens.fallen_holder(c)
    a.aperture = lambda side: 0.55
    moves, n = trace(a, pens.fill(a))
    p, r = tip(c, select(moves, "hold cup")[0])
    q, u = tip(c, select(moves, "stand holder")[0])
    np.testing.assert_allclose(p[:2], center, atol=0.002)
    np.testing.assert_allclose(u @ r.T @ np.r_[axis, 0], [0, 0, 1], atol=0.002)
    assert n <= 960 and len(select(moves, "insert")) == 4
    for step in select(moves, "insert"):
        assert np.linalg.norm(tip(c, step)[0][:2] - q[:2]) < 0.012


def test_pen_slip_after_lift():
    a, _ = scene(7, "r5_lh_prec")
    feedback = iter([0.18, 0.0])
    a.aperture = lambda side: next(feedback, 0.19)
    moves, n = trace(a, pens.fill(a))
    assert n <= 960
    assert len(select(moves, "miss")) == 1
    assert len(select(moves, "pinch")) == 5
    assert len(select(moves, "insert")) == 4
    assert position(moves, select(moves, "miss")[0]) < position(
        moves, select(moves, "enter")[0]
    )


def test_wrist_face_templates():
    a, c = scene(6, "r5_new_skills")
    centers, faces = desk.tile_row(c)
    run(a, desk.scan_tiles(a, c, centers))
    wrist = Camera(a.obs)
    pitch = np.linalg.norm(centers[1] - centers[0])
    # Draw directed motifs on vertical world planes only. The head crops
    # deliberately contain no distinguishing information.
    for v in wrist.wrists.values():
        v.rgb[:] = 230
        for i, p in enumerate(centers[:-1]):
            pos = np.r_[p, c.z] + [0, -0.31 * pitch, 0.65 * pitch]
            uv = np.int32(v.project(pos))
            color = (185, 12, 25) if 4 <= i <= 6 else (11, 120, 53)
            cv2.circle(v.rgb, tuple(uv), 13, color, -1)
    _, post = scene(6, "r5_new_skills", 1)
    box = desk.discard_box(post)
    blank = np.full_like(faces[0], 230)
    sampled, _ = desk.wrist_faces(wrist, centers, [blank] * 14, box, blank)
    assert all(face.min() < 100 for face in sampled)
    assert desk.matching_triplet(sampled, sampled[4][::-1, ::-1]) == 4


def check_kong(a, c, after):
    assert desk.discarded(c) is None
    centers, _ = desk.tile_row(c)

    def observe(n):
        if n >= 80:
            a._camera = after

    moves, n = trace(a, desk.make_kong(a, c), observe)
    assert n <= 560
    assert len(select(moves, "read discard")) == 1
    read = select(moves, "read discard")[0]
    # Replay the actual FK at capture. A nominally centered gripper
    # previously left the entire discard below the camera frame.
    probe, _ = scene()
    run(probe, iter([read, None]))
    wrist = Camera(probe.obs)
    side = next(iter(read.goals))
    pitch = centers[1, 0] - centers[0, 0]
    uv = wrist.wrists[side].project(
        c.unproject_plane(desk.discard_box(after), 0.62 * pitch)
    )
    assert (uv > 0).all() and (uv < [640, 480]).all()
    assert desk.rectified(wrist.wrist_finger_mask(side), uv).max() == 0
    assert moves[0].label == "read faces"
    push = select(moves, "declare kong")
    assert len(push) == 18
    i = a.mem["triplet"]
    for j, center in enumerate(centers[i : i + 3]):
        points = np.array([tip(c, s)[0] for s in push[6 * j : 6 * j + 6]])
        np.testing.assert_allclose(
            points[:, 0], center[0] + (1 - j) * 0.09 * pitch, atol=0.001
        )
        assert np.max(abs(points[:, 0] - center[0])) + 0.012 < pitch / 2
        assert points[1, 1] < center[1] < points[-2, 1]
    pick, relay = select(moves, "pinch tile")
    np.testing.assert_allclose(tip(c, pick)[0][:2], desk.wall_end(c).xy, atol=0.001)
    wall_frame = tip(c, pick)[1]
    staged = tip(c, select(moves, "stage")[0])[1]
    np.testing.assert_allclose(
        staged @ wall_frame.T @ [1, 0, 0], [0, -1, 0], atol=0.001
    )
    q, u = tip(c, select(moves, "release tile")[0])
    np.testing.assert_allclose(
        u @ tip(c, relay)[1].T @ [0, 0, -1], [0, -1, 0], atol=0.001
    )
    np.testing.assert_allclose(
        u @ tip(c, relay)[1].T @ staged @ wall_frame.T @ [1, 0, 0],
        [0, 0, 1],
        atol=0.002,
    )
    assert q[0] > centers[-1, 0] and abs(q[1] - centers[-1, 1]) < 0.001
    assert abs(q[2] - 0.67 * pitch) < 0.001
    assert next(iter(select(moves, "open")[-1].goals.values()))[1] == 1
    end = tip(c, select(moves, "square tile")[-3])[0]
    assert (
        abs(end[0] - centers[-1, 0] - 0.012 - 0.5 * (centers[1, 0] - centers[0, 0]))
        < 0.001
    )
    return i


def test_kong_execution():
    check_kong(*scene(6, "r5_new_skills"), scene(6, "r5_new_skills", 1)[1])


@pytest.mark.parametrize("row", range(3))
def test_kong_montage(row):
    # The later head crops may already show a disturbed hand. Only the
    # discard and opponent gate should come from those frames.
    i = check_kong(*replay("make_kong", row), replay("make_kong", row, 3)[1])
    assert i == [6, 3, 0][row]  # two circles, North Wind, one circle


@pytest.mark.parametrize("k", range(11))
def test_exact_triplet_against_second_identical_run(k):
    def face(i):
        x = np.full((38, 28, 3), 235, np.uint8)
        cv2.putText(x, str(i), (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (32, 38, 31), 2)
        return x

    faces = [face(10 + i) for i in range(13)]
    matching, other = face(8), face(5)
    j = 0 if k >= 3 else 9
    faces[j : j + 3] = [other] * 3
    faces[k : k + 3] = [matching, (matching * 0.8).astype("uint8"), matching]
    for idx, tile in ((k, matching), (j, other)):
        start = desk.matching_triplet(faces, tile[::-1, ::-1])
        assert tuple(range(start, start + 3)) == (idx, idx + 1, idx + 2)


@pytest.mark.parametrize("count", (13, 14))
def test_row_seams_and_uniform_pitch(count):
    _, c = scene()
    for i in range(count):
        x = 320 - count * 12 + 24 * i
        cv2.rectangle(c.rgb, (x + 1, 239), (x + 22, 265), (220, 220, 220), -1)
    centers, faces = desk.tile_row(c)
    assert len(faces) == count
    pitch = np.diff(centers[:, 0])
    np.testing.assert_allclose(pitch, pitch[0], atol=1e-6)
    assert len(centers) == count + 1


def test_head_match_prefers_ink_layout_and_defers_ties():
    # Similar green/red ink totals, but only one group has a centered
    # rosette. The parked finger hides the first tile in this group.
    flower = np.full((38, 28, 3), 225, np.uint8)
    bars = flower.copy()
    cv2.circle(flower, (14, 19), 10, (34, 159, 50), 3)
    cv2.circle(flower, (14, 19), 4, (200, 23, 26), -1)
    for x in (5, 14, 23):
        color = (200, 23, 26) if x == 14 else (34, 159, 50)
        cv2.line(bars, (x, 6), (x, 32), color, 3)
    discard = cv2.GaussianBlur(flower[::-1, ::-1], (5, 5), 1)
    dark = np.zeros_like(flower)
    shaded = (flower * 0.68).astype(np.uint8)
    row = [dark, shaded, shaded, bars, bars, bars]
    assert desk.head_match(row, discard) == 0
    assert desk.head_match(row + [flower] * 3, discard) is None


def test_tile_row_excludes_adjacent_wrist():
    # A thin white highlight connected to the row below the top strip
    # shifted the last crop by about half a tile on a live frame.
    _, c = scene()
    for x in range(137, 473, 24):
        cv2.rectangle(c.rgb, (x, 244), (x + 22, 269), (230, 230, 230), -1)
    cv2.rectangle(c.rgb, (478, 254), (484, 273), (210, 210, 210), -1)
    centers, faces = desk.tile_row(c)
    assert len(faces) == 14
    height = c.z + 1.31 * (centers[1, 0] - centers[0, 0])
    uv = c.project(np.column_stack((centers, np.full(len(centers), height))))
    np.testing.assert_allclose(uv[:, 0], 148 + 24 * np.arange(15), atol=1)


def test_upright_rim_in_view_and_late_white_pen():
    a, c = scene(7, "r5_lh_prec")
    holder, _ = pens.pen_scene(c)
    _, late = scene(7, "r5_lh_prec")
    late.rgb[:] = (142, 81, 52)
    cv2.rectangle(late.rgb, (170, 268), (238, 274), (235, 235, 235), -1)
    count = 0

    def program():
        nonlocal count
        for step in pens.fill(a):
            if step is not None and step.label == "insert":
                count += 1
            if step is not None and step.label == "clear view":
                assert count == 4
                a._camera = late
            yield step

    moves, n = trace(a, program())
    assert n <= 960
    (scan,) = select(moves, "inspect rim")
    probe, _ = scene()
    run(probe, iter([scan, None]))
    wrist = Camera(probe.obs)
    _, valid = wrist.wrist_metric_patch(
        next(iter(scan.goals)), holder, 0.097, 0.038, 1000, True
    )
    assert np.mean(valid > 0) > 0.95
    assert count == 5
    last = tip(c, select(moves, "pinch")[-1])[0]
    assert np.linalg.norm(last[:2] - c.xy([204, 271], 0.008)) < 0.03
    np.testing.assert_allclose(
        tip(c, select(moves, "insert")[-1])[0][:2], holder, atol=0.002
    )


def test_kong_at_right_edge_closes_against_last_standing_tile(monkeypatch):
    a, c = scene(6, "r5_new_skills")
    _, after = scene(6, "r5_new_skills", 1)
    centers, faces = desk.tile_row(c)
    start = len(faces) - 3
    monkeypatch.setattr(desk, "matching_triplet", lambda faces, discard: start)

    def observe(n):
        if n >= 80:
            a._camera = after

    moves, n = trace(a, desk.make_kong(a, c), observe)
    assert n <= 560
    pitch = centers[1, 0] - centers[0, 0]
    end = tip(c, select(moves, "square tile")[-3])[0]
    np.testing.assert_allclose(
        end[:2], centers[start - 1] + [1.5 * pitch + 0.012, 0], atol=0.001
    )
