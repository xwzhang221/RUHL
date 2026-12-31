"""RGB-only geometry probes with independently rendered target coordinates.

Keep the scene fixed when changing the held tool. A correct plan changes the
wrist targets but leaves the ball strikes invariant. For tubes, check the
whole loaded arc as well as the descent. Ideal tracking cannot test friction,
grasp retention, collisions between rigid objects, or the simulator score.

When failed and successful replays both reach every waypoint, perturb the
held pose only after the first observation. This distinguishes a stale
calibration from target localization error if the tool remains visible.
"""

from math import pi
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import arm
from . import precision_skills as precision
from .eyes import Camera
from .motion import interpolate
from .policy import Agent
from .test_engine import observation, track


def scene(instruction):
    obs = observation(np.zeros(3))
    obs["instruction"] = instruction
    head = obs["vision"]["cam_head"]
    head["color"][:] = (115, 68, 38)
    head["intrinsic_matrix"][:2, :2] = np.eye(2) * 570
    agent = Agent()
    agent.obs = obs
    agent._camera = Camera(obs)
    agent.camera.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
    agent.home = {k: v.copy() for k, v in obs["state"].items() if "joint" in k}
    agent.hold = agent.home.copy()
    agent.aperture = lambda side: 0.18
    return agent


def polygon(view, xy, z, color):
    uv = view.project(np.c_[xy, np.full(len(xy), view.z + z)])
    cv2.fillConvexPoly(view.rgb, np.int32(np.rint(uv * 16)), color, shift=4)


def box(view, xy, z, yaw, length, width, color):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length, width] / 2
    polygon(view, xy + corners @ arm.rot(2, yaw)[:2, :2].T, z, color)


def disc(view, xy, z, radius, color):
    theta = np.linspace(0, 2 * pi, 64)
    polygon(
        view, xy + radius * np.column_stack((np.cos(theta), np.sin(theta))), z, color
    )


def execute(agent, observe):
    """Replay the deployed interpolation, including every RGB chunk barrier."""
    for step in agent.run():
        if step is None:
            agent.frames += 8 - agent.frames % 8
            agent.obs["state"].update(agent.hold)
            track(agent.obs, np.zeros(3))
            agent._camera = Camera(agent.obs)
            agent.camera.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
            observe(agent.camera)
            continue
        side = next(iter(step.goals))
        frames = []
        for _ in interpolate(agent.hold, step):
            agent.frames += 1
            p, r = arm.chain(agent.joints(side), agent.camera.robot[side])[-1]
            frames.append((p + arm.TIP * r[:, 0] - [0, 0, agent.camera.z], r))
        yield step.label, side, frames


def sphere(view, center, radius=0.012):
    # Ray/sphere intersection, including a partially clipped silhouette.
    y, x = np.indices(view.rgb.shape[:2])
    origin, rays = view.unproject_ray(np.stack((x, y), axis=-1))
    d = center - origin
    mask = rays @ d > np.sqrt(d @ d - radius**2)
    assert mask.sum() > 500
    view.rgb[mask] = (211, 8, 32)
    return mask


def render_keys(c, xy, yaw):
    palette = [
        (220, 12, 35),
        (252, 126, 12),
        (236, 222, 11),
        (15, 201, 41),
        (20, 188, 205),
        (34, 67, 198),
        (82, 36, 184),
        (173, 32, 198),
    ]
    for i, (center, color) in enumerate(zip(xy, palette)):
        box(c, center, 0.045, yaw, 0.029, 0.172 - 0.009 * i, color)
    return palette


def test_xylophone_preserves_r12_tubes():
    """Pin the complete winning suffix, including whitespace and final newline."""
    import ast
    from hashlib import sha256

    source = Path(precision.__file__).read_bytes()
    tubes = source[source.index(b"\nRACK_Z =") + 1 :]
    assert len(tubes.splitlines()) == 503
    assert sha256(tubes).hexdigest() == (
        "d971df7211f34f5d71c394c15022bb73ebc623f7302bb74763795d787e5d3e34"
    )
    # Compare every definition in the SHA-pinned c2f2e02 suffix with
    # the parsed module, including decorators, defaults and nested code.
    baseline = ast.parse(tubes)
    module = ast.parse(source)
    assert ast.dump(baseline) == ast.dump(
        ast.Module(body=module.body[-len(baseline.body) :], type_ignores=[])
    )
    names = (
        "rack_row",
        "_blue",
        "_openings",
        "_tube",
        "tubes",
        "_insertion_stages",
        "tube_path",
        "_rim_centers",
        "refine_holes",
        "_wrist_tube",
        "_held_axis",
        "_level_tube",
        "_turn",
        "_place_tube",
        "insert",
    )
    functions = [n for n in baseline.body if isinstance(n, ast.FunctionDef)]
    assert len(functions) == 15 and tuple(n.name for n in functions) == names
    # Reject shadow definitions in the xylophone section as well.
    actual = [
        n
        for n in module.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names
    ]
    assert [ast.dump(n) for n in actual] == [ast.dump(n) for n in functions]


def xylophone_side(round_number, row):
    return "right" if (round_number, row) == (27, 2) else "left"


def xylophone_observation(round_number, row):
    """Load H 0% and the active wrist (LW 35% or RW 55%). The contact sheet omits camera matrices."""
    name = f"r{round_number}_play_Xylophone_hw.jpg"
    path = Path(__file__).resolve().parents[3] / "diag" / name
    if not path.is_file():
        pytest.skip(f"Local {name} unavailable")
    sheet = cv2.imread(str(path))
    obs = observation(np.zeros(3))
    obs["instruction"] = (
        "Pick up the mallet and strike all xylophone keys from left to right."
    )
    head = obs["vision"]["cam_head"]
    tiles = sheet[row * 240 : (row + 1) * 240, :, ::-1]
    head["color"] = cv2.resize(tiles[:, :320], (640, 480))
    head["intrinsic_matrix"][:2, :2] = np.eye(2) * 574
    t = head["extrinsic_matrix"]
    t[:3, 3] = [0, -0.815, 1.579]
    s, c = np.sin(0.81), np.cos(0.81)
    t[:3, :3] = [[1, 0, 0], [0, s, -c], [0, c, s]]
    start = 1600 if xylophone_side(round_number, row) == "right" else 1280
    return obs, cv2.resize(tiles[:, start : start + 320], (640, 480))


def xylophone_panel(round_number, row):
    obs, _ = xylophone_observation(round_number, row)
    camera = Camera(obs)
    camera.robot_mask_head = lambda: np.zeros((480, 640), np.uint8)
    return camera


BAR_HUES = [
    (159, 4),
    (13, 25),
    (18, 38),
    (38, 83),
    (77, 124),
    (85, 130),
    (122, 164),
    (126, 168),
]


def assert_xylophone_midspan(camera, round_number, row, xy):
    """Independent H 0% annotations in the original 320x240 tile.

    Top x, top y, bottom x, bottom y, each from red through purple.
    Repeated scenes use the same marks across both JPEGs. Unproject the
    two rows separately before bisecting the span to remove perspective.
    """
    pin_marks = {
        2: (
            (131.6, 139.5, 147, 155.8, 164.4, 172.8, 181.5, 190.5),
            (78.3, 80.7, 82.8, 85.1, 87.6, 90, 92, 94.5),
            (122, 131.2, 140.2, 149.2, 158.5, 168.5, 178, 188),
            (98.7, 100.3, 102.3, 104, 105.9, 107.7, 109.5, 111.4),
        ),
        0: (
            (115, 123.5, 132, 140.5, 149.6, 158.7, 168, 177.5),
            (87, 88.4, 90, 91.6, 93, 94.7, 96.3, 97.8),
            (107.4, 117, 126.8, 136.6, 146.6, 156.4, 166.5, 176.7),
            (109.8, 110.6, 111.6, 112.3, 113.2, 114, 114.6, 115.4),
        ),
        5: (
            (118.3, 126.8, 134.8, 143.6, 152.5, 161.3, 170.2, 179.6),
            (81.5, 83, 84.6, 86.2, 87.7, 89.1, 90.5, 92),
            (111.3, 120.5, 130, 139.5, 149.3, 158.9, 168.6, 178.7),
            (103.2, 104, 104.8, 105.6, 106.5, 107.2, 108, 109),
        ),
        1: (
            (117.2, 126, 134.7, 143.7, 152.7, 162.1, 171.4, 180.9),
            (89, 90, 91.1, 92.5, 93.6, 95, 96, 97),
            (111.3, 121.1, 131, 141.2, 151.4, 161.5, 171.4, 181.8),
            (112.6, 112.8, 113, 113.3, 113.7, 114, 114.5, 114.6),
        ),
        6: (
            (124.5, 132.6, 140.6, 149, 157.8, 166.5, 175, 184.5),
            (79.8, 81.6, 83.5, 85.2, 87.1, 89, 90.6, 92.4),
            (116.6, 125.6, 134.8, 144.1, 154, 164, 173.6, 183.7),
            (101, 102.2, 103.5, 104.5, 105.8, 106.9, 108, 109.2),
        ),
        8: (
            (128.2, 137, 145.2, 153.9, 162.7, 171.4, 180.4, 189.6),
            (80, 81.2, 82.7, 84.3, 85.8, 87, 88.3, 89.8),
            (123, 132.3, 141.6, 151.4, 161, 170.7, 180.3, 190.1),
            (101.4, 102, 102.8, 103.5, 104, 104.8, 105.3, 106),
        ),
    }
    marks = {
        2: ((128, 89), (189, 103)),
        0: ((112, 99), (177, 106.5)),
        5: ((115.5, 93), (178.5, 101.5)),
        1: ((115, 102), (180.5, 106.5)),
        6: ((121.3, 90.5), (183.6, 100.5)),
        8: ((126, 91), (189.5, 98)),
    }
    episode = {12: (2, 0, 5, 1), 27: (2, 0, 8, 5), 28: (2, 0, 6, 5)}[round_number][row]
    pins = np.array(pin_marks[episode]).reshape(2, 2, 8).transpose(0, 2, 1)
    top, bottom = camera.xy(2 * pins + 0.5, 0.045)
    # Use the colored bar widths for lateral registration. A pin can be
    # off the centerline of its strip by a pixel in the compressed image.
    seeds = np.linspace(*camera.xy(2 * np.array(marks[episode]) + 0.5, 0.045), 8)
    axis = seeds[-1] - seeds[0]
    axis /= np.linalg.norm(axis)
    cross = np.array([-axis[1], axis[0]])
    span = (top - bottom) @ cross
    assert np.all(span > 0.090)
    error = (xy - (top + bottom) / 2) @ cross
    assert np.all(abs(error) < 0.002), error * 1000
    assert np.all(abs((xy - seeds) @ axis) < 0.0025)


@pytest.mark.parametrize("round_number", [12, 27, 28])
@pytest.mark.parametrize("row", range(4))
def test_xylophone_bar_centers(round_number, row):
    camera = xylophone_panel(round_number, row)
    keys, _, _, grid, _ = precision.xylophone(camera, with_grid=True)
    assert np.all(abs(keys - grid) <= 0.012 + 1e-12)
    assert_xylophone_midspan(camera, round_number, row, keys)


@pytest.mark.parametrize("round_number", [12, 16, 22, 26, 27, 28])
@pytest.mark.parametrize("row", range(4))
def test_xylophone_planned_strikes_on_metal(round_number, row):
    """Project the planned ball contacts onto the keys with a fixed grip."""
    camera = xylophone_panel(round_number, row)
    keys, grip, ball = precision.xylophone(camera)
    side = xylophone_side(round_number, row)
    start = camera.state[side + "_arm_joint_state"]
    path = precision.mallet_path(camera, side, start, keys, grip, ball, 0)

    def frame(step):
        return arm.chain(step.goals[side][0], camera.robot[side])[-1]

    held = frame(path[1])[1].T @ np.r_[ball - grip, 0.003]
    hits = []
    for step in path:
        if step.label == "strike":
            p, r = frame(step)
            hits.append((p + r @ ([arm.TIP, 0, 0] + held))[:2])
    np.testing.assert_allclose(hits, keys, atol=0.0004)
    uv = camera.project(np.c_[hits, np.full(8, camera.z + 0.045)])
    u, v = np.rint(uv).astype(int).T
    hsv = cv2.cvtColor(camera.rgb, cv2.COLOR_RGB2HSV)
    for (h, sat, value), (low, high) in zip(hsv[v, u], BAR_HUES):
        assert sat > 120 and value > 130
        assert (low <= h <= high) if low < high else (h >= low or h <= high)


def xylophone_wrist(camera, side, tilt):
    """Nominal wrist mount. track() supplies the pose and optical center."""
    _, r = arm.pose(camera.state, side)
    view = camera.wrists[side]
    view.R = r @ arm.rot(1, tilt) @ np.column_stack(([0, -1, 0], [0, 0, -1], [1, 0, 0]))
    view.P = view.K @ view.R.T
    view.inv = np.linalg.inv(view.P)
    return view


def ellipse_offset(camera, side):
    """Independent image-plane ellipse fit on the central red component.

    For a sphere of radius R at optical depth Z the minor semiaxis is
    f R / sqrt(Z² - R²). Correct the off-axis ellipse center as well.
    """
    view = camera.wrists[side]
    h, s, v = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
    red = np.uint8(((h > 157) | (h < 5)) & (s > 100) & (v > 70))
    contours = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    t = next(t for t in contours if cv2.pointPolygonTest(t, (320, 75), False) > 0)
    edge = t[:, 0]
    center, diameters, _ = cv2.fitEllipse(edge[edge[:, 1] > 2])
    f = view.K[0, 0]
    b = (min(diameters) + 1) / (2 * f)
    z = 0.012 * np.sqrt(1 + b**-2)
    xyz = z * np.r_[(center - view.K[:2, 2]) / (f * (1 + b**2)), 1.0]
    p, r = arm.pose(camera.state, side)
    return r.T @ (view.org + view.R @ xyz - p) - [arm.TIP, 0, 0]


@pytest.mark.parametrize("round_number", [12, 27, 28])
@pytest.mark.parametrize("row", range(4))
def test_xylophone_wrist_alignment(round_number, row):
    """Check signed ball-to-midpoint motion using marks on the actual wrist RGB.

    The JPEGs lack extrinsics. Fix a nominal pitch for carry, playing and
    right-arm rebound. Recover scale and heading from the outer annotations.
    These marks are (zero-based key, u, v) in the 320x240 wrist tile.
    """
    labels = {
        (12, 0): [(6, 24, 24), (5, 69, 75), (4, 106, 116)],
        (12, 1): [(0, 267, 43), (3, 100, 40), (4, 43, 40)],
        (12, 2): [(0, 252, 54), (3, 86, 48), (4, 28, 47)],
        (12, 3): [(0, 261, 50), (3, 93, 58), (4, 42, 62)],
        (27, 0): [(6, 24, 24), (5, 69, 75), (4, 106, 116)],
        (27, 1): [(0, 262, 44), (3, 97, 41), (4, 41, 40)],
        (27, 2): [(1, 281, 60), (2, 280, 48), (3, 279, 30), (4, 275, 5)],
        (27, 3): [(0, 249, 54), (3, 83, 49), (4, 26, 48)],
        (28, 0): [(6, 26, 22), (5, 72, 72), (4, 111, 114)],
        (28, 1): [(0, 263, 44), (3, 97, 41), (4, 41, 40)],
        (28, 2): [(0, 272, 15), (3, 126, 80), (4, 97, 93), (5, 74, 103)],
        (28, 3): [(0, 249, 54), (3, 83, 49), (4, 26, 48)],
    }
    camera = xylophone_panel(round_number, row)
    side = xylophone_side(round_number, row)
    keys, _, _, _, (pins, hues) = precision.xylophone(camera, with_grid=True)
    view = camera.wrists[side]
    view.rgb[:] = xylophone_observation(round_number, row)[1]
    indices, x, y = np.array(labels[round_number, row]).T
    uv = 2 * np.c_[x, y] + 0.5
    tilt = 0 if row == 0 else (0.94 if side == "right" else 0.63)
    view.R = arm.rot(0, -tilt - pi / 6) @ np.diag([1, -1, -1])
    view.P = view.K @ view.R.T
    view.inv = np.linalg.inv(view.P)
    view.org = np.array([0, 0, camera.z + 0.145])
    end = int(side == "left")
    marks = pins[end, indices]
    projected = view.xy(uv, 0.045)
    a = marks[-1] - marks[0]
    b = projected[-1] - projected[0]
    view.org[2] = camera.z + 0.045 + 0.1 * np.linalg.norm(a) / np.linalg.norm(b)
    angle = np.arctan2(*b[::-1]) - np.arctan2(*a[::-1])
    rotation = arm.rot(2, angle)[:2, :2]
    shift = (view.xy(uv, 0.045) - marks @ rotation.T).mean(0)
    reference = pins @ rotation.T + shift
    np.testing.assert_allclose(reference[end, indices], view.xy(uv, 0.045), atol=0.002)
    # Independently range the ball by its ellipse. Moving the prior in
    # either direction should leave the measured correction invariant.
    p, r = arm.pose(camera.state, side)
    truth = p + r @ ([arm.TIP, 0, 0] + ellipse_offset(camera, side))
    (head,) = [
        view.org + ray * 0.012 / sine
        for ray, _, sine in precision._mallet_rays(view)
        if sine
    ]
    for target in keys @ rotation.T + shift:
        for distance in (-0.012, 0.012):
            bias = distance * rotation[:, 1]
            delta = precision._wrist_alignment(
                view, (reference + bias, hues), target + bias, head
            )
            assert delta is not None
            assert np.linalg.norm(truth[:2] + delta - target) < 0.002


@pytest.mark.parametrize("round_number", [12, 22, 26, 27, 28])
@pytest.mark.parametrize("row", range(4))
def test_xylophone_wrist_replay(round_number, row):
    """Hold the pictured grasp fixed at all post-pick checkpoints.

    Only the ball moves with the wrist. Replaying the same background at
    eight poses would make the instrument travel alongside the gripper.
    """
    agent = scene("mallet xylophone")
    agent.obs, wrist = xylophone_observation(round_number, row)
    h, s, v = cv2.split(cv2.cvtColor(wrist, cv2.COLOR_RGB2HSV))
    _, labels = cv2.connectedComponents(
        np.uint8(((h > 157) | (h < 5)) & (s > 100) & (v > 70))
    )
    assert labels[75, 320]
    # Keep the original antialiased edge and nearby specular gaps.
    ball = cv2.dilate(np.uint8(labels == labels[75, 320]), np.ones((11, 11), np.uint8))
    wrist[ball == 0] = (115, 68, 38)
    agent._camera = None
    camera = xylophone_panel(round_number, row)
    # Frozen FK ball heights (mm) from c2f2e02 with this same ellipse
    # and rigid grip. Its eight strikes in a row have identical Z.
    r12_z_mm = {
        12: (51.189798, 47.748012, 48.558177, 48.500840),
        26: (51.21540, 48.10322, 48.66037, 49.95312),
        27: (51.446706, 48.002153, 50.336730, 48.798161),
        28: (51.125590, 48.576464, 48.493211, 48.704902),
    }
    keys, _, _ = precision.xylophone(camera)
    active = xylophone_side(round_number, row)
    lifted = False
    offsets, hits, rebounds = [], [], []

    def observe(camera):
        if lifted:
            assert len(hits) == len(rebounds)
            view = xylophone_wrist(camera, active, pi / 6)
            view.rgb[:] = wrist
            offsets.append(ellipse_offset(camera, active))

    for label, side, frames in execute(agent, observe):
        if label == "lift mallet":
            assert side == active
            lifted = True
        if label in ("strike", "rebound"):
            p, r = frames[-1]
            if label == "strike":
                assert len(hits) == len(rebounds)
                z = np.array([(pos + rot @ offsets[-1])[2] for pos, rot in frames])
                assert np.all(np.diff(z) <= 1e-6) and z[0] - z[-1] > 0.010
                hits.append(p + r @ offsets[-1])
            else:
                assert len(hits) == len(rebounds) + 1
                rebounds.append(p + r @ offsets[-1])
    assert len(offsets) == 9 and len(hits) == len(rebounds) == 8
    assert agent.holding and (agent.frames + 7) // 8 <= 46
    hits = np.array(hits)
    if round_number in r12_z_mm:
        baseline = r12_z_mm[round_number][row] / 1000
        np.testing.assert_allclose(hits[:, 2], baseline, atol=0.00005)
    assert np.all(np.linalg.norm(hits[:, :2] - keys, axis=1) < 0.0015)
    if round_number in (12, 27, 28):
        assert_xylophone_midspan(camera, round_number, row, hits[:, :2])
    np.testing.assert_allclose(
        np.array(rebounds) - hits, np.tile([0, 0, 0.045], (8, 1)), atol=0.0005
    )


@pytest.mark.parametrize(
    "distance, slip", [(-0.018, 0), (0.018, 0), (0, -0.016), (0, 0.018)]
)
def test_xylophone_servo_after_pickup(distance, slip):
    """Change only the wrist scene after pickup, then slip in the jaws.

    A fixed head-camera grid predicts the same strikes for all trials.
    Use this control when nominal replay passes but the working camera
    sees a different scene. The shifted row must remain visible and reachable.
    """
    agent = scene("mallet xylophone")
    c = agent.camera
    yaw = -0.17
    axis, cross = arm.rot(2, yaw)[:2, :2].T
    keys = [-0.052, 0.006] + np.outer(np.arange(8) - 3.5, axis) * 0.037
    palette = render_keys(c, keys, yaw)
    white = (236, 213, 192)
    for i, center in enumerate(keys):
        for sign in (-1, 1):
            disc(c, center + sign * (0.067 - 0.0045 * i) * cross, 0.045, 0.007, white)
    box(c, [-0.194, -0.175], 0.012, 0, 0.161, 0.006, (233, 208, 164))
    disc(c, [-0.113, -0.175], 0.013, 0.013, (218, 7, 33))
    shift = distance * cross
    held = active = None
    hits = []

    def observe(camera):
        if held is None:
            return
        view = xylophone_wrist(camera, active, pi / 6)
        view.rgb[:] = (115, 68, 38)
        pos, r = arm.pose(camera.state, active)
        head = pos + r @ ([arm.TIP, 0, 0] + held)
        if head[2] - camera.z > 0.08:
            # The near ends lie behind this camera. Render the visible half.
            for j, center in enumerate(keys + shift):
                length = 0.086 - 0.0045 * j
                box(
                    view,
                    center + 0.5 * length * cross,
                    0.045,
                    yaw,
                    0.029,
                    length,
                    palette[j],
                )
                disc(view, center + (length - 0.019) * cross, 0.045, 0.007, white)
        sphere(view, head)

    for label, side, frames in execute(agent, observe):
        p, r = frames[-1]
        if label == "pinch":
            active = side
            held = r.T @ np.array([0.044, 0, 0.003])
        if label == "over key" and not hits:
            # Only after the lift, place the ball over the red strip.
            # Their silhouettes merge, leaving a partial arc to range.
            held += r.T @ np.r_[slip * cross, 0]
        if label == "strike":
            contact = p + r @ held
            assert np.linalg.norm(contact[:2] - keys[len(hits)] - shift) < 0.002
            hits.append(contact)
        if label == "rebound":
            assert (p + r @ held)[2] - hits[-1][2] > 0.025
            if len(hits) == 4:
                if slip:
                    held -= r.T @ np.r_[slip * cross, 0]
                else:
                    held += [0.004, 0.002, -0.007]
                shift *= 0.3
    assert len(hits) == 8 and agent.frames < 500


def test_xylophone_wrist_correction_limit():
    """Bound grip corrections in XY. Retain every vertical waypoint."""
    c = scene("mallet xylophone").camera
    keys = np.column_stack((np.linspace(-0.12, 0.12, 8), np.zeros(8)))
    grip = np.array([-0.15, -0.15])
    start = c.state["left_arm_joint_state"]
    path = precision.mallet_path(c, "left", start, keys, grip, grip + [0.044, 0], 0)
    taps = path[5:]

    def pose(step):
        p, r = arm.chain(step.goals["left"][0], c.robot["left"])[-1]
        return p + arm.TIP * r[:, 0], r

    tip, frame = pose(taps[2])
    offset = np.r_[keys[0], c.z + 0.052] - tip
    for sign in (-1, 1):
        held = frame.T @ (offset + sign * np.array([0.020, -0.016, 0.009]))
        adjusted = precision._center_taps(
            c, "left", taps[0].goals["left"][0], taps, keys, keys, held
        )
        assert len(adjusted) == len(taps) == 40
        for old, new in zip(taps, adjusted):
            p, r = pose(old)
            q, t = pose(new)
            np.testing.assert_allclose(t, r, atol=1e-6)
            np.testing.assert_allclose(
                q - p, [-0.012 * sign, 0.012 * sign, 0], atol=1e-6
            )


@pytest.mark.parametrize("side", ["left", "right"])
def test_xylophone_sightline_slip(side):
    """Same centroid at two ranges. A fixed pickup plane cannot distinguish them."""
    c = scene("mallet xylophone").camera
    keys = np.column_stack((np.linspace(-0.12, 0.12, 8), np.zeros(8)))
    grip = np.array([-0.15 if side == "left" else 0.15, -0.15])
    ball = grip + [0.044, 0]
    start = c.state[side + "_arm_joint_state"]
    path = precision.mallet_path(c, side, start, keys, grip, ball, 0)
    p, r = arm.pose(c.state, side)
    view = xylophone_wrist(c, side, 0.39)
    nominal = p + r @ [arm.TIP - 0.003, 0.002, 0.044]
    for scale in (0.86, 1.13):
        center = view.org + scale * (nominal - view.org)
        np.testing.assert_allclose(view.project(center), view.project(nominal))
        view.rgb[:] = (115, 68, 38)
        cv2.rectangle(view.rgb, (460, 0), (550, 200), (222, 21, 53), -1)
        sphere(view, center)
        measured = precision.mallet_offset(c, side, path, ball, grip)
        actual = r.T @ (center - p) - [arm.TIP, 0, 0]
        assert np.linalg.norm(measured - actual) < 0.0005
    view.rgb[:] = (115, 68, 38)
    cv2.rectangle(view.rgb, (255, 0), (385, 170), (222, 21, 53), -1)
    assert precision.mallet_offset(c, side, path, ball, grip) is None


@pytest.mark.parametrize("degrees", [-10, 0, 16])
def test_xylophone_independent_short_bars(degrees):
    """Opposite shifts of adjacent bars cannot be corrected by one row fit."""
    c = scene("mallet xylophone").camera
    yaw = np.deg2rad(degrees)
    axis, cross = arm.rot(2, yaw)[:2, :2].T
    xy = np.outer(np.arange(8) - 3.5, axis) * 0.034
    xy[5:] += np.outer([-0.008, 0.009, -0.010], cross)
    white = (248, 226, 196)
    for sign in (-1, 1):
        box(c, sign * 0.060 * cross, 0.045, yaw, 0.300, 0.016, white)
    render_keys(c, xy, yaw)
    for i, center in enumerate(xy):
        for sign in (-1, 1):
            pin = center + sign * (0.067 - 0.0045 * i) * cross
            disc(c, pin, 0.045, 0.007, white)
    # A dim patch on the table matches the last key's hue.
    disc(c, xy[7] + 0.083 * cross, 0.045, 0.008, (112, 25, 124))
    box(c, [-0.194, -0.175], 0.012, 0, 0.161, 0.006, (233, 208, 164))
    disc(c, [-0.113, -0.175], 0.013, 0.013, (218, 7, 33))
    keys, _, _ = precision.xylophone(c)
    assert np.linalg.norm(keys - xy, axis=1).max() < 0.002


@pytest.mark.parametrize("degrees", [-12, 12])
def test_xylophone_midspan_ignores_color_beyond_pins(degrees):
    """Vary the visible outline while holding the pin positions fixed.

    When a change of target estimator hurts live results, perturb just
    the cue on which the estimators disagree. Here the reference remains
    valid as long as the fasteners and playable span do not move.
    """
    c = scene("mallet xylophone").camera
    yaw = np.deg2rad(degrees)
    axis, cross = arm.rot(2, yaw)[:2, :2].T
    xy = np.outer(np.arange(8) - 3.5, axis) * 0.034
    palette = render_keys(c, xy, yaw)
    box(c, [-0.194, -0.175], 0.012, 0, 0.161, 0.006, (233, 208, 164))
    disc(c, [-0.113, -0.175], 0.013, 0.013, (218, 7, 33))
    for extra in (0, 0.020):
        for i, center in enumerate(xy):
            length = 0.172 - 0.009 * i
            box(
                c,
                center + cross * extra / 2,
                0.045,
                yaw,
                0.029,
                length + extra,
                palette[i],
            )
            for sign in (-1, 1):
                if i == 4 and sign == -1:
                    continue  # The upper pin alone must not move this tap.
                pin = center + sign * (0.067 - 0.0045 * i) * cross
                disc(c, pin, 0.045, 0.007, (248, 226, 196))
        keys, _, _, grid, _ = precision.xylophone(c, with_grid=True)
        if extra:
            assert np.all((grid - xy) @ cross > 0.008)
        assert np.max(np.linalg.norm(keys - xy, axis=1)) < 0.0015


@pytest.mark.parametrize("degrees", [-13, 13])
@pytest.mark.parametrize("brightness", [1.0, 0.8])
def test_close_mallet(degrees, brightness):
    """A tilted shaft in front of the short bars, inside the old exclusion."""
    c = scene("mallet xylophone").camera
    yaw = np.deg2rad(degrees)
    xy = np.outer(np.arange(8) - 3.5, [np.cos(yaw), np.sin(yaw)]) * 0.034
    palette = render_keys(c, xy, yaw)
    assert precision.xylophone(c) is None
    ball = np.array([0.016, -0.105])
    shaft = -np.array([np.cos(0.39), np.sin(0.39)])
    box(c, ball + 0.081 * shaft, 0.012, 0.39, 0.162, 0.006, (233, 208, 164))
    box(c, ball + 0.087 * shaft, 0.012, 0.39, 0.015, 0.048, (203, 206, 207))
    disc(c, ball, 0.013, 0.013, (220, 6, 38))
    c.rgb[:] = np.uint8(c.rgb * brightness)
    detected = precision.xylophone(c)
    assert detected is not None
    keys, grip, head = detected
    assert np.linalg.norm(head - ball) < 0.002
    assert np.linalg.norm(grip - ball - 0.044 * shaft) < 0.003
    assert np.max(np.linalg.norm(keys - xy, axis=1)) < 0.002
    uv = np.rint(c.project(np.c_[keys, np.full(8, c.z + 0.045)])).astype(int)
    np.testing.assert_array_equal(
        c.rgb[uv[:, 1], uv[:, 0]], np.uint8(np.array(palette) * brightness)
    )


@pytest.mark.parametrize(
    "degrees,slip",
    [
        (-35, (0.004, -0.013)),
        (-25, (-0.008, 0.024)),
        (-16, (0.005, -0.008)),
        (16, (0.005, -0.008)),
        (0, (0, 0)),
        (0, (-0.006, 0.018)),
        (25, (0.007, -0.018)),
        (35, (-0.005, 0.012)),
    ],
)
def test_slipped_mallet(degrees, slip):
    a = scene("Pick up the mallet and strike all xylophone keys from left to right.")
    c = a.camera
    yaw = np.deg2rad(degrees)
    xy = [-0.027, 0.024] + np.outer(
        np.arange(8) - 3.5, [np.cos(yaw), np.sin(yaw)]
    ) * 0.034
    render_keys(c, xy, yaw)
    box(c, [-0.194, -0.175], 0.012, 0, 0.161, 0.006, (233, 208, 164))
    disc(c, [-0.113, -0.175], 0.013, 0.013, (218, 7, 33))
    held = None
    targets = []
    rebounds = []
    active = None
    radius = 0.0135 if abs(degrees) == 16 else 0.012

    def observe(camera):
        assert not targets, "Do not recalibrate from rebound wrist images"
        if active is not None and held is None and abs(degrees) == 16:
            # The sphere's physical size is visible before the pinch.
            view = xylophone_wrist(camera, active, pi / 6)
            sphere(view, np.array([-0.113, -0.175, camera.z + 0.013]), radius)
        if held is not None:
            p, r = arm.pose(camera.state, active)
            view = camera.wrists[active]
            view.rgb[:] = (115, 68, 38)
            # Tilt the camera to put one slipped ball against the image edge.
            if degrees == -25:
                xylophone_wrist(camera, active, 0.17)
            mask = sphere(view, p + r @ ([arm.TIP, 0, 0] + held), radius)
            if degrees == -25:
                assert mask[0].any()

    for label, side, frames in execute(a, observe):
        _, r = frames[-1]
        if label == "mallet hover":
            active = side
        if label == "pinch":
            held = r.T @ np.array([0.044, 0, 0.003]) + [0, *slip]
        if label == "clear stand" and abs(degrees) == 16:
            # Depth changes in opposite directions after the lift.
            held += [np.copysign(0.006, degrees), -0.008, 0.004]
        if label == "over key" and targets:
            assert len(rebounds) == len(targets)
            assert (
                min((p + rot @ held)[2] for p, rot in frames) > targets[-1][2] + 0.025
            )
        if label in ("lower head", "strike", "lift head", "rebound"):
            ball = np.array([p + rot @ held for p, rot in frames])
            i = len(targets) - int(label in ("lift head", "rebound"))
            assert np.linalg.norm(ball[:, :2] - xy[i], axis=1).max() < 0.002
            if label in ("lower head", "strike"):
                assert (np.diff(ball[:, 2]) <= 1e-6).all()
            else:
                assert (np.diff(ball[:, 2]) >= -1e-6).all()
            if label == "strike":
                assert ball[0, 2] - ball[-1, 2] > 0.010
                targets.append(ball[-1])
            elif label == "rebound":
                rebounds.append(ball[-1])
    assert len(targets) == len(rebounds) == 8
    # c2f2e02 used the pickup plane even with the two opposite depth
    # slips. Wrist alignment should have no effect on contact height.
    baseline = {-16: 0.05531, 16: 0.04930}.get(degrees, 0.052)
    np.testing.assert_allclose(np.array(targets)[:, 2], baseline, atol=0.00005)
    assert np.linalg.norm(np.array(targets)[:, :2] - xy, axis=1).max() < 0.0015
    np.testing.assert_allclose(
        np.array(rebounds) - targets, np.tile([0, 0, 0.045], (8, 1)), atol=0.0005
    )
    assert (a.frames + 7) // 8 <= 46


def held_cylinder(camera, side, local):
    """Project the silhouette of a round tube held between the fingers."""
    p, r = arm.pose(camera.state, side)
    view = camera.wrists[side]
    u = np.cross(local, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(local, u)
    theta = np.linspace(0, 2 * pi, 128)
    ring = 0.012 * (np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v))
    vertices = np.vstack([ring - 0.076 * local, ring + 0.041 * local])
    uv = view.project(p + arm.TIP * r[:, 0] + vertices @ r.T)
    hull = cv2.convexHull(np.int32(np.rint(uv * 16)))
    view.rgb[:] = (101, 62, 30)
    cv2.fillConvexPoly(view.rgb, hull, (215, 218, 221), shift=4)


@pytest.mark.parametrize(
    "degrees,positions",
    [
        (-20, [(-0.24, -0.04, 46), (0.17, -0.074, 96), (0.29, 0.021, 123)]),
        (0, [(-0.278, 0.02, 86), (-0.155, -0.06, 110), (0.262, -0.05, 59)]),
        (23, [(-0.255, -0.02, 124), (0.18, -0.041, 66), (0.31, -0.01, 97)]),
    ],
)
@pytest.mark.parametrize("miss,tilt", [(False, False), (True, False), (False, True)])
def test_three_vertical_insertions(degrees, positions, miss, tilt):
    a = scene("Insert the three tubes into the rack one by one.")
    c = a.camera
    if miss:
        apertures = iter([0, 0.18, 0.18, 0.18])
        a.aperture = lambda side: next(apertures)
    center = np.array([0.003, 0.049])
    yaw = np.deg2rad(degrees)
    holes = center + np.outer(np.arange(-2, 3), [np.cos(yaw), np.sin(yaw)]) * 0.033

    # Perturb just the head observation. The wrist sees the real rack
    # location and a bright floor through the openings in the top plate.
    def render_rack(view, error):
        rows = (0.0, 0.039) if degrees == 23 else (0.0,)
        cross = np.array([-np.sin(yaw), np.cos(yaw)])
        box(
            view,
            center + error - rows[-1] * 0.5 * cross,
            0.065,
            yaw,
            0.184,
            0.070 + rows[-1],
            (65, 150, 221),
        )
        for offset in rows:
            for h in holes:
                disc(view, h + error - offset * cross, 0.065, 0.014, (192, 179, 164))

    render_rack(c, np.array([0.006, -0.005]))

    def render_tubes(view):
        for x, y, angle in positions:
            theta = np.deg2rad(angle)
            if view is c:
                # Bias the head estimate of the grip axis. The wrist must
                # recover the actual orientation and center before pickup.
                x, y = np.array([x, y]) + 0.004 * np.array(
                    [-np.sin(theta), np.cos(theta)]
                )
                theta += 0.04
            axis = np.array([np.cos(theta), np.sin(theta)])
            box(view, [x, y], 0.012, theta, 0.116, 0.024, (222, 226, 231))
            box(view, [x, y] + 0.063 * axis, 0.012, theta, 0.010, 0.029, (247, 139, 64))

    render_tubes(c)

    loaded = None

    def observe(camera):
        for view in camera.wrists.values():
            view.rgb[:] = (115, 68, 38)
            render_tubes(view)
            render_rack(view, np.zeros(2))
        if loaded is not None:
            held_cylinder(camera, loaded, local)

    picked, inserted, arms = [], [], []
    for label, side, frames in execute(a, observe):
        p, r = frames[-1]
        if label == "pinch":
            source = min(positions, key=lambda xyz: np.linalg.norm(p[:2] - xyz[:2]))
            picked.append(source)
            arms.append(side)
            theta = np.deg2rad(source[2])
            axis = np.array([np.cos(theta), np.sin(theta), 0])
            local = r.T @ axis
            length = (p[:2] - source[:2]) @ axis[:2] + 0.058
            assert abs(length - 0.076) < 0.003
            assert abs(local[1]) < 0.025
            assert abs((p[:2] - source[:2]) @ [-axis[1], axis[0]]) < 0.002
        if label == "lift tube" and tilt:
            # A few degrees of pitch and roll create several mm of tip
            # error even if the fingers are exactly over the target hole.
            loaded = side
            local = arm.rot(0, 0.042) @ arm.rot(1, np.copysign(0.054, degrees)) @ local
        if label == "turn tube":
            loaded = None
        if label in ("turn tube", "vertical"):
            assert min((tip - length * rot @ local)[2] for tip, rot in frames) > 0.065
        if label in (
            "align hole",
            "guide",
            "enter",
            "insert",
            "open",
            "withdraw",
            "up",
        ):
            for tip, rot in frames:
                bottom = tip - length * rot @ local
                assert (rot @ local)[2] > 0.999
                assert np.min(np.linalg.norm(holes[::2] - bottom[:2], axis=1)) < 0.0015
            if label == "guide":
                assert len(frames) >= 4
                assert 0.054 < bottom[2] < 0.062
            if label == "insert":
                inserted.append(bottom)
                assert 0 < bottom[2] < 0.008
    assert len(picked) == 3 + int(miss)
    assert len(set(picked)) == len(inserted) == 3
    assert len(set(arms)) == 2 and arms[0] != arms[-1]
    np.testing.assert_allclose(
        sorted([list(p[:2]) for p in inserted]), holes[::2], atol=0.0015
    )
    for key, value in a.home.items():
        np.testing.assert_allclose(a.hold[key], value, atol=1e-6)
    assert 8 * ((a.frames + 7) // 8) <= (420 if miss or tilt else 390)


@pytest.mark.parametrize("columns", [5, 6])
@pytest.mark.parametrize("degrees", [-26, 18])
def test_tilted_grid(columns, degrees):
    yaw = np.deg2rad(degrees)
    axis, cross = arm.rot(2, yaw)[:2, :2].T
    center = np.array([0.013, 0.028])
    rack = SimpleNamespace(
        xy=center, jaw=yaw - pi / 2, l=(columns + 0.55) * 0.033, w=0.091
    )
    rear = (
        center
        + 0.020 * cross
        + np.outer(np.arange(columns) - (columns - 1) / 2, axis) * 0.033
    )
    front = rear - 0.040 * cross
    actual = rear[:5:2]
    chosen = precision.rack_row(rack, list(front) + list(rear))
    np.testing.assert_allclose(chosen, actual, atol=1e-6)
    guess = (
        actual[1] + [0.008, -0.006] + (actual - actual[1]) @ arm.rot(2, 0.065)[:2, :2].T
    )
    rgb = np.full((219, 219, 3), (62, 155, 213), np.uint8)
    valid = np.full(rgb.shape[:2], 255, np.uint8)
    for row in (front, rear):
        for i, p in enumerate(row):
            uv = tuple(np.rint(109 + (p - guess[1]) * [1000, -1000]).astype(int))
            # The eccentric dark floor alone is a biased center. The
            # shadowed blue wall and floor together trace the true bore.
            cv2.circle(rgb, uv, 14, (31, 79, 136), -1)
            cv2.circle(rgb, (uv[0] + 3, uv[1] - 2), 10, (65, 37, 23), -1)
            if row is rear and i != 2:
                cv2.circle(valid, uv, 16, 0, -1)
    camera = SimpleNamespace(wrist_metric_patch=lambda *args: (rgb, valid))
    fitted = precision.refine_holes(camera, "left", guess)
    assert np.linalg.norm(fitted - actual, axis=1).max() < 0.0015
    assert np.linalg.norm(np.diff(fitted, axis=0), axis=1).min() > 0.060


def test_full_small_row_cannot_displace_partial_large_row():
    c = scene("tubes rack").camera
    yaw = np.deg2rad(14)
    axis, cross = arm.rot(2, yaw)[:2, :2].T
    center = np.array([0.0, 0.035])
    box(c, center, 0.065, yaw, 0.184, 0.091, (65, 150, 221))
    large = center + 0.020 * cross + np.outer(np.arange(-2, 3), axis) * 0.033
    for i, p in enumerate(large):
        disc(c, p - 0.040 * cross, 0.065, 0.0085, (68, 43, 32))
        if i not in (1, 4):
            disc(c, p, 0.065, 0.014, (68, 43, 32))
    _, chosen = precision.tubes(c)
    assert np.max(np.linalg.norm(chosen - large[::2], axis=1)) < 0.002
