"""RGB and ideal-grip kinematic probes, independent of the simulator.

R17 ep9 returned five doll candidates even when two were table or arm
fragments. Both isolated digit crops already passed the template reader.
When counts or labels look right but a placement fails, check source
locations and inject an empty lift while holding RGB fixed. This can
distinguish selection errors from abandoned retries in static scenes.
Only live contact tests can verify slip and final stability.

R21's successful and failed rows had the same number of targets. When
tool endpoints agree but the objects miss, propagate an independent
base or glyph center through the wrist transforms, then compare against
post-release RGB. This separates route error from possible contact slip.

R23 ep0 and ep3 had comparable rim fits but different final face positions.
Before biasing a shared target, replay the same approach with and without
an observed slip. A fixed correction must improve the missed placement
without shifting the successful control. This probe needs an independently
measured target and cannot establish how often physical slips occur.

R24 H0 already located the far-right 3. H98 still shows it at its
source, and the trace reports three misses without per-tile labels.
The restored head reader called the yellow 8 a 4 and read 9, 9, 4 for
the blue 4, 9, 6. Raising exposure reveals counters on the 8 and 6,
while lowering it recovers the 4. Ep0 controls for needless changes.
On dolls, ep2 included a second fragment of one duck and ep5 included
two patches of table. When counts agree but the row is wrong, compare
source-to-object correspondence before tuning the slot spacing. This
probe needs visible source landmarks and cannot diagnose contact loss.

R27 ep0 shows a large duck displaced after two reported misses. Ep9
reverses the order of the touching pair across JPEG replays. When a
count is correct but an end slot is empty, compare object identities
under changed visibility, then inject a miss with a shifted source.
This distinguishes unstable ranking from a stale retry if the source
is still visible. It cannot predict whether a grasp will hold.

Set RUHL_DIAG to use archived sheets missing from the local diag/.
"""

from dataclasses import replace
from os import environ
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from . import arm, digits, generalization, motion
from .skills import Job
from .test_hl_a import Replay, agent
from .test_r8_w1 import digit_scene, glyph, item, unseen, wrist_glyph
from .vision import proposals

DIAG = Path(__file__).resolve().parents[3] / "diag"


def sheet(task, prefix="final"):
    path = DIAG / f"{prefix}_{task}_hw.jpg"
    if not path.is_file() and "RUHL_DIAG" in environ:
        path = Path(environ["RUHL_DIAG"]) / path.name
    if not path.is_file():
        pytest.skip("Local diagnostic sheet unavailable")
    return cv2.imread(str(path))


def replay(c, instruction, openings=(), contacts=None):
    """Run actual dispatch, IK, both arms and observation barriers."""
    a = agent(c)
    a.obs = {"instruction": instruction}
    # Supply measured apertures at lift, independent of the close command.
    if callable(openings):
        a.aperture = lambda side: openings(a, side)
    else:
        readings = iter(openings)
        a.aperture = lambda side: next(readings, 0.28)
    trace = []
    for step in a.run():
        if step is None:
            a.frames += 8 - a.frames % 8
            continue
        path = []
        for _ in motion.interpolate(a.hold, step):
            a.frames += 1
            for side in step.goals:
                p, r = arm.chain(a.joints(side), c.robot[side])[-1]
                path.append(p + arm.TIP * r[:, 0] - [0, 0, c.z])
        if contacts is not None and step.label in ("pinch", "release"):
            contacts.append((path[-1], r))
        trace.append((step.label, np.array(path)))
    assert trace[-1][0] == "home"
    for k, value in a.home.items():
        np.testing.assert_allclose(a.hold[k], value)
    return a.frames, trace


def doll_scene(textured, *, tall=False, touching=False, layout=None):
    c = Replay()
    c.org = np.array([0.0, -0.65, 0.76])
    c.P = np.array([[574, 0, 320], [0, 574, 240], [0, 0, 1]]) @ c.R.T
    c.inv = np.linalg.inv(c.P)
    c.wrist_metric_patch = unseen
    if not textured:
        c.rgb[:] = (145, 89, 68)
    xy = np.array(
        [
            [-0.24, -0.03],
            [-0.11, -0.215],
            [0.065, 0.067],
            [0.29, -0.06],
            [-0.385, -0.16],
        ]
    )
    widths = [0.042, 0.061, 0.067, 0.082, 0.097]
    if layout is not None:
        xy = np.array(layout) * 0.001
        widths = [0.034, 0.048, 0.063, 0.079, 0.094]
    if touching:
        xy[3] = xy[4] + [0.09, 0]
    if tall:
        widths = np.array(widths) * 0.77
    theta = np.arange(96) * np.pi / 48
    unit = np.stack((np.cos(theta), np.sin(theta)), 1)
    areas = []
    for center, width in zip(xy, widths):
        height = width * (2.10 if tall else 1.32)
        rings = [
            c.pixels(center + width * r * unit, height * z)
            for z, r in ((0, 0.23), (0.5, 0.5), (1, 0.2))
        ]
        hull = cv2.convexHull(np.vstack(rings))
        areas.append(cv2.contourArea(hull))
        if tall:
            cv2.fillConvexPoly(c.rgb, hull, (150, 20, 10))
            cv2.fillConvexPoly(
                c.rgb, cv2.convexHull(np.vstack(rings[1:])), (190, 147, 35)
            )
            uv = c.pixels(center[None, :], height)[0]
            cv2.circle(c.rgb, tuple(uv), 4, (255, 255, 188), -1)
        else:
            cv2.fillConvexPoly(c.rgb, hull, (238, 213, 32))
    if touching:
        p, q = (tuple(c.pixels(xy[i : i + 1], widths[i] * 0.66)[0]) for i in (3, 4))
        cv2.line(c.rgb, p, q, (238, 213, 32), 4)
    if not tall and layout is None:
        assert areas[1] > areas[2]
    cv2.circle(c.mask, tuple(c.pixels(xy[-1:], 0.06)[0]), 42, 255, -1)
    if textured:
        for pt, color in [
            ((0.38, -0.21), (201, 47, 118)),
            ((0.21, 0.08), (120, 235, 33)),
        ]:
            cv2.ellipse(
                c.rgb,
                tuple(c.pixels(np.array([pt]), 0.04)[0]),
                (15, 21),
                0,
                0,
                360,
                color,
                -1,
            )
    return c, xy, widths


@pytest.mark.parametrize("textured", [False, True])
def test_doll_depth_edge_and_relay(textured):
    c, xy, widths = doll_scene(textured)
    items = proposals(c)
    members = generalization.dolls(c, items)
    np.testing.assert_allclose([a.xy for a in members], xy, atol=0.006)
    np.testing.assert_allclose([a.w for a in members], widths, atol=0.005)
    jobs = generalization.order_dolls(c, items)
    heavy = [j for j in jobs if j.obj.w == members[-1].w]
    assert [j.side for j in heavy] == ["left", "right"]
    assert abs(heavy[0].dst[0]) <= 0.045
    np.testing.assert_allclose(heavy[1].obj.xy, heavy[0].dst)
    assert heavy[0].obj.h * 0.55 > 0.60 * members[-1].h
    frames, trace = replay(c, "sort nesting dolls by size")
    assert frames <= 880
    assert sum(name == "release" for name, _ in trace) == len(jobs)
    centers = np.array([a.xy for a in members])
    k = 0
    for label, path in trace:
        if label not in ("lift", "carry", "approach landing", "land", "release"):
            continue
        job = jobs[k]
        i = [a.w for a in members].index(job.obj.w)
        if label == "carry":
            assert path[:, 2].min() >= 0.16
        # Conservative vertical cylinders for the load and other dolls.
        bottom = path[:, 2] - job.obj.h * 0.55
        for j, b in enumerate(members):
            if i != j:
                gap = (
                    np.linalg.norm(path[:, :2] - centers[j], axis=1)
                    - (b.w + job.obj.w) / 2
                )
                assert np.all((bottom > b.h) | (gap > 0.002)), (k, label, j, gap.min())
        if label == "release":
            np.testing.assert_allclose(path[-1, :2], job.dst, atol=0.001)
            centers[i] = job.dst
            k += 1
    assert np.all(np.diff(centers[:, 0]) > 0.08)
    # Propagate the independent ground-truth base through both legs of
    # each rigid transfer. Checking job.dst alone hides source parallax.
    bases = xy.copy()
    for job in jobs:
        i = [a.w for a in members].index(job.obj.w)
        bases[i] += job.dst - job.obj.xy
    assert np.ptp(bases[:, 1]) < 0.004
    assert np.ptp(centers[:, 1]) < 1e-6


@pytest.mark.parametrize("tall,metallic", [(False, False), (True, True), (True, False)])
def test_touching_or_lacquered_family(tall, metallic):
    c, xy, widths = doll_scene(False, tall=tall, touching=not tall)
    if tall and not metallic:
        # Remove the red bases while preserving silhouette and median RGB.
        c.rgb[(c.rgb == (150, 20, 10)).all(2)] = (238, 192, 32)
    items = proposals(c)
    group = generalization.dolls(c, items)
    np.testing.assert_allclose([a.xy for a in group], xy, atol=0.010)
    jobs = generalization.order_dolls(c, items)
    heavy = [j for j in jobs if j.obj.w == group[-1].w]
    assert heavy
    assert all(j.z == (-0.002 if metallic else -0.001) for j in heavy)
    frames, trace = replay(c, "sort nesting dolls by size")
    if tall:
        grips = [path[-1, 2] for label, path in trace if label == "pinch"]
        assert len(grips) == len(jobs)
        for j, grip in zip(jobs, grips):
            if j.obj.w == group[-1].w:
                assert 0.50 < grip / (2.1 * widths[-1]) < 0.60
    else:
        delta = xy[-1] - xy[-2]
        axis = np.array([np.cos(heavy[0].obj.jaw), np.sin(heavy[0].obj.jaw)])
        assert abs(axis @ delta) < 0.01
    assert frames <= 880
    assert sum(k == "release" for k, _ in trace) == len(jobs)


def test_diagnostic_doll_families():
    image = sheet("sort_nesting_dolls_by_size")
    for i in range(4):
        c = Replay()
        c.rgb = cv2.resize(image[i * 240 : i * 240 + 240, :320, ::-1], (640, 480))
        group = generalization.dolls(c, proposals(c))
        assert len(group) == 5
        x = [c.project([*a.xy, a.h / 2])[0] / 2 for a in group]
        # The first frame includes fingers occluding the outside dolls.
        expected = [
            [60, 103, 243, 273, 222],
            [174, 203, 217, 260, 60],
            [230, 205, 264, 54, 99],
            [234, 107, 272, 228, 52],
        ][i]
        np.testing.assert_allclose(x, expected, atol=10)


def test_arbitrary_rotation():
    errors = []
    angles = np.random.default_rng(17).uniform(-180, 180, 24)
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        silhouettes = []
        for d in (6, 9):
            face = glyph(d, 0, font)
            x, y, w, h = cv2.boundingRect(face)
            silhouettes.append(face[y : y + h, x : x + w])
        np.testing.assert_array_equal(silhouettes[0], silhouettes[1][::-1, ::-1])
        for angle in angles:
            for value in range(10):
                mask = glyph(value, angle, font)
                predicted, yaw = digits.recognize(mask)
                if value in (6, 9):
                    # These two fonts use identical strokes under a half
                    # turn. On an unknown tile the smaller skew wins. On
                    # a re-read the original identity must survive a spin.
                    expected = value if abs(angle) <= 90 else 15 - value
                    assert predicted == expected
                    predicted, yaw = digits.recognize(mask, expected=value)
                    assert abs((np.rad2deg(yaw) - angle + 180) % 360 - 180) < 13
                if predicted != value:
                    errors.append((font, angle, value, predicted))
                elif value not in (0, 6, 8, 9):
                    assert abs((np.rad2deg(yaw) - angle + 180) % 360 - 180) < 13
    assert len(errors) <= 0.05 * len(angles) * 20, errors


def test_diagnostic_wrist_rotations():
    image = sheet("arrange_largest_number")
    # Complete silhouettes from ep1 LW and ep5 RW. Other numerals are
    # either missing from these wrist views or clipped by a finger.
    crops = [(3, 1390, 69, 130, 136), (4, 1718, 270, 82, 87), (5, 1825, 270, 90, 88)]
    errors = []
    for value, x, y, w, h in crops:
        blue, green, red = cv2.split(image[y : y + h, x : x + w].astype(float))
        mask = np.uint8(
            (np.minimum(red, green) - blue > 70) if value == 3 else (blue - red > 65)
        )
        _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        mask = np.uint8(ids == 1 + stats[1:, 4].argmax())
        for angle in range(7, 360, 17):
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.78)
            rotated = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
            pred, _ = digits.recognize(rotated)
            if pred != value:
                errors.append((value, angle, pred))
    assert len(errors) <= 0.05 * len(crops) * len(range(7, 360, 17)), errors


@pytest.mark.parametrize(
    "textured,values",
    [(False, [9, 1, 4, 2, 0]), (True, [9, 1, 4, 2, 0]), (False, [1, 5, 3, 4, 7])],
)
def test_full_digit_rollout(textured, values):
    c, centers = digit_scene(
        values, table=(39, 147, 122) if textured else (142, 86, 61)
    )
    if textured:
        y, x = np.indices(c.mask.shape)
        noise = 9 * np.sin(x / 13 + y / 6) + 8 * np.cos(y / 4)
        c.rgb = np.uint8(np.clip(c.rgb.astype(float) + noise[..., None], 0, 255))
        for xy, col in [
            ((0.24, -0.19), (212, 55, 27)),
            ((-0.23, -0.06), (201, 54, 163)),
        ]:
            cv2.rectangle(c.rgb, (*c.pixels(np.array([xy]), 0.015)[0], 25, 42), col, -1)
    items = proposals(c)
    row = digits.pads(c, items)
    assert len(row) == 5
    assert np.all(np.diff([p.xy[0] for p in row]) > 0.06)
    found = digits.numbers(c, items)
    assert len(found) == 5
    assert max(a.xy[0] for a, _, _ in found) > 0.4
    views = [wrist_glyph(v, t) for v, t in zip(values, (-25, 30, 0, -10, 20))]

    def wrist(side, xy, z, half, ppm, with_mask):
        if half == 0.048:
            i = np.linalg.norm(np.asarray(centers) - xy, axis=1).argmin()
            return views[i]
        return unseen(side, xy, z, half, ppm, with_mask)

    c.wrist_metric_patch = wrist
    with patch.object(motion, "transfer", wraps=motion.transfer) as move:
        frames, trace = replay(c, "arrange the largest number")
    assert frames <= 920
    assert sum(label == "read digit" for label, _ in trace) == 5
    assert sum(label == "release" for label, _ in trace) == 5
    jobs = sorted(
        (call.args[1] for call in move.call_args_list), key=lambda j: j.dst[0]
    )
    assert [j.digit for j in jobs] == sorted(values, reverse=True)
    for j, p in zip(jobs, row):
        np.testing.assert_allclose(j.dst, p.xy)
        i = values.index(j.digit)
        np.testing.assert_allclose(j.obj.xy, centers[i], atol=0.005)
        assert abs(np.rad2deg(j.turn) + (-25, 30, 0, -10, 20)[i]) < 9


def test_diagnostic_pad_and_source_counts():
    image = sheet("arrange_largest_number")
    for i, expected in enumerate(
        ([83, 102, 176, 221], [72, 81, 87, 196, 254], [94, 107, 209, 224])
    ):
        c = Replay()
        c.rgb = cv2.resize(image[i * 240 : i * 240 + 240, :320, ::-1], (640, 480))
        items = proposals(c)
        assert len(digits.pads(c, items)) == len(expected)
        sources = digits.numbers(c, items)
        actual = sorted(c.project([*a.xy, a.h])[0] / 2 for a, _, _ in sources)
        np.testing.assert_allclose(actual, expected, atol=4)


def test_missing_rim_proposal_and_edge_seven_retry():
    # Remove all circle proposals, keeping the pixels. Recover by rim
    # support rather than assuming five equally spaced landing positions.
    c, _ = digit_scene([3, 0, 6, 1, 7])
    row = digits.pads(c, [])
    np.testing.assert_allclose(
        [p.xy[0] for p in row], np.arange(-2, 3) * 0.073, atol=0.003
    )
    a = agent(c)
    a.obs = {"instruction": "arrange the largest number", "state": {}}
    # Drive the actual aperture reader with an empty first lift, then
    # successful grips. Check every command, including the final reset.
    del a.aperture
    pinches = 0
    releases = []
    for step in a.run():
        if step is None:
            a.frames += 8 - a.frames % 8
            continue
        for _ in motion.interpolate(a.hold, step):
            a.frames += 1
        if step.label == "pinch":
            pinches += 1
        if step.label == "lift":
            side = next(iter(step.goals))
            a.obs["state"][side + "_ee_joint_state"] = [0 if pinches == 1 else 0.24]
        if step.label == "release":
            side, (q, g) = next(iter(step.goals.items()))
            p, r = arm.chain(q, c.robot[side])[-1]
            releases.append(p + arm.TIP * r[:, 0])
            assert abs(r[2, 1]) * 0.044 * g < 0.002
    assert pinches == 6
    assert len(releases) == 5
    np.testing.assert_allclose(releases[0][:2], row[0].xy, atol=0.006)
    assert a.frames <= 920


def diagnostic_head(task, row, column=0, prefix="r17"):
    image = sheet(task, prefix)
    x, y = 320 * column, 240 * row
    c = Replay()
    c.rgb = cv2.resize(image[y : y + 240, x : x + 320, ::-1], (640, 480))
    c.wrist_metric_patch = unseen
    return c


def test_r17_row_depth_control_and_replan():
    # ep2 is the successful control. The failure really has a displaced
    # fifth base, so a model that simply snaps observations to a line fails.
    for row in (0, 1):
        c = diagnostic_head("sort_nesting_dolls_by_size", row, 3)
        items = proposals(c)
        group = generalization.dolls(c, items)
        assert len(group) == 5
        ys = np.array([a.xy[1] for a in group])
        if row == 0:
            assert np.ptp(ys) < 0.004
        else:
            assert ys[-1] - np.median(ys[:-1]) > 0.015

    # Replay ep0 from its initial image. Measure the final releases via
    # forward kinematics and discard any intermediate relay landing.
    c = diagnostic_head("sort_nesting_dolls_by_size", 1)
    jobs = generalization.order_dolls(c, proposals(c))
    frames, trace = replay(c, "sort nesting dolls by size")
    releases = [p[-1] for k, p in trace if k == "release"]
    assert frames <= 880
    assert len(releases) == len(jobs)
    final = {j.obj.w: pose for j, pose in zip(jobs, releases)}
    assert len(final) == 5
    poses = np.array([final[w] for w in sorted(final)])
    assert np.all(np.diff(poses[:, 0]) > 0.030)
    assert np.ptp(poses[:, 1]) < 0.004


@pytest.mark.parametrize("column", [0, 1])
def test_r17_touching_ducks(column):
    c = diagnostic_head("sort_nesting_dolls_by_size", 2, column)
    items = proposals(c)
    group = generalization.dolls(c, items)
    assert len(group) == 5
    # Counting alone would accept a wood-grain fragment or a gripper.
    pixels = [c.project([*a.xy, 0.49 * a.h]) / 2 for a in group]
    np.testing.assert_allclose(pixels[:3], [[258, 136], [217, 140], [258, 108]], atol=4)
    pair = [[46, 113], [62, 129]] if column == 0 else [[47, 116], [70, 139]]
    np.testing.assert_allclose(pixels[3:], pair, atol=5)
    jobs = generalization.order_dolls(c, items)
    frames, trace = replay(c, "sort nesting dolls by size")
    assert sum(label == "release" for label, _ in trace) == len(jobs) >= 5
    assert frames <= 880


def test_r17_shiny_waist_and_base_landing():
    c = diagnostic_head("sort_nesting_dolls_by_size", 3)
    items = proposals(c)
    group = generalization.dolls(c, items)
    assert len(group) == 5
    # The right finger hides most of the largest body at H 0%.
    x = [c.project([*a.xy, a.h / 2])[0] / 2 for a in group]
    np.testing.assert_allclose(x, [114, 209, 257, 65, 245], atol=6)
    assert group[-1].h > 1.8 * group[-1].w
    jobs = generalization.order_dolls(c, items)
    frames, trace = replay(c, "sort nesting dolls by size")
    assert frames <= 880
    releases = [path[-1] for label, path in trace if label == "release"]
    assert len(releases) == len(jobs)
    grips = [path[-1, 2] for label, path in trace if label == "pinch"]
    assert len(grips) == len(jobs)
    for job, pose, grip in zip(jobs, releases, grips):
        if job.obj.w == group[-1].w:
            assert 0.51 < grip / group[-1].h < 0.60
            np.testing.assert_allclose(pose, [*job.dst, grip + 0.001], atol=0.0005)


def check_hook(mask, value):
    for angle in range(0, 360, 15):
        matrix = cv2.getRotationMatrix2D((48, 48), angle, 0.86)
        rotated = cv2.warpAffine(mask, matrix, (96, 96))
        contours = cv2.findContours(
            rotated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        outline = max(contours, key=cv2.contourArea)
        assert digits._one_or_seven(outline) == value, (value, angle)
        assert digits.recognize(rotated)[0] == value, (value, angle)


@pytest.mark.parametrize("value", [1, 7])
def test_molded_hook_rotations(value):
    path = (
        [(32, 35), (40, 30), (40, 64)] if value == 1 else [(23, 30), (47, 30), (32, 64)]
    )
    # 2 shapes x 3 stroke widths x 24 angles, even without old sheets.
    for width in (11, 13, 15):
        mask = np.zeros((96, 96), np.uint8)
        cv2.polylines(mask, [np.int32(path)], False, 1, width)
        check_hook(mask, value)


@pytest.mark.parametrize("value,x,y", [(7, 1431, 86), (1, 1757, 557)])
def test_r17_wrist_hook_rotations(value, x, y):
    # ep3 LW at 35% and ep9 RW at 55%, including the inverted one.
    image = sheet("arrange_largest_number", "r17")
    b, g, r = cv2.split(image[y - 48 : y + 48, x - 48 : x + 48].astype(float))
    binary = np.uint8(np.minimum(r, g) - b > 90)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(binary)
    mask = np.uint8(ids == 1 + stats[1:, 4].argmax())
    check_hook(mask, value)

    # Also pass the color crop through the wrist exposure vote. Approximate
    # the metric view by scaling the full crop to a 60 mm square.
    crop = image[y - 48 : y + 48, x - 48 : x + 48, ::-1]
    rgb = np.full((97, 97, 3), np.median(crop.reshape(-1, 3), axis=0), np.uint8)
    rgb[18:78, 18:78] = cv2.resize(crop, (60, 60))
    c = Replay()
    c.wrist_metric_patch = lambda *args: (rgb, np.full((97, 97), 255, np.uint8))
    source = item(height=0.014)
    source.color = np.median(crop[mask > 0], axis=0)
    prediction, pose = digits.read_wrist(c, "left" if value == 7 else "right", source)
    assert prediction == value
    assert np.cos(pose.jaw) * (1 if value == 7 else -1) > 0.7


@pytest.mark.parametrize(
    "row,values", [(0, [7, 8, 0, 4]), (1, [1, 3, 5, 4, 7]), (2, [5, 1, 0, 3])]
)
@pytest.mark.parametrize("failures", [1, 2])
def test_r17_digits_with_wrist_and_far_retry(row, values, failures):
    # Only sparse wrist frames survive in the sheet. Use the real head
    # sources and rims with independent synthetic views at each scan.
    c = diagnostic_head("arrange_largest_number", row)
    items = proposals(c)
    pads = digits.pads(c, items)
    found = digits.numbers(c, items)
    assert len(pads) == len(found) == len(values)
    sources = sorted((a.xy for a, _, _ in found), key=lambda p: p[0])
    views = [wrist_glyph(d, angle) for d, angle in zip(values, (-15, 25, -10, 20, 15))]

    def wrist(side, xy, z, half, ppm, with_mask):
        if half == 0.048:
            # Keep the tile fixed in world coordinates when a retry
            # requests a patch centered on the refined observation.
            i = np.linalg.norm(sources - xy, axis=1).argmin()
            rgb, valid = views[i]
            delta = (sources[i] - xy) * [1000, -1000]
            return cv2.warpAffine(
                rgb, np.c_[np.eye(2), delta], (97, 97), borderMode=cv2.BORDER_REPLICATE
            ), valid
        return unseen(side, xy, z, half, ppm, with_mask)

    c.wrist_metric_patch = wrist
    # Trigger an empty lift at the far-right source irrespective of
    # which pad must be filled first for finger clearance.
    missed = 0

    def openings(a, side):
        nonlocal missed
        p, r = arm.chain(a.joints(side), c.robot[side])[-1]
        tip = p + arm.TIP * r[:, 0]
        if missed < failures and tip[0] > 0.20 and tip[2] > 0.04:
            missed += 1
            return 0.0
        return 0.27

    with patch.object(motion, "transfer", wraps=motion.transfer) as move:
        frames, trace = replay(c, "arrange the largest number", openings)
    assert frames <= 920
    assert sum(k == "read digit" for k, _ in trace) == len(values) + failures - 1
    assert sum(k == "miss" for k, _ in trace) == failures
    releases = [p[-1] for k, p in trace if k == "release"]
    assert len(releases) == len(values)
    jobs = [call.args[1] for call in move.call_args_list]
    assert len(jobs) == len(values) + failures
    far = [i for i, j in enumerate(jobs) if j.obj.xy[0] > 0.20]
    assert len(far) == failures + 1
    assert all(jobs[i].digit == values[-1] for i in far)
    jobs = [j for i, j in enumerate(jobs) if i not in far[:-1]]
    for j, pose in zip(jobs, releases):
        assert abs(pose[2] - 0.009) < 0.0005
        center = pose[:2] - motion.drop_offset(j, j.obj.grasp_offset)
        np.testing.assert_allclose(center, j.dst, atol=0.0005)
        np.testing.assert_allclose(j.obj.xy, sources[values.index(j.digit)], atol=0.007)
    ranked = sorted(jobs, key=lambda j: j.dst[0])
    assert [j.digit for j in ranked] == sorted(values, reverse=True)
    np.testing.assert_allclose([j.dst for j in ranked], [p.xy for p in pads])


def test_touching_digit_pair():
    c, _ = digit_scene([7, 8, 0, 4, 1])
    c.rgb[270:] = [130, 82, 55]
    centers = [
        (-0.28, -0.15),
        (-0.242, -0.15),
        (0.1, -0.21),
        (0.30, -0.12),
        (0.37, -0.19),
    ]
    for d, xy in zip([7, 8, 0, 4, 1], centers):
        u, v = c.pixels(np.array([xy]), 0.015)[0]
        mask = glyph(d, 0)
        x, y, w, h = cv2.boundingRect(mask)
        tile = c.rgb[v - h // 2 : v - h // 2 + h, u - w // 2 : u - w // 2 + w]
        tile[mask[y : y + h, x : x + w] > 0] = (36, 64, 206)
    cv2.line(c.rgb, (231, 355), (248, 355), (36, 64, 206), 2)
    c.mask[:] = 255
    found = digits.numbers(c, [])
    assert len(found) == 5
    actual = sorted([a.xy for a, _, _ in found], key=lambda p: p[0])
    np.testing.assert_allclose(actual, centers, atol=0.006)


# H0 source layouts in mm, estimated from the contact sheets. Render calibrated
# silhouettes so the base position is known independently of the estimator.
@pytest.mark.parametrize(
    "layout,tall",
    [
        ([(-40, -10), (-150, -170), (320, -50), (220, -170), (-340, -50)], False),
        ([(50, -20), (145, -25), (170, -160), (300, -124), (-300, -130)], False),
        ([(308, -125), (171, -145), (330, -18), (-380, -45), (-290, -120)], False),
        ([(-325, -33), (135, -134), (-310, -114), (-118, -155), (317, -110)], True),
    ],
    ids=["ep2", "ep0", "ep9", "ep5"],
)
def test_r21_textured_base_alignment(layout, tall):
    c, bases, widths = doll_scene(True, tall=tall, layout=layout)
    widths = np.asarray(widths)
    items = proposals(c)
    group = generalization.dolls(c, items)
    np.testing.assert_allclose([a.xy for a in group], bases, atol=0.003)
    np.testing.assert_allclose([a.w for a in group], widths, atol=0.005)
    jobs = generalization.order_dolls(c, items)
    contacts = []
    frames, _ = replay(c, "sort nesting dolls by size", contacts=contacts)
    assert frames <= 760
    assert len(contacts) == 2 * len(jobs)
    # Transport the actual bases from the renderer, through any intermediate
    # regrasp. Perfect tool endpoints alone cannot detect parallax error.
    for job, (pick, start), (drop, end) in zip(jobs, contacts[::2], contacts[1::2]):
        i = [a.w for a in group].index(job.obj.w)
        gap = 0.001 if tall and i == 4 else 0.002
        assert abs(drop[2] - pick[2] - gap) < 0.0005
        offset = start.T @ (np.r_[bases[i], 0] - pick)
        bases[i] = (drop + end @ offset)[:2]
    assert len(jobs) <= 6
    assert np.ptp(bases[:, 0]) <= 0.420
    assert np.ptp(bases[:, 1]) < 0.003
    assert np.max(np.abs(bases[:, 1] - jobs[-1].dst[1])) < 0.003
    assert np.all(np.diff(bases[:, 0]) >= (widths[1:] + widths[:-1]) / 2 + 0.018)


@pytest.mark.parametrize("row", range(4), ids=["ep2", "ep0", "ep9", "ep5"])
def test_r21_doll_head_releases(row):
    c = diagnostic_head("sort_nesting_dolls_by_size", row, prefix="r21")
    items = proposals(c)
    group = generalization.dolls(c, items)
    pixels = [c.project([*a.xy, 0.49 * a.h])[0] / 2 for a in group]
    # Verify all five source locations despite the arms in the first frame.
    expected = [
        [149, 110, 257, 236, 54],
        [174, 202, 217, 259, 60],
        # Same touching pair as R17/R24. H25 shows the larger
        # foreground body moved first, with the rear one still at u=45.
        [258, 216, 258, 45, 61],
        [65, 203, 61, 120, 263],
    ][row]
    np.testing.assert_allclose(pixels, expected, atol=5)
    jobs = generalization.order_dolls(c, items)
    frames, trace = replay(c, "sort nesting dolls by size")
    assert frames <= 760
    poses = [p[-1] for label, p in trace if label == "release"]
    assert len(poses) == len(jobs)
    final = {j.obj.w: p for j, p in zip(jobs, poses)}
    row_xy = np.array([final[a.w][:2] for a in group])
    assert len(jobs) <= (6 if row != 3 else 5)
    assert np.ptp(row_xy[:, 0]) <= 0.420
    # Keep the compact span while reserving more room for the large pair.
    gaps = np.diff(row_xy[:, 0])
    assert gaps[-1] >= 0.128 and gaps.min() > 0.085
    assert np.ptp(row_xy[:, 1]) < 0.003
    widths = np.array([a.w for a in group])
    assert np.all(np.diff(row_xy[:, 0]) >= (widths[1:] + widths[:-1]) / 2 + 0.018)


def test_centered_finger_band_on_curved_and_branched_digits():
    for digit in (0, 4, 5, 6, 9):
        for angle in (-35, 0, 35):
            mask = glyph(digit, angle)
            value, obj = digits.glyph_pose(item(), mask, [48, 48], 1000)
            assert value == digit
            # Outer contacts of two 24 mm fingertips should engage
            # together, even when the closest stroke is off-center.
            face = (np.argwhere(mask)[:, ::-1] - 48) * [0.001, -0.001]
            fingers = (face - obj.xy - obj.grasp_offset) @ arm.rot(2, obj.jaw)[:2, :2]
            band = fingers[np.abs(fingers[:, 1]) <= 0.012, 0]
            assert abs((band.max() + band.min()) / 2) < 0.001


@pytest.mark.parametrize(
    "row,values,pad_v,escaped",
    [
        (0, [5, 1, 0, 3], 113.75, None),
        (1, [7, 8, 0, 4], 114.5, 4),
        (2, [7, 1, 9, 0], 112.75, 0),
        (3, [1, 4, 9, 0, 6], 113.75, 9),
    ],
    ids=["ep9", "ep3", "ep8", "ep4"],
)
def test_r21_pad_centers_and_escaped_faces(row, values, pad_v, escaped):
    task = "arrange_largest_number"
    c = diagnostic_head(task, row, prefix="r21")
    found = digits.numbers(c, proposals(c))
    assert len(found) == len(values)
    # Independent rim centers measured in the 320x240 sheet.
    u = (
        [130.8, 150, 169.3, 188.6]
        if len(values) == 4
        else [121, 140.3, 159.6, 178.8, 198.1]
    )
    pads = c.xy(2 * np.column_stack((u, np.full(len(u), pad_v))), 0.003)
    np.testing.assert_allclose([p for _, p, _ in found], pads, atol=0.0015)
    sources = sorted((a.xy for a, _, _ in found), key=lambda xy: xy[0])
    angles = np.deg2rad([28, -32, 17, 43, -15])

    # The sheet lacks synchronized wrist scans. Supply independent directed
    # poses and stress the transfer with eccentric 10-18 mm rim/leg grips.
    def scan(agent, obj):
        i = np.linalg.norm(sources - obj.xy, axis=1).argmin()
        yaw = angles[i]
        offset = np.array([0.010 + 0.001 * i, -0.010])
        yield None
        return values[i], replace(obj, jaw=yaw, grasp_offset=offset)

    with (
        patch.object(digits, "_read_source", scan),
        patch.object(motion, "transfer", wraps=motion.transfer) as transfer,
    ):
        frames, trace = replay(c, "arrange the largest number")
    assert frames <= 1050
    jobs = [call.args[1] for call in transfer.call_args_list]
    assert sorted(j.digit for j in jobs) == sorted(values)
    k = 0
    for label, path in trace:
        if label == "pinch":
            pick = path[-1, :2]
        elif label == "lift":
            assert np.max(np.linalg.norm(path[:, :2] - pick, axis=1)) < 0.0005
        elif label == "carry":
            assert path[:, 2].min() >= 0.14
        elif label == "release":
            job = jobs[k]
            i = values.index(job.digit)
            angle = -angles[i]
            offset = pick - sources[i]
            assert 0.010 <= np.linalg.norm(offset) <= 0.018
            center = path[-1, :2] - arm.rot(2, angle)[:2, :2] @ offset
            slot = sorted(values, reverse=True).index(job.digit)
            np.testing.assert_allclose(center, pads[slot], atol=0.0015)
            drop = path[-1, :2]
            k += 1
        elif label == "withdraw":
            assert np.max(np.linalg.norm(path[:, :2] - drop, axis=1)) < 0.0005
    assert k == len(values)
    final = diagnostic_head(task, row, 3, "r21")
    color = np.median([a.color for a, _, _ in found], axis=0)
    fixes = digits._displaced(final, jobs, color)
    if escaped is None:
        assert not fixes
    else:
        assert fixes[0][1].digit == escaped


def test_cross_table_carry_clears_row_between_waypoints():
    # Long reach where 150 mm endpoint clearance dipped below 140 mm.
    c = Replay()
    a = agent(c)
    face = replace(
        item(0.034, 0.045, 0.014),
        xy=np.array([0.368, -0.077]),
        jaw=-1.37,
        grasp_offset=np.array([-0.003, 0.011]),
    )
    job = Job(face, np.array([-0.114, -0.014]), 0.003, "digit", -face.jaw, digit=3)
    heights = []
    for step in digits._place(a, job):
        if step is None:
            continue
        side = next(iter(step.goals))
        for _ in motion.interpolate(a.hold, step):
            if step.label == "carry":
                p, r = arm.chain(a.joints(side), c.robot[side])[-1]
                heights.append(p[2] + arm.TIP * r[2, 0] - c.z)
    assert min(heights) >= 0.14


@pytest.mark.parametrize("confirmed", [True, False])
def test_r21_recheck_fourth_pad_after_slip(confirmed):
    task = "arrange_largest_number"
    initial = diagnostic_head(task, 2, prefix="r21")
    final = diagnostic_head(task, 2, 3, "r21")
    found = digits.numbers(initial, proposals(initial))
    a = agent(initial)
    a.jobs.extend(Job(obj, pad, mode="digit", digit=value) for obj, pad, value in found)
    scans = [
        wrist_glyph(value, angle)
        for value, angle in zip([7, 1, 9, 0], [15, 0, 30, -10])
    ]

    def wrist(side, xy, z, half, ppm, with_mask):
        if half == 0.048:
            return scans.pop(0)
        return unseen(side, xy, z, half, ppm, with_mask)

    initial.wrist_metric_patch = wrist
    final.wrist_metric_patch = lambda *args: wrist_glyph(0 if confirmed else 7, 20)
    releases = []
    with patch.object(motion, "transfer", wraps=motion.transfer) as transfer:
        for step in digits.scan_digits(a, a.jobs):
            if step is None:
                a.frames += 8 - a.frames % 8
                if len(releases) == 4:
                    a._camera = final
                continue
            a.frames += sum(1 for _ in motion.interpolate(a.hold, step))
            if step.label == "release":
                releases.append(step)
    assert len(releases) == 4 + int(confirmed)
    assert not scans and a.frames < 970
    if confirmed:
        correction = transfer.call_args.args[1]
        assert correction.digit == 0
        np.testing.assert_allclose(correction.dst, found[-1][1], atol=0.001)
        assert correction.obj.xy[0] > correction.dst[0] + 0.055


def metric_face(value, angle, delta=(0, 0), half=0.048):
    """Render about the upright bounds, independent of the recognized yaw."""
    mask = glyph(value, 0)
    x, y, w, h = cv2.boundingRect(mask)
    center = (x + (w - 1) / 2, y + (h - 1) / 2)
    transform = cv2.getRotationMatrix2D(center, angle, 1)
    n = round(half * 1000)
    transform[:, 2] += n - np.asarray(center) + np.asarray(delta) * [1000, -1000]
    face = cv2.warpAffine(mask, transform, (2 * n + 1,) * 2)
    rgb = np.full((*face.shape, 3), (120, 80, 60), np.uint8)
    rgb[face > 0] = [35, 58, 209]
    return rgb, np.full(face.shape, 255, np.uint8)


@pytest.mark.parametrize(
    "row,values,v,escaped",
    [
        (0, [0, 8, 7, 2], 111.75, {}),
        (2, [7, 8, 0, 4], 114.5, {8: (-175, -44)}),
        (3, [7, 1, 9, 0], 112.75, {9: (-53, 41), 0: (142, -39)}),
        (1, [5, 1, 0, 3], 113.75, {1: (-44, -179)}),
    ],
    ids=["ep0", "ep3", "ep8", "ep9"],
)
def test_r23_digit_landings_and_recovery(row, values, v, escaped):
    # Use both real head frames. Synchronized wrist views are unavailable,
    # so render directed, fixed-world faces at each head observation.
    task = "arrange_largest_number"
    initial = diagnostic_head(task, row, prefix="r23")
    final = diagnostic_head(task, row, 3, "r23")
    found = digits.numbers(initial, proposals(initial))
    assert len(found) == 4
    sources = sorted([a.xy for a, _, _ in found], key=lambda xy: xy[0])
    locations = dict(zip(values, sources))
    angles = dict(zip(values, [28, -32, 17, 43]))
    # Independent rim measurements in the original 320 x 240 sheet.
    uv = np.column_stack(([130.8, 150, 169.3, 188.6], np.full(4, v)))
    pads = initial.xy(2 * uv, 0.003)
    ranked = sorted(values, reverse=True)
    a = agent(initial)
    a.obs = {"instruction": "Arrange the largest number"}
    releases = []

    def wrist(side, xy, z, half, ppm, with_mask):
        if half != 0.048:
            return unseen(side, xy, z, half, ppm, with_mask)
        value = min(locations, key=lambda d: np.linalg.norm(locations[d] - xy))
        return metric_face(value, angles[value], locations[value] - xy)

    initial.wrist_metric_patch = final.wrist_metric_patch = wrist
    missed = False
    with patch.object(motion, "transfer", wraps=motion.transfer) as transfer:

        def aperture(side):
            nonlocal missed
            # Reproduce the empty lift before ep9's escaped thin digit.
            if row == 1 and not missed and transfer.call_args.args[1].digit == 1:
                missed = True
                return 0.0
            return 0.25

        a.aperture = aperture
        for step in a.run():
            if step is None:
                a.frames += 8 - a.frames % 8
                if len(releases) == 4 and a.camera is initial:
                    a._camera = final
                    for value, position in escaped.items():
                        locations[value] = np.asarray(position) * 0.001
                        angles[value] = 20
                continue
            a.frames += sum(1 for _ in motion.interpolate(a.hold, step))
            if step.label not in ("pinch", "release"):
                continue
            job = transfer.call_args.args[1]
            side = next(iter(step.goals))
            p, r = arm.chain(a.joints(side), a.camera.robot[side])[-1]
            tip = p + arm.TIP * r[:, 0]
            if step.label == "pinch":
                offset = r.T @ (np.r_[locations[job.digit], 0.0] - tip)
                if job.digit == 1:
                    axis = arm.rot(2, np.deg2rad(angles[1]))[:, 0]
                    assert abs(r[:, 1] @ axis) > 0.94
            else:
                center = (tip + r @ offset)[:2]
                slot = ranked.index(job.digit)
                assert np.linalg.norm(center - pads[slot]) < 0.004
                releases.append(job.digit)
    assert missed == (row == 1)
    assert sorted(releases[:4], reverse=True) == ranked
    assert sorted(releases[4:]) == sorted(escaped)
    assert a.frames <= 1050


@pytest.mark.parametrize("value,shift", [(8, -0.015), (0, 0.015), (1, 0.015)])
def test_recenter_on_wood(value, shift):
    c = Replay()
    a = agent(c)
    dst = np.array([-0.104 if shift < 0 else 0.104, -0.012])
    obj = replace(item(height=0.014), color=np.array([35, 58, 209]))
    job = Job(obj, dst, 0.003, "digit", digit=value)
    side = "left" if shift < 0 else "right"
    c.wrist_metric_patch = lambda *args: metric_face(7, 0, (shift, 0), 0.046)
    assert digits.pad_correction(c, side, job) is None
    c.wrist_metric_patch = lambda *args: metric_face(value, 0, (shift, 0), 0.046)
    fix = digits.pad_correction(c, side, job)
    assert fix is not None
    contacts = []
    for step in digits._place(a, fix, False, support=job.z):
        if step is None:
            continue
        for _ in motion.interpolate(a.hold, step):
            pass
        if step.label in ("pinch", "release"):
            p, r = arm.chain(a.joints(side), c.robot[side])[-1]
            contacts.append((p + arm.TIP * r[:, 0], r))
    (pick, start), (drop, end) = contacts
    np.testing.assert_allclose([pick[2], drop[2]], [0.0085, 0.009], atol=0.0004)
    base = np.r_[dst + [shift, 0], 0.003]
    center = drop + end @ start.T @ (base - pick)
    assert np.linalg.norm(center[:2] - dst) < 0.004


@pytest.mark.parametrize("tall", [False, True])
def test_random_tabletop_doll_family(tall):
    # Change the grain, color and illumination under identical objects.
    c, xy, widths = doll_scene(True, tall=tall)
    # Even a same-finish silhouette behind the work area is a distractor.
    for point in [(-0.28, 0.108), (0.34, 0.11), (-0.15, 0.13)]:
        uv = tuple(c.pixels(np.array([point]), 0.036)[0])
        color = (190, 147, 35) if tall else (238, 213, 32)
        cv2.ellipse(c.rgb, uv, (12, 17), 0, 0, 360, color, -1)
    table = c.rgb[:, :, 1].astype(int) - c.rgb[:, :, 0] == 55
    y, x = np.indices(table.shape)
    rng = np.random.default_rng(24)
    for base in ([89, 55, 29], [127, 151, 157], [72, 56, 142]):
        texture = 24 * np.sin(x / 11 + y / 4) + 21 * np.cos(y / 6)
        texture += rng.normal(0, 12, table.shape)
        c.rgb[table] = np.uint8(np.clip(base + texture[table, None], 0, 255))
        group = generalization.dolls(c, proposals(c))
        np.testing.assert_allclose([a.xy for a in group], xy, atol=0.003)
        np.testing.assert_allclose([a.w for a in group], widths, atol=0.005)


def test_one_pinches_across_stem_below_hook():
    for width in (8, 11, 13, 15):
        mask = np.zeros((96, 96), np.uint8)
        cv2.polylines(mask, [np.int32([(32, 35), (40, 30), (40, 64)])], False, 1, width)
        for angle in (0, 30, 60, 120):
            transform = cv2.getRotationMatrix2D((48, 48), angle, 1)
            face = cv2.warpAffine(mask, transform, (96, 96))
            value, obj = digits.glyph_pose(item(), face, [48, 48], 1000)
            assert value == 1
            grip = obj.xy + obj.grasp_offset
            local = grip @ arm.rot(2, np.deg2rad(angle))[:2, :2]
            # The straight stem is at u=40, 8 mm left of the patch origin.
            assert abs(local[0] + 0.008) < 0.001
            assert -0.010 < local[1] < 0


@pytest.mark.parametrize(
    "prefix,row,values,pixels,rim_y",
    [
        (
            "r24",
            0,
            [0, 8, 7, 2],
            [(72, 115), (93, 142), (111, 123), (223, 135)],
            111.75,
        ),
        (
            "r24",
            1,
            [7, 8, 0, 4],
            [(85, 129), (106, 124), (180, 138), (229, 137)],
            114.5,
        ),
        (
            "r24",
            2,
            [5, 1, 0, 3],
            [(67, 118), (147, 149), (174, 145), (247, 122)],
            113.75,
        ),
        (
            "r24",
            3,
            [1, 4, 9, 0, 6],
            [(95, 128), (168, 149), (208, 154), (222, 139), (236, 117)],
            113.75,
        ),
        (
            "r27",
            0,
            [8, 0, 1, 5],
            [(95, 110), (108, 129), (210, 118), (225, 135)],
            116.25,
        ),
        ("r27", 1, [7, 1, 3, 0], [(84, 129), (103, 133), (176, 144), (221, 134)], 117),
        (
            "r27",
            2,
            [5, 1, 0, 3],
            [(67, 118), (147, 149), (174, 145), (247, 122)],
            113.75,
        ),
        (
            "r27",
            3,
            [1, 4, 9, 0, 6],
            [(95, 128), (168, 149), (208, 154), (222, 139), (236, 117)],
            113.75,
        ),
    ],
    ids=[
        "r24-ep0",
        "r24-ep3",
        "r24-ep9",
        "r24-ep4",
        "r27-ep6",
        "r27-ep1",
        "r27-ep9",
        "r27-ep4",
    ],
)
def test_digit_sources_and_upright_transfers(prefix, row, values, pixels, rim_y):
    # Actual H0 RGB only. No wrist labels or poses supplied to the policy.
    task = "arrange_largest_number"
    c = diagnostic_head(task, row, prefix=prefix)
    if prefix == "r27":
        c.mask[180:330, :175] = 255
        c.mask[180:330, 450:] = 255
    found = digits.numbers(c, proposals(c))
    ordered = sorted(values, reverse=True)
    assert [d for _, _, d in found] == ordered
    faces = {d: a for a, _, d in found}
    uv = [c.project([*faces[d].xy, faces[d].h]) / 2 for d in values]
    np.testing.assert_allclose(uv, pixels, atol=2)
    u = (
        [130.8, 150, 169.3, 188.6]
        if len(values) == 4
        else [121, 140.3, 159.6, 178.8, 198.1]
    )
    if prefix == "r27" and row in (0, 1):
        # These two rows are closer. Fit the pale rim ellipses on H0.
        # cv2.resize maps a source pixel center u to 2*u+0.5.
        u = np.array([130.45, 149.8, 169.1, 188.65]) + 0.25
        rim_y += 0.25
    pads = c.xy(2 * np.column_stack([u, np.full(len(u), rim_y)]), 0.003)
    np.testing.assert_allclose([p for _, p, _ in found], pads, atol=0.0015)
    contacts = []
    frames, trace = replay(c, "arrange the largest number", contacts=contacts)
    assert frames <= 8 * 125
    assert len(contacts) == 2 * len(values)
    assert sum(k == "release" for k, _ in trace) == len(values)
    # Associate by actual pick position. Transport the directed upright
    # axis through both IK frames, including any tilt on a long carry.
    placed = []
    for (pick, start), (drop, end) in zip(contacts[::2], contacts[1::2]):
        d = min(values, key=lambda k: np.linalg.norm(faces[k].xy - pick[:2]))
        a = faces[d]
        assert np.linalg.norm(pick[:2] - a.xy) < 0.010
        turn = end @ start.T
        center = drop + turn @ (np.r_[a.xy, 0] - pick)
        assert np.linalg.norm(center[:2] - pads[ordered.index(d)]) < 0.004
        upright = turn @ arm.rot(2, a.jaw)[:, 1]
        assert abs(np.arctan2(upright[0], upright[1])) < np.deg2rad(6)
        placed.append(d)
    assert sorted(placed) == sorted(values)
    final = diagnostic_head(task, row, 3, prefix)
    jobs = [Job(a, p, 0.003, "digit", -a.jaw, digit=d) for a, p, d in found]
    color = np.median([a.color for a in faces.values()], axis=0)
    fixes = digits._displaced(final, jobs, color)
    if row == 0:
        assert not fixes
    if prefix == "r24" and row in (2, 3):
        drift, job, point = fixes[0]
        assert job.digit == (3 if row == 2 else 1)
        assert drift > 0.30
        if row == 2:
            np.testing.assert_allclose(point, faces[3].xy, atol=0.005)


def test_r24_far_three_empty_lifts_preserve_slot():
    c = diagnostic_head("arrange_largest_number", 2, prefix="r24")
    found = digits.numbers(c, proposals(c))
    source, pad, _ = found[1]
    assert source.xy[0] > 0.28
    misses = 0

    def wrist(side, xy, z, half, ppm, with_mask):
        if half == 0.048 and np.linalg.norm(xy - source.xy) < 0.02:
            return metric_face(3, -12, source.xy - xy)
        return unseen(side, xy, z, half, ppm, with_mask)

    def opening(a, side):
        nonlocal misses
        p, r = arm.chain(a.joints(side), c.robot[side])[-1]
        tip = p + arm.TIP * r[:, 0]
        if tip[0] > 0.25 and misses < 2:
            misses += 1
            return 0
        return 0.28

    c.wrist_metric_patch = wrist
    contacts = []
    frames, trace = replay(c, "arrange the largest number", opening, contacts)
    assert sum(k == "miss" for k, _ in trace) == 2
    assert sum(k == "release" for k, _ in trace) == 4
    (pick, start), (drop, end) = contacts[-2:]
    assert np.linalg.norm(pick[:2] - source.xy) < 0.006
    center = drop + end @ start.T @ (np.r_[source.xy, 0] - pick)
    np.testing.assert_allclose(center[:2], pad, atol=0.003)
    assert frames <= 1000


@pytest.mark.parametrize(
    "prefix,row,pixels",
    [
        ("r24", 0, [(149, 110), (110, 147), (258, 115), (240, 146), (53, 111)]),
        ("r24", 1, [(174, 110), (203, 110), (217, 142), (259, 132), (60, 131)]),
        ("r24", 2, [(258, 136), (217, 140), (258, 107), (46, 113), (62, 131)]),
        ("r24", 3, [(62, 111), (204, 137), (60, 130), (120, 140), (264, 130)]),
        ("r27", 0, [(149, 110), (110, 147), (258, 115), (240, 146), (53, 111)]),
        ("r27", 1, [(174, 110), (203, 110), (217, 142), (259, 132), (60, 131)]),
        ("r27", 2, [(258, 136), (217, 140), (258, 107), (46, 113), (62, 131)]),
        ("r27", 3, [(114, 150), (209, 145), (257, 119), (65, 122), (245, 151)]),
        ("r29", 0, [(174, 110), (203, 110), (217, 142), (259, 132), (60, 131)]),
        ("r29", 1, [(61, 110), (204, 138), (60, 130), (120, 140), (264, 130)]),
        ("r29", 2, [(97, 142), (255, 109), (211, 136), (245, 125), (70, 116)]),
        ("r29", 3, [(124, 152), (258, 110), (103, 143), (231, 106), (213, 140)]),
        ("r31", 0, [(149, 110), (110, 147), (258, 115), (240, 146), (53, 111)]),
        ("r31", 1, [(174, 110), (203, 110), (217, 142), (259, 132), (60, 131)]),
        ("r31", 2, [(258, 136), (217, 140), (258, 107), (46, 113), (62, 131)]),
        ("r31", 3, [(65, 137), (227, 109), (257, 130), (220, 148), (58, 107)]),
    ],
    ids=[
        "r24-ep2",
        "r24-ep0",
        "r24-ep9",
        "r24-ep5",
        "r27-ep2",
        "r27-ep0",
        "r27-ep9",
        "r27-ep6",
        "r29-ep0",
        "r29-ep5",
        "r29-ep8",
        "r29-ep7",
        "r31-ep2",
        "r31-ep0",
        "r31-ep9",
        "r31-ep3",
    ],
)
def test_doll_sources_and_clearance(prefix, row, pixels):
    c = diagnostic_head("sort_nesting_dolls_by_size", row, prefix=prefix)
    if prefix in ("r27", "r29", "r31"):
        c.mask[180:330, :175] = 255
        c.mask[180:330, 450:] = 255
    items = proposals(c)
    group = generalization.dolls(c, items)
    assert len(group) == 5
    uv = [c.project([*a.xy, 0.49 * a.h]) / 2 for a in group]
    np.testing.assert_allclose(uv, pixels, atol=5)
    widths = np.array([a.w for a in group])
    assert np.all(np.diff(widths) > 0)
    jobs = generalization.order_dolls(c, items)
    contacts = []
    frames, trace = replay(c, "sort nesting dolls by size", contacts=contacts)
    metallic = (row == 3 and prefix != "r31") or (prefix == "r29" and row in (1, 2))
    for j in jobs:
        assert j.z == (-0.002 if metallic and j.obj.w == widths[-1] else -0.001)
    if prefix == "r29" and row == 0:
        assert frames == 689  # 66bf826 H0 replay with static wrist views
        assert [j.side for j in jobs] == ["left", "right"] * 2 + ["right"] * 2
        assert [list(widths).index(j.obj.w) for j in jobs] == [0, 1, 4, 4, 3, 2]
    if prefix == "r29" and row == 2:
        # Check the far-left waist against the unobstructed H25 view.
        clear = diagnostic_head("sort_nesting_dolls_by_size", row, 1, prefix)
        big = generalization.dolls(clear, proposals(clear))[-1]
        np.testing.assert_allclose(contacts[0][0], [*big.xy, 0.55 * big.h], atol=0.004)
    # Eight commands per recorded frame. Include observation barriers,
    # any relay, and the two-arm reset in the same budget as the trace.
    assert (frames + 7) // 8 <= 125
    releases = [path[-1] for label, path in trace if label == "release"]
    assert len(releases) == len(jobs)
    positions = np.array([a.xy for a in group])
    moved = set()
    k = 0
    for label, path in trace:
        if label not in ("lift", "carry", "approach landing", "land", "release"):
            continue
        job = jobs[k]
        p = path[-1]
        i = np.linalg.norm(positions - job.obj.xy, axis=1).argmin()
        np.testing.assert_allclose(job.obj.xy, positions[i], atol=0.001)
        for j, other in enumerate(positions):
            if i != j:
                horizontal = np.linalg.norm(path[:, :2] - other, axis=1)
                bottom = path[:, 2] - max(0.019, job.obj.h * 0.55)
                assert np.all(
                    (bottom > group[j].h)
                    | (horizontal > (widths[i] + widths[j]) / 2 + 0.002)
                )
        if label == "release":
            np.testing.assert_allclose(job.dst, p[:2], atol=0.001)
            positions[i] = p[:2]
            moved.add(i)
            k += 1
    assert moved == set(range(5))
    assert np.abs(positions[:, 0]).max() <= 0.2201
    # Check the actual tool path between commands, including both legs
    # of any heavy handoff. An endpoint-only check misses the lift arc.
    k = 0
    for index, (label, path) in enumerate(trace):
        if label == "pinch":
            pick = path[-1]
        if metallic and label in ("descend", "touch") and jobs[k].obj.w == widths[-1]:
            assert np.linalg.norm(path[:, :2] - jobs[k].obj.xy, axis=1).max() < 0.0005
        if label == "withdraw":
            if jobs[k - 1].obj.w == widths[-1]:
                assert (
                    np.linalg.norm(path[:, :2] - jobs[k - 1].dst, axis=1).max() < 0.0005
                )
            continue
        if label not in ("lift", "land", "approach landing", "release"):
            continue
        if jobs[k].obj.w == widths[-1]:
            xy = pick[:2] if label == "lift" else jobs[k].dst
            assert np.linalg.norm(path[:, :2] - xy, axis=1).max() < 0.0005
            if label == "release":
                assert len(path) >= 13
                gap = 0.001 if metallic else 0.002
                assert abs(path[-1, 2] - pick[2] - gap) < 0.0005
                if metallic:
                    assert abs(pick[2] - 0.55 * group[-1].h) < 0.0005
                    (_, start), (_, end) = contacts[2 * k : 2 * k + 2]
                    axis = (end @ start.T)[:, 2]
                    np.testing.assert_allclose(axis, [0, 0, 1], atol=0.001)
                    land, hold = trace[index - 1]
                    assert land == "land" and len(hold) >= 3
                    np.testing.assert_allclose(hold[-3:] - path[0], 0, atol=1e-6)
        if label == "release":
            if jobs[k].obj.w != widths[-1]:
                assert abs(path[-1, 2] - pick[2] - 0.002) < 0.0005
            k += 1
    gaps = np.diff(positions[:, 0])
    assert gaps.min() > 0.030 and gaps[-1] >= 0.128
    assert np.all(gaps > (widths[:-1] + widths[1:]) / 2 + 0.020)
    assert np.ptp(positions[:, 1]) < 0.003


@pytest.mark.parametrize(
    "color,table",
    [
        ((220, 192, 72), (187, 167, 89)),
        ((38, 68, 211), (59, 113, 128)),
    ],
)
def test_textured_digit_perimeter(color, table):
    values = [8, 3, 5, 0]
    c, centers = digit_scene(values, table=table, face=color)
    y, x = np.indices(c.mask.shape)
    grain = 10 * np.sin(x / 13 + y / 6) + 8 * np.cos(y / 7)
    grain += np.random.default_rng(27).normal(0, 2, x.shape)
    c.rgb = np.uint8(np.clip(c.rgb.astype(float) + grain[..., None], 0, 255))
    for point in [(0.24, 0.115), (-0.21, 0.115), (-0.40, 0.115)]:
        uv = tuple(c.pixels(np.array([point]), 0.015)[0])
        cv2.circle(c.rgb, uv, 24, color, -1)
    found = digits.numbers(c, proposals(c))
    assert [d for _, _, d in found] == [8, 5, 3, 0]
    for a, pad, d in found:
        np.testing.assert_allclose(a.xy, centers[values.index(d)], atol=0.004)
        slot = [8, 5, 3, 0].index(d)
        np.testing.assert_allclose(pad, [(slot - 1.5) * 0.073, 0], atol=0.002)


@pytest.mark.parametrize("value,x", [(4, 1710), (6, 1798)])
def test_r24_ep4_common_wrist_orientation(value, x):
    # The 4 in the same RW frame establishes the camera half-turn.
    # Undo it for both tiles before adding known, directed source skew.
    image = sheet("arrange_largest_number", "r24")
    b, _, r = cv2.split(image[722:800, x : x + 60].astype(float))
    mask = np.uint8(b - r > 65)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    mask = np.uint8(ids == stats[1:, 4].argmax() + 1)
    u, v, w, h = cv2.boundingRect(mask)
    center = np.array([u + w / 2, v + h / 2])
    for angle in (-50, -30, 0, 30, 50):
        m = cv2.getRotationMatrix2D(tuple(center), 180 + angle, 44 / h)
        m[:, 2] += 48 - center
        face = cv2.warpAffine(mask, m, (97, 97))
        predicted, yaw = digits.recognize(face)
        assert predicted == value
        assert abs(np.rad2deg(yaw) - angle) < 10


@pytest.mark.parametrize("value", [3, 6, 9])
@pytest.mark.parametrize("angle", [0, 90, -90, 180])
def test_neighboring_pad_directed_repair(value, angle):
    # An empty neighbor is unnecessary when even the fully open fingers
    # clear the tile. Derive upright direction from the rendered source.
    c = Replay()
    a = agent(c)
    dst = np.array([-0.035, -0.015])
    obj = replace(
        item(height=0.014), color=np.array([35, 58, 209]), grasp_offset=np.zeros(2)
    )
    job = Job(obj, dst, 0.003, "digit", digit=value)
    other = replace(job, obj=replace(obj, w=0.033), dst=dst - [0.069, 0])
    c.wrist_metric_patch = lambda *args: metric_face(value, angle, half=0.046)
    fix = digits.pad_correction(c, "left", job, [other])
    if angle == 0:
        assert fix is None
        return
    assert fix is not None and fix.digit == value
    assert (
        digits.pad_correction(c, "left", job, [replace(other, dst=dst - [0.05, 0])])
        is None
    )
    contacts = []
    for step in digits._place(a, fix, False, support=job.z):
        if step is None:
            continue
        for _ in motion.interpolate(a.hold, step):
            pass
        if step.label in ("pinch", "release"):
            pos, r = arm.chain(a.joints("left"), c.robot["left"])[-1]
            contacts.append((pos + arm.TIP * r[:, 0], r))
    (pick, start), (drop, end) = contacts
    turn = end @ start.T
    center = drop + turn @ (np.r_[dst, job.z] - pick)
    np.testing.assert_allclose(center[:2], dst, atol=0.002)
    upright = turn @ arm.rot(2, np.deg2rad(angle))[:, 1]
    assert abs(np.arctan2(upright[0], upright[1])) < np.deg2rad(4)


def test_far_left_miss_refreshes_before_second_pinch():
    layout = [(50, -20), (145, -25), (170, -160), (300, -124), (-350, -130)]
    c, xy, _ = doll_scene(True, layout=layout)
    layout[-1] = (-392, -155)
    shifted, after, _ = doll_scene(True, layout=layout)
    a = agent(c)
    a.obs = {"instruction": "sort nesting dolls by size"}

    def aperture(side):
        pos, r = arm.chain(a.joints(side), c.robot[side])[-1]
        return 0.0 if not missed and (pos + arm.TIP * r[:, 0])[0] < -0.30 else 0.28

    a.aperture = aperture
    picks = []
    missed = False
    for step in a.run():
        if step is None:
            a.frames += 8 - a.frames % 8
            if missed:
                a._camera = shifted
            continue
        a.frames += sum(1 for _ in motion.interpolate(a.hold, step))
        if step.label == "miss":
            missed = True
        if step.label == "pinch":
            side = next(iter(step.goals))
            pos, r = arm.chain(a.joints(side), c.robot[side])[-1]
            point = (pos + arm.TIP * r[:, 0])[:2]
            if point[0] < -0.30:
                picks.append(point)
    np.testing.assert_allclose(picks[:2], [xy[-1], after[-1]], atol=0.004)
    assert a.frames < 1000


def test_faint_wood_rims_and_longer_perimeter_row():
    c, centers = digit_scene([8, 3, 5, 0], table=(215, 201, 158), face=(220, 192, 72))
    for i in range(5):
        pt = tuple(c.pixels(np.array([[(i - 2) * 0.073, 0.13]]), 0.003)[0])
        cv2.circle(c.rgb, pt, 31, (225, 202, 156), -1)
    found = digits.numbers(c, proposals(c))
    assert [v for _, _, v in found] == [8, 5, 3, 0]
    for i, (obj, pad, value) in enumerate(found):
        np.testing.assert_allclose(pad, [(i - 1.5) * 0.073, 0], atol=0.002)
        np.testing.assert_allclose(
            obj.xy, centers[[8, 3, 5, 0].index(value)], atol=0.004
        )


@pytest.mark.parametrize("turn", [0, 180])
def test_r27_ep1_sideways_molded_three(turn):
    # RW55 sees the lobes of the yellow 3 facing upward. Render that
    # crop at metric scale in both sideways directions next to a 7.
    rgb = sheet("arrange_largest_number", "r27")[280:355, 1600:1690, ::-1]
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    color = np.median(rgb[np.minimum(r, g) - b > 90], axis=0)
    matrix = cv2.getRotationMatrix2D((40, 37), turn, 0.72)
    matrix[:, 2] += [6, 9]
    patch_rgb = cv2.warpAffine(rgb, matrix, (93, 93), borderValue=(220, 198, 157))
    c = Replay()
    c.wrist_metric_patch = lambda *args: (patch_rgb, np.full((93, 93), 255, np.uint8))
    obj = replace(item(0.027, 0.042, 0.014), color=color, grasp_offset=np.zeros(2))
    job = Job(obj, np.array([-0.035, -0.015]), 0.003, "digit", digit=3)
    neighbor = replace(job, digit=7, dst=job.dst - [0.069, 0])
    fix = digits.pad_correction(c, "left", job, [neighbor])
    assert fix is not None and fix.digit == 3
    assert np.cos(fix.turn + np.deg2rad(90 + turn)) > 0.99
    np.testing.assert_allclose(fix.obj.xy, job.dst, atol=0.003)
