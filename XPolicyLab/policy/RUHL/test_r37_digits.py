"""RGB and kinematic checks for digit transfers.

When a piece leaves a correct destination, compare the contact heights and
finger span at pickup, release and withdrawal before changing target XY.
A stable target plus a changing span suggests a release experiment. This
check assumes a visible face and cannot predict slip or contact forces.

When a new mask improves noisy scenes but hurts clean ones, compare
the connected strokes before and after cleanup on the same wrist crop.
Check whether a new hole was actually present and whether the original
stroke remained connected. This comparison needs a visible opening
and cannot distinguish occlusion from a genuinely closed shape.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from . import arm, digits, motion
from .skills import Job
from .test_hl_a import Replay, agent
from .test_r8_w1 import digit_scene, glyph, item
from .vision import proposals


@pytest.mark.parametrize("values", [(7, 3, 1, 0), (8, 5, 3, 1, 0)])
def test_isolate_pad_row(values):
    c, centers = digit_scene(values, table=(164, 110, 144))
    for point in [(0.22, 0.09), (-0.23, 0.08)]:
        center = tuple(c.pixels(np.array([point]), 0.003)[0])
        for radius, color in [
            (35, (10, 30, 20)),
            (30, (226, 202, 158)),
            (15, (190, 20, 40)),
        ]:
            cv2.circle(c.rgb, center, radius, color, -1)
    found = digits.numbers(c, proposals(c))
    assert [v for _, _, v in found] == list(values)
    for i, (obj, dst, _) in enumerate(found):
        np.testing.assert_allclose(obj.xy, centers[i], atol=0.005)
        np.testing.assert_allclose(
            dst, [(i - (len(values) - 1) / 2) * 0.073, 0], atol=0.002
        )


@pytest.mark.parametrize(
    "value,angle", [(0, 22), (8, 16), (5, -22), (4, -24), (1, -34), (7, -18)]
)
def test_transfer_clearance_and_release(value, angle):
    c = Replay()
    a = agent(c)
    source = replace(item(height=0.014), xy=np.array([0.245, -0.17]))
    predicted, face = digits.glyph_pose(source, glyph(value, angle), [48, 48], 1000)
    assert predicted == value
    job = Job(face, np.array([0.125, -0.080]), 0.003, "digit", -face.jaw, digit=value)
    poses = {}
    openings = []
    for step in digits._place(a, job):
        if step is None:
            continue
        side, (q, opening) = next(iter(step.goals.items()))
        for _ in motion.interpolate(a.hold, step):
            pass
        if step.label in ("pinch", "release"):
            p, r = arm.chain(q, c.robot[side])[-1]
            poses[step.label] = p + arm.TIP * r[:, 0]
        if step.label in ("release", "withdraw"):
            openings.append(opening)
    pick, release = poses["pinch"], poses["release"]
    np.testing.assert_allclose(pick[:2], face.xy + face.grasp_offset, atol=0.0004)
    np.testing.assert_allclose(
        release[:2], job.dst + motion.drop_offset(job, face.grasp_offset), atol=0.0004
    )
    np.testing.assert_allclose([pick[2], release[2]], [0.0105, 0.014], atol=0.0004)
    assert len(openings) > 1
    np.testing.assert_allclose(openings, 0.45 if value in (1, 7) else 0.74)


def textured_rims(n):
    c, _ = digit_scene(range(n))
    y, x = np.indices(c.mask.shape)
    grain = 10 * np.cos(x * 0.65 + y * 0.22) + 9 * np.sin(x * 0.4 - y * 0.4)
    table = (208, 205, 130)
    c.rgb = np.uint8(table + grain[..., None])
    for i in range(n):
        u, v = c.pixels(np.array([[(i - (n - 1) / 2) * 0.073, 0]]), 0.003)[0]
        cv2.circle(c.rgb, (u, v + 2), 30, (167, 159, 91), -1)
        cv2.circle(c.rgb, (u, v), 30, (210, 207, 128), -1)
    return c


@pytest.mark.parametrize("n", [0, 3, 4, 5])
def test_faint_rim_consensus(n):
    row = digits._rim_row(textured_rims(n))
    if n < 4:
        assert not row
    else:
        expected = [[(i - (n - 1) / 2) * 0.073, 0] for i in range(n)]
        np.testing.assert_allclose([a.xy for a in row], expected, atol=0.003)


def test_muted_faces_on_scored_wood():
    values = [8, 6, 5, 3, 1]
    face = (175, 150, 162)
    c, centers = digit_scene(values, table=(127, 105, 115), face=face, masked=False)
    # A seam between two planks creates a face-colored patch by a pad.
    u, v = c.pixels(np.array([[0.093, -0.043]]), 0.015)[0]
    cv2.rectangle(c.rgb, (u - 12, v - 16), (u + 12, v + 16), face, -1)
    found = digits.numbers(c, proposals(c))
    assert [v for _, _, v in found] == values
    np.testing.assert_allclose([a.xy for a, _, _ in found], centers, atol=0.003)


@pytest.mark.parametrize(
    "value, angle", [(0, -45), (4, 40), (5, 10), (6, -20), (8, 30)]
)
def test_wrist_excludes_dark_extrusion(value, angle):
    from .test_r8_w1 import wrist_glyph

    c = Replay()
    face = np.array([172, 94, 166])
    source = replace(item(height=0.014), color=face)
    patch, valid = wrist_glyph(value, angle)
    stroke = np.uint8(patch[:, :, 2] > 150)
    side = cv2.dilate(stroke, np.ones((7, 7), np.uint8))
    patch[:] = [173, 156, 219]
    patch[side > 0] = 0.42 * face
    patch[stroke > 0] = face
    patch = cv2.GaussianBlur(patch, (3, 3), 0.75)
    c.wrist_metric_patch = lambda *args: (patch, valid)
    digit, seen = digits.read_wrist(c, "left", source)
    assert digit == value
    assert abs(np.degrees(seen.jaw) - angle) < 6
    assert np.linalg.norm(seen.xy - source.xy) < 0.005


@pytest.mark.parametrize("digit", [0, 1, 8])
def test_rounded_strokes_under_mixed_lighting(digit):
    c = Replay()
    color = np.array([219, 112, 175])
    source = replace(item(height=0.014), color=color + [6, 12, 12])
    stroke = np.zeros((97, 97), np.uint8)
    if digit == 0:
        cv2.ellipse(stroke, (48, 48), (14, 18), 0, 0, 360, 1, 12)
    elif digit == 1:
        cv2.polylines(stroke, [np.int32([(43, 35), (51, 30), (51, 66)])], False, 1, 11)
    else:
        for y in (38, 58):
            cv2.ellipse(stroke, (48, y), (11, 9), 0, 0, 360, 1, 10)
    for angle in [-32, 10, 36]:
        face = cv2.warpAffine(
            stroke, cv2.getRotationMatrix2D((48, 48), angle, 1), (97, 97)
        )
        patch = np.full((97, 97, 3), [224, 151, 215], np.uint8)
        patch[cv2.dilate(face, np.ones((5, 5), np.uint8)) > 0] = [151, 79, 129]
        patch[face > 0] = color
        c.wrist_metric_patch = lambda *args, im=patch: (
            im,
            np.full(im.shape[:2], 255, np.uint8),
        )
        value, seen = digits.read_wrist(c, "left", source)
        assert value == digit
        np.testing.assert_allclose(seen.xy, source.xy, atol=0.003)


@pytest.mark.parametrize("value", [6, 9])
def test_directed_bowls_after_release(value):
    for angle in [0, 45, 90, 145, 180, -45, -90, -145]:
        predicted, yaw = digits.recognize(glyph(value, angle), expected=value)
        assert predicted == value
        assert abs((np.rad2deg(yaw) - angle + 180) % 360 - 180) < 10


def test_narrow_gap_above_bowl():
    """A cleanup kernel spanning the terminal gap would add a second loop."""
    mask = np.zeros((97, 97), np.uint8)
    cv2.ellipse(mask, (48, 56), (12, 11), 0, 0, 360, 1, 12)
    cv2.ellipse(mask, (48, 46), (12, 16), 0, 160, 310, 1, 12)
    mask[39:41, 45:] = 0
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    assert digits.hole_count(mask) == 1
    assert digits.hole_count(closed) == 2
    c = Replay()
    face = np.array([229, 102, 73])
    patch = np.full((97, 97, 3), [244, 203, 133], np.uint8)
    patch[mask > 0] = face
    c.wrist_metric_patch = lambda *args: (patch, np.full(mask.shape, 255, np.uint8))
    source = replace(item(height=0.014), color=face)
    value, seen = digits.read_wrist(c, "left", source)
    assert value == 6
    assert abs(seen.jaw) < np.deg2rad(10)


def test_table_texture_away_from_sources():
    c = Replay()
    for x in np.linspace(-0.32, 0.32, 9):
        uv = tuple(c.pixels(np.array([[x, -0.135]]), 0.015)[0])
        cv2.circle(c.rgb, uv, 13, (210, 220, 190), -1)
    assert not digits._textured_table(c)
    for x in np.linspace(-0.32, 0.32, 9):
        uv = tuple(c.pixels(np.array([[x, 0.09]]), 0.003)[0])
        cv2.circle(c.rgb, uv, 13, (210, 220, 190), -1)
    assert digits._textured_table(c)
