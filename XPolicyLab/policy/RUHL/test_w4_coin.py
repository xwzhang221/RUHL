"""RGB and kinematic controls for thin disks on long cross-table reaches.

When a lift earns partial credit, compare the last visible rim at lift and
again over the slot before adjusting the release. A low score alone does not
separate an empty transfer from a blocked insertion. Camera occlusion can
invalidate that distinction, so test an empty grip at the commanded gap too.

When a search moves the camera but returns no target in either frame, check
for a compact pair of opposite contrasts before tuning contour ranking.
Compare against single edges and fingers. This assumes an isolated object
on a locally uniform background and cannot establish a successful pickup.
"""

from dataclasses import replace
from math import pi
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import coin
from .test_hl_b import replay, wrist
from .test_r11_coin_screw import coin_table, rectangle


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("yaw", [-0.18, 0.0, 0.18])
def test_pitched_disk_center(sign, yaw):
    c, _, _ = coin_table(sign)
    side = "left" if sign > 0 else "right"
    bank = np.array([sign * 0.355, -0.174])
    height = 0.111
    path = coin._pitched_slot(c, side, bank, yaw + pi / 2, np.zeros(6), height)
    assert path is not None
    previous = None
    for q in path[1:]:
        p, frame = coin.chain(q, c.robot[side])[-1]
        tip = p + coin.TIP * frame[:, 0]
        assert abs(frame[2, 1]) < 1e-6
        assert abs(frame[:2, 1] @ [np.cos(yaw), np.sin(yaw)]) < 1e-6
        assert np.linalg.norm(tip[:2] - bank) > 0.006
        disk = tip + 0.0085 * frame[:, 0]
        np.testing.assert_allclose(disk[:2], bank, atol=0.0004)
        if previous is not None:
            np.testing.assert_allclose(frame, previous, atol=1e-6)
            lowest = tip[2] + 0.007 * frame[2, 0] - 0.012 * abs(frame[2, 2])
            assert lowest == pytest.approx(c.z + height, abs=0.0004)
        previous = frame


def test_commanded_gap_alone_cannot_confirm_lift(monkeypatch):
    agent = SimpleNamespace(camera=object(), aperture=lambda side: coin.CARRY_GAP)
    monkeypatch.setattr(coin, "_rim_visible", lambda c, side: False)
    assert not coin._lifted(agent, "left", np.zeros(2), coin.CARRY_GAP)
    monkeypatch.setattr(coin, "_rim_visible", lambda c, side: True)
    monkeypatch.setattr(coin, "_flat_coin", lambda c, side, holder: None)
    assert coin._lifted(agent, "left", np.zeros(2), coin.CARRY_GAP)


@pytest.mark.parametrize("yaw", [-0.42, 0.0, 0.31])
def test_frame_center_ignores_protruding_face(yaw):
    c, _, _ = coin_table(1)
    disk, _ = coin.coin_scene(c)
    y, x = np.mgrid[:153, :153]
    x, y = x - 82, 73 - y
    along = x * np.cos(yaw) + y * np.sin(yaw)
    across = y * np.cos(yaw) - x * np.sin(yaw)
    rgb = np.full((153, 153, 3), (145, 84, 53), np.uint8)
    # Remove one end from the silver rectangle and let the face extend
    # well beyond it. A box around the combined edges shifts along the rim.
    frame = (
        (abs(along) <= 30) & (abs(across) <= 11) & ((along < -26) | (abs(across) > 7))
    )
    rgb[frame] = (196, 190, 184)
    rgb[(along >= -26) & (along < 47) & (abs(across) <= 7)] = (92, 42, 15)
    result = coin._holder_pose(wrist(rgb), "left", disk)
    np.testing.assert_allclose(result.xy, disk.xy + [0.003, 0.0015], atol=0.0005)
    assert result.jaw == pytest.approx(pi / 2 + yaw, abs=0.025)
    # A single rail should not override the rim measurement.
    rgb[frame] = (145, 84, 53)
    cv2.line(rgb, (46, 65), (106, 65), (196, 190, 184), 3)
    assert coin._holder_pose(wrist(rgb), "left", disk) is None


@pytest.mark.parametrize("x,vertical", [(-0.076, True), (0.24, False)])
def test_choose_arm_before_lifting(monkeypatch, x, vertical):
    c, _, bank = coin_table(-1)
    disk, slot, opening = coin._scene(c)
    disk.xy = np.array([x, -0.134])
    disk.jaw = pi / 2 - 0.18
    monkeypatch.setattr(coin, "_scene", lambda camera: (disk, slot, opening))
    monkeypatch.setattr(
        coin, "edge_pose", lambda camera, d, side, **kw: coin.replace(d)
    )
    monkeypatch.setattr(coin, "_fine_slot", lambda *args: (bank, pi / 2, 0.111))
    trace = {}
    steps, count = replay(c, "deposit coin", [coin.PINCH_GAP + 0.005], trace)
    assert ("cross to coin" in steps) == vertical
    assert steps[-1] == "home" and count <= 300
    tip, _, gap = trace["pinch"][-1]
    np.testing.assert_allclose(tip, [*disk.xy, 0.025], atol=0.0004)
    assert gap == coin.PINCH_GAP
    transport = coin.CARRY_GAP if vertical else coin.PINCH_GAP
    assert trace["lift coin"][-1][2] == transport <= gap
    tip, frame, gap = trace["insert"][-1]
    assert bool(-frame[2, 0] > 0.99) == vertical
    assert gap == transport
    assert trace["release"][-1][2] > gap


def test_second_view_only_after_failed_search(monkeypatch):
    c, _, _ = coin_table(1)
    calls = []

    def missing(camera):
        calls.append(camera)

    monkeypatch.setattr(coin, "_scene", missing)
    steps, count = replay(c, "deposit coin")
    assert calls == [c, c]
    assert steps == ["clear view", "clear view", "home"]
    assert count <= 300


def test_saturated_rim_in_projected_finger_mask():
    c, piece, _ = coin_table(1)
    x, y = np.rint(c.project([*piece, c.z + 0.021])).astype(int)
    mask = np.zeros(c.rgb.shape[:2], np.uint8)
    mask[y - 16 : y + 16, x - 24 : x + 24] = 255
    c.robot_mask_head = lambda: mask
    # A low-contrast wood seam has a plausible contour away from the rim.
    c.rgb[y - 2 : y + 5, x + 72 : x + 86] = (116, 63, 25)
    disk, _ = coin.coin_scene(c)
    assert np.linalg.norm(disk.xy - piece) < 0.015


def test_reach_limited_slot_uses_small_yaw_margin(monkeypatch):
    c, _, _ = coin_table(1)
    disk, slot, opening = coin._scene(c)
    dst = np.array([0.376, -0.12])
    yaw = pi / 2 - 0.05
    monkeypatch.setattr(coin, "_scene", lambda camera: (disk, slot, opening))
    monkeypatch.setattr(
        coin, "edge_pose", lambda camera, d, side, **kw: coin.replace(d)
    )
    monkeypatch.setattr(coin, "_fine_slot", lambda *args: (dst, yaw, 0.111))
    trace = {}
    steps, count = replay(c, "deposit coin", [coin.PINCH_GAP + 0.005], trace)
    assert "offer coin" not in steps and "cross to coin" not in steps
    assert steps[-1] == "home" and count <= 300
    tip, frame, _ = trace["insert"][-1]
    np.testing.assert_allclose(tip[:2] + 0.0085 * frame[:2, 0], dst, atol=0.0004)
    angle = np.arctan2(frame[1, 1], frame[0, 1])
    error = abs(coin.unwrap(angle, yaw, pi) - yaw)
    assert 0.03 <= error <= 0.081


@pytest.mark.parametrize("sign", [-1, 1])
def test_shaded_stand_beats_wood_seam(sign):
    c, piece, _ = coin_table(sign)
    u, v = np.rint(c.project([*piece, c.z + 0.021])).astype(int)
    c.rgb[v - 14 : v + 15, u - 15 : u + 16] = (145, 84, 53)
    # In the projected robot mask both contour and saturation can fail.
    mask = np.zeros(c.rgb.shape[:2], np.uint8)
    mask[v - 14 : v + 15, u - 15 : u + 16] = 255
    c.robot_mask_head = lambda: mask
    rectangle(c.rgb, (u + sign * 80, v), (14, 5), 0, (100, 55, 32))
    rectangle(c.rgb, (u, v), (14, 6), 0, (79, 47, 37))
    rectangle(c.rgb, (u, v - 3), (12, 1), 0, (222, 178, 126))
    disk, _ = coin.coin_scene(c)
    assert np.linalg.norm(disk.xy - piece) < 0.012


def test_contrast_requires_both_sides_away_from_fingers():
    delta = np.zeros((80, 160), float)
    value = np.full(delta.shape, 145, np.uint8)
    area = np.ones_like(value)
    delta[25:31, 25:40] = 55
    delta[25:31, 100:115] = -65
    assert coin._stand_center(delta, value, area) is None
    delta[22:25, 25:40] = -65
    assert coin._stand_center(delta, value, area) is not None
    value[25:31, 25:40] = 12
    assert coin._stand_center(delta, value, area) is None


def test_slit_with_off_center_bank_contour():
    c, _, _ = coin_table(-1)
    disk, _, opening = coin._scene(c)
    h, s, v, _ = coin.channels(c)
    pink = coin._bank_mask(c, h, s, v)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    displaced = replace(disk, xy=opening.xy + [0.074, 0])
    hit = coin._head_slot(c, displaced, pink, gray, v)
    np.testing.assert_allclose(hit.xy, opening.xy, atol=0.001)
    assert coin._head_slot(c, disk, pink, gray, v) is None


@pytest.mark.parametrize("visible", [True, False])
def test_rail_confirms_pick_even_with_shaded_rim(monkeypatch, visible):
    c, _, bank = coin_table(1)
    disk, slot, opening = coin._scene(c)
    rail = replace(disk, xy=disk.xy + [0.004, 0.003], jaw=pi / 2)
    monkeypatch.setattr(coin, "_scene", lambda camera: (disk, slot, opening))

    def edge(camera, item, side, **kw):
        return replace(item, xy=rail.xy) if visible else item

    monkeypatch.setattr(coin, "edge_pose", edge)
    monkeypatch.setattr(coin, "_holder_pose", lambda *args: rail)
    monkeypatch.setattr(coin, "_fine_slot", lambda *args: (bank, pi / 2, 0.111))
    trace = {}
    steps, count = replay(c, "deposit coin", [0.034], trace)
    assert count <= coin.STEP_LIMIT and steps[-1] == "home"
    tip, _, gap = trace["pinch"][-1]
    np.testing.assert_allclose(tip, [*rail.xy, 0.025], atol=0.0004)
    assert gap == coin.PINCH_GAP
    heights = [p[2] for label in ("approach coin", "edge") for p, _, _ in trace[label]]
    assert min(heights) >= tip[2] - 0.0004
    assert np.max(np.diff(heights)) < 0.0004
    assert len(trace["over slot"]) >= 44
    assert steps.index("narrow gap") < steps.index("approach rim") < steps.index("pinch")


@pytest.mark.parametrize("offset", [-0.003, 0.0024])
def test_leaning_rim_moves_only_across_the_rails(offset):
    c, _, _ = coin_table(1)
    rail, _ = coin.coin_scene(c)
    rail = replace(rail, jaw=1.12)
    normal = np.array([np.cos(rail.jaw), np.sin(rail.jaw)])
    axis = np.array([normal[1], -normal[0]])
    rim = replace(rail, xy=rail.xy + offset * normal + 0.006 * axis, jaw=1.16)
    grip = coin._grip_center(rail, rim)
    np.testing.assert_allclose(grip.xy, rail.xy + offset * 0.5 * normal)
    assert grip.jaw == rail.jaw
    assert coin._grip_center(rail, replace(rim, jaw=1.45)) is rail
    for shift in (0.0004, 0.008):
        assert coin._grip_center(rail, replace(rim, xy=rail.xy + shift * normal)) is rail


def test_bank_touching_reddish_wood():
    c, piece, bank = coin_table(-1)
    x, y = np.rint(c.project([*bank, c.z + 0.108])).astype(int)
    # A broad reddish plank attached to the bank spoils its bounding box.
    c.rgb[y - 25 : y + 25, x + 40 : x + 215] = (190, 112, 102)
    disk, slot = coin.coin_scene(c)
    assert np.linalg.norm(disk.xy - piece) < 0.009
    assert np.linalg.norm(slot.xy - bank) < 0.005


@pytest.mark.parametrize("offset", [-0.027, 0.025])
def test_rail_outside_local_rim_search(offset):
    c, _, _ = coin_table(1)
    disk, _ = coin.coin_scene(c)

    def patch(side, xy, z, half, ppm, mask):
        n = round(half * ppm)
        rgb = np.full((2 * n + 1, 2 * n + 1, 3), (145, 84, 53), np.uint8)
        x = n + round(offset * ppm)
        cv2.rectangle(rgb, (x - 30, n - 11), (x + 30, n + 11), (183, 177, 175), 1)
        return rgb, np.full(rgb.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = patch
    rail = coin._holder_pose(c, "left", disk)
    np.testing.assert_allclose(rail.xy, disk.xy + [offset, 0], atol=0.0005)
    assert rail.jaw == pytest.approx(pi / 2)
