"""Geometry and control checks using synthetic RGB and joint observations."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from XPolicyLab.policy.RUHL import assembly


@dataclass
class Piece:
    jaw: float
    h: float = 0.012
    xy: np.ndarray = None
    w: float = 0.025
    color: tuple = (48, 61, 195)


def test_groups_use_visible_counts_and_keep_each_stack_on_one_post():
    stations = np.column_stack((np.arange(4) * 0.05, np.zeros(4)))
    families = [[Piece(0.1)] * size for size in (3, 1, 4, 2)]
    jobs = assembly._toy_groups(families, stations, 0.3)
    assert len(jobs) == 10
    for i, station in enumerate(stations):
        group = [job for job in jobs if np.array_equal(job.dst, station)]
        np.testing.assert_allclose(
            [job.z for job in group], 0.010 + 0.012 * np.arange(i + 1)
        )
        for job in group:
            assert np.sin(job.obj.jaw + job.turn - 0.3) == pytest.approx(0)


def test_bore_uses_colored_lip_even_with_an_off_center_shadow():
    color = (218, 64, 218)
    patch = np.full((181, 181, 3), color, np.uint8)
    cv2.circle(patch, (99, 84), 11, (84, 26, 84), -1)
    cv2.circle(patch, (102, 87), 6, (15, 10, 15), -1)
    valid = np.ones(patch.shape[:2], np.uint8)
    offset = assembly._toy_rim(patch, valid, color)
    np.testing.assert_allclose(offset, [0.0045, 0.003], atol=0.00035)
    assert assembly._toy_rim(patch, valid * 0, color) is None


def test_nut_rim_rejects_straight_finger_edge():
    patch = np.full((95, 95, 3), 215, np.uint8)
    patch[:, :45] = 25
    valid = np.ones(patch.shape[:2], np.uint8)
    assert assembly._screw_rim(patch, valid) is None
    cv2.circle(patch, (58, 43), 9, (34, 34, 34), -1)
    np.testing.assert_allclose(assembly._screw_rim(patch, valid), [11, -4], atol=0.5)


@pytest.mark.parametrize("rotation", [0.0, 0.5, -0.7, np.pi])
def test_star_grip_points_to_a_tip_even_when_a_notch_is_closer(rotation):
    angles = rotation + np.arange(10) * np.pi / 5
    radius = np.tile([30, 15], 5)
    vertices = 36 + radius[:, None] * np.c_[np.cos(angles), -np.sin(angles)]
    patch = np.zeros((73, 73, 3), np.uint8)
    cv2.fillPoly(patch, [np.rint(vertices).astype(np.int32)], (189, 36, 228))

    class Camera:
        def wrist_metric_patch(self, *args):
            return patch, np.ones((73, 73), np.uint8)

    reference = rotation + 0.9 * np.pi / 5
    angle, axis = assembly._toy_star_jaw(
        Camera(), "right", np.zeros(2), 0.01, reference
    )
    assert angle == pytest.approx(rotation, abs=0.03)
    np.testing.assert_allclose(axis, assembly.direction(rotation), atol=0.03)
    patch[:] = 0
    angle, axis = assembly._toy_star_jaw(
        Camera(), "right", np.zeros(2), 0.01, reference
    )
    assert angle == reference
    np.testing.assert_array_equal(axis, np.zeros(2))


@pytest.mark.parametrize("color", [(230, 191, 232), (226, 225, 225), (230, 55, 54)])
def test_bolt_arc_prefers_cap_over_hex_foot(color):
    patch = np.full((95, 95, 3), (147, 90, 64), np.uint8)
    angles = np.pi / 6 + np.arange(6) * np.pi / 3
    foot = np.array([51, 52]) + 18 * np.c_[np.cos(angles), np.sin(angles)]
    cv2.fillPoly(patch, [np.int32(foot)], color)
    cv2.circle(patch, (63, 58), 11, color, -1)
    valid = np.ones(patch.shape[:2], np.uint8)
    offset = assembly._bolt_arc(patch, valid, np.array(color))
    np.testing.assert_allclose(offset, [0.016, -0.011], atol=0.0011)
    assert assembly._bolt_arc(patch, valid * 0, np.array(color)) is None
    assert assembly._bolt_arc(patch, valid, np.array([32, 51, 230])) is None


def test_occluded_nut_needs_evidence_of_the_finger():
    @dataclass
    class Fragment:
        contour: np.ndarray
        xy: np.ndarray = None
        w: float = 0
        l: float = 0

    class Camera:
        rgb = np.full((80, 80, 3), [166, 102, 75], np.uint8)

        @staticmethod
        def xy(point, z):
            return (point - 40) * 0.002

    mask = np.zeros((80, 80), np.uint8)
    cv2.circle(mask, (40, 40), 11, 1, -1)
    mask[30:44, 37:] = 0
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    part = Fragment(contours[0])
    c = Camera()
    c.rgb[mask > 0] = (222, 44, 44)
    assert assembly._occluded_nut(c, part) is None
    c.rgb[30:44, 37:] = 20
    recovered = assembly._occluded_nut(c, part)
    np.testing.assert_allclose(recovered.xy, np.zeros(2), atol=0.001)
    assert recovered.w == pytest.approx(0.044, abs=0.001)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("slip, correction", [(0, 0), (0.003, 0.003), (-0.009, -0.005)])
def test_bar_compensates_only_longitudinal_slip(monkeypatch, sign, slip, correction):
    camera = SimpleNamespace(
        state={"left_arm_joint_state": None}, robot={"left": None}, z=0
    )
    agent = SimpleNamespace(
        camera=camera, last=None, joints=lambda side: None, aperture=lambda side: 0.24
    )
    job = assembly.Job(
        Piece(np.pi / 2, xy=np.array([-0.2, 0.0])), np.zeros(2), 0.010, clearance=0.05
    )
    rotation = np.array([[0, 0, sign], [0, sign, 0], [-1, 0, 0]])
    tangent = np.array([-sign, 0])
    measured = tangent * (0.0025 + slip) + [0, 0.001]
    monkeypatch.setattr(assembly, "arms", lambda *args: ["left"])
    wrist = np.array([0, 0, 0.099 + 0.145])
    monkeypatch.setattr(assembly, "chain", lambda *args: [(wrist, rotation)])
    monkeypatch.setattr(assembly, "down", lambda c, side, xy, z, *args: np.r_[xy, z])
    monkeypatch.setattr(
        assembly, "move", lambda label, side, q, *args, **kw: (label, q)
    )
    monkeypatch.setattr(
        assembly,
        "_toy_hole",
        lambda c, side, xy, z, color: xy if z < 0.02 else xy - measured,
    )
    steps = dict(step for step in assembly._toy_transfer(agent, job, [], False) if step)
    np.testing.assert_allclose(steps["toy approach"], steps["toy extract"])
    np.testing.assert_allclose(steps["toy release"][:2], tangent * correction)


def test_disputed_cap_needs_independent_support(monkeypatch):
    target = SimpleNamespace(color=np.array([220, 220, 220]))
    job = assembly.Job(None, np.zeros(2), z=0.042, target=target)
    camera = SimpleNamespace(wrist_metric_patch=lambda *args: (None, None))
    original = np.array([-0.011, 0.009])
    monkeypatch.setattr(assembly, "bolt_center", lambda *args: original)
    monkeypatch.setattr(assembly, "_bolt_arc", lambda *args: None)
    np.testing.assert_array_equal(assembly._inspect_bolt(camera, "left", job), original)
    supported = np.array([0.004, -0.002])
    monkeypatch.setattr(assembly, "_bolt_arc", lambda *args: supported)
    np.testing.assert_array_equal(
        assembly._inspect_bolt(camera, "left", job), supported
    )
    original[:] = [0.001, 0.003]
    np.testing.assert_array_equal(assembly._inspect_bolt(camera, "left", job), original)
