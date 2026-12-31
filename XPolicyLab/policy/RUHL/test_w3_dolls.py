"""Synthetic calibrated RGB checks for clutter, scale and finger clearance.

A correct count can still consist entirely of distractors. When a control
scene succeeds, keep the geometry fixed and change the light, background
and clutter. Check each source in rank order before testing the motion.
This comparison requires visible crowns and cannot establish contact stability.

When a second grasp misses after an apparently good release, compare the
planned handoff with an unobstructed view after withdrawal. Inject a shift
with the same destination, plus controls for measurement noise and a distant
lookalike. This can separate a stale source from a failed pickup if the
object remains upright and distinguishable.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from . import generalization
from .test_hl_a import Replay
from .test_r17_dolls_digits import doll_scene, replay
from .vision import proposals


def crowded_scene(paint, table, tint, wide, *, overlap=False):
    c = Replay()
    if wide:
        c.org = np.array([0, -0.41, 0.543])
        a = np.deg2rad(30)
        c.R = np.array(
            [[1, 0, 0], [0, -np.cos(a), np.sin(a)], [0, -np.sin(a), -np.cos(a)]]
        )
        c.P = np.array([[288, 0, 320], [0, 288, 240], [0, 0, 1]]) @ c.R.T
        c.inv = np.linalg.inv(c.P)
    y, x = np.indices(c.mask.shape)
    texture = 14 * np.sin(x / 12 - y / 8) + 8 * np.cos(y / 4)
    c.rgb = np.uint8(np.clip(table + texture[:, :, None], 0, 255))
    # Unrelated tabletop items, including some with the same crown paint.
    for i, color in enumerate(
        (paint, (24, 51, 105), (220, 65, 74), (34, 83, 43), paint)
    ):
        u = 104 + i * 102
        cv2.rectangle(c.rgb, (u, 108), (u + 52, 157), color, -1)
        cv2.line(c.rgb, (u, 114), (u + 48, 144), (235, 204, 90), 4)
    cv2.circle(c.rgb, (314, 211), 16, paint, -1)
    if overlap:
        c.rgb[:] = table
    # Independently render surfaces of revolution. A back row object can
    # look smaller than a nearer neighbor of lesser physical diameter.
    centers = np.array(
        [
            [0.12, -0.04],
            [-0.29, -0.17],
            [0.33, -0.015],
            [-0.09, -0.175],
            [-0.32, -0.025],
        ]
    )
    widths = np.array([0.026, 0.036, 0.047, 0.058, 0.069])
    if wide:
        centers *= [1.27, 1.42]
        widths *= 1.16
    if overlap:
        # The two right-hand bodies are physically separate but the nearer
        # crown hides the lower edge of the one behind it.
        centers = np.array(
            [
                [0.192, -0.202],
                [-0.174, -0.214],
                [-0.332, -0.084],
                [0.399, -0.103],
                [0.304, -0.180],
            ]
        )
        widths = np.linspace(0.036, 0.100, 5)
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.column_stack((np.cos(t), np.sin(t)))
    for xy, w in zip(centers, widths):

        def sphere(z, r, xy=xy, w=w):
            return np.vstack(
                [
                    c.pixels(xy + w * r * np.cos(a) * ring, w * (z + r * np.sin(a)))
                    for a in np.linspace(-np.pi / 2, np.pi / 2, 15)
                ]
            )

        if overlap:
            head = sphere(1.04, 0.41)
            body = sphere(0.41, 0.50)
        else:
            head = sphere(1.29 if wide else 1.13, 0.39)
            body = sphere(0.47, 0.50)
        outline = cv2.convexHull(np.vstack((head, body)))
        cv2.fillConvexPoly(c.rgb, outline, paint)
        face = c.pixels((xy - [0, 0.38 * w])[None, :], 0.91 * w)[0]
        cv2.circle(c.rgb, tuple(face), round(w * 155), (239, 228, 213), -1)
    c.rgb = np.uint8(np.clip(c.rgb * tint, 0, 255))
    return c, centers, widths


@pytest.mark.parametrize(
    "paint,table,tint",
    [
        ((40, 28, 54), (207, 180, 190), (1.14, 0.8, 1.19)),
        ((174, 24, 42), (209, 172, 93), (1.16, 0.84, 0.87)),
        ((240, 144, 36), (154, 205, 110), (1.0, 1.0, 1.0)),
        ((25, 21, 27), (184, 93, 71), (1.13, 0.76, 0.68)),
    ],
)
@pytest.mark.parametrize("wide", [True, False])
def test_crowded_ranked_sources(paint, table, tint, wide):
    c, centers, widths = crowded_scene(paint, table, tint, wide)
    items = proposals(c)
    group = generalization.dolls(c, items)
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.010)
    np.testing.assert_allclose([a.w for a in group], widths, atol=0.006)


def test_overlapping_bright_crowns_need_a_broad_profile(monkeypatch):
    c, centers, widths = crowded_scene(
        (228, 216, 20), (146, 86, 52), (1, 1, 1), True, overlap=True
    )
    assert len(list(generalization._yellow_bodies(c, 0.036))) == 4
    group = generalization.dolls(c, proposals(c))
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.009)
    np.testing.assert_allclose([a.w for a in group], widths, atol=0.006)
    big = group[-1]
    assert generalization._reacquire(c, big, bright=True) is None
    shifted = replace(big, xy=big.xy + [0.018, -0.016])
    recovered = generalization._reacquire(c, shifted, bright=True)
    np.testing.assert_allclose(recovered, centers[-1], atol=0.005)
    # A merged mask is unreliable even if its width looks plausible.
    # The handoff must use the visible arcs, never the merged centroid.
    merged = replace(big, xy=big.xy + [0, 0.039], l=0.23, solid=0.82)
    monkeypatch.setattr(generalization, "_yellow_bodies", lambda *_: [merged])
    generalization._refresh_bright(c, shifted, relay=True)
    np.testing.assert_allclose(shifted.xy, centers[-1], atol=0.005)


def test_relay_pick_keeps_fingers_clear_of_tall_end():
    layout = [(300, -129), (-406, -98), (362, -72), (141, -215), (-184, -251)]
    c, xy, _ = doll_scene(False, layout=layout, tall=True)
    jobs = generalization.order_dolls(c, proposals(c))
    end = max(jobs, key=lambda j: j.dst[0])
    first = next(j for j in jobs if np.linalg.norm(j.obj.xy - xy[0]) < 0.01)
    if next(j for j in jobs if j is end or j is first) is end:
        assert np.linalg.norm(first.obj.xy - end.dst) > 0.11


@pytest.mark.parametrize("shift", [0.006, 0.040, 0.080])
def test_handoff_refresh_only_for_local_displacement(shift):
    layout = [(-310, -70), (-210, -170), (-112, -170), (210, -120), (0, -75)]
    c, centers, _ = doll_scene(False, layout=layout)
    body = generalization.dolls(c, proposals(c))[-1]
    planned = centers[-1] - [0, shift]
    grasp = replace(body, xy=planned.copy(), h=0.166)
    generalization._refresh_bright(c, grasp, relay=True)
    if shift == 0.040:
        np.testing.assert_allclose(grasp.xy, centers[-1], atol=0.006)
    else:
        np.testing.assert_array_equal(grasp.xy, planned)


def test_tall_neighbor_clearance():
    layout = [(-145, -185), (130, -152), (318, -48), (-325, -63), (230, -172)]
    c, _, _ = doll_scene(True, tall=True, layout=layout)
    items = proposals(c)
    group = generalization.dolls(c, items)
    jobs = generalization.order_dolls(c, items)
    assert len(group) == 5
    assert len(jobs) >= 5
    tall = group[-1]
    point = tall.xy
    crossed = False
    for job in jobs:
        if job.obj.w == tall.w:
            point = job.dst
            continue
        path = np.linspace(job.obj.xy, job.dst, 50)
        if np.min(np.linalg.norm(path - point, axis=1)) < 0.15:
            grip = max(0.019, 0.55 * job.obj.h)
            assert job.clearance - grip >= tall.h + 0.015
            crossed = True
    assert crossed


@pytest.mark.parametrize("metallic", [True, False])
def test_end_repair_needs_four_aligned_peers(metallic):
    layout = [(-210, -140), (-120, -140), (-24, -140), (80, -140), (210, -140)]
    dst = np.array([0.210, -0.140])

    def check():
        c, _, widths = doll_scene(False, layout=layout, tall=metallic)
        return generalization._align_end(c, dst, widths[-1], metallic)

    assert check() is None
    layout[-1] = (215, -100)
    repair = check()
    assert repair is not None
    np.testing.assert_allclose(repair.obj.xy, [0.215, -0.100], atol=0.008)
    np.testing.assert_allclose(repair.dst, dst, atol=0.006)
    layout[2] = (-24, -185)
    assert check() is None


def test_reacquire_displaced_lacquered_body():
    c, xy, _ = doll_scene(True, tall=True)
    a = generalization.dolls(c, proposals(c))[-1]
    stale = replace(a, xy=a.xy + [0.040, -0.030])
    found = generalization._reacquire(c, stale)
    np.testing.assert_allclose(found, xy[-1], atol=0.005)
    c.rgb[:] = (145, 89, 68)
    assert generalization._reacquire(c, stale) is None


def test_isolate_bright_body_from_wider_proposal():
    c, _, _ = doll_scene(False)
    raw = generalization._doll_candidates(c, proposals(c))
    family = sorted(raw, key=lambda a: a.w)
    # Keep the RGB unchanged but include a neighboring finger in the
    # estimated width, sufficient to reverse the two smallest ranks.
    width = family[0].w
    family[0] = replace(family[0], w=family[1].w + 0.001)
    clean = generalization._isolate_small(c, family)
    assert clean[0].w == pytest.approx(width, abs=0.004)
    assert clean[0].w < clean[1].w


def test_wide_body_has_a_free_handoff_during_a_swap():
    layout = [(-433, -70), (179, -221), (-362, -169), (420, -130), (-166, -236)]
    c, _, _ = doll_scene(False, layout=layout)
    jobs = generalization.order_dolls(c, proposals(c))
    largest = max(j.obj.w for j in jobs)
    wide = [j for j in jobs if j.obj.w == largest]
    assert [j.side for j in wide] == ["left", "right"]
    np.testing.assert_allclose(wide[0].dst, wide[1].obj.xy)
    frames, trace = replay(c, "sort nesting dolls by size")
    assert frames < 1000
    assert sum(label == "release" for label, _ in trace) == len(jobs)


def test_full_table_sweep_stages_the_lightest_body():
    layout = [(413, -124), (171, -145), (330, -18), (-380, -45), (-290, -120)]
    c, _, _ = doll_scene(False, layout=layout)
    jobs = generalization.order_dolls(c, proposals(c))
    small = [j for j in jobs if j.obj.w < 0.040]
    assert [j.side for j in small] == ["right", "left"]
    np.testing.assert_allclose(small[0].dst, small[1].obj.xy)
    frames, trace = replay(c, "sort nesting dolls by size")
    assert frames < 1000
    assert sum(label == "release" for label, _ in trace) == len(jobs)


def test_texture_proposals_cannot_strand_a_doll():
    """Every row intersects a patch of high-contrast grain at the left end."""
    layout = [(-120, -235), (222, -190), (402, -50), (370, -172), (-405, -108)]
    c, _, _ = doll_scene(True, layout=layout)
    items = proposals(c)
    members = generalization.dolls(c, items)
    for y in (-0.045, -0.14, -0.235):
        items.append(
            replace(members[0], xy=np.array([-0.21, y]), w=0.04, l=0.11, quality=1.26)
        )
    jobs = generalization.order_dolls(c, items)
    last = {job.obj.w: job.dst for job in jobs}
    assert len(last) == 5
    row = np.array([last[m.w] for m in members])
    assert np.ptp(row[:, 1]) < 0.004
    assert np.all(np.diff(row[:, 0]) > 0.08)


@pytest.mark.parametrize("paint", [(40, 28, 54), (178, 24, 42)])
def test_plain_table_can_have_disconnected_paint(paint):
    wood = (120, 82, 60)
    c, centers, _ = crowded_scene(paint, wood, (1.0, 1.0, 1.0), True)
    # Remove only the rear clutter. The face and crown still differ.
    assert generalization._busy_table(c)
    c.rgb[:165] = wood
    assert not generalization._busy_table(c)
    group = generalization.dolls(c, proposals(c))
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.010)
