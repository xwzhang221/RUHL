"""Checks for ambiguous sorting silhouettes and conveyor contact geometry.

When matching fails despite a similar print, compare the projected sizes
at the two plausible contact heights. Check the approach and the closure
separately. This assumes the face is visible and approximately horizontal.
"""

import cv2
import numpy as np
import pytest

from . import dynamic_mem as mem
from .motion import interpolate
from .test_r14_dynmem import ORDER, WOOD, sorting_scene, tip
from .test_r36_conveyor import belt_scene, paint


def dish(c, x, y):
    angles = np.linspace(0, 2 * np.pi, 90)
    points = np.c_[
        x + 0.064 * np.cos(angles),
        y + 0.064 * np.sin(angles),
        np.full_like(angles, c.z + 0.030),
    ]
    pixels = np.rint(c.project(points)).astype(np.int32)
    cv2.fillConvexPoly(c.rgb, pixels, (226, 224, 221))


@pytest.mark.parametrize("speed", [0.004, -0.004])
def test_cup_cue_ignores_dish_with_similar_print(speed):
    agent, c = belt_scene()
    background = c.rgb.copy()
    direction = np.sign(speed)
    paint(c, "cup", 0.27 * direction, 0.025)
    for step in mem.match_and_pick_from_conveyor(agent, c):
        if step is not None:
            assert agent.frames >= 256
            assert step.label == "lead belt"
            break
        agent.frames += 8
        c.rgb[:] = background
        t = agent.frames
        if t < 64:
            paint(c, "cup", direction * 0.27 + speed * t, 0.025)
        elif 128 <= t < 256:
            dish(c, -direction * 0.36 + speed * (t - 128), -0.08)
        elif t >= 256:
            paint(c, "cup", -direction * 0.36 + speed * (t - 256), -0.08)
    else:
        pytest.fail("no approach to matching cup")


@pytest.mark.parametrize("speed", [0.004, -0.004])
def test_dish_grasp_follows_one_wall(speed):
    agent, c = belt_scene()
    x, y = -np.sign(speed) * 0.09, -0.1
    dish(c, x, y)
    (a,) = mem._conveyor_faces(c)
    assert a.h == 0.030
    np.testing.assert_allclose(a.xy, [x, y], atol=0.004)
    side, path = mem._conveyor_drop(agent, a, np.array([speed, 0.0]))
    elapsed = 0
    contacts = []
    for step in path:
        for label in interpolate(agent.hold, step):
            elapsed += 1
            if label == "track and close":
                xyz = tip(c, side, agent.joints(side))
                contacts.append(xyz)
                assert abs(xyz[0] - (x + speed * elapsed)) < 0.005
                assert 0.04 < y - xyz[1] < 0.065
                assert 0.003 < xyz[2] < 0.020
    assert len(contacts) == mem.PINCH_STEPS


def test_hollow_neighbor_is_split_before_plush_neck():
    _, c = belt_scene()
    c.rgb[:] = WOOD
    dark = (19, 21, 23)
    cv2.circle(c.rgb, (274, 232), 17, dark, -1)
    cv2.ellipse(c.rgb, (274, 259), (13, 17), 0, 0, 360, dark, -1)
    cv2.rectangle(c.rgb, (385, 230), (412, 256), dark, -1)
    cv2.circle(c.rgb, (424, 239), 15, dark, -1)
    cv2.circle(c.rgb, (424, 239), 10, WOOD, -1)
    for x in (225, 355):
        cv2.rectangle(c.rgb, (x, 290), (x + 18, 320), dark, -1)
    items = mem.table_items(c, cleared=True)
    centers = [cv2.minAreaRect(a.contour)[0] for a in items]
    assert len(centers) == 5
    assert sum(x > 380 for x, _ in centers) == 2
    assert sum(abs(x - 274) < 12 for x, _ in centers) == 1


def test_transient_palm_is_rejected_when_all_prints_have_distinct_times():
    _, c = sorting_scene()
    far = sorted(mem.table_items(c, far=True), key=lambda a: a.xy[0])
    watcher = mem.SequenceWatcher(c, far)
    # A hand in a basket-visit image adds a bright patch that never
    # occupied a source site. Independent timings retain the true order.
    rectangle = np.int32([[[270, 99]], [[333, 99]], [[333, 114]], [[270, 114]]])
    palm = mem._item(c, rectangle, 0.035)
    visits = [far[i] for i in ORDER]
    visits[1] = palm
    watcher.departures = lambda original: visits
    c.rgb[:84, 260:380] = 228
    for i in ORDER:
        cv2.drawContours(c.rgb, [far[i].contour], -1, WOOD, -1)
        for _ in range(6):
            assert not watcher.update(c, watcher.tick * 8)
    c.rgb[:84, 260:380] = WOOD
    for _ in range(3):
        ready = watcher.update(c, watcher.tick * 8)
    assert ready
    np.testing.assert_allclose(
        [cv2.minAreaRect(a.contour)[0] for a in watcher.recovered],
        [cv2.minAreaRect(far[i].contour)[0] for i in ORDER],
        atol=1,
    )


def test_round_headphone_silhouette_keeps_cross_band_grasp():
    _, c = belt_scene()
    brown = (145, 82, 47)
    cv2.ellipse(c.rgb, (290, 215), (38, 36), 0, 180, 360, brown, 8)
    for x in (255, 325):
        cv2.ellipse(c.rgb, (x, 228), (10, 22), 0, 0, 360, brown, -1)
    (a,) = mem._conveyor_faces(c)
    assert a.l < 1.4 * a.w
    jaw, height = mem._conveyor_grip(a)
    assert abs(np.sin(jaw)) > 0.99
    assert 0 < height < 0.032
    u, v = c.project([*a.xy, c.z + 0.032])
    assert abs(u - 290) < 5 and 174 < v < 187


def test_lower_blue_patch_without_cap_is_not_an_upright_target():
    _, c = belt_scene()
    cv2.rectangle(c.rgb, (160, 197), (188, 218), (10, 4, 150), -1)
    cv2.rectangle(c.rgb, (160, 193), (188, 196), (210, 210, 210), -1)
    assert not list(mem._conveyor_faces(c))
    cv2.rectangle(c.rgb, (160, 181), (188, 196), (210, 210, 210), -1)
    (can,) = [a for a in mem._conveyor_faces(c) if a.h == 0.14]
    np.testing.assert_allclose(can.xy, c.xy([174, 207], 0.100), atol=0.004)


@pytest.mark.parametrize("landing", [0.0, 0.103])
def test_narrow_case_moves_gently_on_both_loaded_legs(landing):
    agent, c = belt_scene()
    agent.mem["sequence"] = []
    agent.aperture = lambda side: 0.38
    c.rgb[:] = WOOD
    cv2.rectangle(c.rgb, (287, 240), (305, 276), (55, 50, 42), -1)
    (case,) = mem.table_items(c, initial=False, cleared=True)
    job = mem.Job(case, np.array([-0.25, -0.14]), landing, "relay", side="left")
    speeds = {}
    for step in mem._place(agent, job):
        if step is None:
            agent.frames += 8 - agent.frames % 8
            continue
        speeds[step.label] = step.speed
        agent.frames += len(list(interpolate(agent.hold, step)))
    assert speeds["carry"] <= 0.05 and speeds["lift"] <= 0.05
    assert speeds["hover"] > speeds["carry"]
    assert "release" in speeds


@pytest.mark.parametrize("last_seen", [16, 25])
def test_early_shadow_requires_a_distinct_later_departure(last_seen):
    _, c = sorting_scene()
    sources = sorted(mem.table_items(c, far=True), key=lambda a: a.xy[0])
    # A shadow touches the second source and makes its first contour tall.
    second = sources[1]
    sources[1] = mem.replace(second, l=1.6 * second.l)
    watcher = mem.SequenceWatcher(c, sources)
    watcher.order = list(range(5))
    watcher.clear_visits.append((0.8, c.rgb[:194].copy()))
    y, x = watcher.indices(second)
    watcher.times[y, x] = 7
    watcher.times[y[::3], x[::3]] = last_seen
    watcher._separate_early_changes(c, [5, 7, 16, 35, 46])
    if last_seen == 16:
        assert watcher.recovered is None
        assert watcher.order == list(range(5))
    else:
        assert watcher.order == [0, 2, 1, 3, 4]
        assert watcher.recovered[1].l == pytest.approx(second.l)


def test_handoff_refinds_case_after_sliding_past_queued_item():
    agent, c = belt_scene()
    c.rgb[:] = WOOD
    c.rgb[260:301, 319:339] = (49, 50, 51)
    (case,) = mem.table_items(c, cleared=True, initial=False)
    reference = mem.appearance(c, case)
    c.rgb[345:386, 308:328] = (62, 64, 68)
    agent.mem["queued"] = [case]
    agent.last = "right"
    scan = mem._rescan(agent, case, reference, staged=True)
    assert next(scan).label == "clear handoff"
    assert next(scan) is None
    with pytest.raises(StopIteration) as done:
        next(scan)
    assert cv2.minAreaRect(done.value.value.contour)[0][1] > 350


def test_settled_view_completes_four_visits_only_after_a_fifth_removal():
    _, c = sorting_scene()
    far = sorted(mem.table_items(c, far=True), key=lambda a: a.xy[0])
    watcher = mem.SequenceWatcher(c, far)
    for i in ORDER[:-1]:
        cv2.drawContours(c.rgb, [far[i].contour], -1, WOOD, -1)
        watcher.clear_visits.append((0.8, c.rgb[:194].copy()))
    c.rgb = watcher.start.copy()
    assert watcher.departures(c, watcher.clear_visits[-1][1]) is None
    final = watcher.clear_visits[-1][1].copy()
    cv2.drawContours(final, [far[ORDER[-1]].contour], -1, WOOD, -1)
    recovered = watcher.departures(c, final)
    np.testing.assert_allclose(
        [cv2.minAreaRect(a.contour)[0] for a in recovered],
        [cv2.minAreaRect(far[i].contour)[0] for i in ORDER],
        atol=1,
    )


def test_wheeled_toy_uses_open_basket_floor_beside_stack():
    _, c = sorting_scene()
    dst = np.array([-0.40, -0.14])
    car = mem.replace(mem.table_items(c)[0], h=mem.CAR_HEIGHT)
    c.rgb[:] = 230
    np.testing.assert_allclose(mem._basket_landing(c, car, dst), dst)
    u, v = np.rint(c.project([*dst, c.z + 0.070])).astype(int)
    c.rgb[v - 16 : v + 16, u - 16 : u + 16] = 50
    near = mem._basket_landing(c, car, dst)
    assert near[0] == dst[0] and 0.05 < dst[1] - near[1] < 0.09
    u, v = np.rint(c.project([*near, c.z + 0.012])).astype(int)
    c.rgb[v - 16 : v + 16, u - 16 : u + 16] = 90
    np.testing.assert_allclose(mem._basket_landing(c, car, dst), dst)
