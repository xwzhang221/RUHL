"""RGB-only button, rack and hinge programs. All heights are above the table."""

from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, product
from math import atan2, pi

import cv2
import numpy as np

from .arm import R_downward, R_side, chain, rot, solve_ik, unwrap
from .digits import glyphs, hole_count
from .motion import clear_view, down, move
from .regions import channels, components
from .skills import arms, direction
from .vision import fit_circle_3d, fit_cube_3d, wrist_servo_refine


def _card_feature(mask):
    """Unit-length, zero-mean ink map for normalized cross-correlation."""
    x, y, w, h = cv2.boundingRect(mask)
    tile = cv2.resize(mask[y : y + h, x : x + w].astype("f"), (24, 36))
    tile = cv2.GaussianBlur(tile, (5, 5), 1.1)
    tile -= tile.mean()
    return tile / max(np.linalg.norm(tile), 1e-6), w / h


@lru_cache(None)
def _card_templates():
    masks, aspects, labels, holes = glyphs()
    features = [_card_feature(m)[0] for m in masks]
    # Printed sans-serif 3 has two round lobes, unlike Hershey's diagonal.
    for stroke in (7, 10):
        tile = np.zeros((64, 48), np.uint8)
        cv2.ellipse(tile, (23, 21), (13, 11), 0, -175, 90, 1, stroke)
        cv2.ellipse(tile, (23, 43), (14, 11), 0, -90, 175, 1, stroke)
        feature, aspect = _card_feature(tile)
        features.append(feature)
        aspects = np.append(aspects, aspect)
        labels = np.append(labels, 3)
        holes = np.append(holes, 0)
    return np.stack(features), aspects, labels, holes


def upright_digit(rgb):
    """Vote over foreground thresholds in the original, upright head image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if min(h, w) < 8:
        return None
    gray = gray[h // 10 : h - h // 12, w // 9 : w - w // 9]
    ink, paper = np.percentile(gray, [2, 75])
    if paper - ink < 42:
        return None
    templates, aspects, labels, holes = _card_templates()
    votes = []
    for fraction in (0.40, 0.52, 0.64):
        mask = np.uint8(gray < ink + fraction * (paper - ink))
        n, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
        valid = [
            i
            for i in range(1, n)
            if 0.33 * h < stats[i, 3] < 0.85 * h
            and 0.027 * h * w < stats[i, 4] < 0.4 * h * w
            and np.linalg.norm(centers[i] - np.array(mask.shape[::-1]) / 2) < 0.21 * h
        ]
        if not valid:
            continue
        sample = np.uint8(ids == max(valid, key=lambda i: stats[i, 4]))
        tile, aspect = _card_feature(sample)
        count = hole_count(sample)
        scores = (templates * tile).sum((1, 2))
        scores -= 0.22 * abs(holes - count) + 0.55 * abs(aspects - aspect)
        by_value = np.array([max(scores[labels == d]) for d in range(10)])
        # Distinguish the printed loop above/below the stem from a centered zero.
        if count == 1:
            outlines, tree = cv2.findContours(
                sample, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            loop = max(
                (t for t, a in zip(outlines, tree[0]) if a[3] >= 0), key=cv2.contourArea
            )
            _, y, _, height = cv2.boundingRect(sample)
            _, top, _, size = cv2.boundingRect(loop)
            center = (top + size / 2 - y) / height
            if abs(center - 0.5) > 0.10:
                by_value[9 if center < 0.5 else 6] += 0.30
                by_value[0] -= 0.15
        # A narrow upright stem survives blur better than its small serif.
        if aspect < 0.46 and count == 0:
            by_value[1] += 0.25
        votes.append(by_value)
    if votes:
        scores = np.mean(votes, axis=0)
        if scores.max() > 0.38:
            return int(scores.argmax())


def _buttons(c, mask):
    for b in components(c, mask, 0.016, 52):
        if 0.032 < b.w < 0.096 and b.l < b.w * 1.48 and b.solid > 0.78:
            xy, width, error = fit_circle_3d(c, b.contour, 0.016)
            if error < 0.16:
                yield replace(b, xy=xy, w=width, fit=error)


def _warm(h, s, v):
    return ((h < 14) | (h > 170)) & (s > 130) & (v > 180)


def _cream(h, s, v):
    return (v > 178) & (s < 117) & ((h < 40) | (s < 38))


def _button_channels(c):
    """Normalize exposure using the wood surrounding the central controls."""
    h, s, v, visible = channels(c)
    rows, cols = v.shape
    table = v[rows // 3 : 3 * rows // 4, cols // 3 : 2 * cols // 3]
    gain = np.clip(150 / max(1, float(np.median(table))), 0.72, 1.7)
    return h, s, v * gain, visible


def number_scene(c):
    h, s, v, visible = _button_channels(c)
    red = sorted(_buttons(c, visible & _warm(h, s, v)), key=lambda b: b.xy[0])
    blue = list(_buttons(c, visible & (h > 93) & (h < 139) & (s > 120) & (v > 108)))
    rows = []
    for left, middle in combinations(red, 2):
        for confirm in blue:
            row = [left, middle, confirm]
            x, y = np.array([b.xy for b in row]).T
            spacing = np.diff(x)
            if spacing.min() > 0.065 and spacing.max() < 0.245 and np.ptp(y) < 0.03:
                cost = np.ptp(y) + np.ptp(spacing) + np.ptp([b.w for b in row])
                rows.append((cost, row))
    if not rows:
        return
    row = min(rows, key=lambda pair: pair[0])[1]
    cards = []
    for card in components(c, visible & _cream(h, s, v), 0.05, 120, 5):
        x, y, w, height = cv2.boundingRect(card.contour)
        if 0.68 < w / height < 1.55 and 0.046 < card.w < 0.17:
            cards.append(
                (
                    x + w / 2,
                    y + height / 2,
                    w,
                    upright_digit(c.rgb[y : y + height, x : x + w]),
                )
            )
    counts = []
    for b in row[:2]:
        u, v, diameter, _ = cv2.boundingRect(b.contour)
        options = [
            (abs(x - u - diameter / 2) + abs(v - y - 1.25 * diameter), d)
            for x, y, w, d in cards
            if d is not None
            and abs(x - u - diameter / 2) < 0.63 * w
            and 0.45 * diameter < v - y < 3 * diameter
        ]
        if not options:
            return
        counts.append(min(options)[1])
    # The colored contour is the cap, above the skirt. Reproject its
    # centroid onto the same plane used by the wrist fit. At this viewing
    # angle the 11 mm height difference otherwise biases Y toward the cards.
    row = [replace(b, xy=c.xy(c.project([*b.xy, c.z + 0.016]), 0.027)) for b in row]
    return row, counts


def _press_plan(agent, button, count, label, *, gentle=False):
    """Press vertically with the wrist and camera on the front (-Y) side."""
    c, xy = agent.camera, button.xy
    top, bottom, tilt = 0.062, 0.0095, 0.22  # swap confirmation
    if gentle:
        top, bottom, tilt = 0.060, 0.0095, 0.14
    choices = arms(c, xy, xy)
    # For the middle control, stay on the blue button's side when both
    # arms are equally close. This saves two trips through the home pose.
    if abs(xy[0]) < 0.025:
        choices = ["right", "left"]
    for side in choices:
        # Mirror the roll to keep the camera forward without a full wrist turn.
        jaw = pi / 3 if side == "left" else -pi / 3
        R = R_downward(jaw, tilt, pi / 2)
        base = c.robot[side]
        high = solve_ik(base, [*xy, c.z + top], R, iterations=0)
        if high is None:
            continue
        low = solve_ik(base, [*xy, c.z + bottom], R, high, iterations=0)
        if low is None:
            continue
        if gentle:
            # Pull the wrist forward for travel. A direct joint arc from
            # clear view to the middle button swings behind the card plane.
            travel = R_downward(jaw, 0.30, pi / 2)
            hover = solve_ik(base, [*xy, c.z + 0.100], travel, high, iterations=0)
            approach = solve_ik(base, [*xy, c.z + 0.032], R, high, iterations=0)
            if hover is None or approach is None:
                continue
            entry_steps = []
            if label == "press middle":
                front = [xy[0], xy[1] - 0.100, c.z + 0.100]
                entry = solve_ik(base, front, travel, hover, iterations=0)
                if entry is None:
                    continue
                entry_steps.append(move("front of row", side, entry, 0, 0.098, 1))
            # Keep the faster travel above the release height.
            entry_steps.append(move("hover button", side, hover, 0, 0.098, 1))
            steps = [move("above button", side, high, 0, 0.050, 1, 4)]
            # Brake before contact, reverse at depth and pause only at the
            # top of each stroke to let the spring reset.
            for _ in range(count):
                steps.append(move("approach button", side, approach, 0, 0.050, 0, 6))
                steps.append(move(label, side, low, 0, 0.050, 0, 7))
                # Retrace the approach to limit lateral drift during the lift.
                steps.append(move("rebound", side, approach, 0, 0.050, 0, 4))
                steps.append(move("release button", side, high, 0, 0.050, 1, 6))
            steps.append(move("lift clear", side, hover, 0, 0.050, 1, 4))
            return side, entry_steps, steps
        steps = [move("above button", side, high, 0, 0.085, 2)]
        for _ in range(count):
            steps.append(move(label, side, low, 0, 0.041, 4, 9))
            steps.append(move("release button", side, high, 0, 0.048, 3, 9))
        return side, steps


def press_by_number(agent, c):
    scene = number_scene(c)
    if scene is None:
        return
    row, counts = scene
    agent.mem["counts"] = tuple(counts)
    cap_z = 0.027

    def in_view(view, point):
        u, v = view.project(point)
        return (point - view.org) @ view.R[:, 2] > 0 and 80 < u < 560 and 60 < v < 420

    def inspect(side, high, xy):
        # Express the cap in each candidate's link6 frame, then project it
        # through the measured wrist mount. Use a lateral offset only to
        # move the fingertips out of the field of view during inspection.
        base = c.robot[side]
        p, R = chain(c.state[side + "_arm_joint_state"], base)[-1]
        orientation = R_downward(0.08 if side == "left" else -0.08, 0.74, pi / 2)
        view = c.wrists[side]
        target = np.r_[xy, c.z + cap_z]
        for dx in (-0.019 if side == "left" else 0.019, 0):
            tip = np.r_[xy + [dx, -0.021], c.z + 0.070]
            q = solve_ik(base, tip, orientation, high, iterations=0)
            if q is None:
                continue
            origin, rotation = chain(q, base)[-1]
            local = rotation.T @ (target - origin)
            if in_view(view, p + R @ local):
                return move("inspect button", side, q, 0, 0.098, 0, 5)

    def cap_center(camera, side, button, blue):
        view = camera.wrists[side]
        target = np.r_[button.xy, camera.z + cap_z]
        if not in_view(view, target):
            return
        h, s, val = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
        if blue:
            color = (h > 100) & (h < 135) & (s > 150) & (val > 100)
        else:
            color = ((h < 10) | (h > 172)) & (s > 150) & (val > 115)
            color &= cv2.subtract(view.rgb[:, :, 0], view.rgb[:, :, 1]) > 85
        # Count actual colored pixels, excluding the fingers. A cropped edge
        # or the silhouette of a fingertip must never vote for the circle.
        fingers = camera.wrist_finger_mask(side)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(color & (fingers == 0))
        )
        free = cv2.dilate(fingers, np.ones((5, 5), np.uint8)) == 0
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 800:
                continue
            contours, _ = cv2.findContours(
                np.uint8(ids == i), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            contour = max(contours, key=cv2.contourArea)
            x, y = contour[:, 0].T
            rim = contour[free[y, x] & (x > 1) & (x < 638) & (y > 1) & (y < 478)]
            if len(rim) < 100:
                continue
            center, width, error = fit_circle_3d(view, rim, cap_z)
            if not (0.70 * button.w < width < 1.22 * button.w and error < 0.055):
                continue
            if not in_view(view, np.r_[center, camera.z + cap_z]):
                continue
            arc = view.xy(rim[:, 0], cap_z) - center
            inliers = arc[abs(np.linalg.norm(arc, axis=1) - width / 2) < 0.002]
            sectors = np.floor(np.arctan2(inliers[:, 1], inliers[:, 0]) * 6 / pi)
            delta = center - button.xy
            distance = np.linalg.norm(delta)
            if len(np.unique(sectors)) >= 8 and distance < 0.017:
                return button.xy + delta * (0.012 / max(0.012, distance))

    labels = ("press left", "press middle", "confirm")
    plans, inspections = {}, {}
    cycles = [*counts, 1]

    def plan_at(i, xy):
        # The cards are vertical. Keep the camera pointing out of the row,
        # and the wide axis of the palm parallel to it even at full depth.
        side = "left" if i == 0 else "right"
        base = c.robot[side]
        sign = 1 if side == "left" else -1
        # Shift the final fit, including a wrist correction. Limit rearward
        # travel on a partial rim to keep the palm clear of the cards.
        center_y = row[i].xy[1]
        if i == 2:
            xy = np.array([xy[0], min(xy[1], center_y + 0.002)])
        else:
            fit_y = np.clip(xy[1], center_y - 0.005, center_y + 0.009)
            xy = np.array([xy[0], fit_y - 0.015])
        stroke = R_downward(0.0, 0.30, pi / 2)
        travel = R_downward(sign * 0.36, 0.64 if i == 1 else 0.52, pi / 2)
        front = solve_ik(
            base, [xy[0], xy[1] - 0.048, c.z + 0.240], travel, iterations=0
        )
        # Joint interpolation bows toward the cards during withdrawal.
        # Keep the high pose in front even after re-centering the stroke.
        hover_xy = [xy[0], xy[1] - 0.024]
        hover = solve_ik(base, [*hover_xy, c.z + 0.240], travel, front, iterations=0)
        high = solve_ik(base, [*xy, c.z + cap_z + 0.035], stroke, hover, iterations=0)
        mid = solve_ik(base, [*xy, c.z + 0.032], stroke, high, iterations=0)
        low = solve_ik(base, [*xy, c.z + 0.022], stroke, mid, iterations=0)
        if any(q is None for q in (front, hover, high, mid, low)):
            return
        entry = [
            move("front of row", side, front, 0, 0.098, 0),
            move("hover button", side, hover, 0, 0.098, 0),
        ]
        steps = [move("above button", side, high, 0, 0.093, 0, 8)]
        # Dwell at the shallower contact depth on every red stroke.
        # Take samples from free travel to keep the same cycle time.
        settle = int(i != 2)
        for _ in range(cycles[i]):
            steps.extend(
                [
                    move("approach button", side, mid, 0, 0.05, 0, 5 - settle),
                    move(labels[i], side, low, 0, 0.05, settle, 7),
                    move("rebound", side, mid, 0, 0.05, 0, 4),
                    move("release button", side, high, 0, 0.05, 1 + settle, 6 - settle),
                ]
            )
        steps.append(move("lift clear", side, hover, 0, 0.096, 0, 5))
        return side, entry, steps

    # Preflight every group before moving.
    for i, count in enumerate(cycles):
        if not count:
            continue
        plans[i] = plan_at(i, row[i].xy)
        if plans[i] is None:
            return
        side, _, steps = plans[i]
        inspections[i] = inspect(side, steps[0].goals[side][0], row[i].xy)

    # Each card needs confirmation, including zero. Reuse the blue fit.
    # Park both hands in front together. The idle hand can remain at
    # clearance height until the final coordinated home command.
    initial = plans[2][1][0]
    if 0 in plans:
        initial = replace(initial, goals={**initial.goals, **plans[0][1][0].goals})
    yield initial
    for i in (0, 2, 1, 2):
        if i not in plans:
            continue
        side, entry, steps = plans[i]
        agent.last = side
        if i == 1 or (i == 2 and i not in inspections):
            yield entry[0]
        yield entry[1]
        pose = inspections.pop(i, None)
        if pose is not None:
            yield pose
            yield None
            xy = cap_center(agent.camera, side, row[i], i == 2)
            if xy is not None:
                plan = plan_at(i, xy)
                if plan is not None and plan[0] == side:
                    plans[i] = plan
                    steps = plan[2]
            # The inspection already brought us to within 1 cm of reset.
            yield replace(steps[0], minimum=5)
            yield from steps[1:]
        else:
            yield from steps


_MAT_Z = 0.008
_SWAP_OPEN = 0.065 / 0.088


def _mat_blocks(c, mats):
    h, s, v, visible = _button_channels(c)
    # Saturation alone includes much of the wood. Restrict to the actual discs.
    roi = np.zeros_like(h)
    for mat in mats:
        cv2.drawContours(roi, [cv2.convexHull(mat.contour)], -1, 1, -1)
    color = (s > 122) & ((h < 7) | (h > 33) | (v > 185))
    cubes = {}
    # fit_cube_3d uses the camera's table plane as the base of its silhouette.
    raised = copy(c)
    raised.z += _MAT_Z
    for a in components(c, visible & (roi != 0) & color, _MAT_Z + 0.016, 40):
        if a.w < 0.014 or a.l > 0.093 or a.solid < 0.63:
            continue
        xy, w, angle, error = fit_cube_3d(raised, a.contour, a.xy, a.w)
        i = np.argmin([np.linalg.norm(m.xy - xy) for m in mats])
        if (
            0.016 < w < 0.061
            and np.linalg.norm(mats[i].xy - xy) < 0.47 * mats[i].w
            and (i not in cubes or cubes[i].w < w)
        ):
            # Bound the top plane against color bleed on the small silhouette.
            top = _MAT_Z + np.clip(w, 0.030, 0.036)
            cubes[i] = replace(a, xy=xy, jaw=angle, w=w, l=w, h=top, fit=error)
    return cubes


def swap_scene(c):
    h, s, v, visible = _button_channels(c)
    bright = _cream(h, s, v) | ((s > 125) & (v > 160) & ((h < 6) | (h > 36)))
    discs = []
    for a in components(c, bright & visible, _MAT_Z, 140, 5):
        if 0.043 < a.w < 0.132 and a.l < 1.65 * a.w:
            xy, w, error = fit_circle_3d(c, a.contour, _MAT_Z)
            if error < 0.16:
                discs.append(replace(a, xy=xy, w=w, fit=error))
    buttons = list(_buttons(c, visible & _warm(h, s, v)))
    choices = []
    for mats in combinations(sorted(discs, key=lambda m: m.xy[0]), 3):
        x, y = np.array([m.xy for m in mats]).T
        if np.ptp(y) > 0.024 or min(np.diff(x)) < 0.055:
            continue
        for button in buttons:
            if 0.055 < y.mean() - button.xy[1] < 0.22:
                score = abs(button.xy[0] - x.mean()) + np.ptp(y) + np.ptp(np.diff(x))
                choices.append((score, mats, button))
    if choices:
        _, mats, button = min(choices, key=lambda a: a[0])
        cubes = _mat_blocks(c, mats)
        if len(cubes) == 2:
            return mats, cubes, button


def _wrist_block(c, side, block):
    """Locate the lit red top in a metric patch. Dark side faces bias the center."""
    patch, valid = c.wrist_metric_patch(side, block.xy, block.h, 0.046, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    red = (valid != 0) & ((h < 7) | (h > 172)) & (s > 110) & (v > 85)
    if red.sum() < 400:
        return block.xy, block.jaw
    top = red & (v >= 0.91 * np.percentile(v[red], 85))
    mask = cv2.morphologyEx(np.uint8(top), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    candidates = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        center, (w, l), angle = cv2.minAreaRect(t)
        delta = (np.array(center) - len(mask) // 2) * [0.001, -0.001]
        distance = np.linalg.norm(delta)
        if (
            24 < min(w, l) <= max(w, l) < 43
            and max(w, l) < 1.22 * min(w, l)
            and cv2.contourArea(t) > 0.78 * w * l
            and distance < 0.019
        ):
            jaw = unwrap(-np.deg2rad(angle), block.jaw, pi / 2)
            # At the correct plane the square's width equals its height above
            # the mat. Rescale the wrist ray to undo parallax from head-fit bias.
            view = c.wrists[side]
            z = view.org[2] - c.z
            size = (w + l) * 0.0005
            height = size * (z - _MAT_Z) / (z - block.h + size)
            top_z = _MAT_Z + np.clip(height, 0.030, 0.036)
            uv = view.project([*(block.xy + delta), c.z + block.h])
            candidates.append((distance, view.xy(uv, top_z), jaw))
    if candidates:
        _, xy, jaw = min(candidates, key=lambda a: a[0])
        return xy, jaw
    return block.xy, block.jaw


def _swap_transfer(agent, block, dst):
    c = agent.camera
    for side in arms(c, block.xy, dst):
        # Pick straight down even for an outer-to-outer move. Reach across
        # only while carrying, with level fingers tangent to the reach arc.
        dx, dy = dst - c.robot[side][0][:2]
        landing_jaw = atan2(dy, dx) + pi / 2
        jaw = unwrap(block.jaw, landing_jaw, pi / 2)
        # The offset wrist lens clips the far edge of the cube at lift height.
        hover = down(c, side, block.xy, 0.140, jaw, agent.joints(side))
        if hover is None or chain(hover, c.robot[side])[-1][1][2, 0] > -0.99:
            continue
        yield from agent.switch(side)
        for attempt in range(2):
            yield move("hover", side, hover, _SWAP_OPEN, stay=2)
            yield None
            xy, angle = _wrist_block(agent.camera, side, block)
            jaw = unwrap(angle, jaw, pi / 2)
            grip = 0.021 if not attempt else 0.018
            path = _waypoints(
                agent,
                side,
                [
                    ("center block", xy, 0.105, jaw, 3),
                    ("descend", xy, 0.052, jaw, 5),
                    ("touch", xy, grip, jaw, 5),
                    ("lift", xy, 0.105, jaw, 9),
                    ("carry", dst, 0.105, landing_jaw, 1),
                    ("approach landing", dst, 0.055, landing_jaw, 5),
                    ("land", dst, grip + 0.004, landing_jaw, 5),
                    ("withdraw", dst, 0.105, landing_jaw, 7),
                ],
            )
            if path is None:
                break
            center, descend, touch, lift, carry, approach, land, withdraw = path
            for step in (center, descend, touch, withdraw):
                step.goals[side] = (step.goals[side][0], _SWAP_OPEN)
            yield center
            yield descend
            yield touch
            yield move("pinch", side, touch.goals[side][0], 0, stay=5, minimum=5)
            yield lift
            yield None
            # Allow compliant grasps around 30-35 mm, reject empty or stuck jaws.
            if 0.015 < 0.088 * agent.aperture(side) < 0.055:
                yield carry
                yield approach
                yield land
                yield move("release", side, land.goals[side][0], _SWAP_OPEN, stay=4)
                yield withdraw
                return True
            yield move("miss", side, agent.joints(side), _SWAP_OPEN, stay=2)
            if attempt:
                return False
            jaw += pi / 2
            hover = down(c, side, xy, 0.140, jaw, agent.joints(side))
            if hover is None:
                return False


def swap_blocks(agent, c):
    scene = swap_scene(c)
    if scene is None:
        return
    mats, cubes, button = scene
    a, b = sorted(cubes)
    (empty,) = set(range(3)) - cubes.keys()
    for src, dst in ((a, empty), (b, a), (empty, b)):
        expected = (set(cubes) - {src}) | {dst}
        for _ in range(2):
            block = cubes.get(src)
            if block is None:
                return
            if not (yield from _swap_transfer(agent, block, mats[dst].xy)):
                return
            yield clear_view(agent)
            yield None
            agent.last = None
            cubes = _mat_blocks(agent.camera, mats)
            if (
                set(cubes) == expected
                and np.linalg.norm(cubes[dst].xy - mats[dst].xy) < mats[dst].w * 0.14
            ):
                break
            if dst in cubes and set(cubes) != expected:
                return
            if dst in cubes:
                src = dst
            elif src not in cubes:
                return
        else:
            return
        plan = _press_plan(agent, button, 1, "confirm swap")
        if plan is None:
            return
        side, steps = plan
        yield from agent.switch(side)
        yield from steps


def _waypoints(agent, side, points, grip=0.0):
    """Preflight a Cartesian stroke before sending its first command."""
    q = agent.joints(side)
    plan = []
    for label, xy, z, jaw, minimum in points:
        c = agent.camera
        prev = q
        q = down(c, side, xy, z, jaw, prev)
        if q is None and label in ("above hinge", "fold lid"):
            # At the far edge the forearm must reach over the screen.
            vec = xy - c.robot[side][0][:2]
            for tilt in (1.05, 1.16, 1.27, 1.38):
                R = R_downward(jaw, tilt, atan2(vec[1], vec[0]))
                for sign in (1, -1):
                    q = solve_ik(
                        c.robot[side],
                        [*xy, c.z + z],
                        R * [1, sign, sign],
                        prev,
                        iterations=0,
                    )
                    if q is not None:
                        break
                if q is not None:
                    break
        if q is None:
            return
        plan.append(
            move(label, side, q, grip, 0.082 if minimum == 1 else 0.049, 1, minimum)
        )
    return plan


def _fold_lid(agent, hinge, forward, length, height, start, finish):
    """Follow the outer face of the lid from behind its free edge to the latch."""
    yaw = atan2(forward[1], forward[0]) + pi / 2
    radius = (0.94 if height > 0.06 else 0.65) * length
    points = []
    for t in np.linspace(start, 0, 12):
        p = hinge + forward * (radius * np.cos(t) - 0.013 * np.sin(t))
        z = max(finish, height + radius * np.sin(t) + 0.012 * np.cos(t))
        if not points:
            points.append(("above hinge", p, z + 0.035, yaw, 1))
        points.append(("fold lid", p, z, yaw, 4))
    points.extend(
        [
            ("seat lid", p, finish, yaw, 6),
            ("clear lid", p, finish + 0.105, yaw, 6),
        ]
    )
    for side in arms(agent.camera, points[0][1], p):
        path = _waypoints(agent, side, points)
        if path:
            yield from agent.switch(side)
            for step in path:
                if step.label == "fold lid" and height < 0.06:
                    step = replace(step, stay=0)
                yield step
            return True


def egg_scene(c):
    h, s, v, visible = channels(c)
    white = [
        item
        for item in components(c, (s < 41) & (v > 182) & visible, 0.035, 320, 5)
        if 0.080 < item.w < 0.224 and item.l < 0.44
    ]
    # Tighten the brightness cut when highlights on varnished wood
    # connect the rim to the table. Rank both masks by basket geometry.
    straw = [
        item
        for threshold in (180, 205)
        for item in components(
            c,
            (h > 8) & (h < 34) & (v > threshold) & (s > 28) & (s < 152) & visible,
            0.056,
            320,
            9,
        )
        if 0.115 < item.w < 0.35 and item.l < 0.41
    ]
    if not white or not straw:
        return
    holder = max(white, key=lambda a: a.l * a.w)
    baskets = [
        a for a in straw if abs(a.xy[0] - holder.xy[0]) > 0.12 and a.l < 1.85 * a.w
    ]
    if not baskets:
        return
    basket = min(baskets, key=lambda a: abs(a.w - 0.24) + abs(a.l - 0.27))
    # Measure only the front half. Projecting the raised lid into the table
    # would put the back row of cups under the hinge.
    outline = c.xy(holder.contour[:, 0], 0.026)
    front = outline[outline[:, 1] < outline[:, 1].min() + 0.75 * holder.w]
    (x, y), dims, theta = cv2.minAreaRect(front.astype("f"))
    yaw = (np.deg2rad(theta) + pi / 4) % (pi / 2) - pi / 4
    across, back = direction(yaw), direction(yaw + pi / 2)
    size = max(dims)
    lip = np.array([x, y]) - back * min(dims) * 0.5
    cells = [
        lip + size * (i * across + j * back)
        for j in (0.70, 0.27)
        for i in (-0.22, 0.22)
    ]
    return basket, cells, lip + back * size * 0.97, -back, size


def _lid_open(c, hinge, forward, size):
    # A raised white lid projects well behind the hinge. A shut lid
    # covers the cups, so do not interpret it as four empty cells.
    _, s, v, visible = channels(c)
    uv = c.project([*(hinge - 0.62 * size * forward), c.z + 0.04])
    x, y = np.rint(uv).astype(int)
    crop = np.s_[max(y - 9, 0) : y + 10, max(x - 14, 0) : x + 15]
    return np.count_nonzero((s[crop] < 55) & (v[crop] > 166) & visible[crop]) > 100


def _open_holder(agent, hinge, forward, size):
    # Pinch the lip, following its tangent until the fingers point down.
    # Finish over center with the pads against the inside face.
    yaw = atan2(-forward[1], -forward[0])
    edge = hinge + forward * (size - 0.006)
    start = R_side(yaw, 0.10, -pi / 2)
    for side in arms(agent.camera, edge, hinge):
        points = [
            ("approach lip", edge + forward * 0.055, 0.054, start, 0.36, 1),
            ("catch lip", edge, 0.054, start, 0.36, 5),
            ("hold lip", edge, 0.054, start, 0.05, 5),
        ]
        for t in np.linspace(0.23, 1.12, 7):
            p = hinge + forward * ((size - 0.006) * np.cos(t) + 0.015 * np.sin(t))
            z = 0.039 + (size - 0.006) * np.sin(t) + 0.015 * np.cos(t)
            R = R_side(yaw, t, -pi / 2)
            points.append(("open lid", p, z, R, 0.05, 4))
        points.extend(
            [("release lip", p, z, R, 0.39, 5), ("clear lip", p, z + 0.04, R, 0.39, 4)]
        )
        path = _pose_path(agent, side, points)
        R = R_side(yaw, 0.83, -pi / 2)
        push = _pose_path(
            agent,
            side,
            [
                ("inside lid", hinge + forward * 0.091, 0.039 + size * 0.8, R, 0, 5),
                ("prop lid", hinge - forward * 0.025, 0.039 + size * 0.8, R, 0, 8),
                ("clear lid", hinge - forward * 0.025, 0.084 + size, R, 0, 5),
            ],
        )
        if path and push:
            yield from agent.switch(side)
            for step in path:
                yield replace(
                    step,
                    speed=0.17,
                    minimum=min(step.minimum, 2),
                    stay=int(step.label == "hold lip"),
                )
            for step in push:
                yield replace(step, speed=0.17, minimum=min(step.minimum, 2), stay=0)
            yield replace(clear_view(agent), speed=0.17)
            agent.last = None
            yield None
            return _lid_open(agent.camera, hinge, forward, size)


def _eggs(c, basket):
    h, s, v, visible = channels(c)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY).astype("f")
    var = cv2.blur(gray**2, (5, 5)) - cv2.blur(gray, (5, 5)) ** 2
    region = np.zeros_like(h)
    cv2.fillConvexPoly(region, cv2.convexHull(basket.contour), 1)
    smooth = (var < 240) & (s < 108) & (s > 10) & (h > 6) & (h < 33) & (v > 169)
    dist = cv2.distanceTransform(
        np.uint8(smooth & visible & (region > 0)), cv2.DIST_L2, 5
    )
    # Score the shell interior as well as the surround. A dark basket
    # wall by itself was outranking smooth eggs in the middle.
    dark = cv2.blur(np.float32((v < 162) & visible), (33, 33))
    score = dist + 8 * dark + 6 * cv2.blur(np.float32(smooth), (17, 17))
    peaks = (score == cv2.dilate(score, np.ones((19, 19), np.uint8))) & (dist >= 3.5)
    candidates = []
    for y, x in np.argwhere(peaks):
        p = c.xy([x, y], 0.034)
        offset = np.linalg.norm(p - basket.xy)
        # Adjacent eggs can conceal the dark floor. A broad smooth peak
        # is evidence even with no dark surround, unlike a woven strand.
        if offset < 0.47 * basket.w and (dark[y, x] > 0.085 or dist[y, x] >= 8):
            candidates.append((score[y, x] - 32 * offset, p))
    centers = []
    for _, p in sorted(candidates, key=lambda t: -t[0]):
        if all(np.linalg.norm(p - q) > 0.043 for q in centers):
            centers.append(p)
    return centers[:4]


def _shell_ovals(patch, valid, camera=None):
    """Fit separate shells in a rectified wrist image at one pixel per mm."""
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype("f")
    var = cv2.blur(gray**2, (5, 5)) - cv2.blur(gray, (5, 5)) ** 2
    shell = (valid > 0) & (h > 10) & (h < 35) & (s < 100) & (v > 165)
    smooth = np.uint8(shell & (var < 210))
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(smooth, cv2.DIST_L2, 5)
    peaks = (
        (dist == cv2.dilate(dist, np.ones((21, 21), np.uint8)))
        & (dist > 10)
        & (dist < 29)
    )
    origin = (np.array(dist.shape[::-1]) - 1) / 2
    theta = np.linspace(0, 2 * pi, 72, endpoint=False)
    rays = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    candidates = []
    for y, x in np.argwhere(peaks):
        # Trace rays out to the first texture change. Discard rays which
        # run into another shell, a fingertip or the image boundary.
        uv = np.rint([x, y] + rays[:, None] * np.arange(1, 36)[:, None]).astype(int)
        u, v = np.clip(uv, 0, 2 * origin).astype(int).transpose(2, 0, 1)
        radius = np.argmax(smooth[v, u] == 0, axis=1)
        index = np.arange(len(rays)), radius
        good = (radius > 11) & (radius < 33) & (valid[v[index], u[index]] > 0)
        good &= (uv[index] == np.stack([u[index], v[index]], axis=1)).all(axis=1)
        if good.sum() < 34:
            continue
        rim = [x, y] + rays[good] * (radius[good, None] + 2)
        center, (w, l), angle = cv2.fitEllipse(rim.astype("f"))
        delta = np.array(center) - origin
        if 28 < w < 52 and 36 < l < 66 and np.linalg.norm(delta + origin - [x, y]) < 12:
            cost = abs(w - 40) + abs(l - 52) - good.sum() * 0.25
            axis = -np.deg2rad(angle)
            if camera is not None:
                # Projecting an elevated shell onto a flat plane stretches
                # its silhouette along the viewing ray. Remove the vertical
                # radius contribution before taking the short axis.
                offset = delta * [0.001, -0.001] - camera[:2]
                slope = offset / camera[2]
                major = direction(axis + pi / 2)
                shape = (l * l - w * w) * np.outer(major, major)
                shape -= 38**2 * np.outer(slope, slope)
                values, axes = np.linalg.eigh(shape)
                if values[1] - values[0] > 300:
                    normal = axes[:, 0]
                    axis = unwrap(atan2(normal[1], normal[0]), axis, pi)
            candidates.append((cost, delta, w, axis))
    # Several maxima can share the same shell, especially on a specular streak.
    centers = []
    for _, delta, w, angle in sorted(candidates, key=lambda t: t[0]):
        if all(np.linalg.norm(delta - q) > 34 for q in centers):
            centers.append(delta)
            yield delta * [0.001, -0.001], w * 0.001, angle


def _shell_grip(c, side, p, jaw):
    patch = c.wrist_metric_patch(side, p, 0.032, 0.064, 1000, True)
    for delta, width, angle in _shell_ovals(*patch):
        if np.linalg.norm(delta) < 0.030:
            return p + delta, width, unwrap(angle, jaw, pi)
    return p, 0.040, jaw


def _basket_eggs(c, side, basket):
    """Survey the full basket, including shells missed or moved since the head view."""
    patch = c.wrist_metric_patch(side, basket.xy, 0.046, 0.125, 1000, True)
    eggs = []
    camera = c.wrists[side].org - [*basket.xy, c.z + 0.046]
    for delta, width, angle in _shell_ovals(*patch, camera):
        if np.linalg.norm(delta) < 0.42 * basket.w and width < 0.051:
            eggs.append((basket.xy + delta, width, angle))
    return eggs[:4]


def _egg_grasp(eggs, basket, failed, base, roll):
    """Prefer a free minor axis. Penalize either pad touching a neighbor or rim."""
    choices = []
    for i, (p, width, axis) in enumerate(eggs):
        retry = any(np.linalg.norm(p - q) < 0.025 for q in failed)
        # A large deviation clears a neighbor at the cost of pinching
        # diagonally across the shell. It can then roll out during the turn.
        angles = (
            np.arange(12) * pi / 12
            if axis is None
            else axis + np.arange(-2, 3) * 0.075
        )
        for jaw in angles:
            tips = p + np.array([[-0.034], [0.034]]) * direction(jaw)
            gap = 0.44 * basket.w - np.linalg.norm(tips - basket.xy, axis=1).max()
            for j, (other, _, _) in enumerate(eggs):
                if i != j:
                    gap = min(gap, np.linalg.norm(tips - other, axis=1).min() - 0.032)
            # Avoid a half turn when the minor axis straddles the roll stop.
            dx, dy = p - base[:2]
            wrist = unwrap(atan2(dy, dx) + pi / 2 - jaw, roll, pi)
            if abs(wrist) > pi - 0.04:
                wrist -= np.sign(wrist) * pi
            score = min(gap, 0.014) - 0.004 * abs(wrist - roll)
            if axis is not None:
                score -= 0.018 * abs(jaw - axis)
            choices.append(((not retry, score), p, width, jaw, retry))
    return max(choices, key=lambda item: item[0])[1:]


def _egg_transfer(agent, side, center, width, jaw, dst, place, retry):
    # Keep the wrist camera in front of the raised lid at every cup.
    c = agent.camera
    transit = 0.209

    def pose_at(pitch, height, advance):
        xy = dst + direction(place + pi / 2) * advance
        return solve_ik(
            c.robot[side],
            [*xy, c.z + height],
            R_side(place + pi / 2, pitch),
            iterations=0,
        )

    # A far back cup can be reachable at the seat but beyond the elbow
    # limit overhead. Pitch toward the hinge to recover horizontal reach.
    for pitch in (1.08, 0.98, 0.88, 0.78, 0.68):
        carry = pose_at(pitch, transit, 0)
        if carry is not None:
            break
    lower = pose_at(0.77, 0.098, 0.0)
    seat = pose_at(0.31, 0.059, 0.008)
    if any(q is None for q in (carry, lower, seat)):
        return False
    # At the observed 46 mm equator, keep the pads below the widest
    # part without bottoming out on the wicker. Reach deeper on a miss.
    depth = 0.024 if retry else 0.033
    pinch = 0.010 / 0.088
    opening = float(np.clip(width + 0.017, 0.054, 0.064) / 0.088)
    pick = _waypoints(
        agent,
        side,
        [
            ("align egg", center, 0.135, jaw, 5),
            ("approach egg", center, 0.074, jaw, 4),
            ("straddle egg", center, depth, jaw, 6),
            ("lift shell", center, 0.074, jaw, 6),
            ("lift egg", center, transit, jaw, 8),
        ],
        pinch,
    )
    if pick is None:
        return False
    for step in pick[:3]:
        yield replace(
            step,
            goals={side: (step.goals[side][0], opening)},
            speed=0.19 if step.label == "align egg" else 0.104,
            stay=int(step.label == "straddle egg"),
        )
    yield move("hold egg", side, pick[2].goals[side][0], pinch, stay=2, minimum=5)
    yield replace(pick[3], stay=0)
    yield replace(pick[4], speed=0.092, stay=0)
    yield None
    gap = agent.aperture(side) * 0.088
    print("LIFT",agent.frames,round(gap*1000,1),round(jaw,2),flush=True)
    if not 0.024 < gap < 0.058:
        yield move("miss", side, agent.joints(side), opening, stay=1)
        return False
    # Let the shell settle over the cup before pitching the wrist forward.
    yield move("carry egg", side, carry, pinch, 0.076, minimum=23)
    yield None
    print("CARRY",agent.frames,round(agent.aperture(side)*88,1),flush=True)
    yield move("lower egg", side, lower, pinch, 0.083, minimum=13)
    yield move("seat egg", side, seat, pinch, minimum=10)
    # Let the grip settle before queuing the opening motion.
    yield None
    print("SEAT",agent.frames,round(agent.aperture(side)*88,1),flush=True)
    # Limit the opening between cups until the pads have cleared the shell.
    yield move("free egg", side, seat, 0.61, stay=3)
    yield move("leave cup", side, lower, 0.61, 0.11, minimum=6)
    yield move("clear cup", side, carry, 0.61, 0.13, minimum=6)
    return True


def _filled_cells(c, cells):
    """Look for warm shells against the white cups after withdrawal."""
    h, s, v, visible = channels(c)
    shells = (h > 5) & (h < 35) & (s > 22) & (v > 125) & visible
    filled = []
    for cell in cells:
        x, y = np.rint(c.project([*cell, c.z + 0.041])).astype(int)
        crop = shells[max(0, y - 9) : y + 10, max(0, x - 9) : x + 10]
        filled.append(np.count_nonzero(crop) > 55)
    return filled


def fill_egg_holder(agent, c):
    scene = egg_scene(c)
    if scene is None:
        return
    basket, cells, hinge, forward, size = scene
    side = "left" if basket.xy[0] < hinge[0] else "right"
    if not _lid_open(c, hinge, forward, size) and not (
        yield from _open_holder(agent, hinge, forward, size)
    ):
        return
    place = atan2(forward[1], forward[0]) + pi / 2
    # Mirror the camera offset as well as the arm. Open pads keep the
    # center of the basket visible in the wrist's downward view.
    sign = 1 if side == "left" else -1
    survey = basket.xy + [-sign * 0.038, 0.036]
    failed = []
    filled = _filled_cells(agent.camera, cells)
    while not all(filled) and agent.frames < 490:
        seeds = _eggs(agent.camera, basket)
        used = []
        pending = [cell for cell, full in zip(cells, filled) if not full]
        while pending and agent.frames < 533:
            q = down(
                c, side, survey, 0.205, sign * 0.60 + pi, agent.joints(side), 2 * pi
            )
            if q is None:
                return
            yield from agent.switch(side)
            yield move("inspect egg", side, q, 1.0, 0.19, 1)
            yield None
            view = agent.camera
            # The basket pose also clears the head's view of the carton.
            # If a shell rolls to a different cup, use the actual vacant one.
            if not _lid_open(view, hinge, forward, size):
                break
            observed = _filled_cells(view, cells)
            pending = [cell for cell, full in zip(cells, observed) if not full]
            if not pending:
                break
            eggs = _basket_eggs(view, side, basket)
            fallback = not eggs
            if fallback:
                # If the wrist is occluded, recheck a head candidate locally.
                eggs = [
                    (p, 0.040, None)
                    for p in seeds
                    if all(np.linalg.norm(p - loc) > 0.028 for loc in used)
                ]
                if not eggs:
                    break
            p, width, jaw, retry = _egg_grasp(
                eggs, basket, failed, c.robot[side][0], q[5]
            )
            if fallback:
                p, _, _ = wrist_servo_refine(view, side, p, 0.032, 0.04, jaw, True)
                p, width, jaw = _shell_grip(view, side, p, jaw)
            ok = yield from _egg_transfer(
                agent, side, p, width, jaw, pending[0], place, retry
            )
            if ok:
                used.append(p)
                pending.pop(0)
            else:
                failed.append(p)
                if retry:
                    break

        yield replace(clear_view(agent), speed=0.16)
        agent.last = None
        yield None
        if not _lid_open(agent.camera, hinge, forward, size) and (
            agent.frames > 370
            or not (yield from _open_holder(agent, hinge, forward, size))
        ):
            return
        # Contact alone cannot reserve a cup. Recheck all four after withdrawal.
        filled = _filled_cells(agent.camera, cells)
        print("END",agent.frames,filled,flush=True)
    for attempt in range(2):
        if not all(filled) or agent.frames > 632:
            return
        for step in _fold_lid(agent, hinge, forward, size, 0.039, 2.18, 0.054):
            yield replace(
                step,
                speed=0.14,
                minimum=min(step.minimum, 3),
                stay=5 if step.label == "seat lid" else 0,
            )
        if attempt or agent.frames > 600:
            return
        # Inspect from outside the lid's silhouette. A second sweep is
        # safe only if the lid stayed open and all four cups remain full.
        yield clear_view(agent)
        agent.last = None
        yield None
        if not _lid_open(agent.camera, hinge, forward, size):
            return
        filled = _filled_cells(agent.camera, cells)


def _table_foreground(c, visible):
    """Measure chroma and intensity relative to the tabletop, ignoring the wall."""
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    region = lab[100:338, 90:550]
    samples = region[visible[100:338, 90:550]]
    if not len(samples):
        return np.zeros_like(visible)
    delta = (lab - np.median(samples, axis=0)) * [0.63, 1, 1]
    return visible & (np.linalg.norm(delta, axis=2) > 26)


def _exclude_plain_table(c, visible):
    # On a nearly uniform surface, remove the dominant background before
    # closing contours. A dark table can otherwise join both ear cups to
    # the riser. Retain the full image for textured and multicolor wood.
    sample = c.rgb[110:320:3, 115:525:3].astype("f")
    table = np.median(sample, axis=(0, 1))
    if np.mean(np.max(abs(sample - table), axis=2) < 9) < 0.36:
        return visible
    return visible & (np.max(abs(c.rgb.astype("f") - table), axis=2) > 9)


@dataclass
class _Bridge:
    xy: np.ndarray
    jaw: float


def _headband(c, visible, foreground, *, front_only=False):
    """Fit an arch and two pads in a rectified view of the front of the desk."""
    # A connected component can include a dock rail, or split into three
    # parts when the band and the table have similar brightness. Match the
    # occupied and empty regions separately, without assuming a shell hue.
    ppm = 400
    # Include the full pads even if the bridge is close to the front
    # workspace limit. Otherwise matchTemplate can only fit a rotated arc.
    corners = np.float32([[-0.46, 0.14], [0.46, 0.14], [0.46, -0.48], [-0.46, -0.48]])
    uv = c.project(np.c_[corners, np.full(4, c.z + 0.026)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), (corners - corners[0]) * np.float32([ppm, -ppm])
    )
    edges = cv2.Canny(c.rgb, 25, 55) if front_only else cv2.Canny(c.rgb, 45, 95)
    contrast = cv2.dilate(edges, np.ones((5, 5), np.uint8)) / 255
    # On a uniform surface even a near-black band against charcoal
    # has a distinct silhouette after removing the dominant color.
    plain = np.mean(visible[220:340, 200:440]) < 0.75
    evidence = visible * ((1.0 if plain else foreground) + 0.65 * contrast)
    patch = cv2.warpPerspective(evidence.astype("f"), H, (368, 248))
    if front_only:
        patch = cv2.warpPerspective(contrast.astype("f"), H, (368, 248))
    v, u = np.mgrid[-50:51, -50:51] / ppm
    best = None
    # The band and ear pads project from different heights. Vary
    # the apparent radius so a smaller arch need not match at a steep yaw.
    for yaw, scale in product(np.linspace(-0.6, 0.6, 13), (0.84, 0.92, 1.0)):
        x = abs(u * np.cos(yaw) - v * np.sin(yaw)) / scale
        y = (u * np.sin(yaw) + v * np.cos(yaw)) / scale
        radius = np.hypot(x / 0.087, (y + 0.017) / 0.087)
        band = (abs(radius - 1) < 0.14) & (y < -0.014)
        pads = ((x - 0.049 + 0.32 * (y - 0.05)) / 0.032) ** 2 + (
            (y - 0.052) / 0.061
        ) ** 2 < 1
        gap = ((radius < 0.72) & (y < 0.001)) | (radius > 1.24) & (y < -0.02)
        template = 0.6 * band / band.sum() + 0.4 * pads / pads.sum() - gap / gap.sum()
        scores = cv2.matchTemplate(patch, template.astype("f"), cv2.TM_CCORR)
        if front_only:
            # The headset rests in front of the keyboard, between the stands.
            scores[: int((0.14 + 0.075 + scale * 0.104) * ppm) - 50] = 0
            scores[:, :45] = scores[:, -45:] = 0
        _, score, _, (i, j) = cv2.minMaxLoc(scores)
        # A circular band alone barely constrains yaw. Prefer the
        # centered grasp when both pad fits are equally plausible.
        score -= 0.16 * yaw**2
        if score > (0.13 if front_only else 0.35) and (best is None or score > best[0]):
            center = corners[0] + np.array([i + 50, -j - 50]) / ppm
            bridge = center + scale * 0.104 * direction(yaw + pi / 2)
            best = score, _Bridge(bridge, yaw)
    if best:
        return best[1]


def _keyboard_edge(c):
    """Fit the front lip, with the parallel screen bezel as a fallback."""
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    choices = []
    for line in lines.reshape(-1, 2, 2):
        u, v = sorted(line + 0.5, key=lambda p: p[0])
        if v[0] - u[0] < 58:
            continue
        for z, delta in ((0.084, 0), (0.199, 0.168), (0.199, 0.153), (0.084, 0.054)):
            p, q = c.xy([u, v], z)
            d = q - p
            w = np.linalg.norm(d)
            front = np.array([d[1], -d[0]]) / max(1e-6, w)
            lip = (p + q) / 2 + delta * front
            if not (
                0.132 < w < 0.192
                and -0.04 < lip[0] < 0.17
                and -0.086 < lip[1] < -0.036
                and -0.23 < front[0] < 0.05
            ):
                continue
            x, y = np.linspace(u, v, 24).astype(int).T
            if y.min() < 4 or y.max() >= len(gray) - 4:
                continue
            above = np.median(gray[y - 3, x])
            below = np.median(gray[y + 3, x])
            inner = delta in (0.153, 0.054)
            dark, light = (above, below) if inner else (below, above)
            if dark > 92 or light - dark < 8:
                continue
            cost = (
                abs(w - (0.16 if inner else 0.174))
                + 1.25 * abs(lip[1] + 0.061)
                + (0.045 if delta == 0.054 else 0.012 if delta else 0)
            )
            choices.append((cost, lip, front, 0.126))
    if choices:
        return min(choices, key=lambda t: t[0])[1:]


def _laptop_arc(c):
    # Rectify near the centre of the ear cups. Match the two sides of an
    # arc by their normal directions, irrespective of foreground polarity.
    yy, xx = np.mgrid[:176, :368]
    uv = c.project(
        np.dstack((xx / 400 - 0.46, 0.04 - yy / 400, np.full(xx.shape, c.z + 0.039)))
    )
    rgb = cv2.remap(c.rgb, (uv - 0.5).astype("f"), None, cv2.INTER_LINEAR)
    dx = cv2.Sobel(rgb, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(rgb, cv2.CV_32F, 0, 1)
    xx, xy, yy = [(u * v).sum(2) for u, v in ((dx, dx), (dx, dy), (dy, dy))]
    norm = np.sqrt(xx + yy)
    w = 1 / (norm**2 + 45**2)
    maps = [w * (xx + yy), w * (xx - yy), w * 2 * xy]
    # On a patterned surface the cups interrupt the background texture.
    # On a plain surface their own seams can reverse that contrast.
    texture = np.clip((maps[0][60:135, 60:290].mean() - 0.6) / 0.18, 0, 1)
    v, u = np.mgrid[-48:49, -48:49].astype("f")
    r = np.hypot(u, v)
    best = None
    for radius in (32, 35, 38):
        arch = np.exp(-(((r - radius) / 2.1) ** 2)) + 0.6 * np.exp(
            -(((r - radius + 8) / 2.8) ** 2)
        )
        arch -= 0.55 * np.exp(-(((r - radius - 6) / 3.2) ** 2)) + 0.45 * np.exp(
            -(((r - radius + 14) / 3.2) ** 2)
        )
        for yaw in np.linspace(-0.52, 0.52, 9):
            x = abs(u * np.cos(yaw) - v * np.sin(yaw))
            y = u * np.sin(yaw) + v * np.cos(yaw)
            band = arch * np.clip((6 - y) / 13, 0, 1)
            cups = ((x - 21 + 0.3 * (y - 23)) / 12) ** 2 + ((y - 23) / 20) ** 2
            pads = 0.38 * np.exp(-(((cups - 1) / 0.5) ** 2)) - 0.18 * np.exp(
                -(((cups - 2) / 0.6) ** 2)
            )
            templates = [
                band + pads,
                band * (u * u - v * v) / (1 + r * r),
                band * 2 * u * v / (1 + r * r),
            ]
            scores = sum(
                cv2.matchTemplate(img, mask.astype("f"), cv2.TM_CCORR)
                for img, mask in zip(maps, templates)
            )
            if texture > 0:
                inside = np.clip((0.72 - cups) / 0.5, 0, 1)
                border = np.clip(1 - abs(cups - 2), 0, 1)
                upper = np.clip((4 - y) / 15, 0, 1)
                shell = np.exp(-(((r - radius + 4) / 2.8) ** 2)) * upper
                outside = np.exp(-(((r - radius - 4) / 4.0) ** 2)) * upper
                cushion = (
                    border / border.sum()
                    - inside / inside.sum()
                    + 0.7 * (outside / outside.sum() - shell / shell.sum())
                ).astype("f")
                scores += (
                    740 * texture * cv2.matchTemplate(maps[0], cushion, cv2.TM_CCORR)
                )
            # Keep the centre left of the upright rack.
            _, score, _, (i, j) = cv2.minMaxLoc(scores[11:76, 4:220])
            score /= radius
            if best is None or score > best[0]:
                center = np.array([(i + 52) / 400 - 0.46, 0.04 - (j + 59) / 400])
                best = (
                    score,
                    _Bridge(center + (radius - 4) / 400 * direction(yaw + pi / 2), yaw),
                )
    return best


def _laptop_dock(c):
    # The foot and the tops of the rails project to different places.
    # Score long edges on both planes, including the slanted near ends.
    y, x = np.mgrid[-0.175:-0.025:0.003, 0.27:0.38:0.003]
    centers = np.column_stack((x.ravel(), y.ravel()))
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    norm = np.hypot(dx, dy)
    w = 1.0 / np.sqrt(norm**2 + 70**2)
    edges = np.stack((abs(dx) * w, abs(dy) * w, norm * w), axis=-1)
    best = None
    for angle in np.linspace(-0.28, 0.28, 15):
        across = direction(angle)
        along = direction(angle + pi / 2)
        # xyz points on each edge, sampled at regular intervals
        lines = []
        for side in [-1, 1]:
            for off, length, z, weight in [
                (0.0265, 0.067, 0.004, 1),
                (0.0108, 0.047, 0.049, 1.4),
            ]:
                lines.append(
                    ([side * off, -length, z], [side * off, length, z], 0, weight)
                )
            lines.append(
                ([side * 0.020, -0.055, 0.006], [side * 0.011, -0.047, 0.049], 2, 1)
            )
            lines.append(
                ([side * 0.007, -0.055, 0.006], [side * 0.007, -0.047, 0.049], 2, 1)
            )
            lines.append(
                ([-0.026, side * 0.068, 0.004], [0.026, side * 0.068, 0.004], 1, 0.6)
            )
        scores = np.zeros(len(centers))
        for p, q, channel, weight in lines:
            u, v, z = np.linspace(p, q, 13)[1:-1].T
            xy = centers[:, None] + u[:, None] * across + v[:, None] * along
            uv = c.project(np.dstack((xy, np.broadcast_to(c.z + z, xy.shape[:2]))))
            scores += weight * cv2.remap(
                edges[:, :, channel], (uv - 0.5).astype("f"), None, 1
            ).mean(axis=1)
        i = np.argmax(scores)
        if best is None or scores[i] > best[0]:
            best = scores[i], _Bridge(centers[i], angle)
    return best[1]


def _laptop_saddle(c):
    # Project a vertical post. The table texture can merge into either
    # edge, but rarely follows its full height up to the cradle.
    y, x = np.mgrid[-0.005:0.14:0.003, -0.39:-0.218:0.003]
    base = np.column_stack((x.ravel(), y.ravel()))
    z = np.linspace(0.027, 0.211, 24)
    points = np.broadcast_to(base[:, None, :], (len(base), len(z), 2))
    uv = c.project(np.dstack((points, np.broadcast_to(c.z + z, points.shape[:2]))))
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)

    def light(dx):
        return cv2.remap(
            gray, (uv + np.array([dx, 0]) - 0.5).astype("f"), None, cv2.INTER_LINEAR
        ).astype(float)

    core = np.maximum(light(-2), light(2))
    edge = (light(-7) + light(7)) / 2
    score = np.mean(
        np.clip((65 - core) / 45, 0, 1) + np.clip((edge - core) / 90, 0, 1), axis=1
    )
    return base[score.argmax()] + [0.012, -0.044], 0.267


def laptop_scene(c):
    """Find the bridge arc, stand post, keyboard edge and separate silver rack."""
    h, s, v, visible = channels(c)
    foreground = _table_foreground(c, visible)
    visible = _exclude_plain_table(c, visible)
    bridge = _headband(c, visible, foreground)
    # A tall post can project outside the workspace on the table plane.
    posts = [
        a
        for threshold in (72, 55, 38)
        for a in components(c, (v < threshold) & visible, 0.17, 85, 3)
        if a.w < 0.057
        and a.l > 0.108
        and a.l > 3.6 * a.w
        and a.xy[0] < -0.08
        and a.xy[1] > -0.135
    ]
    # Clutter, reflections and patterned surfaces can score better than
    # the band under the foreground test. Check curved edges independently.
    score, arc = _laptop_arc(c)
    if (
        bridge is None
        or bridge.xy[1] > -0.045
        or np.linalg.norm(arc.xy - bridge.xy) > 0.045
        and score > 14
    ):
        bridge = arc
    saddle, height = _laptop_saddle(c)
    if posts:
        post = max(posts, key=lambda a: a.l)
        guess, z = _laptop_cap(c, post, h, s, v, visible)
        if np.linalg.norm(guess - saddle) < 0.028 and abs(z - height) < 0.015:
            saddle, height = guess, z
    line = _keyboard_edge(c)
    if line is not None:
        return bridge, saddle, height, *line, _laptop_dock(c)


def _laptop_cap(c, post, h, s, v, visible):
    uv = post.contour[:, 0]
    foot = np.mean(uv[uv[:, 1] >= uv[:, 1].max() - 2], axis=0)
    top = np.mean(uv[uv[:, 1] <= uv[:, 1].min() + 2], axis=0)
    base = c.xy(foot, 0.026)
    # The top of the dark post ends just beneath the wooden saddle.
    height = min(
        np.linspace(0.16, 0.34, 91), key=lambda z: np.linalg.norm(c.xy(top, z) - base)
    )
    height += 0.031
    saddle = base + [0, -0.045]
    # The post ends at the far corner of the wooden cradle. Locate
    # the actual support above it, using the post for a depth prior.
    table_v = float(np.median(v[110:320, 115:525]))
    wood = visible & (h >= 4) & (h < 24) & (s > 45) & (s < 148)
    wood &= v > np.clip(1.17 * table_v, 132, 198)
    for cap in components(c, wood, height, 250, 3):
        x, y, w, length = cv2.boundingRect(cap.contour)
        if not (0.065 < cap.l < 0.19 and 1.25 < w / length < 3):
            continue
        if not (x - 8 < top[0] < x + w + 8 and abs(y + length - top[1]) < 12):
            continue
        center = [x + w / 2, y + length / 2]
        height = min(
            np.linspace(height, height + 0.08, 41),
            key=lambda z: np.linalg.norm(c.xy(center, z) - base + [0, 0.060]),
        )
        saddle = c.xy(center, height)
        break
    else:
        # With tinted lighting the cap merges into the background. Its top
        # sits above the last visible part of the dark support post.
        height += 0.035
    return saddle, height


def _pose_path(agent, side, points):
    q = agent.joints(side)
    base = agent.camera.robot[side]
    plan = []
    for label, p, z, R, grip, minimum in points:
        q = solve_ik(
            base, [*p, agent.camera.z + z], R, q if plan else None, iterations=0
        )
        if q is None:
            return
        plan.append(
            move(
                label,
                side,
                q,
                grip,
                0.083 if minimum == 1 else 0.052,
                4 if minimum >= 6 else 1,
                minimum,
            )
        )
    return plan


def _hang(agent, bridge, saddle, height, *, lip=None, retry=False):
    # Lift near the crown so the two cups balance one another.
    side = "left"
    # The near shoulder curves toward the cups. Approach along its local
    # tangent so the left elbow can reach a bridge on the far right.
    # Thin bands can ride high between the cups. On a miss, bring the
    # pads up to the arch and allow more clearance on either side.
    offset = 0.014
    depth = 0.024 if retry else 0.006
    opening = 0.72 if retry else 0.49
    p = bridge.xy - offset * direction(bridge.jaw)
    p -= offset**2 / (2 * 0.087) * direction(bridge.jaw + pi / 2)
    tangent = np.clip(bridge.jaw + offset / 0.087, 0.0, 0.45)
    # Reserve clearance for the wrist camera, which sits to one side
    # of the pinch. At the left corner it must face away from the lid.
    near_lip = lip is not None and -0.16 < p[0] - lip[0] < 0.135 and p[1] > lip[1] - 0.098
    left_corner = near_lip and p[0] < lip[0] - 0.065
    if near_lip:
        depth = max(depth, 0.016)
    for tilt in (0, 0.24, 0.46, 0.64, 0.76, 0.84, 0.94, 1.06):
        # On a straight reach the band hangs back on the lower pad.
        # Carry it over the far side before withdrawing the fingers.
        target = saddle + [-offset, 0.035 if tilt == 0 else 0.014]
        release = height + 0.044
        # Rotate the grasp with the bridge, keeping its long axis level
        # as the cups swing from the tabletop to below the support.
        vertical = R_side(pi / 2 - tilt + (0.20 if tilt == 0 else 0), 0, pi / 2)

        # Pitch around the band as the pads come off the desk. Keeping the
        # jaws horizontal until full extension pulls the crown out of them.
        def swing(angle, tilt=tilt):
            return rot(2, tangent) @ rot(0, angle) @ R_downward(pi / 2, tilt, 0)

        # Pitch the palm toward the robot so the camera and wrist
        # joint pass in front of the laptop during the descent.
        pick = swing(0.24 if near_lip else 0)
        path = _pose_path(
            agent,
            side,
            [
                ("above bridge", p, 0.103, pick, opening, 1),
                ("straddle bridge", p, depth, pick, opening, 6),
                ("grip bridge", p, depth, pick, 0, 7),
                ("lift phones", p, 0.087, swing(0.42), 0, 14),
                ("clear riser", p - [0.035, 0.044], 0.174, swing(0.95), 0, 17),
                (
                    "turn phones",
                    (p + target) / 2 + [0, -0.19],
                    0.254,
                    vertical,
                    0,
                    9,
                ),
                ("above cradle", target - [0, 0.105], height + 0.060, vertical, 0, 9),
                ("align bridge", target, height + 0.060, vertical, 0, 6),
                ("hang phones", target, release, vertical, 0, 7),
                ("free bridge", target, release, vertical, 0.48, 6),
                (
                    "clear cradle",
                    target - (0.135 * vertical[:2, 0] if tilt < 0.8 else [0, 0.119]),
                    release - 0.003,
                    vertical,
                    0.48,
                    6,
                ),
            ],
        )
        if path:
            if left_corner or (tilt < 0.25 and tangent > 0.25):
                # Roll the wrist mount away from the keyboard while
                # preserving the two finger-pad positions.
                rolls = [unwrap(st.goals[side][0][5] + pi, 0) for st in path]
                if max(abs(np.diff(rolls))) < pi / 2 and max(map(abs, rolls)) < 3.14:
                    for st, roll in zip(path, rolls):
                        st.goals[side][0][5] = roll
            yield from agent.switch(side)
            via = down(
                agent.camera,
                side,
                np.array([-0.12, -0.22]),
                0.18,
                pi / 2 + tangent,
                path[0].goals[side][0],
            )
            if via is not None and not retry:
                yield move("clear keyboard", side, via, opening)
            yield from path[:4]
            yield None
            gap = agent.aperture(side)
            if not 0.029 < gap < 0.60:
                yield move("miss", side, agent.joints(side), 1.0)
                break
            for step in path[4:]:
                yield replace(
                    step, speed=0.125 if step.label == "clear cradle" else 0.043
                )
                if step.label in ("align bridge", "free bridge", "clear cradle"):
                    yield None
            return True
    if not retry:
        return (yield from _hang(agent, bridge, saddle, height, lip=lip, retry=True))


def _dock_refine(c, rack):
    """Locate the long edges of the metal foot, below the two tapered rails."""
    w = c.wrists["right"]
    lines = cv2.createLineSegmentDetector().detect(
        cv2.cvtColor(w.rgb, cv2.COLOR_RGB2GRAY)
    )[0]
    if lines is None:
        return rack
    rails = []
    ref = unwrap(rack.jaw, 0, pi)
    for line in np.asarray(lines).reshape(-1, 4):
        p, q = w.xy(line.reshape(2, 2) + 0.5, 0.004)
        dx, dy = q - p
        length = np.hypot(dx, dy)
        theta = unwrap(atan2(-dx, dy), ref, pi)
        mid = (p + q) / 2 - rack.xy
        if length > 0.026 and abs(theta - ref) < 0.32 and np.linalg.norm(mid) < 0.11:
            rails.append((mid, length, theta))
    pairs = []
    for (p, length_p, theta), (q, length_q, phi) in combinations(rails, 2):
        yaw = (theta + phi) / 2
        axis = direction(yaw)
        width = abs((p - q) @ axis)
        off = ((p + q) / 2) @ axis
        # Reject distant short pairs on patterned desks. A large
        # correction needs both sides of the foot in view.
        if (
            abs(width - 0.053) < 0.003
            and abs(theta - phi) < 0.04
            and (abs(off) < 0.006 or (min(length_p, length_q) > 0.095 and abs(off) < 0.02))
        ):
            cost = (
                abs(width - 0.053)
                + 0.04 * abs(theta - phi)
                - 0.018 * (length_p + length_q)
            )
            pairs.append((cost, replace(rack, xy=rack.xy + off * axis, jaw=yaw)))
    return min(pairs, key=lambda t: t[0])[1] if pairs else rack


def _closed_lip(c, lip, front):
    """Relocalize the leading edge after folding, allowing for sliding on the riser."""
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return lip, front
    choices = []
    for line in np.asarray(lines).reshape(-1, 4):
        u, v = sorted(line.reshape(2, 2), key=lambda p: p[0])
        if v[0] - u[0] < 60:
            continue
        p, q = c.xy(np.array([u, v]) + 0.5, 0.089)
        length = np.linalg.norm(q - p)
        center = (p + q) / 2
        normal = (q - p)[::-1] * [1, -1] / length
        if (
            0.135 < length < 0.19
            and np.linalg.norm(center - lip) < 0.055
            and normal @ front > 0.90
        ):
            cost = abs(length - 0.175) + 0.15 * np.linalg.norm(center - lip)
            choices.append((cost, center, normal))
        # Patterned desks can break the front edge into short segments.
        # The hinge still contrasts against the black riser behind it.
        projected = center + 0.126 * normal
        if (
            0.15 < length < 0.185
            and -0.125 < projected[1] < -0.075
            and np.linalg.norm(projected - lip) < 0.064
            and normal @ front > 0.95
        ):
            cost = 0.06 + abs(length - 0.175) + 0.15 * np.linalg.norm(projected - lip)
            choices.append((cost, projected, normal))
    return min(choices, key=lambda t: t[0])[1:] if choices else (lip, front)


def _close_laptop(agent, lip, front):
    # Approach from above the full height of the open display. Keep
    # the fingertips behind its upper edge until the pull toward us.
    side = "right"
    hinge = lip - 0.124 * front
    yaw = atan2(front[1], front[0]) + pi / 2
    points = [
        ("above hinge", hinge + front * 0.058, 0.246, yaw, 1),
        ("above hinge", hinge - front * 0.086, 0.226, yaw, 10),
    ]
    for t in np.linspace(1.98, 0, 17):
        p = hinge + front * (0.109 * np.cos(t) - 0.027 * np.sin(t))
        z = 0.084 + 0.111 * np.sin(t) + 0.014 * np.cos(t) + 0.017 * max(t - 1.45, 0)
        points.append(("fold lid", p, z, yaw, 4))
    points += [("seat lid", p, 0.096, yaw, 5), ("clear lid", p, 0.193, yaw, 7)]
    path = _waypoints(agent, side, points)
    if path:
        yield from agent.switch(side)
        for step in path:
            yield replace(step, stay=0 if step.label == "fold lid" else 2)
        return True


def _expose_lip(agent, lip, front):
    """Draw the hinge toward us with both fingers spread behind the lid."""
    side = "right"
    yaw = atan2(front[0], -front[1])
    # A pinch needs the entire finger pad clear of the riser. Keep the
    # center of mass on the shelf, even after the slide.
    near = lip - front * ((0.042 - lip[1]) / -front[1])
    far = near - 0.055 * front
    for tilt in (0.55, 0.65, 0.75, 0.85, 0.95):
        R = R_downward(yaw + pi, tilt, yaw + pi / 2)
        z = 0.094
        points = [
            ("over hinge", far, 0.153, R, 0.81, 8),
            ("behind hinge", far, z, R, 0.81, 7),
            ("expose edge", near, z, R, 0.81, 15),
            ("leave hinge", near, 0.156, R, 0.81, 7),
        ]
        path = _pose_path(agent, side, points)
        if path:
            for step in path:
                yield replace(step, speed=0.085, stay=1)
            return


def _laptop_in_hand(c):
    # A held laptop crosses the wrist image between the two finger pads.
    # The aperture alone can equal the requested gap even under load.
    rgb = c.wrists["left"].rgb
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb[: int(0.46 * h)], cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return False
    return any(
        abs(p[1] - q[1]) > 0.19 * h
        and abs(p[0] - q[0]) < 0.07 * w
        and max(abs(p[0] - 0.5 * w), abs(q[0] - 0.5 * w)) < 0.10 * w
        for p, q in lines.reshape(-1, 2, 2)
    )


def _rack_laptop(agent, lip, front, length, rack):
    # The front lip must enter first. Present the closed hinge to the
    # right hand by turning in the table plane before pitching upright.
    left, right = "left", "right"
    yaw = atan2(-front[1], -front[0])
    rack_yaw = unwrap(rack.jaw, 0, pi)
    bite = min(0.022, max(0.006, -lip[1] - 0.068))
    p = lip - front * bite
    approach = p + front * (bite + 0.022)
    meet = np.array([-0.052, -0.175])
    z = 0.188
    pick = R_side(yaw, 0, -pi / 2)
    give = R_side(0, 0, -pi / 2)
    take = R_side(pi, 0, pi / 2)
    hold = 0.065
    receive = meet + [length - bite - 0.024, 0]
    left_points = [
        ("above edge", approach, 0.19, pick, 0.4, 1),
        ("approach edge", approach, 0.083, pick, 0.4, 10),
        ("straddle laptop", p, 0.083, pick, 0.4, 7),
        ("grip laptop", p, 0.083, pick, hold, 7),
        ("lift laptop", p + front * 0.04, z, pick, hold, 14),
    ]
    for t in np.linspace(0.2, 1, 5):
        center = (1 - t) * (p + front * 0.04) + t * meet
        left_points.append(
            ("present hinge", center, z, R_side(yaw * (1 - t), 0, -pi / 2), hold, 4)
        )
    left_points += [
        ("pass laptop", meet, z, give, 0.66, 6),
        ("clear lip", meet - [0.05, 0], z, give, 0.66, 7),
    ]
    right_points = [
        (
            "prepare catch",
            np.array([0.181, -0.17]),
            0.262,
            R_side(2.72, 0.52, pi / 2),
            0.9,
            1,
        ),
        ("beside hinge", receive + [0.066, 0], z - 0.003, take, 0.91, 9),
        ("straddle hinge", receive, z - 0.003, take, 0.91, 10),
        ("grip hinge", receive, z - 0.003, take, hold, 8),
    ]
    target = rack.xy - 0.006 * direction(rack_yaw + pi / 2)
    for t in np.linspace(1 / 12, 1, 12):
        center = (1 - t) * receive + t * target
        R = R_side(pi + rack_yaw * t * t, pi / 2 * t, pi / 2)
        right_points.append(
            ("rotate upright", center, z + 0.026 * np.sin(pi * t), R, hold, 3)
        )
    end = R_side(pi + rack_yaw, pi / 2, pi / 2)
    bottom = length - 0.024 + 0.006
    right_points += [
        ("enter rack", target, bottom + 0.045, end, hold, 8),
        ("seat laptop", target, bottom, end, hold, 14),
        ("free laptop", target, bottom, end, 0.64, 6),
        ("clear rack", target, 0.184, end, 0.64, 6),
    ]
    give_path = _pose_path(agent, left, left_points)
    take_path = _pose_path(agent, right, right_points)
    if not give_path or not take_path:
        return
    via = solve_ik(
        agent.camera.robot[left],
        [-0.10, -0.20, agent.camera.z + 0.19],
        R_side(1.4, 0, -pi / 2),
        iterations=0,
    )
    if via is not None:
        yield move("clear stand", left, via, 0.4, 0.117)
    # Keep the observation barriers as settling intervals. A yield of
    # None holds the last command to the end of the controller chunk.
    for step in give_path[:5]:
        yield replace(step, speed=0.10, stay=2)
    yield None
    if agent.frames <= 512 and not _laptop_in_hand(agent.camera):
        # A low obstruction can raise the wrist above the intended pinch.
        # Keep the pads under the lip while pitching the palm clear.
        high = R_side(yaw, 0.32, -pi / 2)
        second = _pose_path(
            agent,
            left,
            [
                ("above edge", approach, 0.163, high, 0.48, 5),
                ("approach edge", approach, 0.083, high, 0.59, 7),
                ("straddle laptop", p, 0.083, high, 0.59, 7),
                ("grip laptop", p, 0.083, R_side(yaw, 0.22, -pi / 2), hold, 6),
                ("lift laptop", p + front * 0.04, z, pick, hold, 14),
            ],
        )
        if second:
            for step in second:
                yield replace(step, speed=0.095, stay=1)
            yield None
    for step in give_path[5:-3]:
        yield replace(step, speed=0.085, stay=0)
    # Start the second arm on the last part of the turn. It must
    # grip the hinge before the first arm releases the lip.
    yield replace(
        give_path[-3],
        goals={**give_path[-3].goals, **take_path[0].goals},
        speed=0.11,
        stay=0,
    )
    for step in take_path[1:4]:
        yield replace(step, speed=0.112, stay=1)
    yield None
    for step in give_path[-2:]:
        yield replace(step, speed=0.09, stay=1)
    for step in take_path[4:]:
        yield replace(
            step, speed=0.092, stay=0 if step.label == "rotate upright" else 3
        )
        if step.label in ("enter rack", "seat laptop", "clear rack"):
            yield None


def store_laptop_and_headphones(agent, c):
    scene = laptop_scene(c)
    if scene is None:
        return
    bridge, saddle, height, lip, front, length, rack = scene
    # A missed band can still leave the computer unobstructed.
    yield from _hang(agent, bridge, saddle, height, lip=lip)
    update = _keyboard_edge(agent.camera)
    if update is not None:
        lip, front, length = update
    if not (yield from _close_laptop(agent, lip, front)):
        return
    yield from _expose_lip(agent, lip, front)
    # Survey the slot before the computer obscures the wrist camera.
    q = down(
        agent.camera,
        "right",
        rack.xy + [0, 0.004],
        0.162,
        unwrap(rack.jaw, 0, pi),
        agent.joints("right"),
    )
    if q is not None:
        yield from agent.switch("right")
        yield move("inspect dock", "right", q, 0.66, stay=2)
        yield None
        rack = _dock_refine(agent.camera, rack)
    lip, front = _closed_lip(agent.camera, lip, front)
    yield from _rack_laptop(agent, lip, front, length, rack)


def _parallel_row(items, count, spacing):
    """Find equally spaced, parallel top faces, rejecting duplicate contours."""
    best = None
    for anchor in items:
        axis = direction(anchor.jaw)
        along = direction(anchor.jaw + pi / 2)
        row = [
            a
            for a in items
            if abs((a.xy - anchor.xy) @ along) < 0.024
            and abs(a.l - anchor.l) < 0.035
            and abs(unwrap(a.jaw, anchor.jaw, pi) - anchor.jaw) < 0.25
        ]
        row.sort(key=lambda a: a.xy @ axis)
        for seq in combinations(row[:12], count):
            gaps = np.diff([a.xy @ axis for a in seq])
            if gaps.min() < 0.025 or gaps.max() > 0.093 or np.ptp(gaps) > 0.019:
                continue
            cost = (
                np.ptp(gaps)
                + abs(gaps.mean() - spacing) * 0.35
                + np.std([a.l for a in seq])
                + np.std([a.xy @ along for a in seq])
                + abs(anchor.l - 0.11) * 0.14
            )
            if best is None or cost < best[0]:
                best = cost, seq
    if best:
        return best[1]


def _bread_mask(h, s, v):
    return (h >= 8) & (h < 34) & (s > 34) & (s < 221) & (v > 168)


def _rack_slices(c, rack):
    # The white rack and the four crusts often form one component. Fit the
    # common back edge to the four tips, clear of the flared rack feet.
    pts = c.xy(rack.contour[:, 0], 0.114)
    best = None
    for yaw in np.arange(-0.62, 0.63, 0.02):
        axis, along = direction(yaw), direction(yaw + pi / 2)
        back = (pts @ along).max()
        edge = pts[pts @ along > back - 0.015] @ axis
        lo, hi = np.percentile(edge, [2, 98])
        if not 0.078 < hi - lo < 0.133:
            continue
        pitch = (hi - lo - 0.014) / 3
        centers = lo + 0.007 + np.arange(4) * pitch
        errors = np.min(abs(edge[:, None] - centers), axis=0)
        cost = errors.sum() + abs(pitch - 0.031) - 0.00022 * len(edge)
        if best is None or cost < best[0]:
            best = (
                cost,
                tuple(
                    replace(
                        rack,
                        xy=x * axis + (back - 0.059) * along,
                        w=0.016,
                        l=0.118,
                        h=0.114,
                        jaw=yaw,
                    )
                    for x in centers
                ),
            )
    if best:
        return best[1]


def _toaster(c, s, v, visible):
    # Light plastic has two isolated apertures. On brushed metal a bright
    # recessed divider joins the two at the back in the shadow mask.
    neutral = (s < 73) & visible
    openings = list(components(c, neutral & (v < 153), 0.140, 130, 2))
    pairs = []
    for b in openings:
        if b.xy[0] < 0.03 or not 0.10 < b.l < 0.221 or abs(unwrap(b.jaw, 0, pi)) > 0.7:
            continue
        if 0.082 < b.w < 0.132:
            yaw = unwrap(b.jaw, 0, pi)
            pitch = 0.56 * b.w
            slots = []
            for sign in (-1, 1):
                xy = b.xy + sign * 0.5 * pitch * direction(yaw)
                corners = [
                    [
                        *(xy + i * direction(yaw) + j * direction(yaw + pi / 2)),
                        c.z + 0.14,
                    ]
                    for i in (-0.021, 0.021)
                    for j in (-0.5 * b.l, 0.5 * b.l)
                ]
                contour = cv2.convexHull(np.int32(c.project(corners)))
                slots.append(
                    replace(b, xy=xy, jaw=yaw, w=0.042, h=0.14, contour=contour)
                )
            pairs.append(slots)
    pair = _parallel_row(
        [
            b
            for b in openings
            if b.xy[0] > 0.03
            and 0.013 < b.w < 0.055
            and 0.096 < b.l < 0.21
            and abs(unwrap(b.jaw, 0, pi)) < 0.7
        ],
        2,
        0.06,
    )
    if pair:
        pairs.append([replace(b, h=0.14, jaw=unwrap(b.jaw, 0, pi)) for b in pair])
    for slots in pairs:
        center = np.mean([b.xy for b in slots], axis=0)
        yaw = np.mean([b.jaw for b in slots])
        axis, along = direction(yaw), direction(yaw + pi / 2)
        # Check there is a metal or plastic rim on *both* sides.
        rim = np.array(
            [
                center + i * axis + j * along
                for i in (-0.069, 0.069)
                for j in np.linspace(-0.065, 0.065, 15)
            ]
        )
        x, y = (
            np.rint(c.project(np.c_[rim, np.full(len(rim), c.z + 0.14)])).astype(int).T
        )
        if np.any((x < 0) | (x >= v.shape[1]) | (y < 0) | (y >= v.shape[0])):
            continue
        if min(((s[y, x] < 76) & (v[y, x] > 135)).reshape(2, -1).sum(1)) < 8:
            continue
        # Locate the slider below the front rim. Its projecting silver
        # handle can be hidden by a home gripper, so retain the centerline.
        tip = center - along * 0.141
        tabs = []
        for b in components(c, neutral & (v < 125), 0.079, 5, 1):
            d = np.linalg.norm(b.xy - tip)
            if d < 0.031 and b.l < 0.046:
                tabs.append((d, b))
        if tabs:
            seam = min(tabs, key=lambda t: t[0])[1]
            tip += axis * np.clip((seam.xy - tip) @ axis, -0.009, 0.009)
        return slots, replace(slots[0], xy=tip, jaw=yaw, h=0.079, w=0.031, l=0.029)


def toast_scene(c):
    h, s, v, visible = channels(c)
    visible = _exclude_plain_table(c, visible)
    toaster = _toaster(c, s, v, visible)
    if toaster:
        slots, tab = toaster
        racks = [
            b
            for b in components(
                c, visible & (h > 8) & (h < 38) & (v > 191) & (s > 25), 0.114, 525, 2
            )
            if b.xy[0] < 0 and 0.082 < b.w < 0.23 and 0.12 < b.l < 0.27
        ]
        for rack in sorted(racks, key=lambda b: abs(b.w - 0.16)):
            slices = _rack_slices(c, rack)
            if slices:
                return slices, slots, tab
    return _separate_slices(c)


def _separate_slices(c):
    h, s, v, visible = channels(c)
    slots = _parallel_row(
        [
            a
            for a in components(c, visible & (v < 83), 0.118, 32)
            if 0.009 < a.w < 0.052 and 0.067 < a.l < 0.205 and a.l > a.w * 2.25
        ],
        2,
        0.052,
    )
    if not slots:
        return
    center = np.mean([a.xy for a in slots], axis=0)
    # A light crumb and a darker crust can be separate strips in the head view.
    bread = _bread_mask(h, s, v)
    slices = None
    for mask in (bread, bread & (v > 199), bread & (s > 111)):
        slices = _parallel_row(
            [
                a
                for a in components(c, visible & mask, 0.105, 28)
                if 0.007 < a.w < 0.049
                and 0.052 < a.l < 0.165
                and a.l > 1.9 * a.w
                and np.linalg.norm(a.xy - center) > 0.11
            ],
            4,
            0.043,
        )
        if slices:
            break
    if not slices:
        return
    # Search beyond each end of the two slots for the projecting lever tab.
    normal = direction(slots[0].jaw)
    along = direction(slots[0].jaw + pi / 2)
    tips = [center + sign * (0.5 * slots[0].l + 0.037) * along for sign in (-1, 1)]
    tabs = []
    for mask in ((v < 92), (s > 143) & (v > 170), (s < 61) & (v > 180)):
        for a in components(c, visible & mask, 0.083, 12):
            if (
                0.006 < a.w < 0.054
                and a.l < 0.078
                and abs((a.xy - center) @ normal) < 0.05
            ):
                distance = min(np.linalg.norm(a.xy - tip) for tip in tips)
                if distance < 0.048:
                    tabs.append((distance, a))
    if tabs:
        return slices, slots, min(tabs, key=lambda pair: pair[0])[1]


def _slice_path(agent, source, slot):
    """Use identical tilt in the two object frames so bread remains upright."""
    c = agent.camera
    p, target = source.xy, slot.xy
    gap = float(np.clip((source.w + 0.015) / 0.088, 0.32, 0.51))
    turn = unwrap(slot.jaw, source.jaw, pi) - source.jaw
    for side in arms(c, p, target):
        vec = (p + target) / 2 - c.robot[side][0][:2]
        bearing = atan2(vec[1], vec[0])
        for tilt in np.arange(0, 1.01, 0.1):
            for flip in (0, pi):
                start = R_downward(source.jaw + flip, tilt, bearing - turn / 2)
                end = R_downward(source.jaw + flip + turn, tilt, bearing + turn / 2)
                path = _pose_path(
                    agent,
                    side,
                    [
                        ("over bread", p, 0.164, start, gap, 1),
                        ("straddle slice", p, 0.084, start, gap, 7),
                        ("grip slice", p, 0.084, start, 0.045, 6),
                        ("lift slice", p, 0.222, start, 0.045, 9),
                        ("align slice", target, 0.222, end, 0.045, 8),
                        ("enter slot", target, 0.177, end, 0.045, 7),
                        ("insert slice", target, 0.126, end, 0.045, 8),
                        ("free slice", target, 0.126, end, gap, 6),
                        ("clear slot", target, 0.216, end, gap, 7),
                    ],
                )
                if path:
                    return side, path


def _slot_refine(c, slot):
    """Use only elongated, visible shadows in a metric wrist patch."""
    patch, valid = c.wrist_metric_patch("right", slot.xy, 0.14, 0.108, 1000, True)
    _, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    dark = (s < 86) & (v < 143) & (v > 8) & (valid > 0)
    options = []
    for contour in cv2.findContours(
        np.uint8(dark), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        center, (w, l), theta = cv2.minAreaRect(contour)
        if not (15 < min(w, l) < 54 and max(w, l) > 75):
            continue
        yaw = unwrap(-np.deg2rad(theta) - (pi / 2 if w > l else 0), slot.jaw, pi)
        delta = (np.array(center) - 108) * [0.001, -0.001]
        if abs(yaw - slot.jaw) > 0.20 or np.linalg.norm(delta) > 0.026:
            continue
        normal = direction(yaw)
        options.append(
            (
                abs(delta @ normal),
                replace(slot, jaw=yaw, xy=slot.xy + normal * (delta @ normal)),
            )
        )
    return min(options, key=lambda t: t[0])[1] if options else slot


def _relay_path(agent, source, slot):
    # A single wrist cannot reach both ends of the table with the same
    # tilt. Exchange the upright slice crosswise, pinching opposite ends.
    for side, sign, face in (("left", -1, source), ("right", 1, slot)):
        axis = direction(face.jaw + pi / 2)
        p = face.xy - 0.035 * axis
        exchange = np.array([sign * 0.035, -0.208])
        outside = exchange + [sign * 0.066, 0]
        for tilt in (0.69, 0.78, 0.88, 0.98):
            upright = R_downward(face.jaw + pi, tilt, face.jaw + pi / 2)
            handoff = R_downward(-sign * pi / 2, tilt, 0 if side == "left" else pi)
            # Split each quarter turn so IK keeps the same roll branch.
            halfway = face.jaw / 2 + (pi / 4 if side == "left" else 3 * pi / 4)
            turn = R_downward(halfway + pi / 2, tilt, halfway)
            midpoint = (p + outside) / 2
            if side == "left":
                points = [
                    ("over bread", p, 0.187, upright, 0.29, 1),
                    ("straddle slice", p, 0.093, upright, 0.29, 9),
                    ("grip slice", p, 0.093, upright, 0.035, 7),
                    ("lift slice", p, 0.221, upright, 0.035, 10),
                    ("turn slice", midpoint, 0.226, turn, 0.035, 8),
                    ("present slice", outside, 0.203, handoff, 0.035, 9),
                    ("hold upright", exchange, 0.173, handoff, 0.035, 7),
                    ("release handoff", exchange, 0.173, handoff, 0.45, 6),
                    ("clear handoff", outside, 0.215, handoff, 0.45, 8),
                ]
            else:
                points = [
                    ("receive slice", outside, 0.215, handoff, 0.47, 1),
                    ("straddle handoff", exchange, 0.173, handoff, 0.47, 8),
                    ("take slice", exchange, 0.173, handoff, 0.035, 7),
                    ("raise slice", outside, 0.246, handoff, 0.035, 9),
                    ("turn to slot", midpoint, 0.264, turn, 0.035, 8),
                    ("align slice", p, 0.269, upright, 0.035, 10),
                    ("enter slot", p, 0.213, upright, 0.035, 7),
                    ("insert slice", p, 0.157, upright, 0.035, 9),
                    ("free slice", p, 0.157, upright, 0.38, 6),
                    ("clear slot", p, 0.239, upright, 0.38, 8),
                ]
            path = _pose_path(agent, side, points)
            if path:
                break
        if not path:
            return
        if side == "left":
            give = path
    return give, path


def _relay_slice(agent, source, slot):
    c = agent.camera
    side = "right"
    q = down(c, side, slot.xy, 0.262, slot.jaw, agent.joints(side))
    if q is not None:
        yield move("inspect slot", side, q, 0.68, stay=2)
        yield None
        slot = _slot_refine(agent.camera, slot)
    paths = _relay_path(agent, source, slot)
    if not paths:
        return
    give, take = paths
    yield from give[:4]
    yield None
    if agent.aperture("left") <= 0.065:
        yield move("miss", "left", agent.joints("left"), 0.36)
        return
    yield from give[4:-2]
    yield from take[:3]
    yield None
    if agent.aperture("right") <= 0.065:
        yield move("miss", "right", agent.joints("right"), 0.48)
        return
    yield from give[-2:]
    yield from take[3:]
    return True


def _lever_refine(c, side, tab):
    """Center on a protruding rectangular tab, excluding the larger body."""
    patch, valid = c.wrist_metric_patch(side, tab.xy, tab.h, 0.065, 1000, True)
    _, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    candidates = []
    for threshold in (115, 165, 208):
        mask = (s < 64) & (v > threshold) & (valid > 0)
        for t in cv2.findContours(
            np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            center, (w, l), _ = cv2.minAreaRect(t)
            delta = (np.array(center) - 65) * [0.001, -0.001]
            d = np.linalg.norm(delta)
            if (
                12 < min(w, l) < 34
                and 22 < max(w, l) < 46
                and cv2.contourArea(t) > 0.68 * w * l
                and d < 0.026
            ):
                candidates.append((d, tab.xy + delta))
    if candidates:
        return min(candidates, key=lambda a: a[0])[1]
    return tab.xy


def make_toast(agent, c):
    scene = toast_scene(c)
    if scene is None:
        return
    slices, slots, tab = scene
    # Pick from opposite ends of the rack and fill the far slot first.
    slots = sorted(slots, key=lambda a: -np.linalg.norm(a.xy - slices[1].xy))
    filled = []
    for source, slot in zip((slices[0], slices[-1]), slots):
        # With a tightly spaced rack an oblique grip clips the next crust.
        # Use level jaws and a relay for the separated stations.
        relay = np.linalg.norm(slot.xy - source.xy) > 0.37 and _relay_path(
            agent, source, slot
        )
        plan = None if relay else _slice_path(agent, source, slot)
        if plan:
            side, path = plan
            yield from agent.switch(side)
            yield from path[:4]
            yield None
            if agent.aperture(side) <= 0.067:
                yield move("miss", side, agent.joints(side), 1.0)
                return
            yield from path[4:]
        elif not (yield from _relay_slice(agent, source, slot)):
            return
        yield clear_view(agent)
        agent.last = None
        yield None
        h, s, v, visible = channels(agent.camera)
        filled.append(slot)
        crust = _bread_mask(h, s, v) & visible
        for loaded in filled:
            inside = np.zeros_like(h)
            cv2.drawContours(inside, [loaded.contour], -1, 1, -1)
            if np.count_nonzero(crust & (inside > 0)) < 0.08 * inside.sum():
                return
    for side in arms(c, tab.xy, tab.xy):
        # The slot centerline predicts the lever even when occluded in
        # the head view. Resolve the protruding tab before descending.
        hover = down(agent.camera, side, tab.xy, 0.184, tab.jaw, agent.joints(side))
        if hover is None:
            continue
        yield from agent.switch(side)
        yield move("inspect lever", side, hover, 0.63, stay=2)
        yield None
        xy = _lever_refine(agent.camera, side, tab)
        plan = _waypoints(
            agent,
            side,
            [
                ("above lever", xy, 0.17, tab.jaw, 1),
                ("touch lever", xy, 0.092, tab.jaw, 6),
                ("slide lever", xy, 0.062, tab.jaw, 7),
                ("press lever", xy, 0.035, tab.jaw, 10),
                ("release lever", xy, 0.17, tab.jaw, 7),
            ],
        )
        if plan:
            plan[-2].stay = 10
            yield from plan
            return
