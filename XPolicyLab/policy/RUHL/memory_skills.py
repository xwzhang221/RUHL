"""Ordered cover/uncover and directed T-pose exchange."""

from dataclasses import replace
from math import pi

import cv2
import numpy as np

from .arm import unwrap
from .motion import _route, down, drop_offset
from .regions import channels, components
from .skills import Job, direction
from .vision import fit_cube_3d


def primaries(h):
    return {
        "red": (h < 5) | (h > 165),
        "green": (h > 40) & (h < 87),
        "blue": (h > 96) & (h < 139),
    }


def yellow_cups(c):
    h, s, v, valid = channels(c)
    return [
        a
        for a in components(
            c, valid & (h > 20) & (h < 39) & (s > 50) & (v > 155), 0.036, 120, 5
        )
        if 0.036 < a.w < 0.10 and 0.05 < a.l < 0.15 and a.solid > 0.70
    ]


def cover(c, mem):
    h, s, v, valid = channels(c)
    cups = yellow_cups(c)
    blocks = {}
    for color, mask in primaries(h).items():
        pool = [
            a
            for a in components(c, valid & mask & (s > 105) & (v > 134), 0.013)
            if 0.013 < a.w < 0.055 and a.l < 0.075 and abs(a.xy[0]) < 0.34
        ]
        if not pool:
            return []
        a = max(pool, key=lambda b: b.solid - abs(b.xy[1] + 0.08) - abs(b.w - 0.03) * 8)
        blocks[color] = fit_cube_3d(c, a.contour, a.xy, a.w)[0]
    if len(cups) < 3:
        return []
    mem["blocks"] = blocks
    mem["cups"] = {}
    jobs = []
    for color, xy in sorted(blocks.items(), key=lambda pair: pair[1][0]):
        cup = min(cups, key=lambda a: np.linalg.norm(a.xy - xy))
        cups.remove(cup)
        cup = replace(cup, h=0.073, jaw=0.0)
        mem["cups"][color] = cup
        jobs.append(Job(cup, xy.copy(), mode="cover", clearance=0.141))
    for color in ("red", "green", "blue"):
        cup = mem["cups"][color]
        jobs.append(
            Job(
                replace(cup, xy=blocks[color].copy()),
                cup.xy.copy(),
                mode="uncover",
                clearance=0.141,
            )
        )
    return jobs


def t_pose(points):
    """Search all stem directions. A T occupies the full broad end and a narrow shaft."""
    angles = np.deg2rad(np.arange(0, 360, 1))
    axes = np.stack([np.cos(angles), np.sin(angles)])
    p = points[:: max(1, len(points) // 600)]
    x = p @ axes
    y = p @ np.stack([-axes[1], axes[0]])
    lo, hi = x.min(0), x.max(0)
    bottom, top = y.min(0), y.max(0)
    length, width = np.maximum(hi - lo, 0.001), np.maximum(top - bottom, 0.001)
    u = (x - lo) / length
    v = abs((y - (top + bottom) / 2) / width)
    # Compare point coverage with the predicted occupied area. Rotation by
    # pi puts the wide pixels at the wrong end and is strongly penalized.
    inside = (u > 0.74) | (v < 0.175)
    cost = (
        1
        - inside.mean(0)
        + 0.18 * length * width / (length * width).min()
        + 0.09 * abs(width / length - 0.78)
    )
    i = cost.argmin()
    f = axes[:, i]
    center = (
        f * (lo[i] + hi[i]) / 2 + np.array([-f[1], f[0]]) * (top[i] + bottom[i]) / 2
    )
    return center, angles[i], length[i]


def _fit_swap_t(mask, project):
    """Fit the 80 x 60 mm face, with a 20 mm shaft and 20 mm bar.

    Return the midpoint of the full length, not the area centroid (10 mm
    toward the bar). The bar midpoint is 30 mm along the directed axis.
    """
    from scipy.optimize import least_squares

    y, x = np.nonzero(mask)
    points = project(np.column_stack((x, y)))
    center, yaw, length = t_pose(points)
    if not 0.054 < length < 0.108:
        return None

    # Pixel boundaries lie halfway between consecutive foreground/background
    # samples. Using only interior contour pixels shrinks the short edges.
    y, x = np.nonzero(mask[:, :-1] != mask[:, 1:])
    j, i = np.nonzero(mask[:-1] != mask[1:])
    edges = project(np.vstack((np.c_[x + 0.5, y], np.c_[i, j + 0.5])))

    def residual(pose):
        u = (edges - pose[:2]) @ direction(pose[2])
        v = (edges - pose[:2]) @ direction(pose[2] + pi / 2)
        # Union of two overlapping rectangles, including both inner elbows.
        stem = np.maximum(abs(u) - 0.040, abs(v) - 0.010)
        bar = np.maximum(abs(u - 0.030) - 0.010, abs(v) - 0.030)
        return np.minimum(stem, bar)

    fit = least_squares(
        residual, [*center, yaw], loss="soft_l1", f_scale=0.002, max_nfev=15
    )
    center, yaw = fit.x[:2], fit.x[2]
    u = (points - center) @ direction(yaw)
    v = (points - center) @ direction(yaw + pi / 2)
    if (
        np.median(abs(fit.fun)) > 0.005
        or np.mean(u < -0.024) < 0.06
        or min(np.mean((u > 0.016) & (sign * v > 0.015)) for sign in (-1, 1)) < 0.04
    ):
        return None
    return center, yaw


def _stem(a, center, yaw, length):
    # A 24 mm pad needs room for the inner corner even with a few mm
    # of longitudinal error. Keep the pinch close to the balance point.
    offset = min(-0.002, 0.24 * length - 0.018)
    return replace(
        a,
        xy=center,
        h=0.017,
        jaw=yaw + pi / 2,
        grasp_offset=offset * direction(yaw),
    ), yaw


def wrist_t(c, side, color, estimate):
    """Fit the directed top face in a 1 mm grid. Reject partial bars and reflections."""
    a, prior = estimate
    rgb, valid = c.wrist_metric_patch(side, a.xy, a.h, 0.073, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (valid != 0) & primaries(h)[color] & (s > 90) & (v > 135)
    if mask.sum() < 900:
        return None
    # The vertical side wall projects beyond the outline on the top plane.
    mask &= v >= 0.79 * np.percentile(v[mask], 90)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    if n < 2:
        return None
    label = 1 + stats[1:, -1].argmax()
    if stats[label, -1] < 900:
        return None
    pose = _fit_swap_t(
        labels == label, lambda p: (p - np.array(h.shape[::-1]) // 2) * [0.001, -0.001]
    )
    if pose is None:
        return None
    delta, yaw = pose
    yaw = unwrap(yaw, prior)
    if np.linalg.norm(delta) > 0.032 or abs(yaw - prior) > 0.60:
        return None
    return _stem(replace(a, l=0.080, w=0.060), a.xy + delta, yaw, 0.080)


def detect_ts(c):
    """Head-only observation. Wrist refinement needs a known hover pose."""
    # Conservative link envelopes can erase the entire staged face. The
    # gripper itself is achromatic, so use the visible saturated pixels.
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    found = {}
    for color, mask in primaries(h).items():
        if color == "green":
            continue
        candidates = [
            a
            for a in components(c, mask & (s > 93) & (v > 118), 0.009, 95)
            if 0.028 < a.w < 0.094 and 0.04 < a.l < 0.124
        ]
        if not candidates:
            continue
        for a in sorted(candidates, key=lambda b: -cv2.contourArea(b.contour)):
            x, y, w, height = cv2.boundingRect(a.contour)
            origin = np.int32([x - 1, y - 1])
            roi = np.zeros((height + 2, w + 2), np.uint8)
            cv2.drawContours(roi, [a.contour - origin], -1, 1, -1)
            j, i = np.nonzero(roi)
            bright = v[j + y - 1, i + x - 1]
            roi[j, i] = bright >= 0.82 * np.percentile(bright, 90)
            pose = _fit_swap_t(roi, lambda p, origin=origin: c.xy(p + origin, 0.017))
            if pose is not None:
                found[color] = _stem(replace(a, l=0.080, w=0.060), *pose, 0.080)
                break
    return found


def _t_boxes(pose):
    """Oriented rectangles (center, axes, half extents) of stem and bar."""
    a, yaw = pose
    axes = np.stack([direction(yaw), direction(yaw + pi / 2)])
    length = np.clip(a.l, 0.07, 0.088)
    width = np.clip(a.w, 0.052, 0.068)
    stem = a.xy - 0.125 * length * axes[0]
    bar = a.xy + 0.375 * length * axes[0]
    return (
        (stem, axes, [0.375 * length, 0.125 * length]),
        (bar, axes, [0.125 * length, width / 2]),
    )


def _gap(first, second):
    """Lower bound on separation along the four rectangle normals."""
    a, u, half_a = first
    b, v, half_b = second
    axes = np.vstack((u, v))
    return np.max(
        abs(axes @ (a - b)) - abs(axes @ u.T) @ half_a - abs(axes @ v.T) @ half_b
    )


def _approach(pose, neighbor, opening, target=None):
    # Bound the entire closing sweep of both 10 x 24 mm finger tips.
    a, yaw = pose
    axes = np.stack([direction(yaw), direction(yaw + pi / 2)])
    obstacles = _t_boxes(neighbor)
    choices = []
    for shift in (0, 0.005, 0.010, 0.015):
        offset = a.grasp_offset - shift * axes[0]
        half = [0.012, opening * 0.044 + 0.010]
        sweep = (a.xy + offset, axes, half)
        gap = min(_gap(sweep, box) for box in obstacles)
        if target is not None:
            xy, angle = target
            landing = np.stack([direction(angle), direction(angle + pi / 2)])
            release = (xy + (offset @ axes[0]) * landing[0], landing, half)
            gap = min(gap, *(_gap(release, box) for box in obstacles))
        # Once there is ample room, prefer the pinch nearer the junction.
        choices.append((min(gap, 0.018) - 0.15 * shift, gap, offset))
    _, gap, offset = max(choices, key=lambda x: x[0])
    return replace(a, jaw=yaw + pi / 2, grasp_offset=offset), gap


def _stage(a, b):
    """Leave 140 mm between footprints even if the staged T spins."""
    diameter = max(0.100, np.hypot(a.l, a.w), np.hypot(b.l, b.w))
    # Stay lateral to the work area, away from the central mounting plate.
    for sign in (-1, 1) if a.xy[0] < 0 else (1, -1):
        for x, y in (
            (0.30, -0.06),
            (0.32, -0.06),
            (0.34, -0.06),
            (0.34, -0.27),
            (0.36, -0.15),
            (0.36, -0.04),
        ):
            p = np.array([sign * x, y])
            # Reserve another 2 mm per fitted center.
            if all(np.linalg.norm(p - t.xy) >= 0.144 + diameter for t in (a, b)):
                return p
    return None


def _t_paths(c, job, side, prev):
    """Preflight both wrist rolls, including the loaded turn and withdrawal."""
    a = job.obj
    src = a.xy + a.grasp_offset
    dst = job.dst + drop_offset(job, a.grasp_offset)
    for jaw in (a.jaw, a.jaw + pi):
        high = down(c, side, src, 0.101, jaw, prev, 2 * pi)
        if high is None:
            continue
        pre = down(c, side, src, 0.037, jaw, high, 2 * pi)
        if pre is None:
            continue
        low = down(c, side, src, 0.007, jaw, pre, 2 * pi)
        if low is None:
            continue
        path = _route(c, side, src, dst, jaw, 0.007, job, low)
        if path:
            yield jaw, (high, pre, low, *path)


def _travel(q, r, speed, minimum=1):
    return max(minimum, int(np.ceil(np.max(abs(q - r)) / speed)))


def _transfer_end(t, prev, path):
    """Count shared transfer steps, including dwell and the lift observation."""
    high, pre, low, lift, carry, approach, land, withdraw = path
    t += _travel(prev, high, 0.095, 4) + 2
    t += _travel(high, pre, 0.068, 4) + _travel(pre, low, 0.041, 4) + 2
    t += 9 + _travel(low, lift, 0.047, 6) + 2
    t += 8 - t % 8
    t += _travel(lift, carry, 0.072) + 2 + _travel(carry, approach, 0.049, 5)
    return (
        t
        + _travel(approach, land, 0.035, 5)
        + 2
        + 8
        + _travel(land, withdraw, 0.061, 6)
    )


def compact_exchange(c, jobs, start=0):
    """Compare complete same-arm routes including the stroke back to rest."""
    if not np.isfinite(start):
        return None, np.inf
    options = []
    for side, base in c.robot.items():
        if any(
            np.linalg.norm(p - base[0][:2]) > 0.545
            for j in jobs
            for p in (j.obj.xy, j.dst)
        ):
            continue
        home = c.state[side + "_arm_joint_state"]
        routes = [(start, home, [])]
        for job in jobs:
            routes = [
                (_transfer_end(t, prev, path), path[-1], jaws + [jaw])
                for t, prev, jaws in routes
                for jaw, path in _t_paths(c, job, side, prev)
            ]
        for t, prev, jaws in routes:
            options.append((t + _travel(prev, home, 0.095) + 2, side, jaws))
    if not options:
        return None, np.inf
    end, side, jaws = min(options)
    for job, jaw in zip(jobs, jaws):
        job.obj = replace(job.obj, jaw=jaw)
        job.side = side
    return side, end


def swap(c, mem, *, narrow=False):
    detected = detect_ts(c)
    if len(detected) != 2:
        return []
    red, blue = detected["red"], detected["blue"]
    gap = min(_gap(a, b) for a in _t_boxes(red) for b in _t_boxes(blue))
    opening = 0.50 if narrow and gap < 0.05 else 0.64
    r, red_space = _approach(red, blue, opening)
    b, blue_space = _approach(blue, red, opening)
    mem["t_poses"] = {
        name: (obj.xy.copy(), yaw) for name, (obj, yaw) in detected.items()
    }
    mem["opening"] = opening
    choices = []
    grips = {"red": r, "blue": b}
    for first, second, space in (
        ("red", "blue", red_space),
        ("blue", "red", blue_space),
    ):
        if gap >= 0.05 and any(np.isfinite(frame) for _, _, frame, _, _ in choices):
            break
        a, alpha = detected[first]
        other, beta = detected[second]
        temp = _stage(a, other)
        if temp is None:
            continue
        turn = unwrap(beta - alpha, 0)
        # The final release has the same obstacle geometry as the other
        # initial pickup. Rotate its chosen pinch back into the staging frame.
        offset = grips[second].grasp_offset @ direction(beta)
        for until in (turn / 2, turn):
            staged = replace(
                a,
                xy=temp.copy(),
                jaw=a.jaw + until,
                grasp_offset=offset * direction(alpha + until),
            )
            jobs = [
                Job(grips[first], temp, mode="swap_t", turn=until, clearance=0.073),
                Job(other, a.xy.copy(), mode="swap_t", turn=-turn, clearance=0.073),
                Job(
                    staged,
                    other.xy.copy(),
                    mode="swap_t",
                    turn=turn - until,
                    clearance=0.073,
                ),
            ]
            side, frame = compact_exchange(c, jobs[:2], 16)
            if side:
                frame += 8 - frame % 8
            # Leave the directed staged pose intact until the clear view.
            _, finish = compact_exchange(c, [replace(jobs[2])], frame)
            # At ~465 mm reach the hover starts tilting. A vertical approach
            # with room for both fingers is preferable to a longer tilted one.
            reach = np.linalg.norm(a.xy - c.robot[side][0][:2]) if side else np.inf
            score = (
                not np.isfinite(finish),
                finish > 396,
                space < 0.012,
                gap < 0.05 and reach > 0.465,
                -min(space, 0.018),
                finish,
            )
            choices.append((score, (first, second), frame, side, jobs))
    if not choices:
        return []
    _, mem["order"], mem["barrier"], mem["exchange_arm"], jobs = min(
        choices, key=lambda item: item[0]
    )
    mem["stage"] = jobs[0].dst.copy()
    return jobs


def _correction(seen, target, *, head=False):
    """One local correction only. Never chase a different or missing object."""
    if seen is None:
        return None
    obj, yaw = seen
    goal, angle = target
    error = np.linalg.norm(obj.xy - goal)
    turn = unwrap(angle - yaw, 0)
    if error >= 0.045 or abs(turn) >= 0.65:
        return None
    tolerance, angle_tolerance = (0.010, np.deg2rad(8)) if head else (0.006, pi / 30)
    if error > tolerance + 1e-9 or abs(turn) > angle_tolerance + 1e-9:
        return Job(obj, goal.copy(), mode="swap_t", turn=turn, clearance=0.055)


def _retarget(job, measured, target):
    obj, yaw = measured
    # Retain the clearance-selected longitudinal offset after observing slip.
    distance = np.linalg.norm(job.obj.grasp_offset)
    jaw = unwrap(yaw + pi / 2, job.obj.jaw, pi)
    job.obj = replace(obj, jaw=jaw, grasp_offset=-distance * direction(yaw))
    job.dst = target[0].copy()
    job.turn = unwrap(target[1] - yaw, 0)


def refresh_sources(c, jobs, mem):
    """Refresh pickup poses and repair a misplaced T without changing the goals."""
    if jobs[0].mode == "uncover":
        cups = yellow_cups(c)
        for job in jobs:
            closest = min(
                cups, key=lambda cup: np.linalg.norm(cup.xy - job.obj.xy), default=None
            )
            if closest is not None and np.linalg.norm(closest.xy - job.obj.xy) < 0.026:
                job.obj.xy = closest.xy.copy()
                cups.remove(closest)
    else:
        seen = detect_ts(c)
        first, second = mem["order"]
        targets = mem["t_poses"]
        if first in seen and np.linalg.norm(seen[first][0].xy - mem["stage"]) < 0.065:
            _retarget(jobs[0], seen[first], targets[second])
        compact_exchange(c, [jobs[0]])
        if mem.get("repaired") or not mem.get("exchange_arm"):
            return
        repair = _correction(seen.get(second), targets[first])
        if repair:
            last = replace(jobs[0])
            _, finish = compact_exchange(c, [repair, last], mem["barrier"])
            if finish <= 396:
                mem["repaired"] = True
                jobs[0] = last
                jobs.insert(0, repair)


def _swap_moves(side, path, opening, correction):
    """Wrist-servo transfer. Keep observation barriers out of loaded turns."""
    from .motion import move

    high, pre, low, lift, carry, approach, land, withdraw = path
    # With a vertical approach, 3 + 5 + 9 + 6 leaves the last step of
    # three 8-command chunks for the lift observation. Keep the pinch dwell.
    pickup = [
        move("descend", side, pre, opening, 0.090, minimum=3),
        move("touch", side, low, opening, 0.045, 1, 4),
        move("pinch", side, low, 0, stay=5),
    ]
    if correction:
        # Align above the measured shaft before descending. A final check
        # may send us back across the table to the earlier placement.
        moves = [
            move("align correction", side, high, opening, 0.120),
            *pickup,
            move("lift", side, pre, 0, 0.05, minimum=4),
            move("correct", side, approach, 0, 0.060, minimum=3),
        ]
    else:
        moves = [
            move("hover", side, high, opening, 0.120, 1),
            None,
            *pickup,
            move("lift", side, lift, 0, 0.060, minimum=6),
            None,
            move("carry", side, carry, 0, 0.091, 1),
            move("approach landing", side, approach, 0, 0.062, minimum=4),
        ]
    return moves + [
        move("land", side, land, 0, 0.040, 2, 5),
        move("release", side, land, opening, stay=3),
        move("withdraw", side, withdraw, opening, 0.082, minimum=6),
        None,
    ]


def _swap_route(
    c, side, start, frame, job, opening, *, hovering=False, correction=False
):
    """Cost the motion actually queued, including chunk padding."""
    options = []
    for _, path in _t_paths(c, job, side, start):
        if hovering and np.max(abs(path[0] - start)) > 0.4:
            continue
        moves = _swap_moves(side, path, opening, correction)
        if hovering and not correction:
            moves = moves[2:]
        prev, t = start, frame
        for step in moves:
            if step is None:
                t += 8 - t % 8
                continue
            q, _ = step.goals[side]
            minimum = 4 if step.label in ("hover", "pinch", "release") else step.minimum
            t += _travel(prev, q, step.speed, minimum) + step.stay
            prev = q
        options.append((t, prev, moves))
    return min(options, key=lambda option: option[0], default=None)


def _fits_swap(agent, side, jobs, opening, repair=False):
    t = agent.frames
    prev = agent.joints(side)
    for i, job in enumerate(jobs):
        route = _swap_route(
            agent.camera, side, prev, t, job, opening, correction=repair and i == 0
        )
        if route is None:
            return False
        t, prev, _ = route
    home = agent.home[side + "_arm_joint_state"]
    return t + _travel(prev, home, 0.098, 6) + 2 <= 388


def _verify_exchange(agent, side, jobs, index, stage):
    """Compare both live colors with frozen goals at the withdrawal barrier."""
    from .motion import clear_view

    mem = agent.mem
    first, second = mem["order"]
    targets = mem["t_poses"]
    opening = mem["opening"]
    head = detect_ts(agent.camera)
    if index == 1:
        # The staged face is now clear of the arm. Reacquire it even if the
        # release wrist image was clipped or the piece settled afterwards.
        staged = head.get(first)
        if staged and np.linalg.norm(staged[0].xy - stage[0]) < 0.065:
            stage = staged[0].xy.copy(), staged[1]
            _retarget(jobs[2], staged, targets[second])

    checks = [(second, first)] if index == 1 else [(first, second), (second, first)]
    for i, (color, destination) in enumerate(checks):
        target = targets[destination]
        obj = jobs[1 if color == second else 2].obj
        at_goal = replace(obj, xy=target[0].copy(), jaw=target[1] + pi / 2)
        wrist = None if i else wrist_t(agent.camera, side, color, (at_goal, target[1]))
        if index == 2 and not i and len(head) < 2 and agent.frames <= 304:
            # The forearm can hide the earlier placement. Clear the view
            # while there is still time to go back for a local correction.
            yield clear_view(agent)
            yield None
            head = detect_ts(agent.camera)
        measured = wrist or head.get(color)
        repair = _correction(measured, target, head=wrist is None)
        if not repair or color in mem.get("corrected", ()):
            continue
        if index == 2:
            other = head.get(destination)
            if other and np.linalg.norm(other[0].xy - targets[color][0]) < 0.045:
                repair.obj, gap = _approach(measured, other, opening, target)
                if gap < 0.003:
                    continue
        if not _fits_swap(
            agent, side, [repair, *jobs[index + 1 :]], opening, repair=True
        ):
            continue
        route = _swap_route(
            agent.camera,
            side,
            agent.joints(side),
            agent.frames,
            repair,
            opening,
            correction=True,
        )
        mem.setdefault("corrected", []).append(color)
        yield from route[2]
        settled = wrist_t(agent.camera, side, color, (at_goal, target[1]))
        if index == 2:
            head = detect_ts(agent.camera).copy()
            if settled:
                head[color] = settled
    return stage


def swap_program(agent, c):
    """Generator for controllers with a live agent and synchronized wrist RGB.

    The static swap(c, mem) job interface has no hover or final-release hook.
    The caller supplies the initial clear view and the final reset.
    """
    mem = agent.mem
    jobs = swap(c, mem, narrow=True)
    if not jobs:
        return
    first, second = mem["order"]
    targets = mem["t_poses"]
    opening = mem["opening"]
    stage = mem["stage"], targets[first][1] + jobs[0].turn
    side = mem["exchange_arm"]
    if not side or not _fits_swap(agent, side, jobs, opening):
        side = next((s for s in c.robot if _fits_swap(agent, s, jobs, opening)), None)
    if not side:
        return
    yield from agent.switch(side)
    for i, color in enumerate((first, second, first)):
        job = jobs[i]
        source = stage if i == 2 else targets[color]
        target = (stage, targets[first], targets[second])[i]
        for attempt in range(2):
            route = _swap_route(
                agent.camera, side, agent.joints(side), agent.frames, job, opening
            )
            if route is None:
                return
            yield from route[2][:2]
            measured = wrist_t(agent.camera, side, color, (job.obj, source[1]))
            if i == 0 and not attempt:
                # Last image with both pieces undisturbed. Later pickup
                # refinements must never rewrite the exchange targets.
                other = wrist_t(
                    agent.camera, side, second, (jobs[1].obj, targets[second][1])
                )
                for name, observation in ((first, measured), (second, other)):
                    if observation:
                        targets[name] = observation[0].xy.copy(), observation[1]
                _retarget(
                    jobs[1], other or (jobs[1].obj, targets[second][1]), targets[first]
                )
                jobs[2].dst = targets[second][0].copy()
            if measured:
                source = measured[0].xy, measured[1]
            _retarget(job, measured or (job.obj, source[1]), target)
            route = _swap_route(
                agent.camera,
                side,
                agent.joints(side),
                agent.frames,
                job,
                opening,
                hovering=True,
            )
            if route is None:
                return
            moves = route[2]
            barrier = moves.index(None) + 1
            yield from moves[:barrier]
            if 0.060 <= agent.aperture(side) < 0.60:
                yield from moves[barrier:]
                break
            if attempt or not _fits_swap(agent, side, jobs[i:], opening):
                return
            # A second attempt gets a fresh image and more corner clearance.
            job.obj = replace(job.obj, grasp_offset=-0.009 * direction(source[1]))
        if i == 0:
            at_goal = replace(job.obj, xy=target[0].copy(), jaw=target[1] + pi / 2)
            seen = wrist_t(agent.camera, side, color, (at_goal, target[1]))
            if seen:
                stage = seen[0].xy.copy(), seen[1]
                _retarget(jobs[2], seen, targets[second])
        else:
            stage = yield from _verify_exchange(agent, side, jobs, i, stage)
