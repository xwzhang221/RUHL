"""Coordinated, finite joint commands and grasp primitives. A None yield is
an observation barrier. No action depending on that image is queued ahead of it.
"""

from dataclasses import dataclass, replace
from math import atan2, pi

import numpy as np

from .arm import HIGH, LOW, R_downward, chain, solve_ik
from .eyes import sides
from .skills import arms, direction
from .stacking import top_center
from .tower import refine_piece
from .vision import wrist_servo_refine


@dataclass
class Step:
    label: str
    goals: dict
    speed: float = 0.095
    stay: int = 0
    minimum: int = 1


def move(label, side, q, g, speed=0.095, stay=0, minimum=1):
    return Step(label, {side: (q, g)}, speed, stay, minimum)


def interpolate(hold, step):
    """One time parameter for both arms. Smoothstep peak is 1.5x mean."""
    target = {}
    n = step.minimum
    for side, (q, g) in step.goals.items():
        key = side + "_arm_joint_state"
        grip = side + "_ee_joint_state"
        target[key] = np.asarray(q, float)
        target[grip] = np.array([np.clip(g, 0, 1)])
        n = max(n, int(np.ceil(np.max(abs(q - hold[key])) / step.speed)))
        if abs(hold[grip][0] - g) > 0.1:
            n = max(4, n)
    start = hold.copy()
    for k in range(1, n + step.stay + 1):
        t = min(k / n, 1.0)
        f = t * t * (3 - 2 * t)
        for key, q in target.items():
            hold[key] = start[key] + (q - start[key]) * f
        yield step.label


def down(c, side, p, z, jaw, prev, period=pi):
    base = c.robot[side]
    dx, dy = p - base[0][:2]
    az = atan2(dy, dx)
    dist = np.hypot(dx, dy)
    # Minimum feasible radial tilt, including a small extension reserve.
    tilts = np.arange(0, 1.01, 0.045)
    reach = np.hypot(
        dist - 0.02 - 0.2417 * np.sin(tilts), z - 0.1005 + 0.2417 * np.cos(tilts)
    )
    valid = np.where(reach < 0.507)[0]
    if not len(valid):
        return None
    for i in valid[:4]:
        angle = tilts[i]
        options = []
        for j in range(round(2 * pi / period)):
            R = R_downward(jaw + period * j, angle, az)
            q = solve_ik(base, [*p, z + c.z], R, iterations=0)
            if q is not None and abs(q[5] - prev[5]) < pi:
                options.append(q)
        if options:
            return min(options, key=lambda q: abs(prev[5] - q[5]))
    return None


def clear_view(agent):
    goals = {}
    for s, sign in zip(sides, (1, -1)):
        q = agent.home[s + "_arm_joint_state"].copy()
        q[0] = np.clip(q[0] + sign * 0.57, LOW[0], HIGH[0])
        goals[s] = (q, 1.0)
    return Step("clear view", goals, 0.095, 2)


def reset(agent, which=sides):
    return Step(
        "home",
        {
            s: (
                agent.home[s + "_arm_joint_state"],
                agent.home[s + "_ee_joint_state"][0],
            )
            for s in which
        },
        0.098,
        2,
    )


def drop_offset(job, offset):
    """Offset points from object center to fingers. World yaw is positive CCW.
    Place fingers at target + R(turn) @ offset, leaving the center at target.
    """
    ct, st = np.cos(job.turn), np.sin(job.turn)
    return np.array([[ct, -st], [st, ct]]) @ offset


def grasp_threshold(mode):
    return {
        "rim": 0.014,
        "digit": 0.012,
        "pack": 0.012,
        "roof": 0.012,
        "board": 0.016,
        "cap": 0.018,
    }.get(mode, 0.035)


def _grasp(job, side, c, retry):
    a = job.obj
    if job.mode == "ring":
        return np.zeros(2), 0.0, 0.005, 0.72
    if job.mode in ("cover", "uncover"):
        return np.zeros(2), 0.0, 0.043, 0.98
    if job.mode == "swap_t":
        return a.grasp_offset, a.jaw, 0.007, 0.64
    if job.mode == "doll":
        return np.zeros(2), a.jaw + retry * pi / 2, max(0.019, a.h * 0.55), 1.0
    if job.mode in ("bin", "relay"):
        return np.zeros(2), a.jaw, min(0.10, a.h * 0.48), 1.0
    if job.mode == "rim":
        # Both fingers straddle one wall. Transfer the same center-to-wall vector.
        near = c.robot[side][0][:2] - (a.xy + job.dst) / 2
        jaw = atan2(near[1], near[0]) + (0.46 if retry else 0.0)
        return 0.44 * a.w * direction(jaw), jaw, max(0.018, a.h * 0.57), 0.68
    jaw = a.jaw
    if job.mode == "digit" and a.grasp_offset is not None:
        # Pinch across the selected stroke, with a perpendicular retry.
        return (
            a.grasp_offset,
            jaw + retry * pi / 2,
            0.0055 if not retry else 0.004,
            0.74,
        )
    if job.mode in ("roof", "board", "pack", "cap"):
        height = max(0.0045, min(0.023, a.h * 0.38))
        return (
            np.zeros(2),
            jaw,
            max(0.0035, height - 0.0015 * retry),
            min(1.0, max(0.52, (a.w + 0.029) / 0.088)),
        )
    if job.mode in ("stack", "pillar") and retry:
        jaw += pi / 2
    grip = max(0.007, min(0.054, a.h * 0.43))
    return np.zeros(2), jaw, grip, 1.0


def _route(c, side, p, q, jaw, grip, job, start):
    """Preflight the loaded route and withdrawal before pinching."""
    if job.mode == "hold":
        lift = down(c, side, p, max(0.165, grip + 0.12), jaw, start)
        return [lift] if lift is not None else None
    landing = grip + job.z + 0.003
    if job.mode == "pack" and job.z > 0:
        landing = 0.13
    if job.mode == "rim" and job.z:
        landing = grip + max(0.012, job.z - job.obj.h * 0.69) + 0.005
    # Preserve the sign of the tool Y axis through a directed rotation.
    directed = job.mode in ("pack", "digit", "swap_t")
    if directed or job.mode == "rim":
        y_axis = chain(start, c.robot[side])[-1][1][:2, 1]
        jaw = atan2(y_axis[1], y_axis[0])
    angle = jaw + job.turn
    for margin in (0.0,) if job.mode in ("pack", "bin") else (0.0, -0.03, -0.055):
        height = max(landing + 0.045, job.clearance + margin, landing + 0.087 + margin)
        if job.mode == "bin":
            height = 0.252
        points = [(p, height, jaw), (q, height, angle)]
        if job.mode != "bin":
            points.extend(
                [(q, landing + 0.024, angle), (q, landing, angle), (q, height, angle)]
            )
        path = []
        prev = start
        for xy, h, az in points:
            joint = down(
                c,
                side,
                xy,
                h,
                az,
                prev,
                2 * pi if directed or job.mode == "rim" else pi,
            )
            if joint is None:
                break
            path.append(joint)
            prev = joint
        if len(path) == len(points):
            if job.mode in ("pack", "bin"):
                minimum_height = 0.24 if job.mode == "bin" else 0.21
                # IK endpoints alone do not constrain the intervening joint arc.
                probe = move("carry", side, path[1], 0, 0.072)
                hold = {
                    side + "_arm_joint_state": path[0],
                    side + "_ee_joint_state": np.zeros(1),
                }
                for _ in interpolate(hold, probe):
                    pos, R = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
                    if pos[2] + 0.145 * R[2, 0] < c.z + minimum_height:
                        return None
            return path
    return None


def transfer(agent, job, relay=True):
    c = agent.camera
    a = job.obj
    rim = job.mode == "rim"
    tower = job.mode in ("pillar", "board", "roof", "cap")
    fast = tower or job.mode in ("relay", "bin")
    servo = rim or job.mode in ("stack", "pillar", "roof", "cap", "doll")
    choices = [job.side] if job.side else arms(c, a.xy, job.dst)
    for side in choices:
        offset, jaw, grip, g = _grasp(job, side, c, False)
        initial = agent.joints(side)
        hover = max(0.101, a.h + 0.062)
        squeeze = 0.11 if job.mode == "doll" else 0.0
        directed = job.mode in ("pack", "digit", "swap_t")
        period = 2 * pi if directed else pi
        for flip in (0.0, pi) if directed else (0.0,):
            high = down(c, side, a.xy + offset, hover, jaw + flip, initial, period)
            if high is None:
                continue
            low = down(c, side, a.xy + offset, grip, jaw + flip, high, period)
            if (
                low is not None
                and _route(
                    c,
                    side,
                    a.xy + offset,
                    job.dst + drop_offset(job, offset),
                    jaw + flip,
                    grip,
                    job,
                    low,
                )
                is not None
            ):
                break
        else:
            continue
        yield from agent.switch(side)
        for attempt in range(2):
            offset, jaw, grip, g = _grasp(job, side, c, attempt)
            jaw += flip
            high = down(c, side, a.xy + offset, hover, jaw, agent.joints(side), period)
            if high is None:
                return
            yield move(
                "hover",
                side,
                high,
                g,
                0.106 if fast else 0.095,
                stay=1 if fast else 2,
            )
            if servo:
                yield None
                if tower:
                    desired = a.jaw + job.turn
                    refine_piece(agent.camera, side, a, job.mode)
                    job.turn = desired - a.jaw
                else:
                    xy, w, yaw = wrist_servo_refine(
                        agent.camera,
                        side,
                        a.xy,
                        a.h,
                        a.w,
                        a.jaw,
                        rim or job.mode == "doll",
                    )
                    if job.mode != "doll" or np.linalg.norm(xy - a.xy) < 0.009:
                        a.xy, a.w, a.jaw = xy, w, yaw
                offset, jaw, grip, g = _grasp(job, side, c, attempt)
            p, q = a.xy + offset, job.dst + drop_offset(job, offset)
            pre = down(c, side, p, grip + 0.03, jaw, high, period)
            low = down(c, side, p, grip, jaw, high if pre is None else pre, period)
            if low is None:
                return
            path = _route(c, side, p, q, jaw, grip, job, low)
            if path is None:
                return
            if pre is not None:
                yield move("descend", side, pre, g, 0.068, minimum=4)
            yield move("touch", side, low, g, 0.041, 1 if fast else 2, 4)
            yield move("pinch", side, low, squeeze, 0.04, 4 if fast else 5)
            yield move(
                "lift",
                side,
                path[0],
                squeeze,
                0.062 if fast else 0.047,
                1 if fast else 2,
                6,
            )
            yield None
            opening = agent.aperture(side)
            if opening > squeeze + grasp_threshold(job.mode):
                break
            yield move("miss", side, path[0], 1.0, stay=2)
            if attempt:
                return
        if job.mode == "hold":
            agent.holding = True
            return
        if job.target is not None and rim:
            # Read the lift observation before the carried object occludes the stack.
            center = top_center(agent.camera, job.dst, job.z, job.target, rim)
            if center is not None:
                updated = _route(c, side, p, center + offset, jaw, grip, job, low)
                if updated is not None:
                    job.dst[:] = center
                    q = center + offset
                    path = updated
        carry = path[1]
        if job.target is not None and rim:
            # Expose the destination beyond the held bowl.
            frame = chain(carry, c.robot[side])[-1]
            look = q - 0.055 * frame[1][:2, 2]
            z = frame[0][2] + 0.145 * frame[1][2, 0] - c.z
            bearing = atan2(frame[1][1, 1], frame[1][0, 1])
            shifted = down(c, side, look, z, bearing, carry, 2 * pi)
            if shifted is not None:
                carry = shifted
        yield move(
            "carry", side, carry, squeeze, 0.09 if fast else 0.072, 1 if fast else 2
        )
        if job.mode == "bin":
            yield move("release", side, carry, 1.0, stay=4)
            return True
        if job.target is not None and servo:
            yield None
            target = job.target
            center, _, _ = wrist_servo_refine(
                agent.camera, side, job.dst, job.z, target.w, target.jaw, rim, True
            )
            if np.linalg.norm(center - job.dst) < (0.014 if rim else 0.012):
                new = _route(c, side, p, center + offset, jaw, grip, job, low)
                if new is not None:
                    if rim:
                        job.dst[:] = center
                    path = new
            yield move("center", side, path[1], 0, 0.047, minimum=3)
        yield move(
            "approach landing",
            side,
            path[2],
            squeeze,
            0.063 if fast else 0.049,
            minimum=5,
        )
        if rim:
            # Hold the wall along the same radius while nesting, including
            # through the last 24 mm where joint-space arcs can drag the base.
            point, R = chain(path[3], c.robot[side])[-1]
            tip = point + 0.145 * R[:, 0]
            prev = path[2]
            for dz in (0.018, 0.012, 0.006):
                joint = solve_ik(c.robot[side], tip + [0, 0, dz], R, prev, iterations=0)
                if joint is not None:
                    yield move("nest", side, joint, 0, 0.035, minimum=2)
                    prev = joint
        yield move("land", side, path[3], squeeze, 0.035, 3 if rim else 2, 5)
        if rim:
            yield move("unload rim", side, path[3], 0.33, 0.04, 3)
        yield move("release", side, path[3], g, 0.04, 4)
        yield move("withdraw", side, path[4], g, 0.082 if fast else 0.061, minimum=6)
        return True

    # No single arm can reach both ends of the loaded route. Only stage
    # before a pick, never after a failed or uncertain release.
    if job.mode == "pack" and relay and agent.frames < 990:
        free = [np.array([x, y]) for x in (0.0, -0.07, 0.07) for y in (-0.21, -0.25)]
        others = [j.obj for j in agent.jobs] + [job.obj]

        def gap(point):
            return min(
                np.linalg.norm(point - a.xy) - 0.5 * (job.obj.l + a.l) for a in others
            )

        free = [
            point
            for point in free
            if gap(point) > 0.008 and np.linalg.norm(point - job.dst) > 0.215
        ]
        if free:
            point = max(free, key=gap)
            first, second = arms(c, a.xy, a.xy)[0], arms(c, job.dst, job.dst)[0]
            half = job.turn / 2
            stage = replace(job, dst=point, turn=half, z=0.0, side=first)
            if (yield from transfer(agent, stage, False)):
                staged = replace(a, xy=point, jaw=a.jaw + half)
                finish = replace(job, obj=staged, turn=job.turn - half, side=second)
                return (yield from transfer(agent, finish, False))


def contact(agent, job):
    a = job.obj
    side = job.side
    yield from agent.switch(side)
    p, q = a.xy, job.dst
    if job.mode == "push":
        vec = (q - p) / max(0.001, np.linalg.norm(q - p))
        p = p - vec * (a.w * 0.5 + 0.018)
        q = q - vec * (a.w * 0.5 + 0.009)
    else:
        q = p
    steps = [(p, 0.117), (p, 0.012)]
    if job.mode == "push":
        steps.extend((x, 0.012) for x in np.linspace(p, q, 8)[1:])
    steps.append((q, 0.117))
    prev = agent.joints(side)
    for xy, z in steps:
        joint = down(agent.camera, side, xy, z, a.jaw, prev)
        if joint is None:
            return
        yield move(job.mode, side, joint, 0.0, 0.042, 2 if z == 0.012 else 0)
        prev = joint


def align(agent, job):
    bar = job.obj
    c = agent.camera
    yaw = bar.jaw - pi / 2
    span = min(0.163, bar.l * 0.36)
    prev = {s: agent.joints(s) for s in sides}
    actions = []

    def pair(label, center, angle, h, g, speed, stay=0, minimum=1):
        goals = {}
        for s, sign in zip(sides, (-1, 1)):
            p = center + sign * span * direction(angle)
            q = down(c, s, p, h, angle + pi / 2, prev[s])
            if q is None:
                return False
            goals[s] = (q, g)
            prev[s] = q
        actions.append(Step(label, goals, speed, stay, minimum))
        return True

    for label, h, g, speed, stay in (
        ("approach bar", 0.089, 1, 0.099, 1),
        ("lower", 0.009, 1, 0.045, 2),
        ("hold bar", 0.009, 0, 0.04, 5),
    ):
        if not pair(label, bar.xy, yaw, h, g, speed, stay):
            return
    # Remove yaw while advancing. The two tips share a rigid moving segment.
    for t in np.linspace(0, 1, 18)[1:]:
        if not pair(
            "align",
            bar.xy + t * (job.dst - bar.xy),
            yaw * max(0, 1 - 1.7 * t),
            0.009,
            0,
            0.041,
            minimum=2,
        ):
            return
    if not pair("release bar", job.dst, 0, 0.009, 1, 0.04, 4):
        return
    if not pair("lift clear", job.dst, 0, 0.099, 1, 0.066):
        return
    yield from actions
