"""ARX X5 geometry. Metres, radians, world poses unless explicitly base-relative."""

from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np
from scipy.spatial.transform import Rotation

TIP = 0.145
WRIST_CAM_IN_EE = np.array([0.08484, 0.0, 0.05094])
# Planning envelope. Only the last pair is a verified URDF stop in the spec.
LOW = np.array([-2.95, -0.10, -0.12, -2.95, -1.65, -3.14])
HIGH = np.array([2.95, 3.14, 2.92, 1.60, 1.65, 3.14])
ORIGINS = np.array(
    [
        [0, 0, 0.0605],
        [0.02, 0, 0.04],
        [-0.264, 0, 0],
        [0.245, 0, -0.056],
        [0.06775, 0.0005, -0.0865],
        [0.02895, 0, 0.0865],
    ]
)
AXES = (2, 1, 1, 1, 2, 0)


def rot(axis, a):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[i, i] = r[j, j] = cos(a)
    r[i, j], r[j, i] = -sin(a), sin(a)
    return r


def chain(q, base=None):
    """Return origin and frame after each joint, including the base at index 0."""
    p, r = (np.zeros(3), np.eye(3)) if base is None else (base[0], rot(2, base[1]))
    frames = [(p, r)]
    for i, (offset, axis, a) in enumerate(zip(ORIGINS, AXES, q)):
        p = p + r @ offset
        if i in (2, 5):
            r = r * [1, -1, -1]
        r = r @ rot(axis, a)
        frames.append((p, r))
    return frames


def fk(q):
    return chain(q)[-1]


def pose(state, name):
    p = np.asarray(state[name + "_ee_pose"], float)
    return p[:3], Rotation.from_quat(p[[4, 5, 6, 3]]).as_matrix()


def base(state, name):
    p, r = pose(state, name)
    t, f = fk(state[name + "_arm_joint_state"])
    world = r @ f.T
    return p - world @ t, atan2(world[1, 0], world[0, 0])


def R_downward(jaw_yaw, tilt=0.0, tilt_az=0.0):
    """Tilt away from vertical while keeping the horizontal jaw bearing."""
    u = rot(2, tilt_az) @ np.array([sin(tilt), 0.0, -cos(tilt)])
    v = np.array([cos(jaw_yaw), sin(jaw_yaw), 0.0])
    v[2] = -np.dot(u, v) / min(-1e-6, u[2])
    v /= np.linalg.norm(v)
    return np.column_stack((u, v, np.cross(u, v)))


def R_side(approach_yaw, pitch_down=0.0, roll=0.0):
    return rot(2, approach_yaw) @ rot(1, pitch_down) @ rot(0, roll)


def unwrap(a, ref, period=2 * pi):
    return ref + (a - ref + period / 2) % period - period / 2


def _seed(point, R, length, previous):
    # Remove the last offset and tool. The two 86.5 mm offsets cancel.
    x, y, z = point - (length + 0.02895) * R[:, 0]
    y1 = atan2(y, x) + asin(0.0005 / max(0.0005, hypot(x, y)))
    turn = rot(2, y1)
    a, b, c = turn.T @ R[:, 0]
    t = atan2(-c, a)
    d = atan2(-b, hypot(a, c))
    r = hypot(x, y) ** 2 - 0.0005**2
    r = max(0, r) ** 0.5 - 0.02 - 0.06775 * cos(t)
    h = z - 0.1005 + 0.06775 * sin(t)
    L = max(0.00001, hypot(r, h))
    A, B = 0.264, hypot(0.245, 0.056)

    def angle(i, j, k):
        return acos(max(-1, min(1, (i * i + j * j - k * k) / (2 * i * j))))

    q3 = angle(A, B, L) - atan2(0.056, 0.245)
    q2 = pi - atan2(h, r) - angle(A, L, B)
    residual = (turn @ rot(1, t) @ rot(2, -d)).T @ R
    roll = atan2(residual[2, 1], residual[1, 1])
    q = np.array([unwrap(y1, 0), q2, q3, q2 - q3 - t, d, roll])
    if previous is not None:
        for i in (0, 3, 5):
            a = unwrap(q[i], previous[i])
            if LOW[i] <= a <= HIGH[i]:
                q[i] = a
    return q


def solve_ik(base, point, R, previous=None, length=TIP, iterations=14):
    """Full pose IK at tool center. None means unreachable or a roll discontinuity."""
    inv = rot(2, -base[1])
    target = inv @ (np.asarray(point) - base[0])
    orientation = inv @ R
    if not (np.isfinite(target).all() and np.isfinite(orientation).all()):
        return None
    q = _seed(target, orientation, length, previous)
    if previous is not None and (
        abs(q[5] - previous[5]) > pi / 2 or np.any(q < LOW) or np.any(q > HIGH)
    ):
        q = np.asarray(previous, float).copy()
    q = np.clip(q, LOW, HIGH)
    for k in range(iterations + 1):
        frames = chain(q)
        end, actual = frames[-1]
        tip = end + length * actual[:, 0]
        delta = target - tip
        dr = Rotation.from_matrix(orientation @ actual.T).as_rotvec()
        if delta @ delta < 0.00035**2 and dr @ dr < 0.003**2:
            if previous is None or abs(q[5] - previous[5]) <= pi:
                return q
            return None
        if k == iterations:
            break
        axes = np.array([r[:, j] for (_, r), j in zip(frames[1:], AXES)])
        jac = np.hstack(
            (np.cross(axes, tip - np.array([p for p, _ in frames[1:]])), 0.15 * axes)
        ).T
        err = np.concatenate((delta, 0.15 * dr))
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.000045 * np.eye(6), err)
        q = np.clip(q + np.clip(dq, -0.18, 0.18), LOW, HIGH)
    return None
