"""Side approach and coordinated roll about a moving lip."""

from dataclasses import replace
from math import atan2, pi

import cv2
import numpy as np

from .arm import WRIST_CAM_IN_EE, R_side, chain, solve_ik, unwrap
from .motion import clear_view, interpolate, move, reset
from .skills import arms, direction
from .vessels import _at_height, ball_job, cap_ring, inspected_rim, paired_rim

ROLL = np.deg2rad(125)
BALL_ROLL = np.deg2rad(132)
INTERVALS = 17
BALL_INTERVALS = 32
OBSERVE = 13
BOTTLE_REACH = 0.130  # Keep the wrist housing behind the shoulder.
BALL_GAP = 0.0025
SPOUT_GAP = 0.0155


def _ball_cup(c, src):
    """Fit the far yellow arc when the foot merges with a shadow or finger."""
    if 0.070 <= src.h <= 0.076 and 0.068 < src.l < 0.074:
        return src
    r, g, b = cv2.split(c.rgb.astype(np.int16))
    yellow = (np.minimum(r, g) - b > 55) & (abs(r - g) < 55)
    mask = yellow.astype("f")
    blobs = cv2.findContours(
        np.uint8(yellow), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if not blobs:
        return src
    # Use the typical lip plane of the tapered cup. The back half has
    # table outside and yellow inside, even when balls obscure the front.
    height, radius = 0.073, 0.035
    xy = src.xy
    # A finger can split the cup and leave a different object as the
    # original proposal. Reacquire the yellow body before fitting its rim.
    blob = max(blobs, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(blob)
    if 16 <= w <= 80 and 16 <= h <= 90 and cv2.contourArea(blob) > 260:
        xy = c.xy([x + w / 2, y + h / 2], 0.047)
    axis = xy - c.org[:2]
    angles = atan2(axis[1], axis[0]) + np.linspace(-1.52, 1.52, 33)
    unit = np.c_[np.cos(angles), np.sin(angles)]
    origin = xy
    for step, n in ((0.003, 14), (0.0005, 6)):
        grid = np.arange(-n, n + 1) * step
        centers = xy + np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        points = centers[:, None] + radius * unit
        contrast = []
        for offset in (-0.003, 0.003):
            uv = c.project(
                np.dstack(
                    [points + offset * unit, np.full(points.shape[:2], c.z + height)]
                )
            ).astype("f")
            contrast.append(cv2.remap(mask, uv, None, cv2.INTER_LINEAR))
        support = (contrast[0] - contrast[1]).reshape(len(centers), 3, -1).mean(2)
        score = support.mean(1) - 2 * np.linalg.norm(centers - origin, axis=1)
        i = score.argmax()
        xy = centers[i]
    if score[i] > 0.46 and np.median(support[i]) > 0.55:
        return replace(src, xy=xy, h=height, l=2 * radius)
    return src


def _vase_seed(c, job):
    """Recover a rim bearing when stereo locked onto the belly or table."""
    rim = job.target
    if 0.136 <= rim.h <= 0.154 and 0.046 <= rim.l <= 0.13:
        return rim
    seed = _at_height(c, rim, 0.145)
    edges = cv2.Canny(cv2.GaussianBlur(c.rgb, (3, 3), 0.8), 24, 55)
    edges[c.robot_mask_head() != 0] = 0
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    theta = np.arange(40) * pi / 20
    unit = np.c_[np.cos(theta), np.sin(theta)]
    # Vote for circular openings on a rectified horizontal plane. Search
    # beyond the initial bearing if the proposal spans multiple objects.
    x, y = np.meshgrid(np.arange(-0.41, 0.411, 0.005), np.arange(-0.22, 0.22, 0.005))
    centers = np.c_[x.ravel(), y.ravel()]
    centers = centers[np.linalg.norm(centers - job.obj.xy, axis=1) > 0.10]
    best = -np.inf
    # Avoid fitting the dark inner channel below a wider rolled edge.
    for radius in np.arange(0.026, 0.063, 0.003):
        points = centers[:, None] + radius * unit
        uv = c.project(
            np.dstack([points, np.full(points.shape[:2], c.z + seed.h)])
        ).astype("f")
        d = cv2.remap(distance, uv, None, cv2.INTER_LINEAR, borderValue=50)
        sectors = np.exp(-0.5 * (d / 1.5) ** 2).reshape(len(d), 8, -1).mean(2)
        score = 0.7 * sectors.mean(1) + 0.3 * sectors.min(1)
        score -= np.minimum(0.15, 1.5 * np.linalg.norm(centers - seed.xy, axis=1))
        i = score.argmax()
        if score[i] > best:
            best = score[i]
            fit = replace(seed, xy=centers[i], l=2 * radius)
    return fit if best > 0.43 else seed


def tilt_axis(yaw, pitch, angle):
    return (R_side(yaw, pitch, angle) @ R_side(yaw, pitch).T)[:, 2]


def roll_sign(delta, yaw, pitch):
    """Reject a wrist roll unless the mouth points into the receiver."""
    delta = delta / max(1e-9, np.linalg.norm(delta))
    for sign in (1, -1):
        axes = [tilt_axis(yaw, pitch, sign * np.deg2rad(a))[:2] for a in (25, 90, 132)]
        if all(
            v @ delta > 0.48 * np.linalg.norm(v)
            and (abs(delta[0]) < 0.35 or v[0] * delta[0] > 0)
            for v in axes
        ):
            return sign
    return None


def lip_pose(
    dst,
    rim,
    grasp,
    neck,
    yaw,
    pitch,
    angle,
    liquid=True,
    *,
    runout=0.006,
    radius=0.0,
    spout_gap=SPOUT_GAP,
):
    """Invert the tilted neck transform for a specified stream range.

    A zero runout rotates around the opening. Keep the small legacy stream
    allowance for the separate language task with shallow bowls.
    """
    up = tilt_axis(yaw, pitch, angle)
    horizontal = up[:2] / max(1e-6, np.linalg.norm(up[:2]))
    if liquid and not radius:
        # Use actual world tilt (pitch changes it at the same wrist roll).
        # Start backing away before horizontal, then slow near full flow.
        fraction = np.clip((0.78 - up[2]) / 1.23, 0, 1)
        offset = runout * fraction * fraction * (3 - 2 * fraction)
        clearance = spout_gap if runout == 0 else 0.028 + 0.007 * (1 - fraction)
    else:
        # The lowest point on the circular rim relative to its center is
        # radius * (cos(tilt) * horizontal, -sin(tilt)). A fixed clearance
        # at the center can put the edge below the vase when horizontal.
        sine = np.linalg.norm(up[:2])
        offset = radius * up[2] * min(1, sine / 0.55)
        if not liquid and radius:
            # The balls retain forward speed across the small air gap.
            # Back the low edge off the center as they reach the lip.
            offset += 0.004 * np.clip((sine - 0.65) / 0.25, 0, 1)
        gap = 0.004 if liquid else BALL_GAP
        clearance = gap + radius * sine if radius else 0.043
    lip = dst - offset * horizontal
    # The upright floor protects the base during carry. Once the low
    # edge takes over near horizontal, follow it through the release.
    floor = 0.033
    if liquid and radius:
        floor *= np.clip((up[2] - 0.18) / 0.30, 0, 1)
    elif liquid and runout == 0:
        # Let the raised pivot take over one interval before horizontal
        # so interpolation on the return does not lift it a second time.
        end = 0.10 if spout_gap > SPOUT_GAP else 0.0
        floor *= np.clip((up[2] - end) / (0.45 - end), 0, 1)
    elif not liquid and radius:
        # Fade out the upright constraint before 80 degrees. Otherwise
        # it lifts the pouring edge on tall cups with a small radius.
        floor = 0.043 * np.clip((up[2] - 0.18) / 0.25, 0, 1)
    z = max(rim + clearance - neck * up[2], rim + floor + grasp * up[2])
    return lip - neck * up[:2], z


def _cyan(rgb):
    r, g, b = cv2.split(rgb.astype(np.int16))
    return (b > 160) & (b - r > 45) & (g - r > 35)


def _spill_trim(c, before, job):
    """Only correct for new liquid clearly outside the projected cup.

    A single view cannot determine the impact height. Require a miss at
    both the table and rim, then steer away from the nearer projection.
    """
    mask = _cyan(c.rgb) & ~before & (c.robot_mask_head() == 0)
    contours = cv2.findContours(
        np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    for t in sorted(contours, key=cv2.contourArea, reverse=True):
        m = cv2.moments(t)
        if m["m00"] < 65:
            break
        uv = np.array([m["m10"], m["m01"]]) / m["m00"]
        bottom = c.xy(uv, 0) - job.dst
        vertical = c.xy(uv, job.z) - job.dst - bottom
        fraction = np.clip(-bottom @ vertical / max(vertical @ vertical, 1e-8), 0, 1)
        miss = bottom + fraction * vertical
        dist = np.linalg.norm(miss)
        radius = np.clip(getattr(job.target, "l", 0.062) / 2, 0.021, 0.042)
        if radius + 0.004 < dist < 0.122:
            return -min(0.0044, dist - radius) * miss / dist


def _band_tip(c, changed, tip, up):
    """Fit the projected neck when highlights split the colored stripe."""
    uv = c.project(tip)
    along = c.project(tip - 0.044 * up) - uv
    length = np.linalg.norm(along)
    if length < 13:
        return
    normal = np.array([-along[1], along[0]]) / length
    across = normal * np.linalg.norm(c.project(tip + [0.015, 0, 0]) - uv)
    offsets = np.arange(-18, 19)
    centers = uv + np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)

    def coords(x, y):
        shift = np.asarray(x)[..., None] * along + np.asarray(y)[..., None] * across
        return (centers[:, None, :] + shift).astype("f")

    def sample(x, y):
        return cv2.remap(c.rgb, coords(x, y), None, cv2.INTER_LINEAR).astype("f")

    x = np.linspace(0.14, 0.86, 7)
    y = np.linspace(-0.7, 0.7, 7)
    edges = []
    for sign in (-1, 1):
        wall = abs(sample(x, 1.24 * sign) - sample(x, 0.73 * sign)).max(2)
        end = abs(sample(0.5 + 0.61 * sign, y) - sample(0.5 + 0.37 * sign, y)).max(2)
        edges.extend(
            [np.minimum(wall / 85, 1).mean(1), np.minimum(end / 85, 1).mean(1)]
        )

    grid = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2).T
    r, g, b = sample(*grid).transpose(2, 0, 1)
    moved = cv2.remap(changed.astype("f"), coords(*grid), None, cv2.INTER_LINEAR)
    warm = (r > g + 14) & (g < 0.77 * r) & (r > 0.8 * b) & (g < 110)
    support = (moved * warm).mean(1)
    score = (
        np.mean(edges, 0) + 0.5 * support - 0.006 * np.linalg.norm(centers - uv, axis=1)
    )
    i = score.argmax()
    # The collar can merge into the bottle. The two walls and the mouth
    # must still be visible, with a changed interior rather than table grain.
    if score[i] > 0.92 and support[i] > 0.43 and min(e[i] for e in edges[:3]) > 0.35:
        return centers[i]


def _spout_trim(c, home, job, path, side):
    """Locate the leading edge of a displaced neck band before full flow."""
    p, rot = chain(path[_observe_at(path) - 1].goals[side][0], c.robot[side])[-1]
    grip = p + BOTTLE_REACH * rot[:, 0]
    p, upright = chain(path[_lift_at(path) - 1].goals[side][0], c.robot[side])[-1]
    lever = c.z + job.obj.h - (p + BOTTLE_REACH * upright[:, 0])[2]
    up = (rot @ upright.T)[:, 2]
    tip = grip + lever * up
    axis = c.project(tip) - c.project(grip)
    axis /= max(np.linalg.norm(axis), 1e-6)
    normal = np.array([-axis[1], axis[0]])
    r, g, b = cv2.split(c.rgb.astype(np.int16))
    changed = cv2.absdiff(c.rgb, home.rgb).max(2) > 24
    dark = (r < 145) | ((g < 20) & (b > r * 0.3))
    band = changed & dark & (g < 0.67 * r) & (g < 65) & (r > b * 0.8) & (r > g + 14)
    mask = cv2.morphologyEx(np.uint8(band), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    errors = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if not 65 < cv2.contourArea(t) < 480:
            continue
        x, y = t[:, 0] @ axis, t[:, 0] @ normal
        if 10 < np.ptp(x) < 41 and 6 < np.ptp(y) < 24:
            uv = axis * np.percentile(x, 95) + normal * np.median(y)
            errors.append(c.xy(uv, tip[2] - c.z) - job.dst)

    def correction(miss, gain):
        # Highlights can truncate the visible band and make the mouth
        # appear short. Limit forward travel along the flowing stream,
        # preserving the independent side-to-side correction.
        flow = up[:2] / max(np.linalg.norm(up[:2]), 1e-6)
        shift = -gain * miss
        return shift - max(0.0, shift @ flow - 0.005) * flow

    if errors:
        miss = min(errors, key=np.linalg.norm)
        # Leave room for the stream inside the lip. Reject distant clutter.
        if 0.008 < np.linalg.norm(miss) < 0.061:
            return correction(miss, 0.8)
        if np.linalg.norm(miss) <= 0.008:
            return
    uv = _band_tip(c, changed, tip, up)
    if uv is not None:
        miss = c.xy(uv, tip[2] - c.z) - job.dst
        if 0.008 < np.linalg.norm(miss) < 0.042:
            return correction(miss, 0.7)


def _flow_allowance(c, path, side):
    """Compensate for forward flow and slip toward the palm without a band."""
    base = c.robot[side]
    _, upright = chain(path[_lift_at(path) - 1].goals[side][0], base)[-1]
    _, tilted = chain(path[_observe_at(path) - 1].goals[side][0], base)[-1]
    flow = (tilted @ upright.T)[:2, 2]
    return 0.008 * (tilted[:2, 0] - flow)


def _single_cup(job):
    # A fitted cup carries its rim height. The ordered language pours
    # instead supply a generic bowl and a separate nominal plane.
    return job.obj.h > 0.12 and job.target is not None and job.target.h == job.z


def _clear_entry(base, initial, path, obj, table, receiver=None):
    """Check the open fingers through interpolation, not just at the standoff."""
    side = next(iter(path[0].goals))
    key = side + "_arm_joint_state"
    hold = {key: initial, side + "_ee_joint_state": np.ones(1)}
    for step in path:
        if step.label == "pinch":
            break
        for _ in interpolate(hold, step):
            wrist, rot = chain(hold[key], base)[-1]
            center = wrist + BOTTLE_REACH * rot[:, 0]
            if receiver is not None:
                # A folded elbow can sweep an open finger across the mug
                # even if the final guide line misses it. Check the palm
                # and both the roots and tips of the open jaws.
                radius = np.clip(receiver.l / 2, 0.03, 0.05)
                for length, width, pad in (
                    (0.055, 0.0, 0.057),
                    (0.100, 0.052, 0.040),
                    (0.100, -0.052, 0.040),
                    (0.131, 0.049, 0.023),
                    (0.131, -0.049, 0.023),
                ):
                    pt = wrist + length * rot[:, 0] + width * rot[:, 1]
                    if pt[2] < table + receiver.h + pad and (
                        np.linalg.norm(pt[:2] - receiver.xy) < radius + pad
                    ):
                        return False
            if step.label in ("guide", "enclose"):
                # The inner jaw faces are 44 mm from the axis. Leave
                # space for the wall and a few mm of localization error.
                delta = obj.xy - center[:2]
                if abs(delta @ rot[:2, 1]) > 0.001 or delta @ rot[:2, 0] < -0.001:
                    return False
                continue
            if center[2] > table + obj.h + 0.045:
                continue
            if np.linalg.norm(center[:2] - obj.xy) < 0.070:
                return False
            for sign in (-1, 1):
                tip = wrist + 0.152 * rot[:, 0] + sign * 0.049 * rot[:, 1]
                if np.linalg.norm(tip[:2] - obj.xy) < 0.045:
                    return False
    return True


def pour_path(c, job, side, prev, sign, bias, pitch=0.0, trim=None, *, recenter=False):
    a = job.obj
    base = c.robot[side]
    u = a.xy - base[0][:2]
    yaw = atan2(u[1], u[0]) + bias
    if np.sin(yaw) < 0.30:
        return None
    delta = job.dst - a.xy
    # Transport upright. Yaw about world Z independently of the approach,
    # so a radial pickup can pour across the table in either direction.
    ideal = unwrap(atan2(delta[1], delta[0]) + sign * pi / 2, yaw)
    aim = yaw + np.clip(ideal - yaw, -0.96, 0.96)
    if roll_sign(delta, aim, pitch) != sign:
        return None
    liquid = a.h > 0.12
    cup = _single_cup(job)
    lateral = cup and abs(delta[0]) > abs(delta[1])
    # Keep the fingers on the cylindrical part even for long necks.
    grasp = min(0.074, 0.42 * a.h) if cup else 0.45 * a.h
    if not liquid and job.target is not None:
        # Near horizontal the lower finger runs parallel to the vase
        # rim. Keep its 12 mm half-width outside a narrow throat or
        # inside a broad flare, while retaining a table-safe pickup.
        throat = job.target.l / 2
        if throat < max(0.039, a.h - grasp):
            minimum = 0.016 + 0.031 * np.sin(pitch)
            grasp = max(minimum, min(grasp, a.h - throat - 0.017))
        else:
            grasp = 0.58 * a.h
    reach = BOTTLE_REACH if cup else 0.121
    # Distance from the pinch center to the cap along the bottle axis.
    lever = a.h - grasp
    high = job.z + grasp + 0.055
    aside = a.xy - (0.118 if cup else 0.109) * direction(yaw)
    # Check the swept palm and the two open jaws against the cup.
    along = delta @ direction(yaw)
    across = abs(delta @ direction(yaw + pi / 2))
    if -0.207 < along < 0.057 and across < 0.093 and np.linalg.norm(delta) < 0.205:
        return None
    path = []
    initial = prev

    def append(name, p, z, roll, g, speed=0.078, stay=0, minimum=1):
        nonlocal prev
        R = R_side(yaw, pitch, roll)
        q = solve_ik(base, [*p, c.z + z], R, prev, length=reach, iterations=0)
        if q is None or (path and np.max(abs(q - prev)) > 1.7):
            return False
        path.append(move(name, side, q, g, speed, stay, minimum))
        prev = q
        return True

    for name, p, z, g, speed, stay in (
        ("above bottle", aside, max(high, a.h + 0.055) if cup else high, 1, 0.098, 0),
        ("side approach", aside, grasp, 1, 0.075, 1),
        ("guide", a.xy - 0.038 * direction(yaw), grasp, 1, 0.036 if cup else 0.044, 1),
        ("enclose", a.xy, grasp, 1, 0.028 if cup else 0.043, 3),
        ("pinch", a.xy, grasp, 0, 0.04, 6),
        ("lift bottle", a.xy, high, 0, 0.047, 2),
    ):
        # A folded elbow bows the long descent toward the shoulder.
        # Keep both jaws fully open at the standoff past the cap.
        if (
            lateral
            and pitch
            and name == "side approach"
            and not append(name, aside, (a.h + 0.055 + grasp) / 2, 0, 1, speed)
        ):
            return None
        if cup and name in ("guide", "enclose"):
            # Joint interpolation bows a long approach sideways even
            # when both endpoints are perfectly centered.
            for distance in (0.098, 0.078, 0.058) if name == "guide" else (0.019,):
                if not append(
                    "guide", a.xy - distance * direction(yaw), z, 0, 1, speed
                ):
                    return None
        if not append(
            name, p, z, 0, g, speed, stay, 7 if cup and name == "pinch" else 1
        ):
            return None
    if cup and not _clear_entry(base, initial, path, a, c.z, job.target):
        return None
    pickup = yaw
    yaw = aim
    # The tool can pitch down to reach. Its roll axis then has a vertical
    # component, so the world-space tilt is smaller than the wrist roll.
    tilt = ROLL if liquid else BALL_ROLL
    full = np.arccos((np.cos(tilt) - np.sin(pitch) ** 2) / np.cos(pitch) ** 2)
    count = INTERVALS if liquid else BALL_INTERVALS
    # A generic proposal's length includes the wall. Only use a diameter
    # in the range supported by the yellow cup's fitted rim.
    radius = 0.5 * a.l if not liquid and 0.045 < a.l < 0.081 else 0.031
    if liquid:
        radius = np.clip(a.l / 2, 0.011, 0.016) if cup else 0.0
    ramp = []
    for angle in np.linspace(0, sign * full, count + 1):
        p, z = lip_pose(
            job.dst,
            job.z,
            grasp,
            lever,
            yaw,
            pitch,
            angle,
            liquid,
            runout=0.0 if cup else 0.006,
            radius=radius,
        )
        if not liquid and job.target is not None and job.target.l > 0.095:
            # The flared rim extends under the palm during the roll. Lift
            # the whole arc so the empty cup cannot snag on the way out.
            z += 0.014
        if cup:
            # Keep the base on the pickup side of the cup. Ease the lip
            # into position before flow and retrace this arc on return.
            up = tilt_axis(yaw, pitch, angle)
            if up[2] > 0:
                remaining = max(0, 1 - np.linalg.norm(up[:2]) / 0.88)
                p -= 0.105 * remaining**2 * sign * direction(yaw - pi / 2)
        if recenter:
            # Reach the corrected pivot at the observed roll. Ease out on return.
            p += trim * np.clip((len(ramp) - OBSERVE + 3) / 3, 0, 1)
        elif trim is not None:
            # Blend in only beyond the observation pose. The reverse ramp
            # removes the correction before returning upright.
            p = p + trim * np.clip(
                (abs(angle) / full * INTERVALS - OBSERVE) / (INTERVALS - OBSERVE), 0, 1
            )
        ramp.append((p, z, angle))
    # With a pitched wrist, joint interpolation between different approach
    # bearings can tip an upright bottle even if both endpoints are level.
    # Follow the same level transfer poses in reverse on the way back.
    bridge = []
    if pitch:
        for fraction in np.linspace(0, 1, 7)[1:-1]:
            yaw = pickup + fraction * (aim - pickup)
            p = a.xy + fraction * (ramp[0][0] - a.xy)
            z = high + fraction * (ramp[0][1] - high)
            if not append("carry", p, z, 0, 0, 0.073):
                return None
            bridge.append(prev)
        yaw = aim
    for i, (p, z, angle) in enumerate(ramp):
        minimum = 2
        if not liquid:
            # The tapered cup starts emptying before horizontal. Spend
            # the slow part of the roll here, then finish the inversion.
            world = np.rad2deg(
                np.arccos(np.clip(tilt_axis(yaw, pitch, angle)[2], -1, 1))
            )
            if 60 <= world <= 99:
                minimum = 10
            elif world > 99:
                minimum = 5
            elif i >= 12:
                minimum = 4
        if not append(
            "carry" if i == 0 else "pour",
            p,
            z,
            angle,
            0,
            0.073 if i == 0 else (0.046 if liquid else 0.032),
            (46 if cup else 34) if i == count else 0,
            minimum,
        ):
            return None
    for p, z, angle in ramp[-2::-1]:
        if not liquid:
            # Ease the empty cup up as the lower jaw crosses the rim
            # again. Start and finish at the original end poses.
            fraction = abs(angle) / full
            z += 0.024 * min(1, 5 * (1 - fraction), 3 * fraction)
        if not append("right bottle", p, z, angle, 0, 0.073, minimum=2):
            return None
    for q in reversed(bridge):
        path.append(move("return bottle", side, q, 0, 0.077))
        prev = q
    yaw = pickup
    # Finish the descent vertically in short increments. Settle the base
    # before opening the fingers and withdraw at the same contact height.
    landing = grasp + 0.001
    for name, p, z, g, speed, stay in (
        ("return bottle", a.xy, high, 0, 0.077, 1),
        ("lower bottle", a.xy, grasp + 0.024, 0, 0.050, 0),
        ("lower bottle", a.xy, grasp + 0.009, 0, 0.024, 0),
        ("lower bottle", a.xy, landing, 0, 0.014, 4),
        ("release", a.xy, landing, 1, 0.04, 5),
        ("back away", aside, landing, 1, 0.05, 0),
        ("withdraw", aside, high, 1, 0.089, 0),
    ):
        if not append(name, p, z, 0, g, speed, stay):
            return None
    return path


def _observe_at(path):
    return next(i for i, step in enumerate(path) if step.label == "pour") + OBSERVE


def _lift_at(path):
    return next(i for i, step in enumerate(path) if step.label == "lift bottle")


def _duration(agent, path, cup):
    # Count the same action samples and observation barriers as Agent.act.
    hold = agent.hold.copy()
    barriers = {_lift_at(path)}
    if cup:
        barriers.add(_observe_at(path))
    steps = 0
    for i, step in enumerate([*path, reset(agent)]):
        if i in barriers:
            steps += 8 - steps % 8
        steps += sum(1 for _ in interpolate(hold, step))
    return steps


def _choose_path(agent, job):
    best = None
    pitched = None
    close = None
    # Reserve time for inspection within the 400/600-step tasks.
    cup = _single_cup(job)
    budget = min(335, 396 - agent.frames) if cup else (464 if job.obj.h < 0.12 else 420)
    for side in arms(agent.camera, job.obj.xy, job.dst):
        options = (
            (0.0, 0.0),
            (0.16, 0.0),
            (0.30, 0.0),
            (0.0, 0.32),
            (0.0, -0.32),
            (0.26, 0.32),
            (0.26, -0.32),
            (0.0, 0.58),
            (0.0, -0.58),
            (0.20, 0.58),
            (0.20, -0.58),
        )
        if cup:
            delta = job.obj.xy - agent.camera.robot[side][0][:2]
            front = np.clip(atan2(delta[0], delta[1]), -0.65, 0.65)
            options = (
                (0.0, front),
                (0.0, front + 0.10),
                (0.0, front - 0.10),
                (0.16, front),
                *options,
            )
        for pitch, bias in options:
            if pitch and pitched is not None:
                continue
            for sign in (1, -1):
                path = pour_path(
                    agent.camera, job, side, agent.joints(side), sign, bias, pitch
                )
                if path is None:
                    continue
                candidate = side, pitch, bias, sign, path
                steps = _duration(agent, path, _single_cup(job))
                if job.obj.h < 0.12 and job.target is not None:
                    # The open jaw root trails the tip. Prefer a guide
                    # that keeps the vase ahead of the trailing finger.
                    delta = job.dst - job.obj.xy
                    _, rot = chain(path[0].goals[side][0], agent.camera.robot[side])[-1]
                    along = delta @ rot[:2, 0]
                    across = abs(delta @ rot[:2, 1])
                    if -0.15 < along < 0 and across < 0.092 + job.target.l / 2:
                        if close is None or steps < close[0]:
                            close = steps, candidate
                        continue
                if steps <= budget:
                    # With a tilted roll axis the outlet moves sideways
                    # under gravity. Try both arms level before accepting it.
                    if pitch and (cup or job.obj.h < 0.12):
                        pitched = candidate
                        break
                    return candidate
                if best is None or steps < best[0]:
                    best = steps, candidate
    if pitched is not None:
        return pitched
    if best is not None:
        return best[1]
    if close is not None:
        return close[1]
    if job.obj.h < 0.12:
        # A close pickup can require both a folded elbow and a diagonal
        # approach. Keep the normal motion if either arm could reach.
        for side in arms(agent.camera, job.obj.xy, job.dst):
            for bias in (0.42, -0.42):
                for sign in (1, -1):
                    path = pour_path(
                        agent.camera, job, side, agent.joints(side), sign, bias, 0.30
                    )
                    if path is not None:
                        return side, 0.30, bias, sign, path


def _check_cap(agent, side, target, tip, rot, q):
    """Spend a second view only when the wrist contradicts the head."""
    c = agent.camera
    ring = cap_ring(c, side, target)
    if ring is None or np.linalg.norm(ring.xy - target.xy) <= 0.005:
        return target
    base = c.robot[side]
    for shift in (0.065, -0.065):
        other = solve_ik(base, tip + shift * rot[:, 1], rot, q, iterations=0)
        if other is None or np.max(abs(other - q)) > 0.65:
            continue
        if not _clear_entry(base, other, [reset(agent, [side])], target, c.z):
            continue
        yield move("cap parallax", side, other, 1, stay=3)
        yield None
        return cap_ring(agent.camera, side, ring, c.wrists[side]) or target
    return target


def _inspect(agent, job, c, *, cap=False):
    """Aim from the home pose, then triangulate against the initial head ray."""
    cup = _single_cup(job)
    target = job.obj if cap else job.target
    label = "inspect cap" if cap else ("inspect cup" if cup else "inspect vase")
    mouth = np.r_[target.xy, c.z + target.h]
    for side in arms(c, target.xy, target.xy):
        if side not in getattr(c, "wrists", {}):
            continue
        base = c.robot[side]
        start = agent.joints(side)
        _, frame = chain(start, base)[-1]
        sight = frame.T @ c.wrists[side].R[:, 2]
        yaw = atan2(*(target.xy - base[0][:2])[::-1])
        for pitch in (1.4, 1.25, 1.10, 0.95, 0.8):
            rot = R_side(yaw, pitch)
            # Aim the optical axis, accounting for camera mounting offset.
            # Keep both extended fingers above even the tallest vase.
            view = rot @ sight
            if view[2] > -0.70:
                continue
            offset = rot @ (WRIST_CAM_IN_EE - [0.145, 0, 0])
            depth = 0.19 if cap else max(0.22, (0.27 - job.z + offset[2]) / -view[2])
            if cap and np.linalg.norm(np.cross(view, mouth - c.org)) < 0.16:
                # Nearly parallel rays leave height poorly constrained.
                continue
            tip = mouth - offset - depth * view
            q = solve_ik(base, tip, rot, start, iterations=0)
            if q is None or np.max(abs(q - start)) > 2.2:
                continue
            scan = move(label, side, q, 1, stay=3)
            if cup and not _clear_entry(base, start, [scan], job.obj, c.z):
                continue
            yield scan
            yield None
            if cap:
                # The cap is often outside the cup inspection image. A
                # dedicated view corrects both waist depth and lever length.
                measured = inspected_rim(agent.camera, side, target, (0.145, 0.255))
                dx, dy = job.dst - target.xy
                if measured is target and abs(dx) > abs(dy):
                    measured = yield from _check_cap(agent, side, target, tip, rot, q)
                if np.linalg.norm(measured.xy - target.xy) < 0.055:
                    job.obj = measured
                yield reset(agent, [side])
                return
            bounds = (0.042, 0.12) if cup else (0.096, 0.235)
            rim = inspected_rim(agent.camera, side, job.target, bounds)
            if cup and rim.h > 0.11 and rim.l < 0.055:
                # A small inner contour can triangulate above the handle.
                # Recheck the mouth on the nominal cup plane.
                from .vessels import _cup_ring

                ring = _cup_ring(c)
                if ring is not None and np.linalg.norm(ring.xy - rim.xy) < 0.08:
                    rim = ring
            if not cup:
                # A one-pixel head error can consume much of a narrow
                # throat's clearance. Cross-check from a lateral baseline.
                scan_camera = agent.camera
                first = scan_camera.wrists[side]
                for shift in (0.075, -0.075):
                    other = solve_ik(
                        base, tip + shift * rot[:, 1], rot, q, iterations=0
                    )
                    if other is None or np.max(abs(other - q)) > 0.65:
                        continue
                    yield move("vase parallax", side, other, 1, stay=3, minimum=6)
                    yield None
                    second = agent.camera.wrists[side]
                    if np.linalg.norm(first.org - second.org) > 0.05:
                        paired = paired_rim(
                            c, job.target, scan_camera, agent.camera, side
                        )
                        rim = paired or inspected_rim(
                            agent.camera, side, rim, bounds, first
                        )
                    break
            if not cup and rim.h > 0.17:
                # A wrist contour on the vase body can imply a much taller
                # vessel than the head silhouette. Retain the head bearing.
                rim = _at_height(c, job.target, 0.145)
            job.target, job.dst, job.z = rim, rim.xy, rim.h
            yield reset(agent, [side])
            return


def pour(agent, job):
    before = _cyan(agent.camera.rgb) if _single_cup(job) else None
    if job.obj.h < 0.12:
        job = ball_job(agent.camera, job)
        job.obj = _ball_cup(agent.camera, job.obj)
        if job.target is not None:
            rim = _vase_seed(agent.camera, job)
            job.target, job.dst, job.z = rim, rim.xy, rim.h
            print(
                "BALL seed mm",
                np.rint(1000 * np.r_[job.obj.xy, rim.xy, rim.h, rim.l])
                .astype(int)
                .tolist(),
            )
    if job.target is not None and (job.obj.h < 0.12 or before is not None):
        home_view = agent.camera
        if before is not None:
            print(
                "CUP seed mm",
                np.rint(1000 * np.r_[job.obj.xy, job.dst, job.z]).astype(int).tolist(),
            )
        yield from _inspect(agent, job, home_view)
        if before is not None:
            yield from _inspect(agent, job, home_view, cap=True)
    candidate = _choose_path(agent, job)
    if job.target is not None:
        measurements = np.r_[
            job.obj.xy, job.obj.h, job.obj.l, job.dst, job.z, job.target.l
        ]
        print(
            "POUR mm",
            np.rint(measurements * 1000).astype(int).tolist(),
            candidate
            and (candidate[0], round(candidate[1], 2), round(candidate[2], 2)),
        )
    if candidate is None:
        return
    side, pitch, bias, sign, path = candidate
    if job.obj.h < 0.12 and agent.frames + _duration(agent, path, False) > 580:
        # Reserve the return home on slow folded-arm paths. Maintain the
        # gradual first release and shorten the final inverted dwell.
        for step in path:
            if step.label == "pour":
                step.minimum = min(step.minimum, 7)
                step.stay = min(step.stay, 12)
    initial = agent.joints(side)
    if job.obj.h < 0.12 or before is not None:
        # The idle fingers can overhang a cross-table pickup. Swing them
        # out of the way during approach and leave them clear until reset.
        other = "left" if side == "right" else "right"
        path[0].goals[other] = clear_view(agent).goals[other]
    yield from agent.switch(side)
    if before is not None and agent.hold[side + "_ee_joint_state"][0] < 1:
        yield move("open jaws", side, initial, 1, stay=2)
    for attempt in range(2):
        lift = _lift_at(path)
        yield from path[:lift]
        yield None
        opening = agent.aperture(side)
        print(
            "PINCH", np.rint(job.obj.xy * 1000).astype(int).tolist(), round(opening, 3)
        )
        # A fully open jaw after a close command is not a confirmed grasp.
        held = 0.20 < opening < 0.985 if before is not None else opening > 0.025
        if held:
            remaining = lift
            if before is not None:
                # Carry upright, then check the first flow before holding.
                remaining = _observe_at(path)
                yield from path[lift:remaining]
                yield None
                trim = _spout_trim(agent.camera, home_view, job, path, side)
                recenter = trim is not None
                if trim is None:
                    trim = _spill_trim(agent.camera, before, job)
                if trim is None:
                    trim = _flow_allowance(agent.camera, path, side)
                    recenter = True
                elif recenter and np.linalg.norm(trim) < 0.010:
                    # A small band displacement can still leave the jet
                    # beyond the lip. Retain part of the flow allowance.
                    trim += 0.4 * _flow_allowance(agent.camera, path, side)
                print(
                    "TRIM mm",
                    np.rint(job.dst * 1000).astype(int).tolist(),
                    np.rint(trim * 1000).astype(int).tolist(),
                    recenter,
                )
                corrected = pour_path(
                    agent.camera,
                    job,
                    side,
                    initial,
                    sign,
                    bias,
                    pitch,
                    trim,
                    recenter=recenter,
                )
                if corrected is not None:
                    path = corrected
                    if recenter:
                        remaining -= 1  # Shift and settle before rolling further.
                        path[remaining].stay = 1
                # Slow the release after observing the lip. Keep the same
                # feasible entry and arm choice when adding settling time.
                for step in path[remaining:]:
                    if step.label != "pour":
                        break
                    step.minimum = max(step.minimum, 5)
            yield from path[remaining:]
            return True
        yield move("miss", side, path[lift - 1].goals[side][0], 1, stay=2)
        yield from path[lift - 3 :: -1]
        if attempt == 0:
            # Re-observe after backing off rather than repeating a stale pickup.
            yield None
            if _single_cup(job):
                from .skills import vessels
                from .vision import proposals

                fresh = vessels(agent.camera, proposals(agent.camera), "pour")
                if not fresh or np.linalg.norm(fresh[0].obj.xy - job.obj.xy) >= 0.055:
                    return
                # The cup has not moved. Retain its close wrist measurement.
                job.obj = fresh[0].obj
                initial = agent.joints(side)
                path = pour_path(agent.camera, job, side, initial, sign, bias, pitch)
                if path is None:
                    return
    return
