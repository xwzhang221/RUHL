"""Open-carton localization and conservative exclusion of its walls and flaps."""

from dataclasses import replace
from itertools import permutations
from math import pi

import cv2
import numpy as np

from .arm import unwrap
from .vision import edge_maps, unique


def locate_box(c, items):
    # Score a visible floor enclosed by contrasting walls and a shaded back.
    rgb = c.rgb.astype("f")
    r, g, b = cv2.split(rgb)
    tan = (r > 65) & (r > g * 1.035) & (g > b * 1.13) & (r < g * 1.50) & (r - b > 27)
    valid = c.robot_mask_head() == 0
    edges = next(edge_maps(c.rgb))
    lum = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    contours = [a.contour for a in items if 0.036 < a.w < 0.23 and 0.085 < a.l < 0.31]
    floor_mask = cv2.morphologyEx(
        np.uint8(
            tan & valid & (r > 135) & (r < g * 1.35) & (g > b * 1.20) & (r - b > 38)
        ),
        cv2.MORPH_OPEN,
        np.ones((9, 9), np.uint8),
    )
    for mask in (floor_mask, np.uint8(tan & valid), edges * np.uint8(valid)):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours.extend(
            t
            for t in cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cv2.contourArea(t) > 450
        )
    candidates = []
    for t in contours:
        x, y, w, h = cv2.boundingRect(t)
        if not (35 < w < 187 and 15 < h < 122 and 0.82 < w / h < 4):
            continue
        pts = c.xy(t[:, 0], 0.008)
        (cx, cy), (a, b), angle = cv2.minAreaRect(pts.astype("f"))
        length, depth = max(a, b), min(a, b)
        if not (
            0.086 < length < 0.28
            and 0.04 < depth < 0.195
            and -0.085 < cy < 0.20
            and abs(cx) < 0.39
        ):
            continue
        yaw = unwrap(np.deg2rad(angle) + (pi / 2 if b > a else 0), 0, pi)
        if abs(yaw) > 0.79:
            continue
        solidity = cv2.contourArea(pts.astype("f")) / (length * depth)
        if solidity < 0.45:
            continue

        # Sample the floor, back and flaps relative to the proposed rectangle.
        def region(i, j, x=x, y=y, w=w, h=h):
            u = int(np.clip(x + w * i, 0, lum.shape[1] - 1))
            v = int(np.clip(y + h * j, 0, lum.shape[0] - 1))
            return np.s_[max(0, v - 6) : v + 7, max(0, u - 8) : u + 9]

        floor = region(0.5, 0.5)
        walls = [
            np.median(lum[region(i, j)])
            for i, j in ((-0.20, 0.25), (1.20, 0.25), (0.50, -0.24))
        ]
        shadow = float(np.median(lum[floor])) - min(walls)
        contrast = max(walls) - min(walls)
        if shadow < 15 and contrast < 46:
            continue
        score = (
            solidity
            + min(0.9, shadow / 120)
            + min(0.65, contrast / 160)
            + tan[floor].mean() * 0.70
        )
        score -= (
            0.95 * abs(np.log(length / 0.148))
            + 0.52 * abs(np.log(depth / 0.084))
            + 0.7 * abs(yaw)
        )
        score -= 2 * abs(cy - 0.05)
        # The near wall hides a strip of floor. The long edge defines the box yaw.
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        normal = np.array([-axis[1], axis[0]])
        center = np.array([cx, cy]) - normal * np.clip((0.135 - depth) * 0.47, 0, 0.035)
        candidates.append((score, center, axis, normal))
    if not candidates:
        return None
    score, center, u, v = max(candidates, key=lambda x: x[0])
    return (center, u, v) if score > 1.05 else None


def outside_box(c, a, box):
    center, u, v = box
    # Test both the centroid and the full projected bounding rectangle in
    # box coordinates. Include the flaps above the footprint in the image.
    axes = np.stack((u, v), axis=1)
    if np.all(abs((a.xy - center) @ axes) < [0.133, 0.106]):
        return False
    x, y, w, h = cv2.boundingRect(a.contour)
    corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])
    local = (c.xy(corners, 0.012) - center) @ axes
    if np.all(local.max(0) > [-0.133, -0.106]) and np.all(
        local.min(0) < [0.133, 0.106]
    ):
        return False
    verts = [
        [*(center + i * u + j * v), c.z + z]
        for i in (-0.137, 0.137)
        for j in (-0.074, 0.074)
        for z in (0, 0.155)
    ]
    hull = cv2.convexHull(c.project(verts).astype("f"))
    return cv2.intersectConvexConvex(hull, corners[[0, 1, 3, 2]].astype("f"))[0] <= 0


def contents(c, items, box):
    pool = []
    for a in items:
        if not (
            0.009 < a.w < 0.09
            and 0.061 < a.l < 0.205
            and a.solid > 0.32
            and -0.27 < a.xy[1] < 0.115
            and abs(a.xy[0]) < 0.445
        ):
            continue
        if not outside_box(c, a, box):
            continue
        score = (
            a.quality
            - 0.58 * abs(np.log(a.l / 0.124))
            - 0.13 * abs(np.log(a.w / 0.039))
        )
        # Prefer the full head/shaft silhouette over a nested bare handle.
        # Very broad, nearly square proposals often include the arm or shadow.
        score -= 1.8 * max(0, 1.85 - a.l / a.w)
        score += 0.15 * min(1, (a.l - 0.09) / 0.045)
        h = np.clip(0.56 * a.w, 0.011, 0.039)
        # Center the fingers over the shaft even if one end is very wide.
        pts = c.xy(a.contour[:, 0], h * 0.57)
        center, (w, l), angle = cv2.minAreaRect(pts.astype("f"))
        jaw = np.deg2rad(angle) + (pi / 2 if w > l else 0)
        axis = np.array([-np.sin(jaw), np.cos(jaw)])
        across = np.array([np.cos(jaw), np.sin(jaw)])
        along = (pts - center) @ axis
        middle = (pts - center)[abs(along) < 0.20 * max(w, l)] @ across
        if len(middle) >= 4:
            left, right = np.percentile(middle, [5, 95])
            if right - left < 0.68 * min(w, l):
                center = center + across * np.clip((left + right) * 0.5, -0.012, 0.012)
                score += 0.23
        pool.append(
            replace(
                a,
                quality=score,
                h=h,
                xy=np.array(center),
                jaw=jaw,
                l=max(w, l),
                w=min(w, l),
            )
        )
    return sorted(unique(pool, 0.071, 4), key=lambda a: -a.w)


def front_axis(c, a):
    """Measure end widths at equal longitudinal intervals, independent of vertex density."""
    points = c.xy(a.contour[:, 0], 0.57 * a.h) - a.xy
    axis = np.array([-np.sin(a.jaw), np.cos(a.jaw)])
    along = points @ axis
    across = points @ np.array([axis[1], -axis[0]])
    # Intersect cross-sections with the polygon, including sparse straight
    # edges. An isolated outlier should not reverse the inferred direction.
    following = np.roll(along, -1)
    dv = np.roll(across, -1) - across
    length = np.ptp(along)
    widths = []
    for x in along.min() + length * np.linspace(0.04, 0.96, 25):
        cross = (along <= x) != (following <= x)
        u = (x - along[cross]) / (following[cross] - along[cross])
        hits = across[cross] + u * dv[cross]
        widths.append(np.ptp(hits) if len(hits) > 1 else 0)

    def bulk(end):
        return 0.65 * np.mean(end) + 0.35 * np.percentile(end, 85)

    difference = bulk(widths[-9:]) - bulk(widths[:9])
    if abs(difference) < 0.001:
        # A symmetric silhouette carries little direction information.
        # Favor a short turn over a reversal driven by submillimeter noise.
        return axis if axis[0] <= 0 else -axis
    return axis if difference > 0 else -axis


def slots(objects, length=0.164, depth=0.135, rim=0.105):
    """Return (piece, lateral center, support height) in placement order.

    Give each piece its own floor lane when possible. Otherwise place a
    narrow item on a larger footprint, keeping both tiers below the rim.
    """
    gap = 0.002
    pieces = sorted(
        (a for a in objects if a.l <= length - 0.002 and a.h < rim - gap),
        key=lambda a: -a.w,
    )

    def lanes(row):
        used = sum(a.w for a in row)
        if used + gap * (len(row) + 1) > depth:
            return []
        space = (depth - used) / (len(row) + 1)
        cursor = -depth / 2 + space
        layout = []
        for a in row:
            layout.append((a, cursor + a.w / 2, 0.0))
            cursor += a.w + space
        return layout

    best = []
    for n in range(len(pieces), 0, -1):
        for order in permutations(pieces):
            floor = lanes(order[:n])
            if not floor:
                continue
            layout = floor.copy()
            for upper, (lower, y, _) in zip(order[n:], floor):
                if (
                    upper.w + gap <= lower.w
                    and upper.l <= lower.l + 0.012
                    and upper.h + lower.h + gap < rim
                ):
                    layout.append((upper, y, lower.h))
            if len(layout) > len(best):
                best = layout
                if len(best) == len(pieces):
                    return best
    return best


def pack(c, items):
    """Build directed jobs in the measured carton frame."""
    from .skills import Job

    box = locate_box(c, items)
    if box is None:
        return []
    center, u, v = box
    jobs = []
    for a, y, z in slots(contents(c, items, box)):
        front = front_axis(c, a)
        turn = unwrap(
            np.arctan2(-u[1], -u[0]), np.arctan2(front[1], front[0])
        ) - np.arctan2(front[1], front[0])
        # Account for an off-center shaft grasp after the directed turn.
        points = c.xy(a.contour[:, 0], a.h * 0.57)
        offset = a.xy - cv2.minAreaRect(points.astype("f"))[0]
        ct, st = np.cos(turn), np.sin(turn)
        dst = center + y * v + np.array([[ct, -st], [st, ct]]) @ offset
        jobs.append(Job(a, dst, z + 0.005, "pack", turn, clearance=0.22))
    return jobs


def rim_pose(c):
    """Fit the opening in 3D. Flap edges and the floor have different parallax."""
    from scipy.optimize import minimize

    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return
    segments = segments.reshape(-1, 2, 2)
    segments = segments[np.linalg.norm(np.diff(segments, axis=1)[:, 0], axis=1) > 32]
    if not len(segments):
        return
    # A long visible edge may be a side of the opening, the lower front
    # seam, or one of the two raised flaps. Vote from both ends and the middle.
    seeds = []
    for z, x, y in (
        (0.095, 0.096, 0),
        (0.095, 0, 0.085),
        (0, 0, -0.085),
        (0.180, 0.148, 0),
    ):
        pts = c.xy(segments, z)
        d = pts[:, 1] - pts[:, 0]
        angle = (np.arctan2(d[:, 1], d[:, 0]) + (0 if x else pi / 2)) % pi - pi / 2
        for p, yaw in zip(pts, angle):
            if abs(yaw) > 0.55 or np.linalg.norm(p[1] - p[0]) > 0.245:
                continue
            u = np.array([np.cos(yaw), np.sin(yaw)])
            v = u[::-1] * [-1, 1]
            for sign in (-1, 1):
                center = p.mean(0) - sign * (x * u + y * v)
                if abs(center[0]) < 0.37 and -0.09 < center[1] < 0.17:
                    seeds.append([*center, yaw, 0.096, 0.085, 0.095, 0.148, 0.180])
    if not seeds:
        return
    edge = cv2.Canny(gray, 14, 32)
    edge[c.robot_mask_head() > 0] = 0
    # In dense patterns every projected line is close to an edge. Retain
    # edges with a smooth region (cardboard) on at least one side.
    density = cv2.blur(edge, (17, 17))
    dense = np.median(density[edge > 0]) > 46 if edge.any() else False
    if dense:
        raw = edge.copy()
        edge[density > 55] = 0
    dist = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 5)
    t = np.linspace(-0.94, 0.94, 19)
    # Each row describes a segment as a fraction of width, depth and height.
    # The raised flaps share the rim hinge and extend outwards.
    segments = np.array(
        [
            [[-1, -1, 1], [1, -1, 1]],
            [[-1, 1, 1], [1, 1, 1]],
            [[-1, -1, 1], [-1, 1, 1]],
            [[1, -1, 1], [1, 1, 1]],
            [[-1, -1, 0], [1, -1, 0]],
            [[-1, -1, 0], [-1, -1, 1]],
            [[1, -1, 0], [1, -1, 1]],
            [[-2, -1, 2], [-2, 1, 2]],
            [[2, -1, 2], [2, 1, 2]],
            [[-1, -1, 1], [-2, -1, 2]],
            [[1, -1, 1], [2, -1, 2]],
            [[-1, 1, 1], [-2, 1, 2]],
            [[1, 1, 1], [2, 1, 2]],
        ]
    )

    def error(params, scale):
        cx, cy, yaw, w, h, z, f, g = np.atleast_2d(params).T[..., None, None]
        i, j, k = segments.T
        i, j, k = i.T, j.T, k.T
        x = np.where(abs(i) == 2, np.sign(i) * f, i * w)
        y = j * h
        ct, st = np.cos(yaw), np.sin(yaw)
        corners = np.stack(
            [
                cx + ct * x - st * y,
                cy + st * x + ct * y,
                c.z + np.where(k == 2, g, k * z),
            ],
            -1,
        )
        lines = corners[:, :, 0, None, :] * (0.5 - 0.5 * t[:, None]) + corners[
            :, :, 1, None, :
        ] * (0.5 + 0.5 * t[:, None])
        uv = c.project(lines).reshape(len(lines), -1, 2).astype("f")
        d = cv2.remap(
            dist,
            uv,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=30,
        )
        return np.mean(d * d / (scale * scale + d * d), axis=1)

    seeds = np.array(seeds)
    # Repeated table features can support a single strong edge. Prefer
    # poses independently proposed by several different carton seams.
    from scipy.spatial import cKDTree

    normalized = seeds[:, :3] / [0.025, 0.025, 0.16]
    votes = cKDTree(normalized).query_ball_point(normalized, 1, return_length=True)
    fit = seeds[np.argmin(error(seeds, 4) + 0.13 * np.maximum(0, 3 - votes))]
    for scale in (4, 1.6):
        base = fit.copy()
        step = np.array([0.005, 0.005, 0.06, 0.002, 0.002, 0.003, 0.003, 0.003])

        def objective(dx, base=base, step=step, scale=scale):
            trial = base + dx * step
            return float(error(trial, scale)[0]) + 0.003 * np.sum(
                ((trial[3:] - seeds[0, 3:]) / step[3:]) ** 2
            )

        result = minimize(
            objective,
            np.zeros(8),
            method="Powell",
            options={"maxiter": 6, "xtol": 0.03, "ftol": 0.001},
        )
        fit = base + step * result.x
    residual = error(fit, 2.5)[0]
    if dense and residual > 0.41:
        # A seam bordering coarse grain can be suppressed along its
        # full length. Validate the same fit against less eroded edges,
        # without letting the extra texture vote for a new position.
        raw[density > 70] = 0
        dist = cv2.distanceTransform(255 - raw, cv2.DIST_L2, 5)
        if error(fit, 2.5)[0] >= 0.26:
            return
    elif not dense and residual > 0.34:
        return
    u = np.array([np.cos(fit[2]), np.sin(fit[2])])
    return fit[:2], u, u[::-1] * [-1, 1]


def _pose(c, side, xy, height, angle):
    """Smallest radial tilt that permits this signed finger orientation."""
    from .arm import R_downward, solve_ik

    delta = xy - c.robot[side][0][:2]
    az = np.arctan2(delta[1], delta[0])
    tilt = np.arange(0, 1.01, 0.035)
    reach = np.hypot(
        np.linalg.norm(delta) - 0.02 - 0.2417 * np.sin(tilt),
        height - 0.1005 + 0.2417 * np.cos(tilt),
    )
    for t in tilt[reach < 0.505][:4]:
        q = solve_ik(
            c.robot[side], [*xy, c.z + height], R_downward(angle, t, az), iterations=0
        )
        if q is not None:
            return q, t


def _flap_risk(c, side, path, box):
    """Penalize wrist or camera intrusion into the inclined cardboard ends."""
    from .arm import WRIST_CAM_IN_EE, chain
    from .eyes import CORNERS

    center, u, v = box
    shell = np.vstack(
        (
            WRIST_CAM_IN_EE + CORNERS * [0.018, 0.048, 0.016],
            [0.045, 0, 0] + CORNERS * [0.048, 0.054, 0.034],
        )
    )
    points = []
    for q in path:
        p, r = chain(q, c.robot[side])[-1]
        points.append(p + shell @ r.T)
    points = np.vstack(points)
    rel = points[:, :2] - center
    height = points[:, 2] - c.z
    span = 0.097 + np.clip((height - 0.095) * 0.61, 0, 0.054)
    gap = np.maximum.reduce([abs(rel @ u) - span, abs(rel @ v) - 0.086, height - 0.18])
    return 60 * max(0.022 - gap.min(), 0)


def _path(c, side, job, initial, retry, box=None, loaded=None):
    """Preflight both roll branches and the entire loaded arc before pickup."""
    from .arm import TIP, chain

    role = job.pack_role
    a = job.obj
    p = a.xy
    d = job.dst
    stage = job.mode == "relay"
    grip = {"shoe": 0.016, "car": 0.012, "hammer": 0.009, "brush": 0.009}[
        role
    ] - 0.0015 * min(retry, 2)
    if role == "hammer" and a.l > 0.18 and job.mode == "relay":
        grip = min(grip, 0.0075)
    if role == "shoe" and (
        (
            (max(a.color) > 150 or a.color[0] > 125)
            and job.mode == "pack"
            and np.ptp(a.color) > 32
        )
        or (
            stage
            and (
                a.l > 0.215
                or max(a.color) < 55
                or (
                    a.color[0] > 150 and a.color[0] > 2 * max(a.color[1:]) and a.w < 0.1
                )
            )
        )
    ):
        # On a low-top the collar is higher than the thin toe.
        # Include the sole between the pads.
        grip -= 0.004
    # Lower tools just inside the rim before opening. A high release
    # lets a long shaft bounce off the curved shoe and turn sideways.
    land = grip + 0.005 if stage else (0.092 if role in ("hammer", "brush") else 0.103)
    if role == "car" and not stage:
        # Keep the wheels below the lip before opening. Unlike a shoe
        # the rigid chassis can bounce off the wall or roll off a support.
        land = 0.070
    height = 0.285
    best = None
    for yaw in (a.jaw, a.jaw + pi):
        path = []
        for point, z, angle in (
            (p, height, yaw),
            (p, 0.115, yaw),
            (p, grip + 0.027, yaw),
            (p, grip, yaw),
            (d, height, yaw + job.turn),
            (d, land + 0.045, yaw + job.turn),
            (d, land, yaw + job.turn),
        ):
            pose = _pose(c, side, point, z, angle)
            if pose is None:
                break
            path.append(pose)
        if len(path) != 7:
            continue
        q, tilts = zip(*path)
        if loaded is not None and np.max(abs(q[0] - loaded)) > 0.01:
            continue
        if (
            max(abs(np.diff([t[5] for t in q[:4]]))) > pi
            or max(abs(np.diff([t[5] for t in q[4:]]))) > pi
        ):
            continue
        # Along the sweep an elbow arc can lower a corner onto a raised flap.
        for frac in np.linspace(0, 1, 15):
            x, R = chain(q[0] + frac * (q[4] - q[0]), c.robot[side])[-1]
            if x[2] + TIP * R[2, 0] - c.z < 0.25:
                break
        else:
            cost = (
                2.5 * tilts[3]
                + 1.7 * tilts[6]
                + 0.15 * (tilts[0] + tilts[4])
                + 0.026 * abs(q[0][5] - initial[5])
                + 0.055 * abs(q[0][5] - q[4][5])
            )
            if box is not None:
                risk, q = _approach(c, side, p, yaw, grip, q, box)
                cost += risk
            if best is None or cost < best[0]:
                best = cost, q
    return best


def _route(agent, job, others, retry, box=None):
    """Favor upright grasps. Use an unoccupied central handoff for long reaches."""
    from .skills import arms

    c = agent.camera
    a = job.obj
    first = arms(c, a.xy, a.xy)[0]
    last = arms(c, job.dst, job.dst)[0]
    paths = []
    for side in c.robot:
        path = _path(c, side, job, agent.joints(side), retry, box)
        if path is not None:
            score, q = path
            paths.append((score, [(side, job, q)]))
    # Avoid combining a long cross-body reach with a large shoe turn.
    # Near the staging strip a short translation without yaw keeps
    # the shoe from rolling into neighboring tools.
    near_stage = job.pack_role == "shoe" and a.xy[1] < -0.19 and abs(a.xy[0]) < 0.22
    if first != last and (
        job.pack_role == "shoe" or not paths or min(s for s, _ in paths) > 0.60
    ):
        for x in (0.0, -0.07, 0.07, -0.108, 0.108, -0.143, 0.143):
            if abs(x) > 0.12 and paths and min(s for s, _ in paths) < 0.8:
                continue
            p = np.array([x, -0.343 if near_stage else -0.315])
            if min((np.linalg.norm(p - b.obj.xy) for b in others), default=0.4) < 0.159:
                continue
            if np.linalg.norm(p - job.dst) < 0.245:
                continue
            stage = replace(
                job, mode="relay", dst=p, turn=0 if near_stage else job.turn / 2
            )
            finish = replace(
                job,
                obj=replace(a, xy=p, jaw=a.jaw + stage.turn),
                turn=job.turn - stage.turn,
            )
            s = _path(c, first, stage, agent.joints(first), retry, box)
            t = _path(c, last, finish, agent.joints(last), 0)
            if s and t:
                cost = s[0] + t[0] + 0.14
                if near_stage:
                    cost += 0.35 * np.linalg.norm(a.xy - p) - 0.23
                paths.append((cost, [(first, stage, s[1]), (last, finish, t[1])]))
    return min(paths, key=lambda x: x[0])[1] if paths else []


def _shift_grasp(job, distance):
    """Slide along the handle and rotate the same offset into the drop frame."""
    from .skills import direction

    angle = job.obj.jaw + pi / 2
    target = direction(angle + job.turn)
    distance *= np.sign(target[0])
    return replace(
        job,
        obj=replace(job.obj, xy=job.obj.xy + distance * direction(angle)),
        dst=job.dst + distance * target,
    )


def _move_piece(agent, side, job, q, box=None):
    from .motion import move

    role = job.pack_role
    g = {"shoe": 1.0, "car": 0.94, "hammer": 0.52, "brush": 0.56}[role]
    yield from agent.switch(side)

    def step(label, i, opening, speed=0.09, stay=1, minimum=1):
        return move(label, side, q[i], opening, speed, stay, minimum)

    yield step("over pickup", 0, g, 0.168)
    yield step("hover", 1, g, 0.104)
    yield step("descend", 2, g, 0.073, 1, 4)
    yield step("touch", 3, g, 0.040, 2, 4)
    yield step("pinch", 3, 0, 0.04, 5, 5)
    if role == "hammer":
        yield None
    yield step("raise", 2, 0, 0.04, 0, 5)
    yield step("lift", 1, 0, 0.055, 1, 5)
    yield None
    initial = agent.aperture(side)
    if role == "hammer" and initial <= 0.04:
        # A thin shaft may pass below the pads. Retry lower on a different
        # cross-section, preserving the roll branch and the landing lane.
        retry = _shift_grasp(job, 0.029) if job.mode == "pack" else job
        plan = _path(agent.camera, side, retry, q[0], 1, box)
        if plan is not None and max(abs(plan[1][1] - q[1])) < 0.5:
            q = plan[1]
            job = retry
            yield step("miss", 1, g, 0.08, 2)
            yield step("descend", 2, g, 0.066, 1, 5)
            yield step("touch", 3, g, 0.034, 3, 6)
            yield step("pinch", 3, 0, 0.04, 6, 6)
            yield step("raise", 2, 0, 0.032, 1, 6)
            yield step("lift", 1, 0, 0.055, 1, 5)
            yield None
            initial = agent.aperture(side)
    yield step("lift", 0, 0, 0.072, 1, 6)
    if initial > 0.04:
        if (
            job.mode == "pack"
            and box is not None
            and _flap_risk(agent.camera, side, q[1:4], box) > 0.25
        ):
            # The pickup itself can push the carton away. Look again at
            # full lift, before swinging the load across the opening.
            yield None
            fresh = rim_pose(agent.camera)
            if fresh is not None and 0.010 < np.linalg.norm(fresh[0] - box[0]) < 0.16:
                revised = _retarget(job, box, fresh)
                updated = _path(agent.camera, side, revised, q[0], 0, loaded=q[0])
                if updated:
                    q = updated[1]
                    job = revised
        # Smoothstep peak acceleration is 6 * travel / duration**2.
        # A small joint displacement can still sweep a full arm span.
        distance = np.linalg.norm(job.dst - job.obj.xy)
        minimum = max(12, int(35 * np.sqrt(distance)))
        speed = 0.078 if role == "brush" else 0.061
        # With little purchase on a narrow shaft, limit acceleration
        # even for short transfers with a large change in wrist tilt.
        if (
            role == "shoe"
            or (role == "hammer" and initial < 0.082)
            or (role == "brush" and initial < 0.15)
        ):
            speed = 0.047
            minimum = max(minimum, 28)
            if (
                role == "shoe"
                and initial < 0.48
                and (job.mode == "relay" or distance > 0.38)
            ):
                # Limited contact on a thin upper needs a gentler
                # acceleration out of the first lift.
                minimum = max(minimum, 38)
                speed = 0.039
        yield step("carry", 4, 0, speed, 2, minimum)
        yield None
    held = agent.aperture(side) if initial > 0.04 else initial
    print(
        "grasp", agent.frames, role, side, job.mode, round(initial, 3), round(held, 3)
    )
    if min(initial, held) <= 0.04:
        yield step("miss", 0 if initial <= 0.04 else 4, 1.0, 0.085, 2)
        return False
    yield step("approach landing", 5, 0, 0.051, 1, 5)
    yield step("land", 6, 0, 0.037, 3, 5)
    # Open only to the available lane margin under the lip.
    release = g if job.mode == "relay" else min(g, 0.93)
    if role == "car" and job.mode == "pack":
        release = 0.79
    yield step("release", 6, release, 0.04, 4, 5)
    yield step("withdraw", 5, release, 0.056, 0, 4)
    yield step("withdraw", 4, g, 0.098, 1, 6)
    return held


def _body_front(c, a, role):
    """Find the heel opening or the longer uninterrupted hood strip."""
    from .skills import direction

    d = direction(a.jaw)
    axis = direction(a.jaw + pi / 2)
    t = np.linspace(-0.5, 0.5, 81)
    xy = (
        a.xy
        + t[:, None, None] * axis * a.l
        + np.linspace(-0.012, 0.012, 23)[:, None] * d
    )
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + a.h * 0.74)]))
    rgb = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype("f")
    lum = rgb.mean(2)
    if role == "shoe":
        if a.color[0] > 3 * max(a.color[1:]):
            # A deep red collar can be brighter than the shaded toe.
            # Look for uninterrupted fabric at the two ends.
            section = np.linspace(-0.094, 0.094, 47)
            xy = (
                a.xy
                + section[:, None, None] * axis
                + np.linspace(-0.026, 0.026, 27)[:, None] * d
            )
            uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.022)]))
            outer = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype("f")
            red = outer[:, :, 0] - outer[:, :, 1]
            ends = [red[section * s > 0.055].mean() for s in (-1, 1)]
            if abs(ends[1] - ends[0]) > 25:
                return axis * np.sign(ends[1] - ends[0])
        if max(a.color) < 40:
            # White toe caps on two-tone sneakers are broader and
            # farther from the center than the narrow collar lining.
            toe = [
                np.percentile(lum[(s * t > 0.23) & (s * t < 0.38)], 60) for s in (-1, 1)
            ]
            if max(toe) > 110 and abs(toe[0] - toe[1]) > 70:
                return axis * np.sign(toe[1] - toe[0])
        # The dark opening sits inboard of the heel. Compare with both
        # sides of the collar so black toe caps don't dominate.
        if np.median(lum) < 24 and np.percentile(lum[abs(t) < 0.4], 90) < 80:
            lining = [
                np.percentile(lum[(s * t > 0.19) & (s * t < 0.435)], 85)
                for s in (-1, 1)
            ]
            if max(lining) < 45:
                # Without a light lining, the cavity is darker than
                # the laces. Sample inboard to exclude the outsole.
                inner = [
                    np.median(lum[(s * t > 0.08) & (s * t < 0.25)]) for s in (-1, 1)
                ]
                if min(inner) < 10 and abs(inner[0] - inner[1]) > 14:
                    return axis * np.sign(inner[1] - inner[0])
            if abs(lining[0] - lining[1]) > 8:
                return axis * np.sign(lining[0] - lining[1])
        strip = np.percentile(lum, 30, axis=1)
        scores = []
        for s in (-1, 1):
            idx = (s * t > 0.135) & (s * t < 0.346)
            scores.append(np.percentile(strip[idx], 25))
        if abs(scores[1] - scores[0]) > 5:
            return axis * np.sign(scores[1] - scores[0])
    else:
        if np.median(lum[abs(t) < 0.1]) > 90:
            # On a striped coupe the center line lies between two dark
            # bands. They extend farther along the hood than the trunk.
            along = np.linspace(-0.075, 0.075, 61)
            pts = (
                a.xy
                + along[:, None, None] * axis
                + np.linspace(-0.026, 0.026, 27)[:, None] * d
            )
            uv = c.project(np.dstack([pts, np.full(pts.shape[:2], c.z + 0.034)]))
            panel = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).mean(2)
            bands = panel[:, 5:-5] - np.maximum(panel[:, :-10], panel[:, 10:])
            marks = bands.max(1) > 39
            spans = [marks[s * along > 0.026].sum() for s in (-1, 1)]
            if min(spans) >= 4 and max(spans) >= 12 and abs(spans[1] - spans[0]) >= 5:
                return axis * np.sign(spans[1] - spans[0])
        # A silver coupe has a dark cabin and a transverse slot in the
        # trunk. Check both sides of the slot to reject a table edge.
        if np.median(lum[abs(t) < 0.12]) < 55 and np.median(lum[abs(t) > 0.31]) > 85:
            offsets = np.arange(0.039, 0.073, 0.001)
            strip = (
                offsets[:, None, None] * axis
                + np.linspace(-0.016, 0.016, 19)[:, None] * d
            )
            slots = []
            for s in (-1, 1):
                uv = c.project(
                    np.dstack([a.xy + s * strip, np.full(strip.shape[:2], c.z + 0.028)])
                )
                profile = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).mean(
                    (1, 2)
                )
                slots.append(
                    np.max(np.minimum(profile[:-10], profile[10:]) - profile[5:-5])
                )
            if max(slots) > 45 and abs(slots[0] - slots[1]) > 30:
                return axis * np.sign(slots[0] - slots[1])
        # A white roof with dark bodywork at each end sits behind the hood.
        # Measure the offset in the table frame at roof height to avoid
        # displacing it toward the far side of the camera.
        roof_uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.037)]))
        roof = cv2.remap(c.rgb, roof_uv.astype("f"), None, cv2.INTER_LINEAR)
        white = (roof.min(2) > 195).mean(1)
        inner = abs(t) < 0.31
        bright = white * inner
        if bright.sum() > 9 and np.median(lum[abs(t) > 0.31]) < 145:
            offset = np.average(t, weights=bright)
            if abs(offset) > 0.032:
                return -np.sign(offset) * axis
        if 55 < a.color[0] < 115 and max(a.color[1:]) < 32:
            # The rear glass extends farther from the center than the
            # windshield. Ignore the equally red tabletop past the bumpers.
            glass = np.median(rgb[:, :, 0] - rgb[:, :, 1], axis=1) < -10
            spans = [
                np.count_nonzero(glass & (s * t > 0.16) & (s * t < 0.36))
                for s in (-1, 1)
            ]
            if abs(spans[0] - spans[1]) > 4:
                return axis * np.sign(spans[0] - spans[1])
        if np.median(lum) < 50:
            # A black truck has a bright grille and windshield on one
            # end and a nearly uniform bed on the other.
            glass = [lum[(s * t > 0.04) & (s * t < 0.42)].mean() for s in (-1, 1)]
            if abs(glass[1] - glass[0]) > 15:
                return axis * np.sign(glass[1] - glass[0])
            peaks = [
                lum[(s * t > 0.06) & (s * t < 0.35)].mean(1).max() for s in (-1, 1)
            ]
            if abs(peaks[1] - peaks[0]) > 45:
                return axis * np.sign(peaks[1] - peaks[0])
        # Red paint and tinted glass can have equal luminance.
        red = rgb[:, :, 0] - rgb[:, :, 1]
        if (
            a.color[0] > a.color[2] + 65
            and a.color[0] > a.color[1] + 25
            and np.percentile(red, 15) < 0
        ):
            # Compare *area* of paint past the windshield and rear glass.
            # A thin, saturated spoiler can dominate average color.
            outer = np.linspace(-0.08, 0.08, 81)
            xy = (
                a.xy
                + outer[:, None, None] * axis
                + np.linspace(-0.012, 0.012, 23)[:, None] * d
            )
            uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + a.h * 0.74)]))
            ends = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype("f")
            paint = (ends[:, :, 0] - ends[:, :, 1] > 25) & (ends[:, :, 0] > 115)
            region = abs(outer) > 0.042
            if region.any():
                area = [paint[region & (s * t > 0)].mean() for s in (-1, 1)]
                if abs(area[0] - area[1]) > 0.20:
                    return axis * np.sign(area[1] - area[0])
        if np.median(red) > 38 or a.color[0] - a.color[1] > 28:
            hood = [red[(s * t > 0.16) & (s * t < 0.37)].mean() for s in (-1, 1)]
            if abs(hood[1] - hood[0]) > 14:
                return axis * np.sign(hood[1] - hood[0])
        # On a bright tinted table the windshield can be lighter than
        # the hood. Look for the paint right beyond the glass.
        if np.percentile(red[abs(t) < 0.10], 80) > 40:
            tips = [red[(s * t > 0.30) & (s * t < 0.415)].mean() for s in (-1, 1)]
            if abs(tips[1] - tips[0]) > 16:
                return axis * np.sign(tips[1] - tips[0])
    return None


def _inventory(c, box, prior):
    from .skills import _pack_job, direction

    jobs = {}
    center, u, v = box
    found = _match(c, box, prior)
    # A long reflection can extend a compact car into the shoe length
    # range. Check for an independent heel and sole before picking it.
    if not prior and "car" not in found and "shoe" in found:
        a, _ = found["shoe"]
        if a.l < 0.198 and a.w < 0.095:
            heel = _heel(c, box, [obj.xy for obj, _ in found.values()])
            if heel is not None:
                found["car"] = replace(a, h=0.034), None
                found["shoe"] = heel
    claw = _claw(c, box)
    if claw is not None and (
        "hammer" not in found
        or np.linalg.norm(claw[0].xy - found["hammer"][0].xy) > 0.030
        or (
            found["hammer"][1] is not None
            and found["hammer"][1]
            * claw[1]
            * np.cos(found["hammer"][0].jaw - claw[0].jaw)
            < 0
        )
        or found["hammer"][0].solid < 0.34
        or (
            "brush" in found
            and np.linalg.norm(found["brush"][0].xy - found["hammer"][0].xy) < 0.08
        )
        or abs(found["hammer"][0].xy[0]) > 0.4
        or found["hammer"][0].xy[1] < -0.28
    ):
        found["hammer"] = claw
    if "shoe" not in found:
        upper = _upper(c, None, box=box)
        if upper is not None and all(
            np.linalg.norm(upper.xy - a.xy) > 0.066 for a, _ in found.values()
        ):
            found["shoe"] = upper, None
    if "shoe" not in found:
        shoe = _heel(c, box, [a.xy for k, (a, _) in found.items() if k != "brush"])
        if shoe is not None:
            found["shoe"] = shoe
            if (
                "brush" in found
                and np.linalg.norm(shoe[0].xy - found["brush"][0].xy) < 0.061
            ):
                del found["brush"]
    brush = found.get("brush")
    # When a pale brush jumps between distant surface features, check
    # its orientation against the shadow of the cylindrical grip.
    if (
        brush
        and "brush" in prior
        and np.linalg.norm(brush[0].xy - prior["brush"].obj.xy) > 0.08
        and min(brush[0].color) > 120
    ):
        ridge = _ridge(c, box, [a.xy for k, (a, _) in found.items() if k != "brush"])
        if ridge is not None:
            shaft, sign = ridge
            alignment = np.cos(shaft.jaw - brush[0].jaw)
            if np.linalg.norm(shaft.xy - brush[0].xy) < 0.046 and abs(alignment) > 0.98:
                found["brush"] = brush[0], sign * np.sign(alignment)
    suspect = (
        not brush
        or brush[0].l < 0.12
        or (brush[0].xy[1] < -0.296 and brush[0].w < 0.019)
        or (
            abs((brush[0].xy - center) @ v) < 0.123
            and abs((brush[0].xy - center) @ u) < 0.055
            and abs(direction(brush[0].jaw) @ v) > 0.96
        )
        or (
            "hammer" in found
            and np.linalg.norm(brush[0].xy - found["hammer"][0].xy) < 0.068
        )
        or np.all(abs(np.stack(box[1:]) @ (brush[0].xy - center)) < [0.149, 0.098])
    )
    if suspect:
        taken = [a.xy for k, (a, _) in found.items() if k != "brush"]
        handle = _white_handle(c, box, taken)
        # A short shadow edge may be centered at one tip rather than
        # midway along the grip. Compare the edge after smoothing.
        if handle is None or (brush and brush[0].l < 0.12):
            smooth = _white_handle(c, box, taken, smooth=True)
            if smooth is not None and (
                handle is None
                or np.linalg.norm(smooth[0].xy - brush[0].xy)
                < np.linalg.norm(handle[0].xy - brush[0].xy)
            ):
                handle = smooth
        if handle is None:
            handle = _ridge(c, box, taken)
        if handle is not None:
            a, sign = handle
            axis = sign * direction(a.jaw + pi / 2)
            if brush and brush[0].l < 0.115:
                # A ridge can end at the flat base of the grip. A short
                # parallel silhouette gives the midpoint of that grip.
                delta = brush[0].xy - a.xy
                if (
                    0.031 < delta @ axis < 0.061
                    and abs(delta @ direction(a.jaw)) < 0.012
                    and abs(direction(brush[0].jaw) @ axis) < 0.18
                ):
                    a = replace(a, xy=brush[0].xy)
            # The stem extends about 6 cm beyond one end of the handle.
            # A shadow fit centers the grip, not the whole toothbrush.
            found["brush"] = replace(a, xy=a.xy + 0.024 * axis), sign
    if "brush" in found:
        a, sign = found["brush"]
        if min(a.color) > 105 and a.l > 0.14:
            # On a pale surface the grip blends into its shadow. A
            # thin white stem remains brighter than the table on both
            # sides, while the translucent grip has little contrast.
            normal = direction(a.jaw)
            axis = direction(a.jaw + pi / 2)
            offsets = np.linspace(-0.038, 0.038, 39)
            ends = np.r_[-0.073:-0.044:12j, 0.044:0.073:12j]
            xy = a.xy + ends[:, None, None] * axis + offsets[:, None] * normal
            uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.011)]))
            patch = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype("f")
            light = patch.min(2)
            sides = np.stack((light[:, :4].mean(1), light[:, -4:].mean(1)))
            if np.median(sides) > 171:
                contrast = light[:, 11:28].max(1) - sides.max(0)
                tips = [np.median(contrast[ends * s > 0]) for s in (-1, 1)]
                if max(tips) > 12 and min(tips) < 7 and abs(tips[1] - tips[0]) > 13:
                    found["brush"] = a, np.sign(tips[1] - tips[0])
    for name, (a, sign) in found.items():
        y = {"shoe": -0.033, "car": 0.033, "hammer": -0.025, "brush": 0.021}[name]
        if name == "shoe" and a.color[1] > max(a.color[0], a.color[2] + 40):
            upper = _upper(c, a, 0.032)
            if abs(upper.jaw - a.jaw) > 0.09:
                a = replace(a, xy=0.5 * (a.xy + upper.xy), jaw=upper.jaw)
        elif name == "shoe" and a.w > 0.10 and min(a.color[1:]) > a.color[0] + 15:
            a = _upper(c, a, 0.032)
        if name in ("brush", "hammer"):
            front = direction(a.jaw + pi / 2) * sign if sign else None
        else:
            front = (
                direction(a.jaw + pi / 2) * sign if sign else _body_front(c, a, name)
            )
        job = _pack_job(c, a, box, y, 0, 0.285, name)
        if front is not None:
            job.turn = unwrap(
                np.arctan2(-u[1], -u[0]) - np.arctan2(front[1], front[0]), 0
            )
        job.dst = center + y * v
        if name == "hammer" and front is not None:
            # The narrow claw hammer rolls down the slope of a shoe.
            # Center its shaft closer to the gap between the two bodies.
            if a.l < 0.17:
                job.dst += 0.015 * v
            # The bare shaft tapers toward the head. Shift toward the head
            # for balance and transfer the same offset to the release.
            offset = 0.017 if a.l < 0.18 else 0.006
            job = _shift_grasp(job, -offset)
            if a.l > 0.18:
                # The rubber handle projects farther past the center of
                # the grip than the metal end past the crossbar.
                job.dst -= 0.005 * u
        jobs[name] = job
    return jobs


def _retarget(job, old, new):
    """Move both the reserved lane and the object's front with the carton."""
    local = np.stack(old[1:]) @ (job.dst - old[0])
    yaw = np.arctan2(new[1] @ old[2], new[1] @ old[1])
    return replace(job, dst=new[0] + local @ np.stack(new[1:]), turn=job.turn + yaw)


def run(agent, box):
    """Observe a new scene between placements. A loose object keeps its lane."""
    from .motion import clear_view

    c = agent.camera
    initial = None
    prior = {}
    tried = dict.fromkeys(("shoe", "car", "hammer", "brush"), 0)
    done = set()
    blocked = set()
    while agent.frames < 1180:
        jobs = _inventory(c, box, prior)
        # Removing the car changes the table median. Keep an untried
        # source through a lost detection or a change in classification.
        for key, old in prior.items():
            if tried[key]:
                continue
            # A bare brush handle loses its directional cue when
            # the bristles disappear against the background.
            if key == "brush" and key in jobs and old.obj.l > 0.15:
                new = jobs[key].obj
                distance = np.linalg.norm(old.obj.xy - new.xy)
                if (new.l < 0.135 and distance < 0.045) or (
                    distance < 0.02
                    and np.cos(old.turn - jobs[key].turn) < -0.96
                    and old.obj.l >= new.l
                ):
                    jobs[key] = old
                    continue
            near = [
                j for j in jobs.values() if np.linalg.norm(j.obj.xy - old.obj.xy) < 0.04
            ]
            if key not in jobs or (
                near and np.linalg.norm(jobs[key].obj.xy - old.obj.xy) > 0.055
            ):
                jobs[key] = old
        if initial is None:
            initial = f"box {np.round([*box[0], box[1][1]], 3)} " + " ".join(
                f"{n} {j.obj.xy[0]:.3f},{j.obj.xy[1]:.3f} {np.degrees(j.obj.jaw):.0f}/{np.degrees(j.turn):.0f}"
                for n, j in jobs.items()
            )
            print(initial)
        prior.update(jobs)
        candidates = [
            k for k in jobs if tried[k] < 3 and k not in done and k not in blocked
        ]
        if not candidates:
            break
        role = min(candidates, key=lambda k: (tried[k], list(tried).index(k)))
        current = jobs[role]
        if role == "hammer" and tried[role]:
            # On a tapered shaft, retry on a different cross-section.
            current = _shift_grasp(current, 0.029 if tried[role] == 1 else -0.012)
        route = _route(agent, current, jobs.values(), tried[role], box)
        if not route:
            # Another payload may be blocking the only handoff site.
            # Defer without consuming any physical grasp attempts.
            blocked.add(role)
            continue
        tried[role] += 1
        blocked.clear()
        held = None
        for leg, (side, job, path) in enumerate(route):
            if leg:
                # A handoff is an opportunity to see whether the first arm
                # brushed a flap. The old drop point may now be outside.
                for reset in agent.switch(side):
                    yield replace(reset, speed=0.140)
                yield None
                fresh = rim_pose(agent.camera)
                moved = fresh is not None and (
                    np.linalg.norm(fresh[0] - box[0]) > 0.008
                    or fresh[1] @ box[1] < 0.995
                )
                if moved:
                    job = _retarget(job, box, fresh)
                    box = fresh
                a = job.obj
                if role == "brush" and held and held < 0.10:
                    # The first arm caught the stem. Move the second
                    # contact onto the wider handle before closing.
                    handle = _shift_grasp(job, 0.034)
                    job = replace(
                        handle,
                        obj=_shaft(agent.camera, handle.obj),
                        dst=_shift_grasp(job, 0.012).dst,
                    )
                    moved = True
                if role == "hammer":
                    shaft = _shaft(agent.camera, a)
                    if shaft is not a:
                        job = replace(job, obj=shaft, turn=job.turn + a.jaw - shaft.jaw)
                        moved = True
                if role in ("shoe", "car"):
                    actual = _staged_body(c, agent.camera, a)
                    if (
                        actual is a
                        and role == "shoe"
                        and a.color[1] > max(a.color[0], a.color[2] + 40)
                    ):
                        actual = _upper(agent.camera, a, 0.075)
                    if (
                        np.linalg.norm(a.xy - actual.xy) > 0.009
                        or abs(a.jaw - actual.jaw) > 0.22
                    ):
                        job = replace(
                            job, obj=actual, turn=job.turn + a.jaw - actual.jaw
                        )
                        moved = True
                if moved:
                    updated = _path(agent.camera, side, job, agent.joints(side), 0, box)
                    if updated is None:
                        break
                    path = updated[1]
            held = yield from _move_piece(agent, side, job, path, box)
            if not held:
                # A slipping body can still arrive at the handoff site.
                # Check the site before giving up its reserved lane.
                if job.mode != "relay" or role not in ("shoe", "car"):
                    break
                yield replace(clear_view(agent), speed=0.154)
                yield None
                agent.last = None
                expected = route[leg + 1][1].obj
                if _staged_body(c, agent.camera, expected, verify=True) is None:
                    break
        else:
            done.add(role)
        yield replace(clear_view(agent), speed=0.154)
        yield None
        agent.last = None
        if agent.camera is c:
            return
        c = agent.camera
        fresh = rim_pose(c)
        if fresh is not None and np.linalg.norm(fresh[0] - box[0]) < 0.19:
            prior = {k: _retarget(v, box, fresh) for k, v in prior.items()}
            box = fresh
    print(
        "attempts",
        tried,
        "released",
        sorted(done),
        initial,
        "last",
        np.round([*box[0], box[1][1]], 3),
    )


def _field(c, box):
    """Table region excluding arms and projected carton walls."""
    center, u, v = box
    robot = c.robot_mask_head()
    # Mask actual wall faces, including raised flaps which project well beyond the base.
    hidden = robot.copy()
    for x1, x2, z1, z2 in (
        (-0.097, 0.097, 0.095, 0.095),
        (-0.097, -0.148, 0.095, 0.18),
        (0.097, 0.148, 0.095, 0.18),
        (-0.097, 0.097, 0, 0),
    ):
        verts = [
            [*(center + x * u + y * v), c.z + z]
            for x, z in ((x1, z1), (x2, z2))
            for y in (-0.086, 0.086)
        ]
        c.hull(hidden, verts)
    c.hull(
        hidden,
        [
            [*(center + x * u + y * v), c.z + z]
            for x in (-0.098, 0.098)
            for y in (-0.087, 0.087)
            for z in (0, 0.096)
        ],
    )
    hidden = cv2.dilate(hidden, np.ones((7, 7), np.uint8))
    field = np.zeros_like(hidden)
    c.hull(field, [[x, y, c.z + 0.012] for x in (-0.54, 0.54) for y in (-0.36, 0.18)])
    field[hidden > 0] = 0
    return field


def _body_hulls(c, field, masks):
    """Close gaps across windows or laces before measuring body shape."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for mask in masks:
        m = cv2.morphologyEx(
            np.uint8(mask & (field > 0)), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)
        )
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        for t in contours:
            if cv2.contourArea(t) < 450:
                continue
            pts = c.xy(t[:, 0], 0.013).astype("f")
            p, (w, l), ang = cv2.minAreaRect(pts)
            if not (
                0.047 < min(w, l) < 0.095
                and 0.15 < max(w, l) < 0.212
                and cv2.contourArea(pts) > 0.51 * w * l
                and -0.3 < p[1] < 0.11
                and abs(p[0]) < 0.47
            ):
                continue
            if w > l:
                w, l, ang = l, w, ang + 90
            hull = cv2.convexHull(t)
            yield (
                hull,
                np.array(p),
                w,
                l,
                np.deg2rad(ang),
                cv2.contourArea(cv2.convexHull(pts)) / (w * l),
                False,
            )


def _dark_print_maps(c, field, rgb):
    """Isolate coherent extremes where color alone joins background patches."""
    peak = rgb.max(2)
    for level in (170, 185, 200):
        yield cv2.morphologyEx(
            np.uint8(peak > level), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)
        )
    # A glint across the cabin splits a black car into two ends.
    dark = np.uint8((c.rgb.max(2) < 12) & (field > 0))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ends = []
    for t in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 135:
            continue
        p, (w, l), _ = cv2.minAreaRect(c.xy(t[:, 0], 0.023).astype("f"))
        if not (0.024 < min(w, l) and max(w, l) < 0.092):
            continue
        for q, other in ends:
            if 0.085 < np.linalg.norm(q - p) < 0.134:
                m = np.zeros_like(field)
                cv2.fillConvexPoly(m, cv2.convexHull(np.vstack((t, other))), 1)
                yield m
        ends.append((np.array(p), t))


def _outlines(c, box):
    """Extract external silhouettes at several contrasts in the table plane."""
    center, u, v = box
    field = _field(c, box)
    rgb = cv2.GaussianBlur(c.rgb, (3, 3), 0.65)
    samples = rgb[::3, ::3][field[::3, ::3] > 0]
    if len(samples) < 50:
        return
    bg = np.median(samples, axis=0).astype("f")
    dev = np.max(abs(rgb.astype("f") - bg), axis=2)
    cutoff = max(26, np.percentile(dev[field > 0], 65) * 1.4)
    dist = cv2.distanceTransform(255 - cv2.Canny(rgb, 25, 55), cv2.DIST_L2, 3)
    maps = [np.uint8(dev > t) for t in (cutoff, cutoff * 1.8)]
    for t in (18, 42, 72):
        maps.append(cv2.Canny(rgb, t, 2 * t))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sx = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    sy = abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    gx, gy = [np.percentile(m[field > 0], 75) for m in (sx, sy)]
    striped = gy > max(42, 2.2 * gx)
    texture = np.median(cv2.blur(cv2.Canny(rgb, 30, 65), (15, 15))[field > 0])
    if striped:
        # Suppress repeated horizontal grain while keeping oblique objects
        # and vertical sidewalls. Reconnect the sides across stripe gaps.
        maps = []
        for t in (14, 28, 45, 67):
            edge = np.uint8((sx > sy * 0.46) & (sx > t))
            for n in (7, 13):
                maps.append(
                    cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((n, 4), np.uint8))
                )
    elif texture > 38:
        maps = list(_texture_maps(rgb, field))
    elif min(gx, gy) > 12 and max(bg) > 185:
        maps.extend(_texture_maps(rgb, field))
        maps.extend(np.uint8(dev > t) for t in (20, 30, 40))
    if min(bg) > 115 and not striped and bg[1] > bg[0] + 10:
        maps.extend(np.uint8(gray < t) for t in (56, 85, 115))
    if not striped and texture > 25:
        blue_red = rgb[:, :, 2].astype("f") - rgb[:, :, 0]
        yield from _body_hulls(
            c, field, (gray < 80, gray < 150, dev > 70, blue_red > bg[2] - bg[0] + 28)
        )
        if max(bg) < 110 and texture > 38:
            maps = list(_dark_print_maps(c, field, rgb))
        else:
            for cutoff in (46, 65):
                maps.append(
                    cv2.morphologyEx(
                        np.uint8(dev > cutoff),
                        cv2.MORPH_OPEN,
                        np.ones((3, 3), np.uint8),
                    )
                )
        smooth = cv2.GaussianBlur(gray, (11, 11), 1.65)
        maps.append(
            cv2.morphologyEx(
                np.uint8(smooth < 30), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)
            )
        )
    # A busy background can match even the median color of a vehicle.
    # Its high frequency detail disappears inside the painted panels.
    if texture > 38 and not striped:
        orig = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
        noise = cv2.blur(cv2.absdiff(orig, cv2.GaussianBlur(orig, (5, 5), 1.2)), (7, 7))
        level = np.median(noise[field > 0])
        if level > 14:
            maps.extend(np.uint8(noise < level * t) for t in (0.42, 0.57, 0.71))
    for m in maps:
        m[field == 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for contour in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(contour) < 110:
                continue
            x, y = contour[:, 0].T
            if np.mean(dist[y, x] < 2.6) < 0.42:
                continue
            points = c.xy(contour[:, 0], 0.013).astype("f")
            p, (w, l), ang = cv2.minAreaRect(points)
            if w > l:
                ang += 90
                l, w = w, l
            if not (
                0.01 < w < 0.135
                and 0.072 < l < 0.243
                and -0.322 < p[1] < 0.145
                and abs(p[0]) < 0.5
            ):
                continue
            if np.all(abs((p - center) @ np.stack([u, v], 1)) < [0.117, 0.103]):
                continue
            area = cv2.contourArea(points)
            if area < 0.22 * w * l:
                continue
            jaw = np.deg2rad(ang)
            yield contour, np.array(p), w, l, jaw, area / (w * l), striped


def _profile(c, t, center, jaw, length):
    """Section widths, robust centerline, and lengthwise displacement."""
    normal = np.array([np.cos(jaw), np.sin(jaw)])
    axis = normal[::-1] * [-1, 1]
    pts = (c.xy(t[:, 0], 0.013) - center) @ np.stack([normal, axis], 1)
    canvas = np.zeros((211, 141), np.uint8)
    cv2.fillPoly(canvas, [np.rint(pts * 1000 + [70, 105]).astype(np.int32)], 1)
    span = canvas.sum(1)
    mid = (canvas @ np.arange(-70, 71)) / np.maximum(span, 1)
    coords = np.arange(-105, 106) * 0.001 / length
    ok = (span > 0) & (abs(coords) < 0.48)
    middle = ok & (abs(coords) < 0.22)
    if middle.sum() < 8:
        return
    left, right = [span[ok & (coords * s > 0.265)] for s in (-1, 1)]
    if min(len(left), len(right)) < 6:
        return
    wide = np.array([np.percentile(left, 80), np.percentile(right, 80)])
    end = np.array([np.median(left), np.median(right)])
    # A sloping handle inside a bounding rectangle can be biased by the head.
    seg = ok & (abs(coords) < 0.33) & (abs(mid) < 22)
    if seg.sum() < 12:
        return
    tilt, bias = np.polyfit(coords[seg] * length, mid[seg] * 0.001, 1)
    return np.median(span[middle]), wide, end, np.arctan(tilt), bias


def _match(c, box, prior):
    from scipy.optimize import linear_sum_assignment

    from .skills import direction
    from .vision import Item

    names = ("shoe", "car", "hammer", "brush")
    groups = []
    striped = False
    table = np.median(c.rgb[_field(c, box) > 0], axis=0)
    for t, p, w, l, j, f, striped in _outlines(c, box):
        profile = _profile(c, t, p, j, l)
        if profile is None:
            continue
        mid, wide, end, tilt, bias = profile
        # Body length separates most shoes and cars. A transverse head
        # versus a slender stem distinguishes the tools even on a pink table.
        scores = [
            abs(l - 0.190) / 0.026 + abs(mid - 72) / 28 + abs(f - 0.72) * 4,
            abs(l - 0.143) / 0.031 + abs(mid - 65) / 30 + abs(f - 0.85) * 6,
            abs(l - 0.169) / 0.045
            + abs(mid - 17) / 11
            + abs(max(wide) - 55) / 17
            + abs(min(wide) - 17) / 15
            + abs(f - 0.39) * 3,
            abs(l - 0.169) / 0.031
            + abs(mid - 25) / 14
            + abs(min(end) - 10) / 12
            + abs(max(end) - 26) / 15
            + abs(f - 0.65) * 3,
        ]
        if l < 0.113:
            scores[1] += 1.8
        if mid < 40 or f < 0.50:
            scores[:2] = [20, 20]
        if mid > 34 or max(wide) < 30 or f > 0.59:
            scores[2] = 20
        if mid > 39 or w > 0.052 or f < 0.39 or min(end) > 24:
            scores[3] = 20
        if striped:
            # Suppressing stripes removes cross sections of the contour.
            # Use the enclosing span when an interior strip is interrupted.
            if w > 0.07 and f > 0.44:
                scores[0] = (
                    abs(l - 0.177) / 0.03 + abs(mid - 76) / 18 + abs(f - 0.65) * 5
                )
                scores[1] = (
                    abs(l - 0.168) / 0.04 + abs(w - 0.085) / 0.04 + abs(f - 0.68) * 4
                )
            if 0.042 < w < 0.075 and l > 0.155 and mid < 36:
                scores[2] = (
                    abs(l - 0.18) / 0.055 + abs(mid - 20) / 13 + abs(w - 0.057) / 0.018
                )
            if w < 0.065 and 0.12 < l < 0.19 and mid < 33:
                scores[3] = (
                    abs(l - 0.155) / 0.035 + abs(mid - 23) / 15 + abs(w - 0.035) / 0.018
                )
        if min(scores) > 4.2:
            continue
        x, y, dx, dy = cv2.boundingRect(t)
        mask = np.zeros((dy, dx), np.uint8)
        cv2.drawContours(mask, [t - [x, y]], -1, 1, -1)
        color = np.median(c.rgb[y : y + dy, x : x + dx][mask > 0], axis=0)
        if np.max(abs(color - table)) < 18 and not striped and np.median(table) > 185:
            continue
        if l > 0.21:
            scores[0] += 1.25
        if mid >= 40:
            if color[1] > color[0] + 22 and color[1] > color[2] + 80 and color[2] < 35:
                scores[0] -= 1.5
                scores[1] += 1.5
            if max(color) < 45 and abs(end[1] - end[0]) < 13:
                scores[0] += 1.6
                scores[1] -= 0.7
            if color[0] > 2 * color[1] and color[0] < 120 and f < 0.80:
                scores[0] -= 1.2
            # Grain can make a closed rectangle without either a strong
            # foreground color or the internal structure of a vehicle.
            patch = c.rgb[y : y + dy, x : x + dx][mask > 0]
            if max(color) < 51 and l > 0.14:
                # Black paint clips across the hood even when the
                # windshield reflects no light. Dark fabric usually
                # retains a midtone, or has a much longer silhouette.
                across = direction(j)
                along = direction(j + pi / 2)
                center = c.xy(c.project([*p, c.z + 0.013]), 0.021)
                xy = (
                    center
                    + np.linspace(-0.06, 0.06, 41)[:, None, None] * along
                    + np.linspace(-0.01, 0.01, 9)[:, None] * across
                )
                uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.036)]))
                core = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
                value = core.max(2)
                if (value < 6).mean() > 0.25 and (
                    l < 0.19 or np.percentile(value, 90) > 235
                ):
                    scores[0] += 3
                    scores[1] -= 1.2
                elif l >= 0.19 or (l > 0.162 and np.percentile(value, 85) < 125):
                    scores[0] -= 2.6
                    scores[1] += 2.0
            elif np.max(np.std(patch, axis=0)) < 14:
                continue
        group = next((g for g in groups if np.linalg.norm(g[0] - p) < 0.065), None)
        if group is None:
            group = (p, {})
            groups.append(group)
        for i, role in enumerate(names):
            cost = scores[i]
            if role in prior:
                prev = prior[role].obj
                cost += (
                    min(np.linalg.norm(prev.xy - p) / 0.018, 2.7)
                    + np.linalg.norm(prev.color - color) / 100
                    - 1.5
                )
            if cost > 4.1 or (role in group[1] and group[1][role][0] <= cost):
                continue
            h = (0.044, 0.034, 0.017, 0.020)[i]
            xy = c.xy(c.project([*p, c.z + 0.013]), h * 0.55)
            jaw = j
            sign = None
            if striped and i < 2:
                jaw -= np.clip(tilt, -0.26, 0.26)
            if i >= 2:
                xy += direction(j) * np.clip(bias, -0.012, 0.012)
                jaw -= np.clip(tilt, -0.25, 0.25)
                if role == "hammer":
                    sign = 1 if wide[1] > wide[0] else -1
                elif abs(end[0] - end[1]) > 4:
                    sign = 1 if end[1] < end[0] else -1
                elif min(color) > 135 and l < 0.14:
                    # A bright handle may be the only closed region.
                    # Look past both ends for a continuous thin stem.
                    offsets = np.linspace(0.071, 0.098, 13)
                    strip = offsets[:, None, None] * direction(
                        jaw + pi / 2
                    ) + np.linspace(-0.012, 0.012, 13)[:, None] * direction(jaw)
                    extension = []
                    for s in (-1, 1):
                        uv = c.project(
                            np.dstack(
                                [xy + s * strip, np.full(strip.shape[:2], c.z + 0.012)]
                            )
                        )
                        patch = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
                        extension.append(np.median(patch.mean(2).max(1)))
                    if abs(extension[0] - extension[1]) > 35:
                        sign = np.sign(extension[1] - extension[0])
                        xy += sign * 0.022 * direction(jaw + pi / 2)
            a = Item(xy, w, l, h, jaw, color, 1.0, t, f)
            if striped and i >= 2:
                # The stripe filter interrupts transverse edges. Use a
                # dark crossbar or a broad bright handle for the sign.
                along = np.linspace(-0.082, 0.082, 57)
                xy_ends = (
                    xy
                    + along[:, None, None] * direction(jaw + pi / 2)
                    + np.linspace(-0.019, 0.019, 21)[:, None] * direction(jaw)
                )
                uv = c.project(
                    np.dstack([xy_ends, np.full(xy_ends.shape[:2], c.z + h * 0.70)])
                )
                patch = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
                lum = patch.mean(2)
                if role == "hammer":
                    dark = [
                        np.percentile(lum[along * s > 0.04].mean(1), 20)
                        for s in (-1, 1)
                    ]
                    if abs(dark[0] - dark[1]) > 24:
                        sign = np.sign(dark[0] - dark[1])
                else:
                    lum = patch.min(2)
                    width = [
                        (
                            lum[(along * s > 0.013) & (along * s < 0.052)]
                            > np.percentile(lum, 80)
                        ).mean()
                        for s in (-1, 1)
                    ]
                    if abs(width[0] - width[1]) > 0.12:
                        sign = np.sign(width[0] - width[1])
            group[1][role] = (cost, a, sign)
    if striped or not any(
        "hammer" in g
        and g["hammer"][0] < 2.5
        and g["hammer"][1].l > 0.15
        and "shoe" not in g
        for _, g in groups
    ):
        mallet = _mallet(c, box)
        if mallet:
            groups = [
                (p, g) for p, g in groups if np.linalg.norm(p - mallet[0].xy) > 0.075
            ]
            groups.append((mallet[0].xy, {"hammer": (0, *mallet)}))
    if striped:
        # Objects crossing the visible edge of the work area often
        # include pieces of the robot shadow or a truncated stripe.
        for p, g in groups:
            if abs(p[0]) > 0.435 and "brush" in g:
                del g["brush"]
    cost = np.array(
        [[g.get(n, (20,))[0] for _, g in groups] + [4.1] * 4 for n in names]
    )
    rows, cols = linear_sum_assignment(cost)
    return {
        names[r]: groups[k][1][names[r]][1:]
        for r, k in zip(rows, cols)
        if k < len(groups)
    }


def _approach(c, side, p, yaw, grip, q, box):
    """Pass a raised flap on the outside, then tuck the fingers under its lip."""
    from .arm import R_downward, solve_ik
    from .skills import direction

    def cost(seq):
        return _flap_risk(c, side, seq[1:4], box)

    best = cost(q), q
    if best[0] < 0.22:
        return best
    center, u, v = box
    local = np.stack([u, v]) @ (p - center)
    gap = local - np.clip(local, [-0.15, -0.086], [0.15, 0.086])
    away = gap @ np.stack([u, v]) / max(0.001, np.linalg.norm(gap))
    axis = direction(yaw + pi / 2)
    # Keep the jaw axis level where possible. Only a small component of
    # wrist tilt across the fingers is tolerable at table contact.
    for drift in (away, axis * np.sign(away @ axis)):
        for tilt in (0.0, 0.10, 0.18, 0.26):
            if abs(tilt * (drift @ direction(yaw))) > 0.105:
                continue
            joints = []
            for h, d, angle in (
                (0.115, 0.045, 0.0),
                (grip + 0.027, 0.006, tilt),
                (grip + 0.009 * tilt, 0.0, tilt),
            ):
                R = R_downward(yaw, angle, np.arctan2(-drift[1], -drift[0]))
                sol = solve_ik(
                    c.robot[side], [*(p + away * d), c.z + h], R, iterations=0
                )
                if sol is None and d > 0:
                    candidate = _pose(c, side, p + away * d, h, yaw)
                    if candidate is not None:
                        sol = candidate[0]
                if sol is None and angle == 0:
                    sol = q[len(joints) + 1]
                if sol is None:
                    break
                joints.append(sol)
            if len(joints) == 3:
                trial = (q[0], *joints, *q[4:])
                if np.max(abs(np.diff([t[5] for t in trial[:4]]))) > pi:
                    continue
                value = cost(trial) + tilt * 0.6 + 0.03
                if value < best[0]:
                    best = value, trial
    return best


def _texture_maps(rgb, field):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    # Estimate the table's dominant chromaticities across lighting levels.
    values = lab[field > 0]
    quant = (values // np.array([32, 9, 9])).astype(int)
    code = quant[:, 0] * 1024 + quant[:, 1] * 32 + quant[:, 2]
    hist = np.bincount(code)
    modes = []
    for k in np.argsort(-hist)[:24]:
        if hist[k] < 0.008 * len(values):
            break
        modes.append(values[code == k].mean(0))
    if not modes:
        return
    lum, a, b = cv2.split(lab)
    dev = np.minimum.reduce(
        [(0.28 * (lum - l)) ** 2 + (a - x) ** 2 + (b - y) ** 2 for l, x, y in modes]
    )
    for t in (8, 9, 11, 14, 17, 22, 29):
        mask = np.uint8(dev > t * t)
        yield cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _heel(c, box, taken):
    """Recover a pale shoe from a dark heel opening and a long side shadow."""
    from .vision import Item

    field = _field(c, box)
    gray = cv2.GaussianBlur(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    if not field.any():
        return
    level = np.median(gray[field > 0])
    if level < 100:
        return

    def contours(t):
        mask = np.uint8((field > 0) & (gray < t))
        return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

    heels = []
    for contour in contours(min(83, level * 0.46)):
        points = c.xy(contour[:, 0], 0.04)
        heel, (w, l), _ = cv2.minAreaRect(points.astype("f"))
        if (
            0.014 < min(w, l)
            and max(w, l) < 0.046
            and cv2.contourArea(points.astype("f")) > 0.00023
        ):
            heels.append(np.array(heel))
    if not heels:
        return
    best = None
    for cutoff in (level - 27, level - 35, level - 46):
        for t in contours(cutoff):
            if len(t) < 65:
                continue
            pts = c.xy(t[:, 0], 0.015).astype("f")
            dx, dy, x, y = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            axis = np.array([dx, dy])
            across = np.array([dy, -dx])
            length, width = np.ptp(pts @ axis), np.ptp(pts @ across)
            if not (0.120 < length < 0.203 and 0.036 < width < 0.102):
                continue
            for heel in heels:
                rel = heel - [x, y]
                if not (0.024 < abs(rel @ axis) < 0.088 and abs(rel @ across) < 0.037):
                    continue
                if np.min(np.linalg.norm(pts - heel, axis=1)) > 0.025:
                    continue
                front = -np.sign(rel @ axis)
                xy = heel + 0.049 * front * axis
                if any(np.linalg.norm(xy - p) < 0.081 for p in taken):
                    continue
                if abs(xy[0]) > 0.49 or not -0.306 < xy[1] < 0.125:
                    continue
                cost = (
                    abs(length - 0.15)
                    + abs(abs(rel @ axis) - 0.046)
                    + 0.35 * abs(width - 0.073)
                )
                if best is None or cost < best[0]:
                    mask = np.zeros_like(field)
                    cv2.fillPoly(mask, [t], 1)
                    color = np.median(c.rgb[mask > 0], axis=0)
                    a = Item(
                        xy, 0.072, 0.17, 0.044, np.arctan2(-dx, dy), color, 1.0, t, 0.72
                    )
                    best = cost, a, front
    if best:
        return best[1:]


def _claw(c, box):
    """Pair a short painted shaft with a longer, darker rubber grip."""
    from .skills import direction
    from .vision import Item

    field = _field(c, box)
    r, g, b = cv2.split(c.rgb.astype("f"))
    best = None
    for grip, mask in (
        (False, (r - g > 68) & (g < 115) & (r > 110)),
        (True, r < 95),
    ):
        mask = cv2.morphologyEx(
            np.uint8(mask & (field > 0)), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
        )
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(t) < 38:
                continue
            pts = c.xy(t[:, 0], 0.011).astype("f")
            p, (w, l), ang = cv2.minAreaRect(pts)
            if w > l:
                w, l, ang = l, w, ang + 90
            if not (
                0.007 < w < 0.025
                and abs(l - (0.068 if grip else 0.05)) < 0.012
                and cv2.contourArea(pts) > 0.56 * w * l
            ):
                continue
            normal = direction(np.deg2rad(ang))
            for sign in (-1, 1):
                axis = normal[::-1] * [-1, 1] * sign
                red = p + (0.06 if grip else 0) * axis
                xy = (
                    red
                    + np.array([-0.06, 0.0])[:, None, None, None] * axis
                    + np.linspace(-0.019, 0.019, 15)[:, None, None] * axis
                    + np.linspace(-0.004, 0.004, 5)[:, None] * normal
                )
                uv = c.project(
                    np.concatenate(
                        (xy, np.full(xy.shape[:-1] + (1,), c.z + 0.011)), axis=-1
                    )
                )
                rubber, paint = np.median(
                    cv2.remap(
                        c.rgb, uv.reshape(2, -1, 2).astype("f"), None, cv2.INTER_LINEAR
                    ),
                    axis=1,
                )
                contrast = paint[0] - rubber[0]
                center = red - 0.022 * axis
                if (
                    contrast < 65
                    or paint[0] < 165
                    or paint[0] - paint[1] < 64
                    or paint[1] > 115
                    or abs(center[0]) > 0.48
                    or not -0.295 < center[1] < 0.12
                    or (best and contrast <= best[0])
                ):
                    continue
                a = Item(
                    center, 0.055, 0.15, 0.016, np.deg2rad(ang), paint, 1.0, t, 0.4
                )
                best = contrast, a, sign
    return best[1:] if best else None


def _mallet(c, box):
    """Pair a transverse head with a dark grip across a low-contrast shaft."""
    from .vision import Item

    field = _field(c, box)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    bright = np.median(gray[field > 0])
    ends = []
    for fraction in (0.38, 0.5, 0.55, 0.65):
        m = np.uint8((field > 0) & (gray < bright * fraction))
        for t in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            pts = c.xy(t[:, 0], 0.013).astype("f")
            p, (w, l), ang = cv2.minAreaRect(pts)
            if w > l:
                w, l = l, w
                ang += 90
            if not (
                0.007 < w < 0.061
                and 0.032 < l < 0.082
                and cv2.contourArea(pts) > 0.37 * w * l
            ):
                continue
            if -0.303 < p[1] < 0.12 and abs(p[0]) < 0.485:
                r = np.deg2rad(ang)
                ends.append((np.array(p), np.array([np.cos(r), np.sin(r)]), w, l, t))
    best = None
    for head, normal, w, l, t in ends:
        if w < 0.024 or l < 0.046:
            continue
        for tail, side, thin, length, grip in ends:
            if thin > 0.025:
                continue
            delta = tail - head
            distance = np.linalg.norm(delta)
            if not 0.107 < distance < 0.153:
                continue
            axis = delta / distance
            if (w < 0.75 * l and abs(normal @ axis) < 0.92) or abs(side @ axis) > 0.36:
                continue
            cost = (
                abs(distance - 0.134)
                + abs(l - 0.062)
                + abs(thin - 0.016)
                + abs(w - 0.035)
            )
            if best is None or cost < best[0]:
                jaw = np.arctan2(-axis[0], axis[1])
                xy = 0.5 * (head + tail)
                contour = cv2.convexHull(np.vstack((t, grip)))
                color = np.median(c.rgb[t[:, 0, 1], t[:, 0, 0]], axis=0)
                a = Item(xy, l, distance + 0.047, 0.017, jaw, color, 1.0, contour, 0.40)
                best = cost, a, -1
    return best[1:] if best else None


def _upper(c, a, limit=None, box=None):
    """Fit the colorful fabric even if the shadow joins another object."""
    from .vision import Item

    r, g, b = cv2.split(c.rgb.astype("f"))
    if a is None:
        green = (g - b > 52) & (g - r > 18)
        burgundy = (r > 2.3 * g) & (g < 33) & (b < 55)
        mask = np.uint8((green | burgundy) & (_field(c, box) > 0))
    elif min(a.color[1:]) > a.color[0] + 15:
        mask = np.uint8((np.minimum(g, b) - r > 15) & (c.robot_mask_head() == 0))
    else:
        score = np.minimum(g - b, 4 * (g - r))
        mask = np.uint8(score > max(35, 0.45 * (a.color[1] - a.color[2])))
        mask[c.robot_mask_head() > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(t) < 450:
            continue
        pts = c.xy(t[:, 0], 0.025).astype("f")
        p, (w, l), ang = cv2.minAreaRect(pts)
        if w > l:
            w, l, ang = l, w, ang + 90
        if a is None:
            if (
                0.039 < w < 0.104
                and 0.111 < l < 0.2
                and cv2.contourArea(pts) > 0.53 * w * l
                and abs(p[0]) < 0.465
            ):
                color = np.median(c.rgb[t[:, 0, 1], t[:, 0, 0]], axis=0)
                return Item(
                    np.array(p), w, l, 0.044, np.deg2rad(ang), color, 1.0, t, 0.7
                )
        elif (
            0.035 < w < 0.089 and 0.125 < l < 0.21 and np.linalg.norm(a.xy - p) < limit
        ):
            yaw = unwrap(np.deg2rad(ang), a.jaw, pi)
            if abs(yaw - a.jaw) < (0.65 if a.w > 0.10 else 0.52):
                return replace(a, xy=np.array(p), jaw=yaw)
    return a


def _white_handle(c, box, taken, smooth=False):
    """Find a pale cylindrical handle by the straight edge of its shadow."""
    from .vision import Item

    field = _field(c, box)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    if smooth:
        gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    along = np.linspace(-0.104, 0.104, 53)
    across = np.arange(-0.028, 0.033, 0.004)
    best = None
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[0] - line[1]) < 17:
            continue
        a, b = c.xy(line, 0.010)
        u = b - a
        l = np.linalg.norm(u)
        if not (0.043 if smooth else 0.073) < l < 0.166:
            continue
        u = u / l if u[0] > 0 else -u / l
        v = u[::-1] * [-1, 1]
        p = (a + b) / 2
        if any(np.linalg.norm(p - q) < 0.071 for q in taken):
            continue
        if abs(p[0]) > 0.458 or not -0.295 < p[1] < 0.095:
            continue
        if np.all(abs(np.stack(box[1:]) @ (p - box[0])) < [0.157, 0.098]):
            continue
        xy = p + along[:, None, None] * u + across[:, None] * v
        uv = c.project(np.dstack((xy, np.full(xy.shape[:2], c.z + 0.011)))).astype("f")
        m = cv2.remap(field, uv, None, cv2.INTER_NEAREST)
        middle = abs(along) < 0.035
        if (m[middle] > 0).mean() < 0.92:
            continue
        strip = cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR).astype("f")
        lum = strip.mean(2)
        profile = np.median(lum[middle], axis=0)
        if min(profile[:3].mean(), profile[-3:].mean()) < 120:
            continue
        bright = np.argmax(profile)
        if not 0.001 < across[bright] < 0.020:
            continue
        lit = lum[:, bright]
        shadow = lum[:, 4:8].min(1)
        amplitude = np.median((lit - shadow)[middle])
        if (
            amplitude < 55
            or profile[bright] < 190
            or profile[bright] - profile[-3:].mean() < 12
        ):
            continue
        # The broad end ends abruptly. A narrow bright extension
        # continues beyond the shadow only on the bristle side.
        bright = min(bright, 9)
        delta = lum[:, 7:13].max(1) - np.maximum(
            lum[:, :3].mean(1), lum[:, -3:].mean(1)
        )
        ends = [np.median(delta[s * along > 0.072]) for s in (-1, 1)]
        diff = ends[1] - ends[0]
        if abs(diff) < (6 if smooth else 10):
            continue
        score = amplitude + 0.8 * abs(diff)
        if best is None or score > best[0]:
            center = p + across[bright] * v
            jaw = np.arctan2(-u[0], u[1])
            hull = cv2.convexHull(
                uv[[10, -11]][:, [6, 12]].reshape(-1, 2).astype(np.int32)
            )
            color = np.median(strip[middle, bright], axis=0)
            item = Item(center, 0.024, 0.166, 0.020, jaw, color, 1.0, hull, 0.65)
            best = score, item, np.sign(diff)
    return best[1:] if best else None


def _ridge(c, box, taken):
    """Search for a slender white handle next to a parallel cast shadow."""
    from .vision import Item

    f = _field(c, box)
    gray = cv2.GaussianBlur(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.1)
    # A locally strong, coherent gradient points across the shaft.
    eig = cv2.cornerEigenValsAndVecs(gray, 11, 3)
    yy, xx = np.nonzero(
        (
            (f > 0)
            & (eig[:, :, 0] > 0.004)
            & (eig[:, :, 0] > 3 * eig[:, :, 1])
            & (gray > 174)
        )[::3, ::3]
    )
    if len(xx) == 0:
        return
    p = c.xy(np.stack([xx, yy], 1) * 3, 0.012)
    valid = (np.abs(p[:, 0]) < 0.455) & (p[:, 1] > -0.298) & (p[:, 1] < 0.125)
    valid &= (np.abs((p - box[0]) @ np.stack(box[1:], 1)) > [0.16, 0.1]).any(1)
    for a in taken:
        valid &= np.linalg.norm(p - a, axis=1) > 0.082
    if not valid.any():
        return
    p = p[valid]
    uv = np.stack([xx[valid], yy[valid]], 1) * 3
    axis = c.xy(uv + 12 * eig[uv[:, 1], uv[:, 0], 4:6], 0.012) - p
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 0.0001)
    normal = axis[:, ::-1] * [-1, 1]
    across = np.arange(-0.032, 0.033, 0.004)
    along = np.linspace(-0.105, 0.105, 31)
    coords = (
        p[:, None, None, :]
        + axis[:, None, None, :] * along[:, None, None]
        + normal[:, None, None, :] * across[:, None]
    )
    uv = c.project(
        np.concatenate(
            [coords, np.full(coords.shape[:-1] + (1,), c.z + 0.012)], axis=-1
        )
    ).astype("f")
    lum = (
        cv2.remap(gray, uv.reshape(len(p), -1, 2), None, cv2.INTER_LINEAR)
        .reshape(coords.shape[:-1])
        .astype("f")
    )
    mid = abs(along) < 0.036
    peak = lum[:, :, 7:10].max(2)
    side = np.stack([lum[:, :, :3].mean(2), lum[:, :, -3:].mean(2)], 2)
    contrast = peak - side.max(2)
    shade = np.minimum(lum[:, :, 2:7].min(2), lum[:, :, 10:15].min(2))
    visible = cv2.remap(f, uv.reshape(len(p), -1, 2), None, cv2.INTER_NEAREST).reshape(
        coords.shape[:-1]
    )
    core = np.median(contrast[:, mid], axis=1)
    depth = np.median((peak - shade)[:, mid], axis=1)
    ok = (
        (np.min(side[:, mid, :].mean(1), 1) > 126)
        & (np.median(peak[:, mid], axis=1) > 193)
        & (depth > 48)
        & ((core > 12) | ((core > 6) & (depth > 55)))
    )
    ends = [np.median(contrast[:, s * along > 0.065], axis=1) for s in (-1, 1)]
    diff = ends[1] - ends[0]
    ok &= abs(diff) > 8
    ok &= (visible[:, mid] > 0).mean((1, 2)) > 0.95
    if not ok.any():
        return
    score = core + depth * 0.35 + abs(diff) * 0.6
    k = np.argmax(np.where(ok, score, -1))
    jaw = np.arctan2(-axis[k, 0], axis[k, 1])
    hull = cv2.convexHull(uv[k, [6, -7]][:, [5, 11]].reshape(-1, 2).astype(np.int32))
    color = np.median(cv2.remap(c.rgb, uv[k], None, cv2.INTER_LINEAR)[mid, 8], axis=0)
    return Item(p[k], 0.024, 0.165, 0.02, jaw, color, 1.0, hull, 0.68), np.sign(diff[k])


def _shaft(c, a):
    """Register a narrow shaft again after it settles on the staging strip."""
    from .skills import direction

    u = direction(a.jaw)
    v = u[::-1] * [-1, 1]
    along = np.linspace(-0.037, 0.037, 25)
    across = np.arange(-0.047, 0.048, 0.001)
    xy = a.xy + along[:, None, None] * v + across[:, None] * u
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.009)])).astype("f")
    rgb = cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR).astype("f")
    # The handle forms two edges with opposite gradients. Vote for the
    # same center and slope along the entire visible length.
    gradient = rgb[:, 4:] - rgb[:, :-4]
    slopes = np.linspace(-0.28, 0.28, 15)
    shifts = np.arange(-22, 23)
    centers = np.rint(
        45 + shifts + slopes[:, None, None] * along[None, :, None] * 1000
    ).astype(int)
    rows = np.arange(len(along))[:, None]
    best = None
    for radius in (4, 6, 8, 10):
        left = gradient[rows, centers - radius]
        right = gradient[rows, centers + radius]
        strength = np.sqrt(np.maximum(0, -(left * right).mean(-1)))
        score = (
            np.median(strength, axis=1) - abs(shifts) * 0.45 - abs(slopes[:, None]) * 14
        )
        i, j = np.unravel_index(score.argmax(), score.shape)
        if best is None or score[i, j] > best[0]:
            best = score[i, j], shifts[j], slopes[i]
    score, shift, slope = best
    if score < 14 or abs(shift) < 4:
        return a
    return replace(a, xy=a.xy + 0.001 * shift * u, jaw=a.jaw - np.arctan(slope))


def _staged_body(before, c, a, verify=False):
    """Measure translation and yaw of a broad payload against its empty site."""
    if np.max(abs(c.org - before.org)) > 0.002 or np.max(abs(c.P - before.P)) > 1:
        return None if verify else a
    # Use only the neighborhood of the previously unoccupied landing site.
    x, y = np.rint(c.project([*a.xy, c.z + 0.02])).astype(int)
    x0, y0 = max(0, x - 135), max(0, y - 110)
    region = np.s_[y0 : y + 111, x0 : x + 136]
    change = cv2.absdiff(before.rgb[region], c.rgb[region])
    hidden = cv2.bitwise_or(
        before.robot_mask_head()[region], c.robot_mask_head()[region]
    )

    def outlines():
        delta = change.max(axis=2)
        # A neighboring tool displaced by the rolling payload can
        # bridge two contours. Remove narrow connections on a final pass.
        for level, size in ((38, 5), (55, 5), (65, 13)):
            kernel = np.ones((size, size), np.uint8)
            mask = np.uint8((delta > level) & (hidden == 0))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
                0
            ]
            yield from sorted(contours, key=cv2.contourArea, reverse=True)

    for t in outlines():
        if cv2.contourArea(t) < 750:
            continue
        points = c.xy(t[:, 0] + [x0, y0], a.h * 0.55).astype("f")
        p, (w, l), ang = cv2.minAreaRect(points)
        if w > l:
            w, l, ang = l, w, ang + 90
        if (
            not 0.042 < w < 0.106
            or not 0.116 < l < 0.211
            or l < 1.55 * w
            or cv2.contourArea(points) < 0.52 * w * l
        ):
            continue
        yaw = unwrap(np.deg2rad(ang), a.jaw, pi)
        diff = np.array(p) - a.xy
        if np.linalg.norm(diff) > 0.119:
            continue
        if abs(yaw - a.jaw) > 0.57:
            if np.linalg.norm(diff) > 0.048 or cv2.contourArea(points) < 0.68 * w * l:
                continue
            return replace(a, xy=np.array(p), jaw=yaw)
        if np.linalg.norm(diff) > 0.057:
            # A roll can carry the sole beyond the planned contact.
            # Require a complete new silhouette for large corrections.
            if (
                cv2.contourArea(points) < 0.66 * w * l
                or w < 0.05
                or abs(yaw - a.jaw) > 0.46
            ):
                continue
            return replace(a, xy=np.array(p), jaw=yaw)
        # Shadows can extend the footprint. Keep the planned contact
        # for small deviations and only correct clear slips or spins.
        if np.linalg.norm(diff) > 0.016 or abs(yaw - a.jaw) > 0.22:
            return replace(a, xy=a.xy + 0.84 * diff, jaw=yaw)
        return a
    return None if verify else a
