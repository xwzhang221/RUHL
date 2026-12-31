"""Rigid tool motion. All distances in metres relative to the table."""

from math import atan2, pi

import cv2
import numpy as np

from .arm import TIP, R_downward, R_side, chain, pose, rot, solve_ik, unwrap
from .motion import down, move, reset
from .regions import channels, components
from .skills import arms, direction

BAR_Z = 0.045
STRIKE_Z = 0.052  # commanded center height under load
SHAFT_Z = 0.008


def _key_centers(c, bank, colors, hue):
    """Fit a line through the eight bars, allowing for their tapered lengths."""
    axis = direction(unwrap(bank.jaw + pi / 2, 0, pi))
    pitch = bank.l / 8
    indices = np.arange(8) - 3.5
    # The bounding box may follow one sloping edge of the trapezoid. Fit
    # the transverse midpoints separately, without weighting the long bars
    # more heavily. Ignore pins and gaps along the edges of each strip.
    x, y, w, h = cv2.boundingRect(bank.contour)
    row, col = np.nonzero(colors[y : y + h, x : x + w])
    points = c.xy(np.column_stack((col + x, row + y)), BAR_Z)
    origin = bank.xy
    for _ in range(2):
        cross = np.array([-axis[1], axis[0]])
        along, across = np.stack((axis, cross)) @ (points - origin).T
        centers = []
        for i in indices:
            strip = across[
                (abs(along - i * pitch) < pitch * 0.29) & (abs(across) < bank.w * 0.61)
            ]
            if len(strip) >= 12:
                centers.append((i, np.percentile(strip, [3, 97]).mean()))
        if len(centers) < 5:
            break
        slope, shift = np.polyfit(*np.array(centers).T, 1)
        origin = origin + shift * cross
        axis = pitch * axis + slope * cross
        axis /= np.linalg.norm(axis)

    # Split touching colors by hue relative to each bar's core. In the
    # middle band only, locate the first gap on either side of the core.
    cross = np.array([-axis[1], axis[0]])
    cores = origin + indices[:, None] * pitch * axis
    u = np.linspace(-0.72, 0.72, 73) * pitch
    v = np.linspace(-0.16, 0.16, 17) * bank.w
    xy = (
        cores[:, None, None]
        + u[None, :, None, None] * axis
        + v[None, None, :, None] * cross
    )
    pts = xy.reshape(-1, 2)
    uv = (
        c.project(np.c_[pts, np.full(len(pts), c.z + BAR_Z)])
        .reshape(8, -1, 2)
        .astype("f")
    )

    def sample(channel):
        return cv2.remap(channel, uv, None, cv2.INTER_NEAREST).reshape(8, len(u), -1)

    visible = sample(np.uint8(colors)).astype(bool)
    angles = sample(hue) * (pi / 90)
    core = (np.exp(1j * angles) * visible)[:, 31:42].mean((1, 2))
    same = np.cos(angles - np.angle(core)[:, None, None]) > np.cos(0.40)
    metal = visible & same
    support = metal.mean(2) > 0.40
    # Bound the row by the outside edges of red and purple. Adjacent
    # blue bars can have almost identical hues, even on a perfect image.
    left, right = [], []
    for row in support:
        bounds = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        run = next(((a, b) for a, b in bounds if a <= 36 < b), None)
        left.append(u[run[0]] if run and run[0] > 0 else np.nan)
        right.append(u[run[1] - 1] if run and run[1] < len(u) else np.nan)
    widths = np.subtract(right, left)
    isolated = (widths > 0.55 * pitch) & (widths < 1.08 * pitch)
    offsets = (np.add(left, right)) / 2
    if np.isfinite(left[0] + right[-1]):
        width = np.median(widths[isolated]) if isolated.sum() >= 3 else 0.90 * pitch
        fitted = np.linspace(left[0] + width / 2, right[-1] - width / 2, 8)
    elif isolated.sum() >= 3:
        fitted = np.polyval(
            np.polyfit(indices[isolated], offsets[isolated], 1), indices
        )
    else:
        fitted = np.zeros(8)
    # Use both edges of each individually resolved bar. Fill merged
    # strips from the grid, snapping away from any visible gaps.
    for i in range(8):
        delta = fitted[i]
        if isolated[i] and abs(offsets[i] - delta) < pitch * 0.16:
            delta += 0.4 * (offsets[i] - delta)
        choices = np.flatnonzero(
            support[i] & metal[i, :, len(v) // 2] & (abs(u - delta) < pitch * 0.15)
        )
        if len(choices):
            delta = u[choices[np.argmin(abs(u[choices] - delta))]]
        cores[i] += delta * axis
    return cores


def _midspan(c, keys, colors):
    """Center the colored strip between the two pale pins, in table coordinates."""
    axis = keys[-1] - keys[0]
    axis /= np.linalg.norm(axis)
    cross = np.array([-axis[1], axis[0]])
    # Sample the middle 12 mm of the bar. A reflection along an edge or
    # an exposed support beyond the short bars is not a fastening pin.
    mm = np.arange(-100, 101)
    xy = (
        keys[:, None, None]
        + mm[None, :, None, None] * 0.001 * cross
        + np.arange(-6, 7, 2)[:, None] * 0.001 * axis
    ).reshape(-1, 2)
    uv = (
        c.project(np.c_[xy, np.full(len(xy), c.z + BAR_Z)])
        .astype("f")
        .reshape(8, -1, 2)
    )

    def profile(image):
        samples = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
        return samples.reshape(8, len(mm), -1).mean(2)

    # A pin raises even the weakest RGB channel relative to both flanks.
    # Test for colored metal on either side before refining its centroid.
    pale = profile(c.rgb.min(2))
    metal = profile(np.float32(colors)) > 0.4
    contrast = pale[:, 16:-16] - (pale[:, :-32] + pale[:, 32:]) / 2
    score = contrast * (metal[:, :-32] & metal[:, 32:])
    distance = mm[16:-16]
    paired = np.ones(8, bool)
    pins = []
    for sign in (-1, 1):
        half = score * (sign * distance >= 24)
        peak = distance[half.argmax(1)]
        paired &= half.max(1) > 20
        weight = np.maximum(contrast, 0) * (abs(distance - peak[:, None]) < 10)
        pins.append((weight @ distance) / np.maximum(weight.sum(1), 1))
    shift = np.mean(pins, axis=0)
    paired &= (abs(shift) <= 13) & (pins[1] - pins[0] > 60)
    # Never steer toward a lone pin. Interpolate missing pairs only when
    # a majority of bars support a common row.
    visible = paired.copy()
    if paired.sum() >= 5:
        i = np.arange(8)
        line = np.polyval(np.polyfit(i[paired], shift[paired], 1), i)
        if np.max(abs(line[paired] - shift[paired])) < 3:
            shift = line
            paired[:] = True
    shift = np.clip(np.where(paired, shift, 0), -12, 12)
    centers = keys + shift[:, None] * 0.001 * cross
    # At playing height the near end is usually outside the wrist image.
    # Retain the measured pin-to-midpoint vectors for the visible ends.
    span = (pins[1] - pins[0]) * 0.0005
    if visible.sum() < 4:
        return centers, None
    i = np.arange(len(keys))
    span = np.polyval(np.polyfit(i[visible], span[visible], 1), i)
    tips = centers + np.array([-1, 1])[:, None, None] * span[:, None] * cross
    return centers, tips


def xylophone(c, *, with_grid=False):
    h, s, v, valid = channels(c)
    # Normalize exposure before separating orange metal from the wood.
    # Losing only that bar can leave a plausible but truncated bank.
    peak = np.percentile(v, 99.8)
    if 0 < peak < 245:
        v = v.astype("f") * (250 / peak)
    # A weakly saturated bridge via the support can join the ball to
    # the bank, making the long axis of the bounding box point across it.
    colors = valid & ((h > 15) | (h < 5) | ((h >= 10) & (v > 202))) & (v > 130)
    banks = [
        a
        for closing in (5, 11)
        for a in components(c, colors & (s > 145), BAR_Z, 1300, closing)
        if 0.17 < a.l < 0.427 and 0.08 < a.w < 0.91 * a.l
    ]
    if not banks:
        return None
    bank = max(banks, key=lambda a: a.l)
    # Recover less saturated highlights inside the established outline.
    keys = _key_centers(c, bank, colors & (s > 100), h)
    # A mallet alongside the shorter bars can sit very close to the
    # centroid. Reject only candidates in the line of key centers.
    balls = [
        p
        for p in components(
            c, valid & ((h > 158) | (h < 5)) & (s > 115) & (v > 90), 0.013, 38
        )
        if 0.012 < p.w < 0.045
        and p.l < 0.053
        and p.solid > 0.63
        and np.linalg.norm(keys - p.xy, axis=1).min() > 0.055
    ]
    if not balls:
        return None
    # Vote for the shaft direction from the pink ball toward the pale handle.
    angles = np.arange(360) * pi / 180
    rays = np.stack([np.cos(angles), np.sin(angles)], 1)
    radii = np.linspace(0.018, 0.155, 60)
    light = cv2.GaussianBlur(np.float32((s < 137) & (v > 183) & valid), (3, 3), 0.75)
    best = None
    for ball in balls:
        xy = ball.xy + rays[:, None] * radii[None, :, None]
        uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.012)]))
        support = cv2.remap(light, uv.astype("f"), None, cv2.INTER_LINEAR)
        # Reject the white support and pale wrist housing. A thin shaft
        # has darker flanks on BOTH sides and starts at the ball.
        normal = np.stack([-rays[:, 1], rays[:, 0]], 1)[:, None, :]
        flanks = []
        for sign in (-1, 1):
            edges = xy + sign * 0.008 * normal
            coords = c.project(np.dstack([edges, np.full(xy.shape[:2], c.z + 0.012)]))
            flanks.append(cv2.remap(light, coords.astype("f"), None, cv2.INTER_LINEAR))
        thin = support - 0.58 * np.maximum(*flanks)
        scores = thin.mean(1) + 0.55 * thin[:, :20].mean(1)
        i = scores.argmax()
        if best is None or scores[i] > best[0]:
            best = scores[i], ball.xy, rays[i]
    if best[0] < 0.12:
        return None
    _, ball, shaft = best
    centers, pins = _midspan(c, keys, colors & (s > 100))
    result = centers, ball + 0.044 * shaft, ball
    if with_grid:
        uv = c.project(np.c_[centers, np.full(8, c.z + BAR_Z)])
        u, v = np.clip(np.rint(uv).astype(int), 0, np.array(h.shape[::-1]) - 1).T
        return *result, keys, (pins, h[v, u].astype(float))
    return result


def shaft_pose(c, side, grasp, ball):
    """Fit the pale centerline across the grip, skipping the broad support."""
    patch, valid = c.wrist_metric_patch(side, grasp, SHAFT_Z, 0.064, 1000, True)
    _, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    axis = (grasp - ball) / np.linalg.norm(grasp - ball)
    normal = np.array([-axis[1], axis[0]])
    # Sample 1 mm cross-sections in a strip along the head-camera estimate.
    along = np.arange(-24, 51)
    across = np.arange(-20, 21)
    xy = along[:, None, None] * axis + across[None, :, None] * normal
    uv = (xy * [1, -1] + len(patch) // 2).astype("f")
    light = cv2.remap(
        np.uint8((s < 145) & (v > 155) & (valid > 0)), uv, None, cv2.INTER_NEAREST
    )
    visible = cv2.remap(valid, uv, None, cv2.INTER_NEAREST)
    points = []
    for x, row, mask in zip(along, light, visible):
        bounds = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        centers = [
            (a + b - 1) / 2 - 20
            for a, b in bounds
            if 2 <= b - a <= 10 and a >= 2 and b <= 39 and mask[a - 2 : b + 2].all()
        ]
        if centers:
            points.append((x, min(centers, key=abs)))
    if len(points) < 18:
        return grasp, ball
    points = np.float32(points)
    dx, dy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if abs(dx) < 0.93:
        return grasp, ball
    slope = dy / dx
    shift = y - slope * x
    inliers = points[abs(points[:, 1] - shift - slope * points[:, 0]) < 2]
    if abs(shift) > 13 or len(inliers) < 18 or np.ptp(inliers[:, 0]) < 24:
        return grasp, ball
    center = grasp + 0.001 * shift * normal
    shaft = (axis + slope * normal) / np.hypot(1, slope)
    return center, center - np.linalg.norm(grasp - ball) * shaft


def mallet_path(c, side, initial, keys, grasp, ball, flip, measured=None):
    vector = ball - grasp
    jaw = atan2(vector[1], vector[0]) + pi / 2 + flip
    q0 = down(c, side, grasp, 0.102, jaw, initial, 2 * pi)
    if q0 is None:
        return
    low = down(c, side, grasp, SHAFT_Z, jaw, q0, 2 * pi)
    check = down(c, side, grasp, SHAFT_Z + 0.05, jaw, q0, 2 * pi)
    if low is None or check is None:
        return
    relative = chain(low, c.robot[side])[-1][1].T @ np.r_[vector, 0.003]
    if measured is not None:
        relative = measured
    path = [
        move("mallet hover", side, q0, 0.56),
        move("shaft", side, low, 0.56, 0.036, 3, 10),
        move("pinch", side, low, 0, stay=8),
        move("lift mallet", side, check, 0, 0.038, 3, 8),
        move("clear stand", side, q0, 0, 0.045, 1),
    ]
    taps = _strikes(c, side, keys, q0, flip, relative)
    if taps:
        return path + taps


def _strikes(c, side, keys, start, flip, relative):
    # Pitch the ball below the fingers. With a level shaft the fingertip
    # can touch a neighboring bar before the ball reaches its own key.
    base = c.robot[side]
    az = atan2(*(keys.mean(0) - base[0][:2])[::-1])
    for tilt in (0.63, 0.79, 0.94, 1.08, 1.21):
        for bias in (0.0, 0.32, -0.32, 0.52, -0.52):
            toward = az + bias
            frame = R_downward(toward + pi + pi / 2 + flip, tilt, toward)
            offset = frame @ relative
            if offset[2] > -0.015:
                continue
            taps = _sweep(c, side, keys, start, frame, offset)
            if taps:
                return taps


def _sweep(c, side, keys, start, frame, offset):
    base = c.robot[side]
    prev = start
    taps = []
    for key in keys:
        high = solve_ik(
            base,
            np.r_[key, c.z + STRIKE_Z + 0.045] - offset,
            frame,
            iterations=0,
        )
        strike = solve_ik(
            base, np.r_[key, c.z + STRIKE_Z] - offset, frame, iterations=0
        )
        if (
            high is None
            or strike is None
            or abs(high[5] - prev[5]) > pi
            or abs(strike[5] - high[5]) > 0.4
        ):
            break
        # Near full extension a single joint-space swing can bow
        # sideways by several mm. Split the descent and recovery.
        mid = solve_ik(
            base,
            np.r_[key, c.z + STRIKE_Z + 0.0225] - offset,
            frame,
            iterations=0,
        )
        if mid is None or abs(mid[5] - high[5]) > 0.4:
            break
        taps.extend(
            [
                move("over key", side, high, 0, 0.062, 2, 6),
                move("lower head", side, mid, 0, 0.052, 0, 3),
                move("strike", side, strike, 0, 0.049, 1, 3),
                move("lift head", side, mid, 0, 0.053, 0, 3),
                move("rebound", side, high, 0, 0.053, 2, 3),
            ]
        )
        prev = high
    else:
        return taps


def _ball_arc(rays, focal):
    """Separate a ball touching the red strip using its curved silhouette."""
    # Three tangent rays define a candidate cone. Sample overlapping arcs
    # around the contour so straight bar edges can't dominate a global fit.
    a = rays[np.arange(48) * len(rays) // 48]
    b = np.roll(a, 4, axis=0)
    d = np.roll(a, -4, axis=0)
    normals = np.cross(b - a, d - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    cos = (a * normals).sum(1)
    sine = np.sqrt(np.maximum(0, 1 - cos**2))
    valid = (sine > 0.12) & (sine < 0.32)
    if not valid.any():
        return
    errors = abs(normals[valid] @ rays.T - cos[valid, None])
    support = errors < sine[valid, None] * 2 / focal
    arc = rays[support[support.sum(1).argmax()]]
    if len(arc) < max(100, len(rays) * 0.24):
        return
    _, spread, vt = np.linalg.svd(arc - arc.mean(0), full_matrices=False)
    if spread[1] < spread[0] * 0.12:
        return
    ray = vt[-1] * np.sign(vt[-1] @ arc.mean(0))
    return ray, np.linalg.norm(np.cross(arc, ray), axis=1)


def _mallet_rays(view, *, recover_arc=False):
    """Fit the bearing and angular radius of each red sphere candidate."""
    h, s, v = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
    red = ((h > 157) | (h < 5)) & (s > 100) & (v > 70)
    mask = cv2.morphologyEx(np.uint8(red), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(t) < 100:
            continue
        uv = t[:, 0]
        uv = uv[((uv > 1) & (uv < np.array(mask.shape[::-1]) - 2)).all(1)]
        if len(uv) < 24:
            continue
        # Tangents to a sphere form a cone. Its unit rays lie in a plane
        # whose normal points to the center, even for an oblique view.
        _, rays = view.unproject_ray(uv)
        _, _, vt = np.linalg.svd(rays - rays.mean(0), full_matrices=False)
        ray = vt[-1]
        if ray @ rays.mean(0) < 0:
            ray = -ray
        sines = np.linalg.norm(np.cross(rays, ray), axis=1)
        if recover_arc and sines.std() > 0.06 * sines.mean() and len(rays) > 150:
            arc = _ball_arc(rays, view.K[0, 0])
            if arc is not None:
                ray, sines = arc
        # Contour pixels lie just inside the silhouette. Only use scale
        # for range when the observed radii agree around the arc.
        sine = None
        if sines.std() < 0.06 * sines.mean():
            sine = sines.mean() + 0.45 / view.K[0, 0]
        yield ray, sines, sine


def _mallet_radius(c, side, ball):
    """Measure scale at the existing hover while the ball is on the table."""
    view = c.wrists[side]
    for ray, _, sine in _mallet_rays(view):
        if ray[2] >= -0.35 or sine is None:
            continue
        distance = (c.z + 0.013 - view.org[2]) / ray[2]
        center = view.org + ray * distance
        radius = distance * sine
        if np.linalg.norm(center[:2] - ball) < 0.015 and 0.010 < radius < 0.015:
            return radius
    return 0.012


def mallet_offset(c, side, path, ball, grasp, radius=0.012, *, with_plane=False):
    """Estimate the held ball from its size, optionally returning the plane fit too."""
    base = c.robot[side]
    pickup = chain(path[1].goals[side][0], base)[-1][1]
    rel = pickup.T @ np.r_[ball - grasp, 0.003]
    # Use the measured EE pose, including any tracking error at the
    # observation barrier. The ball can be truncated by the top image edge.
    p, r = pose(c.state, side)
    view = c.wrists[side]
    origin = view.org
    candidates = []
    for ray, sines, sine in _mallet_rays(view, recover_arc=not with_plane):
        if ray @ r[:, 0] < 0.35:
            continue
        distance = (TIP + rel[0] - (origin - p) @ r[:, 0]) / (ray @ r[:, 0])
        radii = distance * sines
        median = np.median(radii)
        measured = r.T @ (origin + distance * ray - p) - [TIP, 0, 0]
        delta = np.linalg.norm(measured - rel)
        if (
            0.007 < median < 0.018
            and delta < 0.034
            and np.percentile(abs(radii - median), 85) < 0.0018
        ):
            # Keep the pickup plane for choosing the pose and strike Z.
            # Range along the same ray only refines the horizontal offset.
            held = None
            if sine is not None:
                depth = radius / sine
                local = measured + (r.T @ ray) * (depth - distance)
                if (
                    abs(local[0] - rel[0]) < 0.014
                    and np.linalg.norm(local - rel) < 0.034
                ):
                    held = local
            candidates.append((delta, measured, held))
    pair = min(candidates, key=lambda a: a[0])[1:] if candidates else (None, None)
    if with_plane:
        # A partial arc can rescue XY, but must never change the R12
        # pickup-plane decision used for pitch and loaded height.
        if pair[1] is None:
            return pair[0], mallet_offset(c, side, path, ball, grasp, radius)
        return pair
    return pair[1]


def _wrist_pins(view):
    """Locate pale fasteners surrounded by saturated metal, including foreshortening."""
    h, s, v = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
    pale = ((h >= 5) & (h < 35) & (s < 136) & (view.rgb.min(2) > 80)) | (s < 40)
    mask = cv2.morphologyEx(
        np.uint8(pale & (v > 145)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(t)
        if not 120 < area < 6500:
            continue
        hull = cv2.convexHull(t)
        m = cv2.moments(hull)
        if area < 0.74 * m["m00"]:
            continue
        uv = np.array([m["m10"], m["m01"]]) / m["m00"]
        if view.unproject_ray(uv)[1][2] > -0.23:
            continue
        # Specular streaks on two neighboring bars can also agree on a
        # displacement. Test roundness after undoing wrist perspective.
        xy = view.xy(hull[:, 0], BAR_Z)
        small, large = sorted(cv2.minAreaRect(np.float32(xy))[1])
        if small < max(0.009, 0.62 * large) or large > 0.023:
            continue
        ring = np.rint(uv + 1.55 * (hull[:, 0] - uv)).astype(int)
        x, y = ring[((ring >= 0) & (ring < mask.shape[::-1])).all(1)].T
        colored = (s[y, x] > 145) & (v[y, x] > 110)
        if colored.sum() < max(3, 0.4 * len(hull)):
            continue
        hue = h[y[colored], x[colored]].astype(float)
        vote = np.exp(1j * hue * (pi / 90)).mean()
        if abs(vote) > 0.7:
            mean = np.angle(vote) * (90 / pi)
            yield uv, (mean + np.median((hue - mean + 90) % 180 - 90)) % 180


def _wrist_alignment(view, reference, key, ball):
    """Horizontal motion from the observed ball to this key's midpoint.

    A raised sphere can occlude the far pin even when perfectly centered.
    Intersect only the pin rays with the bar plane. Subtract the ranged
    ball in the same view before translating each pin to the target key.
    """
    pins, hues = reference
    if pins is None:
        return
    votes = []
    for uv, hue in _wrist_pins(view):
        observed = view.xy(uv, BAR_Z)
        residual = observed - pins
        distance = np.linalg.norm(residual, axis=2)
        distance[:, abs((hues - hue + 90) % 180 - 90) > 14] = np.inf
        end, i = np.unravel_index(distance.argmin(), distance.shape)
        if distance[end, i] < 0.022:
            votes.append((i, (observed - ball[:2]) + (key - pins[end, i])))
    # One highlight or one exposed pin is ambiguous. Require agreement
    # across different keys and reject adjacent-bar aliases.
    if len(votes) < 2:
        return
    ids, delta = zip(*votes)
    delta = np.array(delta)
    close = np.linalg.norm(delta[:, None] - delta, axis=2) < 0.005
    support = np.array([len(set(np.array(ids)[group])) for group in close])
    if support.max() >= 2:
        best = support == support.max()
        if close[best][:, best].all():
            return np.median(delta[best], axis=0)


def _center_taps(c, side, start, taps, grid, centers, held, limit=0.012):
    """Keep the reachable R12 tilt, strike height and clearance."""

    def contact(step):
        p, r = chain(step.goals[side][0], c.robot[side])[-1]
        return p + TIP * r[:, 0], r

    tip, frame = contact(taps[2])
    offset = np.r_[grid[0], c.z + STRIKE_Z] - tip
    if held is not None:
        offset[:2] += np.clip((frame @ held)[:2] - offset[:2], -limit, limit)
    # The last bar can be at full extension. Limit its correction locally
    # so it cannot veto a reachable adjustment on the first seven bars.
    adjusted = []
    for i, center in enumerate(centers):
        original = taps[5 * i : 5 * i + 5]
        p, r = contact(original[2])
        for gain in (1, 0.75, 0.5, 0.25):
            target = center + (1 - gain) * (p[:2] + offset[:2] - center)
            tap = _sweep(c, side, [target], start, frame, offset)
            if tap:
                q, t = contact(tap[2])
                if abs(p[2] - q[2]) < 0.0001 and np.max(abs(t - r)) < 1e-6:
                    break
        else:
            tap = original
        adjusted.extend(tap)
        start = tap[-1].goals[side][0]
    return adjusted


def _strike_centers(centers, reference):
    """Compensate for the compressed span of the head-camera key grid."""
    pins, _ = reference
    if pins is None:
        return centers
    # The long red end can lose its outside edge in the head view. Wrist
    # parallax across the fixed pins gives about 2 mm more pitch per gap.
    # Anchor the short end and stay inside half a key at the long end.
    axis = centers[-1] - centers[0]
    span = np.linalg.norm(axis)
    extension = min(0.016, 0.4 * span / 7)
    return centers + np.outer(np.linspace(-extension, 0, 8), axis / span)


def play(agent):
    scene = xylophone(agent.camera, with_grid=True)
    if scene is None:
        return
    centers, grasp, ball, keys, reference = scene
    for side in arms(agent.camera, grasp, keys.mean(0)):
        for flip in (0, pi):
            path = mallet_path(
                agent.camera, side, agent.joints(side), keys, grasp, ball, flip
            )
            if not path:
                continue
            for _ in range(2):
                yield path[0]
                yield None
                center, head = shaft_pose(agent.camera, side, grasp, ball)
                radius = _mallet_radius(agent.camera, side, head)
                refined = mallet_path(
                    agent.camera, side, agent.joints(side), keys, center, head, flip
                )
                if refined:
                    path, grasp, ball = refined, center, head
                    if np.max(abs(agent.joints(side) - path[0].goals[side][0])) > 0.005:
                        yield path[0]
                # Reuse the 50 mm checkpoint on descent to limit the
                # lateral arc from interpolating a long joint-space move.
                yield move("approach shaft", side, path[3].goals[side][0], 0.56, 0.045)
                yield from path[1:4]
                yield None
                if agent.aperture(side) <= 0.009:
                    yield move("miss", side, path[0].goals[side][0], 1, stay=2)
                    continue
                measured, held = mallet_offset(
                    agent.camera, side, path, ball, grasp, radius, with_plane=True
                )
                taps = path[5:]
                if measured is not None:
                    taps = (
                        _strikes(
                            agent.camera,
                            side,
                            keys,
                            path[4].goals[side][0],
                            flip,
                            measured,
                        )
                        or taps
                    )
                yield path[4]
                yield taps[0]
                # Rotation under load can move the head in the jaws. Recheck
                # in the playing pose, before touching the first bar.
                yield None
                settled, latest = mallet_offset(
                    agent.camera, side, path, ball, grasp, radius, with_plane=True
                )
                if settled is not None and (
                    measured is None or np.linalg.norm(settled - measured) > 0.001
                ):
                    corrected = _strikes(
                        agent.camera, side, keys, agent.joints(side), flip, settled
                    )
                    if corrected:
                        taps = corrected
                # Only servo while stationary above a key. Rebound and
                # lateral travel must finish before measuring again.
                targets = _strike_centers(centers, reference)
                limit = 0.012
                for i, key in enumerate(centers):
                    c = agent.camera
                    if latest is not None:
                        held = latest
                    if held is not None:
                        p, r = pose(c.state, side)
                        head = p + r @ ([TIP, 0, 0] + held)
                        delta = _wrist_alignment(c.wrists[side], reference, key, head)
                        if delta is not None:
                            targets = centers + (head[:2] + delta - key)
                            limit = 0.022
                    # Plan through the next hover. Without a pin reference
                    # the held-tool estimate alone supplies the whole row.
                    end = i + 2 if reference[0] is not None else len(keys)
                    sweep = _center_taps(
                        c,
                        side,
                        agent.joints(side),
                        taps[5 * i : 5 * end],
                        keys[i:end],
                        targets[i:end],
                        held,
                        limit,
                    )
                    high = sweep[0].goals[side][0]
                    if np.max(abs(agent.joints(side) - high)) > 0.001:
                        yield move("center mallet", side, high, 0, 0.04, 2, 3)
                    if reference[0] is None or i == len(keys) - 1:
                        yield from sweep[1:]
                        break
                    yield from sweep[1:6]
                    yield None
                    latest = mallet_offset(
                        agent.camera, side, path, ball, grasp, radius
                    )
                agent.holding = True  # finish at the last rebound
                return
            return


RACK_Z = 0.065


def rack_row(rack, holes):
    """Index the large apertures before picking three nonadjacent columns."""
    axis = direction(unwrap(rack.jaw + pi / 2, 0, pi))
    cross = np.array([-axis[1], axis[0]])
    best = None
    for anchor in holes:
        row = [
            p
            for p in holes
            if abs((p - anchor) @ cross) < 0.010
            and abs((p - rack.xy) @ cross) < rack.w / 2
        ]
        for count in (5, 6):
            pitch = rack.l / (count + 0.55)
            slots = np.arange(count) - (count - 1) / 2
            matches = {}
            for point in row:
                u = (point - rack.xy) @ axis
                i = np.argmin(abs(slots * pitch - u))
                error = abs(slots[i] * pitch - u)
                if error < 0.38 * pitch and (i not in matches or error < matches[i][0]):
                    matches[i] = (error, point)
            if not matches:
                continue
            errors, points = zip(*matches.values())
            # Prefer the rear row of large openings over a small front row.
            depth = (anchor - rack.xy) @ cross
            score = (len(matches), round(depth / 0.020), -np.mean(errors))
            if best is None or score > best[0]:
                indices = slots[list(matches)]
                step = pitch * axis
                mid = np.median(points - indices[:, None] * step, axis=0)
                if len(matches) >= 3:
                    slope, shift = np.polyfit(indices, points, 1)
                    if np.linalg.norm(slope - step) < 0.005:
                        mid, step = shift, slope
                best = score, [mid + step * i for i in slots[:5:2]]
    if best is not None:
        return best[1]
    return [rack.xy + i * rack.l * 0.18 * axis for i in (-2, 0, 2)]


def _blue(h, s, v):
    return (h > 83) & (h < 127) & (s > 26) & (v > 120)


def _openings(blue):
    # Preserve the inner edge even where the rack floor is brighter than
    # the table. Thresholding shadows alone picks up the vertical dividers.
    contours, tree = cv2.findContours(
        np.uint8(blue), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    for i, contour in enumerate(contours):
        if tree[0, i, 3] >= 0:
            yield contour


def _tube(c, body, orange):
    axis = direction(body.jaw + pi / 2)
    normal = np.array([-axis[1], axis[0]])
    # Look beyond both white endpoints. The orange plug may be entirely
    # absent from the component used to estimate the body length.
    along = np.arange(0.32 * body.l, body.l * 0.5 + 0.023, 0.001)
    across = np.linspace(-0.008, 0.008, 9)
    pts = (
        body.xy
        + np.array([-1, 1])[:, None, None, None] * along[None, :, None, None] * axis
        + across[None, None, :, None] * normal
    )
    pts = pts.reshape(-1, 2)
    uv = (
        c.project(np.c_[pts, np.full(len(pts), c.z + 0.012)])
        .reshape(2, -1, 2)
        .astype("f")
    )
    support = (
        cv2.remap(orange, uv, None, cv2.INTER_LINEAR).reshape(2, len(along), -1).mean(2)
    )
    end = support.sum(1).argmax()
    cap = axis if end else -axis
    weights = support[end]
    # Shorten the free lever arm without letting the lower finger faces
    # hit the rack. Bound the shift when the cap is foreshortened.
    shift = 0.15 * body.l
    if weights.sum() > 1:
        shift = np.clip(
            weights @ along / weights.sum() - 0.045, 0.10 * body.l, 0.22 * body.l
        )
    shift = max(shift, 0.075 - body.l * 0.5)
    return weights.sum(), (
        body.xy + cap * shift,
        atan2(cap[1], cap[0]),
        body.l * 0.5 + shift,
    )


def tubes(c):
    h, s, v, valid = channels(c)
    racks = [
        a
        for a in components(c, valid & _blue(h, s, v), RACK_Z, 380, 5)
        if 0.104 < a.l < 0.293 and 0.035 < a.w < 0.152
    ]
    if not racks:
        return [], []
    rack = max(racks, key=lambda a: a.l * a.w)
    x, y, w, height = cv2.boundingRect(rack.contour)
    holes = []
    large = []
    blue = _blue(h, s, v)[y : y + height, x : x + w]
    for t in _openings(blue):
        _, _, a, b = cv2.boundingRect(t)
        if (
            0.085 * w < a < 0.21 * w
            and 0.40 * a < b < 1.3 * a
            and cv2.contourArea(t) > 0.36 * a * b
        ):
            # In the supplied rack the smaller front openings can be
            # more numerous than the visible tube-sized holes behind them.
            outline = c.xy(t[:, 0] + [x, y], RACK_Z).astype("f")
            m = cv2.moments(outline)
            if m["m00"] <= 0:
                continue
            center = np.array([m["m10"], m["m01"]]) / m["m00"]
            holes.append(center)
            if pi * 0.011**2 < m["m00"] < pi * 0.018**2:
                large.append(center)
    holes = rack_row(rack, large if len(large) >= 2 else holes)
    # Exclude the warm but darker tabletop. Rank by cap evidence before
    # ordering the three picks so that pale robot links cannot displace one.
    orange = np.float32(valid & (h >= 5) & (h <= 24) & (s > 44) & (v > 184))
    candidates = []
    for a in components(c, valid & (s < 68) & (v > 173), 0.012, 85, 4):
        if not (0.012 < a.w < 0.043 and 0.066 < a.l < 0.15 and a.l > 2.5 * a.w):
            continue
        uv = c.project([*a.xy, c.z + 0.012])
        if cv2.pointPolygonTest(rack.contour, tuple(uv), True) < -5:
            candidates.append(_tube(c, a, orange))
    candidates.sort(key=lambda p: p[0], reverse=True)
    return sorted([tube for _, tube in candidates[:3]], key=lambda p: p[0][0]), holes


def _insertion_stages(rim, length, grip):
    """Heights and timing after the held object turns upright."""
    above = rim + length + 0.005
    vertical = rim + length + 0.029
    if rim == RACK_Z:
        seated = max(0.079, length + 0.004)
        return (
            ("vertical", vertical, 0, 0.068, 1, 4),
            ("align hole", above, 0, 0.047, 1, 3),
            ("guide", above - 0.014, 0, 0.026, 0, 4),
            ("enter", (above + seated) / 2, 0, 0.035, 0, 3),
            ("insert", seated, 0, 0.031, 1, 8),
            ("open", seated, 0.55, 0.039, 1, 4),
            ("withdraw", (seated + vertical) / 2, 0.55, 0.075, 0, 3),
            ("up", vertical, 0.55, 0.075, 0, 3),
        )
    seated = max(rim + 0.016, length + 0.003)
    release = 0.46 if grip >= 0.009 else 0.38
    clear = rim + length + 0.038
    return (
        ("vertical", vertical, 0, 0.078, 1, 3),
        ("align hole", above, 0, 0.046, 1, 3),
        ("enter", (above + seated) / 2, 0, 0.031, 1, 6),
        ("insert", seated, 0, 0.031, 2, 6),
        ("open", seated, release, 0.046, 4, 3),
        ("withdraw", (seated + clear) / 2, release, 0.046, 1, 3),
        ("up", clear, release, 0.046, 1, 3),
    )


def tube_path(c, side, prev, tube, hole, rim=RACK_Z, grip=0.011):
    src, yaw, length = tube
    base = c.robot[side]
    az = atan2(*(hole - base[0][:2])[::-1])
    # Pen insertion shares this primitive but uses a taller holder and
    # a thinner grasp. Keep its original pickup and release settings.
    stages = _insertion_stages(rim, length, grip)
    rack = rim == RACK_Z
    biases = (0, 0.25, -0.25)
    if not rack:
        biases += (0.48, -0.48, 0.66, -0.66)
    opening = 0.62 if rack else 0.52
    # At pickup local +Z runs along the tube toward its cap. Decreasing
    # pitch from pi/2 to zero takes this vector to world +Z.
    for flip in (0, pi):
        jaw = yaw + pi / 2 + flip
        high = down(c, side, src, 0.127 if rack else 0.151, jaw, prev, 2 * pi)
        if high is None and not rack:
            high = down(c, side, src, 0.127, jaw, prev, 2 * pi)
        if high is None:
            continue
        low = down(c, side, src, grip, jaw, high, 2 * pi)
        if low is None:
            continue
        # At extended reach the pickup frame may tilt slightly. Preserve the
        # measured axis in tool coordinates and map the cap to world +Z.
        local = chain(low, base)[-1][1].T @ np.r_[direction(yaw), 0.0]
        sign = 1 if flip == 0 else -1
        correction = rot(1, atan2(-sign * local[0], sign * local[2]))
        for bias in biases:
            path = [
                move("tube hover", side, high, opening, 0.17 if rack else 0.095),
                move("grip tube", side, low, opening, 0.068 if rack else 0.048, 2),
                move("pinch", side, low, 0, stay=3 if rack else 4),
                move("lift tube", side, high, 0, 0.077 if rack else 0.059, 1),
            ]
            q = high
            upright = R_side(az + bias, 0, flip) @ correction
            # Rotate the gripper about the held section, well above the rack.
            for label, z, g, speed, stay, minimum in stages:
                # Reversing both jaw and top axes at pickup also reverses
                # the local tube direction. Use the same roll at insertion.
                joint = solve_ik(
                    base, [*hole, c.z + z], upright, length=0.145, iterations=0
                )
                if joint is None or abs(joint[5] - q[5]) > pi:
                    break
                path.append(move(label, side, joint, g, speed, stay, minimum))
                q = joint
            else:
                return path


def _rim_centers(patch, valid):
    """Fit circles in the rectified top plane, in millimetres."""
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    blue = _blue(h, s, v)
    dark = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) < 142
    # Include the shadowed blue inner wall up to the bright top edge.
    # Also keep the chromatic boundary for holes with a bright floor.
    masks = [~blue | (v < 158), ~blue, dark]
    centers = []
    for mask in masks:
        contours = cv2.findContours(
            np.uint8(mask & (valid > 0)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )[0]
        for t in contours:
            x, y, w, height = cv2.boundingRect(t)
            if not (15 <= w <= 39 and 15 <= height <= 39):
                continue
            points = t[:, 0].astype(float)
            # A long spur into a divider biases a minimum enclosing circle.
            # Refit using only points near the dominant circular boundary.
            center = np.array([x + (w - 1) / 2, y + (height - 1) / 2])
            for tolerance in (3.0, 1.5):
                d = np.linalg.norm(points - center, axis=1)
                keep = points[abs(d - np.median(d)) < tolerance]
                if len(keep) < 32:
                    break
                fit = np.linalg.lstsq(
                    np.c_[2 * keep, np.ones(len(keep))],
                    np.sum(keep**2, axis=1),
                    rcond=None,
                )[0]
                center = fit[:2]
            else:
                d = np.linalg.norm(points - center, axis=1)
                radius = np.median(d)
                if not (8 < radius < 18 and np.percentile(abs(d - radius), 75) < 1.3):
                    continue
                if cv2.contourArea(t) < 0.74 * pi * radius**2:
                    continue
                centers.append((radius, center))
    # Prefer the outer aperture to a concentric shadow or the far edge
    # of the bore. A floor visible through a tilted hole is off-center.
    unique = []
    for _, center in sorted(centers, key=lambda p: -p[0]):
        if all(np.linalg.norm(center - p) > 8 for p in unique):
            unique.append(center)
    return unique


def refine_holes(c, side, holes):
    """Fit a common pitch and yaw to the visible rows in the wrist view."""
    mid = holes[1]
    patch, valid = c.wrist_metric_patch(side, mid, RACK_Z, 0.109, 1000, True)
    centers = _rim_centers(patch, valid)
    if len(centers) < 2:
        return holes
    points = (np.array(centers) - len(patch) // 2) * [0.001, -0.001]
    step = (holes[2] - holes[0]) / 4
    pitch = np.linalg.norm(step)
    axis = step / pitch
    cross = np.array([-axis[1], axis[0]])
    # Each pair of apertures on the same row votes for a step vector.
    # Use differences so an unknown offset between rows cancels out.
    votes = []
    for i, p in enumerate(points):
        for delta in points[:i] - p:
            n = round(delta @ axis / pitch)
            if 1 <= abs(n) <= 5 and np.linalg.norm(
                delta - n * step
            ) < 0.006 + 0.003 * abs(n):
                votes.append(delta / n)
    if not votes:
        return holes
    fitted = np.median(votes, axis=0)
    if np.linalg.norm(fitted - step) > 0.005:
        return holes
    # Find the target row's translation modulo the pitch. A six-column
    # rack may also show one opening beyond the five selected columns.
    index = np.rint(points @ fitted / (fitted @ fitted)).astype(int)
    shifts = points - index[:, None] * fitted
    visible = (abs(shifts @ cross) < 0.020) & (abs(index) <= 3)
    groups = []
    for delta in shifts[visible]:
        inliers = visible & (np.linalg.norm(shifts - delta, axis=1) < 0.004)
        shift = np.mean(shifts[inliers], axis=0)
        groups.append((inliers.sum(), np.linalg.norm(shift), shift))
    if not groups:
        return holes
    count, _, shift = min(groups, key=lambda g: (-g[0], g[1]))
    if count < 2 and len(votes) < 3:
        return holes
    return [mid + shift + i * fitted for i in (-2, 0, 2)]


def _wrist_tube(c, side, tube):
    """Center the jaws on the white cylinder between the tip and cap."""
    src, yaw, length = tube
    patch, valid = c.wrist_metric_patch(side, src, 0.012, 0.095, 1000, True)
    _, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    axis = direction(yaw)
    normal = np.array([-axis[1], axis[0]])
    along = np.arange(-round(length * 1000) + 16, 17)
    across = np.arange(-28, 29)
    xy = along[:, None, None] * axis + across[None, :, None] * normal
    uv = (xy * [1, -1] + len(patch) // 2).astype("f")
    white = cv2.remap(np.uint8((sat < 68) & (val > 148)), uv, None, cv2.INTER_NEAREST)
    visible = cv2.remap(valid, uv, None, cv2.INTER_NEAREST)
    left = white.argmax(1)
    right = len(across) - 1 - white[:, ::-1].argmax(1)
    ok = (
        (right - left >= 14)
        & (right - left <= 33)
        & (left >= 2)
        & (right < len(across) - 2)
    )
    rows = np.flatnonzero(ok)
    rows = rows[
        (visible[rows, left[rows] - 2] > 0) & (visible[rows, right[rows] + 2] > 0)
    ]
    if len(rows) < 19 or np.ptp(rows) < 32:
        return tube
    mid = (across[left[rows]] + across[right[rows]]) * 0.5
    slope, offset = np.polyfit(along[rows], mid, 1)
    if abs(offset) > 10 or abs(slope) > 0.16 or np.std(mid - slope * along[rows]) > 1.6:
        return tube
    return src + 0.001 * offset * normal, yaw + np.arctan(slope), length


def _held_axis(c, side, expected):
    """Infer the cylinder axis from its two silhouette lines after lift."""
    view = c.wrists[side]
    p, r = pose(c.state, side)
    # Rectify onto the plane through the pinch, looking just beyond the
    # fingers towards the camera housing (+Z in the gripper frame).
    z = np.arange(15, 38, 0.5)
    y = np.arange(-20, 20.1, 0.2)
    yz = np.stack(np.meshgrid(y, z), axis=-1)
    points = p + TIP * r[:, 0] + 0.001 * yz @ r[:, 1:].T
    uv = view.project(points).astype("f")
    rgb = cv2.remap(view.rgb, uv, None, cv2.INTER_LINEAR)
    _, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    white = (sat < 80) & (val > 115)
    left = y[white.argmax(1)]
    right = y[len(y) - 1 - white[:, ::-1].argmax(1)]
    ok = (left > -19) & (right < 19) & (right - left > 18) & (right - left < 30)
    if ok.sum() < 32 or np.ptp(z[ok]) < 17:
        return
    origin = 1000 * (r.T @ (view.org - p))
    depth = 1000 * TIP - origin[0]
    dz = z[ok] - origin[2]
    edges = np.column_stack((left[ok], right[ok]))
    slope, intercept = np.polyfit(dz, edges, 1)
    if np.std(edges - dz[:, None] * slope - intercept, axis=0).max() > 0.20:
        return
    # Each edge defines a plane through the wrist camera. The cylinder
    # axis is parallel to their intersection, including out-of-plane tilt.
    normals = np.column_stack((intercept - origin[1], [-depth, -depth], slope * depth))
    axis = np.cross(*normals)
    if np.linalg.norm(axis) < 1e-6:
        return
    axis /= np.linalg.norm(axis)
    axis *= np.sign(axis @ expected)
    if 0.012 < np.linalg.norm(axis - expected) < 0.12:
        return axis


def _level_tube(c, side, tube, path):
    """Reorient the entire descent only if the measured axis is reachable."""
    base = c.robot[side]
    pickup = chain(path[1].goals[side][0], base)[-1][1]
    expected = pickup.T @ np.r_[direction(tube[1]), 0]
    measured = _held_axis(c, side, expected)
    if measured is None:
        return path
    # Shortest rotation from measured to expected in the gripper frame.
    cross = np.cross(measured, expected)
    angle = np.arcsin(np.linalg.norm(cross))
    correction = cv2.Rodrigues(cross * (angle / np.sin(angle)))[0]
    adjusted = path[:4]
    for step in path[4:]:
        q, grip = step.goals[side]
        p, r = chain(q, base)[-1]
        target = solve_ik(base, p + TIP * r[:, 0], r @ correction, iterations=0)
        if target is None or np.max(abs(target - q)) > 0.35:
            return path
        adjusted.append(
            move(step.label, side, target, grip, step.speed, step.stay, step.minimum)
        )
    return adjusted


def _turn(c, side, tube, path):
    """Keep the bottom above the rim during the joint-space rotation."""
    length = tube[2]
    base = c.robot[side]
    lifted, upright = (path[k].goals[side][0] for k in (3, 4))
    # The final vertical pose includes the post-lift tilt correction.
    axis = chain(upright, base)[-1][1][2]
    p, r = chain(0.4 * lifted + 0.6 * upright, base)[-1]
    center = p + TIP * r[:, 0]
    center[2] = c.z + RACK_Z + 0.050 + length * (r @ axis)[2]
    return solve_ik(base, center, r, iterations=0)


def _place_tube(agent, side, tube, hole, path):
    c = agent.camera
    # A fully closed gripper after the lift is an empty pickup. Reopen
    # above the same tube and reacquire the axis before using its slot.
    yield None
    for attempt in range(2):
        # The failed lift already supplied fresh RGB at hover height.
        refined = _wrist_tube(agent.camera, side, tube)
        if refined is not tube:
            adjusted = tube_path(c, side, agent.joints(side), refined, hole)
            # Never reverse the jaws halfway down if refinement crosses
            # a roll limit and the new IK plan uses the opposite flip.
            if (
                adjusted
                and abs(adjusted[0].goals[side][0][5] - agent.joints(side)[5]) < 0.4
            ):
                path, tube = adjusted, refined
        yield from path[1:4]
        yield None
        if agent.aperture(side) > 0.022:
            path = _level_tube(agent.camera, side, tube, path)
            turn = _turn(c, side, tube, path)
            if turn is not None:
                yield move("turn tube", side, turn, 0, 0.108)
            yield from path[4:]
            return
        yield move("miss", side, path[3].goals[side][0], 0.62 if not attempt else 1.0)


def insert(agent):
    c = agent.camera
    bodies, holes = tubes(c)
    if not bodies:
        return
    # Work far to near for each arm, even when all picks use one arm.
    # Otherwise the palm can brush a seated cap on the way to a far hole.
    jobs = []
    for tube, hole in zip(bodies, holes):
        side = arms(c, tube[0], hole)[0]
        jobs.append((side, tube, hole))
    jobs.sort(
        key=lambda job: (job[0], -np.linalg.norm(job[2] - c.robot[job[0]][0][:2]))
    )
    side = jobs[0][0]
    # A centered downward grasp hides the very row being measured behind
    # the finger masks. Keep the row just beyond the open jaws.
    row = holes[2] - holes[0]
    jaw = atan2(row[1], row[0])
    look = holes[1] - 0.050 * direction(jaw + pi / 2)
    scan = down(c, side, look, 0.161, jaw + pi, agent.joints(side), 2 * pi)
    if scan is not None:
        yield from agent.switch(side)
        yield move("inspect holes", side, scan, 1.0, 0.135, 1)
        yield None
        refined = refine_holes(agent.camera, side, holes)
        for hole, center in zip(holes, refined):
            hole[:] = center
    for preferred, tube, hole in jobs:
        for side in sorted(c.robot, key=lambda s: s != preferred):
            path = tube_path(c, side, agent.joints(side), tube, hole)
            if not path:
                continue
            hover = path[0]
            # Overlap the previous empty arm's return with the new
            # approach on the opposite side of the table.
            if agent.last and agent.last != side:
                hover.goals.update(reset(agent, [agent.last]).goals)
            agent.last = side
            yield hover
            yield from _place_tube(agent, side, tube, hole, path)
            break
