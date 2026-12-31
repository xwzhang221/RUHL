"""Seat holed parts on fixed posts. Distances in metres above the table."""

from dataclasses import replace
from math import pi

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .arm import chain, unwrap
from .motion import down, move
from .regions import channels, components
from .skills import Job, arms, direction
from .vision import unique, wrist_servo_refine


def _occluded_nut(c, part):
    """A dark finger can cut a crescent out of the nut's silhouette."""
    center, radius = cv2.minEnclosingCircle(part.contour)
    edge = np.array(center) + [radius, 0]
    xy = c.xy(np.array(center), 0.009)
    diameter = 2 * np.linalg.norm(c.xy(edge, 0.009) - xy)
    if not 0.029 < diameter < 0.056:
        return
    x, y, w, h = cv2.boundingRect(part.contour)
    patch = c.rgb[y : y + h, x : x + w]
    if (patch.max(2) < 65).mean() > 0.15:
        return replace(part, xy=xy, w=diameter, l=diameter)


def fasteners(c):
    h, s, v, valid = channels(c)
    # Keep pale pink/purple separate from neutral hardware. Previously
    # the combined class could contribute at most one nut and one bolt.
    colored = (s > 76) & (v > 80)
    # Pale highlights and saturated edges can belong to the same pink nut.
    # Include violet on the blue boundary and rose on the red boundary.
    neutral = (s < 96) & (v > 177)
    red, green, blue = cv2.split(c.rgb.astype(np.int16))
    lemon = (
        (h >= 18) & (h < 38) & (green > 144) & (green - blue > 27) & (red - green < 48)
    )
    purple = ((h >= 133) | ((h >= 126) & (s < 96))) & (h < 175) & (s > 20) & (v > 97)
    masks = [
        (h >= 38) & (h < 94) & colored,
        ((h >= 18) & (h < 38) & (s > 121) & (v > 156)) | lemon,
        ((h < 6) | (h >= 175)) & (s > 110) & (v > 158),
        (h >= 94) & (h < 133) & colored,
        # Exclude warm wood that can bridge a pale bolt to its shadow.
        (purple | (neutral & (blue >= green - 8))) & ~lemon,
        neutral & ~lemon,
        (s < 70) & (v > 207) & ~lemon,
    ]
    margin = cv2.dilate(np.uint8(valid), np.ones((49, 49), np.uint8)) > 0
    nuts, bolts = [], []
    for index, m in enumerate(masks):
        candidates = list(components(c, m & margin, 0.009, 51))
        pool = [
            a
            for a in candidates
            if 0.016 < a.w < 0.061
            and 0.023 < a.l < 0.092
            and abs(a.xy[0]) < 0.49
            and -0.275 < a.xy[1] < 0.15
            and a.solid > 0.55
            and (index < 5 or (np.ptp(a.color) < 48 and max(a.color) > 189))
        ]
        if index < 4 and len(pool) == 1:
            # Recover only an unmatched color. Keep the full-size
            # components and the normal ranking for complete pairs.
            for part in candidates:
                if (
                    0.30 < part.solid <= 0.55
                    and 0.25 < abs(part.xy[0]) < 0.49
                    and -0.275 < part.xy[1] < 0.15
                ):
                    partial = _occluded_nut(c, part)
                    if partial is not None:
                        pool.append(partial)
        # A finger can split a single bolt into two thin colored slivers.
        for a in pool.copy():
            if a not in pool or a.w >= 0.026:
                continue
            for b in pool:
                if b is a or b.w >= 0.026 or np.linalg.norm(a.xy - b.xy) > 0.054:
                    continue
                hull = cv2.convexHull(np.vstack((a.contour, b.contour)))
                a.xy = (a.xy + b.xy) / 2
                a.w, a.l = sorted(
                    cv2.minAreaRect(c.xy(hull[:, 0], 0.009).astype("f"))[1]
                )
                a.contour = hull
                pool.remove(b)
                break
        if index >= 4:
            # Segment pale highlights jointly, then classify the whole
            # component. Splitting at pixel level breaks the bore outline.
            pool = [
                a
                for a in pool
                if all(np.linalg.norm(a.xy - b.xy) > 0.024 for b in nuts + bolts)
                and (
                    (
                        min(a.color[0], a.color[2]) - a.color[1] > 10
                        or a.color[2] - a.color[1] > 32
                        or (
                            a.color[0] - a.color[1] > 45 and a.color[2] > a.color[1] + 6
                        )
                    )
                    == (index == 4)
                )
            ]
        if len(pool) < 2:
            continue

        def upright(a):
            # Tall fixed bolts project radially away from the head camera.
            radial = a.xy - c.org[:2]
            return (
                a.l / a.w
                + 0.25
                * abs(radial @ direction(a.jaw + pi / 2))
                / max(0.001, np.linalg.norm(radial))
                + a.l * 9
            )

        # A visible bore is stronger evidence of a nut than aspect ratio
        # alone, especially for a bolt viewed nearly along its axis.
        def bore_score(a, mask=m):
            x, y, w, b = cv2.boundingRect(a.contour)
            roi = np.uint8(mask[y : y + b, x : x + w])
            contours, tree = cv2.findContours(
                roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            enclosed = tree is not None and any(
                entry[3] >= 0 and 0.024 * w * b < cv2.contourArea(t) < 0.39 * w * b
                for t, entry in zip(contours, tree[0])
            )

            # The inner thread often keeps the same hue as the face.
            # Use local brightness even when the hole is filled in HSV.
            value = v[y : y + b, x : x + w]
            core = value[b // 3 : 2 * b // 3, w // 3 : 2 * w // 3]
            contrast = np.percentile(value, 85) - np.percentile(core, 20)
            return 0.65 * enclosed + np.clip((contrast - 12) / 50, 0, 1)

        bolt = max(pool, key=lambda a: upright(a) - bore_score(a))
        nut = min(
            (a for a in pool if a is not bolt),
            key=lambda a: upright(a) + 12 * abs(0.038 - a.w) - bore_score(a),
        )
        nuts.append(replace(nut, h=0.016))
        bolts.append(
            replace(
                bolt,
                xy=c.xy(
                    np.mean(cv2.boxPoints(cv2.minAreaRect(bolt.contour)), 0), 0.022
                ),
                h=0.042,
            )
        )
    if not nuts:
        return []
    # Pair only within a color family. Reject incidental specular
    # components before scheduling any irreversible placements.
    pairs = list(zip(nuts, bolts))

    def cost(pair):
        nut, bolt = pair
        return (
            np.linalg.norm(nut.color - bolt.color) / 180
            + 9 * abs(nut.w - bolt.w)
            + abs(nut.l / nut.w - 1.2) * 0.25
            - nut.solid
            - bolt.solid
        )

    pairs.sort(key=cost)
    jobs = []
    for nut, bolt in pairs:
        if any(
            np.linalg.norm(a.xy - b.xy) < 0.024
            for j in jobs
            for a in (j.obj, j.target)
            for b in (nut, bolt)
        ):
            continue
        jobs.append(Job(nut, bolt.xy.copy(), 0.042, "nut", target=bolt))
        if len(jobs) == 3:
            break
    return jobs


def peg_stations(c, base):
    """Order equally spaced stations from shortest to tallest."""
    axis = direction(base.jaw + pi / 2)
    centers = base.xy + np.arange(-1.5, 2)[:, None] * (base.l / 4) * axis
    # Integrate the shaded shaft across its width. A single center ray
    # easily misses a post or hits the shadow of the edge of the board.
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    heights = np.linspace(0.012, 0.066, 28)
    rays = c.project(
        np.concatenate(
            [np.c_[np.tile(p, (len(heights), 1)), c.z + heights] for p in centers]
        )
    ).reshape(4, -1, 2)
    normal = rays[:, -1] - rays[:, 0]
    normal = (
        normal[:, ::-1]
        * [1, -1]
        / np.maximum(1, np.linalg.norm(normal, axis=1, keepdims=True))
    )
    uv = rays[:, :, None] + normal[:, None, None] * np.arange(-4, 5)[:, None]
    samples = cv2.remap(gray, uv.reshape(4, -1, 2).astype("f"), None, cv2.INTER_LINEAR)
    shade = np.where(samples > 105, np.clip(237.0 - samples, 0, 60), 0)
    if shade.sum(axis=1) @ [-3, -1, 1, 3] < 0:
        centers = centers[::-1]
    return centers


def _toy_parts(c):
    h, s, v, _ = channels(c)
    # The color families identify shapes, not capacities. Include both
    # sides of red hue wrap and the projected side faces of broad squares.
    masks = [
        ((h < 17) | (h >= 174)) & (s > 136) & (v > 193),
        (h >= 17) & (h < 43) & (v > 128),
        (h >= 95) & (h < 131),
        (h >= 131) & (h < 165),
    ]
    return [
        unique(
            [
                replace(a, xy=c.xy(a.contour[:, 0], 0.009).mean(0))
                for a in components(c, mask & (s > 90) & (v > 83), 0.009, 55)
                if 0.014 < a.w < 0.081
                and 0.028 < a.l < 0.093
                and -0.255 < a.xy[1] < 0.11
                and abs(a.xy[0]) < 0.49
                and a.solid > 0.46
            ],
            0.029,
            4,
        )
        for mask in masks
    ]


def _toy_groups(families, stations, jaw):
    sizes = np.array([len(g) for g in families])
    # If one view is incomplete, avoid discarding detected pieces to
    # resolve a tie. Reassign after collecting the other head views.
    delta = sizes[:, None] - np.arange(1, 5)
    row, col = linear_sum_assignment(abs(delta) + 10 * np.maximum(delta, 0))
    jobs = []
    for station, i in sorted(zip(col, row)):
        for level, a in enumerate(families[i][: station + 1]):
            angle = jaw if i == 0 else a.jaw
            if i == 1:
                angle = unwrap(angle, jaw, pi / 2)
            if i == 3:
                # Five equivalent pairs of outer tips. A bounding box
                # usually follows a flat of the convex pentagon.
                angle = unwrap(angle + pi / 10, jaw, pi / 5)
            jobs.append(
                Job(
                    replace(a, h=0.012, jaw=angle),
                    stations[station].copy(),
                    0.010 + 0.012 * level,
                    "peg",
                    unwrap(jaw, angle, pi) - angle,
                    clearance=0.010 + (station + 1) * 0.012,
                )
            )
    return jobs


def toy_jobs(c):
    _, s, v, valid = channels(c)
    bases = [
        a
        for a in components(c, (s < 89) & (v > 200) & valid, 0.010, 450, 5)
        if -0.25 < a.xy[1] < 0.04
        and 0.155 < a.l < 0.28
        and 0.04 < a.w < 0.102
        and a.solid > 0.85
        and abs(a.xy[0]) < 0.21
    ]
    if not bases:
        return []
    base = max(bases, key=lambda a: a.l)
    # A pale tip can protrude past the board in the head projection.
    # The short end faces still supply long runs of boundary pixels.
    axis = direction(base.jaw + pi / 2)
    # Pixel centers on the board silhouette span both its top and
    # bottom edges. Back-project at the mid-plane of the 10 mm board.
    corners = c.xy(base.contour[:, 0] + 0.5, 0.005)
    center = cv2.minAreaRect(corners.astype("f"))[0]
    base = replace(base, xy=np.array(center))
    extent = (corners - base.xy) @ axis
    lo, hi = np.percentile(extent, [4, 96])
    base = replace(base, l=hi - lo, xy=base.xy + axis * (hi + lo) / 2)
    jobs = _toy_groups(_toy_parts(c), peg_stations(c, base), base.jaw)
    for job in jobs:
        job.target = base
    return jobs


def _toy_rim(patch, valid, color=None, away=None):
    """Metric circular lip in a 2 px/mm patch. Return the offset in metres.

    Vote across the lip, not for the centroid of the dark interior. A
    same-hue inner wall, visible table or emerging peg moves that centroid.
    Post caps can be either lighter or darker than their surroundings.
    """
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    post = color is None
    if post:
        value = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        support = valid > 0
    else:
        value = v
        hue = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2HSV)[0, 0, 0]
        diff = np.abs(h.astype(float) - hue)
        support = (np.minimum(diff, 180 - diff) < 19) & (s > 63) & (valid > 0)
    n = len(patch) // 2
    limit = min(n - 19, 34 if post else 26)
    if limit < 1 or not support.any():
        return
    value = cv2.GaussianBlur(value.astype("f"), (3, 3), 0.8)
    y, x = np.mgrid[-limit : limit + 1, -limit : limit + 1]
    distance = np.hypot(x, y)
    angles = np.arange(24) * pi / 12
    unit = np.column_stack((np.cos(angles), np.sin(angles)))

    def sample(img, radius):
        return np.stack(
            [
                img[
                    n + j - limit : n + j + limit + 1, n + i - limit : n + i + limit + 1
                ]
                for i, j in np.rint(radius * unit).astype(int)
            ]
        )

    best = 0
    result = None
    for radius in range(5 if post else 7, 13 if post else 16):
        inner = sample(value, radius - 2)
        contrast = sample(value, radius + 2) - inner
        if post:
            contrast = abs(contrast)
        good = sample(support, radius + 3) & (sample(valid, radius - 2) > 0)
        votes = np.clip(contrast / (38 if post else 100), 0, 1) * good
        score = votes.mean(0) - 0.0015 * distance
        if post:
            # Shaft silhouettes have strong edges too, but do not bound
            # a uniform disk. Require evidence on both sides of the cap.
            score -= np.minimum(inner.std(0) / 55, 0.5)
            score += 0.4 * np.minimum(votes[:12], votes[12:]).mean(0)
            if away is not None and np.linalg.norm(away) > 1e-6:
                score += votes[unit @ away > 0].mean(0)
        j, i = np.unravel_index(score.argmax(), score.shape)
        if score[j, i] > best and votes[:, j, i].mean() > (0.52 if post else 0.37):
            best = score[j, i]
            result = np.array([x[j, i], y[j, i]]), radius
    if result is None:
        return
    center, radius = result
    # Subpixel radial edge locations matter for depth: one pixel of
    # disparity at inspection distance can move the tip by over 1 mm.
    distances = radius + np.arange(-3, 3.1, 0.25)
    uv = n + center + unit[:, None] * distances[:, None]
    radial = cv2.remap(value, uv.astype("f"), None, cv2.INTER_LINEAR)
    gradient = radial[:, 4:] - radial[:, :-4]
    weight = np.maximum((abs(gradient) if post else gradient) - 3, 0)
    strength = weight.sum(1)
    active = strength > 24
    if active.sum() >= 14:
        shifts = weight @ (distances[2:-2] - radius) / np.maximum(strength, 1)
        design = np.c_[unit, np.ones(len(unit))]
        correction = np.linalg.lstsq(design[active], shifts[active], rcond=None)[0]
        center = center + np.clip(correction[:2], -1, 1)
    return center * [0.0005, -0.0005]


def _toy_hole(c, side, xy, z, color):
    patch, valid = c.wrist_metric_patch(side, xy, z, 0.045, 2000, True)
    d = _toy_rim(patch, valid, color)
    if d is not None:
        return xy + d


def _toy_star_mask(c, side, xy, z, half):
    patch, valid = c.wrist_metric_patch(side, xy, z, half, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    return (h > 128) & (h < 170) & (s > 75) & (v > 78) & (valid > 0)


def _toy_find_star(c, side, xy, z):
    """Reacquire a star pushed beyond the local bore search by a missed pinch."""
    mask = _toy_star_mask(c, side, xy, z, 0.075)
    offsets = []
    for t in cv2.findContours(
        np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        center, radius = cv2.minEnclosingCircle(t)
        delta = (np.array(center) - len(mask) // 2) * [0.001, -0.001]
        if (
            20 < radius < 33
            and cv2.contourArea(t) > 650
            and np.linalg.norm(delta) < 0.043
        ):
            offsets.append(delta)
    if offsets:
        return xy + min(offsets, key=np.linalg.norm)
    return xy


def _toy_star_jaw(c, side, xy, z, jaw):
    """Close across one tip and the opposing notch to resist rotation."""
    face = _toy_star_mask(c, side, xy, z, 0.036)
    y, x = np.nonzero(face)
    p = (x - len(face) // 2) - 1j * (y - len(face) // 2)
    outer = p[(abs(p) > 14) & (abs(p) < 31)]
    if len(outer) > 100:
        vote = np.mean(np.exp(5j * np.angle(outer)))
        if abs(vote) > 0.23:
            # Opposite jaws are interchangeable on a disk, but the
            # star has a tip on one side and a notch on the other.
            tip = np.angle(vote) / 5
            angle = unwrap(tip, jaw, 2 * pi / 5)
            return angle, direction(angle)
    return jaw, np.zeros(2)


def _toy_stereo(first, second, side, points, z):
    """Intersect wrist rays through detections rectified at nominal z."""
    views = [c.wrists[side] for c in (first, second)]
    if np.linalg.norm(views[0].org - views[1].org) < 0.035:
        return
    uv = [v.project([*p, v.z + z]) for p, v in zip(points, views)]
    xyz = views[0].triangulate(uv[0], views[1], uv[1])
    if xyz is not None and all(
        np.linalg.norm(v.project(xyz) - u) < 2 for v, u in zip(views, uv)
    ):
        return xyz - [0, 0, first.z]


def _toy_tips(views, side, stations):
    """Measure caps at two baselines and use the rigid board to fill gaps."""
    heights = 0.010 + 0.012 * np.arange(1, 5)
    hits = {}
    for i, (center, z) in enumerate(zip(stations, heights)):
        points = []
        for c in views:
            patch, valid = c.wrist_metric_patch(side, center, z, 0.031, 2000, True)
            away = (center - c.wrists[side].org[:2]) * [1, -1]
            d = _toy_rim(patch, valid, away=away)
            if d is not None:
                points.append(center + d)
        if len(points) == 2:
            xyz = _toy_stereo(*views, side, points, z)
            if (
                xyz is not None
                and 0.012 < xyz[2]
                and abs(xyz[2] - z) < 0.010 + 0.005 * i
                and np.linalg.norm(xyz[:2] - center) < 0.013
            ):
                hits[i] = xyz
        elif len(points) == 1 and np.linalg.norm(points[0] - center) < 0.009:
            hits[i] = np.r_[points[0], z]
    if len(hits) >= 2:
        # Fit the longest supported baseline. Reject a specular blob or a
        # shaft edge that would bend the row or change the pitch.
        fits = []
        for i, start in hits.items():
            for j, end in hits.items():
                if i >= j:
                    continue
                step = (end - start) / (j - i)
                if not 0.007 < step[2] < 0.020:
                    continue
                model = start + (np.arange(4) - i)[:, None] * step
                if not 0.011 < model[0, 2] < 0.035 or not 0.029 < model[3, 2] < 0.090:
                    continue
                if np.max(np.linalg.norm(model[:, :2] - stations, axis=1)) > 0.016:
                    continue
                inliers = [
                    k for k in hits if np.linalg.norm(hits[k] - model[k]) < 0.003
                ]
                if len(inliers) == 2:
                    pitch = stations[1] - stations[0]
                    if np.linalg.norm(step[:2] - pitch) > 0.001:
                        continue
                    if abs(model[0, 2] - step[2] - 0.010) > 0.002:
                        continue
                fits.append((len(inliers), j - i, inliers))
        if fits:
            ids = max(fits)[2]
            line = np.polyfit(ids, [hits[k] for k in ids], 1)
            return line[1] + np.arange(4)[:, None] * line[0]


def _toy_hover(agent, side, q, opening):
    # Once clear of the board the outgoing arm can park while the
    # incoming arm goes to its source. Both follow the same interpolation.
    step = move("toy hover", side, q, opening, 0.135, 2)
    if agent.last and agent.last != side:
        step.goals[agent.last] = (agent.home[agent.last + "_arm_joint_state"], 1)
    agent.last = side
    return step


def _toy_transfer(agent, job, thicknesses, registered, retry=True):
    a = job.obj
    jaw = a.jaw + job.turn
    grip = 0.0065 if retry else 0.0055
    high = max(0.099, job.clearance + 0.033)
    for side in arms(agent.camera, a.xy, job.dst):
        c = agent.camera
        star = min(a.color[0], a.color[2]) > a.color[1] + 50
        bar = a.color[2] > max(a.color[:2]) + 45 and not star
        jaw = unwrap(jaw, pi / 2, pi)
        angle = jaw if star else unwrap(a.jaw, jaw, pi)
        a = replace(a, jaw=angle, h=0.012 if star or not registered else a.h)
        # Keep the wrist on the same side of the tip during approach
        # and transport. A half-turn changes the oblique bore view.
        hover = down(
            c, side, a.xy, high, a.jaw, agent.joints(side), pi if bar else 2 * pi
        )
        if hover is None:
            continue
        opening = np.clip((a.w + 0.026) / 0.088, 0.62, 1)
        # A narrow bar can sit next to another piece. Keep the pads
        # close on approach, then open fully after seating.
        if bar:
            opening = 0.53
        yield _toy_hover(agent, side, hover, opening)
        yield None
        c = agent.camera
        source = a.xy
        if star and not retry:
            source = _toy_find_star(c, side, source, a.h)
        xy = _toy_hole(c, side, source, 0.012 if bar else a.h, a.color)
        if xy is None:
            xy = source
        elif registered and not star and not bar and len(thicknesses) < 3:
            # A few mm of height error look like lateral slip in the
            # close oblique wrist view. Calibrate before touching the toy.
            near = down(c, side, xy, 0.020, a.jaw, hover)
            if near is not None:
                yield move("toy measure", side, near, opening, 0.069, 2, 6)
                yield None
                second = agent.camera
                point = _toy_hole(second, side, xy, a.h, a.color)
                if point is not None:
                    xyz = _toy_stereo(c, second, side, [xy, point], a.h)
                    if xyz is not None and 0.006 < xyz[2] < 0.021:
                        thicknesses.append(xyz[2])
                        a.h = float(np.median(thicknesses))
                        xy = xyz[:2]
                hover = near
        if not registered:
            a.h = 0.010
        if star:
            angle, axis = _toy_star_jaw(c, side, xy, a.h, a.jaw)
            a = replace(a, jaw=angle)
            grip = 0.004
            if not retry:
                a.jaw += np.copysign(2 * pi / 5, jaw - angle)
                axis = direction(a.jaw)
            # Center the pads between the two contact surfaces. Their
            # midpoint lies about 5 mm toward the outer point.
            xy = xy + 0.0048 * axis
        low = down(c, side, xy, grip, a.jaw, hover)
        if low is None:
            continue
        lift = down(c, side, xy, high, a.jaw, low)
        if lift is None:
            continue
        carry = down(c, side, job.dst, high, jaw, lift)
        if carry is None:
            continue

        def landing(center, c=c, side=side, carry=carry, grip=grip):
            # Bound the bow of a joint-space chord through the entry.
            # Keep the fingers across the board, clear of adjacent stacks.
            # Release after 7 mm of engagement. For a deep empty post
            # gravity can finish the slide without dragging the fingers.
            seat = max(job.z + grip + 0.003, job.clearance + grip - 0.007)
            entry = max(job.clearance + grip + 0.012, seat + 0.006)
            route = []
            prev = carry
            for z in np.linspace(entry, seat, 1 + int(np.ceil((entry - seat) / 0.016))):
                q = down(c, side, center, z, jaw, prev)
                if q is None:
                    return
                route.append(q)
                prev = q
            return route

        route = landing(job.dst)
        if route is None:
            continue
        if star:
            opening = 0.91
        if bar:
            # Keep the joint-space chord short near the table. Side
            # contact on descent or lift slides the bar along its flats.
            near = down(c, side, xy, 0.034, a.jaw, low)
            if near is not None:
                yield move("toy approach", side, near, opening, 0.07, 1, 5)
        yield move("toy touch", side, low, opening, 0.064, 2, 6)
        if star:
            yield move("toy narrow", side, low, 0.64, stay=1)
        yield move("toy pinch", side, low, 0, stay=4)
        if bar and near is not None:
            yield move("toy extract", side, near, 0, 0.045, 1, 5)
        for step in (
            move("toy lift", side, lift, 0, 0.071, 1, 12 if star else 6),
            move("toy carry", side, carry, 0, 0.082 if bar else 0.106, 2, 6),
        ):
            yield step
            yield None
            if agent.aperture(side) < 0.085:
                yield move("miss", side, agent.joints(side), 1)
                if not retry:
                    return False
                # Reacquire near the source. Never count a failed lift
                # as a layer or lower a bare gripper onto a post.
                next_job = replace(job, obj=replace(job.obj, xy=source if star else xy))
                return (
                    yield from _toy_transfer(
                        agent, next_job, thicknesses, registered, False
                    )
                )
        # Measure slip in the *landing* orientation. Use observed joints,
        # so tracking lag is not mistaken for a grasp offset.
        c = agent.camera
        p, r = chain(c.state[side + "_arm_joint_state"], c.robot[side])[-1]
        tip = p + 0.145 * r[:, 0]
        hole = _toy_hole(c, side, tip[:2], tip[2] - c.z + a.h - grip, a.color)
        if hole is not None and (star or bar or registered):
            offset = tip[:2] - hole
            # Depth error projects along the wrist viewing direction.
            # With poor depth support only the jaw component is reliable.
            # On a star the opposing notch shifts the center by ~5 mm.
            if bar and not registered:
                # A narrow rectangle can slide along its long axis.
                # In the wrist view, discount the apparent shift from
                # rectifying a centered grip at nominal face height.
                tangent = np.array([-r[1, 1], r[0, 1]])
                slip = offset @ tangent - 0.0025
                offset = np.clip(slip, -0.005, 0.005) * tangent
            elif not registered:
                axis = direction(jaw)
                offset = np.clip(offset @ axis, -0.006, 0.006) * axis
            corrected = landing(job.dst + offset)
            if corrected is not None:
                route = corrected
        yield move("toy align", side, route[0], 0, 0.059, 2, 5)
        for q in route[1:]:
            yield move("toy seat", side, q, 0, 0.020, stay=1, minimum=4)
        yield move("toy release", side, route[-1], max(opening, 0.62), stay=3)
        yield move("toy withdraw", side, carry, 1, 0.090, minimum=5)
        return True
    return False


def inspect_pegs(agent, jobs):
    """Inspect the board and consume the toy queue here. Agent.run sends
    any remaining jobs to the shared nut installer and handles final reset.
    """
    if not jobs:
        return
    base = jobs[0].target
    stations = peg_stations(agent.camera, base)
    axis = direction(base.jaw + pi / 2)
    families = _toy_parts(agent.camera) if len(jobs) < 10 else None
    tips = None
    for side in arms(agent.camera, base.xy, base.xy):
        scans = []
        for offset in (-0.041, 0.041):
            scan = down(
                agent.camera,
                side,
                base.xy + offset * axis,
                0.205,
                base.jaw + pi / 2,
                agent.joints(side),
            )
            if scan is None:
                break
            scans.append(scan)
        if len(scans) != 2:
            continue
        views = []
        agent.last = side
        for scan in scans:
            yield move("inspect posts", side, scan, 1, 0.128, 2)
            yield None
            views.append(agent.camera)
            if families is not None:
                for group, more in zip(families, _toy_parts(agent.camera)):
                    group[:] = unique(group + more, 0.029, 4)
        tips = _toy_tips(views, side, stations)
        break
    if families is not None:
        jobs[:] = _toy_groups(families, stations, base.jaw)

    # The cap may be indistinguishable from the board. Require a row
    # consistent with the pitch and base height before trusting depth.
    registered = tips is not None and np.max(
        np.linalg.norm(tips[:, :2] - stations, axis=1)
    ) < 0.003
    if not registered:
        tips = np.c_[stations, 0.010 + 0.010 * np.arange(1, 5)]
    layer = float(np.mean(np.diff(tips[:, 2])))
    thicknesses = []
    pending = jobs.copy()
    jobs.clear()
    for station, tip in zip(stations, tips):
        group = [j for j in pending if np.linalg.norm(j.dst - station) < 0.001]
        group.sort(key=lambda j: arms(agent.camera, j.obj.xy, station)[0] != agent.last)
        level = 0
        for job in group:
            job.dst = tip[:2]
            job.clearance = tip[2]
            if thicknesses:
                job.obj.h = float(np.median(thicknesses))
            job.z = 0.010 + level * layer
            if (yield from _toy_transfer(agent, job, thicknesses, registered)):
                level += 1


def thread(c, side, xy, z, jaw, prev, *, turns=1, offset=None, extend=False):
    """Three strokes of whole hex flats, with a loaded reverse search.

    xy is the bolt axis. The first grasp may be eccentric. Once released
    the jaws can close symmetrically around the nut on the fixed post.
    """
    steps = []
    span = turns * 2 * pi / 3
    # Nominal commanded lead. Two turns plus 1 mm of initial preload
    # give 18 mm of travel, leaving clearance above the bolt foot.
    pitch = 0.0085
    for cycle in range(3):

        def drive(angle, height, prev, cycle=cycle):
            point = xy
            if not cycle and offset is not None:
                u, v = offset
                point = xy + u * direction(angle) + v * direction(angle + pi / 2)
            return down(c, side, point, height, jaw + angle, prev, 2 * pi)

        if not cycle:
            for label, angle, drop in (
                ("find thread", pi / 9, 0.0006),
                ("engage", 0, 0.001),
            ):
                q = drive(angle, z - drop, prev)
                if q is None:
                    return
                steps.append(move(label, side, q, 0, 0.056, 1, 5))
                prev = q
            z -= 0.001
        # On a high reseat, continue the final loaded sweep while
        # wrist travel permits. No open reindex is needed afterwards.
        extra = 9 if extend and cycle == 2 else 0
        for k in range(1, 10 + extra):
            height = z - pitch * turns * (cycle + k / 9) / 3
            q = drive(-span * k / 9, height, prev)
            if q is None:
                if k > 9:
                    break
                return
            steps.append(move("thread", side, q, 0, 0.095, minimum=3))
            prev = q
        # Open directly to release width on the last stroke. The two
        # intermediate resets need only enough clearance for the corners.
        steps.append(move("unclamp", side, prev, 0.69 if cycle < 2 else 0.83))
        if cycle < 2:
            # Short directed arcs keep the open roll continuous. Two ticks
            # per arc avoid the peak velocity of one long smoothstep. For
            # two turns this puts regrip just before the observation boundary
            # (45 loaded + 4 open + 10 index + 4 close = 63 commands).
            arcs = 5 if turns == 2 else 3
            for k in reversed(range(arcs)):
                q = down(c, side, xy, height, jaw - k * span / arcs, prev, 2 * pi)
                if q is None:
                    return
                steps.append(move("index", side, q, 0.69, 0.44, minimum=2))
                prev = q
            steps.append(move("regrip", side, prev, 0))
    return steps


def _screw_rim(patch, valid, face=None):
    """Fit a circular lip in a 1 px/mm patch, including broken arcs.

    A bore darkens inward, whereas a cap can contrast in either direction.
    Reject isolated highlights and finger boundaries by requiring support
    from opposite sides. Use the local gradient for subpixel refinement.
    """
    n = len(patch) // 2
    if n < 35 or np.count_nonzero(valid) < 450:
        return
    value = patch.max(axis=2).astype("f")
    if np.ptp(value) < 10:
        return
    angles = np.arange(32) * pi / 16
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    y, x = np.mgrid[-19:20, -19:20]
    dist = np.hypot(x, y)

    def sample(img, r):
        return np.stack(
            [
                img[n + j - 19 : n + j + 20, n + i - 19 : n + i + 20]
                for i, j in np.rint(r * unit).astype(int)
            ]
        )

    best = 0
    result = None
    for r in range(7, 13):
        inner = sample(value, r - 1.5)
        contrast = sample(value, r + 1.5) - inner
        good = (sample(valid, r - 2) > 0) & (sample(valid, r + 2) > 0)
        if face is None:
            contrast = abs(contrast)
        else:
            good &= sample(face, r + 3) > 0
        votes = np.clip((contrast - 6) / 36, 0, 1) * good
        paired = np.minimum(votes[:16], votes[16:]).mean(0)
        score = votes.mean(0) + paired * 0.5
        score -= 0.005 * dist + 0.019 * abs(r - 9)
        score[(dist > 19) | (paired < 0.1)] = 0
        j, i = np.unravel_index(score.argmax(), score.shape)
        if score[j, i] > best and votes[:, j, i].mean() > 0.34:
            best = score[j, i]
            result = np.array([x[j, i], y[j, i]], float), r
    if result is None:
        return
    center, radius = result
    radii = radius + np.arange(-2.75, 2.8, 0.25)
    uv = (n + center + unit[:, None] * radii[:, None]).astype("f")
    profiles = cv2.remap(value, uv, None, cv2.INTER_LINEAR)
    gradient = profiles[:, 4:] - profiles[:, :-4]
    weight = np.maximum((abs(gradient) if face is None else gradient) - 3, 0)
    strength = weight.sum(1)
    active = (strength > 24) & (
        cv2.remap(valid, uv, None, cv2.INTER_NEAREST).min(1) > 0
    )
    if active.sum() >= 14:
        shifts = weight @ (radii[2:-2] - radius) / np.maximum(strength, 1)
        design = np.c_[unit, np.ones(len(unit))]
        correction = np.linalg.lstsq(design[active], shifts[active], rcond=None)[0]
        center += np.clip(correction[:2], -1.25, 1.25)
    return center


def _nut_flats(patch, valid, face):
    """Locate all six flats when thread shadows displace the apparent hole."""
    n = len(patch) // 2
    if n < 43:
        return
    value = cv2.GaussianBlur(patch, (3, 3), 0.65)
    dx = cv2.Sobel(value, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(value, cv2.CV_32F, 0, 1)
    edges = np.minimum(np.hypot(dx, dy).max(2) / 160, 1)
    kernel = np.ones((5, 5), np.uint8)
    edges[cv2.erode(valid, kernel) == 0] = 0
    edges *= cv2.dilate(face, kernel)
    if np.count_nonzero(edges > 0.4) < 70:
        return
    y, x = np.mgrid[-18:19, -18:19]
    roi = edges[n - 43 : n + 44, n - 43 : n + 44]
    best = 0.57
    result = None
    for deg in range(0, 60, 5):
        angle = np.deg2rad(deg) + np.arange(6) * pi / 3
        vertices = np.c_[np.cos(angle), np.sin(angle)]
        for radius in range(18, 25):
            template = np.zeros((51, 51), np.uint8)
            corners = np.int32(np.rint((25 + radius * vertices) * 16))
            cv2.polylines(template, [corners], True, 255, 1, cv2.LINE_AA, 4)
            scores = (
                cv2.matchTemplate(roi, template.astype("f"), cv2.TM_CCORR)
                / template.sum()
            )
            scores -= 0.003 * np.hypot(x, y) + 0.01 * abs(radius - 21)
            j, i = np.unravel_index(scores.argmax(), scores.shape)
            if scores[j, i] > best:
                best = scores[j, i]
                center = np.array([i - 18, j - 18], float)
                if 0 < i < 36 and 0 < j < 36:
                    local = scores[j - 1 : j + 2, i - 1 : i + 2]
                    ends = np.array([local[1, ::2], local[::2, 1]])
                    center += (ends[:, 1] - ends[:, 0]) / np.maximum(
                        4 * best - 2 * ends.sum(1), 1e-6
                    )
                result = center, pi / 6 - angle[0]
    return result


def _fallen_hex(patch, valid, face, value, a):
    # Thread shadows can leave no closed contour on a bright nut.
    # Restrict the hex search to isolated same-color components.
    for t in cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(t)
        if not (26 < min(w, h) and max(w, h) < 68):
            continue
        i, j = x + w // 2, y + h // 2
        roi = np.s_[max(0, j - 45) : j + 46, max(0, i - 45) : i + 46]
        if patch[roi].shape[:2] != (91, 91):
            continue
        flats = _nut_flats(patch[roi], valid[roi], face[roi])
        if flats is None:
            continue
        d, jaw = flats
        center = d + [i, j]
        offset = center - len(patch) // 2
        if not 36 < np.linalg.norm(offset) < 87:
            continue
        yy, xx = np.ogrid[: len(face), : len(face)]
        radius = np.hypot(xx - center[0], yy - center[1])
        rim = np.median(patch[(radius > 12) & (radius < 16)], axis=0)
        if (
            np.linalg.norm(rim / max(rim.max(), 1) - a.color / max(np.max(a.color), 1))
            > 0.20
        ):
            continue
        if np.percentile(value[radius < 9], 25) < rim.max() - 18:
            a.jaw = unwrap(jaw, a.jaw, pi / 3)
            return a.xy + offset * [0.001, -0.001]


def bore_center(c, side, a, *, nut=False, fallen=False):
    """Find the enclosed bore on a nut or toy piece in its own top plane."""
    half = 0.109 if fallen else 0.047
    patch, valid = c.wrist_metric_patch(side, a.xy, a.h, half, 1000, True)
    if np.count_nonzero(valid) < 450:
        return
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    color = cv2.cvtColor(np.uint8([[a.color]]), cv2.COLOR_RGB2HSV)[0, 0]
    hue = abs(hsv[:, :, 0].astype(float) - color[0])
    if color[1] > 65:
        face = (
            (np.minimum(hue, 180 - hue) < 17)
            & (hsv[:, :, 1] > 58)
            & (hsv[:, :, 2] > 67)
        )
    else:
        face = (hsv[:, :, 1] < 105) & (hsv[:, :, 2] > 146)
    face = cv2.morphologyEx(
        np.uint8(face & (valid > 0)), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    if nut:
        if not fallen:
            flats = _nut_flats(patch, valid, face)
            if flats is not None:
                d, jaw = flats
                a.jaw = unwrap(jaw, a.jaw, pi / 3)
                return a.xy + d * [0.001, -0.001]
        # Even white-on-white threads have an intensity edge at the lip.
        # Require color support *outside* the circle to reject shadows.
        value = hsv[:, :, 2]
        edges = cv2.Canny(value, 12, 31)
        edges[cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0] = 0
        rings = []
        for mask in (face, edges):
            for t in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                if len(t) < 18:
                    continue
                center, (w, h), _ = cv2.fitEllipse(t)
                if not (10 < w <= h < 28 and w > 0.72 * h):
                    continue
                r = (w + h) / 4
                if cv2.contourArea(t) < 0.60 * pi * r * r:
                    continue
                d = np.array(center) - len(patch) // 2
                dist = np.linalg.norm(d)
                if not (36 < dist < 87 if fallen else dist < 19):
                    continue
                y, x = np.ogrid[: len(face), : len(face)]
                radius = np.hypot(x - center[0], y - center[1])
                ring = (radius > r + 1) & (radius < r + 5)
                if face[ring].mean() < 0.72:
                    continue
                contrast = np.median(value[ring]) - np.percentile(
                    value[radius < r - 1], 35
                )
                if fallen:
                    # A nearby bore may be a different uninstalled pair.
                    rim = np.median(patch[ring], axis=0)
                    chroma = rim / max(rim.max(), 1)
                    expected = a.color / max(np.max(a.color), 1)
                    if contrast < 22 or np.linalg.norm(chroma - expected) > 0.20:
                        continue
                cost = (
                    abs(r - 10)
                    + 0.12 * dist
                    + (h - w) / 2
                    - np.clip(contrast / 30, 0, 3)
                )
                rings.append((cost, d))
        if fallen and not rings:
            return _fallen_hex(patch, valid, face, value, a)
        d = None if fallen else _screw_rim(patch, valid, face)
        if d is None:
            if not rings:
                return
            d = min(rings, key=lambda pair: pair[0])[1]
        # Estimate the closing normal from all visible flats modulo 60°.
        for t in cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            poly = cv2.approxPolyDP(cv2.convexHull(t), 1.6, True)[:, 0]
            if not 5 <= len(poly) <= 8:
                continue
            points = poly - (len(face) // 2 + d)
            if np.linalg.norm(points.mean(0)) > 6:
                continue
            vec = np.roll(points, -1, axis=0) - points
            length = np.linalg.norm(vec, axis=1)
            normals = pi / 2 - np.arctan2(vec[:, 1], vec[:, 0])
            vote = np.average(np.exp(6j * normals), weights=length)
            if abs(vote) > 0.68:
                a.jaw = unwrap(np.angle(vote) / 6, a.jaw, pi / 3)
        return a.xy + d * [0.001, -0.001]

    contours, tree = cv2.findContours(face, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return
    candidates = []
    for t, entry in zip(contours, tree[0]):
        if entry[3] < 0:
            continue
        center, r = cv2.minEnclosingCircle(t)
        delta = (np.array(center) - len(patch) // 2) * [0.001, -0.001]
        if (
            3.3 < r < 13
            and cv2.contourArea(t) > 0.54 * pi * r * r
            and np.linalg.norm(delta) < 0.009
        ):
            candidates.append(delta)
    if candidates:
        return a.xy + min(candidates, key=np.linalg.norm)


def bolt_center(c, side, job, *, strict=False):
    """Fit the circular top independently of the wider foot and shadow."""
    patch, valid = c.wrist_metric_patch(side, job.dst, job.z, 0.041, 1000, True)
    rim = _screw_rim(patch, valid)
    if rim is not None:
        return job.dst + rim * [0.001, -0.001]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # Blue caps can have little luminance contrast, yet a strong V edge.
    value = patch.max(axis=2)
    edges = cv2.Canny(gray, 14, 38) | cv2.Canny(value, 11, 30)
    edges[cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0] = 0
    choices = []
    for t in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        center, r = cv2.minEnclosingCircle(t)
        d = (np.array(center) - len(gray) // 2) * [0.001, -0.001]
        if (
            5.0 < r < 13
            and cv2.contourArea(t) > 0.65 * pi * r * r
            and np.linalg.norm(d) < 0.020
        ):
            choices.append((abs(r - 9) + 150 * np.linalg.norm(d), job.dst + d))
    if choices:
        return min(choices, key=lambda p: p[0])[1]
    # A reflection can split the outer edge of a white cap. Fit its arcs
    # only when most of the circumference is visible in the wrist image.
    arcs = []
    for t in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(t) < 18:
            continue
        center, (w, h), _ = cv2.fitEllipse(t)
        d = (np.array(center) - len(gray) // 2) * [0.001, -0.001]
        if not (10 < w <= h < 25 and w > 0.78 * h and np.linalg.norm(d) < 0.020):
            continue
        points = t[:, 0] - center
        radius = (w + h) / 4
        arc = points[abs(np.linalg.norm(points, axis=1) - radius) < 1.4]
        bins = np.floor(np.arctan2(arc[:, 1], arc[:, 0]) * 8 / pi)
        if len(np.unique(bins)) >= 10:
            arcs.append((abs(radius - 9) + 150 * np.linalg.norm(d), job.dst + d))
    if arcs:
        return min(arcs, key=lambda p: p[0])[1]
    if strict:
        return None
    xy, _, _ = wrist_servo_refine(c, side, job.dst, job.z, 0.019, 0.0, True)
    return xy if np.linalg.norm(xy - job.dst) < 0.011 else job.dst


def _bolt_arc(patch, valid, color):
    """Check a disputed cap against its outer edge, including pale hardware.

    The shaft and hex foot overlap in an oblique view. Use RGB edges
    around the projected cap and require matching color inside the arc.
    The inspection patch has one pixel per mm.
    """
    ref = color / max(np.max(color), 1)
    value = patch.astype("f")
    chroma = value / np.maximum(value.max(2, keepdims=True), 1)
    face = (np.linalg.norm(chroma - ref, axis=2) < 0.32) & (valid > 0)
    dx = cv2.Sobel(value, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(value, cv2.CV_32F, 0, 1)
    edges = np.clip(np.hypot(dx, dy).max(2) / 300, 0, 1)
    edges[cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0] = 0
    y, x = np.mgrid[-25:26, -25:26]
    dist = np.hypot(x, y)
    angles = np.arange(48) * pi / 24
    unit = np.c_[np.cos(angles), np.sin(angles)]
    centers = len(patch) // 2 + np.stack((x, y), axis=-1)

    def sample(image, radius):
        uv = centers + unit[:, None, None, :] * radius
        pixels = cv2.remap(
            image, uv.astype("f").reshape(-1, x.shape[1], 2), None, cv2.INTER_LINEAR
        )
        return pixels.reshape(len(unit), *x.shape).mean(0)

    scores = sample(edges, 11.5) - 0.0015 * dist
    scores[(sample(face.astype("f"), 8) < 0.88) | (dist > 25)] = 0
    j, i = np.unravel_index(scores.argmax(), scores.shape)
    if scores[j, i] > 0.40:
        return np.array([x[j, i], y[j, i]]) * [0.001, -0.001]


def _inspect_bolt(c, side, job):
    center = bolt_center(c, side, job)
    if np.linalg.norm(center - job.dst) > 0.009:
        patch, valid = c.wrist_metric_patch(side, job.dst, job.z, 0.047, 1000, True)
        offset = _bolt_arc(patch, valid, job.target.color)
        if offset is not None and np.linalg.norm(job.dst + offset - center) > 0.005:
            return job.dst + offset
    return center


def _held_nut(c, side, a, dst):
    """Measure fingertip minus bore. Distinguish a hidden bore from zero slip."""
    p, r = chain(c.state[side + "_arm_joint_state"], c.robot[side])[-1]
    tip = p + 0.145 * r[:, 0]
    if np.linalg.norm(tip[:2] - dst) < 0.015:
        held = replace(a, xy=tip[:2], h=tip[2] - c.z + a.h - 0.0065)
        center = bore_center(c, side, held, nut=True)
        if center is not None:
            offset = tip[:2] - center
            length = np.linalg.norm(offset)
            # An edge grasp can shift the bore beyond 6 mm. Saturate the
            # correction radially, rejecting rings outside the finger pads.
            if length <= 0.012:
                return offset * (0.008 / max(length, 0.008))


def _nut_offset(c, side, offset, yaw):
    """Rotate an observed world offset with the directed jaw, including flips."""
    if offset is None:
        return
    r = chain(c.state[side + "_arm_joint_state"], c.robot[side])[-1][1]
    angle = yaw - np.arctan2(r[1, 1], r[0, 1])
    return offset[0] * direction(angle) + offset[1] * direction(angle + pi / 2)


def _nut_top(first, second, side, job):
    """Triangulate the bore lip after release, using the open wrist rewind."""
    a, b = first.wrists[side], second.wrists[side]
    if np.linalg.norm(a.org[:2] - b.org[:2]) < 0.04:
        return
    height = job.z + job.obj.h - 0.009
    rim = replace(job.obj, xy=job.dst, h=height)
    pixels = []
    for camera, view in ((first, a), (second, b)):
        center = bore_center(camera, side, rim, nut=True)
        if center is None:
            return
        pixels.append(view.project([*center, view.z + height]))
    top = a.triangulate(pixels[0], b, pixels[1])
    if top is None or np.linalg.norm(top[:2] - job.dst) > 0.006:
        return
    if any(
        np.linalg.norm(view.project(top) - uv) > 2 for view, uv in zip((a, b), pixels)
    ):
        return
    return top - [0, 0, first.z]


def _turn_nut(agent, side, strokes, opening):
    """Check retention at each regrip and leave time to withdraw and home."""
    for stroke in strokes:
        yield stroke
        if stroke.label == "regrip":
            yield None
            if agent.aperture(side) < 0.72 * opening or agent.frames > 1780:
                return False
    return True


def _reseat_nut(agent, side, job, top, yaw):
    """Regrip a high nut in place without lifting it off partial threads."""
    c = agent.camera
    grip = top[2] - job.obj.h + 0.0065
    pinch = down(c, side, top[:2], grip, yaw, agent.joints(side), 2 * pi)
    if pinch is None:
        return
    seat = min(grip, job.z + 0.003)
    start = down(c, side, job.dst, seat, yaw, pinch, 2 * pi)
    if start is None:
        return
    strokes = thread(c, side, job.dst, seat, yaw, start, extend=agent.frames < 1460)
    if strokes is None:
        return
    retreat = agent.joints(side)
    yield move("return to nut", side, pinch, 0.84, 0.065, 2)
    yield move("repinch", side, pinch, 0, stay=4)
    yield None
    opening = agent.aperture(side)
    # A bare 18 mm shaft spans only about 0.2 of the full opening.
    # A loaded grip can read just under 0.30 even on a flat.
    engaged = opening >= 0.26
    if engaged:
        yield move("reseat", side, start, 0, 0.03, 3, 5)
        engaged = yield from _turn_nut(agent, side, strokes, opening)
    q = agent.joints(side)
    yield move("release", side, q, 0.86, stay=3)
    r = chain(q, c.robot[side])[-1][1]
    clear = down(c, side, job.dst, 0.118, np.arctan2(r[1, 1], r[0, 1]), q)
    if clear is not None:
        yield move("clear nut", side, clear, 0.86, 0.064)
    yield move("withdraw", side, retreat, 1, 0.15)
    return engaged


def install(agent, job, retry=True, *, recovered=False):
    a = job.obj
    nut = job.mode == "nut"
    relay = job.mode == "relay"
    precision = nut or relay

    def recover_loose(side, first=None, yaw=None, *, lost=False):
        yield None
        if agent.frames >= 1700:
            return
        # A bare cap also triangulates close to the axis. Look for a
        # detached, color-matched bore before interpreting that height.
        loose = replace(a, xy=job.dst.copy())
        second = agent.camera
        for view in (second, first):
            if view is None:
                continue
            found = bore_center(view, side, loose, nut=True, fallen=True)
            if found is not None:
                job.obj = replace(loose, xy=found)
                return (yield from install(agent, job, recovered=True))
        if first is not None:
            top = _nut_top(first, second, side, job)
            if top is not None:
                overlap = job.z + a.h - top[2]
                # A lip can sit a few mm *above* the estimated entry
                # plane when the nut balances on the first thread.
                # The stereo axis check excludes a nut lying beside it.
                if -0.008 < overlap <= 0.009:
                    return (yield from _reseat_nut(agent, side, job, top, yaw))
                if not lost:
                    return overlap > 0.009
        if lost:
            # A bare cap can look like a seated nut. After a confirmed
            # aperture loss, look past the post from the opposite azimuth.
            q = agent.joints(side)
            scan = down(second, side, job.dst, 0.175, 0, q)
            if scan is not None:
                scan[5] = q[5] - np.copysign(3.0, q[5])
                yield move("search nut", side, scan, 1, 0.15, 2)
                yield None
                found = bore_center(agent.camera, side, loose, nut=True, fallen=True)
                if found is not None:
                    job.obj = replace(loose, xy=found)
                    return (yield from install(agent, job, recovered=True))

    choices = [job.side] if relay else arms(agent.camera, a.xy, job.dst)
    if nut:
        # Avoid rotating a tilted gripper on a fixed post near full
        # extension. Stage distant nuts in the two-arm overlap first.
        target_side = arms(agent.camera, job.dst, job.dst)[0]
        source_side = arms(agent.camera, a.xy, a.xy)[0]
        base = agent.camera.robot[target_side][0][:2]
        if source_side != target_side and np.linalg.norm(a.xy - base) > 0.56:
            stage = np.array([0.0, -0.235])
            # Use the same two wrist observations and short vertical
            # extraction on both sides of the handoff. The first arm
            # releases on the table without inspecting or turning a post.
            handoff = Job(a, stage, z=0.003, mode="relay", side=source_side)
            if not (yield from install(agent, handoff)):
                return
            a = job.obj = replace(a, xy=stage.copy())
        choices = [target_side] + [k for k in choices if k != target_side]
    for side in choices:
        c = agent.camera
        # The loaded stroke starts at negative wrist roll. Choose equivalent
        # flats on the way in so the nut needn't spin during transport.
        initial = agent.joints(side)
        if precision:
            initial = initial.copy()
            initial[5] = -1.55 if retry else -1.55 + pi / 3
        hover = down(c, side, a.xy, 0.107, a.jaw, initial, pi / 3 if precision else pi)
        if hover is None:
            continue
        yield from agent.switch(side)
        if nut and not recovered:
            scan = down(c, side, job.dst, 0.145, 0.0, agent.joints(side))
            if scan is not None:
                scan[5] = -1.2
                yield move("inspect bolt", side, scan, 1, 0.14, 1)
                yield None
                job.dst = _inspect_bolt(agent.camera, side, job)
        if recovered:
            # Withdrawal already exposed both the loose bore and the fixed
            # bolt. Keep the low fine-centering view before closing again.
            xy = a.xy
        else:
            label = "inspect relay" if relay else "hover"
            yield move(label, side, hover, 0.87, 0.136 if precision else 0.105, 1)
            yield None
            xy = bore_center(agent.camera, side, a, nut=precision)
            if precision and xy is None and not retry:
                # A miss can knock the nut out of the local 19 mm search.
                xy = bore_center(agent.camera, side, a, nut=True, fallen=True)
        if xy is None:
            xy, _, _ = wrist_servo_refine(
                agent.camera, side, a.xy, a.h, a.w, a.jaw, precision or a.l < 1.15 * a.w
            )
            if np.linalg.norm(xy - a.xy) > 0.008 or a.l > 1.55 * a.w:
                xy = a.xy
        if precision:
            near = down(c, side, xy, 0.039, a.jaw, initial, pi / 3)
            if near is not None:
                r = chain(near, c.robot[side])[-1][1]
                a.jaw = unwrap(a.jaw, np.arctan2(r[1, 1], r[0, 1]), pi / 3)
                speed = 0.17 if recovered else 0.1
                yield move("center nut", side, near, 0.84, speed, 1, 5)
                yield None
                close = replace(a, xy=xy)
                refined = bore_center(agent.camera, side, close, nut=True)
                if refined is not None and np.linalg.norm(refined - xy) < 0.009:
                    xy = refined
                    a = close
                    near = down(c, side, xy, 0.039, a.jaw, near)
        jaw = a.jaw + job.turn
        seat = job.z + (0.003 if nut else 0.007)
        low = down(c, side, xy, 0.0065, a.jaw, hover)
        if low is None:
            continue
        lift = down(c, side, xy, 0.131, a.jaw, low)
        if lift is None:
            continue

        # Reserve withdrawal and home on a late recovery.
        turns = 2 if nut and agent.frames < 1550 else 1

        def landing(
            dst, yaw, offset=None, c=c, side=side, lift=lift, seat=seat, turns=turns
        ):
            prev = lift
            if nut:
                # At transport height the wrist can roll through more than
                # pi to leave room for the entire loaded stroke.
                prev = lift.copy()
                prev[5] = 0.0
            point = dst if offset is None else dst + offset
            route = []
            for z in (0.131, max(seat + 0.019, 0.081), seat):
                q = down(c, side, point, z, yaw, prev, 2 * pi if nut else pi)
                if q is None:
                    return
                route.append(q)
                prev = q
            strokes = (
                thread(c, side, dst, seat, yaw, prev, turns=turns, offset=offset)
                if nut
                else []
            )
            if strokes is not None:
                return route, strokes

        # Leave enough wrist travel for the full clockwise stroke.
        for yaw in [jaw + i * pi / 3 for i in (0, 1, -1, 2, -2, 3)] if nut else [jaw]:
            plan = landing(job.dst, yaw)
            if plan is not None:
                route, strokes = plan
                break
        else:
            continue
        yield move("touch", side, low, 0.84, 0.065, 1)
        yield move("pinch", side, low, 0, stay=4)
        if precision and near is not None:
            yield move("extract nut", side, near, 0, 0.041, 1, 5)
        yield move("lift", side, lift, 0, 0.094 if precision else 0.073, 1)
        yield None
        if agent.aperture(side) < (0.15 if precision else 0.014):
            yield move("miss", side, lift, 1)
            if precision and retry and agent.frames < 1700:
                job.obj = replace(a, xy=xy.copy(), jaw=a.jaw + pi / 3)
                return (yield from install(agent, job, False))
            return
        if nut:
            lifted = _nut_offset(
                agent.camera, side, _held_nut(agent.camera, side, a, xy), yaw
            )
        yield move("carry", side, route[0], 0, 0.12 if nut else 0.094)
        if nut:
            yield None
            opening = agent.aperture(side)
            if opening < 0.15:
                yield move("miss", side, route[0], 1, stay=3)
                return (yield from recover_loose(side, lost=True))
            # Confirm the cap from the loaded wrist. Ignore distant rings or
            # a partially hidden cap, retaining the unobstructed scan.
            cap = bolt_center(agent.camera, side, job, strict=True)
            if cap is None or np.linalg.norm(cap - job.dst) >= 0.006:
                cap = job.dst
            offset = _nut_offset(
                agent.camera, side, _held_nut(agent.camera, side, a, job.dst), yaw
            )
            if offset is None:
                offset = lifted if lifted is not None else np.zeros(2)
            entry_xy = job.dst
            if max(np.linalg.norm(offset), np.linalg.norm(cap - job.dst)) > 0.0002:
                update = landing(cap, yaw, offset)
                if update is not None:
                    route, strokes = update
                    job.dst = cap
                    entry_xy = cap + offset
        # Correct laterally during free descent, still 39 mm above the cap.
        yield move("align post", side, route[1], 0, 0.078 if nut else 0.058)
        if nut:
            # At contact the nut bottom is 6.5 mm below the tool center.
            # Cross the bolt top along its axis before applying any torque.
            for label, dz in (("start bore", 0.011), ("touch thread", 0.004)):
                entry = down(c, side, entry_xy, seat + dz, yaw, route[1], 2 * pi)
                if entry is not None:
                    yield move(label, side, entry, 0, 0.031, 2, 5)
        yield move(
            "seat", side, route[2], 0, 0.032 if nut else 0.036, 7 if nut else 3, 7
        )
        if nut:
            # A gripper fully closed around a bare shaft is much narrower
            # than one straddling the nut. Do not torque the bare post.
            yield None
            engaged = agent.aperture(side) >= 0.72 * opening
            if engaged:
                engaged = yield from _turn_nut(agent, side, strokes, opening)
        q = agent.joints(side)
        yield move("release", side, q, 0.83, stay=0 if nut and engaged else 3)
        if nut:
            # Rise before unwinding the wrist.
            r = chain(q, c.robot[side])[-1][1]
            retreat = down(c, side, job.dst, 0.118, np.arctan2(r[1, 1], r[0, 1]), q)
            first = None
            if retreat is not None:
                yield move("clear nut", side, retreat, 0.86, 0.082)
                yield None
                first = agent.camera
            # Unwind enough for stereo parallax, toward a neutral roll.
            withdraw = route[0].copy()
            if abs(q[5]) > 1.0:
                withdraw[5] = q[5] - np.clip(q[5], -2.05, 2.05)
            yield move("withdraw", side, withdraw, 1, 0.3)
            result = yield from recover_loose(side, first, yaw, lost=not engaged)
            return engaged if result is None else result
        yield move("withdraw", side, route[0], 1, 0.093)
        return True
