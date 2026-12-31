"""Instruction-based skill selection and geometric plans."""

import re
from dataclasses import dataclass, replace
from math import pi

import cv2
import numpy as np

from . import packing
from .arm import unwrap
from .digits import numbers
from .language import distance, ordered, tasks
from .stacking import blocks
from .tower import middle, roof_parts
from .vessels import bottle_pair, vase_opening
from .vision import Item, bowls, unique


@dataclass
class Job:
    obj: Item
    dst: np.ndarray
    z: float = 0.0
    mode: str = "place"
    turn: float = 0.0
    target: Item = None
    clearance: float = 0.1
    side: str = None
    digit: int = None
    pack_role: str = None


def direction(a):
    return np.array([np.cos(a), np.sin(a)])


def arms(c, p, q):
    def score(side):
        origin = c.robot[side][0][:2]
        a, b = np.linalg.norm(p - origin), np.linalg.norm(q - origin)
        return max(a, b) + 0.14 * (a + b)

    return sorted(c.robot, key=score)


def stack(c, items, text):
    from .stacking import rim_job

    rim = "bowl" in text
    language = not rim and ("order" in text or "bottom" in text)
    group = bowls(c, items) if rim else blocks(c, items, language)
    if len(group) < 2:
        return []

    def reach(p, q):
        return min(
            max(np.linalg.norm(a - base[0][:2]) for a in (p, q))
            for base in c.robot.values()
        )

    def cost(a):
        return max(reach(a.xy, b.xy) for b in group) + 0.18 * abs(a.xy[0]) - 0.35 * a.w

    seq = ordered(text, group)
    if not seq:
        seq = [min(group, key=cost)]
    seq += sorted([a for a in group if a not in seq], key=lambda a: -a.w)
    base = seq[0]
    target = base.xy.copy()
    height = base.h
    rest = seq[1:]
    # A long reach tilts the jaw during descent and can lever the top
    # cube off its support. Keep both wrists vertical near the final layer.
    limit = 0.625 if rim else (0.585 if language else 0.50)
    if any(reach(a.xy, target) > limit for a in rest):
        spots = [
            np.array([x, y]) for x in (-0.055, 0, 0.055) for y in (-0.15, -0.075, 0)
        ]

        obstacles = group
        if not (language or rim):
            spots.extend(np.array([x, -0.205]) for x in (-0.04, 0, 0.04))
            obstacles = group + unique(
                [a for a in items if a.quality > 0.95 and a.l > 0.027], 0.035, 55
            )

        def free(p):
            gap = min(
                np.linalg.norm(a.xy - p) - (a.l if a not in group else a.w) / 2
                for a in obstacles
            )
            if not (language or rim):
                # A distant source should not make a long, tilted landing
                # look free. Check the destination reach of each picking arm.
                landing = max(
                    np.linalg.norm(p - c.robot[arms(c, a.xy, a.xy)[0]][0][:2])
                    for a in group
                )
                return min(gap, 0.10) - 1.5 * max(0, landing - 0.44) - 0.1 * landing
            return min(gap, 0.12) - 0.55 * max(reach(a.xy, p) for a in group)

        target = max(spots, key=free)
        rest, height, base = seq, 0.0, None
    jobs = []
    for a in rest:
        if rim:
            jobs.append(rim_job(a, target, height, base))
        else:
            jobs.append(Job(a, target, height, "stack", target=base))
        height += a.h * (0.30 if rim and base else 1)
        base = a
    return jobs


def alignment(c, items):
    group = blocks(c, items, align=True)
    bars = [
        b
        for b in items
        if 0.24 < b.l < 0.58
        and 0.009 < b.w < 0.06
        and b.l > 8 * b.w
        and abs(b.xy[0]) < 0.22
    ]
    if not group or not bars:
        return []
    bar = max(bars, key=lambda b: b.quality + 2 * b.l - abs(b.xy[1] + 0.14))
    points = c.xy(bar.contour[:, 0], 0.009)
    (x, y), (w, l), angle = cv2.minAreaRect(points.astype("f"))
    yaw = unwrap(np.deg2rad(angle) + (pi / 2 if l > w else 0), 0, pi)
    bar = replace(
        bar, xy=np.array([x, y]), l=max(w, l), w=min(w, l), jaw=yaw + pi / 2, h=0.016
    )
    end = max(a.xy[1] for a in group) + 0.012
    return [Job(bar, np.array([x, max(end, y + 0.055)]), mode="align")]


def tower(c, items):
    from .tower import Layer, support_grasp, supports

    planks = unique(
        [
            a
            for a in items
            if 0.145 < a.l < 0.395
            and 0.028 < a.w < 0.092
            and a.l > 2.6 * a.w
            and a.solid > 0.83
            and abs(a.xy[0]) < 0.15
            and a.color[0] > a.color[2] + 15
        ],
        0.055,
        2,
    )
    if len(planks) < 2:
        return []
    planks.sort(key=lambda a: -a.l)
    pillars = supports(c, items, planks)
    if len(pillars) != 4:
        return []

    # The table centre is clear of both board sources and the chassis.
    origin = np.array([0.0, 0.005])
    jobs = []
    z = 0.0
    for i, board in enumerate(planks):
        span = min(0.092, board.l * (0.30 if i else 0.33))
        pair = []
        for sign, a in zip((-1, 1), (pillars[i], pillars[3 - i])):
            # Changing the grasp axis must not rotate the placed support.
            grasp = support_grasp(a, pillars[1 if sign < 0 else 2]) if not i else a
            pair.append(
                Job(
                    grasp,
                    origin + [sign * span, 0],
                    z,
                    "pillar",
                    unwrap(0, a.jaw, pi) - a.jaw,
                )
            )
        z += pillars[i].h
        board_xy = c.xy(middle(board.contour), 0.007)
        board = replace(board, xy=board_xy, h=0.014)
        deck = Job(
            board, origin.copy(), z, "board", unwrap(pi / 2, board.jaw, pi) - board.jaw
        )
        # Each deck schedules the two following support jobs before itself.
        jobs.extend([Layer(deck), *pair])
        z += board.h
    return jobs + finish_tower(c, items, origin, z)


def finish_tower(c, items, origin, z):
    jobs = []
    for piece, h, mode in zip(roof_parts(c, items), (0.013, 0.037), ("roof", "cap")):
        adjusted = replace(piece, h=h, xy=c.xy(middle(piece.contour), h * 0.55))
        jobs.append(
            Job(adjusted, origin, z, mode, unwrap(pi / 2, piece.jaw, pi) - piece.jaw)
        )
        z += h
    return jobs


def vessels(c, items, text):
    balls = "balls" in text
    multi = "first" in text or "second" in text
    pool = unique(
        [
            a
            for a in items
            if (0.042 if multi else 0.023) < a.w < 0.174
            and 0.045 < a.l < (0.26 if multi else 0.48)
            and abs(a.xy[0]) < 0.435
            and -0.24 < a.xy[1] < 0.25
        ],
        0.052,
        25,
    )
    # bottle_pair reconstructs independent body profiles from RGB. A lone
    # neck or a missing generic proposal must not suppress that pass.
    if balls and not multi and len(pool) < 2:
        # A dark flared stem may have only the cup left in the generic
        # pool. Recover its body directly from the unfiltered RGB outlines.
        from .vessels import _profiles, _vase, _yellow

        profiles = list(_profiles(c))
        cups = [a for a in profiles if _yellow(a) and 0.06 < a.h < 0.115]
        vase = _vase(profiles, np.zeros(2))
        if not cups or vase is None:
            return []
        cup = max(cups, key=lambda a: a.quality)
        if np.linalg.norm(cup.xy - vase.xy) < 0.064:
            return []
        return [Job(cup, vase.xy, vase.h, "pour", target=vase)]

    def body(a):
        return (
            a.quality
            - 0.6 * abs(np.log(a.w / 0.074))
            - 0.35 * abs(np.log(a.l / a.w / 1.45))
        )

    if multi:
        names = re.findall(
            r"(red|turquoise|violet|black|white|brown)\s+(?:bottle|bowl)", text
        )
        if len(names) != 6 or len(pool) < 6:
            return []
        from scipy.optimize import linear_sum_assignment

        _, idx = linear_sum_assignment(
            [
                [
                    distance(a.legacy(), name)
                    + 0.22 * abs(np.log(a.w / (0.075 if i % 2 == 0 else 0.127)))
                    - 0.17 * a.quality
                    for a in pool
                ]
                for i, name in enumerate(names)
            ]
        )
        pairs = [(pool[i], pool[j]) for i, j in zip(idx[::2], idx[1::2])]
    elif balls:
        cup = max(
            pool, key=lambda a: body(a) - abs(np.log(a.l / a.w)) - distance(a, "yellow")
        )
        others = [a for a in pool if np.linalg.norm(a.xy - cup.xy) > 0.064]
        if not others:
            return []
        vase = max(
            others,
            key=lambda a: a.quality + min(3.0, a.l / a.w) * 0.28 + min(a.l, 0.22),
        )
        pairs = [(cup, vase)]
    else:
        pair = bottle_pair(c, pool, items)
        if pair is None:
            return []
        a, b = pair
        return [Job(a, b.xy, b.h, "pour", target=b)]
    jobs = []
    for a, b in pairs:
        h = 0.092 if balls else 0.17
        # The main connected body sits below the narrow neck.
        x, y, w, l = cv2.boundingRect(a.contour)
        src = c.xy([x + w / 2, y + l / 2], h * (0.48 if balls else 0.315))
        height = 0.145 if balls else (0.057 if multi else 0.083)
        x, y, w, l = cv2.boundingRect(b.contour)
        dst = c.xy([x + w / 2, y + l / 2], height * 0.61)
        if balls:
            dst = vase_opening(c, b, items, dst)
        jobs.append(Job(replace(a, xy=src, h=h), dst, height, "pour", target=b))
    return jobs


def _carton(c, items):
    """Fit a recessed floor or a dark rectangular opening at arbitrary yaw."""
    # The floor is visible even if adjoining flaps form one giant component
    # with a wood table. Test the enclosing material in the rectangle frame.
    r, g, b = cv2.split(c.rgb.astype("f"))
    tan = (r > g * 1.025) & (g > b * 1.09) & (r - b > 24) & (r < g * 1.55)
    lum = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    valid = c.robot_mask_head() == 0
    contours = [a.contour for a in items if 0.05 < a.w < 0.21 and 0.105 < a.l < 0.30]
    for mask in (tan, tan & (r > 135), lum < 90):
        binary = cv2.morphologyEx(
            np.uint8(valid & mask), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        contours.extend(
            t
            for t in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cv2.contourArea(t) > 600
        )
    best = None
    for t in contours:
        rect = cv2.minAreaRect(c.xy(t[:, 0], 0.008).astype("f"))
        (x, y), (w, l), angle = rect
        if (
            abs(x) > 0.39
            or not -0.18 < y < 0.25
            or not 0.105 < max(w, l) < 0.32
            or min(w, l) < 0.052
        ):
            continue
        poly = cv2.approxPolyDP(t, 0.03 * cv2.arcLength(t, True), True)
        if not 4 <= len(poly) <= 6:
            continue
        region = np.zeros_like(lum)
        cv2.drawContours(region, [t], -1, 1, -1)
        inside = region > 0
        border = (
            cv2.dilate(region, np.ones((23, 23), np.uint8)).astype(bool)
            & ~inside
            & valid
        )
        if not border.any():
            continue
        contrast = np.median(lum[border]) - np.median(lum[inside])
        # A flap's shaded underside can be darker than the opening. Exclude
        # those long strips before back-projecting onto the rim plane.
        cavity = (
            contrast > 19
            and tan[border].mean() > 0.68
            and max(w, l) < 1.65 * min(w, l)
            and np.median((r - b)[border]) > 47
        )
        if not cavity and (tan[inside].mean() < 0.65 or np.std(lum[border]) < 14):
            continue
        plane = 0.095 if cavity else 0.008
        pts = c.xy(t[:, 0], plane).astype("f")
        center, (w, l), angle = cv2.minAreaRect(pts)
        length, depth = max(w, l), min(w, l)
        fill = cv2.contourArea(pts) / max(w * l, 1e-8)
        if fill < 0.66 or not 0.104 < length < 0.265 or not 0.053 < depth < 0.19:
            continue
        yaw = unwrap(np.deg2rad(angle) + (pi / 2 if l > w else 0), 0, pi)
        u = direction(yaw)
        v = direction(yaw + pi / 2)
        center = np.array(center)
        if not cavity:
            # Near and side walls hide strips of the floor toward the camera.
            center += (
                np.sign((c.org[:2] - center) @ v)
                * v
                * np.clip((0.135 - depth) / 2, 0, 0.035)
            )
        score = (
            fill
            + tan[border].mean()
            + min(abs(contrast) / 80, 0.7)
            - abs(np.log(length / 0.16))
            - 0.5 * abs(np.log(depth / (0.124 if cavity else 0.085)))
        )
        if best is None or score > best[0]:
            best = (score, center, u, v, cavity)
    # The existing wall/shadow estimator also handles partially visible floors.
    floor = packing.locate_box(c, items)
    if best and (floor is None or (best[4] and best[0] > 1.65)):
        return best[1:4]
    return floor


def _contents(c, items, box, reserved=None):
    """Assign one physical silhouette to each role, across both arm workspaces."""
    from scipy.optimize import linear_sum_assignment

    from .vision import packing_outlines, shaft_center

    center, u, v = box
    candidates = []
    # Project the high flaps too. A feature on their inner face can
    # back-project well outside the carton footprint at handle height.
    walls = [
        [*(center + i * u + j * v), c.z + z]
        for z, span in ((0, 0.088), (0.10, 0.088), (0.19, 0.14))
        for i in (-span, span)
        for j in (-0.07, 0.07)
    ]
    carton = cv2.convexHull(c.project(walls).astype("f"))
    edges = cv2.Canny(cv2.GaussianBlur(c.rgb, (3, 3), 0.8), 30, 65)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    robot = cv2.dilate(c.robot_mask_head(), np.ones((9, 9), np.uint8))
    clipped = set()

    for a in [*items, *packing_outlines(c)]:
        if not (
            0.007 < a.w < 0.113
            and 0.054 < a.l < 0.236
            and a.solid > 0.30
            and abs(a.xy[0]) <= 0.455
            and -0.30 < a.xy[1] < 0.205
        ):
            continue
        x, y = abs((a.xy - center) @ np.stack([u, v], 1))
        if x < 0.112 and y < 0.088:
            continue
        if cv2.pointPolygonTest(carton, tuple(a.contour[:, 0].mean(0)), True) > 3:
            continue
        # At flap height the apparent reach of the wall is larger than
        # its footprint. Do not reject a handle just touching its projection.
        if (
            y < 0.100
            and x < 0.188
            and a.l > 0.125
            and a.w > 0.06
            and a.solid > 0.55
            and abs(direction(a.jaw) @ u) > 0.91
        ):
            continue
        px, py = a.contour[:, 0].T
        if np.mean(dist[py, px] < 3) < 0.34:
            continue
        if np.mean(robot[py, px] > 0) > (0.14 if a.w < 0.025 else 0.25):
            clipped.add(a)
        candidates.append(a)
    if not candidates:
        return {}
    groups = []
    for a in candidates:
        for group in groups:
            # A shoe toe or car roof may be segmented independently
            # of its body. Keep it as an alternate fit for the same role.
            b = group[0]
            if (
                np.linalg.norm(b.xy - a.xy) < 0.052
                or (
                    np.linalg.norm(b.xy - a.xy) < 0.074
                    and max(b.l, a.l) > 0.105
                    and abs(direction(b.jaw) @ direction(a.jaw)) > 0.94
                )
                or any(
                    outer.l > 1.3 * inner.l
                    and outer.solid > 0.70
                    and cv2.pointPolygonTest(
                        outer.contour, tuple(inner.contour[:, 0].mean(0)), False
                    )
                    >= 0
                    for outer, inner in ((a, b), (b, a))
                )
            ):
                group.append(a)
                break
        else:
            groups.append([a])
    # Width, length, solidity, and a color cue for thin implements. Keep
    # alternative contours until after matching (a thin shaft vs a full T).
    models = [
        (0.060, 0.144, 0.84),
        (0.052, 0.104, 0.92),
        (0.046, 0.125, 0.47),
        (0.022, 0.124, 0.85),
    ]
    names = ("shoe", "car", "hammer", "brush")

    def cost(a, k):
        width, length, solid = models[k]
        red, green, blue = a.color
        # On a sparse rescan a dark finger or a wood-grain strip can
        # otherwise displace the car, which then gets labeled as a shoe.
        if k in (0, 1) and (a.w < 0.030 or a.l < 0.072):
            return 10.0
        penalty = (
            abs(a.w - width) / 0.025
            + abs(a.l - length) / 0.042
            + 1.8 * abs(a.solid - solid)
        )
        if reserved and names[k] in reserved:
            old = reserved[names[k]].obj
            color_error = np.linalg.norm(a.color - old.color)
            if color_error > 100 or abs(a.l - old.l) > 0.055 or a.quality < 0.60:
                return 10.0
            # Apply identity cues before assignment. A thin object can
            # expose its head after a miss and change apparent width.
            penalty += color_error / 75 - 0.75
        penalty += 5 * max(0, abs(a.xy[1] + 0.055) - 0.10) + 0.6 * np.linalg.norm(
            a.xy - center
        )
        if k == 0:
            # Long shoes include the sidewall in the head silhouette.
            penalty -= max(0, a.l - length) / 0.055
            penalty -= max(0, a.w - width) / 0.045
            if a.w > 0.041 and a.l > 0.106:
                if red > max(green, blue) + 32 or min(green, blue) > red + 16:
                    penalty -= 1.05
                if min(a.color) > 165 and np.ptp(a.color) < 38:
                    penalty -= 0.85
                if a in clipped:
                    penalty -= 0.55
            penalty += 30 * max(0, 0.12 - a.l)
        if k == 1 and max(red, green, blue) < 60 and 0.033 < a.w < 0.071:
            penalty -= 0.85
            # A black roof alone can be shorter than the wheelbase.
            penalty += 38 * max(0, 0.114 - a.l)
            penalty -= 16 * max(0, min(0.146, a.l) - length)
        if k == 2:
            penalty -= min(0.95, max(0, (red - blue) / 75))
            if red > 165 and red - blue > 72 and green > 120:
                penalty -= 0.46
            if a.w < 0.024 and red - blue > 40 and red > 165:
                penalty -= 1.35
            # The arm may hide the transverse head and leave only
            # the high-contrast shaft visible between the fingers.
            if a in clipped and a.l > 0.071 and a.solid < 0.78 and red - blue > 36:
                penalty -= 0.9
            if (
                a in clipped
                and a.w < 0.025
                and red > 195
                and green > 144
                and red - blue > 42
            ):
                penalty -= 2.4
            penalty += 20 * max(0, 0.11 - a.l)
        if k == 3:
            if a.w < 0.03 and blue > red + 22 and green > red + 12 and blue > 125:
                penalty -= 1.4
            if a.w < 0.034 and a.l > 0.101 and max(a.color) < 78:
                penalty -= 1.1
            penalty -= min(1.1, (blue - red + 60) / 115 + max(0, blue - 120) / 145)
        return penalty - 0.65 * a.quality

    choices = [
        [min(group, key=lambda a: cost(a, k)) for group in groups] for k in range(4)
    ]
    costs = np.array([[cost(a, k) for a in row] for k, row in enumerate(choices)])
    # Allow absent roles on subsequent passes. A bad fourth match must
    # not steal another object's only good silhouette.
    roles, ids = linear_sum_assignment(np.c_[costs, np.full((4, 4), 2.85)])
    result = {}
    for k, i in zip(roles, ids):
        if i >= len(groups):
            continue
        a = choices[k][i]
        h = (0.036, 0.030, 0.015, 0.012)[k]
        pts = c.xy(a.contour[:, 0], h * 0.57)
        mid, (w, l), angle = cv2.minAreaRect(pts.astype("f"))
        jaw = np.deg2rad(angle) + (pi / 2 if w > l else 0)
        mid = np.array(mid)
        # Fit the shaft locally. The hammer head and bristles can bias
        # both the rectangle's angle and the center between the fingers.
        if k >= 2:
            along = (pts - mid) @ direction(jaw + pi / 2)
            middle = pts[abs(along) < 0.24 * max(w, l)]
            if len(middle) >= 6:
                across = (middle - mid) @ direction(jaw)
                left, right = np.percentile(across, [5, 95])
                mid += direction(jaw) * np.clip((left + right) / 2, -0.009, 0.009)
                if right - left < 0.030 and k == 2:
                    axis = np.linalg.eigh(np.cov(middle.T))[1][:, -1]
                    bearing = np.arctan2(axis[1], axis[0]) - pi / 2
                    jaw += np.clip(unwrap(bearing, jaw, pi) - jaw, -0.23, 0.23)
            if k == 3:
                # Estimate the long axis over the whole brush. Its narrow
                # neck can shift the middle-only fit toward one edge.
                axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
                bearing = np.arctan2(axis[1], axis[0]) - pi / 2
                jaw += np.clip(unwrap(bearing, jaw, pi) - jaw, -0.20, 0.20)
            mid = shaft_center(c, mid, jaw, k == 2)
        name = names[k]
        result[name] = replace(a, xy=mid, jaw=jaw, h=h, w=min(w, l), l=max(w, l))
    return result


def _flap_height(c, box):
    """Vote for a horizontal outer flap edge above either short wall."""
    center, u, v = box
    heights = np.arange(0.16, 0.201, 0.002)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 65)
    edges[c.robot_mask_head() != 0] = 0
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    # Allow for variation in how far the flap is folded out. A single
    # isolated corner does not constrain the clearance.
    spans = np.arange(0.12, 0.161, 0.005)
    along = np.linspace(-0.058, 0.058, 24)
    xy = center + np.r_[-spans, spans][:, None, None] * u + along[:, None] * v
    xyz = np.empty((len(heights), *xy.shape[:2], 3))
    xyz[..., :2] = xy
    xyz[..., 2] = c.z + heights[:, None, None]
    uv = np.rint(c.project(xyz)).astype(int)
    x, y = uv[..., 0], uv[..., 1]
    inside = (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
    support = (
        dist[y.clip(0, len(gray) - 1), x.clip(0, gray.shape[1] - 1)] < 2
    ) & inside
    votes = support.mean(2).max(1)
    supported = heights[votes > 0.65]
    return float(supported[-1]) if len(supported) else 0.19


def _pack_job(c, a, box, y, z, clearance, role):
    from .vision import packing_tip

    center, u, v = box
    points = c.xy(a.contour[:, 0], a.h * 0.57)
    tip = packing_tip(c, a, role)
    front = packing.front_axis(c, a) if tip is None else tip
    if role == "brush" and tip is None:
        # On an electric toothbrush the broad end is the handle. A
        # symmetric outline provides no evidence for reversing the turn.
        along = (points - a.xy) @ front
        across = (points - a.xy) @ np.array([-front[1], front[0]])
        ends = [across[sign * along > 0.23 * a.l] for sign in (-1, 1)]
        if (
            all(len(end) > 1 for end in ends)
            and np.ptp(ends[1]) - np.ptp(ends[0]) > 0.004
        ):
            front = -front
    bearing = np.arctan2(front[1], front[0])
    turn = unwrap(np.arctan2(-u[1], -u[0]), bearing) - bearing
    offset = a.xy - cv2.minAreaRect(points.astype("f"))[0]
    dst = (
        center
        + y * v
        + np.stack([direction(turn), direction(turn + pi / 2)], 1) @ offset
    )
    # Leave side unset: transfer preflights both arms, then a relay
    # if neither can reach the whole directed path. Positive z selects
    # the shared vertical 130 mm release above the carton floor.
    return Job(a, dst, z + 0.005, "pack", turn, clearance=clearance, pack_role=role)


def pack(c, items, box=None, reserved=None):
    if box is None:
        box = _carton(c, items)
    if box is None:
        return []
    by_role = _contents(c, items, box, reserved)
    objects = list(by_role.values())
    roles = {a: role for role, a in by_role.items()}
    layout = packing.slots(objects)
    if len(layout) < len(objects) or (
        len(objects) == 4 and any(z for _, _, z in layout)
    ):
        # A T's bounding rectangle is a poor support for a car. When all
        # four cannot fit flat, start with the two broad bodies, then put
        # the narrow tools over them. Keep handles away from the side walls.
        def lane(i, a):
            # Reserve two millimeters at the carton and between bodies.
            sign = -1 if i % 2 == 0 else 1
            if i >= 2:
                return sign * 0.021
            space = 0.135 - sum(b.w for b in objects[:2])
            return sign * np.clip(0.0675 - a.w / 2 - max(0.002, space / 3), 0, 0.041)

        layout = [
            (a, lane(i, a), 0 if i < 2 else objects[i - 2].h)
            for i, a in enumerate(objects)
        ]
    clearance = max(0.290, _flap_height(c, box) + 0.095)
    jobs = []
    for a, y, z in layout:
        job = _pack_job(c, a, box, y, z, clearance, roles[a])
        if a.h < 0.02:
            # The fingertips extend 7 mm past the nominal tip, and the
            # second attempt is 1.5 mm lower. Preserve the physical height
            # for projection above, then request an 8.7 mm pinch.
            job.obj = replace(a, h=0.023)
        if z > 0:
            # A T-shaped head can shift the fitted rectangle away from
            # the handle. Keep the handle over its lower support lane.
            lane = box[0] + y * box[2]
            lateral = (job.dst - lane) @ box[2]
            job.dst += (np.clip(lateral, -0.008, 0.008) - lateral) * box[2]
        jobs.append(job)
    return jobs


def _pack_pass(agent, jobs):
    from .motion import transfer
    from .stacking import carton_routes

    route = iter(carton_routes(agent.camera, jobs))
    for j in route:
        if agent.frames >= 1200:
            break
        if j.mode == "relay" and agent.frames >= 1030:
            next(route, None)
            continue
        placed = yield from transfer(agent, j)
        if not placed and j.mode == "relay":
            next(route, None)


def pack_program(agent, c):
    """Agent-level entry point after clear_view, for dispatchers supporting generators."""
    from .vision import proposals

    box = packing.rim_pose(c)
    if box is not None:
        yield from packing.run(agent, box)
        return
    items = proposals(c)
    box = _carton(c, items)
    jobs = pack(c, items, box) if box is not None else []
    yield from _pack_pass(agent, jobs)
    yield from retry_pack(agent, jobs, box)


def retry_pack(agent, attempted, box=None):
    """Reacquire loose objects after each pass, including missed relay stages."""
    from .motion import clear_view
    from .vision import proposals

    reserved = {j.pack_role: j for j in attempted if j.mode == "pack"}
    previous = agent.camera
    while agent.frames < 1200:
        yield clear_view(agent)
        yield None
        agent.last = None
        c = agent.camera
        if c is previous or agent.frames >= 1200:
            return
        previous = c
        items = proposals(c)
        measured = _carton(c, items)
        # The first payload may obscure the recessed floor. Do not jump
        # to a distant tan rectangle when that happens.
        prior = box
        if measured is not None and (
            box is None or np.linalg.norm(measured[0] - box[0]) < 0.065
        ):
            box = measured
        if box is None:
            return
        if prior is not None and box is not prior:
            # Transport reservations with a carton nudged during release.
            for role, old in reserved.items():
                local = np.stack(prior[1:]) @ (old.dst - prior[0])
                reserved[role] = replace(old, dst=box[0] + local @ np.stack(box[1:]))
        fresh = []
        for j in pack(c, items, box, reserved):
            old = reserved.get(j.pack_role)
            if old is not None:
                j.dst, j.z = old.dst.copy(), old.z
            elif j.obj.quality < 0.95:
                continue
            reserved[j.pack_role] = j
            fresh.append(j)
        if not fresh:
            return
        yield from _pack_pass(agent, fresh)


def plan(c, items, text):
    if "set square" in text or ("align" in text and "three blocks" in text):
        return alignment(c, items)
    if "stack" in text and ("bowl" in text or "block" in text):
        return stack(c, items, text)
    if "wooden boards" in text or "build a tower" in text:
        return tower(c, items)
    if "largest" in text and "number" in text:
        return [
            Job(a, p, 0.0, "digit", -a.jaw, digit=value)
            for a, p, value in numbers(c, items)
        ]
    if "pour" in text:
        return vessels(c, items, text)
    if "into the box" in text or "into a box" in text:
        from .stacking import carton_routes

        return carton_routes(c, pack(c, items))
    # Preserve generic v1 coverage for the other instructions.
    things = unique(items, limit=20)
    jobs = []
    for s, p, q, h, z, jaw, rim, kind in tasks(text, c, [a.legacy() for a in things]):
        a = min(things, key=lambda a: np.linalg.norm(p - a.xy))
        jobs.append(Job(replace(a, xy=p, h=h, jaw=jaw), q, z, kind, side=s))
    return jobs
