"""Episode-local RGB memory, opponent turn detection and conveyor interception."""

from copy import copy
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .arm import TIP, chain, pose, solve_ik
from .motion import clear_view, down, move, transfer
from .regions import channels, components
from .skills import Job, arms
from .vision import Item, unique, wrist_servo_refine

BASKET_RIM = 0.059


def signature(c, a):
    """Similar shapes with different prints should still share a category."""
    x, y, w, h = cv2.boundingRect(a.contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [a.contour - np.int32([x, y])], -1, 1, -1)
    rgb = c.rgb[y : y + h, x : x + w]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask > 0].astype(float)
    hist = np.concatenate([np.histogram(ch, bins=8, range=(0, 256))[0] for ch in lab.T])
    edge = cv2.Canny(rgb, 45, 105)[mask > 0].mean() / 255
    return np.r_[
        np.log([a.w, a.l, a.l / a.w]),
        a.solid,
        edge,
        lab.mean(0) / 100,
        lab.std(0) / 100,
        np.sqrt(hist / len(lab)),
    ]


def distance(a, b, category=False):
    d = a - b
    shape = np.linalg.norm(d[:5] * [1, 1, 0.75, 1.3, 1.4])
    color = np.linalg.norm(d[5:11]) + 0.42 * np.linalg.norm(d[11:])
    return shape + (0.32 if category else 1.35) * color


def loose_items(c, mask, plane=0.023):
    items = []
    for a in components(c, mask, plane, 45, 4):
        if not (0.007 < a.w < 0.113 and 0.036 < a.l < 0.185 and a.solid > 0.31):
            continue
        height = np.clip(a.w * 0.76, 0.012, 0.067)
        xy = c.xy(c.project([*a.xy, c.z + plane]), height / 2)
        items.append(
            replace(a, xy=xy, h=height, quality=a.solid + 0.33 * min(1, a.w / 0.042))
        )
    return unique(items, 0.032)


class HomeGate:
    """Detect a departure and sustained return to the initial upper-arm silhouette."""

    def __init__(self, c):
        self.home = self.crop(c)
        self.away = False
        self.still = 0

    @staticmethod
    def crop(c):
        h, w = c.rgb.shape[:2]
        return cv2.resize(
            c.rgb[: h // 5, w * 2 // 5 : w * 3 // 5],
            (72, 56),
            interpolation=cv2.INTER_AREA,
        )

    def update(self, c):
        change = cv2.absdiff(self.home, self.crop(c)).max(2)
        fraction = np.mean(change > 29)
        self.away |= fraction > 0.047
        self.still = (
            self.still + 1
            if self.away and fraction < 0.021 and change.mean() < 6
            else 0
        )
        return self.still >= 3


def _rescan(agent, a, reference=None, staged=False, displaced=False):
    """Expose the grasp site after an empty pinch or an intermediate release."""
    clear = clear_view(agent)
    if staged:
        # Only swing the placing arm away from the handoff. The receiving
        # arm is already clear and can approach while the other folds back.
        side = agent.last
        q = agent.joints(side).copy()
        q[0] += 0.70 if side == "left" else -0.70
        clear = move("clear handoff", side, q, 1.0, stay=2)
    yield clear
    yield None
    agent.last = None
    c = agent.camera
    candidates = table_items(c, initial=False, cleared=True, outside=True)

    def cost(b):
        geometry = (
            np.linalg.norm(a.xy - b.xy) + 0.3 * abs(a.l - b.l) + 0.25 * abs(a.w - b.w)
        )
        if reference is None:
            return geometry
        return geometry + 0.024 * similarity_cost(reference, appearance(c, b))

    if (displaced or staged) and reference is not None:
        # A release or multiple empty closes can invalidate the old position.
        # A roll can show a different face. Exclude every waiting source
        # before choosing the best remaining full silhouette.
        queued = agent.mem.get("queued", ())
        candidates = [
            b
            for b in candidates
            if all(np.linalg.norm(b.xy - other.xy) > 0.054 for other in queued)
        ]
        # A stationary fragment at the old location is stronger evidence
        # than a full-sized distractor across the table.
        if displaced and any(
            b.l < 0.45 * np.exp(reference[1]) and np.linalg.norm(b.xy - a.xy) < 0.025
            for b in candidates
        ):
            return a
        movable = [
            b
            for b in candidates
            if -0.28 < b.xy[0] < 0.46
            and -0.40 < b.xy[1] < 0.16
            and 0.45 < b.l / np.exp(reference[1]) < 1.65
            and 0.42 < b.w / np.exp(reference[0]) < 1.85
        ]
        if movable:
            match = min(movable, key=cost)
            if np.linalg.norm(match.xy - a.xy) < 0.265:
                return match
    match = min(candidates, key=cost, default=None)
    if match is not None:
        if cost(match) < 0.093:
            return match
        # A tipped black case exposes a different face and can travel
        # farther than the short-axis search. Exclude queued neighbors.
        if (
            reference is not None
            and max(a.color) < 100
            and max(match.color) < 100
            and np.linalg.norm(match.xy - a.xy) < 0.135
            and abs(match.l - a.l) < 0.036
            and all(
                np.linalg.norm(b.xy - match.xy) > 0.043
                for b in agent.mem.get("queued", ())
            )
        ):
            return match
    return a


def _retry_center(c, side, a):
    """Center a second pinch on the material visible between the fingers."""
    rgb, valid = c.wrist_metric_patch(side, a.xy, a.h, 0.074, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = _paint(h, s, v) & (cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0)
    # Estimate the short-axis midpoint locally. The long-axis probe is
    # intentional, e.g. to move from a plush neck onto its torso.
    y, x = np.nonzero(mask)
    xy = np.column_stack((x - 74, 74 - y))
    normal = np.array([np.cos(a.jaw), np.sin(a.jaw)])
    across = xy @ normal
    along = xy @ [-normal[1], normal[0]]
    section = across[(abs(along) < 18) & (abs(across) < 48)]
    if len(section) < 160:
        return a.xy
    lo, hi = np.percentile(section, [3, 97])
    if not 13 < hi - lo < 82 or abs(hi + lo) > 42:
        return a.xy
    return a.xy + normal * (hi + lo) * 0.0005


CAR_HEIGHT = 0.034


def _place(agent, job):
    if "sequence" not in agent.mem:
        return (yield from transfer(agent, job))
    reference = agent.mem.get("pick_reference")
    attempt = 0
    last_scan = None
    source = job.obj
    while agent.frames < 1504:
        obj = replace(job.obj)
        r, g, b = obj.color
        small_car = g - r > 12 and b - r > 8 and g > 115 and obj.l < 0.09
        if small_car and not job.z:
            # Start a handoff above the axles so the wheels cannot spin
            # between the fingers when accelerating towards the other arm.
            obj = replace(obj, h=CAR_HEIGHT)
        if attempt:
            if last_scan == agent.frames:
                # No new observation to support another re-localization.
                return False
            # Re-center from an unobstructed head image, then vary depth and
            # bearing around the updated short axis, never the next object's.
            obj = yield from _rescan(agent, obj, reference, displaced=attempt >= 2)
            last_scan = agent.frames
            if job.side and job.z and obj.xy[0] > 0:
                # A failed grasp can slide the part past the reach of the
                # basket-side arm. Plan a fresh handoff from the new site.
                c = agent.camera
                q = down(
                    c, job.side, obj.xy, 0.48 * obj.h, obj.jaw, agent.joints(job.side)
                )
                if q is None or -chain(q, c.robot[job.side])[-1][1][2, 0] < 0.90:
                    source.xy = obj.xy.copy()
                    return False
            job = replace(job, obj=obj)
            # A bounding box often centers a plush on the gap between
            # body and head. Search along its spine after a deeper pinch.
            along = np.array([-np.sin(obj.jaw), np.cos(obj.jaw)])
            offset, turn, depth = (
                (0, 0, 0.72),
                (1, 0.12, 0.65),
                (-1, -0.12, 0.65),
                (0, np.pi / 2 if obj.l < 1.45 * obj.w else 0.28, 0.55),
                (0, -0.24, 0.90),
            )[(attempt - 1) % 5]
            if small_car and attempt <= 2:
                # A low retry rolls a small car on its axles. Close above
                # the wheels first, then try the bumpers on a second miss.
                offset, turn, depth = 0, (attempt - 1) * np.pi / 2, 1.0
                obj = replace(obj, h=CAR_HEIGHT)
            obj = replace(
                obj,
                xy=obj.xy + along * offset * min(0.018, 0.15 * obj.l),
                h=max(0.012, obj.h * depth),
                jaw=obj.jaw + turn,
            )
        # transfer checks measured aperture after lift. Replace its blind retry.
        # The relay primitive adds the fingertip grasp height and 3 mm to z.
        # Compensate even after a rescan changes the estimated object height.
        z = BASKET_RIM + 0.05 - 0.003 - 0.48 * obj.h if job.z else 0.0
        # A small case standing on edge offers little contact area.
        # Let the pinch settle and limit acceleration on both loaded legs.
        narrow_case = (
            max(obj.color) < 105 and 0.070 < obj.l < 0.112 and obj.l > 1.42 * obj.w
        )
        delicate = narrow_case or (small_car and not job.z)
        steps = transfer(agent, replace(job, obj=obj, z=z))
        while True:
            try:
                st = next(steps)
            except StopIteration as end:
                if end.value:
                    return True
                break
            if st is not None:
                if st.label == "release":
                    # Keep the full four-tick opening before withdrawal.
                    st = replace(st, stay=2)
                elif st.label == "hover":
                    st = replace(st, speed=0.12)
                    if not attempt and job.z and job.side == "left":
                        st.goals["right"] = clear_view(agent).goals["right"]
                elif (attempt or delicate) and st.label == "pinch":
                    st = replace(st, stay=6)
                elif (attempt or delicate) and st.label == "lift":
                    st = replace(st, speed=0.045, stay=2)
                elif st.label == "carry":
                    speed = 0.084 if job.z else 0.101
                    if delicate:
                        speed = 0.044
                    elif not job.z and obj.h == CAR_HEIGHT:
                        # A toy gripped near its wheels can roll on release.
                        speed = 0.065
                    st = replace(st, speed=speed)
                elif st.label in ("approach landing", "land"):
                    # The last leg is just 24 mm and clear of the rim.
                    st = replace(st, minimum=3, stay=min(st.stay, 1), speed=0.068)
                elif st.label == "withdraw":
                    st = replace(st, minimum=4, speed=0.105)
            if attempt and st is not None and st.label != "miss":
                uv = cv2.minAreaRect(obj.contour)[0]
                label = f"{st.label} retry{attempt} at {uv[0]:.0f},{uv[1]:.0f} {obj.w * 1000:.0f}x{obj.l * 1000:.0f}"
                yield replace(st, label=label)
            else:
                yield st
            if st is not None and st.label == "hover":
                yield None
                side = next(iter(st.goals))
                xy, _, _ = wrist_servo_refine(
                    agent.camera,
                    side,
                    obj.xy,
                    job.obj.h,
                    obj.w,
                    obj.jaw,
                    round_rim=obj.l < 1.35 * obj.w,
                )
                if attempt >= 2:
                    mid = _retry_center(agent.camera, side, obj)
                    if np.linalg.norm(mid - obj.xy) > 0.002:
                        obj.xy = mid
                        continue
                if np.linalg.norm(xy - obj.xy) <= 0.012:
                    obj.xy = xy
            if st is not None and st.label == "miss":
                steps.close()
                break
        attempt += 1
    return False


def basket_drop(agent, a, dst, obstacles):
    """Stage a cross-table carry in a free near-side space if neither arm spans it."""
    c = agent.camera

    def route(p, q):
        for side in arms(c, p, q):
            if all(
                down(c, side, x, 0.179, a.jaw, agent.joints(side)) is not None
                for x in (p, q)
            ):
                return side

    side = route(a.xy, dst)
    if side and "sequence" in agent.mem:
        # At long reach one finger hits the table before its mate can grip.
        # Hand off from the nearer arm instead of retrying that same tilt.
        q = down(c, side, a.xy, 0.48 * a.h, a.jaw, agent.joints(side))
        # A squat, wide object leaves little clearance as the tool tilts
        # through the lift. Prefer a vertical pickup for these grasps.
        vertical = 0.985 if a.l < 1.4 * a.w or a.h < 0.028 else 0.90
        if a.w < 0.040 and a.l < 0.080 and a.h >= 0.022:
            # A narrow strap leaves room for a slight tilt at full opening.
            vertical = 0.97
        if q is None or -chain(q, c.robot[side])[-1][1][2, 0] < vertical:
            side = None
    if not side:
        spots = [np.array([x, y]) for x in (-0.08, 0, 0.08) for y in (-0.22, -0.145)]

        def gap(p):
            return min(
                (
                    np.linalg.norm(p - b.xy) - (a.l + b.l) / 2
                    for b in obstacles
                    if b is not a or "sequence" not in agent.mem
                ),
                default=1,
            )

        if "sequence" in agent.mem:
            # A phone and a car can cover all six central slots. Search
            # the free strip nearer the robot, checking both loaded legs.
            spots.extend(
                np.array([x, y])
                for x in (0, -0.06, 0.06, -0.12, 0.12)
                for y in (-0.268, -0.305)
            )
            # Allow extra rolling distance before a wheeled toy can
            # touch a queued object and merge with it during the rescan.
            margin = 0.075 if a.h == CAR_HEIGHT else 0.035
            spots.sort(
                key=lambda p: (
                    min(margin, gap(p)) - 0.25 * abs(p[0]) - 0.12 * abs(p[1] + 0.22)
                ),
                reverse=True,
            )
            for p in spots:
                if gap(p) >= 0.005 and route(a.xy, p) and route(p, dst):
                    break
            else:
                return False
        else:
            p = max(spots, key=gap)
        side = route(p, dst)
        if (
            gap(p) < 0.005
            or not side
            or not (yield from _place(agent, Job(a, p, mode="relay")))
        ):
            return False
        a = replace(a, xy=p)
        if "sequence" in agent.mem:
            a = yield from _rescan(
                agent, a, agent.mem.get("pick_reference"), staged=True
            )
    return (
        yield from _place(
            agent, Job(a, dst, 0.103, "relay", side=side, clearance=0.179)
        )
    )


def appearance(c, a):
    """Orientation-independent color, texture, metric footprint and silhouette."""
    x, y, w, h = cv2.boundingRect(a.contour)
    patch = c.rgb[y : y + h, x : x + w]
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [a.contour - [x, y]], -1, 1, -1)
    inside = mask > 0
    rgb = patch[inside]
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[inside]
    # Pool color by distance from the center so in-plane rotations are harmless.
    rows, cols = np.nonzero(inside)
    r = ((rows + 0.5) / h - 0.5) ** 2 + ((cols + 0.5) / w - 0.5) ** 2
    core = r <= np.median(r)
    colors = (
        np.r_[
            np.median(rgb, 0),
            rgb[core].mean(0),
            rgb[~core].mean(0),
            np.percentile(lab[:, 0], [10, 90]),
        ]
        / 255
    )
    bright = rgb[lab[:, 0] >= np.percentile(lab[:, 0], 80)].mean(0)
    colors = np.r_[colors, (bright[0] - bright[2]) / 65]
    hue, sat, val = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[inside].T
    # Keep saturation coupled to hue. A grey display with a few green
    # keys should not look like a green strap around a grey watch face.
    hs = ((hue.astype(int) + 9) // 18) % 10 + 10 * (sat // 64)
    hs[sat < 40] = 40
    hist = np.concatenate(
        [
            *(np.bincount(ch // 32, minlength=8) for ch in lab.T),
            np.bincount(
                ((hue.astype(int) + 9) // 18) % 10, weights=sat / 255, minlength=10
            ),
            np.bincount(sat // 32, minlength=8),
            np.bincount(val // 32, minlength=8),
            np.bincount(hs, minlength=41),
        ]
    )
    # Pool the print in an oriented 4x4 grid. Resolve axis flips and quarter
    # turns at comparison time so a rotated twin still matches its reference.
    box = cv2.boxPoints(cv2.minAreaRect(a.contour))
    axes = box[1:3] - box[:2]
    uv = (np.column_stack((cols + x, rows + y)) - box[0]) @ axes.T
    cells = np.clip(4 * uv / np.maximum(1, (axes**2).sum(1)), 0, 3).astype(int)
    ids = cells @ [4, 1]
    counts = np.bincount(ids, minlength=16)
    sums = np.stack([np.bincount(ids, weights=ch, minlength=16) for ch in rgb.T], 1)
    grid = (sums + rgb.mean(0)) / (counts[:, None] + 1)
    hu = cv2.HuMoments(cv2.moments(a.contour)).ravel()[:3]
    fill = inside.sum() / max(1, np.prod(cv2.minAreaRect(a.contour)[1]))
    shape = np.r_[
        np.log([a.w, a.l, a.l / a.w, a.w * a.l * fill]),
        a.solid,
        np.log10(np.abs(hu) + 1e-6),
    ]
    moments = np.r_[lab.mean(0), lab.std(0)] / 255
    return np.r_[shape, colors, np.sqrt(hist / len(rgb)), moments, grid.ravel() / 255]


def similarity_cost(a, b, belt=False):
    d = a - b
    shape = np.linalg.norm(d[:8] * [0.57, 0.73, 0.41, 0.24, 0.60, 0.46, 0.048, 0.035])
    ga, gb = (s[-48:].reshape(4, 4, 3) for s in (a, b))
    # Keep absolute brightness in the histogram and core statistics. Compare
    # contrast here so highlights along the belt don't erase print layout.
    ga = ga - ga.mean((0, 1))
    gb = gb - gb.mean((0, 1))
    spatial = min(np.linalg.norm(ga - np.rot90(gb, k)) for k in range(4))
    na, nb = np.linalg.norm(ga), np.linalg.norm(gb)
    # Squared normalized patch distance at the best quarter turn.
    decorrelation = max(0, spatial**2 - (na - nb) ** 2) / max(0.12, 2 * na * nb)
    if belt:
        # A rotated phone exposes a different fraction of silver trim. Compare
        # normalized Lab/HSV distributions and retain a strong print penalty
        # only for well-resolved, high-contrast markings on both riders.
        contrast = min(np.linalg.norm(ga), np.linalg.norm(gb))
        return (
            shape
            + 0.52 * np.linalg.norm(d[8:19])
            + 0.20 * abs(d[19])
            + 0.23 * np.linalg.norm(d[20:-54])
            + 0.95 * np.linalg.norm(d[-54:-48])
            + np.clip(2 * contrast - 0.90, 0.22, 0.92) * spatial
            + 0.09 * decorrelation
        )
    return (
        shape
        + 0.82 * np.linalg.norm(d[8:19])
        + 0.28 * abs(d[19])
        + 0.38 * np.linalg.norm(d[20:-54])
        + 0.65 * spatial
        + 0.24 * decorrelation
    )


def pair_items(c, far, near):
    if not far or not near:
        return [], []
    fs, ns = [[appearance(c, a) for a in group] for group in (far, near)]
    cost = [[similarity_cost(f, n) for n in ns] for f in fs]
    rows, cols = linear_sum_assignment(cost)
    return [far[i] for i in rows], [near[j] for j in cols]


def _item(c, contour, plane):
    points = c.xy(contour[:, 0], plane).astype("f")
    center, (w, l), angle = cv2.minAreaRect(points)
    jaw = np.deg2rad(angle) + (np.pi / 2 if w > l else 0)
    w, l = sorted((w, l))
    solid = cv2.contourArea(contour) / max(1, cv2.contourArea(cv2.convexHull(contour)))
    x, y, b, h = cv2.boundingRect(contour)
    mask = np.zeros((h, b), np.uint8)
    cv2.drawContours(mask, [contour - [x, y]], -1, 1, -1)
    color = np.median(c.rgb[y : y + h, x : x + b][mask > 0], 0)
    return Item(np.array(center), w, l, 2 * plane, jaw, color, solid, contour, solid)


def _paint(h, s, v):
    return (h < 3) | (h > 17) | (s < 58) | (v < 65) | (v > 198) | (s > 205)


def _table_mask(c, far, times=None, cleared=False, outside=False):
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    # Thin rings can have a wood-colored center and very little saturated paint.
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 40, 85)
    obj = (h < 3) | (h > 19) | (s < 57) | (v < 63) | (v > 194) | (s > 190)
    y, x = np.ogrid[: h.shape[0], : h.shape[1]]
    y, x = y / h.shape[0], x / h.shape[1]
    if far:
        roi = (y >= 0.206) & (y < 0.405) & (x > 0.28) & (x < 0.646)
        roi &= ~((x > 0.628) & (y < 0.352))
        roi &= ~((x > 0.416) & (x < 0.58) & (y < 0.254))
        if times is not None:
            # Wood revealed under a departing item can include pixels that
            # looked like wood or the teacher's white fingers at frame zero.
            return np.uint8(roi & (times > 0))
        # Exclude neutral fingers without losing pastel paint below the palm.
        roi &= ~((x > 0.433) & (x < 0.555) & (y < 0.281) & (s < 55))
    else:
        roi = (y >= 0.405) & (y < 0.70) & (x > 0.294) & (x < 0.805)
        if outside:
            # Include the near lip and the strip above/right of the basket.
            roi |= (y > 0.285) & (y < 0.81) & (x > 0.02) & (x < 0.44)
            # Keep a slid case visible up to the edge of the robot mount.
            roi |= (y > 0.65) & (y < 0.835) & (x > 0.38) & (x < 0.67)
            # A missed pinch can roll a case across the source boundary.
            # Only look across that line after the teacher table is clear.
            roi |= (y > 0.35) & (y < 0.41) & (x > 0.32) & (x < 0.63)
        if not cleared:
            roi &= ~((x > 0.734) & ((y >= 0.508) | (y < 0.442)))
    if cleared and not far:
        # The closest handset can straddle the old lower crop. Keep the
        # whole face and suppress the long seams and grain of bare wood.
        roi |= (y >= 0.405) & (y < 0.79) & (x > 0.294) & (x < 0.845)
        obj = _paint(h, s, v) | ((s < 78) & (v > 160) & (y < 0.60))
        # A wide specular streak on the front edge desaturates the wood.
        r, _, b = cv2.split(c.rgb)
        obj &= (y < 0.66) | (s >= 58) | (r.astype(int) - b < 22) | (v > 198) | (v < 65)
        edges = cv2.bitwise_and(
            edges, cv2.dilate(np.uint8(obj), np.ones((3, 3), np.uint8))
        )
    mask = np.uint8(roi & (obj | (edges > 0)))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _split(t, times=None):
    """Prefer temporally distinct pickups, then a narrow neck between objects."""
    x, y, w, h = cv2.boundingRect(t)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [t - [x, y]], -1, 1, -1)
    v, u = np.nonzero(mask)
    best = None
    for axis in (v, u, v + u, v - u):
        profile = np.bincount(axis - axis.min())
        support = np.cumsum(profile) / len(axis)
        widths = np.convolve(profile, [0.25, 0.5, 0.25], mode="same")
        valid = np.flatnonzero((support > 0.16) & (support < 0.84))
        if not len(valid):
            continue
        j = valid[np.argmin(widths[valid])]
        ratio = widths[j] / max(1, min(widths[: j + 1].max(), widths[j:].max()))
        score = ratio - 0.00024 * len(axis) - 0.007 * len(profile)
        if best is None or score < best[0]:
            best = score, axis <= axis.min() + j
    if times is not None:
        time = times[y + v, x + u]
        positive = np.sort(time[time > 0])
        if len(positive) > 100:
            n = len(positive) // 6
            j = n + np.argmax(np.diff(positive[n:-n]))
            if positive[j + 1] - positive[j] >= 3:
                early = (time > 0) & (time <= positive[j])
                late = time > positive[j]
                points = np.column_stack((u, v))
                a, b = [np.median(points[group], 0) for group in (early, late)]
                if np.linalg.norm(a - b) > 13:
                    # Keep measured boundaries even when a small object
                    # touches a much larger one. Bisect only unseen pixels.
                    nearer = (points - (a + b) / 2) @ (a - b) > 0
                    best = -5.0, early | ((time == 0) & nearer)
    if best is None:
        return
    score, left = best
    pieces = []
    for group in (left, ~left):
        part = np.zeros_like(mask)
        part[v[group], u[group]] = 1
        cs = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        piece = max(cs, key=cv2.contourArea)
        if cv2.contourArea(piece) < 75:
            return
        pieces.append(piece + np.int32([x, y]))
    return score, pieces


def table_items(
    c, far=False, times=None, initial=True, cleared=False, outside=False, before=None
):
    mask = _table_mask(c, far, times, cleared, outside)
    if before is not None:
        # Isolate arrivals even when they touch the bright rim. Suppress the
        # old white interior and the unchanged neighboring sources.
        changed = cv2.absdiff(before, c.rgb).max(2) > 28
        mask &= np.uint8(changed & (before.min(2) < 165) & (c.robot_mask_head() == 0))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if times is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    parts = []
    for t in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(t) < (55 if times is not None else 80):
            continue
        center = np.array(cv2.minAreaRect(t)[0])
        for j, b in enumerate(parts):
            if np.linalg.norm(center - cv2.minAreaRect(b)[0]) < 19:
                parts[j] = cv2.convexHull(np.vstack((t, b)))
                break
        else:
            parts.append(t)
    while initial and 0 < len(parts) < 5:
        splits = [
            (s[0], i, s[1])
            for i, t in enumerate(parts)
            if (s := _split(t, times)) is not None
        ]
        if not splits:
            break
        if cleared and not far:
            # An enclosed patch of wood on one end of a joined silhouette
            # is stronger split evidence than the neck of a plush toy.
            for j, (score, i, pieces) in enumerate(splits):
                x, y, w, h = cv2.boundingRect(parts[i])
                if max(w, h) < 45:
                    continue
                patch = mask[y : y + h, x : x + w]
                holes = cv2.findContours(patch, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                for t, hierarchy in zip(holes[0], holes[1][0]):
                    if hierarchy[3] < 0 or cv2.contourArea(t) < 85:
                        continue
                    center = np.array(cv2.minAreaRect(t)[0])
                    if np.linalg.norm(center - np.array([w, h]) / 2) > 0.18 * max(w, h):
                        splits[j] = (score - 0.35, i, pieces)
                        break
        score, i, pieces = min(splits)
        if score > 0.05:
            break
        parts[i : i + 1] = pieces
    items = []
    for t in parts:
        a = _item(c, t, 0.056 if far else 0.023)
        if not 0.008 < a.w < 0.145 or not 0.027 < a.l < 0.225:
            continue
        # The overhead silhouette includes the visible side and contact shadow.
        height = np.clip(0.63 * a.w, 0.014, 0.063)
        if (
            a.l > 1.6 * a.w
            and a.l > 0.095
            and a.color[2] >= a.color[0] - 18
            and a.color[2] > 70
        ):
            height = min(height, 0.026)
        if a.w < 0.08 and a.l < 0.091 and a.color[1] > 62 and a.color[0] > 82:
            height = 0.017
        if not far and a.l < 0.10:
            # A loop exposes tabletop inside the contour. Its median color
            # depends on how much of the face is visible from this side.
            x, y, w, h = cv2.boundingRect(t)
            core = c.rgb[y + h // 3 : y + 2 * h // 3, x + w // 3 : x + 2 * w // 3]
            hue, sat, val = cv2.split(cv2.cvtColor(core, cv2.COLOR_RGB2HSV))
            if np.mean((hue >= 3) & (hue <= 19) & (sat > 54) & (val > 65)) > 0.60:
                height = 0.017
        if not far:
            # Confirm a gold roof before raising the pinch above the axles
            # of a short toy car. Loops of the same width need a low grip.
            if (
                cleared
                and a.color[0] > 95
                and a.color[1] > a.color[2] + 45
                and a.l < 0.13
            ):
                x, y, w, h = cv2.boundingRect(t)
                patch = c.rgb[y : y + h, x : x + w]
                hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
                yellow = (hue > 17) & (hue < 36) & (sat > 120) & (val > 100)
                if yellow.mean() > 0.20:
                    height = CAR_HEIGHT
            a = _item(c, t, height / 2)
        items.append(replace(a, h=height))
    return items[:5] if initial else items


def demo_scene(c):
    _, s, v, _ = channels(c)
    baskets = [
        a
        for a in components(c, (s < 57) & (v > 177), BASKET_RIM, 850, 7)
        if 0.129 < a.w < 0.36 and 0.18 < a.l < 0.49 and a.xy[0] < -0.13
    ]
    if baskets:
        dst = max(baskets, key=lambda a: a.w * a.l).xy
    else:
        # Estimate from the visible white lip even when a hand divides the bin.
        y, x = np.nonzero((s < 57) & (v > 177))
        h, w = s.shape
        lip = (x < 0.28 * w) & (y > 0.37 * h) & (y < 0.70 * h)
        uv = (
            [np.median(x[lip]), np.median(y[lip])]
            if lip.sum() > 300
            else [0.16 * w, 0.53 * h]
        )
        dst = c.xy(uv, BASKET_RIM)
    far, own = table_items(c, True), table_items(c)
    if len(far) != len(own):
        # Keep unmatched proposals available for the temporal split.
        return dst, far, own
    return dst, *pair_items(c, far, own)


class SequenceWatcher:
    """Update from fresh RGB only. Keep pixel evidence even for merged proposals."""

    def __init__(self, c, items):
        self.gate = HomeGate(c)
        self.previous = self.zone(c)
        self.still = 0
        self.order = []
        self.tick = 0
        self.start = c.rgb.copy()
        self.times = np.zeros(c.rgb.shape[:2], np.int16)
        self.last_visible = np.zeros_like(self.times)
        self.pending = np.zeros_like(self.times, bool)
        self.items = items
        self.samples = [self.indices(a) for a in items]
        self.settled = 0
        self.quiet_since = None
        self.recovered = None
        self.visits = []
        self.last_bin = -10
        self.clear_visits = []
        self.over_bin = False

    def observe_visit(self, rgb, s, v):
        """One clear source view for each trip from the table to the basket."""
        rows, cols = v.shape
        # Even a shadowed palm stands out against the wall just over the rim.
        bright = (s < 45) & (v > 122)
        overhead = bright[
            int(0.265 * rows) : int(0.36 * rows), int(0.602 * cols) : int(0.79 * cols)
        ].mean()
        covered = bright[int(0.38 * rows) :, int(0.27 * cols) : int(0.63 * cols)].mean()
        # Prefer a full crossing of the rim with no arm over the table.
        central = bright[
            int(0.265 * rows) : int(0.36 * rows), int(0.64 * cols) : int(0.77 * cols)
        ].mean()
        if covered > 0.068 and central < 0.12:
            self.over_bin = False
        if covered <= 0.08 and central >= 0.12:
            score = central - 3 * covered
            if not self.over_bin:
                self.clear_visits.append((score, rgb.copy()))
                self.over_bin = True
            elif score > self.clear_visits[-1][0]:
                self.clear_visits[-1] = score, rgb.copy()
        # The wrist can stay above the bin for several observations.
        # A short gap is common while it turns. A full return to the table
        # can also happen at the edge of the crop, out of the bright mask.
        if overhead < 0.10:
            if covered > 0.068:
                self.last_bin = -10
            return False
        score = overhead - 3 * covered
        if self.tick - self.last_bin >= 4:
            self.visits.append((score, rgb.copy()))
        elif score > self.visits[-1][0]:
            self.visits[-1] = score, rgb.copy()
        self.last_bin = self.tick
        return True

    def departures(self, original, final=None):
        """One change mask per transfer, measured while the gripper is away."""
        visits = self.clear_visits if len(self.clear_visits) == 5 else self.visits
        if final is not None:
            # A last trip near the edge may miss the overhead detector.
            # The settled table can close that gap only if a fifth distinct
            # object actually departed after the fourth clear visit.
            visits = [*self.clear_visits, (0, final)]
        if len(visits) != 5:
            return
        after = [rgb for _, rgb in visits]
        rows, cols = after[0].shape[:2]
        y, x = np.ogrid[:rows, :cols]
        roi = (y > 0.49 * rows) & (x > 0.27 * cols) & (x < 0.633 * cols)
        sources = []
        for i, (prev, cur) in enumerate(zip([self.start[:rows], *after[:-1]], after)):
            h, s, v = cv2.split(cv2.cvtColor(prev, cv2.COLOR_RGB2HSV))
            changed = cv2.absdiff(prev, cur).max(2) > 33
            gone = cv2.absdiff(cur, after[-1]).max(2) < 32
            mask = roi & _paint(h, s, v) & changed & gone
            if not i:
                # The initial palm is absent during every visit.
                mask &= ~((x > 0.41 * cols) & (x < 0.59 * cols) & (y < 0.63 * rows))
                mask &= ~(
                    (x > 0.407 * cols)
                    & (x < 0.587 * cols)
                    & (y < 0.71 * rows)
                    & (s < 60)
                    & (v > 120)
                )
            mask = cv2.morphologyEx(
                np.uint8(mask), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
            )
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
                0
            ]
            t = max(contours, key=cv2.contourArea, default=None)
            if t is None or cv2.contourArea(t) < 40:
                sources.append(None)
                continue
            view = copy(original)
            view.rgb = prev
            a = _item(view, t, 0.035)
            if (
                a.w < 0.018
                or a.l > 0.23
                or any(
                    np.linalg.norm(a.xy - b.xy) < 0.045
                    for b in sources
                    if b is not None
                )
            ):
                a = None
            sources.append(a)
        if sources.count(None) > (0 if final is not None else 1):
            return
        # Match prints in the unobscured view immediately before each pick.
        for i, a in enumerate(sources[1:]):
            if a is None:
                continue
            mask = np.zeros((rows, cols), np.uint8)
            cv2.drawContours(mask, [a.contour], -1, 1, -1)
            original.rgb[:rows][mask > 0] = after[i][mask > 0]
        return sources

    @staticmethod
    def zone(c):
        h, w = c.rgb.shape[:2]
        return cv2.resize(
            c.rgb[: round(0.405 * h), round(0.25 * w) : round(0.84 * w)],
            (160, 84),
            interpolation=cv2.INTER_AREA,
        )

    def indices(self, a):
        mask = np.zeros_like(self.times, np.uint8)
        cv2.drawContours(mask, [a.contour], -1, 1, -1)
        return np.nonzero(mask)

    def removal(self, idx):
        times = self.times[idx]
        seen = times[times > 0]
        # Ignore the wood visible through a ring and small occluded regions.
        if len(seen) >= max(15, 0.22 * len(times)):
            return np.median(seen)
        return np.inf

    def _separate_early_changes(self, original, pickups):
        """Recheck a possible second removal while the first load is away."""
        if len(self.order) != 5 or not self.clear_visits:
            return
        first, second = self.order[:2]
        if pickups[second] - pickups[first] >= 5:
            return
        # An initial shadow or fingertip may have changed with the first
        # grasp. Look for the smaller intact print in the next clear view.
        view = copy(original)
        view.rgb = original.rgb.copy()
        rgb = self.clear_visits[0][1]
        view.rgb[: len(rgb)] = rgb
        source = self.items[second]
        exposed = [
            b for b in table_items(view, True, initial=False)
            if np.linalg.norm(b.xy - source.xy) < 0.05 and b.l < 0.8 * source.l
        ]
        if len(exposed) != 1:
            return
        idx = self.indices(exposed[0])
        times = self.times[idx]
        late = times[times > pickups[second] + 4]
        # Seeing the same print over two separate bin trips confirms
        # persistence even if a moving shadow erased most timestamps.
        repeated = False
        if len(self.clear_visits) >= 2:
            other = self.clear_visits[1][1]
            y, x = idx
            inside = y < len(rgb)
            change = cv2.absdiff(rgb, other).max(2)[y[inside], x[inside]]
            repeated = np.count_nonzero(change < 25) > 0.75 * len(times)
        if len(late) < max(28, (0.12 if repeated else 0.25) * len(times)):
            return
        stamp = np.median(late)
        if np.mean(abs(late - stamp) <= 2) < 0.7:
            return
        if any(abs(stamp - pickups[i]) < 3 for i in self.order[2:]):
            return
        pickups[second] = stamp
        self.order.sort(key=pickups.__getitem__)
        self.recovered = list(self.items)
        self.recovered[second] = exposed[0]
        original.rgb[idx] = view.rgb[idx]
        return True

    def timed_sources(self, original):
        """Separate adjacent objects by when their original pixels vanished."""
        times = self.times * self.pending
        mask = _table_mask(original, True, times)
        # One observation per eight actions. A grasp usually removes most
        # of its print in one or two observations, well before the next one.
        votes = np.bincount(times[mask > 0], minlength=self.tick + 1)
        peaks = []
        for _ in range(5):
            k = int(votes.argmax())
            if votes[k] < 28:
                break
            peaks.append(k)
            votes[max(0, k - 3) : k + 4] = 0
        if len(peaks) != 5:
            return
        sources = []
        for k in sorted(peaks):
            region = np.uint8((mask > 0) & (abs(times - k) <= 1))
            region = cv2.morphologyEx(
                region, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
            )
            contours = cv2.findContours(
                region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )[0]
            t = max(contours, key=cv2.contourArea)
            if cv2.contourArea(t) < 45:
                return
            a = _item(original, t, 0.056)
            if not (0.008 < a.w < 0.145 and 0.027 < a.l < 0.225):
                return
            if any(np.linalg.norm(b.xy - a.xy) < 0.048 for b in sources):
                return
            sources.append(a)
        return sources

    def update(self, c, step):
        self.tick += 1
        now = self.zone(c)
        moving = np.mean(cv2.absdiff(now, self.previous).max(2) > 24) > 0.003
        self.previous = now
        self.still = 0 if moving else self.still + 1
        home = self.gate.update(c)
        # A returned arm can have different highlights and shadows. Require
        # the original spatial pattern as well as sustained stillness.
        template = self.gate.home
        returned = (
            template.std((0, 1)).mean() > 12
            and cv2.matchTemplate(self.gate.crop(c), template, cv2.TM_CCOEFF_NORMED)[
                0, 0
            ]
            > 0.86
        )
        # Verify the palm independently of the upper link. This also
        # tolerates changes to the lighting near the top of the image.
        palm = template[31:]
        if not returned and palm.std((0, 1)).mean() > 15:
            returned = (
                cv2.matchTemplate(self.gate.crop(c)[31:], palm, cv2.TM_CCOEFF_NORMED)[
                    0, 0
                ]
                > 0.92
            )
        self.settled = self.settled + 1 if self.gate.away and returned else 0
        if moving or not (self.gate.still or self.settled):
            self.quiet_since = None
        if self.quiet_since is None and (self.gate.still or self.settled):
            self.quiet_since = step
        # A white arm over the original footprint is not evidence of pickup.
        end = round(0.405 * len(self.times))
        rgb = c.rgb[:end]
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        if self.observe_visit(rgb, s, v):
            self.still = 0
        wood = (h >= 3) & (h <= 19) & (s > 54) & (s < 198) & (v > 65) & (v < 202)
        change = cv2.absdiff(rgb, self.start[:end]).max(2)
        exposed = wood & (change > 30)
        # Confirmation can come out of order if a carried item hides a
        # previously cleared site. Timestamp the loss of the original pixels.
        visible = self.last_visible[:end]
        visible[change < 20] = self.tick
        times = self.times[:end]
        times[change < 20] = 0
        confirmed = (times == 0) & exposed & self.pending[:end]
        times[confirmed] = visible[confirmed] + 1
        self.pending[:end] = exposed

        def pickup(idx):
            # A hand or shadow passing over a slot cannot leave a permanent
            # removal timestamp if the original object is visible again.
            if np.mean(self.pending[idx]) < 0.18:
                return np.inf
            return self.removal(idx)

        pickups = [pickup(idx) for idx in self.samples]
        self.order[:] = [int(i) for i in np.argsort(pickups) if np.isfinite(pickups[i])]
        if not (home or self.settled >= 3) or self.still < 2:
            return False
        original = copy(c)
        original.rgb = self.start
        visits = self.departures(original)
        if not visits and len(self.clear_visits) == 4:
            visits = self.departures(original, rgb)
        if visits:
            # A crossing palm can leave a large bright difference with no
            # lasting removal. Prefer five distinct timed prints in that case.
            if any(
                a is not None and not np.isfinite(self.removal(self.indices(a)))
                for a in visits
            ):
                visits = self.timed_sources(original) or visits
            self.recovered = visits
            self.order[:] = range(5)
            return True
        if self._separate_early_changes(original, pickups):
            return True
        complete = len(self.order) == 5 and np.min(np.diff(sorted(pickups))) >= 2
        # A geometric split can put most of a small dark case into the
        # adjacent toy's contour. Check broad regions against pickup times.
        if complete and all(
            np.ptp(x) < 55 or np.ptp(y) < 44 for y, x in self.samples
        ):
            return True
        # Prefer independently timed disappearances over inferred slots.
        timed = self.timed_sources(original)
        if timed:
            self.recovered = timed
            self.order[:] = range(len(timed))
            return True
        if complete:
            return True
        candidates = table_items(original, True, self.times * self.pending)
        times = [pickup(self.indices(a)) for a in candidates]
        if len(set(times) - {np.inf}) == 5:
            self.recovered = candidates
            self.order[:] = np.argsort(times).tolist()
            return True
        # Steps are simulator ticks, not observation chunks. No elapsed-time
        # deadline can override a moving teacher or an occupied start table.
        if self.quiet_since is None or step - self.quiet_since < 28:
            return False
        # Reject wood-grain edges before counting residual components.
        mask = cv2.morphologyEx(
            _table_mask(c, True), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        scale = mask.size / (640 * 480)
        # Two small dark fingertip edges can remain below the parked
        # white palm. Only discount remnants in that narrow strip.
        x, y, w, h, areas = stats.T
        fingers = (
            (x > 0.44 * mask.shape[1])
            & (x + w < 0.56 * mask.shape[1])
            & (y + h < 0.29 * len(mask))
            & (areas < 64 * scale)
        )
        areas = areas[~fingers]
        if np.count_nonzero(areas > 24 * scale) > 1 or np.any(areas > 125 * scale):
            return False
        if len(set(pickups + times) - {np.inf}) < 3:
            return False
        if len(set(times) - {np.inf}) > len(set(pickups) - {np.inf}):
            self.recovered = candidates
            pickups = times
        self.order[:] = [
            int(i)
            for i in np.argsort(pickups, kind="stable")
            if np.isfinite(pickups[i])
        ]
        return True


def _outside_drop(c, before, dst, reference, remaining):
    """Find a newly landed object on wood, never a queued source or bin contents."""
    arrivals = table_items(c, initial=False, cleared=True, outside=True, before=before)
    best, cost = None, 2.05
    for obj in arrivals:
        # A small shift during an earlier missed pinch can leave a narrow
        # strip of changed pixels along an otherwise stationary source.
        if obj.w < 0.35 * np.exp(reference[0]):
            continue
        x, y = abs(obj.xy - dst)
        # Projecting a protruding toy down to the table can put it
        # beyond the far rim. Only recover landings with room on wood.
        if obj.xy[0] < dst[0] and y < 0.175:
            # At the outer wall a perched toy projects past the rim.
            # Recover only a fully separated footprint on wood.
            if x < 0.13 + obj.l / 2:
                continue
        if x < 0.13 and y < (0.22 if obj.xy[1] > dst[1] else 0.175):
            continue
        u, v, w, h = cv2.boundingRect(obj.contour)
        old = before[v : v + h, u : u + w]
        hsv = cv2.cvtColor(old, cv2.COLOR_RGB2HSV)
        wood = ~_paint(*cv2.split(hsv))
        if wood.mean() < 0.5:
            continue
        if any(np.linalg.norm(obj.xy - b.xy) < 0.042 for b in remaining):
            continue
        # A bouncing handset can land on its edge, hiding most of the print.
        value = similarity_cost(reference, appearance(c, obj), belt=True)
        if not remaining and max(obj.color) < 45:
            # An overturned toy shows its black underside. Recover it
            # only with both dimensions intact and no queued neighbors.
            ratio = np.array([obj.w, obj.l]) / np.exp(reference[:2])
            if np.all((ratio > 0.76) & (ratio < 1.28)) and obj.xy[0] > -0.27:
                value -= 0.65
        if value < cost:
            best, cost = obj, value
    return best


def _replay_sources(original, clear, far, own, order):
    """Assign in demonstration order, retaining the actual matched row indices."""
    exposed = table_items(clear, cleared=True, initial=False)
    if len(exposed) < len(order):
        exposed = table_items(clear, cleared=True)
    # The glare filter can strip a brown body down to a small pale
    # patch. Keep a complete previously visible silhouette at that site.
    for j, b in enumerate(exposed):
        if b.l < 0.045:
            full = [
                a for a in own
                if a.l > 1.8 * b.l and np.linalg.norm(a.xy - b.xy) < 0.030
            ]
            if len(full) == 1:
                exposed[j] = full[0]
    # Finger occlusion and touching items can produce different omissions.
    # Preserve a missing candidate's print from the image that exposed it.
    if len(exposed) < len(order):
        for a in own:
            if all(np.linalg.norm(a.xy - b.xy) > 0.048 for b in exposed):
                exposed.append(a)
    if any(far[i] is None for i in order):
        exposed = sorted(
            exposed, key=lambda a: cv2.contourArea(a.contour), reverse=True
        )[: len(order)]
    refs = [appearance(original if a in own else clear, a) for a in exposed]
    own = exposed
    if not own or not order:
        return []
    demos = [
        appearance(original, far[i]) if far[i] is not None else None for i in order
    ]

    def cost_of(demo, sig):
        # The distant silhouette includes more of the object's vertical
        # side. A long, wide silhouette is unlikely to be a small loop,
        # even when dark cloth and a shadowed strap share their colors.
        if demo is None:
            # Only one pickup was fully occluded. Reserve its position
            # and let the other four matches determine the remaining slot.
            return 0.0 if len(own) == len(order) else 1e3
        dw, dl = np.exp(demo[:2])
        nl = np.exp(sig[1])
        scale = max(0, np.log(dl / nl) - np.log(1.48)) if dw > 0.06 else 0
        return similarity_cost(demo, sig) + 1.6 * scale

    cost = np.array([[cost_of(demo, sig) for sig in refs] for demo in demos])

    def paint(view, item):
        if item is None:
            return np.zeros(6)
        x, y, w, h = cv2.boundingRect(item.contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [item.contour - [x, y]], -1, 1, -1)
        r, g, b = view.rgb[y : y + h, x : x + w][mask > 0].astype(int).T
        # A gray display also has green pixels. Look for a dark green
        # band on a small loop, and separate pale cyan from dark green.
        band = (g - r > 10) & (g - b > 4) & (g < 160)
        cyan = (g - r > 20) & (b - r > 20) & (g > 120)
        gold = (g - b > 52) & (r - b > 60) & (g > 88) & (abs(r - g) < 43)
        # Even a dark strap reveals the table through the middle.
        # Test a central patch independently of the segmented foreground.
        cx, cy = np.rint(cv2.minAreaRect(item.contour)[0]).astype(int)
        core = view.rgb[cy - 5 : cy + 6, cx - 5 : cx + 6]
        hsv = cv2.cvtColor(core, cv2.COLOR_RGB2HSV)
        wood = ~_paint(*cv2.split(hsv))
        loop = item.l < 0.107 and item.w > 0.034 and item.l < 1.8 * item.w
        # Silver digits on blue-grey plastic distinguish a handset from
        # a solid dark camera, including where their contours touched.
        case = (b > r + 9) & (b > g + 6) & (b < g + 45) & (g > 54)
        return np.array(
            [
                band.mean() if item.l < 0.108 else 0,
                cyan.mean(),
                gold.mean(),
                wood.mean() if loop else 0,
                case.mean() if item.l > 0.09 else 0,
                # A wooden toy and a dark plush can have similar shadowed
                # medians. Compare how much sunlit tan paint each shows.
                np.mean((r > 160) & (g > 110) & (b > 75) & (r - b > 52)),
            ]
        )

    f = np.array([paint(original, far[i]) for i in order])
    n = np.array([paint(clear, a) for a in own])
    # A pale plush and a wooden car can both be tan. Only boost an
    # unambiguous match, leaving the shared shape/print costs intact.
    if (f[:, -1] > 0.16).sum() > 1 or (n[:, -1] > 0.16).sum() > 1:
        f[:, -1] = 0
    for left, right, threshold in zip(f.T, n.T, [0.05, 0.08, 0.2, 0.52, 0.23, 0.20]):
        i, j = left.argmax(), right.argmax()
        if left[i] > threshold and right[j] > threshold:
            cost[i, j] -= 1.5
    rows, cols = linear_sum_assignment(cost)
    matches = {order[i]: j for i, j in zip(rows, cols)}
    if len(order) == 4 and len(own) == 5:
        # A fifth slot hidden by its neighbor has no individual timestamp.
        missing = next(i for i in range(5) if i not in order)
        matches[missing] = next(j for j in range(5) if j not in cols)
        order.append(missing)
    result = []
    for i in order:
        if i not in matches:
            break  # Never skip a missing pickup and advance to a later one.
        j = matches[i]
        result.append((own[j], refs[j]))
    return result


def _basket_landing(c, obj, dst):
    """Keep a wheeled toy off a dark stack when the near floor is clear."""
    if obj.h != CAR_HEIGHT:
        return dst

    def patch(xy, height):
        u, v = np.rint(c.project([*xy, c.z + height])).astype(int)
        return c.rgb[max(0, v - 16) : v + 16, max(0, u - 16) : u + 16]

    near = dst - [0, 0.075]
    stack = patch(dst, 0.070)
    floor = patch(near, 0.012)
    if stack.size and floor.size and np.mean(stack.max(2) < 100) > 0.5:
        if np.mean(floor.min(2) > 165) > 0.8:
            return near
    return dst


def imitate_sorting_sequence(agent, c):
    dst, far, own = demo_scene(c)
    watcher = SequenceWatcher(c, far)
    agent.mem["sequence"] = watcher.order
    agent.current = "watch demonstration"
    while True:
        yield None
        if watcher.update(agent.camera, agent.frames):
            break
    original = copy(c)
    original.rgb = watcher.start
    if watcher.recovered is not None:
        far = watcher.recovered
    yield clear_view(agent)
    yield None
    replay = _replay_sources(original, agent.camera, far, own, watcher.order)

    remaining = [a for a, _ in replay]
    for source, reference in replay:
        agent.mem["pick_reference"] = reference
        agent.mem["queued"] = remaining[1:]
        obj = source
        # A neighboring pinch can roll a toy or slide a handset. Reuse
        # the clear view already taken after the preceding release.
        if source is not replay[0][0]:
            choices = table_items(agent.camera, initial=False, cleared=True)
            nearby = [
                a
                for a in choices
                if np.linalg.norm(a.xy - source.xy) < 0.095
                and similarity_cost(reference, appearance(agent.camera, a)) < 1.10
            ]
            if len(nearby) == 1 and np.linalg.norm(nearby[0].xy - source.xy) > 0.005:
                obj = nearby[0]
        while obj is not None:
            if agent.frames >= 1490:
                return
            before = agent.camera.rgb.copy()
            obstacles = [obj if a is source else a for a in remaining]
            landing = _basket_landing(agent.camera, obj, dst)
            if not (yield from basket_drop(agent, obj, landing, obstacles)):
                obj = yield from _rescan(agent, obj, reference)
                continue
            # Swing the empty wrist to the outside of the basket without a
            # round trip through the folded home pose between every pair.
            side = agent.last
            if side == "left" and len(remaining) > 1:
                q = agent.joints(side).copy()
                q[0] += 0.52
                yield move("clear basket", side, q, 1.0, stay=1)
            else:
                yield clear_view(agent)
            yield None
            agent.last = None
            queued = agent.mem["queued"]
            obj = _outside_drop(agent.camera, before, dst, reference, queued)
            if obj is not None and obj.xy[0] < dst[0] and queued:
                # The folded wrist can briefly look like a dark arrival
                # behind the outer rim. Verify it after clearing both arms.
                yield clear_view(agent)
                yield None
                obj = _outside_drop(agent.camera, before, dst, reference, queued)
        remaining.remove(source)


def _rail(view):
    rgb = view.rgb
    r, g, b = cv2.split(rgb.astype(np.int16))
    blue = (b > 110) & (b - r > 36) & (b - g > 12)
    rows = np.flatnonzero(blue[: len(rgb) // 2].mean(1) > 0.33)
    if len(rows):
        return [rgb.shape[1] / 2, rows[-1] + 1]


def belt_height(c):
    """Intersect observations of the same far belt edge (parallel to world X)."""
    head = _rail(c)
    estimates = []
    if head is not None:
        for view in c.wrists.values():
            wrist = _rail(view)
            if wrist is None:
                continue
            # Both back-projections must have the same world Y at the deck.
            d0, d1 = [c.xy(head, z)[1] - view.xy(wrist, z)[1] for z in (0, 1)]
            if abs(d0 - d1) > 0.35:
                height = d0 / (d0 - d1)
                if 0.005 < height < 0.185:
                    estimates.append(height)
    return float(np.median(estimates)) if estimates else 0.072


def belt_items(c, height, background=None):
    """Subtract belt illumination and stripes. Segment bright rims independently."""
    rgb = c.rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    size = len(rgb)
    if background is None:
        # At t=0 the first object is already visible. Estimate highlights by
        # column and stripe offsets by row before a temporal median exists.
        cols = np.median(lab[round(0.26 * size) : round(0.56 * size) : 3], axis=0)
        delta = lab.astype("f") - cols
        delta -= np.median(delta[:, ::5], axis=1)[:, None]
    else:
        delta = lab.astype(np.int16) - cv2.cvtColor(background, cv2.COLOR_RGB2LAB)
    lum = delta[:, :, 0]
    chroma = np.max(abs(delta[:, :, 1:]), 2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 1), 32, 72)
    obj = (lum > 27) | (lum < -40) | (chroma > 10) | ((edges > 0) & (np.abs(lum) > 9))
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    masks = [
        (val > 195) & (sat < 65),
        (hue > 30) & (hue < 100) & (sat > 76) & (val > 100),
        (gray < 47) & (lum < -16),
        obj,
    ]
    items = []
    for kind, mask in enumerate(masks):
        mask[: round(0.255 * size)] = False
        mask[round(0.62 * size) :] = False
        binary = cv2.morphologyEx(
            np.uint8(mask), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        # Keep color masks identical before and after acquiring a background.
        # Opening only the first rider can sever a thin printed border.
        if background is None and kind >= 2:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(t) < 110:
                continue
            a = _item(c, t, height + 0.02)
            if not (0.017 < a.w < 0.19 and 0.029 < a.l < 0.275 and a.solid > 0.42):
                continue
            if kind == 0 and (a.w < 0.068 or a.l > 1.45 * a.w or a.solid < 0.68):
                continue
            if kind == 2 and (a.w < 0.084 or a.l < 0.10):
                continue
            if kind == 1 and a.w < 0.034:
                continue
            if abs(a.xy[0]) > 0.56 or abs(a.xy[1]) > 0.25:
                continue
            # Thin handsets and dishes travel close to the belt. Larger dark
            # silhouettes include the side of the body facing the head camera.
            if kind == 0:
                # A cup's bright circular top is well above the belt. Its
                # visible shaded skirt extends below it, unlike a flat plate.
                t = cv2.convexHull(t)
                x, y, w, d = cv2.boundingRect(t)
                skirt = gray[
                    y + d : y + d + max(3, d // 4), x + w // 4 : x + 3 * w // 4
                ]
                raised = skirt.size and np.mean(skirt > 110) > 0.45
                h = 0.092 if raised else 0.032
            elif kind == 1 and a.l < 1.35 * a.w:
                h = a.w
            elif kind == 2 and a.l < 0.165 and a.color[2] > a.color[0] + 3:
                # Dark teal base of a standing figure. Track the foot.
                h = 0.022
            elif a.l > 1.55 * a.w and a.color[2] >= a.color[0] and a.color[2] > 65:
                h = 0.021
            elif a.l > 2 * a.w:
                h = np.clip(0.51 * a.w, 0.019, 0.049)
            else:
                h = np.clip(0.81 * a.w, 0.024, 0.118)
            a = _item(c, t, height + (h if kind == 0 else h / 2))
            if any(np.linalg.norm(a.xy - b.xy) < max(0.046, 0.46 * b.l) for b in items):
                continue
            items.append(replace(a, h=h))
    return items


def moving_items(c, previous, height):
    delta = cv2.absdiff(previous, c.rgb).max(2)
    return [
        a
        for a in belt_items(c, height, previous)
        if np.mean(delta[a.contour[:, 0, 1], a.contour[:, 0, 0]] > 20) > 0.10
    ]


@dataclass(eq=False)
class BeltTrack:
    samples: list = field(default_factory=list)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def add(self, t, a, sig):
        self.samples.append((t, a, sig))
        if len(self.samples) >= 3:
            recent = self.samples[-8:]
            ts = np.array([s[0] for s in recent], float)
            ts -= ts.mean()
            self.velocity = ts @ np.array([s[1].xy for s in recent]) / (ts @ ts)

    def prototype(self):
        # Avoid learning a merged neighbor or shadow as the reference when
        # the silhouette changes progressively on its way across the belt.
        anchor = np.median([s[2] for s in self.samples[:3]], 0)
        clean = [
            s for s in self.samples if similarity_cost(anchor, s[2], belt=True) < 1.05
        ]
        views = sorted(clean, key=lambda s: abs(s[1].xy[0]))[:5]
        return np.median([s[2] for s in views], 0) if len(views) >= 3 else anchor

    def speed(self):
        """Signed metres per action, using separated, timestamped centers."""
        samples = self.samples[-16:]
        # Reject a last-frame merge even when it still associates with
        # the cue. Its center can bias every long baseline in a short pass.
        if len(samples) >= 5:
            dims = np.array([(a.w, a.l, a.h) for _, a, _ in samples])
            clean = np.max(abs(dims / np.median(dims, 0) - 1), axis=1) < 0.18
            if clean.sum() >= 3:
                samples = [s for s, valid in zip(samples, clean) if valid]
        span = (samples[-1][0] - samples[0][0]) / 3
        return float(
            np.median(
                [
                    (b.xy[0] - a.xy[0]) / (tb - ta)
                    for ta, a, _ in samples
                    for tb, b, _ in samples
                    if tb - ta >= span
                ]
            )
        )


class Conveyor:
    def __init__(self):
        self.first = None
        self.reference = None
        self.tracks = []
        self.velocity = None
        self.background = []
        self.deck = None
        self.staged = False

    def sense(self, c, height, t):
        if t % 16 == 0 and (self.deck is None or not self.staged):
            self.background = self.background[-4:] + [c.rgb.copy()]
            if len(self.background) >= 3:
                k = len(self.background) // 2
                self.deck = np.partition(np.stack(self.background), k, axis=0)[k].copy()
        items = belt_items(c, height, self.deck)

        # Exclude edge fragments from the speed fit and reference crop.
        def whole(a):
            x, _, w, _ = cv2.boundingRect(a.contour)
            return x > 1 and x + w < c.rgb.shape[1] - 1

        return self.observe(c, [a for a in items if whole(a)], t)

    def observe(self, c, items, t):
        sigs = [appearance(c, a) for a in items]
        self.tracks = [tr for tr in self.tracks if t - tr.samples[-1][0] <= 40]
        costs = np.full((len(self.tracks), len(items)), 1e4)
        for i, tr in enumerate(self.tracks):
            last, b, sig = tr.samples[-1]
            dt = t - last
            velocity = tr.velocity
            if len(tr.samples) < 3 and self.velocity is not None:
                velocity = self.velocity
            for j, a in enumerate(items):
                err = np.linalg.norm(a.xy - b.xy - velocity * dt)
                cost = similarity_cost(sig, sigs[j], belt=True)
                if err < (0.115 if len(tr.samples) < 3 else 0.063) and cost < 2.0:
                    costs[i, j] = err + 0.036 * cost
        matches = {
            j: self.tracks[i]
            for i, j in zip(*linear_sum_assignment(costs))
            if costs[i, j] < 1e4
        }
        moving = []
        for j, a in enumerate(items):
            if j not in matches:
                matches[j] = BeltTrack()
                self.tracks.append(matches[j])
            tr = matches[j]
            tr.add(t, a, sigs[j])
            vx, vy = tr.velocity
            if 0.00045 < abs(vx) < 0.014 and abs(vy) < 0.48 * abs(vx):
                moving.append(tr)
        if not moving:
            return
        if self.reference is None:
            self.reference = min(
                moving,
                key=lambda tr: (
                    tr.samples[0][0],
                    -np.sign(tr.velocity[0]) * tr.samples[-1][1].xy[0],
                ),
            )
        if self.reference in moving:
            self.first = self.reference.prototype()
            # Signed metres per action tick. Long baselines suppress pixel
            # quantization, and the median tolerates a clipped first/last box.
            self.velocity = np.array([self.reference.speed(), 0.0])
        # A single median can wash out the print or straddle a change in
        # illumination. Compare to clean views of the first rider too.
        views = [
            sig
            for _, _, sig in self.reference.samples[::3]
            if similarity_cost(self.first, sig, belt=True) < 1.05
        ]

        def score(sig):
            base = similarity_cost(self.first, sig, belt=True)
            return 0.5 * (
                base
                + min([base] + [similarity_cost(ref, sig, belt=True) for ref in views])
            )

        candidates = []
        for tr in moving:
            if tr is self.reference or tr.velocity[0] * self.velocity[0] <= 0:
                continue
            if abs(tr.speed() / self.velocity[0] - 1) > 0.35:
                continue
            last, b, _ = self.reference.samples[-1]
            _, a, _ = tr.samples[-1]
            # A lost/reacquired first track lies on its original trajectory.
            # A new arrival trails it, including after a long empty interval.
            lag = (b.xy[0] + (t - last) * self.velocity[0] - a.xy[0]) * np.sign(
                self.velocity[0]
            )
            if lag < max(0.12, 0.85 * a.l):
                continue
            votes = [score(sig) for _, _, sig in tr.samples[-5:]]
            # The first view of a new track can include the belt edge
            # or another rider. Require repeated clean observations.
            cost = min(score(tr.prototype()), np.median(votes))
            if cost >= 1.24:
                continue
            if np.count_nonzero(np.array(votes) < 1.24) >= 2:
                candidates.append((cost, tr, a))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.16:
                return
            _, tr, a = candidates[0]
            # A three-frame candidate fit is noisy. Use the first rider's
            # longer baseline for the entire approach and close.
            v = self.velocity.copy()
            recent = tr.samples[-5:]
            centers = np.array([b.xy + (t - stamp) * v for stamp, b, _ in recent])
            center = np.median(centers, axis=0)
            if np.linalg.norm(center - a.xy) > 0.012:
                a = recent[np.argmin(np.linalg.norm(centers - center, axis=1))][1]
            return replace(a, xy=center), v

    def stage(self, agent, height):
        if self.staged or self.velocity is None or self.deck is None:
            return
        last, a, _ = self.reference.samples[-1]
        sign = np.sign(self.velocity[0])
        if sign * a.xy[0] < 0.34 or agent.frames - last < 16:
            return
        # The cue has exited downstream. The second pass may be in another
        # lane or at another yaw. Leave the upstream half unobstructed.
        side = "left" if sign < 0 else "right"
        _, jaw, grip, _ = _belt_grip(a, height)
        xy = np.array([0.21 * sign, a.xy[1]])
        z = max(grip + 0.08, height + a.h + 0.034)
        q = down(agent.camera, side, xy, z, jaw, agent.joints(side))
        if q is not None:
            self.staged = True
            return move("ready over belt", side, q, 1.0, 0.108)


def _belt_grip(a, height):
    p = a.xy.copy()
    jaw = a.jaw
    z = height + min(0.035, 0.45 * a.h)
    opening = 1.0
    if a.l < 1.35 * a.w:
        # The box angle of a sphere or cup is arbitrary. Close along the
        # belt, keeping the two fingertips level even on a distant lane.
        jaw = 0.0
        if min(a.color) > 150 and a.w > 0.085 and a.h < 0.045:
            # Only a shallow dish needs a rim grasp. A tapered cup is
            # narrower than its bright lid at the grasp height.
            p[1] -= 0.39 * a.w
            jaw, opening = np.pi / 2, 0.72
    return p, jaw, z, opening


PINCH_STEPS = 12


def _pinch_lift(c, side, p, grip, jaw, opening, low, v):
    """Command one IK sample per belt tick, then lift on a fixed vertical."""
    path = []
    prev = low
    base = c.robot[side]
    rotation = chain(low, base)[-1][1]
    # interpolate imposes a four-step minimum for changes above 0.1.
    # Smaller increments keep the commanded contact time exact.
    for tick in range(1, PINCH_STEPS + 1):
        xy = p + tick * v
        q = solve_ik(base, [*xy, c.z + grip], rotation, prev, iterations=0)
        if q is None or max(abs(q - prev)) > 0.083:
            return
        gap = opening * max(0, 1 - tick / (PINCH_STEPS - 1))
        path.append(move("track and close", side, q, gap, 0.083))
        prev = q
    for i in range(1, 5):
        q = down(c, side, xy, grip + i * 0.046, jaw, prev)
        if q is None or max(abs(q - prev)) > 0.8:
            return
        path.append(
            move("lift match", side, q, 0, 0.062, stay=4 if i == 4 else 0, minimum=3)
        )
        prev = q
    return path


def intercept_plan(agent, a, v, height):
    """Pre-position downstream, then follow the lane on the action clock."""
    c = agent.camera
    origin, jaw, grip, opening = _belt_grip(a, height)
    hover = max(grip + 0.084, height + a.h + 0.034)
    side = "left" if v[0] < 0 else "right"
    start = agent.joints(side)
    base = c.robot[side]
    # Prefer a near-vertical approach. Longer transits are spent waiting
    # above the interception lane, not stretching a joint-space swing.
    goal = np.copysign(np.clip(0.19 + 0.55 * origin[1], 0.10, 0.25), v[0])
    limit = 700 - agent.frames - PINCH_STEPS - 34
    arrival = round((goal - origin[0]) / v[0])
    contact = min(limit, max(20, arrival))
    for t in sorted(range(16, limit + 1), key=lambda t: abs(t - contact)):
        p = origin + t * v
        last = p + PINCH_STEPS * v
        if abs(last[0]) > 0.44 or p[0] * np.sign(v[0]) < -0.13:
            continue
        far = max((p, last), key=lambda pt: np.linalg.norm(pt - base[0][:2]))
        anchor = down(c, side, far, grip, jaw, start)
        if anchor is None:
            continue
        rotation = chain(anchor, base)[-1][1]
        low = solve_ik(base, [*p, c.z + grip], rotation, anchor, iterations=0)
        if low is None:
            continue
        for descent in (12, 15, 18):
            transit = t - descent
            high = down(c, side, p - descent * v, hover, jaw, low)
            if high is None or max(abs(low - high)) > descent * 0.085:
                continue
            travel = max(4, int(np.ceil(max(abs(high - start)) / 0.108)))
            if travel > transit:
                continue
            # Joint smoothstep alone stops the wrist at contact, then
            # restarts it during closure. Keep horizontal velocity constant
            # all the way down, easing only the vertical component.
            approach = []
            prev = high
            for tick in range(1, descent + 1):
                xy = origin + (transit + tick) * v
                f = tick / descent
                z = hover + (grip - hover) * f**2 * (3 - 2 * f)
                q = low if tick == descent else down(c, side, xy, z, jaw, prev)
                if q is None or max(abs(q - prev)) > 0.11:
                    break
                approach.append(move("intercept", side, q, opening, 0.11))
                prev = q
            if len(approach) < descent:
                continue
            loaded = _pinch_lift(c, side, p, grip, jaw, opening, low, v)
            if loaded is None:
                break
            return side, [
                move(
                    "lead belt",
                    side,
                    high,
                    opening,
                    0.108,
                    stay=transit - travel,
                    minimum=travel,
                ),
                *approach,
                *loaded,
            ]


def _wrist_contact(c, side, color):
    """Look for the rider's color at the raised tips, excluding the fingers."""
    p, r = pose(c.state, side)
    tip = p + TIP * r[:, 0]
    rgb, valid = c.wrist_metric_patch(side, tip[:2], tip[2] - c.z, 0.042, 800, True)
    y, x = np.ogrid[: len(rgb), : len(rgb)]
    radius = np.hypot(y - len(rgb) // 2, x - len(rgb) // 2)
    similar = np.linalg.norm(rgb.astype(float) - color, axis=2) < 52
    center = (radius < 18) & (valid > 0)
    outer = (radius > 29) & (valid > 0)
    return (
        center.sum() > 35
        and outer.sum() > 35
        and similar[center].mean() > max(0.28, similar[outer].mean() + 0.18)
    )


def intercept(agent, a, v, height):
    plan = intercept_plan(agent, a, v, height)
    if not plan:
        return False
    side, path = plan
    tracker = agent.mem.get("conveyor")
    # Refit the incoming lane while it is still unobstructed. Keep that
    # prediction if the wrist hides the final observation. The barrier
    # consumes the last tick of each eight-action chunk.
    elapsed = 0
    for reserve in (64, 24):
        if tracker is None or tracker.deck is None:
            break
        lead = path[0]
        wait = (lead.minimum + lead.stay - reserve) // 8 * 8
        if wait <= lead.minimum:
            continue
        if not elapsed:
            target = appearance(agent.camera, a)
        yield replace(lead, stay=wait - lead.minimum - 1)
        yield None
        c = agent.camera
        elapsed += wait
        predicted = a.xy + elapsed * v
        candidates = [
            b
            for b in belt_items(c, height, tracker.deck)
            if np.linalg.norm(b.xy - predicted) < 0.047
            and abs(b.xy[1] - predicted[1]) < 0.018
            and similarity_cost(target, appearance(c, b), belt=True) < 1.24
        ]
        path[0] = replace(lead, minimum=1, stay=lead.minimum + lead.stay - wait - 1)
        if len(candidates) == 1:
            b = candidates[0]
            measured = (b.xy[0] - a.xy[0]) / elapsed
            if abs(measured / v[0] - 1) < 0.12:
                corrected = intercept_plan(agent, b, np.array([measured, 0.0]), height)
                if corrected:
                    side, path = corrected
                    v = np.array([measured, 0.0])
    yield from path
    yield None
    # Aperture is normalized to 88 mm. Even a small residual after a closed
    # command is evidence of contact. A belt-plane detection cannot veto it.
    agent.holding = agent.aperture(side) > 0.006 or _wrist_contact(
        agent.camera, side, a.color
    )
    if not agent.holding:
        yield move("miss", side, agent.joints(side), 1.0, stay=2)
    return agent.holding


def _conveyor_flush(c):
    """Recover the table-level deck rejected by belt_height's raised-deck gate."""
    head = _rail(c)
    if head is None:
        return False
    estimates = []
    for view in c.wrists.values():
        edge = _rail(view)
        if edge is None:
            continue
        d0, d1 = [c.xy(head, z)[1] - view.xy(edge, z)[1] for z in (0, 1)]
        if abs(d0 - d1) > 0.35:
            estimates.append(d0 / (d0 - d1))
    # A pixel on the distant edge is several mm. Snap to the known base
    # plane only with independent support from both wrists.
    return len(estimates) == 2 and max(map(abs, estimates)) < 0.010


def _conveyor_faces(c):
    """Fit visible top faces, excluding shadows and the shaded side of a cup."""
    r, g, b = cv2.split(c.rgb.astype(np.int16))
    hue, sat, val = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    case = (b - r > 7) & (b - g > 5) & (b > 70) & (b < 200)
    ink = (b - r > 48) & (b - g > 40) & (b > 65)
    masks = (
        ("display", (hue > 30) & (hue < 65) & (sat > 78) & (val > 100), 0.009),
        ("handle", (hue > 60) & (hue < 98) & (sat > 70) & (val > 90), 0.026),
        ("phone", case | ((val > 148) & (sat < 60)), 0.017),
        ("lid", (val > 205) & (sat < 65), 0.092),
        ("lid", (val > 195) & (sat < 65), 0.092),
        # Isolate a specular top even if the skirt joined both masks.
        ("lid", (val > 212) & (sat < 65), 0.092),
        ("label", ink, 0.045),
        ("band", (r - g > 24) & (g - b > 5) & (r > 70), 0.032),
    )
    lids = []
    for kind, mask, plane in masks:
        mask[: len(mask) // 4] = False
        mask[round(0.62 * len(mask)) :] = False
        binary = cv2.morphologyEx(
            np.uint8(mask), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(t)
            if x < 2 or x + w >= mask.shape[1] - 1 or cv2.contourArea(t) < 110:
                continue
            if kind == "band":
                # Grasp the curved headband above the gap between the earcups.
                # Only the top arc stays visible as a finger masks one ear.
                points = t[:, 0]
                arc = points[points[:, 1] <= y + 14]
                if w >= 55 and h >= 22 and np.ptp(arc[:, 0]) >= 40:
                    a = _item(c, cv2.convexHull(t), plane)
                    center = [np.median(arc[:, 0]), y + 7]
                    yield replace(a, xy=c.xy(center, plane), h=0.048, jaw=np.pi / 2)
                continue
            if kind == "label":
                # A cylinder may lie on its side on the first pass and stand on
                # the next. Only compare the print, without its silver border.
                above = np.mean(g[y - 14 : y, x : x + w] > 175)
                below = np.mean(g[y + h : y + h + 14, x : x + w] > 175)
                if max(above, below) <= 0.18:
                    continue
                upright = above > below
                a = _item(c, t, 0.100 if upright else plane)
                if not (0.014 < a.w < 0.095 and 0.036 < a.l < 0.17):
                    continue
                if upright:
                    # A second patch on the lower skirt can enter before the
                    # top. Require a silver cap, not just the edge of a stripe.
                    if above < 0.34:
                        continue
                    yield replace(a, h=0.14, jaw=0.0)
                    continue
                # The print occupies only one end. Locate the center and
                # short axis on the entire horizontal body.
                body = ink | ((val > 160) & (sat < 76)) | ((r > 110) & (r - g > 50))
                body = cv2.morphologyEx(
                    np.uint8(body), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
                )
                _, labels = cv2.connectedComponents(body)
                u, row = t[0, 0]
                points = cv2.findNonZero(np.uint8(labels == labels[row, u]))
                cyl = _item(c, cv2.convexHull(points), 0.030)
                if 0.045 < cyl.w < 0.105 and 0.12 < cyl.l < 0.21:
                    yield replace(a, xy=cyl.xy, h=0.055, jaw=cyl.jaw)
                continue
            a = _item(c, t if kind == "handle" else cv2.convexHull(t), plane)
            if abs(a.xy[1]) > 0.21:
                continue
            if kind == "display":
                if 0.036 < a.w <= a.l < 0.083 and a.l < 1.4 * a.w:
                    # A flat display in a colored shell, not a sphere.
                    yield replace(a, h=0.014)
            elif kind == "handle":
                if 0.045 < a.w < 0.115 and 0.12 < a.l < 0.19:
                    yield replace(a, h=0.045)
            elif kind == "phone":
                if (
                    0.032 < a.w < 0.072
                    and 0.09 < a.l < 0.145
                    and a.l > 1.65 * a.w
                    and case[y : y + h, x : x + w].mean() > 0.10
                ):
                    yield replace(a, h=0.019)
            elif 0.078 < a.w < 0.120 and a.l < 1.25 * a.w:
                if any(np.linalg.norm(a.xy - center) < 0.060 for center in lids):
                    continue
                lids.append(a.xy)
                # The dish is wider than the cup even projected at lid
                # height. Reproject at the rim before estimating belt speed.
                if a.w > 0.105 and a.l > 0.108:
                    yield replace(_item(c, a.contour, 0.030), h=0.030)
                else:
                    yield replace(a, h=plane)


def _conveyor_label_match(tracker, t):
    """A change in cylinder pose can defeat the full silhouette vote."""
    if tracker.reference is None:
        return
    last, cue, _ = tracker.reference.samples[-1]
    if cue.h not in (0.055, 0.14) or not tracker.velocity[0]:
        return
    # Only relax the shape vote for a single later blue/silver track
    # with independently confirmed speed and a different trajectory.
    candidates = []
    for tr in tracker.tracks:
        stamp, a, _ = tr.samples[-1]
        if stamp != t or a.h not in (0.055, 0.14) or len(tr.samples) < 4:
            continue
        vx = tracker.velocity[0]
        lag = (cue.xy[0] + (t - last) * vx - a.xy[0]) * np.sign(vx)
        if tr.samples[0][0] <= last + 40 or lag < 0.12:
            continue
        if (
            abs(tr.speed() / vx - 1) < 0.15
            and similarity_cost(tracker.first, tr.prototype(), belt=True) < 1.95
        ):
            candidates.append(a)
    if len(candidates) == 1:
        return candidates[0], tracker.velocity


def _teal_base(c):
    # Dark turquoise is visible on the circular foot even when the torso
    # occludes its center. Ignore the rails and the brighter green handle.
    r, g, b = cv2.split(c.rgb.astype(np.int16))
    mask = (g - r > 9) & (b - r > 9) & (abs(g - b) < 24) & (g < 135)
    mask[: int(0.33 * len(mask))] = False
    mask[int(0.58 * len(mask)) :] = False
    return mask


def _dark_riders(c):
    """Separate a camera body from the painted base of a tall figurine."""
    teal = _teal_base(c)
    val = c.rgb.max(2)
    mask = np.uint8(val < 36)
    mask[: int(0.26 * len(mask))] = 0
    mask[int(0.60 * len(mask)) :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((6, 4), np.uint8))
    mask = cv2.morphologyEx(
        mask | np.uint8(teal), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)
    )
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(t)
        if x < 3 or x + w > mask.shape[1] - 3 or not (37 < w < 110 and 36 < h < 124):
            continue
        if cv2.contourArea(t) < 1000 or y > 232:
            continue
        patch_teal = teal[y : y + h, x : x + w]
        if patch_teal.sum() > 120:
            # Pinch the head, which is often offset from the pedestal.
            # Search along the projection of the vertical through the foot.
            v, u = np.nonzero(patch_teal)
            base = c.xy([x + np.median(u), y + np.percentile(v, 65)], 0.016)
            col, row = np.rint(c.project([*base, c.z + 0.194])).astype(int)
            if not 34 < col < val.shape[1] - 34 or row < 39:
                continue
            patch = c.rgb[row - 36 : row + 36, col - 34 : col + 34]
            hair = (patch.min(2) > 150) & (np.ptp(patch, axis=2) < 56)
            points = cv2.findNonZero(np.uint8(hair))
            if points is None or len(points) < 42:
                continue
            center = np.median(points.reshape(-1, 2), 0) + [col - 34, row - 36]
            a = _item(c, cv2.convexHull(t), 0.016)
            yield replace(a, xy=c.xy(center, 0.195), h=0.205, jaw=0.0)
        else:
            # The lower, narrower end of the dark T is the lens. The body
            # spans more than the gripper opening, so grip across the lens.
            a = _item(c, cv2.convexHull(t), 0.046)
            if not (0.088 < a.w < 0.17 and 0.119 < a.l < 0.295) or a.xy[1] < -0.16:
                continue
            points = c.xy(t[:, 0], 0.046)
            front = points[points[:, 1] < np.percentile(points[:, 1], 32)]
            offset = front.mean(0) - a.xy
            jaw = np.arctan2(offset[0], -offset[1])
            yield replace(a, xy=a.xy + 0.65 * offset, h=0.086, jaw=jaw)


def _dark_match(tracker, items, view, t):
    """Require a new track of the same structure at the measured speed."""
    tracker.observe(view, items, t)
    if tracker.reference is None:
        return
    last, cue, _ = tracker.reference.samples[-1]
    candidates = []
    for tr in tracker.tracks:
        stamp, a, _ = tr.samples[-1]
        if (
            stamp != t
            or tr.samples[0][0] < last + 40
            or a.h != cue.h
            or len(tr.samples) < 4
        ):
            continue
        if abs(tr.speed() / tracker.velocity[0] - 1) < 0.25:
            candidates.append(a)
    if len(candidates) == 1:
        return candidates[0], tracker.velocity


def _rider_wrist(c, side, a):
    """Measure the actual contact patch, independently of the moving shadow."""
    tall = a.h == 0.205
    plane = 0.195 if tall else 0.068
    rgb, valid = c.wrist_metric_patch(side, a.xy, plane, 0.12, 1000, True)
    yy, xx = np.ogrid[-120:121, -120:121]
    if tall:
        mask = (rgb.min(2) > 150) & (np.ptp(rgb, axis=2) < 60) & (xx**2 + yy**2 < 67**2)
    else:
        mask = (rgb.max(2) < 55) & (abs(xx) < 79) & (abs(yy) < 82)
    mask = cv2.morphologyEx(
        np.uint8(mask & (valid > 0)), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return a
    idx = 1 + np.argmax(stats[1:, 4])
    _, _, w, h, size = stats[idx]
    row, col = np.nonzero(labels == idx)
    if tall:
        if not (140 < size < 4000 and 14 < w < 77 and 12 < h < 76):
            return a
        center = np.array([np.median(col), np.median(row)])
        jaw = a.jaw
    else:
        if size < 2700 or h < 65 or w < 54:
            return a
        # A local section of the lens barrel has two parallel sides.
        # Sample widths back from the front edge along the fitted axis.
        front = np.percentile(row, 98)
        strip = (row > front - 47) & (row < front - 9)
        if strip.sum() < 900:
            return a
        left, right = np.percentile(col[strip], [3, 97])
        if not 47 < right - left < 94:
            return a
        center = np.array([(left + right) / 2, front - 31])
        body = col[row < front - 54]
        jaw = np.arctan2(center[0] - np.median(body), 62) if len(body) else a.jaw
        if abs(jaw) > 0.65:
            jaw = a.jaw
    delta = (center - 120) * [0.001, -0.001]
    if np.linalg.norm(delta) < 0.057:
        return replace(a, xy=a.xy + delta, jaw=jaw)
    return a


def _conveyor_grip(a):
    # Let a wide, tapered cup enter between the open fingers along X.
    # Thin cases need the jaws across their short dimension.
    if a.h == 0.048:
        # The full silhouette may be round. Always pinch across the arc.
        return a.jaw, 0.013
    if a.h == 0.030:
        return np.pi / 2, 0.009
    if a.h == 0.092:
        return np.pi / 2, 0.015
    if a.h == 0.205:
        return np.pi / 2, 0.171
    if a.h == 0.086:
        return a.jaw, 0.036
    if a.h > 0.11:
        return 0.0, 0.096
    return (0.0 if a.l < 1.4 * a.w else a.jaw), 0.40 * a.h


def _conveyor_drop(agent, a, v, tall_leader=False):
    """Schedule contact in action ticks, including the interpolated approach."""
    c = agent.camera
    side = "right" if v[0] > 0 else "left"
    start = agent.joints(side)
    jaw, grip = _conveyor_grip(a)
    if a.h == 0.030:
        # The open fingers cannot straddle the full dish. Put one inside.
        a = replace(a, xy=a.xy - [0, 0.4 * a.w])
    for goal in (0.045, 0.08, 0.12, 0.17):
        ticks = round((np.copysign(goal, v[0]) - a.xy[0]) / v[0])
        if ticks < 9 or agent.frames + ticks + 50 >= 700:
            continue
        p = a.xy + ticks * v
        low = down(c, side, p, grip, jaw, start)
        if low is None:
            continue
        # With a tall rider ahead, descend upstream of the pick line and
        # travel with the target. Parking low can knock the leader over.
        entry = p - 8 * v if tall_leader else p
        hover = max(0.080, grip + 0.058)
        if a.h > 0.11:
            hover = a.h + 0.045
        ready = down(c, side, entry, hover, jaw, low)
        if ready is None:
            continue
        # One action for the last 12 mm. Account for the joint speed limit
        # on the way down from 80 mm, before the timed final drop.
        near = down(c, side, p, grip + 0.012, jaw, low)
        if near is None or max(abs(low - near)) > 0.13:
            continue
        approach = max(3, int(np.ceil(max(abs(ready - near)) / 0.10)))
        wait = ticks - approach - 1
        approach_path = []
        if tall_leader:
            high = down(c, side, p - 14 * v, 0.235, jaw, ready)
            if high is None or max(abs(high - ready)) > 6 * 0.105:
                continue
            approach_path.append(
                move("follow over belt", side, ready, 1.0, 0.105, minimum=6)
            )
            ready = high
            wait -= 6
        travel = max(1, int(np.ceil(max(abs(ready - start)) / 0.105)))
        if wait < travel:
            continue
        loaded = _pinch_lift(c, side, p, grip, jaw, 1.0, low, v)
        if loaded is not None:
            return side, [
                move("ready over belt", side, ready, 1.0, 0.105, stay=wait - travel),
                *approach_path,
                move("approach match", side, near, 1.0, 0.10, minimum=approach),
                move("drop to match", side, low, 1.0, 0.13),
                *loaded,
            ]


def _conveyor_follow(agent, a, v):
    """Refit the later rider until the hand conceals it, then use the action clock."""
    side = "right" if v[0] > 0 else "left"
    goal = np.copysign(0.045, v[0])
    cue_speed = v[0]
    track = BeltTrack()
    track.add(agent.frames, a, appearance(agent.camera, a))
    # Keep clearance for preceding tall riders until they pass the pick line.
    jaw, _ = _conveyor_grip(a)
    pedestal = _teal_base(agent.camera).sum() > 150
    dark = a.h in (0.205, 0.086)
    # A tall leather bag can catch the wrist before the handle arrives.
    r, g, b = cv2.split(agent.camera.rgb.astype(np.int16))
    bag = a.h == 0.045 and np.count_nonzero(
        (r - g > 14) & (r - b > 10) & (g < 75) & (b >= g - 8)
    ) > 800
    lead_height = 0.31 if bag else 0.255 if pedestal or dark else 0.165
    q = down(
        agent.camera,
        side,
        np.array([goal - 19 * v[0] if dark else goal, a.xy[1]]),
        lead_height,
        jaw,
        agent.joints(side),
    )
    if q is None:
        return False

    def obstructed(items, xy):
        return a.h < 0.08 and any(
            b.h > 0.11
            and abs(b.xy[1] - xy[1]) < 0.095
            and 0.07 < (b.xy[0] - xy[0]) * np.sign(v[0]) < 0.235
            for b in items
        )

    tall_leader = bag or (pedestal and a.h < 0.1) or obstructed(
        _conveyor_faces(agent.camera), a.xy
    )
    yield move("lead belt", side, q, 1.0, 0.105)
    while True:
        yield None
        t = agent.frames
        last, prev, _ = track.samples[-1]
        predicted = prev.xy + (t - last) * v
        c = agent.camera
        items = list(_dark_riders(c) if dark else _conveyor_faces(c))
        tall_leader |= obstructed(items, predicted)
        visible = [
            b
            for b in items
            if np.linalg.norm(b.xy - predicted) < 0.045
            and b.h == prev.h
            and (
                dark
                or similarity_cost(track.samples[-1][2], appearance(c, b), belt=True)
                < 1.24
            )
        ]
        if len(visible) == 1:
            b = visible[0]
            track.add(t, b, appearance(c, b))
            if len(track.samples) >= 4:
                speed = track.speed()
                if abs(speed / cue_speed - 1) < 0.15:
                    v = np.array([speed, 0.0])
        recent = track.samples[-5:]
        xy = np.median([b.xy + (t - stamp) * v for stamp, b, _ in recent], 0)
        a = replace(recent[-1][1], xy=xy)
        if (goal - xy[0]) / v[0] <= 23 or t >= 600:
            break
    if dark:
        a = _rider_wrist(agent.camera, side, a)
    plan = _conveyor_drop(agent, a, v, tall_leader)
    if not plan:
        return False
    side, path = plan
    yield from path
    yield None
    agent.holding = agent.aperture(side) > 0.006 or _wrist_contact(
        agent.camera, side, a.color
    )
    if not agent.holding:
        yield move("miss", side, agent.joints(side), 1.0, stay=2)
    return agent.holding


def _raise_payload(agent, velocity):
    """Clear the deck even if a camera rotates to hang from its lens."""
    side = "right" if velocity[0] > 0 else "left"
    c = agent.camera
    q = agent.joints(side)
    p, r = chain(q, c.robot[side])[-1]
    tip = p + TIP * r[:, 0]
    jaw = np.arctan2(r[1, 1], r[0, 1])
    start = tip[2] - c.z
    if start >= 0.34:
        return
    for z in np.linspace(start, 0.35, 5)[1:]:
        goal = down(c, side, tip[:2], z, jaw, q)
        if goal is None or np.max(abs(goal - q)) > 0.55:
            return
        yield move("raise payload", side, goal, 0.0, 0.052, minimum=4)
        q = goal


def match_and_pick_from_conveyor(agent, c):
    tracker = Conveyor()
    agent.mem["conveyor"] = tracker
    height = belt_height(c)
    if height == 0.072 and _conveyor_flush(c):
        height = 0.0
    faces = list(_conveyor_faces(c)) if height == 0.0 else []
    dark = list(_dark_riders(c)) if height == 0 and not faces else []
    agent.current = "watch belt"
    while agent.frames < 650:
        if dark or faces:
            view = agent.camera
            if dark:
                items = dark if agent.frames == 0 else list(_dark_riders(view))
                match = _dark_match(tracker, items, view, agent.frames)
            else:
                items = faces if agent.frames == 0 else list(_conveyor_faces(view))
                # Similar white prints can pass the appearance vote even
                # when one is a shallow dish and the other is a tall cup.
                if faces[0].h in (0.030, 0.092, 0.048):
                    items = [b for b in items if b.h == faces[0].h]
                match = tracker.observe(view, items, agent.frames)
                if not match:
                    match = _conveyor_label_match(tracker, agent.frames)
            if match and (yield from _conveyor_follow(agent, *match)):
                if dark and match[0].h == 0.086:
                    yield from _raise_payload(agent, match[1])
                return
            agent.current = "watch belt"
            yield None
            continue
        match = tracker.sense(agent.camera, height, agent.frames)
        if match and (yield from intercept(agent, *match, height)):
            if height == 0 and max(match[0].color) < 100:
                yield from _raise_payload(agent, match[1])
            return
        if not match:
            ready = tracker.stage(agent, height)
            if ready is not None:
                yield ready
        agent.current = "watch belt"
        yield None
