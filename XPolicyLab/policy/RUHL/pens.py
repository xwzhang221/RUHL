"""Insert writing tools into the measured mouth of a stationary or righted cup."""

from dataclasses import replace
from itertools import product
from math import atan2, pi

import cv2
import numpy as np

from .arm import TIP, WRIST_CAM_IN_EE, R_downward, R_side, chain, pose, rot, solve_ik
from .motion import clear_view, down, interpolate, move, reset
from .regions import components
from .skills import arms, direction
from .vision import proposals, unique

RIM_Z = 0.105
TRANSIT_GAP = 0.055
NEAR_RIM = 0.15
OPENING = 0.54  # 47.5 mm between pads
EMPTY = 0.018  # less than 1.6 mm, even a slim shaft should hold the jaws farther apart


def marker_pixels(h, s, v):
    # Pale cyan and purple, plus green, yellow and pink (including red wrap).
    return (v > 74) & (
        ((h >= 40) & (h < 169) & (s > 32))
        | (((h >= 169) | (h < 4)) & (s > 66) & (v > 175))
        | ((h >= 20) & (h < 40) & (s > 92) & (v > 170))
    )


def pen_end(c, a):
    """Return the unit vector from the desired lower end toward the cap."""
    axis = direction(a.jaw + pi / 2)
    samples = np.linspace(-0.49, 0.49, 60)
    cross = np.linspace(-0.48, 0.48, 19)
    xy = (
        a.xy
        + axis * a.l * samples[:, None, None]
        + direction(a.jaw) * a.w * cross[None, :, None]
    )
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.009)]))
    rgb = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    bright = (s < 79) & (v > 176)
    gold = (h >= 14) & (h < 36) & (s > 54) & (v > 118)
    ink = v < 92
    colored = marker_pixels(h, s, v)

    def end_diff(mask):
        return float(mask[-21:].mean() - mask[:21].mean())

    # Sample the barrel core. Brown table pixels alongside a narrow
    # white pen are not a gold clip, and pale cyan is still a marker.
    core = np.s_[:, 5:14]
    if colored[core].mean() > 0.26:
        profile = np.median(rgb[:, 6:13], axis=1).astype(float)
        change = np.linalg.norm(profile[2:] - profile[:-2], axis=1)
        seam = change[35:49].max() - change[9:23].max()
        # The cap is narrower than the flat barrel tail. Compare the
        # lateral extent of material matching the centerline color.
        body = np.linalg.norm(rgb.astype(float) - profile[:, None], axis=2) < 49
        taper = body[3:13].mean() - body[-13:-3].mean()
        sign = seam + 105 * taper
        # The purple cap is uninterrupted pigment. A white label or a
        # finger across the tail can otherwise dominate the seam peak.
        purple = (h > 121) & (h < 164) & (s > 68) & (v > 87)
        if purple.mean() > 0.08 and abs(end_diff(purple)) > 0.12:
            sign = end_diff(purple)
    elif gold[:, 2:-2].mean() > 0.035 and bright[core].mean() < 0.55:
        # The clip runs along the cap. Ignore matching trim at both ends.
        sign = end_diff(gold[4:-4, 2:-2])
    elif ink[core].mean() > 0.25:
        # A white nose reaches the end. The thin silver ring at the
        # opposite end has a black section beyond it.
        nose = bright[core].mean(1)
        sign = (nose[:14] - nose[:-15:-1]) @ np.linspace(1, 0.2, 14)
        # If only the dark shaft was segmented, the ring can lie just
        # outside its contour. Look for a bright band followed by another
        # 8-14 mm of dark barrel, even when the nose itself is occluded.
        offsets = a.l / 2 + np.arange(-30, 26, 2) * 0.001
        ends = a.xy + np.array([-1, 1])[:, None, None] * offsets[None, :, None] * axis
        uv = c.project(np.dstack([ends, np.full(ends.shape[:2], c.z + 0.009)]))
        value = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).max(2)
        after = np.mean([value[:, k : k + 16] for k in range(9, 13)], 0)
        contrast = value[:, 5:-7] - np.maximum(value[:, :-12], after)
        band = contrast.max(1)
        if max(band) > 95 and abs(band[1] - band[0]) > 44:
            sign = band[1] - band[0]
    else:
        sign = end_diff(bright) - 1.6 * end_diff(ink[core])
    return axis if sign >= 0 else -axis


def _lip_center(hole, sample):
    """Opposite rays meet the same polygon at equal radii about its center."""
    angles = np.arange(64) * pi / 32
    rays = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    radii = np.arange(24, 50) * 0.001
    start = hole
    for _ in range(3):
        scan = sample(hole + rays[:, None, :] * radii[None, :, None])
        peaks = scan.argmax(axis=1)
        good = (peaks > 0) & (peaks < len(radii) - 1) & (scan.max(1) > 151)
        pairs = good[:32] & good[32:]
        if pairs.sum() < 18:
            return start
        d = radii[peaks]
        delta = (d[:32] - d[32:]) / 2
        hole = hole + np.linalg.lstsq(rays[:32][pairs], delta[pairs], rcond=None)[0]
    return hole if np.linalg.norm(hole - start) < 0.012 else start


def rim_center(c, height=0.097, expected=None, enclosed=False):
    """Fit the orange mouth on a given plane (legacy camera probes use 97 mm)."""
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    orange = (h >= 4) & (h < 26) & (s > 122)
    fits = []
    for level in (156, 164, 170, 182, 195):
        lip = cv2.morphologyEx(
            np.uint8(orange & (v > level)), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        for t in cv2.findContours(lip, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            # Interior contours wind in the positive direction in image space.
            area = cv2.contourArea(t, oriented=True)
            if enclosed and area < 0:
                continue
            if abs(area) < 48 or abs(area) < 0.72 * cv2.contourArea(cv2.convexHull(t)):
                continue
            xy, dims, _ = cv2.minAreaRect(c.xy(t[:, 0], height).astype("f"))
            w, length = sorted(dims)
            if not 0.041 < w <= length < 0.10 or length > 1.38 * w:
                continue
            xy = np.array(xy)
            if abs(xy[0]) > 0.45 or not -0.28 < xy[1] < 0.34:
                continue
            offset = 0 if expected is None else np.linalg.norm(xy - expected)
            if offset > 0.075:
                continue
            u, y = np.rint(cv2.minAreaRect(t)[0]).astype(int)
            if not orange[y, u]:
                continue
            cost = abs(w - 0.064) + abs(length - 0.071) + offset * 0.25
            fits.append((cost + 0.03 * (area < 0), xy))
    if fits:
        # The shadow on the inner wall biases a fitted hole toward the
        # camera. Locate the bright top edge in the rectified rim plane.
        value = np.where(orange, v, 0)

        def sample(xy):
            uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + height)]))
            return cv2.remap(value, uv.astype("f"), None, cv2.INTER_LINEAR)

        return _lip_center(min(fits, key=lambda x: x[0])[1], sample)


def barrels(c, valid):
    """Fit on the pickup plane. Keep clipped dark shafts and colored caps together."""
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    bright = (s < 76) & (v > 178)
    gold = (h >= 13) & (h < 39) & (v > 152) & (s > 47)
    colored = marker_pixels(h, s, v)
    # Include specular labels in the barrel silhouette. A purple marker
    # can cast a separate, slimmer dark component a full jaw width away.
    r, g, b = cv2.split(c.rgb.astype(np.int16))
    pigment = ((b > r - 4) & (b > g - 8) & (v > 80)) | (
        (b > r + 4) & (b > g + 18) & (v > 40)
    )
    # Recover a thin shaft connected at one end to a much wider finger.
    dark = np.uint8(v < 55)
    thin = dark - cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    masks = (bright, colored, pigment, gold, v < 83, thin, (v < 93) | gold | bright)
    candidates = []
    for mask in masks:
        for a in components(c, valid & mask, 0.009, 21, 5 if mask is masks[-1] else 3):
            if not (
                0.084 < a.l < 0.226
                and a.w < 0.05
                and a.l > 3.15 * a.w
                and -0.27
                < a.xy[1]
                < (0.32 if mask is pigment or mask is colored else 0.28)
                and abs(a.xy[0]) < 0.47
                and a.solid > 0.46
            ):
                continue
            if a.l > 0.203:
                # A dark shaft with a reflective clip may span both end highlights.
                if a.w > 0.034 or a.l < 6 * a.w:
                    continue
                a.quality += 0.37
            a.quality += min(0.48, 0.05 * a.l / a.w) - 5 * abs(a.l - 0.151)
            if a.color[0] > a.color[2] + 41 and a.color[1] < 105:
                a.quality -= 0.23  # table shadow
            if mask is pigment and a.color[2] > a.color[0] + 7:
                a.quality += 0.56
            elif mask is colored and a.color[0] < 180:
                a.quality += 0.38
            elif mask is thin:
                a.quality -= 0.22
            if a.l < 0.105:
                a.quality -= 0.25
            candidates.append(a)
    return candidates


def fallen_holder(c):
    """Require a rectangular side and a dark mouth at one end.

    An upright cup also projects an elongated silhouette far from the
    optical axis. A closed lip at normal height takes precedence.
    """
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    mask = (s > 203) & (h >= 5) & (h < 25) & (v > 96) & (c.robot_mask_head() == 0)
    for a in components(c, mask, 0.041, 170, 4):
        if not (0.054 < a.w < 0.098 and 0.093 < a.l < 0.155 and a.solid > 0.84):
            continue
        axis = direction(a.jaw + pi / 2)
        # Compare two strips just inside the ends. An open end points
        # towards the camera and has a dark recess inside a bright rim.
        xy = (
            a.xy
            + np.array([-0.38, 0.38])[:, None, None] * axis * a.l
            + np.linspace(-0.28, 0.28, 13)[None, :, None] * direction(a.jaw) * a.w
        )
        uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.041)]))
        ends = np.median(cv2.remap(v, uv.astype("f"), None, cv2.INTER_LINEAR), axis=1)
        if abs(ends[0] - ends[1]) > 32:
            return a.xy, axis if ends[1] < ends[0] else -axis


def _barrel_span(c, a, up):
    """Recover a long pen split at a reflective band or clip."""
    # Compare the core to the table on both sides. A single dark contour
    # sometimes ends at the band, on either side of the true midpoint.
    offsets = np.arange(-80, 81) * 0.002
    xy = (
        a.xy
        + offsets[:, None, None] * up
        + np.arange(-12, 13)[None, :, None] * 0.002 * direction(a.jaw)
    )
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.008)]))
    strip = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    h, s, v = cv2.split(cv2.cvtColor(strip[:, 8:-8], cv2.COLOR_RGB2HSV))
    gold = (h >= 14) & (h < 36) & (s > 54) & (v > 118)
    table = (strip[:, :4].mean(1) + strip[:, -4:].mean(1)) / 2
    contrast = np.linalg.norm(strip[:, 10:15].mean(1) - table, axis=1)
    # Bridge short glints but stop at the first sustained patch of desk.
    gaps = np.flatnonzero(np.convolve(contrast > 30, np.ones(11), "same") < 5)
    lo = gaps[offsets[gaps] < -0.030].max(initial=0) + 1
    hi = gaps[offsets[gaps] > 0.030].min(initial=len(offsets) - 1)
    span = offsets[hi] - offsets[lo]
    if (
        0.181 < span < 0.231
        and np.count_nonzero(gold[lo:hi].mean(1) > 0.25) >= 5
        and np.median(v[60:101]) < 170
    ):
        return a.xy + up * (offsets[lo] + offsets[hi]) / 2, span
    return a.xy, a.l


def pen_scene(c, holder=None, cleanup=False):
    if holder is None:
        holder = rim_center(c, RIM_Z)
    # After insertion the fingers and protruding caps can look like
    # generic elongated objects. Require actual barrel colors on cleanup.
    items = [] if cleanup and holder is not None else proposals(c)
    if holder is None:
        rims = [
            a
            for a in items
            if 0.038 < a.w < 0.102
            and a.l < 0.111
            and a.color[0] > a.color[2] + 76
            and a.color[1] > a.color[2] + 24
            and abs(a.xy[1]) < 0.34
            and abs(a.xy[0]) < 0.427
        ]
        if not rims:
            return
        rim = min(rims, key=lambda a: abs(a.w - 0.064) + abs(a.l - 0.071))
        holder = c.xy(cv2.minAreaRect(rim.contour)[0], RIM_Z)

    candidates = barrels(c, c.robot_mask_head() == 0)
    for a in items:
        if (
            0.10 < a.l < 0.203
            and a.l > 3.2 * a.w
            and a.w < 0.05
            and -0.26 < a.xy[1] < 0.28
            and abs(a.xy[0]) < 0.44
            and a.solid > 0.58
        ):
            a.quality -= 0.43 + 4 * abs(a.l - 0.15)
            candidates.append(a)
    # A standing shaft projects *behind* the holder on the pickup plane.
    # Test short fragments against the projected mouth as well as the base.
    # A full-length marker beside the wall can be closer than either.
    mouth = c.xy(c.project([*holder, c.z + RIM_Z]), 0.009)
    pens = unique(
        [
            a
            for a in candidates
            if abs(a.xy[0]) < 0.425
            and np.linalg.norm(a.xy - holder) > 0.050
            and (a.l > 0.123 or np.linalg.norm(a.xy - mouth) > 0.063)
            and not (a.l < 0.115 and a.w > 0.024 and a.color[0] > a.color[2] + 70)
        ],
        0.065 if cleanup else 0.049,
        4,
    )
    tools = []
    # Insert broad marker tails before the narrow tips that can fit
    # between them. Keep detection order for tools of similar width.
    pens.sort(key=lambda a: a.w < 0.021)
    for a in pens:
        center, dims, theta = cv2.minAreaRect(c.xy(a.contour[:, 0], 0.008).astype("f"))
        center = np.array(center)
        a.w, a.l = sorted(dims)
        a.jaw = np.deg2rad(theta) + (pi / 2 if dims[0] > dims[1] else 0)
        a.xy = center
        up = pen_end(c, a)
        # Stay on the flat mid-barrel, away from the seam. A clipped
        # shaft still extends below the visible part of the contour.
        center, span = _barrel_span(c, a, up)
        shift = min(0.07 * span, 0.011)
        length = np.clip(0.5 * span + shift, 0.079, 0.116)
        tools.append((center + shift * up, atan2(up[1], up[0]), length))
    return holder, tools


def _wrist_lip(c, side, holder, height):
    """Locate the lip in a rectified wrist image at nominal rim height."""
    patch, valid = c.wrist_metric_patch(side, holder, height, 0.073, 1000, True)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    orange = (hue >= 3) & (hue < 27) & (sat > 98)
    edges = cv2.Canny(gray, 25, 62)
    edges[cv2.erode(valid, np.ones((5, 5), np.uint8)) == 0] = 0
    choices = []
    contours = list(cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    for level in (135, 165, 190):
        lip = cv2.morphologyEx(
            np.uint8(orange & (val > level)), cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8)
        )
        contours.extend(
            cv2.findContours(lip, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        )
    for t in contours:
        center, radius = cv2.minEnclosingCircle(t)
        diff = (np.array(center) - len(gray) // 2) * [0.001, -0.001]
        if (
            23 < radius < 47
            and orange[round(center[1]), round(center[0])]
            and cv2.contourArea(t) > 0.62 * pi * radius**2
            and np.linalg.norm(diff) < 0.023
        ):
            choices.append(
                (abs(radius - 34) + 250 * np.linalg.norm(diff), holder + diff)
            )
    if not choices:
        return
    xy = min(choices, key=lambda p: p[0])[1]
    value = np.where(orange & (valid > 0), val, 0)

    def sample(points):
        uv = (points - holder) * [1000, -1000] + len(gray) // 2
        return cv2.remap(value, uv.astype("f"), None, cv2.INTER_LINEAR)

    return _lip_center(xy, sample)


def measured_rim(c, side, holder, height=RIM_Z):
    """Intersect a wrist lip observation with the head-camera mouth ray."""
    xy = _wrist_lip(c, side, holder, height)
    if xy is None:
        return holder, height
    return _triangulate_lip(c, side, xy, height, c, holder)


def _triangulate_lip(c, side, xy, height, other, estimate):
    wrist = c.wrists[side]
    point = other.triangulate(
        other.project([*estimate, c.z + height]),
        wrist,
        wrist.project([*xy, c.z + height]),
    )
    if (
        point is not None
        and abs(point[2] - c.z - height) < 0.024
        and np.linalg.norm(point[:2] - xy) < 0.013
    ):
        # Keep the high-resolution wrist bearing even if the head ray
        # passes several millimetres to one side of the mouth.
        z = point[2] - c.z
        return wrist.xy(wrist.project([*xy, c.z + height]), z), z
    return xy, height


def _inspect_opening(agent, side, holder, view, near):
    """Use parallax between two wrist views before the first insertion."""
    c = agent.camera
    xy = _wrist_lip(c, side, holder, RIM_Z)
    if xy is None:
        return holder, RIM_Z
    wrist = c.wrists[side]
    lateral = 0.045 * near[::-1] * [1, -1] / np.linalg.norm(near)
    if lateral @ (wrist.org[:2] - holder) > 0:
        lateral = -lateral
    scan = down(c, side, view + lateral, 0.212, 0, agent.joints(side))
    if scan is not None:
        yield move("rim parallax", side, scan, 1, stay=2, minimum=5)
        yield None
        second = agent.camera
        other = second.wrists[side]
        if np.linalg.norm(wrist.org - other.org) > 0.04:
            pair = _wrist_lip(second, side, holder, RIM_Z)
            if pair is not None:
                return _triangulate_lip(c, side, xy, RIM_Z, other, pair)
    return _triangulate_lip(c, side, xy, RIM_Z, c, holder)


def holder_center(c, side, holder):
    return measured_rim(c, side, holder)[0]


def _transit(agent, step, hole, rim):
    """Lift a low joint-space arc before it crosses the holder's vicinity."""
    floor = agent.camera.z + rim + TRANSIT_GAP

    def clear(base, a, b):
        # Sample more finely than the commanded joint increments.
        count = max(2, int(np.ceil(np.max(abs(a - b)) / 0.035)))
        for q in np.linspace(a, b, count + 1):
            pos, frame = chain(q, base)[-1]
            tcp = pos + TIP * frame[:, 0]
            if tcp[2] < floor and np.linalg.norm(tcp[:2] - hole) < NEAR_RIM:
                return False
        return True

    for side, (target, opening) in step.goals.items():
        base = agent.camera.robot[side]
        start = agent.joints(side)
        if np.allclose(start, target) or clear(base, start, target):
            continue
        for f in (0.5, 0.3, 0.7, 0.15, 0.85):
            mid = start + f * (target - start)
            pos, frame = chain(mid, base)[-1]
            point = pos + TIP * frame[:, 0]
            point[2] = max(point[2], floor + 0.075)
            above = solve_ik(base, point, frame, mid, iterations=0)
            if (
                above is not None
                and clear(base, start, above)
                and clear(base, above, target)
            ):
                yield move("cross above rim", side, above, opening, step.speed)
                break
        else:
            return False
    yield step
    return True


def fill(agent, retry=True):
    c = agent.camera
    fallen = fallen_holder(c) if rim_center(c, RIM_Z, enclosed=True) is None else None
    scene = pen_scene(c, fallen[0] if fallen else None)
    if not scene or not scene[1]:
        return
    holder, tools = scene
    sign = 1 if np.mean([a[0][0] for a in tools]) < holder[0] else -1
    side, worker = ("right", "left") if sign > 0 else ("left", "right")
    base = c.robot[side]
    rim_z = RIM_Z
    if not fallen:
        # A reachable opening never needs a side grip. Free both hands
        # for a pen relay when the rack is across the table.
        for reader in arms(c, holder, holder):
            near = c.robot[reader][0][:2] - holder
            # A camera tilted back towards the pads sees a point closer
            # to the base. Backing off too far clips the near side of the lip.
            frame = pose(c.state, reader)[1]
            tilt = frame[:, 2] @ c.wrists[reader].R[:, 2]
            preferred = np.clip(0.08 + TIP * tilt, 0.008, 0.08)
            for offset in (preferred, 0.08, 0.115, 0.15):
                view = holder + offset * near / np.linalg.norm(near)
                scan = down(c, reader, view, 0.212, 0, agent.joints(reader))
                if scan is not None:
                    break
            if scan is not None:
                look = move("inspect rim", reader, scan, 1, stay=2)
                if not (yield from _transit(agent, look, holder, rim_z)):
                    continue
                yield None
                holder, rim_z = yield from _inspect_opening(
                    agent, reader, holder, view, near
                )
                # A home finger can sit right against a near-side cup.
                # Park outside the workspace until a relay actually needs it.
                park = replace(
                    clear_view(agent), label="park after inspection", speed=0.13
                )
                if not (yield from _transit(agent, park, holder, rim_z)):
                    return
                break
        yield from insert_pens(agent, worker, tools, holder, rim_z, free=True)
        if agent.last:
            # A last transfer can finish after the rescan deadline.
            yield from _transit(agent, reset(agent), holder, rim_z)
        return
    # Approach from the outside. Keep the worker's access to the mouth clear.
    stations = [
        np.array([sign * x, y])
        for x, y in ((0.11, -0.025), (0.11, 0.041), (0.071, -0.087), (0.05, -0.14))
    ]

    # A cup pose reachable by the bracing arm can still prevent the
    # worker turning a distant pen upright. Compare the two central
    # stations before committing to a side grip.
    def coverage(dest):
        return sum(
            pen_path(
                c, worker, agent.joints(worker), tool, dest, 0.010, 0.103, braced=True
            )
            is not None
            for tool in tools
        )

    near = coverage(stations[0])
    if near < len(tools) and coverage(stations[1]) > near:
        stations[0], stations[1] = stations[1], stations[0]
    biases = (0.74, 0.48, 0.94, 0.28) if retry else (0.28, 0.94, 0.48, 0.74)
    biases += (1.32, 0.85, 1.17, -0.28)
    grasp_z = rim_z * 0.536
    # Preserve the measured barrel axis in gripper coordinates. The
    # same correction used for a pen maps the open end to world +Z.
    axis = fallen[1]
    yaw = atan2(axis[1], axis[0])
    low = down(c, side, holder, 0.041, yaw + pi / 2, agent.joints(side), 2 * pi)
    if low is None:
        return
    local = chain(low, base)[-1][1].T @ np.r_[axis, 0.0]
    pitch = atan2(-local[0], local[2])
    high = down(c, side, holder, 0.154, yaw + pi / 2, low, 2 * pi)
    if high is None:
        return
    for dest, bias in product(stations, biases):
        rotation = R_side(pi / 2 + sign * bias, pitch)
        back = rotation[:2, 0]
        landing = [
            (dest, 0.134),
            (dest, grasp_z + 0.018),
            (dest, grasp_z + 0.004),
            (dest, grasp_z),
            *((dest - d * back, grasp_z) for d in (0.023, 0.05, 0.08, 0.092)),
            (dest - 0.092 * back, 0.161),
        ]
        path = []
        for p, z in landing:
            q = solve_ik(
                base,
                [*p, c.z + z],
                rotation,
                length=TIP,
                iterations=0,
            )
            if q is None:
                break
            path.append(q)
        else:
            if abs(path[0][5] - high[5]) > pi:
                continue
            carry, steady, brace, land, *retreat = path
            break
    else:
        return
    yield move("enclose holder", side, high, 1)
    yield move("enclose holder", side, low, 1, 0.034, 1, 4)
    yield move("hold cup", side, low, 0.15, stay=6)
    yield None
    if agent.aperture(side) < 0.29:
        yield move("miss", side, low, 1, stay=3)
        yield move("clear cup", side, high, 1, 0.046, minimum=3)
        if retry and agent.frames < 260:
            # The cup can slide during the side approach. Re-localize before
            # trying a different approach bearing.
            yield clear_view(agent)
            yield None
            yield from fill(agent, False)
        elif agent.frames < 700:
            # A missed side grasp can still leave an upright cup within
            # reach. Move the empty hand out of the way and check again.
            yield clear_view(agent)
            yield None
            fresh = pen_scene(agent.camera)
            if fresh and rim_center(agent.camera) is not None:
                yield from insert_pens(agent, worker, fresh[1], fresh[0])
        return
    yield move("lift cup", side, high, 0.15, 0.043, 2)
    yield move("stand holder", side, carry, 0.15, 0.049, 3)
    yield move("steady cup", side, steady, 0.15, 0.059, 3)
    # Keep the righted cup steady until the last shaft clears the lip.
    yield move("brace holder", side, brace, 0.15, 0.038, 3)
    yield None
    # The side grip can slide relative to the cup. The new mouth, not the
    # requested wrist pose, defines the insertion axis.
    rim_z += 0.004
    center = rim_center(agent.camera, rim_z, dest)
    if center is None:
        # Never chase a remote orange patch with a loaded pen. Recover
        # a slipped holder with the free arms before the first insertion.
        observed = rim_center(agent.camera, enclosed=True)
        if (
            observed is not None
            and np.linalg.norm(observed - dest) > 0.075
            and not np.array_equal(c.rgb, agent.camera.rgb)
            and agent.aperture(side) < 0.29
        ):
            yield move("miss", side, brace, 1, stay=3)
            for q in retreat:
                yield move("clear cup", side, q, 1, 0.046, minimum=3)
            if retry and agent.frames < 300:
                yield clear_view(agent)
                yield None
                yield from fill(agent, False)
            return
        center = dest
    # The bracing wrist is beside the cup. Inspect the mouth from above
    # with the free hand after moving it, before any caps obscure the lip.
    near = c.robot[worker][0][:2] - center
    view = center + 0.08 * near / np.linalg.norm(near)
    inspect = down(c, worker, view, rim_z + 0.108, 0, agent.joints(worker))
    if inspect is not None:
        yield move("check opening", worker, inspect, 1, 0.119, 1)
        yield None
        center, rim_z = measured_rim(agent.camera, worker, center, rim_z)
    yield from insert_pens(agent, worker, tools, center, rim_z)
    yield move("set down", side, land, 0.15, 0.025, stay=8, minimum=6)
    yield move("release", side, land, 1, stay=5, minimum=10)
    for q in retreat[:-1]:
        yield move("back away", side, q, 1, 0.04, minimum=4)
    yield move("clear holder", side, retreat[-1], 1, 0.052)


def _pickup_clear(base, pickup, src, hole, lip):
    """Sweep both open pads, palm and camera past the outside of the cup."""
    side = next(iter(pickup[0].goals))
    q, opening = pickup[0].goals[side]
    hold = {side + "_arm_joint_state": q, side + "_ee_joint_state": np.array([opening])}
    # Enclose both fingers at maximum separation even on the loaded lift.
    gap = 0.044 * opening
    boxes = np.array(
        [
            ([0.042, 0, 0], [0.049, 0.054, 0.034]),
            (WRIST_CAM_IN_EE, [0.018, 0.048, 0.016]),
            ([0.106, 0, 0], [0.019, gap + 0.018, 0.012]),
            ([0.137, 0, 0], [0.015, gap + 0.010, 0.012]),
        ]
    )
    for step in pickup[1:]:
        for _ in interpolate(hold, step):
            p, r = chain(hold[side + "_arm_joint_state"], base)[-1]
            tcp = p + TIP * r[:, 0]
            if (
                tcp[2] < lip + TRANSIT_GAP
                and np.linalg.norm(tcp[:2] - hole) < NEAR_RIM
                and np.linalg.norm(tcp[:2] - src) > 0.003
            ):
                return False
            delta = p + boxes[:, 0] @ r.T - [*hole, lip]
            extent = boxes[:, 1] @ abs(r.T)
            xy = np.maximum(0, abs(delta[:, :2]) - extent[:, :2])
            # A rotated palm can overlap the world-aligned bounding box
            # while a whole pad face still separates it from the cylinder.
            near = (delta[:, 2] <= extent[:, 2]) & (np.linalg.norm(xy, axis=1) < 0.045)
            if np.any(near):
                local = (delta[near] + [0, 0, 0.055]) @ r
                support = 0.045 * np.linalg.norm(r[:2], axis=0) + 0.055 * abs(r[2])
                if np.any(np.all(abs(local) <= boxes[near, 1] + support, axis=1)):
                    return False
    return True


def _pickup(c, side, prev, tool, grip, flip, hole, rim, relay=False):
    """Keep the barrel between the pads and visible from the hover pose."""
    src, yaw, _ = tool
    base = c.robot[side]
    jaw = yaw + pi / 2 + flip
    distance = np.linalg.norm(src - hole)
    if distance < 0.10 and (src - hole) @ direction(yaw) > 0.040:
        # Grip near the free end. Lean back along the pen so both pads
        # stay level and the wide palm recedes from the wall.
        low = solve_ik(
            base, [*src, c.z + grip], R_downward(jaw, 0.60, yaw + pi), iterations=0
        )
        if low is not None and abs(low[5] - prev[5]) > pi:
            return
    else:
        low = down(c, side, src, grip, jaw, prev, 2 * pi)
        # Back the palm away from the rim when grasping parallel to a wall.
        if (
            low is not None
            and 0.098 < distance < 0.120
            and abs((hole - src) @ direction(jaw)) > 0.90 * distance
        ):
            dx, dy = hole - src
            lean = R_downward(jaw, 0.18, atan2(dy, dx))
            tilted = solve_ik(base, [*src, c.z + grip], lean, low, iterations=0)
            if tilted is not None:
                low = tilted
    if low is None:
        return
    frame = chain(low, base)[-1][1]

    def at(xy, z):
        return solve_ik(base, [*xy, c.z + z], frame, low, iterations=0)

    # Extending straight up forces a steep wrist tilt at long reach and
    # the barrel leaves the camera. Back up along the optical axis instead.
    high = None
    near = base[0][:2] - src
    transit = rim + TRANSIT_GAP + 0.030
    vertical = distance < NEAR_RIM
    via = []
    if vertical:
        # At close range keep the pinch point over the shaft. At higher
        # waypoints the wrist may need more tilt to stay in reach.
        for z in (transit, 0.138, 0.092, 0.061):
            q = at(src, z)
            if q is None:
                q = down(c, side, src, z, jaw, low, 2 * pi)
            if q is None:
                return
            via.append(q)
    views = [(transit, offset) for offset in (0, 0.042, 0.072, 0.11)]
    if distance > 0.30:
        views = [(0.135, 0), (0.12, 0.042), (0.112, 0.072)] + views
    for z, offset in views:
        view = (
            src
            + (z - grip) * frame[:2, 0] / frame[2, 0]
            + offset * near / np.linalg.norm(near)
        )
        high = at(view, z)
        if high is not None:
            break
    if vertical and (high is None or np.allclose(high, via[0])):
        high = via.pop(0)
    if high is None:
        return
    pre = at(src, 0.039)
    if pre is None:
        return
    # A tilted open finger extends below the grasp center. Finish the
    # last few mm of descent together with closure instead of dragging it.
    opening = min(1.0, OPENING / np.linalg.norm(frame[:2, 1]))
    floor = 0.007 * abs(frame[2, 0]) + 0.044 * opening * abs(frame[2, 1])
    touch = at(src, max(grip, floor))
    if touch is None:
        return
    pickup = [
        move("relay hover" if relay else "tube hover", side, high, opening, 0.15),
        *(move("lower beside cup", side, q, opening, 0.088, minimum=3) for q in via),
        move("approach barrel", side, pre, opening, 0.088, minimum=4),
        move(
            "relay touch" if relay else "grip tube", side, touch, opening, 0.045, 1, 4
        ),
        move("relay grip" if relay else "pinch", side, low, 0, stay=5),
        move("raise barrel", side, pre, 0, 0.042, minimum=3),
        *(
            move("raise beside cup", side, q, 0, 0.079, minimum=3)
            for q in reversed(via)
        ),
        # Both loaded lift and turn end at observation barriers. The
        # barrier already holds the pose to the next eight-step chunk.
        move("relay lift" if relay else "lift tube", side, high, 0, 0.079, minimum=8),
    ]
    if _pickup_clear(base, pickup, src, hole, c.z + rim):
        return pickup


def _release_height(frame, length, *, braced=True):
    """Minimum pad height above the lip for this loaded wrist orientation."""
    # Use the palm and camera envelopes from Camera.robot_mask_head.
    # A nose-up wrist can put its housing below the fingers. Require
    # either lateral separation from the holder or clearance above it.
    # Enter 12–24 mm depending on how much barrel hangs below the pads.
    height = min(max(0.061, length - 0.024), length - 0.012)
    normal = frame[:, 2] * np.sign(frame[2, 2])
    lip = 0.044 * np.linalg.norm(normal[:2])
    for center, half in (
        ([0.042, 0, 0], [0.049, 0.054, 0.034]),
        (WRIST_CAM_IN_EE, [0.018, 0.048, 0.016]),
        ([0.106, 0, 0], [0.019, 0.042, 0.012]),
    ):
        offset = frame @ center - TIP * frame[:, 0]
        extent = abs(frame) @ half
        nearest = np.maximum(0, abs(offset[:2]) - extent[:2])
        if np.linalg.norm(nearest) < 0.044:
            # Allow for tilt error and protruding caps. Do not rely on a
            # low palm corner passing just outside the measured lip.
            vertical = extent[2] - offset[2]
            if braced:
                # With the other hand stabilizing the cup, use the actual
                # separating plane for grasps that cannot be relayed.
                vertical = min(vertical, (lip + half[2] - normal @ offset) / normal[2])
            height = max(height, vertical + 0.004)
    if TRANSIT_GAP <= height <= length - 0.012:
        return height


def pen_path(c, side, prev, tool, hole, grip, rim=RIM_Z, *, braced=False):
    """Plan with the lower end of the pen as the insertion reference."""
    _, yaw, length = tool
    base = c.robot[side]
    radial = hole - base[0][:2]
    az = atan2(radial[1], radial[0])
    stage = hole - 0.095 * direction(az)
    entry = rim + length + 0.085
    for flip in (0, pi):
        pickup = _pickup(c, side, prev, tool, grip, flip, hole, rim)
        if not pickup:
            continue
        high = pickup[-1].goals[side][0]
        p, frame = chain(high, base)[-1]
        pinch = next(s for s in pickup if s.label == "pinch")
        grasp = chain(pinch.goals[side][0], base)[-1][1]
        local = grasp.T @ np.r_[direction(yaw), 0.0]
        travel = np.linalg.norm(p + TIP * frame[:, 0] - [*stage, c.z + entry])
        carry_steps = max(8, int(np.ceil(travel / 0.018)))
        sign = 1 if flip == 0 else -1
        correction = rot(1, atan2(-sign * local[0], sign * local[2]))
        for bias in (0, 0.25, -0.25, 0.48, -0.48, 0.66, -0.66):
            upright = R_side(az + bias, 0, flip) @ correction
            # Keep the fingers above earlier caps. If the housing would
            # foul the rim before the tip enters, try another approach.
            clearance = _release_height(upright, length, braced=braced)
            if clearance is None:
                continue
            q = high
            drop = []
            # Keep the shaft vertical even for tilted table grasps. Reverse
            # the same short IK spans on exit to avoid a lateral wrist arc.
            for label, z, speed, stay, minimum in (
                ("turn clear of rim", entry, 0.097, 0, carry_steps),
                ("vertical", entry, 0.081, 2, 9),
                # The elbow is nearest full extension at entry.
                ("align hole", entry - 0.008, 0.061, 0, 2),
                ("align hole", entry - 0.022, 0.061, 0, 2),
                ("guide", entry - 0.042, 0.048, 0, 2),
                ("guide", entry - 0.063, 0.048, 0, 3),
                ("enter", rim + length, 0.041, 0, 4),
                ("insert", rim + clearance, 0.034, 2, 5),
            ):
                xy = hole if drop else stage
                joint = solve_ik(base, [*xy, c.z + z], upright, iterations=0)
                if joint is None or abs(joint[5] - q[5]) > pi:
                    break
                drop.append(move(label, side, joint, 0, speed, stay, minimum))
                q = joint
            else:
                retreat = reversed(drop[1:-1])
                drop.append(move("open", side, q, OPENING, stay=4, minimum=6))
                for step in retreat:
                    label = "up" if step.label == "vertical" else "withdraw"
                    minimum = 3 if step.label == "enter" else 2
                    joint = step.goals[side][0]
                    drop.append(
                        move(label, side, joint, OPENING, 0.065, minimum=minimum)
                    )
                return pickup, drop


def barrel_center(c, side, tool):
    """Use paired wrist edges to correct lateral error without chasing the clip."""
    src, yaw, length = tool
    rgb, valid = c.wrist_metric_patch(side, src, 0.009, 0.055, 1000, True)
    axis = direction(yaw)
    jaw = direction(yaw + pi / 2)
    xy = (
        np.arange(-38, 39)[:, None, None] * axis
        + np.arange(-28, 29)[None, :, None] * jaw
    )
    uv = (np.array(rgb.shape[:2][::-1]) // 2 + xy * [1, -1]).astype("f")
    strip = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
    visible = cv2.remap(valid, uv, None, cv2.INTER_NEAREST) > 0
    # A few degrees of yaw error here displace the tip several millimetres
    # at the lip. Fit the centerline across the visible length of the barrel.
    samples = []
    gradient = np.linalg.norm(strip[:, 2:].astype(float) - strip[:, :-2], axis=2)
    for i in np.flatnonzero(visible.all(axis=1)):
        edge = gradient[i]
        # Both edges of a displaced slim pen can be on the same side of
        # the nominal axis. Look inward past the desk from each side, so
        # the gold clip or white lettering cannot win over the silhouette.
        peaks = (
            np.flatnonzero(
                (edge[1:-1] >= np.maximum(edge[:-2], edge[2:]))
                & (edge[1:-1] > max(32, 0.20 * edge.max()))
            )
            + 1
        )
        if len(peaks) < 2:
            continue
        ends = peaks[[0, -1], None] + [-1, 0, 1]
        left, right = (edge[ends] * ends).sum(1) / edge[ends].sum(1)
        offset = (left + right) / 2 - (len(edge) - 1) / 2
        if abs(offset) <= 14 and 6 <= right - left <= 35:
            samples.append((i - 38, offset))
    if len(samples) < 25:
        return tool
    x, y = np.array(samples).T
    # Reject isolated clip/shadow edges before the least-squares refit.
    i, j = np.where(x[None, :] - x[:, None] >= 20)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    delta = np.median(y - slope * x)
    inliers = abs(y - slope * x - delta) < 1.5
    if inliers.sum() < 23 or np.ptp(x[inliers]) < 30:
        return tool
    slope, delta = np.polyfit(x[inliers], y[inliers], 1)
    if (
        abs(slope) > 0.28
        or abs(delta) > 13
        or np.median(abs(y - slope * x - delta)) > 2
    ):
        return tool
    if abs(delta) < 0.6 and abs(slope) < 0.009:
        return tool
    return src + jaw * (delta / 1000), yaw + atan2(slope, 1), length


def _check_cap(c, side, tool):
    """The printed marker barrel has fine strokes, the tapered cap is smooth."""
    src, yaw, length = tool
    if not 0.073 < length < 0.098:
        return tool
    axis = direction(yaw)
    # Sample the printed face, above the center plane used for edge fitting.
    w = c.wrists[side]
    xy = (
        src
        + np.arange(-70, 51)[None, :, None] * 0.001 * axis
        + np.arange(-6, 7)[:, None, None] * 0.001 * direction(yaw + pi / 2)
    )
    uv = w.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.017)]))
    strip = cv2.remap(w.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    h, s, v = cv2.split(cv2.cvtColor(strip, cv2.COLOR_RGB2HSV))
    pigment = (h > 76) & (h < 163) & (s > 17) & (v > 74)
    if pigment[:, :20].mean() < 0.72 or pigment[:, 70:100].mean() < 0.40:
        return tool
    texture = np.abs(np.diff(strip.astype(float), axis=1)).mean(axis=(0, 2))
    if texture[:20].mean() < 4 and np.median(texture[70:98]) > 10:
        # Reverse about the barrel midpoint. Retain the same distance
        # from the flat tail so that the pads stay clear of the clip.
        return src - 0.021 * axis, atan2(-axis[1], -axis[0]), length
    return tool


def _relay_path(c, side, prev, tool, p, grip, hole, rim):
    """Carry the shaft parallel to the table through the handoff."""
    _, yaw, _ = tool
    base = c.robot[side]
    for flip in (0, pi):
        pick = _pickup(c, side, prev, tool, grip, flip, hole, rim, relay=True)
        if not pick:
            continue
        high = pick[-1].goals[side][0]
        pos, frame = chain(high, base)[-1]
        pinch = next(s for s in pick if s.label == "relay grip")
        rotation = chain(pinch.goals[side][0], base)[-1][1]
        z = c.z + (
            0.116 if np.linalg.norm(hole - p) > 0.30 else rim + TRANSIT_GAP + 0.030
        )
        travel = np.linalg.norm(pos + TIP * frame[:, 0] - [*p, z])
        carry_steps = max(10, int(np.ceil(travel / 0.022)))
        # Level the jaw by rolling about the *world* barrel axis. Keeping
        # the original transverse tilt would drive a pad into the desk.
        cross = np.r_[direction(yaw + pi / 2), 0]
        angle = atan2(-rotation[2, 1], cross @ rotation[:, 1]) + flip
        align = rot(2, yaw)
        level = align @ rot(0, angle) @ align.T @ rotation
        for frame in (level, rotation):
            carry = solve_ik(base, [*p, z], frame, iterations=0)
            if carry is None or abs(carry[5] - high[5]) > pi:
                continue
            lower = solve_ik(base, [*p, c.z + 0.011], frame, carry, iterations=0)
            if lower is not None:
                return pick, [
                    move("relay carry", side, carry, 0, 0.1, minimum=carry_steps),
                    move("relay lower", side, lower, 0, 0.073, 1, 8),
                    move("relay release", side, lower, OPENING, stay=2),
                    move("relay clear", side, carry, OPENING, 0.11),
                ]


def _wall_shift(c, initial, center):
    """Track the orange wall below the opening even when caps hide the lip."""
    uv = c.project([*center, c.z + 0.018])
    x, y = np.rint(uv).astype(int)
    if x < 55 or y < 55 or x + 55 > c.rgb.shape[1] or y + 55 > c.rgb.shape[0]:
        return np.zeros(2)

    def patch(rgb):
        crop = rgb[y-35:y+45, x-50:x+50]
        h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
        mask = (h >= 4) & (h < 26) & (s > 174) & (v > 86)
        return cv2.GaussianBlur(mask.astype("f"), (5, 5), 1.1)

    ref = patch(initial)[18:-18, 18:-18]
    if not 330 < ref.sum() < 1850:
        return np.zeros(2)
    scores = cv2.matchTemplate(patch(c.rgb), ref, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    delta = c.xy(uv + [u-18, v-18], 0.018) - center
    if best > 0.76 and best > scores[18,18] + 0.055 and np.linalg.norm(delta) < 0.035:
        return delta
    return np.zeros(2)


def _free_slot(c, center, rim, diameter):
    """Look down candidate entry lines for caps rising above the orange lip."""
    angles = np.arange(24) * pi / 12
    rays = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    radius = np.clip(0.024 - diameter / 2, 0, 0.014)
    offsets = np.vstack([np.zeros(2), 0.6 * radius * rays, radius * rays])
    disk = np.vstack([np.zeros(2), 0.30 * diameter * rays, 0.55 * diameter * rays])
    samples = center + offsets[:, None] + disk
    cost = np.linalg.norm(offsets, axis=1) * 9
    for height in (0.003, 0.014, 0.025):
        points = np.dstack([samples, np.full(samples.shape[:2], c.z + rim + height)])
        uv = c.project(points).astype("f")
        rgb = cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR)
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        cap = (v < 55) | ((v > 80) & ((h > 40) | (s < 88)))
        cost += cap.mean(1) / 3
    return offsets[cost.argmin()]


def _shift_drop(c, side, drop, shift):
    """Move the whole approach and exit together, preserving the held axis."""
    if not np.any(shift):
        return drop
    base = c.robot[side]
    adjusted = []
    for step in drop:
        q, gap = step.goals[side]
        pos, frame = chain(q, base)[-1]
        target = pos + TIP * frame[:, 0] + np.r_[shift, 0]
        moved = solve_ik(base, target, frame, q, iterations=0)
        if moved is None or max(abs(moved - q)) > 0.30:
            return drop
        adjusted.append(replace(step, goals={side: (moved, gap)}))
    return adjusted


def _grasp(agent, side, tool, path, plan, grip, center, rim, reference=None):
    """Observe before closure, and immediately re-center an empty pinch."""
    for attempt in range(2):
        pickup, drop = path
        if not (yield from _transit(agent, pickup[0], center, rim)):
            return
        yield None
        refined = _check_cap(agent.camera, side, barrel_center(agent.camera, side, tool))
        if refined is not tool:
            corrected = plan(refined, grip)
            if corrected and (yield from _transit(agent, corrected[0][0], center, rim)):
                tool = refined
                pickup, drop = corrected
        yield from pickup[1:]
        yield None
        if agent.aperture(side) > EMPTY:
            if reference is not None:
                shift = _wall_shift(agent.camera, reference, center)
                slot = _free_slot(
                    agent.camera, center + shift, rim, 0.088 * agent.aperture(side)
                )
                drop = _shift_drop(agent.camera, side, drop, shift + slot)
            if (yield from _transit(agent, drop[0], center, rim)):
                return tool, drop[1:]
            # No high route out. Put the barrel back along the checked
            # pickup path instead of swinging low across the holder.
            pinch = next(
                i for i, s in enumerate(pickup) if s.label in ("pinch", "relay grip")
            )
            yield from reversed(pickup[pinch:-1])
            yield from reversed(pickup[:pinch])
            return
        yield move("miss", side, agent.joints(side), OPENING, stay=1)
        if attempt or grip <= 0.008 or agent.frames > 900:
            return
        src, yaw, length = tool
        tool = (src - 0.008 * direction(yaw), yaw, length - 0.008)
        grip = 0.008
        path = plan(tool, grip)
        if not path:
            return


def pen_relay(agent, tool, center, tools, rim):
    """Lay a pen flat in shared reach, retaining its directed axis."""
    c = agent.camera
    src, yaw, length = tool
    giver = arms(c, src, src)[0]
    receiver = arms(c, center, center)[0]
    if giver == receiver:
        return
    for y in (-0.185, -0.125, -0.235):
        p = np.array([0.0, y])
        if np.linalg.norm(p - center) < NEAR_RIM or any(
            np.linalg.norm(p - t[0]) < 0.115 for t in tools
        ):
            continue
        staged = (p, yaw, length)
        if (
            pen_path(c, receiver, agent.joints(receiver), staged, center, 0.010, rim)
            is None
        ):
            continue

        def plan(t, grip, dst=p):
            return _relay_path(c, giver, agent.joints(giver), t, dst, grip, center, rim)

        path = plan(tool, 0.010)
        if not path:
            continue
        result = yield from _grasp(agent, giver, tool, path, plan, 0.010, center, rim)
        if result:
            (_, yaw, length), carry = result
            yield from carry
        home = replace(reset(agent, [giver]), speed=0.157)
        if not (yield from _transit(agent, home, center, rim)):
            return
        if result:
            return p, yaw, length
        return


def insert_pens(agent, worker, tools, center, rim_z=RIM_Z, free=False):
    previous = agent.camera.rgb.copy()
    pending = list(tools)
    placed = 0
    deadline = 960 if free else 810
    attempt = 0
    while pending and agent.frames < deadline:
        started = agent.frames
        missed = []
        for tool in pending:
            if agent.frames >= deadline:
                return
            # Favor a level pickup. Reaching the mouth with a horizontal
            # wrist is easier than reaching a distant shaft on the table.
            choices = arms(agent.camera, tool[0], tool[0]) if free else [worker]
            grip = 0.008 if attempt % 2 else 0.010
            slides = (0.008, -0.005) if attempt % 2 else (0.0, 0.006)
            if np.linalg.norm(tool[0] - center) < 0.105:
                slides += (-0.045, -0.055)
            if attempt > 1 and free:
                # On a persistent miss change the approach, not just depth.
                choices = choices[::-1]
                slides = (-0.012, 0.016, *slides)
            path = None
            for side in choices:
                for slide in slides:
                    adjusted = (
                        tool[0] - slide * direction(tool[1]),
                        tool[1],
                        tool[2] - slide,
                    )
                    path = pen_path(
                        agent.camera,
                        side,
                        agent.joints(side),
                        adjusted,
                        center,
                        grip,
                        rim_z,
                        braced=not free,
                    )
                    if path:
                        break
                if path:
                    break
            if (
                path and free and not attempt
                and side != choices[0] and agent.frames < 805
            ):
                # At full extension the two open fingertips can differ
                # in height by more than a marker's thickness. Stage the
                # pen for a level second grip instead of rolling it away.
                pinch = next(s for s in path[0] if s.label == "pinch")
                rotation = chain(pinch.goals[side][0], agent.camera.robot[side])[-1][1]
                if abs(rotation[2, 1]) > 0.38:
                    path = None
            if not path and free and agent.frames < 805:
                adjusted = yield from pen_relay(agent, tool, center, pending, rim_z)
                if adjusted is not None:
                    tool = adjusted
                    side = arms(agent.camera, center, center)[0]
                    path = pen_path(
                        agent.camera,
                        side,
                        agent.joints(side),
                        adjusted,
                        center,
                        grip,
                        rim_z,
                    )
            if not path:
                missed.append(tool)
                continue
            if free:
                for step in agent.switch(side):
                    if not (yield from _transit(agent, step, center, rim_z)):
                        # A home finger beside a near-side cup would abort
                        # the entire queue. Park only the outgoing arm wide.
                        park = clear_view(agent)
                        park.goals = {s: park.goals[s] for s in step.goals}
                        if not (yield from _transit(agent, park, center, rim_z)):
                            return

            def plan(t, height, arm=side, hole=center):
                return pen_path(
                    agent.camera,
                    arm,
                    agent.joints(arm),
                    t,
                    hole,
                    height,
                    rim_z,
                    braced=not free,
                )

            result = yield from _grasp(
                agent, side, adjusted, path, plan, grip, center, rim_z,
                previous if free and placed else None,
            )
            if not result:
                missed.append(tool)
                continue
            (_, _, length), drop = result
            yield None
            if agent.aperture(side) > EMPTY:
                if placed >= 2 and length < 0.100 and agent.aperture(side) < 0.195:
                    # Keep the pads as a loose guide for a slim tip entering
                    # between upright markers, rather than driving the cup.
                    aperture = agent.aperture(side)
                    for step in drop:
                        if step.label in ("enter", "insert"):
                            gap = aperture + (0.025 if step.label == "enter" else 0.073)
                            q, _ = step.goals[side]
                            step = replace(step, goals={side: (q, gap)})
                        yield step
                else:
                    yield from drop
                placed += 1
                continue
            yield move("miss", side, agent.joints(side), 1)
            missed.append(tool)
        if agent.frames >= deadline or (attempt and not free):
            return
        if attempt >= 3 and agent.frames == started:
            # All grip depths, offsets and arms failed preflight.
            return
        # A successful pinch can still drop a tool during insertion. Check
        # the cleared table even when the aperture checks all passed.
        if free:
            label = "rescan" if attempt else "clear view"
            park = replace(clear_view(agent), label=label, speed=0.13)
            if not (yield from _transit(agent, park, center, rim_z)):
                return
            agent.last = None
        yield None
        attempt += 1
        c = agent.camera
        if np.array_equal(previous, c.rgb):
            # No new evidence of a dropped pen. Empty pinches still need
            # recovery even if the object did not move a single pixel.
            pending = missed
            continue
        shift = _wall_shift(c, previous, center)
        previous = c.rgb.copy()
        measured = rim_center(c, rim_z, center)
        if measured is not None and 0.006 < np.linalg.norm(measured - center) < 0.018:
            center = measured
        elif np.any(shift):
            center = center + shift
        _, pending = pen_scene(c, center, cleanup=True)
