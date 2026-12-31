"""Bottle silhouettes, grasp geometry and short routes to the dustbin."""

from dataclasses import replace
from itertools import product
from math import atan2, pi

import cv2
import numpy as np

from .arm import TIP, R_downward, chain, rot, solve_ik, unwrap
from .motion import clear_view, down, move, transfer
from .regions import channels, components
from .skills import Job, direction
from .vision import Item


def bin_opening(c, v):
    dark = np.uint8(v < 28)
    dark[:, int(0.31 * v.shape[1]) : int(0.69 * v.shape[1])] = 0
    kernel = np.ones((13, 13), np.uint8)
    # The conservative arm envelope can hide the entire near half of the
    # opening, even with the hand parked. Use masked pixels to identify the
    # lip, then recover its depth from the connected dark region in raw RGB.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    )
    dark[c.robot_mask_head() != 0] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    choices = []
    for t in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(t)
        if (
            min(x, v.shape[1] - x - w) > v.shape[1] * 0.12
            or w < 55
            or h < 55
            or y > 0.65 * v.shape[0]
        ):
            continue
        # The outer edge is cropped. Fit the inner lip in table coordinates:
        # the same X projects many pixels farther right at the back of the bin.
        u, row = t[:, 0].T
        sign = -1 if x < v.shape[1] / 2 else 1
        inner = np.full(h, -v.shape[1], int)
        np.maximum.at(inner, row - y, -sign * u)
        rows = np.arange(h)
        band = (rows > 0.1 * h) & (rows < min(0.83 * h, 115))
        lip = c.xy(np.column_stack((-sign * inner[band], y + rows[band])))
        # A bottle or an arm across the opening hides the lip locally.
        # The exposed rows are the ones closest to the table center.
        region = labels[row[0], u[0]]
        bottom = stats[region, cv2.CC_STAT_TOP] + stats[region, cv2.CC_STAT_HEIGHT] - 1
        ends = c.xy([[x, y], [x, min(bottom, y + 164)]])[:, 1]
        # The wrist shows a nearly square opening. On the full-depth bin
        # (~0.4 m) aim 22 mm farther inside than the old 142 mm inset.
        # Keep the narrower fit when only a shallow opening is visible.
        inset = np.clip(0.42 * np.ptp(ends), 0.142, 0.164)
        x0 = np.percentile(sign * lip[:, 0], 25) + inset
        center = np.array(
            [sign * np.clip(x0, 0.451, 0.557), np.clip(ends.mean(), -0.19, 0.035)]
        )
        choices.append((cv2.contourArea(t), center))
    return max(choices, key=lambda p: p[0])[1] if choices else None


def white_bottle(a):
    return min(a.color) > 165 and np.ptp(a.color) < 19


def bottle_pose(c, a, standing=None):
    axis = direction(a.jaw + pi / 2)
    radial = a.xy - c.org[:2]
    radial /= max(1e-6, np.linalg.norm(radial))
    points = c.xy(a.contour[:, 0], 0) - c.org[:2]
    camera_height = c.org[2] - c.z
    # Standing edges point at the camera's vertical vanishing point. A
    # side-lying bottle can look nearly vertical too, especially near a corner.
    depth = points @ radial
    near, far = np.percentile(depth, [1, 99])
    fraction = (depth - near) / max(far - near, 1e-6)
    normal = np.array([-radial[1], radial[0]])
    body = points[fraction < 0.54]
    lo, hi = np.percentile(body @ normal, [4, 96])
    radius = np.clip((hi - lo) * 0.46, 0.016, 0.039)
    # Remove the projected radii of the base and cap before solving for
    # height. The raw table footprint overestimates a tall bottle by ~50%.
    height = camera_height * (far - near - 1.7 * radius) / max(far - 0.7 * radius, 0.1)
    # A long projected silhouette can include a handle or a tapered neck.
    # For barrel-length silhouettes require closer alignment with gravity.
    elongated = far - near > 0.28
    alignment = 0.95 if elongated else 0.975
    upright = abs(radial @ axis) > alignment and height > 0.085 and a.l > 1.6 * a.w
    white = white_bottle(a)
    if upright and (a.solid > 0.93 or white) and not elongated:
        # A uniform barrel pointing straight at the camera also projects
        # radially. Only a standing cylinder widens towards the far end in
        # table coordinates. Skip this test for tapered or occluded shapes.
        lower = points[(fraction > 0.2) & (fraction < 0.38)]
        upper = points[(fraction > 0.57) & (fraction < 0.75)]
        if len(lower) >= 4 and len(upper) >= 4:
            # Measure perpendicular to the fitted barrel. Even a slight
            # offset from the camera ray widens a slanted strip artificially.
            transverse = direction(a.jaw)
            upright = np.ptp(upper @ transverse) > 1.055 * np.ptp(lower @ transverse)
    if standing is not None:
        upright = standing
    if upright:
        # Estimate the transverse center from the base, away from handles
        # and overhanging labels. The long-axis fit can be biased by either.
        base = points[(fraction > 0.08) & (fraction < 0.30)] @ normal
        if len(base) > 5:
            lo, hi = np.percentile(base, [5, 95])
        xy = c.org[:2] + (near + radius) * radial + (lo + hi) * 0.5 * normal
        # Retain the uncapped height for collar grasps. The generic transfer
        # uses 48% of h, so keep its fallback on the body at 64–80 mm.
        barrel_height = np.clip(height, 0.134, 0.166)
        return replace(
            a,
            xy=xy,
            w=2 * radius,
            h=barrel_height,
            jaw=atan2(normal[1], normal[0]),
            fit=height,
        )

    # Intersect opposed barrel tangents. Even a circular cylinder makes an
    # ellipse in the table projection. Compensate for that enlargement before
    # backprojecting at the axis height, especially on transverse bottles.
    jaw = direction(a.jaw)
    along, across = points @ axis, points @ jaw
    lo, hi = np.percentile(along, [1, 99])
    strips = []
    for x in np.linspace(lo + 0.17 * (hi - lo), hi - 0.17 * (hi - lo), 11):
        strip = across[abs(along - x) < 0.04 * (hi - lo)]
        if len(strip) > 1 and np.ptp(strip) > 0.54 * a.w:
            strips.append((x, (strip.min() + strip.max()) / 2, np.ptp(strip)))
    if len(strips) < 3:
        height = np.clip(a.w, 0.038, 0.064)
        xy = cv2.minAreaRect(c.xy(a.contour[:, 0], height / 2).astype("f"))[0]
        return replace(a, xy=np.array(xy), h=min(height, 0.045) if white else height)
    xs, ys, widths = np.array(strips).T
    width = np.median(widths)
    scale = np.hypot(1, np.median(ys) / camera_height)
    radius = np.clip(width / (2 * scale + width / camera_height), 0.018, 0.033)
    offset = (lo + hi) / 2
    x = np.clip(np.median(xs), offset - 0.017, offset + 0.017)
    slope = np.clip(np.polyfit(xs, ys, 1)[0], -0.18, 0.18)
    y = np.median(ys - slope * (xs - x))
    xy = c.org[:2] + (x * axis + y * jaw) * (1 - radius / camera_height)
    # Keep the optical radius for backprojection. Pinch low on smooth
    # white plastic so a pad won't ride over the curved shoulder.
    height = np.clip(2 * radius, 0.038, 0.045) if white else 2 * radius
    return replace(a, xy=xy, w=2 * radius, h=height, jaw=a.jaw - np.arctan(slope))


def cap_pose(c, a, v, kind):
    """Use the cap end to disambiguate barrels pointing towards the camera."""
    axis = direction(a.jaw + pi / 2)
    radial = a.xy - c.org[:2]
    if abs(axis @ radial) < 0.93 * np.linalg.norm(radial):
        return False
    if kind == "pink":
        # The black loop extends *below* the colored body after a tip.
        _, y, w, h = cv2.boundingRect(a.contour)
        if h < w:
            return False
        u, row = a.contour[:, 0].T
        for end, sign in ((y + h - 1, 1), (y, -1)):
            mid = int(np.median(u[abs(row - end) < 5]))
            patch = v[
                max(0, end + min(0, 15 * sign)) : end + max(0, 15 * sign),
                max(0, mid - 20) : mid + 21,
            ]
            if patch.size and np.mean(patch < 82) > 0.24:
                # A flat bottle with its loop at the far end also has black
                # pixels above it. Let the barrel widening test decide.
                if sign > 0:
                    return False
                return True if a.solid <= 0.93 else None
    if kind == "green":
        # A narrow neck facing the near edge cannot support a standing bottle.
        points = c.xy(a.contour[:, 0], 0.027)
        along = points @ axis * np.sign(axis @ radial)
        across = points @ direction(a.jaw)
        t = (along - along.min()) / np.ptp(along)
        near = across[(t > 0.04) & (t < 0.17)]
        far = across[(t > 0.75) & (t < 0.93)]
        if (
            a.solid < 0.95
            and min(len(near), len(far)) > 3
            and np.ptp(near) < 0.8 * np.ptp(far)
        ):
            return False
        # With the neck pointing away, a fallen bottle can project radially
        # just like an upright one. Check for parallel sides before the taper.
        # Standing glass widens from the base towards the shoulder.
        body = across[(t > 0.40) & (t < 0.66)]
        cap = across[(t > 0.90) & (t < 0.98)]
        if (
            min(len(near), len(body), len(cap)) > 3
            and np.ptp(cap) < 0.8 * np.ptp(body)
            and np.ptp(body) < 1.14 * np.ptp(near)
        ):
            return False
    return None


def front_bottles(c, mask, max_length=0.265, rear_limit=-0.35):
    """Recover fallen barrels rolled beyond components' -0.35 m cutoff."""
    binary = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(t)
        if area < 500:
            continue
        xy, (w, l), angle = cv2.minAreaRect(c.xy(t[:, 0], 0.027).astype("f"))
        if not (-0.43 < xy[1] <= rear_limit and abs(xy[0]) < 0.47):
            continue
        if not (0.035 < min(w, l) < 0.096 and 0.145 < max(w, l) < max_length):
            continue
        solid = area / cv2.contourArea(cv2.convexHull(t))
        if solid < 0.82:
            continue
        jaw = np.deg2rad(angle) + (pi / 2 if w > l else 0)
        x, y, width, height = cv2.boundingRect(t)
        inside = binary[y : y + height, x : x + width] > 0
        color = np.median(c.rgb[y : y + height, x : x + width][inside], axis=0)
        a = Item(np.array(xy), min(w, l), max(w, l), 0.054, jaw, color, solid, t, solid)
        yield bottle_pose(c, a, False)


def split_upright(c, gray, dst):
    """Open a merged white silhouette along the projected vertical."""
    for a in components(c, gray, 0.027, 700, 5):
        if not (0.105 < a.w < 0.26 and 0.16 < a.l < 0.4 and a.solid < 0.88):
            continue
        ray = c.project([*a.xy, c.z + 0.18]) - c.project([*a.xy, c.z])
        d = ray / max(np.linalg.norm(ray), 1e-6)
        kernel = np.zeros((35, 35), np.uint8)
        ends = np.rint(17 + np.array([[-15], [15]]) * d).astype(int)
        cv2.line(kernel, *ends, 1, 4)
        body = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        for part in components(c, body, 0.027, 500, 3):
            if (
                np.linalg.norm(part.xy - a.xy) > 0.12
                or not (0.037 < part.w < 0.09 and 0.16 < part.l < 0.37)
                or part.solid < 0.83
                or not white_bottle(part)
            ):
                continue
            b = bottle_pose(c, part, True)
            if 0.12 < b.fit < 0.25 and np.linalg.norm(b.xy - dst) > 0.15:
                yield b


def crossing_white_bottles(c, white, cream, dst):
    """Find an unbroken white barrel occluding two ends of a colored one."""
    kernel = np.ones((5, 5), np.uint8)
    ends = np.array(
        [
            a.xy
            for a in components(
                c, cv2.morphologyEx(cream, cv2.MORPH_OPEN, kernel), 0.027, 85
            )
            if 0.016 < a.w and 0.031 < a.l < 0.135
        ]
    )
    if len(ends) < 2:
        return
    for a in components(c, cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel), 0.027, 500):
        if not (
            a.xy[0] * dst[0] < 0
            and 0.14 < abs(a.xy[0]) < 0.49
            and 0.17 < a.l < 0.29
            and 0.04 < a.w < 0.11
            and a.solid > 0.80
            and white_bottle(a)
        ):
            continue
        b = bottle_pose(c, a, False)
        axis = direction(b.jaw + pi / 2)
        along = (ends - b.xy) @ axis
        across = (ends - b.xy) @ direction(b.jaw)
        for i, j in product(
            np.flatnonzero(across < -0.03), np.flatnonzero(across > 0.03)
        ):
            if not (
                max(abs(along[i]), abs(along[j])) < b.l / 2 + 0.012
                and 0.105 < np.linalg.norm(ends[i] - ends[j]) < 0.21
            ):
                continue
            # Pinch the exposed half, partway up the slope from the
            # resting end. Correct parallax at that height as well.
            rise = 0.022
            shift = -np.sign(along[i] + along[j]) * 0.034
            ray = (b.xy - c.org[:2]) / (c.org[2] - c.z - b.w / 2)
            yield replace(
                b,
                xy=b.xy + shift * axis - rise * ray,
                grasp_offset=np.array([0.0, 0.0, rise]),
                quality=2.0,
            )
            break


def bottles(c, h, s, v, valid, dst, failed=(), handoff=None):
    # A thermos can reflect the wood right down to its base. Keep highlights
    # independent of hue and include the low-saturation label on green glass.
    light = ((s < 56) & (v > 127)) | ((s < 85) & (v > 187)) | (v > 194)
    glass = ((h > 34) | (h < 4)) & (s > 49) & (v > 37)
    yellow = (h > 16) & (h <= 34) & (s > 75) & (v > 119)
    colored = glass | yellow
    combined = light | colored
    # At the far right the conservative link envelope can clip a visible
    # green barrel. Extend only green components seeded outside the arm mask.
    green = (h > 39) & (h < 91) & (s > 96) & (v > 50)
    if np.any(green & ~valid):
        count, labels = cv2.connectedComponents(np.uint8(green))
        exposed = np.bincount(labels[valid & green], minlength=count)
        valid = valid | (exposed[labels] > 90)
    bright = (s < 46) & (v > 164)
    white = np.uint8(valid & bright)
    # After a relay a white barrel can roll under the head camera's
    # conservative arm envelope. Recover only a connected, exposed body
    # satisfying the front-edge length, width and solidity checks.
    count, labels = cv2.connectedComponents(np.uint8(bright))
    seeds = np.bincount(labels[white > 0], minlength=count)
    pool = list(front_bottles(c, seeds[labels] > 150))
    # Bridge the dark grey print on yellow bottles. Without the lower label
    # the white cap and shoulder alone look like a short horizontal barrel.
    label = ((s < 94) & (v < 125)) | ((h > 15) & (h <= 34) & (v > 50))
    # Keep separate passes for black barrels and bottles touching dark shadows.
    pink = (h > 135) & (h < 175) & (s > 85) & (v > 95)
    blue = (h > 97) & (h < 134) & (s > 100) & (v > 60)
    red = ((h < 5) | (h > 173)) & (s > 105) & (v > 53)
    neutral = (s < 65) & (v > 137) & ((h < 16) | (h > 82) | (s < 13))
    cream = (h > 12) & (h < 95) & (s > 13) & (v > 150)
    pool.extend(crossing_white_bottles(c, white, np.uint8(valid & cream), dst))
    # When the two bodies overlap, even a small patch of cream plastic
    # can merge into the white barrel. Separate the achromatic core.
    core = np.uint8(valid & (s < 20) & (v > 150))
    if np.count_nonzero(core) > 500:
        pool.extend(crossing_white_bottles(c, core, np.uint8(valid & cream), dst))
    masks = [
        ("full", combined | (v < 73) | label, 0),
        ("dark", combined | (v < 73), 1),
        ("bright", combined, 2),
        ("light", light, 3),
        ("color", colored, 4),
        # Isolate cream plastic and green caps from adjacent metal fingers.
        ("cream", cream, 5),
        ("saturated", colored & (s > 82) & (v > 59), 6),
    ]
    # Separate the warm gradient of an upright flask from pale yellow
    # plastic immediately behind it. Require both the white top and base.
    peach = (((h <= 18) | (h > 170)) & (v > 174) & ((v > 182) | (s < 90))) | (
        (s < 20) & (v > 195)
    )
    masks.append(("peach", peach, -1))
    # At the rear edge the thin yellow stripe breaks across the print.
    # Restrict neutral label pixels to the neighborhood of the stripe.
    if np.count_nonzero(yellow & valid) > 150:
        stripe = cv2.dilate(np.uint8(yellow), np.ones((21, 21), np.uint8))
        masks.append(("stripe", yellow | ((stripe > 0) & (s < 90)), 2))
    # Split touching bottles before fitting axes. A single merged hull gives
    # neither a safe pickup point nor a useful orientation for the second pass.
    if np.count_nonzero(pink) > 180:
        gap = cv2.dilate(np.uint8(pink), np.ones((5, 5), np.uint8))
        masks.extend(
            [
                ("pink", pink, -2),
                ("print", (light | label | yellow | (v < 73)) & (gap == 0), 1),
            ]
        )
    if np.count_nonzero(green) > 180:
        # The bottom of green glass can be almost black. Losing it shifts
        # the projected base several centimetres towards the back edge.
        body = (h > 36) & (h < 92) & (s > 60) & (v > 14)
        masks.append(("green", body, -1))
        pool.extend(front_bottles(c, body, 0.31))
    if np.count_nonzero(blue) > 180:
        # Only join the white base below a blue cap. In a touching pair
        # the tea label can otherwise bridge the cap to the robot fingers.
        base = np.zeros_like(blue)
        for t in cv2.findContours(
            np.uint8(blue & valid), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            if cv2.contourArea(t) < 150:
                continue
            x, y, w, height = cv2.boundingRect(t)
            mid = x + w // 2
            left, right = (
                (x - w, mid + w // 4)
                if mid > v.shape[1] / 2
                else (mid - w // 4, x + 2 * w)
            )
            base[y + height // 2 : y + 3 * height, max(0, left) : right] = True
        masks.append(("blue", blue | (neutral & base), 0))
    # On the outer edge, grey background and bright fingers can join both
    # ends of a cola bottle. Keep the red band and dark body without either.
    if np.count_nonzero(red & valid) > 180:
        masks.append(("cola", red | (v < 54), 0))
    # A clear bottle may show almost unchanged wood through its middle.
    # Recover the external outline without requiring a filled color mask.
    edges = cv2.Canny(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY), 32, 75)
    masks.append(("outline", edges > 0, 5))
    for kind, mask, rank in masks:
        size = 5 if rank < 3 and kind != "blue" else 7
        if kind == "outline":
            size = 1
        binary = cv2.morphologyEx(
            np.uint8(mask & valid), cv2.MORPH_OPEN, np.ones((size, size), np.uint8)
        )
        # Bridge the white stripe across green glass before testing which
        # end is the neck. A split stripe can look like two upright bottles.
        close = {"green": 15, "pink": 9}.get(kind, 5)
        for a in components(c, binary, 0.027, 180, close):
            if kind == "stripe" and (a.xy[1] < 0.15 or a.solid < 0.8):
                continue
            if kind == "outline" and (a.solid < 0.91 or a.l < 0.145 or a.w > 0.092):
                continue
            if not (
                0.025 < a.w < 0.116
                and 0.11 < a.l < 0.43
                and a.l > 1.4 * a.w
                and abs(a.xy[0]) < 0.56
                and -0.35 < a.xy[1] < 0.32
                and a.solid > 0.59
            ):
                continue
            # A thin dark strip under a rolled barrel is its cast shadow.
            if (
                kind in ("full", "dark")
                and a.w < 0.035
                and a.l < 0.16
                and max(a.color) < 70
            ):
                continue
            # A bright metal finger can survive at the edge of the arm mask.
            if np.ptp(a.color) < 18 and a.l < 0.17:
                region = np.zeros_like(v)
                cv2.drawContours(region, [a.contour], -1, 1, -1)
                border = cv2.dilate(region, np.ones((11, 11), np.uint8)) > region
                if np.count_nonzero((v < 60) & border) > 0.14 * np.count_nonzero(
                    border
                ):
                    continue
            standing = cap_pose(c, a, v, kind) if rank < 0 else None
            if kind == "peach":
                x, y, w, height = cv2.boundingRect(a.contour)
                if height < 1.15 * w or a.solid < 0.82:
                    continue
                foot = np.s_[y + height - 14 : y + height, x : x + w]
                top = np.s_[y : y + 16, x : x + w]
                if (
                    np.mean((s[foot] > 92) & (v[foot] > 175) & (h[foot] < 15)) < 0.14
                    or np.mean((s[top] < 25) & (v[top] > 220)) < 0.26
                ):
                    continue
                standing = True
            if kind in ("full", "dark", "bright", "light", "cream"):
                # Green screw cap at the near end of a cream tea bottle.
                # A neck below a broad base means it is lying towards us.
                x, y, w, height = cv2.boundingRect(a.contour)
                if height > 1.5 * w and min(a.color) > 120:
                    patch = green[y : y + height, x : x + w]
                    if patch[height * 2 // 3 :].sum() > 75:
                        standing = False
            if kind in ("full", "dark") and max(a.color) < 100:
                # A long dark barrel aligned with the camera ray can look
                # upright. A red cap *below* the white collar and label
                # means the neck points towards us on the table.
                x, y, w, height = cv2.boundingRect(a.contour)
                region = np.s_[y : y + height, x : x + w]
                bands = red[region]
                if (
                    height > 2 * w
                    and bands[height // 3 : 2 * height // 3].mean() > 0.18
                    and neutral[region][3 * height // 4 : 9 * height // 10].mean()
                    > 0.15
                    and bands[9 * height // 10 :].mean() > 0.2
                ):
                    standing = False
            if kind == "cola":
                x, y, w, height = cv2.boundingRect(a.contour)
                if max(a.color) > 60 or red[y : y + height, x : x + w].sum() < 150:
                    continue
                # The white collar disconnects the red cap from the body.
                # Check the separate cap above the shoulder, even when cropped.
                cap = red[max(0, y - 30) : y, max(0, x - 30) : x + w + 30]
                if cap.sum() > 90 and cap_pose(c, a, v, kind) is not False:
                    standing = True
            if kind == "blue":
                x, y, w, height = cv2.boundingRect(a.contour)
                cap = blue[y : y + height, x : x + w]
                if np.count_nonzero(cap) < 160:
                    continue
                if (
                    cap[: height // 2].mean() > 0.35
                    and cap[height * 3 // 4 :].mean() < 0.1
                ):
                    standing = cap_pose(c, a, v, kind) is not False
            b = bottle_pose(c, a, standing)
            if kind == "peach":
                b.quality += 0.35
            # A horizontal handoff can point directly away from the camera.
            # Check the observed center against the landing area, retaining
            # the measured axis and position even after a roll.
            if b.h > 0.1 and handoff is not None:
                flat = bottle_pose(c, a, False)
                if np.linalg.norm(flat.xy - handoff) < 0.065:
                    b = flat
            # A barrel pointing away along a camera ray can show exactly
            # the same cap-over-label pattern as a standing bottle. A real
            # upright usually moves when the palm reaches its shoulder.
            if b.h > 0.1 and failed:
                misses = sum(
                    (2 if old.h > 0.2 else 1)
                    for old in failed
                    if old.h > 0.1 and np.linalg.norm(old.xy - b.xy) < 0.028
                )
                if misses >= 2:
                    b = bottle_pose(c, a, False)
                    # Prefer a complete outline over the truncated white
                    # region under a cap when measuring the barrel axis.
                    if kind == "blue" and a.solid < 0.88:
                        b.quality -= 0.6
            if kind == "blue" and b.h > 0.1 and a.solid < 0.94:
                # Close on the long blue collar, keeping the palm above
                # the shoulder instead of driving the bottle backwards.
                b.h = 0.208
            if (
                np.linalg.norm(b.xy - dst) < 0.125
                or abs(b.xy[0]) > 0.522
                or not -0.35
                < b.xy[1]
                < (0.29 if b.h < 0.1 and b.solid > 0.8 else 0.225)
            ):
                continue
            b.quality += min(0.31, b.l) * 1.8 - 0.12 * rank
            if kind in ("pink", "green", "cola", "blue") and standing is not None:
                b.quality += 0.25
            pool.append(b)
    # At an outer edge the table-plane projection of the upper half of
    # an upright bottle can fall outside components' workspace. Filter it
    # at mid-height, then locate the base using the original image contour.
    for a in components(c, valid & (s < 46) & (v > 150), 0.10, 500, 13):
        x, y, w, height = cv2.boundingRect(a.contour)
        if (
            min(x, v.shape[1] - x - w) < 10
            and height > 60
            and 0.36 < abs(a.xy[0]) < 0.54
            and 0.24 < a.l < 0.42
            and 0.045 < a.w < 0.13
            and a.solid > 0.5
            and white_bottle(a)
        ):
            b = bottle_pose(c, a, True)
            if 0.175 < b.fit < 0.26 and b.xy[0] * dst[0] < 0:
                pool.append(b)
    if not pool:
        # Recover the part of a rolled barrel outside the workspace mask.
        # Require a visible colored patch inside it, then fit the complete
        # body up to the top of the dark mounting plate.
        for seed, body in (
            (pink, pink),
            (yellow, yellow | (v > 194)),
            (red, red | (v < 82)),
        ):
            exposed = valid & seed
            if exposed.sum() < 200:
                continue
            front = np.uint8(body)
            front[int(0.85 * v.shape[0]) :] = 0
            front = cv2.morphologyEx(front, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            for a in front_bottles(c, front, rear_limit=-0.29):
                x, y, w, height = cv2.boundingRect(a.contour)
                if (
                    abs(a.xy[0]) < 0.19
                    and exposed[y : y + height, x : x + w].sum() > 200
                ):
                    pool.append(a)
    if not pool:
        # Two pale bottles touching end to end can have one oversized
        # outline. Peel off a single neutral barrel before looking again.
        gray = np.uint8(valid & (s < 35) & (v > 150))
        gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for a in components(c, gray, 0.027, 500, 3):
            if (
                white_bottle(a)
                and 0.04 < a.w < 0.095
                and 0.16 < a.l < 0.31
                and a.solid > 0.8
                and abs(a.xy[0]) < 0.46
                and a.xy[1] < 0.23
                and np.linalg.norm(a.xy - dst) > 0.15
            ):
                pool.append(bottle_pose(c, a, False))
        if not pool:
            pool.extend(split_upright(c, gray, dst))
    # Suppress partial label/cap detections in image space. Their apparent
    # table positions can be many centimetres away from the fitted base.
    found = []
    for a in sorted(pool, key=lambda a: -a.quality):
        center = cv2.minAreaRect(a.contour)[0]
        if any(
            np.linalg.norm(a.xy - b.xy) < 0.056
            or cv2.pointPolygonTest(b.contour, center, True) > -6
            for b in found
        ):
            continue
        found.append(a)
        if len(found) == 4:
            break
    return sorted(found, key=lambda a: a.xy[0])


def square_grasp(c, a, side, targets=()):
    if a.h < 0.1:
        # At the rear edge the center can be reachable at table height but
        # not at carry height. Slide the grasp along the barrel, not across it.
        start = c.state[side + "_arm_joint_state"]
        if down(c, side, a.xy, 0.252, a.jaw, start) is None:
            axis = direction(a.jaw + pi / 2)
            axis *= np.sign((c.robot[side][0][:2] - a.xy) @ axis)
            for delta in (0.015, 0.03):
                p = a.xy + delta * axis
                if down(c, side, p, 0.252, a.jaw, start) is not None:
                    return replace(a, xy=p)
        return a
    # At extension the wrist tilts along the reach vector. Close across it
    # so both fingertips contact the upright cylinder at the same height.
    dx, dy = a.xy - c.robot[side][0][:2]
    if np.hypot(dx, dy) < 0.46:
        # With a vertical wrist an upright cylinder admits any jaw bearing.
        # Keep both open fingers alongside a touching horizontal neighbor.
        for b in targets:
            if (
                b.h < 0.1
                and np.linalg.norm(b.xy - a.xy) < 0.095
                and abs((a.xy - b.xy) @ direction(b.jaw)) > b.w / 2 + 0.012
            ):
                return replace(a, jaw=b.jaw + pi / 2)
    return replace(a, jaw=atan2(-dx, dy))


def direct(c, a, side="left"):
    # Check both the loaded lift and the *lower* open fingertip. A reachable
    # tilted tool can still hit the table before straddling a horizontal bottle.
    p = a.xy
    base = c.robot[side]
    if p[0] * base[0][0] >= 0:
        return True
    if abs(p[0]) > 0.14:
        return False
    if np.linalg.norm(p - base[0][:2]) > (0.59 if a.h > 0.1 else 0.62):
        return False
    z = a.h * 0.48
    low = down(c, side, p, z, a.jaw, c.state[side + "_arm_joint_state"])
    if low is None or down(c, side, p, 0.252, a.jaw, low) is None:
        return False
    r = chain(low, base)[-1][1]
    return z - 0.05 * abs(r[2, 1]) > 0.009


def collect(c, agent=None):
    """Plan one RGB snapshot, or execute with feedback when given the agent."""
    if agent is not None:
        return put_bottles_into_dustbin(agent, c)
    return bottle_jobs(c)


def bottle_grasp_clearance(a, targets):
    """Slide along a lying barrel if an open finger would hit its neighbor."""
    if a.h > 0.1 or a.grasp_offset is not None:
        return a
    jaw = direction(a.jaw)
    axis = direction(a.jaw + pi / 2)
    neighbors = [
        b for b in targets if b is not a and np.linalg.norm(b.xy - a.xy) < 0.18
    ]
    if not neighbors:
        return a

    def gap(delta):
        fingers = a.xy + delta * axis + np.array([[-0.049], [0.049]]) * jaw
        clearance = np.inf
        for b in neighbors:
            along = direction(b.jaw + pi / 2)
            half = 0 if b.h > 0.1 else min(0.095, (b.l - b.w) / 2)
            offsets = fingers - b.xy
            nearest = np.clip(offsets @ along, -half, half)[:, None] * along
            distance = np.linalg.norm(offsets - nearest, axis=1).min() - b.w / 2
            clearance = min(clearance, distance)
        return clearance

    # Prefer the smallest shift that clears the finger pad. Keep the
    # balanced grasp if the two barrels overlap along their entire length.
    for shift in (0, -0.02, 0.02, -0.04, 0.04):
        if gap(shift) >= 0.015:
            return replace(a, xy=a.xy + shift * axis)
    return a


def level_bottle_pick(c, side, a):
    """At long reach, tilt along a white barrel to keep both pads level."""
    if a.h > 0.05 or not white_bottle(a):
        return None
    base = c.robot[side]
    reach = a.xy - base[0][:2]
    if a.xy[0] * base[0][0] < 0 and abs(a.xy[0]) > 0.14:
        return None
    if not 0.49 < np.linalg.norm(reach) < 0.76:
        return None
    axis = a.jaw + pi / 2
    if direction(axis) @ reach < 0:
        axis += pi
    z = c.z + 0.48 * a.h
    start = c.state[side + "_arm_joint_state"]
    for tilt in np.arange(0.18, 1.13, 0.045):
        paths = []
        for jaw in (a.jaw, a.jaw + pi):
            r = R_downward(jaw, tilt, axis)
            path = []
            for height in (c.z + 0.115, z + 0.030, z):
                q = solve_ik(base, [*a.xy, height], r, iterations=0)
                if q is None:
                    break
                path.append(q)
            if len(path) == 3:
                paths.append(path)
        if paths:
            return min(paths, key=lambda path: abs(path[0][5] - start[5]))
    return None


def bottle_jobs(c, dst=None, *, observed_only=False, failed=(), handoff=None):
    h, s, v, valid = channels(c)
    if dst is None:
        dst = bin_opening(c, v)
    if dst is None:
        return []
    near, far = ("left", "right") if dst[0] < 0 else ("right", "left")
    targets = bottles(c, h, s, v, valid, dst, failed, handoff)
    # Empty the staging area before bringing anything across the table.
    routes = []
    for target in targets:
        target = bottle_grasp_clearance(target, targets)
        if target.grasp_offset is not None:
            routes.append((True, square_grasp(c, target, far, targets)))
            continue
        if level_bottle_pick(c, near, target) is not None:
            routes.append((False, target))
            continue
        a = square_grasp(c, target, near, targets)
        relay = not direct(c, a, near)
        routes.append((relay, square_grasp(c, target, far, targets) if relay else a))
    routes.sort(
        key=lambda route: (
            route[0],
            route[1].grasp_offset is None,
            abs(route[1].xy[0] - dst[0]),
        )
    )
    jobs = []
    for relay, a in routes:
        # The opening is beyond the opposite arm's reach. Keep the handoff
        # close to both bases, clear of both the mount and uncollected bottles.
        # Align a lying bottle front-to-back across the wider dimension.
        turn = unwrap(0.0, a.jaw, pi) - a.jaw if a.h < 0.1 else 0.0
        if relay:
            # Prefer a vertical wrist at touchdown and on the receiving
            # grasp. Include earlier targets too: a failed one may still be
            # on the table when the scheduler chooses a different bottle.
            spots = [
                np.array([np.copysign(0.038, dst[0]), y])
                for y in (-0.105, -0.165, -0.065)
            ]
            stage = max(
                spots,
                key=lambda p: min(
                    [0.15] + [np.linalg.norm(b.xy - p) for _, b in routes if b is not a]
                ),
            )
            # A transverse pinch at pickup can leave the receiving wrist
            # almost a full half-turn from home. Rotate on the short leg.
            clearance = max(0.144, a.h + 0.055)
            # The shared transfer adds 3 mm. Stop 15 mm above the pickup
            # height so a tilted base can't drag before the fingers open.
            jobs.append(
                Job(
                    a,
                    stage,
                    z=0.012,
                    mode="relay",
                    side=far,
                    clearance=clearance,
                    turn=turn,
                )
            )
            if observed_only:
                continue
            staged = replace(a, xy=stage, jaw=a.jaw + turn, grasp_offset=None)
            a = square_grasp(c, staged, near)
            turn = 0.0
        if a.h > 0.1:
            # Keep neutral roll throughout a standing carry. As at pickup,
            # closing across the reach keeps both fingers at the same level.
            dx, dy = dst - c.robot[near][0][:2]
            turn = unwrap(atan2(-dx, dy), a.jaw, pi) - a.jaw
        jobs.append(
            Job(a, dst.copy(), mode="bin", side=near, clearance=0.252, turn=turn)
        )
    return jobs


def bottle_landing(c, job, grasp, approach):
    """Undo the wrist tilt from the carry without tipping the held bottle."""
    base = c.robot[job.side]
    # Preserve the bottle's attitude relative to gravity, rotating only
    # about table Z. A vertical wrist would tip a bottle picked at extension.
    orientation = rot(2, job.turn) @ chain(grasp, base)[-1][1]
    z = c.z + 0.48 * job.obj.h + job.z + 0.003
    # Preflight both ends of transfer's final 24 mm descent. If either is
    # unreachable, keep the entire minimum-tilt path, including the release.
    path = {}
    prev = approach
    for label, height in (("approach landing", z + 0.024), ("land", z)):
        q = solve_ik(base, [*job.dst, height], orientation, prev, iterations=0)
        if q is None:
            return {}
        path[label] = (q, 0.0)
        prev = q
    path["release"] = (prev, 1.0)
    return path


def upright_path(c, job, start):
    """Find a common wrist pitch for both ends of an upright carry."""
    a = job.obj
    if a.h < 0.1:
        return None
    red, green, blue = a.color
    loop = red > blue > green + 35
    if job.mode == "relay":
        if (a.h < 0.16 and not loop) or (
            a.w < 0.062 and a.h < 0.2 and not white_bottle(a)
        ):
            return None
    elif (
        a.w < 0.065
        and not (white_bottle(a) and a.w > 0.06)
        and not (a.color[0] > a.color[1] > a.color[2] + 40 and a.solid < 0.94)
    ):
        return None
    # Respect the grasp chosen to clear a neighboring bottle.
    if abs((a.xy - c.robot[job.side][0][:2]) @ direction(a.jaw)) > 0.01:
        return None
    base = c.robot[job.side]
    # Leave room for the cap below the palm. Match the two approach angles
    # so the carry rotates the grasp about world Z, even at long reach.
    # A broad white shoulder tapers to a small cap. Approach the waist
    # from the side instead, with the palm clear of both shoulder and cap.
    waist = white_bottle(a) and a.w > 0.070 and a.fit > 0.18
    if green > max(red, blue) + 30:
        pickup = a.fit - 0.012
    elif loop:
        # The segmented pink barrel ends below the black loop.
        pickup = a.fit + 0.030
    else:
        pickup = a.fit - 0.037
    pickup = np.clip(pickup, 0.137, 0.232)
    high = max(pickup + 0.065, 0.242 if job.mode == "relay" else 0.252)
    if waist:
        pickup = 0.48 * a.fit
        high = 0.285
    landing = pickup + 0.008
    release = (high, landing + 0.03, landing) if job.mode == "relay" else (high,)
    waypoints = ((a.xy, (high, pickup + 0.03, pickup)), (job.dst, release))
    paths = []
    for tilt in (1.28, 1.18, 1.08) if waist else np.arange(0.18, 0.95, 0.045):
        for flip in (0, pi):
            path = []
            for xy, heights in waypoints:
                dx, dy = xy - base[0][:2]
                az = atan2(dy, dx)
                r = R_downward(az - pi / 2 + flip, tilt, az)
                for h in heights:
                    target = xy
                    if waist and (xy is a.xy or job.mode == "relay"):
                        # Joint interpolation bows outward during descent.
                        # Keep the palm back until the pads flank the waist.
                        offset = -0.016 if xy is a.xy and h > pickup else 0.008
                        target = xy + offset * direction(az)
                    q = solve_ik(base, [*target, c.z + h], r, iterations=0)
                    if q is None:
                        break
                    path.append(q)
            if len(path) == 3 + len(release):
                paths.append(path)
        if paths:
            return min(paths, key=lambda p: abs(p[0][5] - start[5]))


def bottle_pick_and_carry(agent, job, upright=None):
    c, side, a = agent.camera, job.side, job.obj
    if job.mode == "relay" and a.grasp_offset is not None:
        # The support under the pickup is absent at the handoff. Raise only
        # the pinch (transfer uses 48% of h), keeping touchdown unchanged.
        rise = a.grasp_offset[2]
        job = replace(job, obj=replace(a, h=a.h + rise / 0.48), z=job.z - rise)
    path = upright or level_bottle_pick(c, side, job.obj)
    if path is None:
        yield from transfer(agent, job)
        return
    if job.mode == "relay" and upright is None:
        # The staging arm can reach the barrel but a radial tilt puts one
        # finger through the table. Preserve the level pinch through lift.
        high, pre, low = path
        pickup = {
            "hover": high,
            "descend": pre,
            "touch": low,
            "pinch": low,
            "lift": high,
            "miss": high,
        }
        for step in transfer(agent, job):
            if step is not None and step.label in pickup:
                step.goals[side] = (pickup[step.label], step.goals[side][1])
            yield step
        return
    high, pre, low = path[:3]
    if upright is None:
        # The rear corner can be beyond reach at carry height. Lift vertically
        # first, then draw back over the cleared near half before crossing the lip.
        inside = [np.copysign(0.155, job.dst[0]), -0.05]
        lift = down(c, side, inside, 0.252, a.jaw, high)
        if lift is None:
            return
        carry = down(c, side, job.dst, 0.252, a.jaw + job.turn, lift)
        if carry is None:
            return
    else:
        carry = path[3]
    yield from agent.switch(side)
    if upright is not None:
        # A low lateral approach from the parking pose sweeps the leading
        # open pad across the cap. Gain height before extending the elbow.
        base = c.robot[side]
        start = agent.joints(side)
        p, r = chain(start, base)[-1]
        if p[2] + TIP * r[2, 0] < c.z + 0.2:
            inside = 0.72 * a.xy + 0.28 * base[0][:2]
            q = down(c, side, inside, 0.302, a.jaw, start)
            if q is not None:
                yield move("raise", side, q, 1.0, 0.13)
    yield move("hover", side, high, 1.0)
    yield move("descend", side, pre, 1.0)
    yield move("touch", side, low, 1.0, 0.041, stay=1)
    yield move("pinch", side, low, 0.0)
    yield move("lift", side, high, 0.0)
    yield None
    if agent.aperture(side) <= 0.035:
        yield move("miss", side, high, 1.0)
        return
    if upright is None:
        yield move("retract", side, lift, 0.0, 0.112)
    yield move("carry", side, carry, 0.0)
    if job.mode == "bin":
        yield move("release", side, carry, 1.0)
        return
    approach, land = path[4:]
    yield move("approach landing", side, approach, 0.0)
    yield move("land", side, land, 0.0, 0.035)
    yield move("release", side, land, 1.0)
    yield move("withdraw", side, carry, 1.0)


def bottle_transit(agent, step):
    """Ramp up and down once on a long, constant-aperture joint arc."""
    start = {side: agent.joints(side) for side in step.goals}
    delta = {s: q - start[s] for s, (q, _) in step.goals.items()}
    distance = max(np.max(abs(d)) for d in delta.values())
    # Spend the spare fraction of a tick easing in and out. Keep the
    # original smoothstep for short arcs or a simultaneous gripper movement.
    n = int(np.ceil(distance / 0.199))
    ramp = min(1 / 3, (n - distance / 0.199) / 2)
    if n >= np.ceil(distance / step.speed) or any(
        abs(agent.hold[s + "_ee_joint_state"][0] - g) > 0.01
        for s, (_, g) in step.goals.items()
    ):
        yield step
        return
    for k in range(n - 1):
        goals = {
            s: (start[s] + delta[s] * ((k + 1 - ramp) / (n - 2 * ramp)), g)
            for s, (_, g) in step.goals.items()
        }
        yield replace(step, label="transit", goals=goals, speed=0.20, stay=0)
    yield replace(step, speed=0.20)


def bottle_bin_path(c, job, carry):
    """Solve the vertical line through the fitted center in Cartesian space."""
    side = job.side
    base = c.robot[side]
    r = chain(carry, base)[-1][1]
    jaw = atan2(r[1, 1], r[0, 1])
    az = atan2(r[1, 0], r[0, 0])
    tilt = np.arccos(np.clip(-r[2, 0], -1, 1))
    path = [carry]
    # Ease out of the extension tilt before reaching the rim. Interpolating
    # just the two endpoint joints bows the tip ~20 mm off the centerline.
    # Travel 15%, 20%, 25%, 25%, 15% of the descent. Unwind the wrist
    # early so the last descent is nearly vertical even at short reach.
    for u in (0.85, 0.65, 0.40, 0.15, 0.0):
        z = 0.020 + (0.252 - 0.020) * u
        orientation = R_downward(jaw, tilt * u**2, az)
        q = solve_ik(base, [*job.dst, c.z + z], orientation, path[-1], iterations=0)
        if q is None:
            q = down(c, side, job.dst, z, jaw, path[-1])
        if q is None:
            return None
        path.append(q)
    return path


def bottle_transfer(agent, job, parked=None):
    """Reuse lift feedback and relay motion, with a centered bin descent."""
    released = False
    landing = {}
    upright = upright_path(agent.camera, job, agent.joints(job.side))
    for step in bottle_pick_and_carry(agent, job, upright):
        if step is None:
            yield None
            continue
        if job.mode == "relay" and upright is None:
            if step.label == "pinch":
                grasp = step.goals[job.side][0]
            elif step.label == "approach landing":
                landing = bottle_landing(
                    agent.camera, job, grasp, step.goals[job.side][0]
                )
            if step.label in landing:
                step.goals[job.side] = landing[step.label]
        # Smoothstep peaks at 1.5x nominal speed (hardware limit 0.20).
        # Keep the slow final touch and landing, and check every lift.
        if step.label in ("hover", "withdraw", "descend"):
            step.speed = 0.133
        elif step.label == "lift":
            step.speed = 0.128
        elif step.label == "approach landing":
            step.speed = 0.098
        elif step.label == "carry":
            step.speed = 0.132
            if parked and job.mode == "bin":
                park = [np.copysign(0.52, -job.dst[0]), -0.22]
                q = down(agent.camera, parked, park, 0.285, 0.0, agent.joints(parked))
                if q is not None:
                    q[5] = 0.0
                    step.goals[parked] = (q, 1.0)
        # The lift observation already holds the endpoint to the next
        # eight-step boundary. Keep two closed ticks at relay touchdown.
        if step.label in ("pinch", "land", "release"):
            step.stay = 2
        elif step.label in ("hover", "lift", "carry", "miss"):
            step.stay = 0
        if step.label == "descend":
            # Open fingers only, ending 30 mm above the final slow touch.
            step.minimum = 5 if upright is not None else 2
        elif step.label in ("touch", "withdraw"):
            step.minimum = 3
        elif step.label in ("approach landing", "land", "lift"):
            step.minimum = 4
        # Short joint arcs at extension can still move the grasp 90 mm
        # in one tick. Bound the loaded motion in Cartesian space too.
        heavy = job.obj.w > 0.062 and (job.obj.h > 0.1 or white_bottle(job.obj))
        if (upright is not None or heavy) and step.label in (
            "lift",
            "retract",
            "carry",
            "approach landing",
        ):
            side = job.side
            base = agent.camera.robot[side]
            p, r = chain(agent.joints(side), base)[-1]
            q, s = chain(step.goals[side][0], base)[-1]
            distance = np.linalg.norm(q - p + TIP * (s[:, 0] - r[:, 0]))
            step.minimum = max(step.minimum, int(np.ceil(distance / 0.026)))
        if step.label == "hover":
            if upright is not None:
                step.stay = 2
            yield from bottle_transit(agent, step)
            continue
        if step.label != "release" or job.mode != "bin":
            yield step
            if step.label == "release":
                released = True
            if step.label == "miss":
                # A miss often tips the bottle. Never repeat the stale pose.
                return False
            continue
        # The opening is fitted in the tabletop plane. Keep the loaded carry
        # at 252 mm, then stop 20 mm above the modeled rim. Retrace
        # the same IK samples in reverse before moving sideways.
        side = job.side
        path = bottle_bin_path(agent.camera, job, agent.joints(side))
        if path is None:
            return False
        for q in path[1:]:
            # Brake at the center before the aperture starts changing.
            settle = 2 if q is path[-1] else 0
            speed = 0.199 if np.max(abs(q - agent.joints(side))) <= 0.199 else 0.133
            yield move("lower in bin", side, q, 0.0, speed, stay=settle)
        yield move("release", side, path[-1], 1.0, stay=1)
        for q in reversed(path[:-1]):
            speed = 0.199 if np.max(abs(q - agent.joints(side))) <= 0.199 else 0.133
            yield move("withdraw", side, q, 1.0, speed)
        return True
    return released


def put_bottles_into_dustbin(agent, c):
    """Start at the clear-view barrier. The caller handles the final reset."""
    dst = None
    empty = 0
    drops = 0
    last_drop = None
    handoff = None
    failed = []
    clear = True
    parked = None

    def priority(j):
        misses = sum(np.linalg.norm(j.obj.xy - a.xy) < 0.04 for a in failed)
        blocked = j.obj.h < 0.1 and any(
            other.obj.h > 0.1
            and np.linalg.norm(other.obj.xy - j.obj.xy) < 0.18
            and other.mode == j.mode
            for other in available
        )
        # Give a missed direct grasp one fresh try before occupying
        # the staging area, after collecting other direct targets.
        return (
            max(0, misses - 1),
            j.mode == "relay",
            misses,
            blocked,
            last_drop is not None and np.linalg.norm(j.obj.xy - last_drop) < 0.04,
        )

    while agent.frames < 664:
        if dst is None:
            dst = bin_opening(c, channels(c)[2])
        # Replan the receiving grasp from RGB too. A rolling handoff need
        # not be at the commanded landing position by the next observation.
        sources = (
            bottle_jobs(c, dst, observed_only=True, failed=failed, handoff=handoff)
            if dst is not None
            else []
        )
        if parked:
            # The elevated relay hand can hide far-side targets. If there
            # is no receiving grasp, uncover the table before another relay.
            sources = [j for j in sources if j.mode == "bin"]
        staged = False
        missed_bin = False
        final_scan = False
        if not sources:
            empty += int(clear)
            if empty >= 2 or (clear and drops >= 4):
                break
        else:
            empty = 0
            # Reserve time for the receiving grasp and open-arm return.
            available = []
            for j in sources:
                # A flat relay ends at the staging spot without the bin
                # descent or home motion. Budget those on the receiving leg.
                flat = j.obj.h < 0.1
                reserve = 80 if flat else 96
                if j.mode == "relay":
                    reserve += 64 if flat else 96
                if agent.frames + reserve <= 704:
                    available.append(j)
            if not available:
                break

            job = min(available, key=priority)
            placed = yield from bottle_transfer(agent, job, parked)
            parked = None
            staged = placed and job.mode == "relay"
            handoff = job.dst if staged and job.obj.h < 0.1 else None
            if not placed:
                failed.append(job.obj)
                missed_bin = job.mode == "bin"
            clear = False
            if placed and job.mode == "bin":
                drops += 1
                last_drop = job.obj.xy
                # Normally rescan from above the bin. After the fourth drop
                # go straight to a clear view and check for missed bottles.
                final_scan = drops == 4
                if not final_scan:
                    agent.last = None
                    yield None
                    c = agent.camera
                    continue
        if not clear:
            parked = None
            view = clear_view(agent)
            view.speed = 0.13
            view.stay = 0
            if final_scan:
                # After four releases rescan partway home, while both
                # hands are still elevated outside the staging lane.
                for side, (_, opening) in view.goals.items():
                    home = agent.home[side + "_arm_joint_state"]
                    view.goals[side] = (0.4 * agent.joints(side) + 0.6 * home, opening)
            if missed_bin:
                # Clear the table from above the bin after an empty lift.
                # Avoid a round trip to the low home pose between attempts.
                q = down(c, job.side, dst, 0.252, 0.0, agent.joints(job.side))
                if q is not None:
                    view.goals[job.side] = (q, 1.0)
            if staged:
                # Swing the staging arm clear while bringing the receiver
                # closer, still outside the landing area and its sight line.
                receiver = "left" if dst[0] < 0 else "right"
                ready = np.array([np.copysign(0.18, dst[0]), -0.14])
                # Choose the jaw symmetry nearest neutral roll. Following
                # the previous drop can add a half turn to the next hover.
                neutral = agent.home[receiver + "_arm_joint_state"]
                q = down(c, receiver, ready, 0.24, 0.0, neutral)
                if q is not None:
                    view.goals[receiver] = (q, 1.0)
                # A direct sweep back to home dips through standing bottles.
                # Lift the open hand clear of the relay first. Finish moving
                # out of view during the receiver's loaded transit.
                side = job.side
                park = [np.copysign(0.30, -dst[0]), -0.185]
                q = down(c, side, park, 0.285, 0.0, agent.joints(side))
                if q is not None:
                    q[5] = np.clip(agent.joints(side)[5] * 0.5, -1.2, 1.2)
                    view.goals[side] = (q, 1.0)
                    parked = side
            yield from bottle_transit(agent, view)
            agent.last = None
            clear = not (staged or missed_bin)
        yield None
        c = agent.camera
