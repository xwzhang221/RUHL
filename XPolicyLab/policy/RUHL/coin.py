"""Locate a thin standing coin and transfer it edge-on to the slot."""

from dataclasses import replace
from math import pi

import cv2
import numpy as np

from .arm import TIP, R_side, chain, pose, solve_ik, unwrap
from .motion import clear_view, down, interpolate, move, reset
from .regions import channels, components

SLOT_TOP = 0.120
SCAN_PLANE = 0.108
STEP_LIMIT = 300
PICK_OPEN = 0.68  # About 60 mm between the fingers.
PICK_Z = 0.017  # 7 mm of pad beyond TCP leaves 10 mm above the table.
CAUTIOUS_Z = 0.019
PINCH_GAP = 0.027  # About 2.4 mm between pads at first contact.
CARRY_GAP = 0.024


def _head_slot(c, pig, pink, gray, value):
    """Find the narrow dark opening between pink flanks, even beside a finger."""
    # Close across the slit only. A square kernel also bridges a dark
    # fingertip to the end of the slit and can make it part of the contour.
    inside = cv2.morphologyEx(
        np.uint8(pink), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)
    )
    dark = (inside > 0) & (gray < 145) & (value < 190)
    opening = _fit_opening(c, pig, gray, dark)
    if opening is not None:
        return opening
    # Two pixel rows can be narrower than the 3 mm component cutoff.
    # Expand only the search contour, never the centroid samples.
    return _fit_opening(c, pig, gray, dark, expand=True)


def _fit_opening(c, pig, gray, dark, *, expand=False):
    outline = dark
    if expand:
        outline = cv2.dilate(np.uint8(dark), np.ones((3, 1), np.uint8))
    choices = []
    for a in components(c, outline, SLOT_TOP, 6, 1):
        if not (
            0.024 < a.l < 0.045
            and a.w < 0.012
            and a.l > 2.6 * a.w
            and np.linalg.norm(a.xy - pig.xy) < 0.086
        ):
            continue
        x, y, w, h = cv2.boundingRect(a.contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [a.contour - [x, y]], -1, 1, -1)
        rows, cols = np.nonzero(mask & dark[y : y + h, x : x + w])
        uv = np.column_stack((cols + x, rows + y))
        levels = gray[rows + y, cols + x]
        if np.median(levels) > 110:
            continue
        center = np.average(uv, axis=0, weights=200.0 - levels)
        xy = c.xy(center, SLOT_TOP)
        if a.l < 0.032:
            # A finger may cover just one end. Complete the missing length
            # from the visible end only when the other end is still dark.
            axis = np.array([np.sin(a.jaw), -np.cos(a.jaw)])
            ends = xy + np.array([[-1], [1]]) * (a.l / 2 + 0.004) * axis
            pixels = c.project(np.c_[ends, np.full(2, c.z + SLOT_TOP)])
            u, v = np.rint(pixels).astype(int).T
            if np.any((u < 0) | (v < 0) | (u >= gray.shape[1]) | (v >= gray.shape[0])):
                continue
            hidden = gray[v, u] < 145
            if hidden.sum() == 1:
                xy += (1 if hidden[1] else -1) * (0.034 - a.l) / 2 * axis
        cost = abs(a.l - 0.034) + 0.3 * np.linalg.norm(xy - pig.xy)
        choices.append((cost, replace(a, xy=xy)))
    if choices:
        return min(choices, key=lambda pair: pair[0])[1]


def _bank_mask(c, h, s, v):
    _, red, yellow = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB))
    pink = ((h < 16) | (h > 158)) & (s > 14) & (s < 145) & (red > 135)
    pink &= (v > 184) | ((v > 148) & (red > 149) & (yellow < 146))
    return pink


def _stand_center(delta, value, area):
    """Find a small bright rim and dark face together on relatively quiet wood."""
    # Neither the thin glint nor the shaded face always survives contour
    # filtering. Measure their joint contrast in a holder-sized window.
    size = (17, 13)
    energy = np.abs(delta)
    score = cv2.blur(energy, size) - cv2.blur(energy, (41, 39))
    # Keep the search away from the sharp edges of the black fingertips.
    clear = cv2.blur(np.float32(value < 38), (25, 23)) < 0.02
    light = cv2.blur(np.maximum(-delta - 14, 0), size)
    shade = cv2.blur(np.maximum(delta - 14, 0), size)
    valid = (area > 0) & clear & (light > 0.8) & (shade > 1.0)
    _, strength, _, uv = cv2.minMaxLoc(score, mask=np.uint8(valid))
    if strength > 7:
        return uv


def _scene(c):
    h, s, v, valid = channels(c)
    pink = _bank_mask(c, h, s, v)
    # The shaded side can merge with red wood. Use the bright shell for
    # the outline, retaining the full mask for the thin slot below.
    pigs = [
        a
        for a in components(c, pink & (v > 198), 0.108, 530, 7)
        if abs(a.xy[0]) < 0.49 and 0.048 < a.w < 0.238 and a.l < 0.28
    ]
    if not pigs:
        return
    pig = max(pigs, key=lambda a: a.w)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    interior = cv2.morphologyEx(
        np.uint8(pink), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)
    )
    slots = [
        a
        for a in components(c, (interior > 0) & (gray < 148), 0.108, 6, 1)
        if 0.016 < a.l < 0.064
        and a.w < 0.017
        and a.l > 2.2 * a.w
        and np.min(gray[a.contour[:, 0, 1], a.contour[:, 0, 0]]) < 103
        and np.linalg.norm(a.xy - pig.xy) < 0.063
    ]
    # The slot can be thinner than a head pixel. Use the bank as a
    # search seed only, and require a wrist confirmation in that case.
    slot = min(
        slots,
        key=lambda a: abs(a.l - 0.034) + np.linalg.norm(a.xy - pig.xy) * 0.3,
        default=replace(pig, jaw=pi / 2, quality=0.0),
    )
    opening = _head_slot(c, pig, pink, gray, v)
    if pig.xy[0] < 0 and opening is not None:
        # Wrist patches and the original approach use the 108 mm plane.
        # Keep the top-plane measurement separate from that search seed.
        uv = c.project([*opening.xy, c.z + SLOT_TOP])
        slot = replace(opening, xy=c.xy(uv, SCAN_PLANE))
    # Absolute brown includes the entire tabletop. Compare with the
    # surrounding wood *before* connecting the metal rim to its holder.
    delta = cv2.GaussianBlur(gray, (35, 35), 7).astype(float) - gray
    bronze = (h >= 5) & (h <= 40) & (s > 66) & (v > 58)
    coins = []
    for mask in (delta > 15, (delta > 9) & bronze, (delta < -14) & bronze):
        for a in components(c, mask & valid, 0.021, 7, 3):
            if not (
                abs(a.xy[0]) < 0.49
                and -0.28 < a.xy[1] < 0.15
                and cv2.pointPolygonTest(
                    pig.contour, cv2.minAreaRect(a.contour)[0], True
                )
                < -18
                and 0.011 < a.l < 0.065
                and a.w < 0.042
                and a.solid > 0.40
                and a.color[0] - a.color[2] > 32
            ):
                continue
            # Score the dark face and adjacent specular rim together.
            # Wood seams have little contrast and robot edges run into black.
            x, y, w, b = cv2.boundingRect(a.contour)
            roi = np.s_[max(0, y - 5) : y + b + 5, max(0, x - 5) : x + w + 5]
            strength = min(55, max(delta[roi].max(), -delta[roi].min()))
            cost = (
                abs(a.l - 0.032)
                + 0.013 * (a.l < 0.018)
                + 0.35 * abs(a.w - 0.015)
                + 0.06 * abs(a.xy[1] + 0.083)
                - 0.00065 * strength
                - 0.00012 * (a.color[0] - a.color[2])
                - 0.018 * a.solid
                + 0.06 * (v[roi].min() < 39)
                # A brown sliver beside the grey wrist can survive masking.
                + 0.025 * (np.mean(s[roi] < 50) > 0.20)
            )
            coins.append((cost, a))
    # The projected wrist mask can hide the entire stand. A small specular
    # rim is visible between the pads even when the contour search fails.
    # Compare local saturation to the surrounding wood to reject seams.
    seed = min(coins, key=lambda pair: pair[0])[1] if coins else None
    gold = (h >= 11) & (h < 36) & (v > 85)
    excess = np.maximum(s.astype(np.float32) - 160, 0) * gold
    peak = cv2.blur(excess, (11, 9)) - cv2.blur(excess, (39, 39))
    area = np.zeros_like(v)
    corners = [
        [x, y, c.z + 0.028]
        for x, y in ((-0.45, -0.26), (0.45, -0.26), (0.45, 0.10), (-0.45, 0.10))
    ]
    cv2.fillConvexPoly(area, np.rint(c.project(corners)).astype(np.int32), 1)
    cv2.drawContours(area, [pig.contour], -1, 0, -1)
    cv2.drawContours(area, [pig.contour], -1, 0, 36)
    area[cv2.dilate(delta, np.ones((13, 13), np.uint8)) < 22] = 0
    _, strength, _, uv = cv2.minMaxLoc(peak, mask=area)
    # Keep glints beside the shaded lower half of the bank out of the search.
    cv2.drawContours(area, [pig.contour], -1, 0, 64)
    stand = _stand_center(delta, v, area)
    if stand is not None:
        xy = c.xy(stand, 0.021)
        if seed is None or np.linalg.norm(seed.xy - xy) > 0.012:
            seed = replace(pig, xy=xy, l=0.030, w=0.018, jaw=pi / 2)
    elif strength > 7:
        xy = c.xy(uv, 0.028)
        if seed is None or np.linalg.norm(seed.xy - xy) > 0.04:
            seed = replace(pig, xy=xy, l=0.030, w=0.018, jaw=pi / 2)
    if seed is not None:
        return seed, slot, opening


def coin_scene(c):
    """Return the coin and the wrist search seed."""
    scene = _scene(c)
    if scene:
        return scene[:2]


def _stripe(contour):
    """Fit the midline of a thin strip without letting a glint steer its box."""
    pixels = contour[:, 0].astype(float)
    u, v, x, y = cv2.fitLine(contour, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    axis = np.array([u, v])
    normal = np.array([-v, u])
    along = (pixels - [x, y]) @ axis
    middle = (along.min() + along.max()) / 2
    across = (pixels - [x, y]) @ normal
    # Opposing contour samples have equal weight even on a split highlight.
    lo, hi = np.percentile(across, [10, 90])
    center = [x, y] + middle * axis + (lo + hi) / 2 * normal
    return center, np.arctan2(u, v)


def _partial_blade(coin, mask):
    """A short highlight can update lateral position, but cannot set yaw."""
    rows, cols = np.nonzero(mask)
    pixels = np.column_stack((cols, rows)) - len(mask) // 2
    normal = np.array([np.cos(coin.jaw), -np.sin(coin.jaw)])
    along = pixels @ [-normal[1], normal[0]]
    across = pixels @ normal
    near = (abs(along) < 23) & (abs(across) < 9)
    if near.sum() < 12 or np.ptp(along[near]) < 6:
        return
    lo, hi = np.percentile(across[near], [5, 95])
    if hi - lo <= 7:
        delta = (lo + hi) / 3000 * normal * [1, -1]
        return replace(coin, xy=coin.xy + delta)


def edge_pose(c, coin, side="left", *, reacquire=False, tracked=False):
    """Localize the narrow upper edge, excluding the holder below it."""
    patch, valid = c.wrist_metric_patch(side, coin.xy, 0.028, 0.042, 1500, True)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    metal = (h >= 5) & (h < 40) & (s > 76) & (v > 74)
    # A bronze face may be darker than the wood. Measure saturation
    # relative to the visible background instead of thresholding gold alone.
    if np.count_nonzero(valid) < 250:
        return coin
    saturated = metal & (s.astype(float) > np.median(s[valid > 0]) + 23)
    # The wood can have the same hue as the rim. Keep a second mask
    # for gold brighter than its immediate surroundings.
    bright = gray.astype(float) - cv2.GaussianBlur(gray, (21, 21), 5) > 12
    edges = cv2.Canny(gray, 32, 83)
    visible = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    # Both a broad holder and a short glint can put the head seed nearer
    # the dark lip. Look for a full rim, including a shaded continuation
    # of the highlight. An empty grasp requires fresh metal evidence.
    gold = metal & (h >= 12) & (s > 110) & (v > 140) & (patch[:, :, 1] > 99)
    shaded = gold | (saturated & (v > 125))
    masks = [(gold, 0), (shaded, 0)]
    if not reacquire:
        masks.extend(
            ((saturated, 0), (metal, 0), (metal & bright, 0.001), (edges > 0, 0.006))
        )
    choices = []
    for mask, penalty in masks:
        if mask is saturated and tracked:
            # A dark lip alone cannot confirm the deeper pinch. Retain
            # the first view if neither gold mask nor a partial rim fits.
            return _partial_blade(coin, gold & visible) or coin
        binary = cv2.morphologyEx(
            np.uint8(mask & visible), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        for t in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            xy, (w, h0), theta = cv2.minAreaRect(t)
            shift = (np.array(xy) - len(patch) // 2) * [1 / 1500, -1 / 1500]
            if not (
                23 < max(w, h0) < 59
                and 1 <= min(w, h0) < 17
                and max(w, h0) > 2.7 * min(w, h0)
                and np.linalg.norm(shift) < 0.023
            ):
                continue
            if mask is gold or mask is shaded:
                if max(w, h0) < 30 or min(w, h0) > 11 or max(w, h0) > 54:
                    continue
                region = np.zeros_like(binary)
                cv2.drawContours(region, [t], -1, 1, -1)
                if np.count_nonzero(gold & visible & (region > 0)) < 16:
                    continue
                center, jaw = _stripe(t)
                shift = (center - len(patch) // 2) * [1 / 1500, -1 / 1500]
            else:
                jaw = -np.deg2rad(theta) + (pi / 2 if w > h0 else 0)
            choices.append(
                (
                    penalty
                    + 0.42 * np.linalg.norm(shift)
                    + abs(max(w, h0) - 43) / 1800
                    + abs(min(w, h0) - 5) / 3500,
                    replace(coin, xy=coin.xy + shift, jaw=unwrap(jaw, pi / 2, pi)),
                )
            )
        if choices and (mask is gold or mask is shaded):
            break
    return min(choices, key=lambda p: p[0])[1] if choices else coin


def _holder_pose(c, side, disk):
    """Fit the straight outer rails below the curved reflective rim."""
    patch, valid = c.wrist_metric_patch(side, disk.xy, 0.009, 0.055, 2000, True)
    _, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    near = cv2.erode(valid, np.ones((7, 7), np.uint8)) > 0
    silver = np.uint8((s < 70) & (v > 90) & near)
    rails = cv2.morphologyEx(silver, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for t in cv2.findContours(rails, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        xy, (w, b), theta = cv2.minAreaRect(t)
        # In this plane the U-shaped silver frame is 30 by 11 mm.
        # Joining it to the dark face can extend it by almost a radius.
        if not (
            56 < max(w, b) < 65 and 18 < min(w, b) < 25 and cv2.contourArea(t) > 180
        ):
            continue
        shift = (np.array(xy) - len(patch) // 2) * [0.0005, -0.0005]
        if np.linalg.norm(shift) < 0.036:
            jaw = -np.deg2rad(theta) + (pi / 2 if w > b else 0)
            return replace(disk, xy=disk.xy + shift, jaw=unwrap(jaw, pi / 2, pi))


def _grip_center(rail, rim):
    """Use the rails for yaw and the visible top edge to detect a leaning coin."""
    normal = np.array([np.cos(rail.jaw), np.sin(rail.jaw)])
    offset = (rim.xy - rail.xy) @ normal
    if (
        abs(unwrap(rim.jaw, rail.jaw, pi) - rail.jaw) < 0.14
        and 0.0013 < abs(offset) < 0.0045
    ):
        # The pad grips between the rail and the rim. Keep the longitudinal
        # center of the holder even if only one end of the rim is bright.
        return replace(rail, xy=rail.xy + 0.5 * offset * normal)
    return rail


def slot_pose(c, side, slot, *, measured=False):
    patch, valid = c.wrist_metric_patch(side, slot.xy, 0.108, 0.055, 1000, True)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # A fingertip touching the slot can merge with the opening. Keep the
    # narrow dark run between two bright banks, even when one end is hidden.
    dark = (gray < 130) & (valid > 0)
    interior = cv2.morphologyEx(
        np.uint8((gray >= 130) & (valid > 0)),
        cv2.MORPH_CLOSE,
        np.ones((11, 11), np.uint8),
    )
    choices = []
    for mask in (dark, dark & (interior > 0)):
        for t in cv2.findContours(
            np.uint8(mask), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            xy, (w, h), theta = cv2.minAreaRect(t)
            length = max(w, h)
            if not (
                17 < length < 53 and 0.8 < min(w, h) < 12 and length > 2.6 * min(w, h)
            ):
                continue
            jaw = -np.deg2rad(theta) + (pi / 2 if w > h else 0)
            center = np.array(xy)
            if length >= 32 and len(t) >= 12:
                center, jaw = _stripe(t)
            if length < 32:
                axis = np.array([np.sin(jaw), np.cos(jaw)])
                ends = center + np.array([[-1], [1]]) * (length / 2 + 3) * axis
                x, y = np.rint(ends).astype(int).clip(0, len(gray) - 1).T
                hidden = (valid[y, x] == 0) | (gray[y, x] < 130)
                if hidden.sum() == 1:
                    center += (1 if hidden[1] else -1) * (34 - length) / 2 * axis
            d = (center - len(patch) // 2) * [0.001, -0.001]
            if np.linalg.norm(d) < (0.036 if slot.quality == 0 else 0.019):
                choices.append(
                    (
                        abs(length - 34) + 500 * np.linalg.norm(d),
                        slot.xy + d,
                        unwrap(jaw, slot.jaw, pi),
                    )
                )
    if choices:
        return min(choices, key=lambda a: a[0])[1:]
    if measured or slot.quality == 0:
        return None
    return slot.xy, slot.jaw


def pickup(c, coin, initial, side="left"):
    """Stay on the coin centerline from first contact through extraction."""
    path = []
    for z in (0.096, CAUTIOUS_Z, 0.145):
        q = down(c, side, coin.xy, z, coin.jaw, initial)
        if q is None:
            return
        path.append(q)
        initial = q
    return path


def direct_slot(c, dst, jaw, initial, side="left", height=0.108):
    """Reach along the slot so the jaw normal stays horizontal even at tilt."""
    axis = unwrap(jaw - pi / 2, 0 if side == "left" else pi, pi)
    for pitch in (pi / 2, 1.1, 0.8, 0.55, 0.39, 0.23, 0.13):
        for flip in (0, pi):
            # On shallow reaches a rolled-over wrist camera would hang
            # below the coin and hit the bank before the rim enters.
            if flip and pitch < 0.8:
                continue
            frame = R_side(axis, pitch, flip)
            path = []
            prev = initial
            # Allow for the fingertip below the grasp center as it tilts.
            depth = height + 0.007 * np.sin(pitch) + 0.012 * np.cos(pitch)
            for z in (height + 0.068, height + 0.034, depth):
                q = solve_ik(c.robot[side], [*dst, c.z + z], frame, iterations=0)
                if q is None or abs(q[5] - prev[5]) > pi:
                    break
                path.append(q)
                prev = q
            if len(path) == 3:
                return path


def handoff(c, coin, dst, jaw, initial, side="left", height=0.108):
    # The first hand pinches the top edge. The second hand takes the
    # exposed lower half horizontally, then pivot about the coin normal.
    left, right = side, "right" if side == "left" else "left"
    sign = 1 if side == "left" else -1
    pick = pickup(c, coin, initial[left], left)
    if pick is None:
        return
    for x in (-0.026, 0.018, 0.055):
        meet = np.array([sign * x, -0.198])
        offer = down(c, left, meet, 0.151, pi / 2, pick[-1])
        if offer is None:
            continue
        for pitch in (0.06, 0.28, 0.5):
            frame = R_side(pi if sign == 1 else 0, pitch)
            pre = np.r_[meet + [sign * 0.073, 0], c.z + 0.132]
            grasp = np.r_[meet + [sign * 0.006, 0], c.z + 0.132]
            qs = [
                solve_ik(c.robot[right], p, frame, iterations=0) for p in [pre, grasp]
            ]
            if any(q is None for q in qs):
                continue
            local = frame.T @ [-sign * 0.006, 0, 0.008]
            for dz in (0.079, 0.030, 0.005, 0.071):
                q = down(c, right, dst, height + dz, jaw, qs[-1])
                if q is None:
                    break
                R = chain(q, c.robot[right])[-1][1]
                p = np.r_[dst, c.z + height + dz] - R @ local
                q = solve_ik(c.robot[right], p, R, iterations=0)
                if q is None:
                    break
                qs.append(q)
            if len(qs) == 6:
                return [*pick, offer], qs


def _slot_3d(first, second, side, slot, opening=None):
    """Intersect two measured rays. A head-only seed has no parallax."""
    a = slot_pose(first, side, slot, measured=True)
    b = slot_pose(second, side, slot, measured=True)
    if a is None or b is None:
        hit = a or b
        if hit is None:
            seed = slot_pose(second, side, slot)
            return (*seed, SCAN_PLANE) if seed else None
        # One wrist can be occluded. Use the head ray as the other view
        # instead of treating a patch on the search plane as a 3D hit.
        if opening is None:
            return (*hit, SCAN_PLANE)
        p, q = first, (first if a else second).wrists[side]
        uv = p.project([*opening.xy, p.z + SLOT_TOP])
        a, b = (p.xy(uv, SCAN_PLANE), opening.jaw), hit
    else:
        p, q = first.wrists[side], second.wrists[side]
    if (
        np.linalg.norm(p.org - q.org) > 0.035
        and abs(unwrap(a[1], b[1], pi) - b[1]) < 0.09
    ):
        u = p.project([*a[0], p.z + SCAN_PLANE])
        v = q.project([*b[0], q.z + SCAN_PLANE])
        xyz = p.triangulate(u, q, v)
        if xyz is not None and 0.086 < xyz[2] - first.z < 0.135:
            error = max(
                np.linalg.norm(p.project(xyz) - u), np.linalg.norm(q.project(xyz) - v)
            )
            if error < 2:
                return xyz[:2], (unwrap(a[1], b[1], pi) + b[1]) / 2, xyz[2] - first.z
    return (*b, SCAN_PLANE)


def _slot_lips(c, side, center, jaw, height):
    """Fit the entire opening at the measured height, including antialiased edges."""
    rgb, valid = c.wrist_metric_patch(side, center, height, 0.034, 2000, True)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Require pink on both long sides. A shadow or a jaw covering an
    # endpoint is useful for the coarse search but cannot refine its center.
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    pink = ((h < 15) | (h > 158)) & (s > 12) & (v > 145) & (valid > 0)
    dark = (gray < 130) & (valid > 0)
    for contour in cv2.findContours(
        np.uint8(dark), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]:
        _, size, _ = cv2.minAreaRect(contour)
        if not (56 < max(size) < 82 and 4 < min(size) < 18):
            continue
        mask = np.zeros_like(valid)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        y, x = np.nonzero(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
        points = (np.c_[x, y] - len(gray) // 2) * [0.0005, -0.0005]
        weight = np.clip(172.0 - gray[y, x], 0, 110)
        mid = np.average(points, axis=0, weights=weight)
        cov = ((points - mid).T * weight) @ (points - mid)
        normal = np.linalg.eigh(cov)[1][:, 0]
        angle = unwrap(np.arctan2(normal[1], normal[0]), jaw, pi)
        if abs(angle - jaw) > 0.14 or np.linalg.norm(mid) > 0.012:
            continue
        axis = np.array([normal[1], -normal[0]])
        flanks = mid + np.linspace(-0.014, 0.014, 15)[:, None] * axis
        uv = np.vstack([flanks + sign * 0.006 * normal for sign in (-1, 1)])
        u, v = np.rint(len(gray) // 2 + uv * [2000, -2000]).astype(int).T
        if np.all(pink[v, u].reshape(2, -1).mean(axis=1) > 0.8):
            return center + mid, angle


def _fine_slot(first, second, side, dst, jaw, height):
    # A measurement on the 108 mm search plane still has parallax.
    # Rewarp both original RGBs instead of copying the head's XY bias.
    plane = SLOT_TOP if height == SCAN_PLANE else height
    hits = [
        hit
        for view in (first, second)
        if (hit := _slot_lips(view, side, dst, jaw, plane)) is not None
    ]
    if not hits:
        return
    if len(hits) == 2 and (
        np.linalg.norm(hits[0][0] - hits[1][0]) > 0.002
        or abs(hits[0][1] - hits[1][1]) > np.deg2rad(4)
    ):
        return
    centers, angles = zip(*hits)
    return np.mean(centers, axis=0), float(np.mean(angles)), plane


def _rim_visible(c, side):
    # A thin disk can compress to an almost closed reading. Look for
    # exposed metal immediately beyond the fingertips in the raw wrist.
    view = c.wrists[side]
    p, r = pose(c.state, side)
    u, v = np.rint(view.project(p + TIP * r[:, 0])).astype(int)
    if not (0 <= u < view.rgb.shape[1] and 0 <= v < view.rgb.shape[0]):
        return False
    patch = view.rgb[max(0, v - 80) : v + 16, max(0, u - 28) : u + 29]
    h, s, b = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    return np.count_nonzero((h >= 11) & (h <= 36) & (s > 162) & (b > 165)) > 18


def _fits(agent, steps):
    """Count interpolation, fresh observations and the mandatory return home."""
    hold = agent.hold.copy()
    frames = agent.frames
    for step in [*steps, reset(agent)]:
        if step is None:
            frames += 8 - frames % 8
        else:
            frames += sum(1 for _ in interpolate(hold, step))
    return frames <= STEP_LIMIT


def _above_opening(c, opening):
    # At shallow reach the slot can be below the wrist's field of view
    # after withdrawal. Check for a disk over the previously seen slit.
    if opening is None:
        return
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    gold = (h >= 10) & (h < 37) & (s > 145) & (v > 85)
    pink = ((h < 10) | (h > 162)) & (v > 145) & (s < 150)
    candidates = []
    for a in components(c, gold, SLOT_TOP + 0.020, 8, 1):
        delta = a.xy - opening.xy
        distance = np.linalg.norm(delta)
        # A tilted face projected onto the rim plane can span more than
        # 35 mm. Keep the wider tolerance for compact disks only.
        if not (0.010 < a.l < 0.039 and distance < 0.042):
            continue
        if a.l >= 0.035 and (a.w < 0.016 or a.solid < 0.80):
            continue
        x, y, w, b = cv2.boundingRect(a.contour)
        around = pink[max(0, y - 6) : y + b + 6, max(0, x - 6) : x + w + 6]
        if around.mean() <= 0.45:
            continue
        if distance > 0.011:
            # A disk beside the slit exposes a broad face lower on the
            # back. Reject thin reflections and project nearer the bank.
            if a.w < 0.012 or a.solid < 0.70:
                continue
            uv = c.project([*a.xy, c.z + SLOT_TOP + 0.020])
            delta = c.xy(uv, SLOT_TOP + 0.010) - opening.xy
            if np.linalg.norm(delta) > 0.040:
                continue
        candidates.append((distance, delta))
    if candidates:
        return opening.xy, min(candidates, key=lambda pair: pair[0])[1]


def _wrist_metal(c, side, dst, height):
    patch, valid = c.wrist_metric_patch(side, dst, height, 0.032, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    pink = ((h < 10) | (h > 162)) & (v > 145) & (s < 150) & (valid > 0)
    if pink.sum() < 300:
        return
    gold = (h >= 10) & (h < 37) & (s > 130) & (v > 105) & (valid > 0)
    for t in cv2.findContours(
        np.uint8(gold), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        center, (w, b), theta = cv2.minAreaRect(t)
        normal = -np.deg2rad(theta) + (pi / 2 if w > b else 0)
        delta = (np.array(center) - len(patch) // 2) * [0.001, -0.001]
        yield delta, normal, max(w, b), min(w, b), cv2.contourArea(t)


def _protruding(c, side, dst, height, jaw, opening):
    """Return the slit center and residual disk offset after withdrawal."""
    for delta, normal, length, width, _ in _wrist_metal(c, side, dst, height):
        if 9 < length < 35 and width < 7 and np.linalg.norm(delta) < 0.009:
            if abs(unwrap(normal, jaw, pi) - jaw) < 0.14:
                return dst, delta
            return  # A clearly crosswise edge vetoes an ambiguous head view.
    # Pink at the edge of the patch does not imply the slit is visible.
    hit = _above_opening(c, opening)
    if hit is not None:
        return hit
    # The unloaded wrist can see a broad face while the extended arm
    # hides the slit from the head. Require it directly over the opening.
    other = "right" if side == "left" else "left"
    center = opening.xy if opening is not None else dst
    for delta, _, length, width, area in _wrist_metal(
        c, other, center, max(height, SLOT_TOP)
    ):
        if (
            12 < width <= length < 36
            and area > 0.55 * length * width
            and np.linalg.norm(delta) < 0.011
        ):
            return center, delta


def _tap_steps(agent, side, center, delta, jaw, height):
    # The delivering arm can be almost horizontal at full extension.
    # Withdraw it as the nearby arm moves to a vertical stand-off.
    other = "right" if side == "left" else "left"
    steps = []
    prev = agent.hold[other + "_arm_joint_state"]
    normal = np.array([np.cos(jaw), np.sin(jaw)])
    axis = np.array([normal[1], -normal[0]])
    # The ends of the pads extend 7 mm beyond the grasp center.
    contact = max(SLOT_TOP, height) + 0.006
    high = contact + 0.055
    offset = np.linalg.norm(delta)
    displaced = offset > 0.011
    start = center + delta * (1 + 0.010 / offset) if displaced else center
    targets = [("close above rim", start, high, 2, 1)]
    if displaced:
        targets.append(("beside rim", start, contact + 0.006, 1, 7))
        targets.append(("guide rim", center, contact + 0.006, 1, 7))
    # Slow the final 6 mm separately. Only the centered stroke goes
    # deeper than the old press, never the offset taps on the bank.
    targets.append(("press rim", center, contact + 0.003, 1, 3 if displaced else 9))
    targets.append(("seat rim", center, contact - 0.003, 2, 5))
    point = center
    for shift in (0.003 * axis, -0.003 * axis, 0.002 * normal, -0.002 * normal):
        # Break contact before changing the point of application.
        targets.append(("lift tip", point, contact + 0.006, 0, 2))
        point = center + shift
        targets.append(("offset tip", point, contact + 0.006, 0, 1))
        targets.append(("tap rim", point, contact, 1, 2))
    targets.append(("clear", point, high, 0, 6))
    for label, xy, z, stay, minimum in targets:
        q = down(agent.camera, other, xy, z, jaw, prev)
        if q is None or abs(q[5] - prev[5]) > pi / 2:
            return
        steps.append(move(label, other, q, 0, stay=stay, minimum=minimum))
        prev = q
    steps[0].goals.update(reset(agent, [side]).goals)
    return steps


def _settle(agent, side, dst, height, jaw, high, low, opening=None):
    """Recheck after release and reserve the full return before contact."""
    yield None
    hit = _protruding(agent.camera, side, dst, height, jaw, opening)
    if hit is None:
        return
    center, delta = hit
    taps = _tap_steps(agent, side, center, delta, jaw, height)
    if taps and _fits(agent, taps):
        yield from taps
        return
    # Keep the centered stroke even if there is no time for offset taps.
    if taps:
        end = next(i for i, step in enumerate(taps) if step.label == "lift tip")
        short = [*taps[: end + 1], taps[-1]]
        if _fits(agent, short):
            yield from short
            return
    # The carrying arm alone cannot guide a displaced disk.
    if np.linalg.norm(delta) > 0.011:
        return
    steps = [
        move("close above rim", side, high, 0, stay=3),
        move("press rim", side, low, 0, 0.039, 3, 9),
        move("clear", side, high, 1, 0.056),
    ]
    if _fits(agent, steps):
        yield from steps


def _right_drop(dst, jaw, opening):
    """Correct along the slot only, preserving wrist alignment across it."""
    if opening is None or opening.xy[0] >= 0:
        return dst
    yaw = unwrap(jaw - pi / 2, 0, pi)
    if abs(unwrap(opening.jaw, jaw, pi) - jaw) > 0.12 or abs(yaw) > pi / 4:
        return dst
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    # Raising the head plane shifts the estimate in Y too. Use only
    # the longitudinal component and allow 2.5 mm for the tilted carry.
    # Subtract any advance already measured by the wrist before clipping.
    advance = (opening.xy - dst) @ axis + 0.0025
    return dst + np.clip(advance, 0, 0.011) * axis


def _refresh_slot(c, opening, dst, jaw):
    """Recheck the head view at lift, before the carrying arm hides the bank."""
    if opening is None:
        return dst, jaw, opening
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    pink = _bank_mask(c, h, s, v)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    live = _head_slot(c, opening, pink, gray, v)
    if live is None:
        return dst, jaw, opening
    # Difference two head measurements on the same plane. This preserves
    # the wrist parallax correction even if the assumed top height is off.
    delta = live.xy - opening.xy
    turn = unwrap(live.jaw, opening.jaw, pi) - opening.jaw
    if (
        np.linalg.norm(delta) > 0.012
        or abs(turn) > 0.15
        or abs(live.l - opening.l) > 0.004
    ):
        return dst, jaw, opening
    if np.linalg.norm(delta) < 0.0008 and abs(turn) < 0.035:
        return dst, jaw, opening
    return dst + delta, jaw + turn, live


def _delivery(side, path):
    high, align, low = path
    return [
        move("over slot", side, high, 0, 0.052, 3),
        move("align", side, align, 0, 0.035, 2, 6),
        move("insert", side, low, 0, 0.024, 4, 9),
        move("release", side, low, 0.51, stay=5),
        move("clear", side, high, 1, 0.043),
    ]


def _pitched_slot(c, side, dst, jaw, initial, height):
    """Keep the disk centered as the wrist leans along a measured slit."""
    axis = unwrap(jaw - pi / 2, 0 if side == "left" else pi, pi)
    base = c.robot[side]
    # The disk projects forward of the pad center when tipped for reach.
    # Solve the last two poses together so the pitch is fixed at contact.
    for pitch in (0.55, 0.46, 0.41, 0.36, 0.31, 0.26, 0.21, 0.16):
        frame = R_side(axis, pitch)
        aim = dst - 0.0085 * frame[:2, 0]
        floor = 0.007 * np.sin(pitch) + 0.012 * np.cos(pitch)
        low, align = [
            solve_ik(base, [*aim, c.z + height + dz], frame, iterations=0)
            for dz in (floor, 0.034)
        ]
        if low is None or align is None:
            continue
        # At the highest waypoint extension can limit the pitch. Leave
        # the tilt change above the rim and preserve the same roll branch.
        for angle in np.arange(pitch, 0.06, -0.04):
            high = solve_ik(
                base, [*aim, c.z + height + 0.068], R_side(axis, angle), iterations=0
            )
            if (
                high is not None
                and abs(high[5] - initial[5]) < pi
                and abs(align[5] - high[5]) < pi / 2
            ):
                return [high, align, low]


def _blocked(c, side, target):
    # No force channel. Only interpret a small positive vertical tracking
    # error after settling at the slit as possible contact.
    p, r = pose(c.state, side)
    error = p + TIP * r[:, 0] - target
    return np.linalg.norm(error[:2]) < 0.010 and 0.0012 < error[2] < 0.015


def _deliver(agent, side, steps, refined=False):
    """Keep the pinch through a bounded search, stopping as soon as seated."""
    over, align, insert, release, clear = steps
    approach = [over, align, replace(insert, stay=1), None]
    if not _fits(agent, [*approach, release, clear, None]):
        yield from steps
        return
    yield from approach
    low, _ = insert.goals[side]
    base = agent.camera.robot[side]
    p, frame = chain(low, base)[-1]
    center = p + TIP * frame[:, 0]
    target = center
    for shift, duration in ((0.0015, 4), (-0.0015, 6), (0, 4)):
        if not _blocked(agent.camera, side, target):
            break
        target = center + shift * frame[:, 1] - [0, 0, 0.003]
        q = solve_ik(base, target, frame, low, iterations=0)
        if q is None:
            break
        slide = move("dither", side, q, 0, minimum=duration, stay=1)
        opened = replace(release, goals={side: (q, 0.51)})
        if not _fits(agent, [slide, None, opened, clear, None]):
            break
        yield slide
        yield None
        release = opened
    if refined and release is steps[3]:
        # On a free approach the coin can still rest just inside the throat.
        # Keep the pinch closed through the last 3.5 mm. The blocked path
        # has already made its own depth correction and must not stack it.
        p, r = pose(agent.camera.state, side)
        error = p + TIP * r[:, 0] - center
        if np.linalg.norm(error) < 0.0015 and r[:, 1] @ frame[:, 1] > 0.999:
            q = solve_ik(base, center - [0, 0, 0.0035], frame, low, iterations=0)
            if q is not None:
                press = move("seat coin", side, q, 0, minimum=5, stay=2)
                opened = replace(release, goals={side: (q, 0.51)})
                if _fits(agent, [press, opened, clear, None]):
                    yield press
                    release = opened
    yield release
    yield clear


def _descent(c, side, disk, path, grip_z):
    """Complete lateral and roll corrections above the rim, then descend."""
    base = c.robot[side]
    frame = chain(path[1], base)[-1][1]
    # If the wrist must lean to reach, lean along the rim so both pads
    # meet the coin at the same height. Preserve the roll branch from down().
    axis = np.arctan2(frame[1, 1], frame[0, 1]) - pi / 2
    sign = 1 if frame[:2, 0] @ [np.cos(axis), np.sin(axis)] >= 0 else -1
    tilt = np.arccos(np.clip(-frame[2, 0], -1, 1))
    # Joint interpolation between endpoints bows sideways. Solve each
    # command in the contact region with a single, fixed orientation.
    pregrip = max(0.022, grip_z)
    heights = (0.058, 0.055, 0.050, 0.043, 0.035, 0.027, pregrip, grip_z)
    for angle in np.arange(tilt, 0.68, 0.045):
        rotation = R_side(axis, pi / 2 - sign * angle)
        prev = path[0]
        descent = []
        for z in heights:
            q = solve_ik(base, [*disk.xy, c.z + z], rotation, prev, iterations=0)
            if q is None:
                break
            descent.append(q)
            prev = q
        else:
            return descent
    # For an extreme reach across the rim retain the radial approach.
    descent = []
    prev = path[0]
    for z in heights:
        prev = down(c, side, disk.xy, z, disk.jaw, prev)
        if prev is None:
            return
        descent.append(prev)
    return descent


def _grasp_steps(c, side, disk, path, *, confirmed=True, gentle=False):
    # Leave room above the silver rails as the jaws close on the disk.
    grip_z = 0.025 if gentle else PICK_Z if confirmed else CAUTIOUS_Z
    descent = _descent(c, side, disk, path, grip_z)
    near = down(c, side, disk.xy, 0.046, disk.jaw, path[0])
    if descent is None or near is None or abs(descent[-1][5] - near[5]) > pi / 2:
        return
    lift = [near, path[0], path[2]]
    if confirmed:
        # Keep the clamping normal horizontal during extraction too.
        # At long reach the radial IK otherwise lifts one pad first.
        grip = chain(descent[-1], c.robot[side])[-1][1]
        yaw = np.arctan2(grip[1, 1], grip[0, 1]) - pi / 2
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        tilt = np.arctan2(grip[:2, 0] @ axis, -grip[2, 0])
        sign = 1 if (disk.xy - c.robot[side][0][:2]) @ axis >= 0 else -1
        for index, z in enumerate((0.046, 0.096, 0.145)):
            for extra in np.arange(0, 0.72, 0.03):
                angle = tilt + sign * extra
                frame = R_side(yaw, pi / 2 - angle)
                q = solve_ik(
                    c.robot[side], [*disk.xy, c.z + z], frame, descent[-1], iterations=0
                )
                if q is not None:
                    lift[index] = q
                    tilt = angle
                    break
    # Slow the last 11 mm independently of travel across the empty gap.
    # Keep the original longer dwell on the shallow, unconfirmed grasp.
    if not confirmed:
        close = [move("pinch", side, descent[-1], 0, stay=4, minimum=9)]
    else:
        close = [
            move("narrow gap", side, descent[-1], 0.125, minimum=5),
            move(
                "pinch",
                side,
                descent[-1],
                0,
                stay=2 if gentle else 3,
                minimum=8 if gentle else 5,
            ),
        ]
    if gentle:
        # Slow the final few millimetres as the pads touch the rim.
        close.insert(1, move("approach rim", side, descent[-1], 0.060, minimum=7))
    return [
        move("line up coin", side, descent[0], PICK_OPEN, 0.055, minimum=5),
        *(move("approach coin", side, q, PICK_OPEN) for q in descent[1:-1]),
        move("edge", side, descent[-1], PICK_OPEN, stay=2),
        *close,
        move("extract", side, lift[0], 0, 0.022, 2, 14 if gentle else 9),
        move("extract", side, lift[1], 0, 0.032, minimum=10),
        move("lift coin", side, lift[2], 0, 0.035, 3, 10),
        None,
    ]


def _flat_coin(c, side, holder):
    """Look for a broad disk on the table, outside the standing holder."""
    patch, valid = c.wrist_metric_patch(side, holder, 0.003, 0.105, 1000, True)
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    gold = (h >= 15) & (h < 37) & (s > 60) & (v > 95) & (valid > 0)
    mask = cv2.morphologyEx(np.uint8(gold), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    choices = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if len(t) < 5 or cv2.contourArea(t) < 220:
            continue
        center, (a, b), _ = cv2.fitEllipse(t)
        d = (np.array(center) - len(patch) // 2) * [0.001, -0.001]
        if (
            20 < min(a, b) <= max(a, b) < 39
            and min(a, b) > 0.72 * max(a, b)
            and cv2.contourArea(t) > 0.55 * a * b
            and 0.021 < np.linalg.norm(d) < 0.095
        ):
            choices.append((abs(a - 29) + abs(b - 29), holder + d))
    if choices:
        return min(choices, key=lambda pair: pair[0])[1]

    # A long spill can leave the wrist frustum. In head RGB the metal can
    # be dark bronze and only a few pixels across. Require a convex face.
    h, s, v, visible = channels(c)
    gold = (h >= 13) & (h < 37) & (s > 70) & (v > 76) & visible
    for disk in components(c, gold, 0.003, 9, 3):
        if (
            0.019 < disk.w <= disk.l < 0.042
            and disk.w > 0.67 * disk.l
            and disk.solid > 0.82
            and 0.023 < np.linalg.norm(disk.xy - holder) < 0.115
        ):
            choices.append((abs(disk.l - 0.03) + abs(disk.w - 0.03), disk.xy))
    if choices:
        return min(choices, key=lambda pair: pair[0])[1]


def _lifted(agent, side, holder, commanded=0):
    gap = agent.aperture(side)
    if gap > commanded + 0.003:
        return True
    # A yellow disk in the background of the wrist can also pass the
    # raw rim check. Veto it when it resolves to a separate table face.
    c = agent.camera
    return _rim_visible(c, side) and _flat_coin(c, side, holder) is None


def _scrape(c, side, holder, xy, prev, over_slot):
    """Keep both pad edges level from the table through the retry lift."""
    away = (xy - holder) / np.linalg.norm(xy - holder)
    base = c.robot[side]
    radial = xy - base[0][:2]
    az = np.arctan2(radial[1], radial[0])
    # A flat disk admits any bearing. Split the difference between
    # avoiding the stand and leaning radially for a long reach.
    axis = (az + unwrap(np.arctan2(away[1], away[0]), az, pi)) / 2
    along = np.array([np.cos(axis), np.sin(axis)])
    across = np.array([along[1], -along[0]])
    # Choose one reachable frame at full lift. A tilted pad touches at
    # its lower corner, 7 mm past the TCP and 12 mm off the tool axis.
    for tilt in np.arange(0, 0.68, 0.045):
        sn, cs = np.sin(tilt), np.cos(tilt)
        floor = 0.007 * cs + 0.012 * sn + 0.0004
        bias = (0.012 * cs - 0.007 * sn) * along if tilt else np.zeros(2)
        point = xy + 0.007 * away + bias
        options = []
        for roll in (0, pi):
            frame = R_side(axis, pi / 2 - tilt, roll)
            q = solve_ik(base, [*point, c.z + 0.145], frame, iterations=0)
            if q is not None and abs(q[5] - prev[5]) < pi:
                options.append((abs(q[5] - over_slot[5]), frame))
        if options:
            _, frame = min(options, key=lambda pair: pair[0])
            break
    else:
        return
    edge = point - 0.003 * away + 0.003 * across
    targets = [
        ("over disk", xy, 0.055, 0.58, 6, 0),
        ("straddle disk", xy, floor + 0.005, 0.53, 6, 0),
        ("catch edge", edge, floor, 0.40, 4, 0),
        ("scrape", point, floor, 0.19, 5, 0),
        ("pinch", point, floor, 0, 6, 16),
    ]
    # Joint interpolation bows outward near full extension. Ease in
    # Cartesian height instead, keeping the loaded wrist fixed.
    for t in np.linspace(0, 1, 24)[1:-1]:
        z = floor + (0.145 - floor) * t * t * (3 - 2 * t)
        targets.append(("extract", point, z, 0, 1, 0))
    targets.append(("lift coin", point, 0.145, 0, 1, 2))
    steps = []
    for label, target, z, gap, n, stay in targets:
        q = solve_ik(base, [*target, c.z + z], frame, iterations=0)
        if q is None or abs(q[5] - prev[5]) > pi:
            return
        steps.append(move(label, side, q, gap, minimum=n, stay=stay))
        prev = q
    return [*steps, None]


def _retry(agent, side, previous, delivery):
    yield None
    c = agent.camera
    over_slot, _ = delivery[0].goals[side]
    flat = _flat_coin(c, side, previous.xy)
    if flat is not None:
        steps = _scrape(c, side, previous.xy, flat, agent.joints(side), over_slot)
        delivery[0].minimum = 24
    else:
        disk = edge_pose(c, previous, side, reacquire=True)
        if disk is previous:
            return False
        path = pickup(c, disk, agent.joints(side), side)
        steps = _grasp_steps(c, side, disk, path) if path is not None else None
    if steps is None:
        return False
    lift, _ = steps[-2].goals[side]
    if abs(lift[5] - over_slot[5]) > pi:
        return False
    # Reuse the direct approach speed. The retry starts higher and can
    # otherwise consume an extra observation chunk on the empty descent.
    steps[0].speed = 0.095
    # Include the observation barrier before settling as well as the
    # one after the lift. A press gets its own budget check after release.
    plan = [*steps, *delivery, None]
    if not _fits(agent, plan):
        if flat is None:
            # A standing retry has already cleared the holder. Shorten the
            # empty approach and reserve the return before closing again.
            delivery[0].minimum = 1
            for step in steps:
                if step and step.label in ("line up coin", "extract", "lift coin"):
                    step.minimum = 5
                    step.stay = min(step.stay, 1)
                    step.speed = 0.060
            if not _fits(agent, plan):
                return False
        # Hold full closure for two observation frames when possible.
        # On a late retry keep at least two commands before lifting.
        pinch = next(step for step in steps if step and step.label == "pinch")
        for stay in (8, 2) if flat is not None else (3, 1):
            pinch.stay = stay
            if _fits(agent, plan):
                break
        else:
            return False
    yield from steps
    if not _lifted(agent, side, previous.xy):
        yield move("miss", side, lift, 1)
        return False
    return True


def _carry(steps, side, gap):
    for step in steps:
        if step is not None and side in step.goals:
            q, g = step.goals[side]
            if g == 0:
                step.goals[side] = (q, PINCH_GAP if step.label == "pinch" else gap)
        yield step


def deposit(agent):
    scene = _scene(agent.camera)
    if scene is None:
        # Move the wrists farther out when the initial view still masks
        # the small stand near the side of the table.
        wider = clear_view(agent)
        for side, sign in (("left", 1), ("right", -1)):
            wider.goals[side][0][0] += sign * 0.42
        yield wider
        yield None
        scene = _scene(agent.camera)
        if scene is None:
            return
    coin, slot, opening = scene
    l, r = ("left", "right") if coin.xy[0] < slot.xy[0] else ("right", "left")
    c = agent.camera
    # Look along the rim so the visible face below it is foreshortened.
    hover = down(c, l, coin.xy, 0.096, pi / 2, agent.joints(l))
    if hover is None:
        return
    inspect = move("coin hover", l, hover, 0.8, stay=2)
    normal = np.array([np.cos(slot.jaw), np.sin(slot.jaw)])
    scan = down(c, r, slot.xy - 0.027 * normal, 0.214, slot.jaw, agent.joints(r))
    if scan is not None:
        inspect.goals[r] = (scan, 1)
    yield inspect
    yield None
    first = agent.camera
    refined = edge_pose(first, coin, l)
    # In an oblique head view, a nearly square projection includes the
    # holder and says little about the long axis of the upright rim.
    if refined is coin and coin.w > 0.47 * coin.l:
        refined = replace(coin, jaw=pi / 2)
    coin = refined
    center = down(first, l, coin.xy, 0.083, coin.jaw, agent.joints(l))
    if center is None:
        return
    inspect = move("center coin", l, center, 0.78, stay=2)
    scan = down(first, r, slot.xy + 0.027 * normal, 0.214, slot.jaw, agent.joints(r))
    if scan is not None:
        inspect.goals[r] = (scan, 1)
    yield inspect
    yield None
    c = agent.camera
    target = _slot_3d(first, c, r, slot, opening)
    if target is None:
        return
    fine = _fine_slot(first, c, r, *target)
    if fine is None:
        # Refit on the nominal rim plane when coarse parallax was lost.
        fine = _fine_slot(first, c, r, target[0], target[1], 0.111)
    dst, jaw, height = fine or target
    # Without a second measurement allow more clearance over the holder.
    measured = edge_pose(c, coin, l, tracked=True)
    confirmed = measured is not coin
    coin = measured
    rail = _holder_pose(c, l, coin) or _holder_pose(first, l, coin)
    if rail is not None:
        coin = _grip_center(rail, coin) if confirmed else rail
        confirmed = True
    a = pickup(c, coin, agent.joints(l), l)
    if a is None:
        return
    aim = _right_drop(dst, jaw, opening) if l == "right" and fine is None else dst
    direct = direct_slot(c, aim, jaw, a[2], l, height)
    if fine is not None:
        direct = _pitched_slot(c, l, aim, jaw, a[2], height) or direct
        # A vertical insertion favors the arm by the bank, but only
        # when it can extract without a large tilt along the coin edge.
        other = pickup(c, coin, agent.joints(r), r)
        if other is not None:
            upright = direct_slot(c, dst, jaw, other[2], r, height)
            trial = _grasp_steps(c, r, coin, other, confirmed=confirmed)
            if upright is not None and trial is not None:
                wrist = chain(trial[-2].goals[r][0], c.robot[r])[-1][1]
                if -wrist[2, 0] > np.cos(0.50):
                    l, r = r, l
                    a, direct = other, upright
                    approach = move("cross to coin", l, a[0], 0.78, 0.087, stay=2)
                    approach.goals[r] = clear_view(agent).goals[r]
                    yield approach
        if direct is None:
            # At most 1.2 mm of transverse error at each end of the
            # disk can buy enough reach to avoid a handoff in midair.
            for turn in (0.04, -0.04, 0.08, -0.08):
                direct = _pitched_slot(c, l, aim, jaw + turn, a[2], height)
                if direct is not None:
                    break
    if direct is None:
        route = handoff(
            c, coin, dst, jaw, {l: agent.joints(l), r: agent.joints(r)}, l, height
        )
        if route is None:
            return
        a, b = route
    else:
        dst = aim
    steps = _grasp_steps(
        c, l, coin, a, confirmed=confirmed, gentle=fine is not None and confirmed
    )
    if steps is None:
        return
    gap = CARRY_GAP
    if direct is not None:
        steps[0].goals[r] = clear_view(agent).goals[r]
        steps[0].speed = 0.095
        delivery = _delivery(l, direct)
        if fine is not None and chain(direct[-1], c.robot[l])[-1][1][2, 0] > -0.99:
            # Keep the lighter pinch while the wrist turns the disk.
            gap = PINCH_GAP
            delivery[0].minimum = 32
    soft = direct is not None and fine is not None
    yield from (_carry(steps, l, gap) if soft else steps)
    if not _lifted(agent, l, coin.xy, gap if soft else 0):
        soft = False
        yield move("miss", l, a[2], 1)
        if direct is None or not (yield from _retry(agent, l, coin, delivery)):
            return
    if direct is not None and fine is None:
        corrected, angle, live = _refresh_slot(agent.camera, opening, dst, jaw)
        if live is not opening:
            path = direct_slot(c, corrected, angle, agent.joints(l), l, height)
            if path is not None:
                revised = _delivery(l, path)
                revised[0].minimum = delivery[0].minimum
                if _fits(agent, [*revised, None]):
                    dst, jaw, opening = corrected, angle, live
                    direct, delivery = path, revised
    if direct is not None:
        if soft:
            # Spread the loaded turn over more commands when time permits.
            slower = replace(delivery[0], speed=0.038, minimum=44)
            if _fits(agent, [slower, *delivery[1:], None]):
                delivery[0] = slower
        program = _deliver(agent, l, delivery, refined=fine is not None)
        yield from (_carry(program, l, gap) if soft else program)
        yield from _settle(agent, l, dst, height, jaw, direct[0], direct[2], opening)
        return
    # Bring the receiving hand to a stand-off while the coin travels.
    offer = move("offer coin", l, a[3], 0, 0.082, 2)
    offer.goals[r] = (b[0], 0.37)
    yield offer
    yield move("edge", r, b[1], 0.37, 0.041, 2)
    yield move("pinch", r, b[1], 0, stay=8)
    yield None
    if agent.aperture(r) <= 0.003 and not _rim_visible(agent.camera, r):
        yield move("miss", r, b[0], 1)
        yield move("return", l, a[2], 0)
        yield move("lower", l, a[1], 0, 0.048)
        yield move("release", l, a[1], 1)
        yield move("clear", l, a[0], 1)
        return
    yield move("release", l, a[3], 0.55, stay=3)
    carry = move("over slot", r, b[2], 0, 0.077)
    carry.goals.update(reset(agent, [l]).goals)
    delivery = [
        carry,
        move("align", r, b[3], 0, 0.042),
        move("insert", r, b[4], 0, 0.032, 4, 8),
        move("release", r, b[4], 0.51, stay=4),
        move("clear", r, b[5], 1, 0.057),
    ]
    yield from _deliver(agent, r, delivery)
    yield from _settle(agent, r, dst, height, jaw, b[5], b[4], opening)
