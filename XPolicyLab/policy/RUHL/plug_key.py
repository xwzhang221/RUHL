"""Tool-axis handoff and vertical, feedback-checked insertion."""

from dataclasses import replace
from itertools import combinations
from math import atan2, pi

import cv2
import numpy as np

from .arm import (
    TIP,
    WRIST_CAM_IN_EE,
    R_downward,
    R_side,
    chain,
    pose,
    rot,
    solve_ik,
    unwrap,
)
from .motion import Step, down, move, reset, transfer
from .regions import channels, components
from .skills import Job, arms, direction


def blade_direction(c, key):
    """Direct the major axis from the round bow toward the narrow blade."""
    axis = direction(key.jaw + pi / 2)
    pts = c.xy(key.contour[:, 0], key.h / 2) - key.xy
    along = pts @ axis
    across = pts @ direction(key.jaw)
    if np.std(across[along > 0]) > np.std(across[along < 0]):
        axis = -axis
    return axis


def key_scene(c):
    _, s, v, ok = channels(c)
    keys = [
        a
        for a in components(c, (s < 80) & (v > 169) & ok, 0.005, 8, 8)
        if 0.034 < a.l < 0.096
        and 0.005 < a.w < 0.033
        and a.l > 2 * a.w
        and abs(a.xy[0]) < 0.345
    ]
    if not keys:
        # A dim shaft can split the bow and teeth into two short glints.
        # Require the reconnected object to span a full key, including bow.
        keys = [
            a
            for a in components(c, (s < 80) & (v > 145) & ok, 0.005, 8, 8)
            if 0.053 < a.l < 0.077 and 0.013 < a.w < 0.026 and abs(a.xy[0]) < 0.345
        ]
    if not keys:
        # The bow and both teeth can be silver while the stem reflects
        # the table. Keep only complete silhouettes in the dimmer mask.
        keys = [
            a
            for a in components(c, (s < 98) & (v > 108) & ok, 0.005, 8, 5)
            if 0.049 < a.l < 0.079 and 0.012 < a.w < 0.030 and abs(a.xy[0]) < 0.345
        ]
    if not keys:
        return
    key = min(keys, key=lambda a: abs(a.l - 0.065) + abs(a.w - 0.021))
    # The narrow end can be just one pixel wide in the head image. If the
    # dark mask fails, seed the wrist from a locally contrasted slit.
    contrast = cv2.subtract(cv2.medianBlur(v, 15), v)
    recess = (contrast > 36) & (v < 123)
    # At grazing angles the minor extent can be below the component
    # filter's 3 mm floor. Thicken only as a last resort for wrist aiming.
    for mask in (
        v < 84,
        recess,
        cv2.dilate(np.uint8(recess), np.ones((3, 3), np.uint8)) > 0,
    ):
        holes = [
            a
            for a in components(c, mask & ok, 0.046, 3, 2)
            if 0.008 < a.l < 0.033
            and a.w < 0.012
            and a.l > 1.45 * a.w
            and a.xy[0] * key.xy[0] < 0
            and abs(a.xy[0]) < 0.36
        ]
        if holes:
            break
    if holes:
        # A short shadow along the cylindrical rim can be closer to the
        # nominal dimensions than the slot. Prefer a locally dark recess.
        def score(a):
            x, y, w, h = cv2.boundingRect(a.contour)
            depth = np.max(contrast[y : y + h, x : x + w])
            return abs(a.l - 0.016) + abs(a.w - 0.005) - 0.00016 * depth

        slot = min(holes, key=score)
        # components() reports twice its projection plane as object height.
        # The opening is on that plane, and the flat blade spans its long axis.
        slot = replace(slot, h=0.046, jaw=unwrap(slot.jaw + pi / 2, 0, pi))
        return key, slot, blade_direction(c, key)


def pin_pair(points, center, normal, max_angle=pi / 2):
    """Find two similarly spaced pin centers, preferring central sockets."""
    options = []
    for p, q in combinations(points, 2):
        d = np.linalg.norm(p - q)
        if 0.008 < d < 0.029:
            middle = (p + q) / 2
            angle = unwrap(atan2(*(q - p)[::-1]), normal, pi)
            if abs(angle - normal) > max_angle:
                continue
            cost = (
                abs(d - 0.014)
                + 0.24 * np.linalg.norm(middle - center)
                + 0.007 * abs(angle - normal)
            )
            options.append((cost, middle, angle))
    if options:
        return min(options, key=lambda a: a[0])[1:]


def charger_scene(c):
    _, s, v, ok = channels(c)
    pieces = list(components(c, (s < 58) & (v > 174) & ok, 0.019, 35, 4))
    strips = [
        a
        for a in pieces
        if 0.115 < a.l < 0.305 and 0.025 < a.w < 0.093 and a.l > 2.35 * a.w
    ]
    plugs = [
        a
        for a in pieces
        if 0.026 < a.w < 0.074 and 0.038 < a.l < 0.103 and a.solid > 0.64
    ]
    if not strips or not plugs:
        return
    strip = max(strips, key=lambda a: a.l)
    plug = min(plugs, key=lambda a: abs(a.l - 0.061) + abs(a.w - 0.045))
    # Isolate recessed holes from the strip border. Use this estimate if the
    # wrist view is blocked by a finger or the white case saturates the image.
    interior = np.zeros(v.shape, np.uint8)
    cv2.drawContours(interior, [strip.contour], -1, 1, -1)
    interior = cv2.erode(interior, np.ones((7, 7), np.uint8))
    sockets = [
        a.xy
        for a in components(c, (interior > 0) & (v < 179), 0.031, 2, 1)
        if a.l < 0.016 and abs((a.xy - strip.xy) @ direction(strip.jaw)) < 0.016
    ]
    # Preserve the strip bearing when head pixels do not resolve both holes.
    strip.jaw = unwrap(strip.jaw + pi / 2, 0, pi)
    socket = pin_pair(sockets, strip.xy, strip.jaw, 0.4)
    if socket:
        strip.xy, strip.jaw = socket
    # Look for exposed, lower-luminance metal pins just outside one short end.
    metal = (s < 63) & (v > 77) & (v < 184) & ok
    pins = [
        a.xy
        for a in components(c, metal, 0.012, 3, 2)
        if a.l < 0.031
        and 0.35 * plug.l < np.linalg.norm(a.xy - plug.xy) < 0.84 * plug.l
    ]
    pair = pin_pair(pins, plug.xy, plug.jaw, 0.38)
    axis = None
    if pair:
        point, angle = pair
        axis = direction(angle + pi / 2)
        if axis @ (point - plug.xy) < 0:
            axis = -axis
        plug.jaw = angle
    if not socket:
        strip.xy = c.xy(cv2.minAreaRect(strip.contour)[0], 0.031)
    strip.h = 0.031
    return plug, strip, axis


def _regions(mask):
    return cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]


def _metric(pixels, image, ppm=1500):
    return (np.asarray(pixels) - len(image) // 2) * [1 / ppm, -1 / ppm]


def _opening(rgb, valid, target, key, sockets=None, backups=None):
    """Fit the slot on the rectified top face. A bulb marks the shaft end."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    surround = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    contrast = cv2.subtract(surround, gray)
    good = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    mask = (
        ((gray < 116) & (contrast > 25))
        if key
        else ((surround > 155) & (contrast > 32))
    )
    slots = []
    options = []
    for t in _regions(mask & good):
        _, (w, h), _ = cv2.minAreaRect(t)
        length, width = sorted((w, h), reverse=True)
        if not (1 <= width <= 17 and 4 <= length <= 43 and length > 1.35 * width):
            continue
        x, y, w, h = cv2.boundingRect(t)
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [t - [x, y]], -1, 1, -1)
        if not key:
            region = cv2.dilate(region, np.ones((3, 3), np.uint8))
            region &= good[y : y + h, x : x + w]
        rows, cols = np.nonzero(region)
        pts = _metric(np.c_[cols + x, rows + y], rgb)
        # The second moments of all the pixels are less sensitive than the
        # minimum rectangle to a single aliased corner on a narrow slit.
        weights = contrast[rows + y, cols + x].astype(float) + 1
        if not key:
            # One wall of a recessed slit is usually much brighter. Limit
            # its influence and include fractional pixels around the lip.
            weights = np.clip(weights - 13, 0, 88)
        center = np.average(pts, axis=0, weights=weights)
        cov = ((pts - center).T * weights) @ (pts - center)
        long = np.linalg.eigh(cov)[1][:, -1]
        yaw = atan2(long[1], long[0])
        dist = np.linalg.norm(center)
        if not key:
            if 4 <= length <= 19 and width <= 8 and dist < 0.069:
                slots.append((center, yaw, length))
            continue
        if not (12 < length < 43 and 3 <= width and dist < 0.024):
            continue
        along = pts @ long
        low, high = along.min(), along.max()
        mid = center + ((low + high) / 2 - center @ long) * long
        across = pts @ [-long[1], long[0]]
        band = (high - low) * 0.31
        diff = np.ptp(across[along > high - band]) - np.ptp(across[along < low + band])
        bulb = None
        if abs(diff) > 0.0014:
            # Keep the *geometric* center for triangulation. The round end,
            # not the center of the slot, is the pivot of a warded key.
            bulb = long * np.sign(diff) * max(0, high - low - width / 1500) / 2
        bearing = unwrap(yaw, target.jaw, pi)
        cost = dist + abs(length / 1500 - 0.016) + 0.004 * abs(bearing - target.jaw)
        options.append(
            (cost, replace(target, xy=target.xy + mid, jaw=bearing, grasp_offset=bulb))
        )
    if key:
        return min(options, key=lambda t: t[0])[1] if options else None

    # A universal socket has three straight slits above two splayed ones.
    # Match the outer straight pair. The center slit is only half a pitch away.
    alternatives = []
    for (p, a, l1), (q, b, l2) in combinations(slots, 2):
        gap = np.linalg.norm(p - q)
        if not 0.010 < gap < 0.018 or max(l1, l2) > 1.7 * min(l1, l2):
            continue
        yaw = unwrap(atan2(*(q - p)[::-1]), target.jaw, pi)
        errors = [abs(unwrap(u - yaw, pi / 2, pi) - pi / 2) for u in (a, b)]
        if abs(unwrap(a, b, pi) - b) > 0.32:
            continue
        mid = (p + q) / 2
        if max(errors) > 0.34:
            # A foreshortened outer slit can have a biased major axis.
            # Require the third slit and the strip bearing, and keep this
            # triple strictly as a backup to a well-resolved pair.
            if (
                max(errors) < 0.43
                and abs(yaw - target.jaw) < 0.07
                and abs(gap - 0.013) < 0.002
                and any(
                    np.linalg.norm(r - mid) < 0.0018
                    and abs(unwrap(angle, a, pi) - a) < 0.25
                    for r, angle, _ in slots
                )
            ):
                alternatives.append(replace(target, xy=target.xy + mid, jaw=yaw))
            continue
        cost = (
            abs(gap - 0.013)
            + 0.17 * np.linalg.norm(mid)
            + 0.002 * sum(errors)
            + 0.003 * abs(yaw - target.jaw)
        )
        options.append((cost, replace(target, xy=target.xy + mid, jaw=yaw)))
    options.sort(key=lambda t: t[0])
    if sockets is not None:
        sockets.extend(s for _, s in options)
        if options:
            primary = options[0][1]
            for alt in alternatives:
                delta = alt.xy - primary.xy
                if (
                    0.032 < np.linalg.norm(delta) < 0.052
                    and abs(delta @ direction(primary.jaw + pi / 2)) < 0.003
                ):
                    (sockets if backups is None else backups).append(alt)
    return options[0][1] if options else None


def inspect(c, side, target, key, sockets=None, backups=None):
    half = 0.041 if key else 0.084
    rgb, valid = c.wrist_metric_patch(side, target.xy, target.h, half, 1500, True)
    return _opening(rgb, valid, target, key, sockets, backups) or target


def _stereo(first, second, v1, v2):
    """Intersect the two rays through the same opening, rejecting mismatches."""
    xyz1 = np.r_[first.xy, first.h + v1.z]
    xyz2 = np.r_[second.xy, second.h + v2.z]
    a, b = xyz1 - v1.org, xyz2 - v2.org
    baseline = np.linalg.norm(np.cross(a, b)) / np.linalg.norm(a)
    if baseline < 0.035 or abs(unwrap(first.jaw, second.jaw, pi) - second.jaw) > 0.18:
        return second
    k, m = np.linalg.lstsq(np.column_stack((a, -b)), v2.org - v1.org, rcond=None)[0]
    p, q = v1.org + k * a, v2.org + m * b
    h = (p[2] + q[2]) / 2 - v1.z
    if np.linalg.norm(p - q) > 0.0018 or abs(h - second.h) > 0.018:
        return second
    return replace(
        second,
        xy=(p[:2] + q[:2]) / 2,
        h=h,
        jaw=second.jaw + unwrap(first.jaw - second.jaw, 0, pi) / 2,
        grasp_offset=second.grasp_offset
        if second.grasp_offset is not None
        else first.grasp_offset,
    )


def _fuse_sockets(sockets, hits, primary, view):
    """Match corresponding pairs and refine their depth on a common plate."""
    # Never intersect rays a socket pitch apart when the
    # best visible pair changes between views.
    pairs = {}
    for i, hit in enumerate(hits):
        if not sockets:
            break
        old = min(sockets, key=lambda a: np.linalg.norm(a.xy - hit.xy))
        if np.linalg.norm(old.xy - hit.xy) < 0.018:
            fused = _stereo(old, hit, primary, view)
            if fused is not hit:
                pairs[i] = old, fused
            sockets.remove(old)
    # The straight pairs share a flat plate. Reproject at
    # their common depth, especially when one is occluded
    # in the first view and has no disparity of its own.
    depths = [fused.h for _, fused in pairs.values()]
    if len(depths) >= 2 and np.ptp(depths) < 0.004:
        h = np.median(depths)

        def on_plate(cam, hit):
            scale = (cam.org[2] - cam.z - h) / (cam.org[2] - cam.z - hit.h)
            return cam.org[:2] + scale * (hit.xy - cam.org[:2])

        for i, hit in enumerate(hits):
            xy = on_plate(view, hit)
            if i in pairs:
                old, hit = pairs[i]
                xy = (xy + on_plate(primary, old)) / 2
            hits[i] = replace(hit, xy=xy, h=h)
    else:
        for i, (_, hit) in pairs.items():
            hits[i] = hit


def _blade_pair(mask, valid, beyond, lateral):
    """Require two distinct blades rooted at the same visible case wall."""
    exposed = (beyond > 0.002) & (beyond < 0.021) & (abs(lateral) < 0.017)
    pins = []
    for t in _regions(mask & exposed):
        x, y = t[:, 0].T
        depth = beyond[y, x]
        lo, hi = np.percentile(lateral[y, x], [5, 95])
        length, width = np.ptp(depth), hi - lo
        # A finger can hide one tip. Keep the root and pitch constraints
        # even when the exposed part is foreshortened.
        if (
            depth.min() < 0.004
            and 0.003 < length < 0.019
            and 0.0005 < width < min(length + 0.003, 0.009)
            and cv2.contourArea(t) > 0.45 * length * width * 1500**2
        ):
            pins.append(((lo + hi) / 2, depth.max()))
    for (a, x), (b, y) in combinations(pins, 2):
        if (
            0.010 < abs(a - b) < 0.017
            and abs(a + b) < 0.009
            and abs(x - y) < 0.005
            and max(x, y) > 0.008
        ):
            gap = exposed & (abs(lateral - (a + b) / 2) < 0.001) & (beyond < min(x, y))
            if gap.any() and np.mean((~mask & (valid > 0))[gap]) > 0.65:
                return True
    return False


def _prongs(rgb, valid, case):
    """Test both case ends for two parallel ridges, including white glints."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    glint = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    neutral = (hsv[:, :, 1] < 70) & (gray > 72) & (gray < 191)
    axis = direction(case.jaw + pi / 2)
    cross = direction(case.jaw)
    r, col = np.indices(gray.shape)
    xy = _metric(np.stack((col, r), axis=-1), rgb)
    u, v = xy @ axis, xy @ cross
    roi = (
        (valid > 0)
        & (abs(v) < 0.021)
        & (abs(u) > case.l * 0.42)
        & (abs(u) < case.l / 2 + 0.023)
    )
    choices = []
    for mask in (glint > 16, neutral):
        pins = []
        for t in _regions(mask & roi):
            pts = _metric(t[:, 0], rgb)
            along, across = pts @ axis, pts @ cross
            length, width = np.ptp(along), np.ptp(across)
            if not (0.003 < length < 0.023 and width < min(0.007, length)):
                continue
            pins.append(
                (
                    (along.max() + along.min()) / 2,
                    (across.max() + across.min()) / 2,
                    length,
                )
            )
        for (a, x, l1), (b, y, l2) in combinations(pins, 2):
            gap = abs(x - y)
            if (
                a * b > 0
                and 0.009 < gap < 0.019
                and abs(a - b) < 0.005
                and abs(x + y) < 0.021
            ):
                cost = abs(a - b) + abs(gap - 0.013) + abs(x + y) / 4 - min(l1, l2)
                choices.append((cost, np.sign(a) * axis))
    # Keep the original end/sign decision unless a pair of exposed
    # metal blades rooted in a side wall can override the long-axis prior.
    red, green, blue = cv2.split(rgb.astype(np.int16))
    cyan = (blue > red + 6) & (green > red + 4) & (gray > 95) & (valid > 0)
    metal = (hsv[:, :, 1] < 53) & (gray > 135) & (valid > 0)
    silver = cv2.medianBlur(np.uint8(metal), 3) > 0
    # The same blades reflect the brown table in the opposite wrist.
    # Look for two local troughs, keeping dark fingers and invalid pixels out.
    shadow = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
    dim = (shadow > 26) & (gray > 65) & (gray < 135) & (valid > 0)
    shaded = cv2.medianBlur(np.uint8(dim), 3) > 0
    sides = []
    for sign in (-1, 1):
        outward = sign * v
        wall = outward[cyan & (abs(u) < 0.016) & (outward > 0)]
        if len(wall) < 100:
            continue
        edge = np.percentile(wall, 98)
        if abs(edge - case.w / 2) > 0.007:
            continue
        if any(
            _blade_pair(mask, valid, outward - edge, u) for mask in (silver, shaded)
        ):
            sides.append(sign)
    if len(set(sides)) == 1:
        return sides[0] * cross
    if choices:
        return min(choices, key=lambda x: x[0])[1]


def _pin_frame(case, pins):
    """Turn the pickup and offer together so the receiver faces the blades."""
    if pins is not None and abs(direction(case.jaw) @ pins) > 0.95:
        return replace(case, jaw=case.jaw - pi / 2, w=case.l, l=case.w)
    return case


def _case_in_hand(view, frame):
    """Intersect opposite silhouette rays with the known housing diagonal."""
    # In the receiver the top silhouette is the far (pin) edge. The
    # bottom is the near (USB) edge. Both lie on the same jaw midplane.
    red, green, blue = cv2.split(view.rgb.astype(np.int16))
    cyan = (blue > red + 6) & (green > red + 4) & (red > 70)
    face = max(_regions(cyan), key=cv2.contourArea, default=None)
    if face is None:
        return
    x, y, w, h = cv2.boundingRect(face)
    rows, cols = cyan.shape
    if not (0.28 * cols < w < 0.48 * cols and 0.32 * rows < h < 0.58 * rows):
        return
    if abs(x + w / 2 - cols / 2) > 0.03 * cols or cv2.contourArea(face) < 0.63 * w * h:
        return
    band = cyan[y : y + h, cols // 2 - 22 : cols // 2 + 22]
    if not band.any(0).all():
        return
    top = y + np.median(band.argmax(0)) - 0.5
    bottom = y + h - np.median(band[::-1].argmax(0)) - 0.5
    _, rays = view.unproject_ray([[cols / 2, top], [cols / 2, bottom]])
    slopes = rays @ frame[:, 2] / (rays @ frame[:, 0])
    if not -1.8 < slopes[1] < -0.9 or not -0.6 < slopes[0] < -0.2:
        return
    length, thickness = 0.048, 0.027
    distance = (thickness - length * slopes[1]) / (slopes[0] - slopes[1])
    reach = distance + WRIST_CAM_IN_EE[0] - TIP
    offset = WRIST_CAM_IN_EE[2] + distance * slopes[0] - thickness / 2
    if 0.025 < reach < 0.046 and abs(offset) < 0.009:
        return reach, offset


def _held_blades(rgb, case):
    """Image-right sign of exposed blades, zero for a visible USB port."""
    # At handoff both wrists see the jaw axis horizontally. The receiver
    # looks almost along the case, so a table-plane warp can hide the pins.
    red, green, blue = cv2.split(rgb.astype(np.int16))
    cyan = (blue > red + 6) & (green > red + 4) & (red > 70)
    face = max(_regions(cyan), key=cv2.contourArea, default=None)
    if face is None:
        return
    x, y, w, h = cv2.boundingRect(face)
    rows, cols = cyan.shape
    if (
        w < 0.2 * cols
        or h < 0.2 * rows
        or not 0.65 < w / h < 1.9
        or not x < cols / 2 < x + w
        or cv2.contourArea(face) < 0.60 * w * h
    ):
        return
    # Normalize the silhouette, including both side margins, to compare
    # blade pitch and overhang as fractions of the *visible* case size.
    sx, sy = 84 / w, 96 / h
    transform = np.float32([[sx, 0, 70 - sx * (x - 0.5)], [0, sy, 64 - sy * (y - 0.5)]])
    patch = cv2.warpAffine(rgb, transform, (225, 225))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    # Seen end-on, the port can resolve into two narrow dark rails.
    slit = (dark > 30) & (gray < 120)
    for t in _regions(slit[67:157, 104:120]):
        _, _, width, height = cv2.boundingRect(t)
        if width <= 6 and 3 <= height <= 18:
            return 0
    # The shaded blades reflect the table. Normalize modest exposure
    # changes against the case before applying the same two-blade test.
    gain = np.clip(190 / max(1, np.median(gray[64:160, 70:154])), 0.90, 1.15)
    patch = cv2.convertScaleAbs(patch, alpha=gain)
    valid = cv2.warpAffine(np.full(cyan.shape, 255, np.uint8), transform, (225, 225))
    aligned = replace(case, jaw=0, w=84 / 1500, l=96 / 1500)
    pins = _prongs(patch, valid, aligned)
    if pins is not None and abs(pins[0]) > 0.95:
        return pins[0]


def charger_pose(c, side, item, search=0.024, side_pins=None):
    """Separate the white case from thin pins before fitting its bearing."""
    rgb, valid = c.wrist_metric_patch(side, item.xy, item.h, search + 0.051, 1500, True)
    _, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # Exclude the blue-gray vertical walls from a top-plane fit where the
    # white face has sufficient contrast. Otherwise the visible side can
    # displace the estimated pin base by several millimetres.
    white = (s < 69) & (valid > 0) & (v > 168)
    cutoff = 0.91 * np.percentile(v[white], 90) if white.any() else 168
    face = np.uint8(white & (v >= cutoff))
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    boxes = []
    for t in _regions(face):
        p, (w, h), theta = cv2.minAreaRect(t)
        delta = _metric(p, rgb)
        width, length = np.sort([w, h]) / 1500
        if (
            np.linalg.norm(delta) < search
            and 0.026 < width < 0.072
            and 0.035 < length < 0.092
            and cv2.contourArea(t) > 0.70 * w * h
        ):
            jaw = -np.deg2rad(theta) + (pi / 2 if w > h else 0)
            if length < 1.12 * width:
                jaw = unwrap(jaw, item.jaw, pi / 2)
            boxes.append(
                replace(
                    item,
                    xy=item.xy + delta,
                    jaw=unwrap(jaw, item.jaw, pi),
                    w=width,
                    l=length,
                )
            )
    case = min(boxes, key=lambda a: np.linalg.norm(a.xy - item.xy), default=item)
    rgb, valid = c.wrist_metric_patch(side, case.xy, item.h / 2, 0.075, 1500, True)
    pins = _prongs(rgb, valid, case)
    oriented = _pin_frame(case, pins)
    if oriented is not case and side_pins is not None:
        side_pins.append(pins)
    return oriented, pins


def shaft_center(c, side, key, axis):
    """Fit the stem separately from the wider bow and asymmetric teeth."""
    rgb, valid = c.wrist_metric_patch(side, key.xy, 0.005, 0.061, 2000, True)
    _, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # Prefer the bright metal silhouette. Include dark reflections
    # only if the bright mask does not cover a complete key.
    metal = (s < 45) & (v > 170) & (valid > 0)
    if metal.sum() < 1300:
        metal = (((s < 70) & (v > 143)) | ((s < 48) & (v > 45))) & (valid > 0)
    # A failed pinch can spin the key on the table. Re-seed the shaft
    # line from the whole connected silhouette, including the broad bow.
    joined = cv2.morphologyEx(
        np.uint8(metal), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    origin = np.zeros(2)
    for contour in sorted(_regions(joined), key=cv2.contourArea, reverse=True):
        box, (w, h), angle = cv2.minAreaRect(contour)
        offset = _metric(box, rgb, 2000)
        if (
            98 < max(w, h) < 162
            and 24 < min(w, h) < 59
            and np.linalg.norm(offset) < 0.025
        ):
            major = direction(-np.deg2rad(angle) + (pi / 2 if h > w else 0))
            axis = major if major @ axis >= 0 else -major
            origin = offset
            silhouette = np.zeros_like(joined)
            cv2.drawContours(silhouette, [contour], -1, 1, -1)
            metal &= silhouette > 0
            break
    pts = _metric(np.argwhere(metal)[:, ::-1], rgb, 2000)
    normal = np.array([-axis[1], axis[0]])
    along, across = (pts - origin) @ axis, (pts - origin) @ normal
    samples = []
    for t in np.arange(-0.19 * key.l, 0.29 * key.l, 0.002):
        band = across[(abs(along - t) < 0.001) & (abs(across) < 0.015)]
        if len(band) >= 5 and 0.0015 < np.ptp(band) < 0.010:
            samples.append((t, np.median(band)))
    if len(samples) < 6:
        return key, axis
    x, y = np.array(samples).T
    slope, offset = np.polyfit(x, y, 1)
    keep = abs(y - slope * x - offset) < 0.0012
    if np.count_nonzero(keep) < 6:
        return key, axis
    slope, offset = np.polyfit(x[keep], y[keep], 1)
    if abs(slope) > 0.35 or abs(offset) > 0.012:
        return key, axis
    refined = axis + slope * normal
    refined /= np.linalg.norm(refined)
    normal = np.array([-refined[1], refined[0]])
    center = origin + offset * normal
    along, across = (pts - center) @ refined, (pts - center) @ normal
    visible = along[(abs(across) < 0.012) & (abs(along) < 0.046)]
    if len(visible) < 30:
        return replace(key, xy=key.xy + center), refined
    back, tip = np.percentile(visible, [0.5, 99.5])
    length, width = key.l, key.w
    bit = None
    if 0.051 < tip - back < 0.080 and back < -0.018 < 0.018 < tip:
        length = tip - back
        center += (tip + back) / 2 * refined
        # A foreshortened bow can look narrower than the teeth to the head
        # camera. Compare visible metal area at equal distances from the ends.
        stem = abs(across) < 0.012

        # Teeth project to one side. The bow extends on BOTH sides even
        # when a hole or a dark reflection removes its central pixels.
        def bow_score(end):
            band = across[stem & (abs(along - end) < 0.009)]
            return min(np.count_nonzero(sign * band > 0.003) for sign in (-1, 1))

        if bow_score(tip - 0.009) > max(50, 1.3 * bow_score(back + 0.009)):
            refined, normal = -refined, -normal
            along, across, tip, back = -along, -across, -back, -tip
        cap = across[stem & (abs(along - back - 0.010) < 0.008)]
        if len(cap) > 50 and cap.min() < -0.006 and cap.max() > 0.006:
            width = np.ptp(np.percentile(cap, [0.5, 99.5]))
        teeth = across[
            (along > tip - 0.015) & (along <= tip + 0.001) & (abs(across) < 0.014)
        ]
        if len(teeth) > 15:
            bias = sum(np.percentile(teeth, [3, 97]))
            if abs(bias) > 0.002:
                bit = np.sign(bias) * normal
    return replace(
        key, xy=key.xy + center, l=length, w=width, grasp_offset=bit
    ), refined


def insertion_path(c, side, target, height, key, prev, directed=False, pitch=0):
    """Preflight a vertical entry and the entire clockwise turn before descent."""
    solutions = []
    for flip in (0,) if directed else (0, pi):
        jaw = target.jaw + flip
        frame = R_downward(jaw) @ rot(1, pitch)
        path = []
        q = prev
        for dz in (
            (0.060, 0.040, 0.030, 0.020, 0.010, 0)
            if key
            else (0.060, 0.032, 0.022, 0.014, 0.007, 0)
        ):
            pos = np.r_[target.xy, c.z + height + dz]
            if pitch and not key and dz == 0.060:
                pos[2] -= 0.020
            new = solve_ik(c.robot[side], pos, frame, iterations=0)
            if new is None and dz == 0.060:
                # At the reach boundary a lower, still clear entry may work.
                pos[2] = c.z + height + (0.035 if pitch else 0.045)
                new = solve_ik(c.robot[side], pos, frame, iterations=0)
            if new is None or abs(new[5] - q[5]) > pi:
                break
            path.append(new)
            q = new
        if len(path) != 6:
            continue
        if key:
            for turn in np.linspace(0, pi / 3, 7)[1:]:
                new = solve_ik(
                    c.robot[side],
                    pos,
                    R_downward(jaw - turn) @ rot(1, pitch),
                    q,
                    iterations=0,
                )
                if new is None:
                    break
                path.append(new)
                q = new
            if len(path) != 12:
                continue
        solutions.append(path)
    return min(solutions, key=lambda path: np.linalg.norm(path[0] - prev), default=None)


def _center_socket(c, strip, primary, sockets):
    """Recover a middle triple lost to foreshortening or a change of view."""
    if strip.contour is None:
        return primary
    center = c.xy(cv2.minAreaRect(strip.contour)[0], strip.h)
    along = direction(strip.jaw)
    across = direction(strip.jaw + pi / 2)
    if abs((primary.xy - center) @ along) < 0.024:
        return primary
    # Only promote an observed neighbor on the same row. A backup pair
    # also had to resolve the third slit and agree with the strip bearing.
    candidates = []
    for hit in sockets:
        delta = hit.xy - primary.xy
        offset = abs((hit.xy - center) @ along)
        skew = abs(unwrap(hit.jaw, strip.jaw, pi) - strip.jaw)
        if (
            offset < 0.018
            and skew < 0.08
            and 0.032 < abs(delta @ along) < 0.052
            and abs(delta @ across) < 0.003
        ):
            candidates.append((offset + 0.025 * skew, hit))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else primary


def _reachable_socket(c, side, target, sockets, reach, prev, pitch=0):
    base = c.robot[side][0][:2]
    normal = direction(target.jaw + pi / 2)
    for hit in [target, *sorted(sockets, key=lambda a: np.linalg.norm(a.xy - base))]:
        if abs((hit.xy - target.xy) @ normal) > 0.009:
            continue
        if abs(unwrap(hit.jaw, target.jaw, pi) - target.jaw) > 0.16:
            continue
        if insertion_path(c, side, hit, hit.h + reach, False, prev, pitch=pitch):
            return hit


def _bow_offset(item):
    return item.l / 2 - np.clip(item.w / 2, 0.008, 0.011)


def offer_plan(agent, c, item, axis, receiver, key, roll=0):
    """Both grippers close across the tool. The receiver points at its tip.

    Keep the giver vertical at both contact poses. A tilted pickup followed
    by an untilted handoff would put the far end at the wrong height.
    """
    giver = "left" if receiver == "right" else "right"
    sign = 1 if giver == "left" else -1
    # Keep the entire 24 mm donor pad on the straight stem, clear of both
    # the circular bow and the receiving fingers, on either side.
    back = _bow_offset(item) if key else 0.25 * item.l
    front = max(0.0, 0.024 - back) if key else 0.25 * item.l
    src = item.xy + front * axis
    angle = atan2(axis[1], axis[0])
    dst_angle = pi if sign == 1 else 0.0
    # At the table the thin shank sits near the ends of the finger
    # pads. A deeper bite can press into the table before closure.
    grip = 0.0115 if key else item.h / 2
    plans = []
    for flip in (0, pi):
        jaw = angle + pi / 2 + flip
        end = dst_angle + pi / 2 + flip
        path = []
        q = agent.joints(giver)
        for z in (0.026 + grip, grip, 0.026 + grip, 0.082):
            new = solve_ik(
                c.robot[giver], [*src, c.z + z], R_downward(jaw), iterations=0
            )
            if new is None and z == 0.082:
                # Once clear of the table, shorten the radial reach so that
                # the hand stays vertical even for a tool at full extension.
                inward = c.robot[giver][0][:2] - src
                lifted = src + 0.036 * inward / np.linalg.norm(inward)
                new = solve_ik(
                    c.robot[giver], [*lifted, c.z + z], R_downward(jaw), iterations=0
                )
            if new is None or abs(q[5] - new[5]) > pi:
                break
            path.append(new)
            q = new
        if len(path) != 4:
            continue
        y, z = (-0.170, 0.150) if key else (-0.195, 0.119)
        offer = solve_ik(
            c.robot[giver],
            [-sign * front, y, c.z + z],
            R_downward(end),
            iterations=0,
        )
        if offer is None or abs(offer[5] - q[5]) > pi:
            continue
        frame = R_side(dst_angle, roll=roll)
        ready = [
            solve_ik(c.robot[receiver], [sign * x, y, c.z + z], frame, iterations=0)
            for x in (0.088, back)
        ]
        if any(r is None for r in ready):
            continue
        cost = (
            abs(path[0][5] - agent.joints(giver)[5])
            + abs(offer[5] - q[5])
            + 0.45 * (flip != 0)
        )
        plans.append((cost, giver, path + [offer], ready, item.l / 2 + back))
    if plans:
        return min(plans, key=lambda t: t[0])[1:]


def _single_case(case, view):
    """Infer scale for an isolated, front-to-back charger silhouette."""
    if not 0.040 < case.l < 0.047 or not 0.028 < case.w < 0.037:
        return case
    # Full-length stereo fits of the same housing span about 48 mm.
    scale = 0.0475 / case.l
    height = view.org[2] - view.z
    top = height - scale * (height - case.h)
    if not 0.021 < top < 0.032:
        return case
    return replace(
        case,
        xy=view.org[:2] + scale * (case.xy - view.org[:2]),
        l=case.l * scale,
        w=case.w * scale,
        h=top,
    )


def _scan(
    agent, c, item, target, key, receiver, giver, axis, sockets, transverse=False
):
    """Survey both objects concurrently, with a baseline across the opening."""
    primary = None
    first = None
    refined = item
    case_view = None
    side_pins = []
    backups = []
    for sign in (-1, 1):
        goals = {}
        aim = target.xy + sign * 0.034 * direction(target.jaw)
        scan = down(
            c, receiver, aim, target.h + 0.095, target.jaw, agent.joints(receiver)
        )
        if scan is not None:
            goals[receiver] = (scan, 1)
        if sign == -1 or not key:
            # Center the offset wrist camera above the case, then change
            # viewpoint across its width without hiding either short end.
            aim = item.xy
            if not key:
                aim = (
                    aim
                    - 0.041 * direction(item.jaw + pi / 2)
                    + sign * 0.026 * direction(item.jaw)
                )
            prev = agent.joints(giver)
            q = down(c, giver, aim, 0.094 if key else 0.129, item.jaw, prev)
            if transverse:
                # Look across the case from both ends. An end-on
                # view can hide both blades behind the far wall.
                jaw = item.jaw + pi / 2
                center = item.xy + sign * 0.020 * direction(jaw)
                cross = down(c, giver, center, 0.129, jaw, prev)
                if cross is not None:
                    _, r = _tip_pose(c, giver, cross)
                    cross = down(c, giver, center + 0.030 * r[:2, 2], 0.129, jaw, prev)
                    if cross is not None:
                        q = cross
            if q is not None:
                goals[giver] = (q, 1)
        if not goals:
            continue
        if key:
            yield Step("inspect shaft", goals, 0.120, stay=2)
        else:
            yield Step("inspect prongs", goals, 0.104, stay=3)
        yield None
        camera = agent.camera
        if giver in goals:
            if key:
                refined, axis = shaft_center(camera, giver, item, axis)
            else:
                case, pins = charger_pose(camera, giver, item, side_pins=side_pins)
                if case is not item:
                    view = camera.wrists[giver]
                    if case_view is not None:
                        combined = _stereo(refined, case, case_view, view)
                        if combined is not case:
                            # Rectification at the assumed plane also scales
                            # the measured dimensions. Correct that scale.
                            scale = (view.org[2] - view.z - combined.h) / (
                                view.org[2] - view.z - case.h
                            )
                            case = replace(combined, w=case.w * scale, l=case.l * scale)
                    refined, case_view = case, view
                if pins is not None:
                    axis = pins
        if scan is not None:
            hits = []
            measured = inspect(camera, receiver, target, key, hits, backups)
            if measured is not target:
                view = camera.wrists[receiver]
                if first is None:
                    first, primary = measured, view
                    sockets.extend(hits)
                elif key:
                    first = _stereo(first, measured, primary, view)
                else:
                    _fuse_sockets(sockets, hits, primary, view)
                    first = hits[0]
                    sockets.extend(hits)
    if case_view is not None and refined.h == item.h:
        # A clipped view can leave a single top-face fit at the head
        # projection plane. Correct parallax using the visible long edge.
        refined = _single_case(refined, case_view)
    # Lower-confidence alternatives must not perturb the primary stereo fit.
    sockets.extend(backups)
    if not key and axis is not None:
        # Preserve a direct side observation if the second view loses the
        # blades. Neither the head prior nor a lone glint can swap axes.
        if side_pins:
            axis = side_pins[-1]
            refined = _pin_frame(refined, axis)
        along = direction(refined.jaw + pi / 2)
        axis = along if axis @ along >= 0 else -along
    if not key:
        refined = _case_height(refined)
    return refined, first or target, axis


def _case_height(case):
    """Bound pickup depth from the observed width of the flat USB case."""
    # Opposite views can include different side walls in the top rectangle.
    # A height error here becomes a transverse offset when the receiver pitches.
    if 0.034 < case.w < 0.041 and 0.043 < case.l < 0.052 and 0.018 < case.h < 0.040:
        return replace(case, h=0.027)
    return case


def _bow_position(view, expected):
    """Intersect the observed silver bow ray with its known end plane.

    At standby the receiver looks along world X. Use the projected diameter
    to reject the other wrist, specular fingertips and background clutter.
    """
    depth = (expected - view.org) @ view.R[:, 2]
    if not 0.055 < depth < 0.21:
        return
    scale = view.K[0, 0] / depth
    uv = view.project(expected)
    h, w = view.rgb.shape[:2]
    x, y = np.maximum(0, np.floor(uv - 0.029 * scale).astype(int))
    right, bottom = np.minimum([w, h], np.ceil(uv + 0.029 * scale).astype(int))
    if x >= right or y >= bottom:
        return
    crop = view.rgb[y:bottom, x:right]
    _, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    metal = np.uint8((s < 76) & (v > 83))
    metal = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # The cylindrical bow can reflect a black pad. Remove upright finger
    # edges and the thin stem from the dark mask using the expected span.
    dim = np.uint8((s < 108) & (v > 24) & (v < 120))
    dim = cv2.morphologyEx(dim, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dim = cv2.morphologyEx(
        dim, cv2.MORPH_OPEN, np.ones((1, 2 * round(0.005 * scale) + 1), np.uint8)
    )
    candidates = []
    for t in (*_regions(metal), *_regions(dim)):
        cx, cy, width, height = cv2.boundingRect(t)
        if not 0.009 < width / scale < 0.029 or not 0.002 < height / scale < 0.027:
            continue
        if height > 1.25 * width or cv2.contourArea(t) < 0.22 * width * height:
            continue
        pixel = np.array([x + cx + (width - 1) / 2, y + cy + (height - 1) / 2])
        origin, ray = view.unproject_ray(pixel)
        if abs(ray[0]) < 0.5:
            continue
        point = origin + ray * ((expected[0] - origin[0]) / ray[0])
        delta = point - expected
        if abs(delta[1]) < 0.011 and -0.019 < delta[2] < 0.010:
            cost = np.linalg.norm(delta) + abs(width / scale - 0.019)
            candidates.append((cost, point))
    if candidates:
        return min(candidates, key=lambda a: a[0])[1]


def _tip_pose(c, side, q):
    p, r = chain(q, c.robot[side])[-1]
    return p + TIP * r[:, 0], r


def _level_bow(agent, c, giver, receiver, offer, take):
    """Correct sag about the grip with the giver, keeping the receiver level."""
    bow, frame = _tip_pose(c, receiver, take)
    pivot, grip = _tip_pose(c, giver, offer)
    # A flat key is held near the ends of the pads, below the TCP.
    inset = np.array([0, 0, -0.0045])
    view = agent.camera.wrists[receiver]
    seen = _bow_position(view, bow + inset)
    if seen is None and not 0.055 < (bow - view.org) @ view.R[:, 2] < 0.21:
        return offer, take
    # A missed reflection must not leave the receiver 4.5 mm above the
    # shank. That vertical error becomes lateral once the wrist pitches.
    delta = np.zeros(3) if seen is None else seen - (bow + inset)
    if 0.001 < np.linalg.norm(delta) < 0.016:
        # Level both sag and yaw about the measured bow. The receiver's
        # approach vector must coincide with the shank before pitching.
        shaft = pivot - bow - delta
        yaw = unwrap(atan2(frame[1, 0], frame[0, 0]) - atan2(shaft[1], shaft[0]), 0)
        slope = atan2(shaft[2], np.linalg.norm(shaft[:2]))
        correction = rot(1, frame[0, 0] * slope) @ rot(2, yaw)
        center = seen + correction @ (pivot - seen) - [0, 0, delta[2]]
        level = solve_ik(c.robot[giver], center, correction @ grip, offer, iterations=0)
        if level is not None:
            yield move("level bow", giver, level, 0, 0.065, stay=2)
            offer = level
            delta[2] = 0
    corrected = solve_ik(
        c.robot[receiver], bow + inset + delta, frame, take, iterations=0
    )
    if corrected is None:
        return offer, take
    if seen is not None:
        agent.mem["bow_position"] = seen
    return offer, corrected


def _secure(agent, giver, receiver, key):
    source, dest = agent.aperture(giver), agent.aperture(receiver)
    if key:
        # A bare shaft can compress to a few percent. The bow cannot.
        if source <= 0.009 or not 0.065 < dest < 0.34:
            return False
        # Check for exposed metal between the closed pads. At steep
        # viewing angles the grasp lies outside the image. In that case
        # retain the standby estimate and rely on the measured opening.
        view = agent.camera.wrists[receiver]
        p, r = pose(agent.obs["state"], receiver)
        tip = p + TIP * r[:, 0]
        if np.linalg.norm(view.org - tip) < 0.10:
            u, v = np.rint(view.project(tip)).astype(int)
            h, w = view.rgb.shape[:2]
            if 20 <= u < w - 20 and 26 <= v < h - 26:
                crop = view.rgb[v - 26 : v + 26, u - 20 : u + 20]
                _, sat, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
                silver = (sat < 86) & (value > 78)
                shadow = (sat < 95) & (value > 30) & (value <= 78)
                return np.count_nonzero(silver) >= 16 or np.count_nonzero(shadow) >= 120
        return True
    # If the receiver closes on the donor's fingers the first reading is
    # nonzero but collapses when the donor lifts away.
    return min(source, dest) > 0.085 and abs(source - dest) < 0.065


def acquire(agent, c, item, axis, receiver, key, roll, plan=None, retake=False):
    if plan is None:
        plan = offer_plan(agent, c, item, axis, receiver, key, roll)
    if not plan:
        return
    giver, path, ready, reach = plan
    opening = 0.46 if key else 1.0
    threshold = 0.009 if key else 0.085
    for attempt in range(2):
        # Move the empty receiver partway to standby during the pickup. Keep
        # the precise approach speeds on the loaded arm by synchronizing
        # just the free-space segments.
        start = agent.joints(receiver)
        delta = ready[0] - start
        yield Step(
            "approach shaft",
            {giver: (path[0], opening), receiver: (start + 0.18 * delta, opening)},
            0.122 if retake else 0.105,
        )
        yield move("touch tool", giver, path[1], opening, 0.038, stay=2, minimum=5)
        yield move("pinch shaft", giver, path[1], 0, stay=6, minimum=7 if key else 1)
        if key and item.grasp_offset is not None:
            # Let the shallow stem pinch settle before lifting. Table
            # contact can momentarily mask even a successful pinch.
            yield None
        yield move("lift tool", giver, path[2], 0, 0.038, minimum=6)
        yield Step(
            "lift tool",
            {giver: (path[3], 0), receiver: (start + 0.39 * delta, opening)},
            0.097,
            minimum=7,
        )
        yield None
        if agent.aperture(giver) > threshold:
            break
        if attempt or agent.frames > (101 if key else 183):
            return
        yield move("miss", giver, path[3], 1, stay=2)
        yield None
        if key:
            item, axis = shaft_center(agent.camera, giver, item, axis)
        else:
            item, pins = charger_pose(agent.camera, giver, item)
            if pins is not None:
                axis = pins
        plan = offer_plan(agent, c, item, axis, receiver, key, roll)
        if not plan:
            return
        giver, path, ready, reach = plan

    yield Step(
        "present and approach",
        {giver: (path[-1], 0), receiver: (ready[0], opening)},
        0.105 if key else 0.090,
        stay=2,
    )
    if key:
        yield None
        path[-1], ready[-1] = yield from _level_bow(
            agent, c, giver, receiver, path[-1], ready[-1]
        )
    yield move("receive bow", receiver, ready[-1], opening, 0.047, minimum=7)
    yield move(
        "take tool",
        receiver,
        ready[-1],
        0,
        stay=3 if key else 6,
        minimum=5 if key else 1,
    )
    yield None
    secure = _secure(agent, giver, receiver, key)
    if not secure and agent.aperture(giver) > threshold:
        # Keep the donor closed. Back away from an obstructing finger, or
        # go deeper if the pads closed on air. Account for the new reach.
        point, frame = _tip_pose(c, receiver, ready[-1])
        blocked = agent.aperture(receiver) > (0.34 if key else agent.aperture(giver))
        advance = -0.006 if blocked else 0.004
        point += advance * frame[:, 0]
        if key and not blocked and "bow_position" not in agent.mem:
            point[2] -= 0.006
        retry = solve_ik(c.robot[receiver], point, frame, ready[-1], iterations=0)
        if retry is not None:
            yield move("open receiver", receiver, ready[-1], opening, minimum=4)
            yield move("adjust bite", receiver, retry, opening, 0.042, minimum=3)
            yield move("take tool", receiver, retry, 0, stay=4)
            ready[-1] = retry
            reach -= advance
            yield None
            secure = _secure(agent, giver, receiver, key)
    if not secure:
        yield move("miss", receiver, ready[-1], opening)
        agent.holding = agent.aperture(giver) > threshold
        return
    yield move("handoff", giver, path[-1], opening, stay=3)
    # Lift straight off the shaft before either hand rotates. Pulling the
    # opened fingers directly home can sweep the tool out of the new grasp.
    p, r = pose(agent.obs["state"], giver)
    clearance = 0.030 if key else 0.045
    clear = solve_ik(c.robot[giver], p + TIP * r[:, 0] + [0, 0, clearance], r, path[-1])
    if clear is not None:
        yield move("clear shaft", giver, clear, opening, 0.055, minimum=5)
    yield None
    if agent.aperture(receiver) > (0.065 if key else threshold):
        return reach, 0
    if key:
        return
    return (
        yield from _recover_case(agent, c, item, giver, receiver, ready[0], path[-1])
    )


def _crosswise_case(agent, c, item, receiver, plan):
    """Check the now-open donor view before pitching a retained charger."""
    giver, path, ready, _ = plan
    offer, grip = _tip_pose(c, giver, path[-1])
    take, _ = _tip_pose(c, receiver, ready[-1])
    center = (offer + take) / 2
    jaw = atan2(grip[1, 1], grip[0, 1])
    held = replace(item, xy=center[:2], jaw=jaw)
    camera = agent.camera
    signs = set()
    for side in (giver, receiver):
        view = camera.wrists[side]
        # Convert opposite image directions into the same world jaw frame.
        projection = view.R[:, 0] @ grip[:, 1]
        if abs(projection) < 0.9:
            continue
        blade = _held_blades(view.rgb, held)
        if blade == 0:
            return
        if blade is not None:
            signs.add(np.sign(projection) * blade)
    if len(signs) > 1:
        return
    if signs:
        pins = signs.pop() * direction(jaw)
    else:
        patch = camera.wrist_metric_patch(
            giver, held.xy, center[2] - c.z, 0.075, 1500, True
        )
        pins = _prongs(*patch, held)
    corrected = _pin_frame(held, pins)
    if corrected is held:
        return
    # A wrist roll alone would leave one pad underneath the case. Put it
    # down at the meet, then take it across the other pair of faces.
    lower = solve_ik(
        c.robot[giver], [*offer[:2], c.z + item.h / 2], grip, path[-1], iterations=0
    )
    retry = offer_plan(agent, c, corrected, pins, receiver, False)
    if lower is not None and retry:
        return corrected, pins, lower, retry


def _recover_case(agent, c, item, giver, receiver, standby, offer):
    # An empty receiver AFTER clearance bypasses the earlier miss check.
    # The case may now be resting at the meet. Clear the receiver, allow
    # the fall to finish and require a fresh wrist fit before picking again.
    yield move("look for case", receiver, standby, 1.0, minimum=6, stay=1)
    yield None
    along = _tip_pose(c, receiver, standby)[1][:2, 0]
    center = _tip_pose(c, giver, offer)[0][:2] - along * (item.l / 4)
    seed = replace(item, xy=center, jaw=pi / 2)
    found, pins = charger_pose(agent.camera, giver, seed, search=0.065)
    if found is seed:
        return
    if pins is None:
        pins = direction(found.jaw + pi / 2)
        if pins @ along < 0:
            pins = -pins
    # At the central meet the receiver can take the case off the table
    # directly. A small downward pitch clears the wrist stop. Carry the
    # inverse case-to-hand rotation through every insertion waypoint.
    yaw = atan2(pins[1], pins[0])
    back = 0.20 * found.l
    xy = found.xy - back * pins
    for pitch in (0.105, 0.16, 0.22, 0.28):
        frame = R_side(yaw, pitch)
        pick = [
            solve_ik(c.robot[receiver], [*xy, c.z + z], frame, iterations=0)
            for z in (0.046, found.h / 2, 0.086)
        ]
        if any(q is None for q in pick) or abs(pick[0][5] - standby[5]) > pi:
            continue
        # Withdraw the open donor during the pickup. Returning it alongside
        # the short pitch arc would throttle the receiver to its roll time.
        home = reset(agent, [giver]).goals[giver][0]
        start = agent.joints(giver)
        approach = move("approach case", receiver, pick[0], 1, 0.122, minimum=4)
        approach.goals[giver] = (start + 0.24 * (home - start), 1)
        yield approach
        yield move("touch case", receiver, pick[1], 1, 0.05, minimum=4)
        yield move("recover case", receiver, pick[1], 0, stay=3)
        lift = move("lift case", receiver, pick[2], 0, 0.085, minimum=6)
        lift.goals[giver] = (start + 0.45 * (home - start), 1)
        yield lift
        yield None
        if agent.aperture(receiver) > 0.085:
            return found.l / 2 + back, pitch
        return


def _align_key(item, axis, target):
    """Use the toothed side and round end to resolve the 180 degree ambiguity."""
    if target.grasp_offset is None:
        return target, False
    bulb = target.grasp_offset
    yaw = target.jaw
    if item.grasp_offset is not None:
        sign = item.grasp_offset @ [-axis[1], axis[0]]
        if sign * (direction(yaw) @ bulb) > 0:
            yaw += pi
    return replace(target, xy=target.xy + bulb, jaw=yaw), item.grasp_offset is not None


def _key_hover(c, side, slit, entry):
    """Leave the held key clear of the line of sight to the lock."""
    point, frame = _tip_pose(c, side, entry)
    goal = point.copy()
    goal[:2] = slit.xy - WRIST_CAM_IN_EE[2] * frame[:2, 2]
    for fraction in (1.0, 0.75):
        q = solve_ik(
            c.robot[side], point + fraction * (goal - point), frame, entry, iterations=0
        )
        if q is not None:
            return q


def _entry_error(agent, side, xy, z, frame, key):
    """Measured vertical shortfall, only for an upright, retained tool."""
    p, r = pose(agent.obs["state"], side)
    err = p + TIP * r[:, 0] - np.r_[xy, z]
    # Contact can deflect the wrist sideways. Allow that only for a high
    # stop, never for deciding that a charger is seated.
    lateral = 0.0015 if key else 0.002
    dz = err[2] if key else p[2] - (z - TIP * frame[2, 0])
    if not key and dz >= 0.005 - 1e-8:
        lateral = 0.006
    if (
        agent.aperture(side) >= (0.009 if key else 0.085)
        and np.linalg.norm(err[:2]) < lateral
        and r[:, 0] @ frame[:, 0] > 0.999
        and r[:, 1] @ frame[:, 1] > np.cos(np.deg2rad(3 if key else 5))
    ):
        return dz


def _charger_grid(agent, c, side, target, height, pitch, path, blocked, wide=False):
    """The initial press sampled the center. Walk the eight neighbors in order."""
    _, frame = _tip_pose(c, side, path[0])
    yaw = atan2(frame[1, 1], frame[0, 1])
    along = (0.0045 if wide else 0.0035) * direction(target.jaw)
    across = 0.0035 * direction(target.jaw + pi / 2)
    z = c.z + height
    previous = target.xy
    ring = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    if wide:
        # Staging consumes roughly 120 steps. Probe both ends before
        # spending the remaining observation chunks on diagonal errors.
        ring = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, -1), (-1, 1), (1, 1))
    for i, j in ring:
        if agent.frames >= (368 if wide else 376):
            break
        hit = replace(target, xy=target.xy + i * along + j * across)
        trial = insertion_path(
            c, side, replace(hit, jaw=yaw), height, False, path[0], True, pitch
        )
        if trial is None:
            continue
        # Relieve the full press at the last XY. Traverse under 1 mm
        # preload, then press vertically and read fresh EE state.
        rim = z + blocked - 0.001
        clear = solve_ik(c.robot[side], [*previous, rim], frame, iterations=0)
        touch = solve_ik(c.robot[side], [*hit.xy, rim], frame, iterations=0)
        if clear is None or touch is None:
            continue
        yield move("clear opening", side, clear, 0, 0.06, minimum=2)
        yield move("realign", side, touch, 0, 0.04, minimum=2)
        yield move("seat tool", side, trial[5], 0, 0.06, minimum=2, stay=1)
        yield None
        err = _entry_error(agent, side, hit.xy, z, frame, False)
        if err is None:
            return
        if abs(err) < 0.0025 and blocked - err >= 0.008 - 1e-8:
            return hit, trial
        # A partial catch must not be dragged sideways through the slots.
        if err < 0.005 - 1e-8 or blocked - err > 0.003:
            return
        previous = hit.xy


def _search_lip(agent, c, side, target, height, path, blocked):
    """Probe at the measured rim with 3 mm of preload, never sweep at depth."""
    _, frame = _tip_pose(c, side, path[0])
    along, across = direction(target.jaw), direction(target.jaw + pi / 2)
    z = c.z + height + blocked
    # Unload at the old XY before starting any sideways motion.
    clear = solve_ik(c.robot[side], [*target.xy, z + 0.0005], frame, iterations=0)
    if clear is None:
        return
    yield move("clear opening", side, clear, 0, 0.05, minimum=2)
    for axis in (across, -across, along, -along):
        if agent.frames > 232:
            break
        hit = replace(target, xy=target.xy + 0.002 * axis)
        # Preserve the chosen wrist branch, including a reversed key handoff.
        yaw = atan2(frame[1, 1], frame[0, 1])
        trial = insertion_path(
            c, side, replace(hit, jaw=yaw), height, True, path[0], True
        )
        if trial is None:
            continue
        touch = solve_ik(c.robot[side], [*hit.xy, z], frame, clear, iterations=0)
        press = solve_ik(
            c.robot[side], [*hit.xy, z - 0.003], frame, clear, iterations=0
        )
        if touch is None or press is None:
            continue
        yield move("realign", side, touch, 0, 0.025, minimum=2)
        yield move("probe lip", side, press, 0, 0.020, minimum=2, stay=1)
        yield None
        err = _entry_error(agent, side, hit.xy, z - 0.003, frame, True)
        if err is None:
            return
        if abs(err) < 0.0013:
            return hit, trial


def _seat(agent, c, side, target, height, key, pitch, path, quick, wide=False):
    """Keep the direct charger descent. Check a key just inside the slit."""
    _, frame = _tip_pose(c, side, path[0])
    z = c.z + height
    start = 1
    if key:
        for q in path[1:3]:
            yield move("touch slit", side, q, 0, 0.035, minimum=3)
        yield None
        err = _entry_error(agent, side, target.xy, z + 0.030, frame, True)
        if err is None:
            return
        if 0.0025 < err < 0.012:
            found = yield from _search_lip(
                agent, c, side, target, height, path, 0.030 + err
            )
            if not found:
                return
            target, path = found
        elif abs(err) >= 0.0025:
            return
        start = 3
    for i in range(start, 6):
        yield move(
            "seat tool",
            side,
            path[i],
            0,
            0.035,
            stay=4 if i == 5 else 0,
            minimum=2 if quick else 3,
        )
    yield None
    err = _entry_error(agent, side, target.xy, z, frame, key)
    if err is None:
        return
    if abs(err) < 0.0025:
        return target, path
    if not key:
        if 0.005 - 1e-8 <= err < 0.022:
            return (
                yield from _charger_grid(
                    agent, c, side, target, height, pitch, path, err, wide
                )
            )
        return
    # A thin key may clear the first checkpoint before the teeth catch.
    if 0.030 <= err < 0.042:
        found = yield from _search_lip(agent, c, side, target, height, path, err)
        if found:
            hit, trial = found
            for i, dz in enumerate((0.030, 0.020, 0.010, 0), 2):
                if dz < err - 0.003 or i == 5:
                    yield move(
                        "seat tool",
                        side,
                        trial[i],
                        0,
                        0.035,
                        minimum=2,
                        stay=2 if i == 5 else 0,
                    )
            yield None
            err = _entry_error(agent, side, hit.xy, z, frame, key)
            if err is not None and abs(err) < 0.0025:
                return hit, trial
    elif 0.0025 < err < 0.030:
        # Partly inserted: withdraw on the current axis before changing XY.
        normal = direction(target.jaw + pi / 2)
        for shift in (
            0.001 * normal,
            -0.0013 * normal + 0.0005 * direction(target.jaw),
        ):
            if agent.frames > 248:
                break
            hit = replace(
                target, xy=target.xy + shift, jaw=atan2(frame[1, 1], frame[0, 1])
            )
            trial = insertion_path(c, side, hit, height, True, path[0], True)
            if trial is None:
                continue
            yield move("clear opening", side, path[1], 0, 0.045, minimum=5)
            yield move("realign", side, trial[1], 0, 0.034, minimum=2)
            for i in (2, 3, 4, 5):
                yield move(
                    "seat tool",
                    side,
                    trial[i],
                    0,
                    0.035,
                    minimum=2,
                    stay=2 if i == 5 else 0,
                )
            yield None
            path = trial
            err = _entry_error(agent, side, hit.xy, z, frame, True)
            if err is None:
                return
            if abs(err) < 0.0025:
                return hit, trial


def insert_tool(agent, c, scene, key):
    if not scene:
        return
    item, target, axis = scene
    side = arms(c, target.xy, target.xy)[0]
    giver = "right" if side == "left" else "left"
    staged = not key and arms(c, item.xy, item.xy)[0] == side
    if staged:
        # Stage only if both start on one side. Reobserve the case afterwards.
        stage = np.array([0.0, -0.165])
        if not (yield from transfer(agent, Job(item, stage, side=side))):
            return
        # The staging arm has withdrawn vertically. Start its move to the
        # strip while the opposite arm approaches the case.
        item = replace(item, xy=stage)
    head_target = target
    sockets = []
    item, target, observed = yield from _scan(
        agent,
        c,
        item,
        target,
        key,
        side,
        giver,
        axis,
        sockets,
        transverse=staged and axis is None,
    )
    if (
        not key
        and not staged
        and sockets
        and (observed is None or not 0.024 < item.h < 0.031)
    ):
        # Check the ends from the side when the first pass missed the
        # pins or left the case at the coarse head projection plane.
        trial, _, blades = yield from _scan(
            agent,
            c,
            scene[0],
            head_target,
            False,
            side,
            giver,
            None,
            [],
            transverse=True,
        )
        if blades is not None or (
            observed is None and 0.024 < trial.h < 0.031 and 0.045 < trial.l < 0.051
        ):
            item, observed = trial, blades
    wide = staged and bool(sockets) and abs(np.sin(head_target.jaw)) > 0.25
    if wide:
        target = _center_socket(c, head_target, target, sockets)
    if observed is not None:
        axis = observed
    if axis is None:
        # A low-contrast side pin is not evidence of bottom-facing pins.
        # Use the near short end as a prior after both views fail.
        axis = direction(item.jaw - pi / 2)
    directed = False
    roll = 0.0
    plan = None
    if key:
        slit = target
        wrist_confirmed = slit is not head_target
        target, directed = _align_key(item, axis, target)
        if directed:
            # If the signed bearing would run through the wrist stop, receive
            # upside down and reverse the final jaw direction as well.
            height = target.h + max(0.013, item.l / 2 + _bow_offset(item) - 0.034)
            path = insertion_path(c, side, target, height, True, np.zeros(6), True)
            if path is None:
                target = replace(target, jaw=target.jaw + pi)
                path = insertion_path(c, side, target, height, True, np.zeros(6), True)
                if path is None:
                    return
                roll = np.copysign(pi - 0.003, path[0][5])
    else:
        # Test the primary socket with both wrist rolls first, preserving
        # the fast route. Consider only observed pairs on the same strip.
        plan = offer_plan(agent, c, item, axis, side, False)
        if plan is None:
            return
        _, _, ready, reach = plan
        target = _reachable_socket(c, side, target, sockets, reach, ready[-1])
        if target is None:
            return
    grasp = yield from acquire(agent, c, item, axis, side, key, roll, plan)
    if grasp is None:
        return
    correction = None
    if not key and grasp == (plan[-1], 0):
        correction = _crosswise_case(agent, c, item, side, plan)
        if correction:
            item, axis, lower, retry = correction
            _, path, ready, _ = plan
            yield move("retake case", giver, path[-1], 1, 0.055, minimum=5)
            yield move("secure case", giver, path[-1], 0, stay=4)
            yield None
            if agent.aperture(giver) <= 0.085:
                agent.holding = True
                return
            yield move("free receiver", side, ready[-1], 1, stay=2)
            yield move("back off", side, ready[0], 1, 0.065, minimum=6)
            yield move("lower case", giver, lower, 0, 0.05, minimum=10)
            yield move("set down case", giver, lower, 1, stay=3)
            yield move("clear case", giver, path[-1], 1, 0.085, minimum=6)
            grasp = yield from acquire(
                agent, c, item, axis, side, False, 0, retry, retake=True
            )
            if grasp is None:
                return
    reach, pitch = grasp
    offset = 0.0
    if not key and not pitch:
        _, frame = pose(agent.obs["state"], side)
        measured = _case_in_hand(agent.camera.wrists[side], frame)
        if measured is not None and abs(measured[0] - reach) < 0.005:
            reach, offset = measured
    if not key and (pitch or reach != plan[-1]):
        target = _reachable_socket(
            c, side, target, sockets, reach, agent.joints(side), pitch
        )
        if target is None:
            agent.holding = True
            return
    height = target.h + (max(0.013, reach - 0.034) if key else reach)
    late = not key and agent.frames >= 256
    quick = late and (pitch > 0 or correction is not None)
    path = insertion_path(
        c, side, target, height, key, agent.joints(side), directed, pitch
    )
    if not path:
        agent.holding = True
        return
    if 0.0005 < abs(offset) < 0.004:
        _, upright = _tip_pose(c, side, path[0])
        centered = replace(target, xy=target.xy - offset * upright[:2, 2])
        revised = insertion_path(c, side, centered, height, False, agent.joints(side))
        if revised is not None and abs(revised[0][5] - path[0][5]) < pi / 2:
            target, path = centered, revised
    hover = _key_hover(c, side, slit, path[0]) if key else None
    entry = hover if hover is not None else path[0]
    goals = reset(agent, [giver]).goals
    # Keep the point clear of the rim throughout the pitch arc.
    mid = (agent.joints(side) + entry) / 2
    p, r = chain(mid, c.robot[side])[-1]
    raised = solve_ik(c.robot[side], p + TIP * r[:, 0] + [0, 0, 0.075], r, mid)
    if raised is not None:
        goals[side] = (raised, 0)
        yield Step("pitch tool", goals, 0.12 if key else (0.108 if late else 0.099))
        goals = {}
    if hover is not None:
        goals[side] = (hover, 0)
        yield Step("inspect keyhole", goals, 0.115, stay=2)
        goals = {}
        yield None
        if agent.aperture(side) < 0.065:
            return
        measured = inspect(agent.camera, side, slit, True)
        if measured is not slit and np.linalg.norm(measured.xy - slit.xy) < 0.012:
            # Preserve the directed tooth/bulb match through a reversed grip.
            if measured.grasp_offset is None:
                measured = replace(measured, grasp_offset=slit.grasp_offset)
            aligned, signed = _align_key(item, axis, measured)
            if signed and roll:
                aligned = replace(aligned, jaw=aligned.jaw + pi)
            updated = insertion_path(c, side, aligned, height, True, hover, signed)
            if updated and abs(updated[0][5] - hover[5]) < pi / 2:
                target, path = aligned, updated
                wrist_confirmed = True
    goals[side] = (path[0], 0)
    yield Step(
        "align tool", goals, 0.107 if late else (0.097 if key else 0.083), stay=2
    )
    result = yield from _seat(
        agent, c, side, target, height, key, pitch, path, quick, wide
    )
    if not result:
        agent.holding = agent.aperture(side) >= (0.065 if key else 0.085)
        return
    adjusted, path = result
    if key:
        agent.holding = True
        for i, q in enumerate(path[6:]):
            yield move(
                "turn clockwise", side, q, 0, 0.045, minimum=4, stay=2 if i == 5 else 0
            )
        # With only a coarse head estimate, a wrist that tracked the
        # command could still have turned beside the lock. Keep the bow
        # secured unless at least one wrist view resolved the slit.
        if wrist_confirmed:
            return side, path[-1]
        return

    if (correction or adjusted is not target) and agent.frames >= 360:
        # After late recovery, 32 mm clears the case and leaves time for
        # home. Skip the optional post-release images on this path only.
        yield move("release charger", side, path[5], 1, minimum=4, stay=1)
        yield move("withdraw", side, path[1], 1, 0.107, minimum=3)
        return

    def case_mask(center=adjusted.xy):
        patch, valid = agent.camera.wrist_metric_patch(
            side, center, target.h + item.l, 0.033, 1000, True
        )
        return (patch.min(2) > 156) & (valid > 0)

    quick = quick or (adjusted is not target and agent.frames >= (336 if wide else 344))
    hold = 3 if quick else (4 if late else 6)
    yield move(
        "release charger",
        side,
        path[5],
        1,
        stay=hold,
        minimum=4 if quick else 7,
    )
    if quick:
        yield None
        first = case_mask()
    withdraw_speed = (
        0.107 if quick and adjusted is not target else (0.064 if late else 0.05)
    )
    yield move("withdraw", side, path[0], 1, withdraw_speed)
    yield None
    if not quick:
        first = case_mask()
        yield None
    agent.mem["charger_stable"] = bool(np.mean(first & case_mask()) > 0.23)


def plug_in_charger(agent, c):
    yield from insert_tool(agent, c, charger_scene(c), False)


def insert_key(agent, c):
    scene = key_scene(c)
    if not scene:
        return
    turned = yield from _key_pickup(agent, c, scene)
    if turned:
        side, q = turned
        yield None
        point, frame = _tip_pose(c, side, q)
        err = _entry_error(agent, side, point[:2], point[2], frame, True)
        if err is None or abs(err) >= 0.0025:
            return
        yield move("release key", side, q, 1, minimum=6, stay=2)
        up = solve_ik(c.robot[side], point + [0, 0, 0.040], frame, q, iterations=0)
        if up is not None:
            yield move("clear key", side, up, 1, 0.045, minimum=5)
            agent.holding = False


def _key_slit(camera, side, seed):
    """Resolve the shaft pivot when a narrow slot looks rectangular at 1500 px/m."""
    rgb, valid = camera.wrist_metric_patch(side, seed.xy, seed.h, 0.032, 3000, True)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray < 85) & (cv2.erode(valid, np.ones((7, 7), np.uint8)) > 0)
    choices = []
    for contour in cv2.findContours(
        np.uint8(dark), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        _, (w, h), _ = cv2.minAreaRect(contour)
        if not (39 < max(w, h) < 75 and 15 < min(w, h) < 34):
            continue
        region = np.zeros_like(gray)
        cv2.drawContours(region, [contour], -1, 1, -1)
        pts = _metric(np.argwhere(region)[:, ::-1], rgb, 3000)
        axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
        normal = np.array([-axis[1], axis[0]])
        along, across = pts @ axis, pts @ normal
        low, high = along.min(), along.max()
        length = high - low
        # Compare several slices on either side. One aliased corner can
        # change the bounding box but cannot widen the whole end of a slit.
        widths = []
        for end in (along - low, high - along):
            band = across[(end > 0.002) & (end < 0.005)]
            if len(band) < 30:
                break
            widths.append(np.ptp(np.percentile(band, [2, 98])))
        if len(widths) != 2 or abs(widths[0] - widths[1]) < 0.0009:
            continue
        if min(widths) < 0.003 or not 0.005 < max(widths) < 0.011:
            continue
        center = axis * ((low + high) / 2) + normal * np.median(across)
        dist = np.linalg.norm(center)
        yaw = unwrap(atan2(axis[1], axis[0]), seed.jaw, pi)
        if dist > 0.012 or abs(yaw - seed.jaw) > 0.55:
            continue
        bulb = np.sign(widths[1] - widths[0]) * axis * (length - max(widths)) / 2
        choices.append(
            (dist, replace(seed, xy=seed.xy + center, jaw=yaw, grasp_offset=bulb))
        )
    return min(choices, key=lambda pair: pair[0])[1] if choices else None


def _key_teeth(view, point, grip):
    """Look for the two exposed wards in the lifted donor's pad frame.

    The overhead scan can crop the entire bit. Test both ends so presenting
    the teeth to the other hand cannot be mistaken for presenting the bow.
    """
    x, y = np.meshgrid(np.arange(1, 40), np.arange(-13, 14))
    hits = []
    for end in (1, -1):
        xyz = point + 0.001 * (
            end * x[..., None] * grip[:, 2] + y[..., None] * grip[:, 1]
        )
        if np.any((xyz - view.org) @ view.R[:, 2] <= 0):
            continue
        uv = view.project(xyz).astype(np.float32)
        patch = cv2.remap(view.rgb, uv, None, cv2.INTER_LINEAR)
        _, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
        metal = (sat < 55) & (val > 36) & (np.ptp(patch, axis=2) < 26)
        stem = metal[12:15].sum(0) >= 2
        for sign in (-1, 1):
            side = metal[::sign]
            protrudes = stem & (side[19:25].sum(0) >= 3) & (side[2:8].sum(0) < 2)
            runs = np.flatnonzero(np.diff(np.r_[0, protrudes, 0])).reshape(-1, 2)
            runs = [(a, b) for a, b in runs if 1 <= b - a <= 8]
            for (a, b), (d, e) in combinations(runs, 2):
                if 2 <= d - b <= 12 and 6 <= (d + e - a - b) / 2 <= 15:
                    hits.append((end, sign * end))
    if len(set(hits)) == 1:
        return hits[0]


def _key_flat_plan(agent, c, giver, side, slit, teeth, reach):
    """Preflight a face grip and signed turn before leaving the pickup path."""
    end, bit = teeth
    sign = 1 if giver == "right" else -1
    angle = 0.58 if sign == 1 else pi - 0.58
    # Take a shorter arc than a transverse offer. Stand off until both
    # wrists have finished rolling. The donor stays on the straight stem.
    point = np.array([sign * 0.065, -0.12, c.z + 0.14])
    # Reversing a teeth-first offer can require more than a quarter turn,
    # beyond the local IK seed's roll window. Check continuity explicitly.
    offer = solve_ik(
        c.robot[giver], point, R_downward(angle + end * pi / 2), iterations=0
    )
    if offer is None or abs(offer[5] - agent.joints(giver)[5]) > pi:
        return
    along = np.r_[direction(angle), 0]
    bow = point - 0.025 * along - [0, 0, 0.0075]
    # The teeth must point away from the circular end. The local +Y
    # direction after a rolled handoff has world bearing jaw + roll.
    toward = -bit * slit.grasp_offset
    yaw = atan2(toward[1], toward[0])
    options = []
    for roll in (-pi / 2, pi / 2):
        frame = R_side(angle, roll=roll)
        ready = solve_ik(c.robot[side], bow - 0.050 * along, frame, iterations=0)
        take = solve_ik(c.robot[side], bow, frame, iterations=0)
        if ready is None or take is None:
            continue
        target = replace(slit, xy=slit.xy + slit.grasp_offset, jaw=yaw - roll)
        height = target.h + reach - 0.034
        path = insertion_path(c, side, target, height, True, take, True)
        if path is None:
            continue
        hover = _key_hover(c, side, slit, path[0])
        if hover is None:
            continue
        cost = abs(take[5] - hover[5]) + 0.35 * abs(ready[5] - agent.joints(side)[5])
        # Prefer the roll that leaves the camera facing the teeth.
        # Its opposite face grip can wedge the bow during the turn.
        if roll < 0:
            cost += 0.6
        options.append((cost, (offer, ready, take, target, path, height)))
    if options:
        return min(options, key=lambda pair: pair[0])[1]


def _key_press(agent, c, side, target, path, height, lean):
    """Check entry 4 mm below the rim, then seat past both teeth before turning."""
    z = c.z + height
    # Correct a rotation around the face grip, keeping the bow on
    # the slot axis. Rock back above the lip before the next probe.
    _, frame = _tip_pose(c, side, path[0])
    sign = -np.sign(frame[:2, 2] @ target.grasp_offset)
    if lean is None:
        # When seen end-on the shaft has little resolvable motion.
        # Start at the usual deflection for this wrist roll.
        lean = 0.0038 if sign > 0 else 0.0
    # Lift before each change in tilt. A blocked blade starts to
    # slip even at a few tenths of a millimetre of wrist deflection.
    for i, delta in enumerate((0, 0.002, -0.002, 0.004, -0.004, 0.006)):
        shift = lean + delta
        if agent.frames > 264:
            return
        pitch = -sign * shift / 0.055
        trial = insertion_path(c, side, target, height, True, path[0], True, pitch)
        if trial is None:
            continue
        if i:
            yield move("clear opening", side, path[1], 0, 0.045, minimum=2)
        yield move("realign", side, trial[1], 0, 0.045, minimum=2)
        yield move("touch slit", side, trial[2], 0, 0.04, minimum=3)
        yield None
        path = trial
        _, frame = _tip_pose(c, side, path[2])
        err = _entry_error(agent, side, target.xy, z + 0.030, frame, True)
        if err is None or agent.aperture(side) < 0.045:
            return
        if not -0.0003 < err < 0.00009:
            continue
        # The round tip enters before the first tooth. Test the tooth
        # separately, before a full press can rotate the bow in the pads.
        yield move("check tooth", side, path[3], 0, 0.022, minimum=6)
        yield None
        err = _entry_error(agent, side, target.xy, z + 0.020, frame, True)
        if err is None or agent.aperture(side) < 0.045:
            return
        if -0.0003 < err < 0.00012:
            break
        yield move("back out", side, path[2], 0, 0.03, minimum=4)
    else:
        return
    for q in path[4:6]:
        yield move("seat tool", side, q, 0, 0.025, minimum=4)
    yield None
    err = _entry_error(agent, side, target.xy, z, frame, True)
    if err is None or abs(err) > 0.0025 or agent.aperture(side) < 0.045:
        return
    for i, q in enumerate(path[6:], 1):
        yield move("turn clockwise", side, q, 0, 0.045, minimum=4)
        if i == 3:
            yield None
            _, turned = _tip_pose(c, side, q)
            err = _entry_error(agent, side, target.xy, z, turned, True)
            if err is None or abs(err) >= 0.0025:
                return


def _watch_key(c, giver, xy, prev):
    point = np.array([np.sign(xy[0]) * 0.075, -0.311, c.z + 0.13])
    az = atan2(*(xy - point[:2])[::-1])
    for pitch in (0.19, 0.28, 0.37):
        q = solve_ik(c.robot[giver], point, R_side(az, pitch), iterations=0)
        if q is not None and abs(q[5] - prev[5]) < pi:
            return q


def _shaft_lean(view, point, frame, teeth, *, square=False):
    """Match both silhouette edges of a held shaft against a side view."""
    # A thin face grip allows rotation about the jaw. Fit signed
    # displacement at full reach using the entire exposed back edge.
    offsets = np.arange(-14, 14.1, 0.25)
    depths = np.arange(17, 56)
    ang = offsets[:, None, None] / 55
    down = np.cos(ang) * frame[:, 0] + np.sin(ang) * teeth
    p = point + depths[None, :, None] * 0.001 * down
    if np.min((p - view.org) @ view.R[:, 2]) < 0.08:
        return
    normal = np.cross(down, view.org - p)
    normal /= np.maximum(1e-9, np.linalg.norm(normal, axis=-1, keepdims=True))
    normal *= np.sign(normal @ teeth)[..., None]
    if np.mean(normal @ teeth) < 0.27:
        return

    def sample(d):
        uv = view.project(p + d * 0.001 * normal)
        return cv2.remap(view.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype(float)

    # The blade is a square bar. From an oblique view its silhouette
    # spans the projected diagonal, up to 41% wider than a face. Its
    # internal highlight can be stronger than either outer edge.
    radius = 2.5
    band = 0.875
    if square:
        cross = np.cross(down, frame[:, 1])
        radius = (
            2.5
            * (np.abs(normal @ frame[:, 1]) + np.abs((normal * cross).sum(2)))[
                ..., None
            ]
        )
        band = 0.55

    def edge(sign):
        inside = sample(sign * (radius - band))
        outside = sample(sign * (radius + band))
        diff = np.linalg.norm(inside - outside, axis=2)
        return np.minimum(100, diff)

    # The two wards interrupt the toothed edge. Downweight those
    # sections but keep the continuous back edge at full strength.
    back, face = edge(-1), edge(1)
    face[:, ((depths >= 35) & (depths <= 43)) | (depths >= 46)] *= 0.12
    scores = (back + face).mean(1)
    best = scores.argmax()
    a = offsets[best]
    if abs(a) < 13.5 and scores[best] > 25:
        return -0.001 * a


def _watch_retreat(agent, giver, xy):
    """Tuck the observing fingers out of the receiving wrist's turning arc."""
    p, r = pose(agent.obs["state"], giver)
    fingers = p + TIP * r[:, 0] + np.outer([-0.05, 0.05], r[:, 1])
    if np.linalg.norm(fingers[:, :2] - xy, axis=1).min() >= 0.105:
        return []
    # Equal shoulder and elbow increments retract the arm while keeping
    # the wrist level. Fit inside the existing six and four step moves.
    q = agent.joints(giver)
    delta = np.array([0, 1, 1, 0, 0, 0])
    return [q - travel * delta for travel in (0.12, 0.21)]


def _key_flat_handoff(agent, c, giver, side, slit, plan):
    offer, ready, take, target, path, height = plan
    agent.holding = True
    yield Step("present bow", {giver: (offer, 0), side: (ready, 0.54)}, 0.105, stay=1)
    yield move("receive bow", side, take, 0.54, 0.035, minimum=7, stay=1)
    yield move("take tool", side, take, 0, minimum=7, stay=2)
    yield None
    # A face grip encloses the thickness, not the diameter of the bow.
    if not 0.009 < agent.aperture(side) < 0.18:
        return
    point, frame = _tip_pose(c, giver, offer)
    clear = solve_ik(c.robot[giver], point + [0, 0, 0.04], frame, offer)
    if clear is None:
        return
    yield move("handoff", giver, offer, 0.46, stay=3)
    yield move("clear shaft", giver, clear, 0.46, 0.055, minimum=5)
    yield None
    if agent.aperture(side) <= 0.009:
        return
    # Pitch directly above the triangulated pivot. A last sideways
    # jog can rock the blade around the thin face grip.
    hover = path[0]
    mid = (take + hover) / 2
    point, frame = _tip_pose(c, side, mid)
    raised = solve_ik(c.robot[side], point + [0, 0, 0.075], frame, mid)
    watch = _watch_key(c, giver, target.xy, clear)
    goals = reset(agent, [giver]).goals
    if raised is not None:
        goals[side] = (raised, 0)
        yield Step("pitch tool", goals, 0.095)
        goals = {}
    if watch is not None:
        goals[giver] = (watch, 1)
    goals[side] = (hover, 0)
    yield Step("align tool", goals, 0.09, stay=3)
    yield None
    p, r = pose(agent.obs["state"], side)
    teeth = -np.r_[target.grasp_offset, 0] / np.linalg.norm(target.grasp_offset)
    lean = (
        _shaft_lean(
            agent.camera.wrists[giver], p + TIP * r[:, 0], r, teeth, square=True
        )
        if watch is not None
        else None
    )
    retreat = _watch_retreat(agent, giver, target.xy) if watch is not None else []
    for step in _key_press(agent, c, side, target, path, height, lean):
        if retreat and step is not None and step.label in ("check tooth", "seat tool"):
            step.goals[giver] = (retreat.pop(0), 0.25)
        yield step


def _key_pickup(agent, c, scene):
    """Keep the standard pickup, including its retry and observation barriers."""
    item, head, axis = scene
    side, giver = arms(c, head.xy, head.xy)
    program = insert_tool(agent, c, scene, True)
    refined, vec = item, axis
    scan = None
    slit = None
    view = None
    while True:
        try:
            step = next(program)
        except StopIteration as done:
            return done.value
        if step is not None and step.label == "inspect shaft":
            scan = step.goals
        if (
            step is not None
            and step.label == "present and approach"
            and slit is not None
        ):
            point, grip = pose(agent.obs["state"], giver)
            if refined.grasp_offset is not None:
                end = np.sign(vec @ grip[:2, 2])
                teeth = end, np.sign(refined.grasp_offset @ [-vec[1], vec[0]])
            else:
                teeth = _key_teeth(
                    agent.camera.wrists[giver], point + TIP * grip[:, 0], grip
                )
            if teeth is not None:
                # The head can clip the bow. Use the full blade reach
                # from the face grip, independent of the head silhouette.
                reach = 0.056
                plan = _key_flat_plan(agent, c, giver, side, slit, teeth, reach)
                if plan:
                    return (
                        yield from _key_flat_handoff(agent, c, giver, side, slit, plan)
                    )
        yield step
        if step is None and scan is not None:
            camera = agent.camera
            if giver in scan:
                refined, vec = shaft_center(camera, giver, item, axis)
            if side in scan:
                seen = _key_slit(camera, side, head)
                if seen is not None:
                    if slit is not None:
                        seen = _stereo(slit, seen, view, camera.wrists[side])
                    slit, view = seen, camera.wrists[side]
            scan = None
