"""Desk geometry, instance grouping and an opponent-gated Mahjong turn."""

from dataclasses import replace
from itertools import combinations, permutations
from math import pi

import cv2
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

from .arm import TIP, R_downward, pose, rot, solve_ik, unwrap
from .dynamic_mem import (
    HomeGate,
    basket_drop,
    distance,
    loose_items,
    signature,
)
from .motion import Step, clear_view, down, move, reset, transfer
from .pens import barrels
from .regions import channels, components
from .skills import Job, arms, direction
from .vision import unique, wrist_servo_refine


def slender(a):
    return a.l > 0.08 and a.w < 0.037 and a.l > 4.35 * a.w


def watch_bands(c, h, s, v, front):
    """Find the circular strap even when highlights split its outline."""
    rows, cols = v.shape
    scale = cols / 640
    stop = min(rows, front + round(135 * scale))
    region = np.s_[front:stop]
    if stop - front < 40 * scale:
        return
    # A fitted circle with bare wood inside and outside distinguishes a
    # metal band from a dark rectangular camera or a silver reflection.
    wood = ((2 <= h) & (h < 21) & (s > 80) & (v > 62) & (v < 217))[region]
    image = cv2.GaussianBlur(c.rgb[region], (3, 3), 0.75)
    edge = cv2.dilate(cv2.Canny(image, 48, 100), np.ones((3, 3), np.uint8)) / 255
    n = round(21 * scale)
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    r = np.hypot(x, 1.08 * y) / scale

    def avg(img, mask):
        return cv2.filter2D(np.float32(img), -1, np.float32(mask) / mask.sum())

    inside = avg(wood, r < 7)
    outside = avg(wood, (r > 18) & (r < 21))
    rim = np.maximum.reduce([avg(edge, abs(r - k) < 1) for k in range(11, 17)])
    score = (
        rim
        + 0.25 * (inside + outside)
        - 0.15 * avg(edge, r < 6)
        - 0.30 * avg(wood, (r > 10) & (r < 15))
    )
    peaks = (score == cv2.dilate(score, np.ones((n, n), np.uint8))) & (inside > 0.19)
    mask = np.zeros_like(v)
    for j, i in zip(*np.where(peaks & (score > 1.075))):
        if not 0.14 * cols < i < 0.86 * cols or j < 12 * scale:
            continue
        # Textured paint can have strong edges all around a wheel.
        y = j + front
        k = round(14 * scale)
        patch = np.s_[y - k : y + k, i - k : i + k]
        paint = (s[patch] > 120) & ((h[patch] < 4) | (h[patch] > 19)) & (v[patch] > 94)
        if paint.mean() < 0.10:
            cv2.circle(mask, (i, y), k, 1, -1)
    for a in components(c, mask, 0.010):
        if 0.042 < a.w and a.l < 0.086 and abs(a.xy[0]) < 0.475:
            yield replace(a, jaw=0, w=0.061, l=0.068)


def basket_scene(c, known_bins=None):
    h, s, v, ok = channels(c)
    masks = [
        (s < 61) & (v > 171),
        (h > 94) & (h < 134) & (s > 140),
        (s > 163) & (v > 125) & ((h < 5) | (h > 168)),
    ]
    bins = []
    for mask in masks:
        for a in components(c, mask & ok, 0.054, 850, 6):
            if 0.126 < a.w < 0.32 and 0.17 < a.l < 0.412 and a.solid > 0.68:
                bins.append(a)
    if len(bins) < 3:
        # A filled basket may lose its original color contour. It has
        # not moved, so the opening view still bounds the cleanup area.
        if known_bins is None:
            return [], []
        bins = known_bins
    bins = sorted(sorted(bins, key=lambda a: -a.w * a.l)[:3], key=lambda a: a.xy[0])
    front = max(
        cv2.boundingRect(a.contour)[1] + cv2.boundingRect(a.contour)[3] for a in bins
    )
    # The front wall hides the top edge of a camera in projection.
    # Clip at each rim separately, leaving a narrow overlap for black cases.
    strip = np.zeros_like(ok)
    for b in bins:
        x, y, width, height = cv2.boundingRect(b.contour)
        lip = y + height
        strip[lip - 7 :, x : x + width] = True
    # A camera touching a dark finger/shadow still has a matte gray top.
    top = cv2.morphologyEx(
        np.uint8(ok & (s < 95) & (v > 40) & (v < 95)),
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8),
    )
    # Cases lit from the side have a silver top. Fit it on the lid
    # plane, but keep the physical pickup at half the case height.
    silver = cv2.morphologyEx(
        np.uint8(ok & (s < 85) & (v > 38) & (v < 155)),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    cameras = [
        replace(a, h=0.044)
        for a in components(c, silver, 0.041, 75, 3)
        if 0.028 < a.w < 0.055
        and 0.054 < a.l < 0.085
        and a.solid > 0.84
        and np.ptp(a.color) < 13
        and abs(a.xy[0]) < 0.45
        and -0.32 < a.xy[1] < 0.07
        and cv2.boundingRect(a.contour)[1] >= front - 7
    ]
    cameras += [
        replace(a, h=0.044)
        for a in components(c, top, 0.034, 68, 3)
        if 0.028 < a.w < 0.065
        and 0.052 < a.l < 0.085
        and a.solid > 0.70
        and abs(a.xy[0]) < 0.45
        and -0.32 < a.xy[1] < 0.072
        and np.ptp(a.color) < 14
        and cv2.boundingRect(a.contour)[1] >= front - 8
    ]
    cameras += [
        replace(a, h=0.044)
        for a in components(c, strip & ok & (v < 85), 0.022, 95, 3)
        if 0.028 < a.w < 0.086
        and 0.054 < a.l < 0.108
        and a.solid > 0.79
        and abs(a.xy[0]) < 0.46
        and a.xy[1] > -0.32
        and a.color.mean() < 78
    ]
    # The two visible ends of a matte lid can be separated by a
    # parked finger. Require a dark bridge across the missing pixels.
    fragments = [
        a
        for a in components(c, ok & (v < 90) & (s < 95) & (v > 32), 0.039, 22, 2)
        if 0.009 < a.w < 0.04
        and 0.017 < a.l < 0.044
        and a.solid > 0.68
        and -0.21 < a.xy[1] < 0.02
        and abs(a.xy[0]) < 0.43
    ]
    for a, b in combinations(fragments, 2):
        if not 0.033 < np.linalg.norm(a.xy - b.xy) < 0.061 or max(a.w, b.w) < 0.023:
            continue
        hull = cv2.convexHull(np.vstack((a.contour, b.contour)))
        mask = np.zeros_like(v)
        cv2.fillConvexPoly(mask, hull, 1)
        if (v[mask > 0] < 94).mean() > 0.96:
            cameras.extend(
                replace(obj, h=0.044)
                for obj in components(c, mask, 0.039)
                if 0.053 < obj.l < 0.089 and 0.024 < obj.w < 0.051
            )
    # Include the full silhouette at a rim. When the face is turned
    # away only the long gray back and stubby limbs remain visible.
    backs = [
        replace(a, h=0.052)
        for a in components(c, strip & ok & (v < 109) & (s < 138), 0.029, 115, 4)
        if 0.105 < a.l < 0.165
        and 0.048 < a.w < 0.093
        and a.solid > 0.67
        and a.xy[1] > -0.015
        and toy_like(c, a)
    ]
    ok[: front + 1] = False
    # A loop encloses wood. Its median color can be brown, and the
    # two halves of a green strap can each be too slim for 'edges'.
    # Fit the combined outline on the strap plane before fitting shadows.
    # The green strap and metal dial can form a long component with
    # the shadow under a neighbouring toy. Start from the strap itself.
    strap = (h > 36) & (h < 74) & (s > 57) & (v > 40) & (v < 156)
    loops = []
    for a in components(c, strap & ok, 0.010, 23, 5):
        if 0.027 < a.l < 0.077 and a.w < 0.068:
            x, y, w, height = cv2.boundingRect(a.contour)
            box = np.s_[y - 5 : y + height + 6, x - 5 : x + w + 6]
            if ((v[box] > 175) & (s[box] < 75)).mean() < 0.13:
                loops.append(replace(a, w=0.055, l=0.064))
    loops.extend(watch_bands(c, h, s, v, front))
    band = (v < 100) | (s < 96) | (h > 30)
    for a in components(c, band & ok, 0.010, 40, 5):
        if not (0.042 < a.w <= a.l < 0.084 and a.l < 1.53 * a.w):
            continue
        hue, sat, val = object_hsv(c, a)
        wood = (hue < 22) & (sat > 93) & (val > 98)
        if (
            wood.mean() > 0.18
            and (val > 168).mean() < 0.14
            and (val < 105).mean() > 0.08
        ):
            loops.append(a)
    # Recover objects independently. In the union mask, a toy car's red
    # body touches its shadow, which can look like a second black pen.
    colors = ((h > 18) | (h < 4)) & (s > 65) & (v > 92)
    light = (s < 96) & (v > 176)
    # Cream faces and colorful shells at the table edges may be clipped by
    # the conservative arm envelope. Exclude the achromatic fingers.
    body = (light & ((s > 16) | ok)) | (colors & ((v > 116) | ok))
    body[: front + 1] = False
    toys = [
        a
        for mask in (body, body & light & (s > 17))
        for a in loose_items(c, mask)
        if a.w > 0.031 and a.l < 0.16 and a.solid > 0.44 and a.l < 3.4 * a.w
    ]
    # Dark gray plush can fragment at the neck where the ears and
    # cream mask are brighter than the torso. Reconnect those pixels
    # before fitting the long axis. Keep small rectangular devices apart.
    plush = ((v < 120) & (s < 135) & (v > 42)) | ((s < 85) & (v > 165))
    dolls = [
        a
        for mask in ((s < 92) & (v > 45), plush)
        for a in loose_items(c, ok & mask)
        if 0.043 < a.w < 0.098
        and 0.09 < a.l < 0.178
        and a.solid > 0.61
        and a.l < 2.9 * a.w
        and toy_like(c, a)
    ]
    dark = [
        a
        for threshold in (104, 98)
        for a in loose_items(c, ok & (v < threshold))
        if a.w > 0.026
        and a.l < 0.16
        and a.solid > 0.4
        and np.percentile(v[a.contour[:, 0, 1], a.contour[:, 0, 0]], 5) < 80
    ]
    # A watch band or the matte top of a charger can survive occlusion
    # even when its dark outline merges with another shadow.
    edges = [
        a
        for mask in ((s < 92) & (v > 45), (h >= 37) & (h < 91) & (s > 24) & (v > 52))
        for a in components(c, mask & ok, 0.019, 36, 4)
        if 0.030 < a.w
        and a.l < 0.084
        and np.mean(a.color) < 120
        and a.solid > 0.52
        and a.xy[1] > -0.17
    ]
    shafts = [a for a in barrels(c, ok) if slender(a)]
    # A thin pen may be interrupted by a finger or separated from its
    # gold clip. Close only the bright or black-and-gold mask across it.
    clip = (h >= 13) & (h < 39) & (v > 165) & (s > 47)
    for mask, kernel in (
        ((s < 80) & (v > 170), 10),
        (((s < 85) & (v > 40) & (v < 125)) | clip, 4),
    ):
        for a in components(c, ok & mask, 0.008, 45, kernel):
            if 0.105 < a.l < 0.199 and a.w < 0.029 and a.solid > 0.54 and slender(a):
                shafts.append(a)
    # A dark pen can merge with a fingertip. Join two separated
    # reflections only if the whole intervening barrel is dark.
    caps = [
        a
        for a in components(c, ok & (s < 110) & (v > 141), 0.008, 2, 2)
        if 0.004 < a.l < 0.029 and a.xy[1] > -0.26
    ]
    for a, b in combinations(caps, 2):
        if not 0.115 < np.linalg.norm(a.xy - b.xy) < 0.175:
            continue
        uv = np.rint(
            c.project(np.c_[np.linspace(a.xy, b.xy, 21), np.full(21, c.z + 0.008)])
        ).astype(int)
        if (v[uv[3:-3, 1], uv[3:-3, 0]] < 80).mean() < 0.93:
            continue
        mask = np.zeros_like(v)
        cv2.line(mask, uv[0], uv[-1], 1, 5)
        shafts.extend(components(c, mask, 0.008, 45))
    # Remove rim shadows before suppressing overlaps. Otherwise a long
    # shadow can hide a short black case touching the same wall.
    shafts = [a for a in shafts if not rim_shadow(c, a)]
    items = []
    for a in (
        loops + dolls + backs + unique(shafts, 0.049) + toys + cameras + dark + edges
    ):
        # A deflected plush can reach the lateral edge. Require the
        # bright face as well as the large body beyond the usual strip.
        edge_plush = (
            known_bins is not None
            and a.l > 0.090
            and a.w > 0.045
            and a.color.mean() > 135
            and a.xy[1] > -0.19
        )
        if (
            abs(a.xy[0]) > (0.549 if edge_plush else 0.476)
            or a.xy[1] < -0.32
            or a.w > 0.106
        ):
            continue
        if (
            a in toys
            and a.l < 0.08
            and a.color[0] - a.color[2] > 48
            and np.std(v[a.contour[:, 0, 1], a.contour[:, 0, 0]]) < 9
        ):
            continue  # a flat patch of illuminated wood
        # A long pen can run beside a watch. Its bounding circle covers
        # both straps even when the barrel is clear of the entire loop.
        if any(
            np.linalg.norm(a.xy - b.xy) < max(0.052, 0.48 * b.l)
            and not (
                (a in loops or slender(a))
                and slender(b)
                and abs((a.xy - b.xy) @ direction(b.jaw)) > 0.5 * a.w + 0.008
            )
            for b in items
        ):
            continue
        # A partially occluded face alone is too small for a reliable
        # pinch. Prefer the neutral body when the two overlap.
        if (
            a in toys
            and a.l < 0.057
            and any(np.linalg.norm(a.xy - b.xy) < 0.079 and b.l > 0.065 for b in dark)
        ):
            continue
        # A shadow below a basket can pick up the red hue of the rim.
        # A smooth patch of timber has no contrasting outline or trim.
        if a.color[0] - a.color[2] > 40:
            _, _, value = object_hsv(c, a)
            lo, hi = np.percentile(value, (2, 98))
            if (lo > 76 and hi - lo < 60) or (
                159 < a.color[0] < 196
                and 112 < a.color[1] < 155
                and 88 < a.color[2] < 130
                and (value > 210).mean() < 0.17
            ):
                continue
        # A pale face and its blue body can be separate blobs. Do
        # not relay the body a second time after grasping the plush.
        if a.l < 0.072 and any(
            b.l > 0.107
            and not slender(b)
            and np.linalg.norm(a.xy - b.xy) < 0.072
            and toy_like(c, b)
            and not vehicle(c, b)
            for b in items
        ):
            continue
        items.append(a)
    # A yellow body and a dark band can share one shadow. Refit just
    # the overlong detections when the paint reveals a much shorter car.
    gold = (h > 19) & (h < 34) & (s > 104) & (v > 111)
    for car in components(c, gold & ok, 0.017, 105, 4):
        if not (0.031 < car.w < 0.065 and 0.050 < car.l < 0.106 and car.solid > 0.61):
            continue
        for i, a in enumerate(items):
            if (
                not slender(a)
                and a.l > 1.60 * car.l
                and np.linalg.norm(car.xy - a.xy) < 0.041
            ):
                items[i] = car
                break
    return bins, items


def object_hsv(c, a):
    # A dark figurine often has a small bright face, unlike a charger.
    x, y, w, h = cv2.boundingRect(a.contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(a.contour) - np.int32([x, y]), 1)
    hsv = cv2.cvtColor(c.rgb[y : y + h, x : x + w], cv2.COLOR_RGB2HSV)[mask > 0]
    return hsv.T


def vehicle(c, a):
    # Saturated, contiguous paint survives even on a striped roof.
    hue, sat, val = object_hsv(c, a)
    paint = (hue < 8) | (hue > 170) | ((hue > 16) & (hue < 38))
    return ((sat > 115) & (val > 84) & paint).mean() > 0.26


def toy_like(c, a):
    # A loop enclosing the table has already supplied stronger evidence
    # than the highlights on a polished watch dial.
    hue, sat, val = object_hsv(c, a)
    # The underside of a tipped cyan vehicle is still painted. Its
    # shadow and wheels can close a loop around the coloured chassis.
    cyan = (hue >= 78) & (hue < 104) & (sat > 54) & (val > 62)
    if cyan.mean() > 0.17 and a.l < 0.122:
        return True
    if a.h == 0.020 and 0.042 <= a.w <= a.l < 0.084:
        return False
    strap = (hue > 36) & (hue < 74) & (sat > 57) & (val < 156)
    if a.l < 0.102 and strap.mean() > 0.07 and (val > 175).mean() < 0.16:
        return False
    paint = ((hue > 17) | (hue < 4)) & (sat > 72) & (val > 101)
    face = (val > 168) & (sat < 88)
    # White plastic alone does not make a toy. Look for a contrasting
    # cream face or textured, rounded shell rather than a flat white box.
    fur = (val < 138) & (sat < 132)
    plush = a.l > 0.076 and face.mean() > 0.05 and fur.mean() > 0.15
    return (
        plush
        or (
            0.104 < a.l < 0.174
            and 0.042 < a.w < 0.094
            and a.solid > 0.72
            and fur.mean() > 0.50
            and (val < 36).mean() < 0.27
        )
        or paint.mean() > 0.19
        or (face.mean() > 0.23 and (a.solid < 0.91 or np.std(val) > 30))
        or (a.l > 0.098 and face.mean() > 0.035 and a.solid < 0.94)
    )


def sort_kind(c, a):
    if slender(a):
        return "pen"
    if a.h == 0.020 and 0.042 <= a.w <= a.l < 0.086:
        return "watch"
    hue, sat, val = object_hsv(c, a)
    green = (hue > 36) & (hue < 74) & (sat > 57) & (val < 156)
    if a.l < 0.096 and green.mean() > 0.09 and (val > 175).mean() < 0.22:
        return "watch"
    # Cream wood and the face of a rabbit can be almost the same
    # color. The wooden body lacks both blue clothes and dark fur.
    blue = (hue >= 98) & (hue < 135) & (sat > 90)
    cyan = (hue >= 78) & (hue < 105) & (sat > 35) & (val > 65)
    wooden = (
        (val > 198).mean() > 0.38
        and a.l > 0.085
        and blue.mean() < 0.04
        and (val < 90).mean() < 0.10
        and a.l < 0.142
    )
    if wooden or cyan.mean() > 0.12:
        return "car"
    # At oblique angles the chrome chassis reflects dark wood, leaving
    # only a narrow band of saturated gold along the roof.
    gold = (hue > 17) & (hue < 37) & (sat > 122) & (val > 87)
    if gold.mean() > 0.16:
        return "car"
    if not toy_like(c, a):
        return "camera"
    if vehicle(c, a):
        return "car"
    if a.w < 0.055 and ((val > 165) & (sat < 80)).mean() < 0.08:
        return "camera"
    return "plush"


def categories(c, bins, items):
    if len(bins) != 3 or not items:
        return []
    by_kind = {}
    for a in items:
        by_kind.setdefault(sort_kind(c, a), []).append(a)
    pens = by_kind.get("pen", [])
    watches = by_kind.get("watch", [])
    cases = by_kind.get("camera", [])
    cars = by_kind.get("car", [])
    animals = by_kind.get("plush", [])
    toys = animals + cars
    devices = watches + cases
    # Keep distinct categories apart even when they share a broad
    # appearance (two types of toy or two dark wearable/handheld items).
    if watches and cases and not pens:
        return [toys, watches, cases]
    if watches and cases and not toys:
        return [watches, pens, cases]
    if cars and animals:
        if pens and not devices:
            return [animals, pens, cars]
        if devices and not pens:
            return [animals, cars, devices]
    if (
        pens
        or len(items) < 3
        or (toys and devices)
        or any(a.solid < 0.92 for a in toys)
    ):
        return [toys, pens, devices]
    # Unfamiliar assortments without writing tools still need three groups.
    features = [signature(c, a) for a in items]
    costs = [distance(x, y, True) for x, y in combinations(features, 2)]
    labels = cut_tree(linkage(costs, method="average"), n_clusters=3).ravel()
    groups = [[a for a, k in zip(items, labels) if k == i] for i in range(3)]

    def travel(order):
        return sum(
            np.linalg.norm(a.xy - b.xy) for group, b in zip(order, bins) for a in group
        )

    return list(min(permutations(groups), key=travel))


def sort_drop(agent, a, slot, items, staging=False):
    """Use a single lift and release above the basket when one arm spans it."""
    c = agent.camera
    thin = slender(a)
    low = (
        not thin
        and a.l < 0.084
        and (a.h <= 0.020 or (a.h < 0.041 and np.mean(a.color) < 100))
    )
    z = np.clip(a.h * 0.48, 0.007, 0.04)
    if low:
        z = 0.009
    if thin:
        # Keep the successful first pass. On cleanup, let the finger
        # pads straddle the barrel without scraping the table.
        z = 0.0085 if "outside" in agent.mem else 0.0065
        # Measure on the shaft plane, independent of the detection mask.
        xy, dims, angle = cv2.minAreaRect(c.xy(a.contour[:, 0], z).astype("f"))
        jaw = np.deg2rad(angle) + (pi / 2 if dims[0] > dims[1] else 0)
        shift = a.xy - c.xy(cv2.minAreaRect(a.contour)[0], a.h / 2)
        a = replace(a, xy=np.array(xy) + shift, jaw=jaw)
    light_pen = thin and np.mean(a.color) > 155
    opening = 0.49 if thin else 1.0
    if light_pen and a.xy[1] > -0.095 and "outside" in agent.mem:
        opening = 0.32
    if low or (not thin and a.w < 0.059 and a.l > 0.07 and a.h < 0.041):
        opening = min(1.0, (a.w + 0.019) / 0.088)
    if not thin and a.xy[1] > -0.078 and a.l < 0.074 and a.h == 0.044 and a.w > 0.043:
        # Approach a short case touching a basket with both fingertips
        # parallel to the lip. The rear pad otherwise lands on the rim.
        a = replace(a, jaw=0, xy=a.xy - [0, 0.004])
    # An extended cross-body pickup can drive one jaw into the table
    # while the opposite jaw is still above the case. Hand off flat
    # objects in the common vertical workspace once it is clear.
    if not staging and not thin and a.xy[0] * slot[0] < -0.043:
        spots = [np.array([x, -0.218]) for x in (0, -0.058, 0.058)]

        def gap(p):
            return min(
                (np.linalg.norm(p - b.xy) - b.l / 2 for b in items if b is not a),
                default=1,
            )

        meet = max(spots, key=gap)
        if gap(meet) > a.l / 2 + 0.012:
            if not (yield from sort_drop(agent, a, meet, items, staging=True)):
                return False
            # Reacquire the case after the relay. The releasing hand
            # can yaw it or leave it a finger width away from the target.
            a = replace(a, xy=meet)
            if a.h >= 0.041 and a.l < 0.105:
                yield clear_view(agent)
                yield None
                agent.last = None
                _, loose = basket_scene(agent.camera)
                cases = [
                    b
                    for b in loose
                    if not slender(b)
                    and b.l < 0.11
                    and np.linalg.norm(b.xy - meet) < 0.057
                ]
                if cases:
                    a = min(cases, key=lambda b: np.linalg.norm(b.xy - meet))

    for side in arms(c, a.xy, a.xy):
        # Favor the near half of distant bins, without moving a pen
        # lengthwise toward a side wall.
        reach = np.linalg.norm(slot - c.robot[side][0][:2])
        drop = slot - [0, np.clip(reach - 0.66, 0, 0.035)]
        path = []
        q = agent.joints(side)
        for p, height, yaw in (
            (a.xy, 0.108, a.jaw),
            (a.xy, z, a.jaw),
            (a.xy, 0.152, a.jaw),
            (drop, 0.152, pi / 2 if thin else a.jaw),
            (drop, z + 0.003 if staging else 0.101, pi / 2 if thin else a.jaw),
        ):
            q = down(c, side, p, height, yaw, q)
            if q is None:
                break
            path.append(q)
        if len(path) != 5:
            continue
        hover = move("hover", side, path[0], opening, 0.13)
        if agent.last and agent.last != side:
            # Overlap empty transit only when both tools stay on their
            # own sides of the table. Serialize cross-table moves.
            if (a.xy[0] if side == "right" else -a.xy[0]) > 0.11 and agent.mem.get(
                "local_drop"
            ):
                hover.goals.update(reset(agent, [agent.last]).goals)
            else:
                yield reset(agent, [agent.last])
        agent.last = side
        agent.mem["local_drop"] = (drop[0] if side == "right" else -drop[0]) > 0.11
        yield hover
        yield move("touch", side, path[1], opening, 0.067, 2)
        yield move("pinch", side, path[1], 0, stay=5)
        yield move("lift", side, path[2], 0, 0.073, 1)
        yield None
        if agent.aperture(side) < (0.008 if thin else 0.025):
            yield move("miss", side, path[2], 1)
            return False
        # A thin barrel can slip while the wrist tilts toward the
        # centre basket. Let the tool settle before opening.
        # A smooth case can be flung past the rim on a long carry,
        # especially when the last joint also turns during a relay.
        case = not thin and (a.h == 0.044 or a.color.mean() < 95)
        gentle = staging or case or light_pen or (not thin and a.w > 0.061)
        yield move(
            "carry", side, path[3], 0, 0.067 if gentle else 0.108, 2 if case else 1
        )
        yield None
        if agent.aperture(side) < (0.008 if thin else 0.025):
            yield move("miss", side, path[3], 1)
            return False
        yield move("lower", side, path[4], 0, 0.067, 2 if light_pen or case else 0)
        yield move("stage" if staging else "release", side, path[4], 1, stay=3)
        yield move("withdraw", side, path[3], 1, 0.13)
        return True
    agent.mem["local_drop"] = False
    if staging:
        return False
    # Preserve the two-arm relay for widely separated endpoints.
    if thin:
        a = replace(a, h=z / 0.48)
    return (yield from basket_drop(agent, a, slot, items))


# Rim shadows can have the width of a pen. Reject horizontal
# strips directly below a basket with no bright cap or dark ink.
def rim_shadow(fresh, obj):
    if not slender(obj) or abs(np.cos(obj.jaw)) > 0.08:
        return False
    _, _, val = object_hsv(fresh, obj)
    return (
        obj.xy[1] > -0.065
        and np.percentile(val, 97) < 150
        and np.percentile(val, 3) > 46
    )


def classify_objects(agent, c):
    # Move both fingers beyond the loose objects before segmenting.
    opening = clear_view(agent)
    opening.label = "expose edges"
    for side, sign in (("left", 1), ("right", -1)):
        q = opening.goals[side][0]
        q[0] = np.clip(q[0] + sign * 0.42, -2.9, 2.9)
    yield opening
    yield None
    c = agent.camera
    bins, items = basket_scene(c)
    groups = categories(c, bins, items)
    initial = c.rgb.copy()
    agent.mem["categories"] = groups
    attempted = []
    if not groups:
        return
    # Freeze the semantic map before the first transfer. After a handoff
    # only one member of a category may remain visible.
    mapping = {sort_kind(c, a): i for i, group in enumerate(groups) for a in group}
    generic = len(mapping) < 3 and all(groups)
    destinations = (0, 1, 2)
    if all(groups) and (
        {"car", "plush"} <= mapping.keys() or {"camera", "watch"} <= mapping.keys()
    ):

        def travel(order):
            cost = 0
            for group, i in zip(groups, order):
                for obj in group:
                    target = bins[i].xy
                    cost += np.linalg.norm(obj.xy - target)
                    if obj.xy[0] * target[0] < -0.043:
                        cost += 0.65
            return cost

        destinations = min(permutations(destinations), key=travel)

    def assignment(view, other):
        kind = sort_kind(view, other)
        if generic:
            feature = signature(view, other)
            index = min(
                range(3),
                key=lambda i: min(
                    distance(feature, signature(c, x), True) for x in groups[i]
                ),
            )
        elif kind in mapping:
            index = mapping[kind]
        elif kind == "plush" and "watch" in mapping and other.l < 0.102:
            # A watch lying on its side shows a bright silver dial in
            # place of the hole that identified the strap at pickup.
            index = mapping["watch"]
        elif "car" in mapping and kind == "camera" and other.l < 0.11:
            # An upside-down vehicle exposes a flat black chassis.
            index = mapping["car"]
        else:
            index = next(
                (i for i, group in enumerate(groups) if not group),
                1 if kind == "pen" else 0 if kind in ("plush", "car") else 2,
            )
        return destinations[index]

    def fits(obj, dst):
        relay = not slender(obj) and obj.xy[0] * dst[0] < -0.043
        # Include the withdrawal and home pose in the 139-chunk budget.
        return agent.frames + (203 if relay else 116) <= 139 * 8

    for index, group in zip(destinations, groups):
        b = bins[index]
        # Complete the easy same-side lifts before cross-table relays.
        landed = 0
        order = sorted(group, key=lambda a: np.linalg.norm(a.xy - b.xy))
        # Expose the outside barrel of two touching pens before lifting
        # the inner one. Otherwise a finger sweeps its neighbour away.
        if (
            len(order) == 2
            and all(slender(a) for a in order)
            and np.linalg.norm(order[0].xy - order[1].xy) < 0.172
            and abs(np.sin(order[0].jaw - order[1].jaw)) > 0.8
        ):
            order.reverse()
        for i, a in enumerate(order):
            slot = b.xy + (
                [0, (1 - i % 3) * (0.018 if np.mean(a.color) > 155 else -0.024)]
                if slender(a)
                else [(i % 3 - 1) * 0.032, -0.023]
            )
            if len(group) >= 3 and not slender(a):
                # Spread successive toys over the basket floor. A pile
                # against the front lip can eject the next plush or car.
                offsets = ((-0.052, -0.023), (0.052, -0.023), (0, 0.012))
                slot = b.xy + offsets[landed % 3]
            if not fits(a, slot):
                continue
            placed = yield from sort_drop(agent, a, slot, items)
            if (
                not placed
                and agent.frames < 755
                and not np.array_equal(agent.camera.rgb, initial)
            ):
                # Localize again after a deflection, before leaving this basket.
                yield clear_view(agent)
                yield None
                agent.last = None
                fresh = agent.camera
                _, loose = basket_scene(fresh, bins)
                nearby = [
                    x
                    for x in loose
                    if np.linalg.norm(x.xy - a.xy) < 0.095
                    and bins[assignment(fresh, x)] is b
                ]
                if nearby:
                    a = min(nearby, key=lambda x: np.linalg.norm(x.xy - a.xy))
                    placed = yield from sort_drop(agent, a, slot, loose)
            landed += int(bool(placed))
            attempted.append((a, slot, placed))

    if not bins:
        return
    # A closed grasp at carry height does not certify a drop. Inspect
    # again even after apparent success, preserving the opening assignment
    # across occlusions. Stop on an empty table or an exhausted budget.
    previous = initial
    verify = False
    while agent.frames < 1050:
        clear = clear_view(agent)
        if verify:
            # A second parking angle reveals the strip behind either
            # fingertip after the last apparently successful release.
            clear.label = "verify drops"
        for side, sign in (("left", 1), ("right", -1)):
            clear.goals[side][0][0] = np.clip(
                clear.goals[side][0][0] + sign * (0.27 if verify else 0.42), -2.9, 2.9
            )
        yield clear
        yield None
        agent.last = None
        fresh = agent.camera
        _, outside = basket_scene(fresh, bins)
        # A deflected white pen can project behind the base. Grasp only
        # the exposed shaft, retaining the original length for routing.
        if verify and not outside and agent.frames <= 960:
            _, s, v, _ = channels(fresh)
            outside = [
                replace(b, l=a.l)
                for b in components(fresh, (s < 70) & (v > 145), 0.008)
                if b.xy[1] < -0.32
                and 0.28 < abs(b.xy[0]) < 0.41
                and 0.05 < b.l < 0.15
                and 0.010 < b.w < 0.022
                and b.solid > 0.80
                for a in items
                if slender(a) and np.linalg.norm(a.color - b.color) < 28
            ][:1]
        agent.mem["outside"] = outside
        if not outside:
            return
        unchanged = np.array_equal(fresh.rgb, previous)
        previous = fresh.rgb.copy()
        recovery = []
        for other in outside:
            index = assignment(fresh, other)
            if attempted:
                a, original_slot, placed = min(
                    attempted, key=lambda row: np.linalg.norm(row[0].xy - other.xy)
                )
                if np.linalg.norm(other.xy - a.xy) < 0.049:
                    if placed and unchanged:
                        continue
                    # Proximity alone is ambiguous when a drop lands
                    # where a different category was just picked up.
                    if generic or (
                        not placed
                        and np.linalg.norm(other.xy - a.xy) < 0.030
                        and slender(other) == slender(a)
                    ):
                        index = min(
                            range(3),
                            key=lambda i: np.linalg.norm(bins[i].xy - original_slot),
                        )
                    if slender(other):
                        offset = 0.010 * direction(other.jaw + pi / 2)
                        if other.xy[1] > -0.095:
                            # Take the exposed end farther from the rim.
                            offset *= -3 if offset[1] > 0 else 3
                        other = replace(other, xy=other.xy + offset)
                    elif (
                        not placed
                        and index == 2
                        and len(outside) <= 2
                        and -0.080 < other.xy[1] < 0.055
                        and other.color.mean() < 78
                        and 0.035 < other.w <= other.l < 0.083
                    ):
                        # Clear the lip with both pads on a missed case.
                        other = replace(other, xy=other.xy - [0, 0.008], jaw=0, h=0.044)
                    elif other.h < 0.041 and other.l < 0.086:
                        other = replace(other, jaw=other.jaw + pi / 2)
                    elif other.h >= 0.041 and other.l < 0.09:
                        # A camera can land on its side. Try the other
                        # axis only when the case fits between open jaws.
                        other = replace(
                            other,
                            jaw=other.jaw + (pi / 2 if other.l < 0.073 else 0),
                            h=0.041,
                        )
            recovery.append((index, other))
        progressed = False
        verify = True
        # Finish a staged pickup before investigating shadows at the lip.
        for index, other in sorted(
            recovery,
            key=lambda pair: (slender(pair[1]) and pair[1].xy[1] > -0.059, pair[0]),
        ):
            slot = bins[index].xy
            if not fits(other, slot):
                continue
            placed = yield from sort_drop(agent, other, slot, outside)
            attempted.append((other, slot, placed))
            verify &= placed
            progressed = True
        if not progressed or unchanged:
            return


def frame_center(c, board):
    # Fit two fine horizontal edges just beyond the keyboard, even if the clock
    # hides one of the corners. Fallback is relative to the monitor footprint.
    h, w = c.rgb.shape[:2]
    lines = cv2.HoughLinesP(
        cv2.Canny(c.rgb, 23, 46), 1, pi / 180, 24, minLineLength=w * 0.086, maxLineGap=6
    )
    edges = []
    if lines is not None:
        for x, y, u, v in lines.reshape(-1, 4):
            if (
                0.43 * w < x < 0.58 * w
                and 0.55 * w < u < 0.71 * w
                and 0.35 * h < y < 0.49 * h
                and abs(y - v) < 5
            ):
                edges.append(np.array([x + u, y + v]) / 2)
    # The clock often hides the left end of the back edge. Anchor x to
    # the long front edge instead of averaging two truncated segments.
    pairs = [
        (p, q)
        for p, q in permutations(edges, 2)
        if 0.054 * h < q[1] - p[1] < 0.087 * h
        and abs(q[0] - p[0]) < 0.066 * w
        and abs(q[0] - 0.566 * w) < 0.022 * w
    ]
    if pairs:
        p, q = min(pairs, key=lambda pq: abs(pq[1][0] - 0.566 * w))
        return c.xy([q[0], (p[1] + q[1]) / 2], 0)
    return c.xy(
        [0.566 * w, min(0.427 * h, cv2.boundingRect(board.contour)[1] - 0.06 * h)], 0
    )


def figure_base(c, h, s, v, ok):
    """Localize the foot on the desk, avoiding parallax from the tall head."""
    rows, cols = h.shape
    roi = np.zeros_like(ok)
    roi[
        round(0.38 * rows) : round(0.59 * rows), round(0.04 * cols) : round(0.31 * cols)
    ] = True
    # Use the pot itself even when the stem overlaps the frame or the
    # upper part of the plant projects as wide as a figure's shoulders.
    plant = plant_pose(c)
    if plant is not None:
        pot = min(
            components(c, (h > 15) & (h < 36) & (s > 95) & (v > 142), 0.036, 100, 5),
            key=lambda a: np.linalg.norm(a.xy - plant[0]),
        )
        return replace(pot, xy=plant[0], h=0.155, w=0.030, jaw=0)
    # Broad green shoulders occlude the pedestal. Project their center at
    # torso height rather than treating a bright hand as the base.
    green = (h >= 31) & (h < 95) & (s > 40) & (v > 75)
    for a in components(c, green & roi, 0.126, 320, 7):
        if 0.114 < a.l < 0.315 and a.w > 0.055:
            # The helmet is much higher than the forearms. Its top is
            # more repeatable than a centroid pulled toward a large fist.
            region = np.zeros_like(roi)
            region[round(0.345 * rows) : round(0.56 * rows), : round(0.28 * cols)] = (
                True
            )
            for mask in ((s < 60) & (v > 202), (s < 125) & (v < 69)):
                for head in components(c, mask & region, 0.175, 80, 3):
                    if (
                        0.019 < head.w < 0.040
                        and head.l < 0.054
                        and head.solid > 0.76
                        and np.linalg.norm(head.xy - a.xy) < 0.100
                    ):
                        return replace(a, xy=head.xy, h=0.178, w=0.065, jaw=0)
            return replace(a, xy=a.xy + [-0.030, -0.012], h=0.178, w=0.065, jaw=0)
    # A smaller orange-suited figure can stand inside the keyboard frame.
    suit = (h >= 2) & (h < 18) & (s > 135) & (v > 160)
    # A dark disk can merge with a shadow or a parked hand. Check the
    # exposed near arc directly at the projected foot of the orange suit.
    for a in components(c, suit, 0.096, 60, 7):
        if -0.46 < a.xy[0] < 0.09 and 0.025 < a.w < 0.086 and 0.055 < a.l < 0.173:
            foot, strength = disk_center(c, a.xy, 0.042, 0.042, 0.012)
            if strength > 0.50:
                return replace(a, xy=foot, h=0.152, w=0.041, jaw=0)
    for a in components(c, suit & ok, 0.096, 78, 7):
        if -0.45 < a.xy[0] < 0.09 and 0.025 < a.w < 0.086 and 0.065 < a.l < 0.165:
            foot = [
                b
                for b in components(c, (v < 98) & (s < 95) & ok, 0.012, 65, 5)
                if 0.034 < b.w and b.l < 0.112 and np.linalg.norm(b.xy - a.xy) < 0.045
            ]
            if foot:
                return replace(
                    min(foot, key=lambda b: np.linalg.norm(b.xy - a.xy)),
                    h=0.152,
                    w=0.041,
                    jaw=0,
                )
    # A parked fingertip can split the dark pedestal from the suit.
    # For a small patch of orange above a dark disk, use the exposed
    # outer arc, not the disconnected black hair, as the foot landmark.
    for a in components(c, suit & roi, 0.094, 35, 4):
        if a.xy[0] > -0.25 or a.l > 0.11:
            continue
        x, y = np.rint(c.project([*a.xy, c.z + 0.012])).astype(int)
        rim = (v < 99) & ok
        box = rim[y - 12 : y + 26, x : x + 55]
        yy, xx = np.nonzero(box)
        if len(xx) < 100 or not 21 < xx.max() < 54:
            continue
        arc = yy[xx > xx.max() - 4]
        if len(arc) >= 12 and np.ptp(arc) >= 12:
            xy = c.xy([x + xx.max() - 19, y - 12 + np.median(arc)], 0.012)
            return replace(a, xy=xy, h=0.152, w=0.041, jaw=0)
    # A dark figure can also stand immediately beside the gray stand.
    # Clip the silhouette above the keys and below the monitor bezel.
    middle = (np.arange(rows)[:, None] > 0.379 * rows) & (
        np.arange(rows)[:, None] < 0.49 * rows
    )
    for a in components(c, (v < 85) & ok & middle, 0.010, 170, 4):
        if -0.26 < a.xy[0] < -0.095 and 0.04 < a.w < 0.15 and a.l < 0.175:
            foot, strength = disk_center(c, a.xy, reach=0.063, height=0.009)
            if strength > 0.70:
                return replace(a, xy=foot, h=0.164, w=0.045, jaw=0)
    gold = (h > 16) & (h < 37) & (s > 50) & (v > 160)
    green = (h >= 37) & (h < 100) & (s > 36) & (v > 96)
    dark = (v < 72) & ok
    for mask in (gold & (s > 89), dark, green):
        parts = [
            a
            for a in components(c, mask & roi, 0.012, 55, 4)
            if a.xy[0] < -0.20 and 0.022 < a.w < 0.17 and 0.036 < a.l < 0.35
        ]
        if not parts:
            continue
        a = max(parts, key=lambda a: cv2.contourArea(a.contour))
        xy = a.xy
        if a.l > 0.13:
            # The dark shaft projects up and left from the circular foot.
            # Fit the right-hand lobe, excluding any narrow finger below it.
            pts = a.contour[:, 0]
            right = pts[:, 0].max()
            foot = pts[pts[:, 0] > right - 0.025 * cols]
            uv = [right - 0.031 * cols, np.median(foot[:, 1])]
            # Where the near rim is exposed its arc is more reliable
            # than the median of a contour containing the whole leg.
            bottom = foot[:, 1].max()
            if bottom - uv[1] < 0.063 * rows:
                uv[1] = bottom - 0.031 * rows
            xy = c.xy(uv, 0.012)
        elif mask is green:
            xy = c.xy(cv2.minAreaRect(a.contour)[0], 0.068)
        u, y = np.rint(c.project([*xy, c.z + 0.012])).astype(int)
        patch = green[max(0, y - 60) : y + 4, max(0, u - 84) : u + 16]
        stem = np.count_nonzero(patch) > 52
        return replace(
            a, xy=xy, h=0.155 if stem else 0.164, w=0.03 if stem else 0.045, jaw=0
        )


def stand_center(c, s, v, ok):
    """The small gray square can be hidden behind the clock until it moves."""
    rows, cols = v.shape
    prior = c.xy([0.405 * cols, 0.357 * rows], 0.006)
    stands = [
        a
        for a in components(c, (s < 65) & (v > 110) & (v < 218) & ok, 0.006, 29, 3)
        if 0.021 < a.w < 0.063
        and a.l < 0.068
        and a.solid > 0.75
        and np.linalg.norm(a.xy - prior) < 0.062
    ]
    if not stands:
        return prior
    return min(stands, key=lambda a: np.linalg.norm(a.xy - prior) + abs(a.l - a.w)).xy


def figure_job(c, obj, s, v, ok):
    target = stand_center(c, s, v, ok)
    if obj.h in (0.164, 0.152, 0.155, 0.178):
        # The working face of the pad extends back from the tool point.
        # Advance along the approach axis at both pickup and release.
        delta = target - c.robot["left"][0][:2]
        depth = 0.013 * delta / np.linalg.norm(delta)
        obj = replace(obj, xy=obj.xy + depth)
        target += depth
    return Job(obj, target, 0.006, "figure", clearance=0.244)


def pad_center(c, pad, v):
    # Fit only the broad surface. The wrist rest and fingers make a thin
    # continuation past the front of the pad in the connected contour.
    x, y, w, h = cv2.boundingRect(pad.contour)
    dark = v[y : y + h, x : x + w] < 53
    rows = np.flatnonzero(dark.sum(1) > 0.65 * dark.sum(1).max())
    if len(rows) < 10:
        return pad.xy
    rows = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)[0]
    if len(rows) < 10:
        return pad.xy
    # Recover up to 15 mm of inward correction where the projected
    # finger mask cut off one side. A complete mat needs no offset.
    u = np.median([np.median(np.flatnonzero(dark[r])) for r in rows])
    center = c.xy([x + u, y + np.median(rows)], 0.005)
    if np.mean(v[y + rows, min(v.shape[1] - 1, x + w)] < 53) > 0.35:
        center[0] += 0.015
    return center if np.linalg.norm(center - pad.xy) < 0.05 else pad.xy


def clock_center(c, obj, h, s, v):
    """Use the red button on the front to separate the case from the stand."""
    prior = c.xy(cv2.minAreaRect(obj.contour)[0], 0.041)
    # Adjacent ivory and gray regions shift the fitted box sideways.
    # A few mm at this width is enough for an open finger to rotate it.
    offset = np.array([0.030, -0.028])
    x, y = np.rint(c.project([*(prior + offset), c.z + 0.072])).astype(int)
    patch = np.s_[y - 12 : y + 13, x - 12 : x + 13]
    red = ((h[patch] < 9) | (h[patch] > 171)) & (s[patch] > 92) & (v[patch] > 125)
    n, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(red))
    dots = [
        centers[i]
        for i in range(1, n)
        if 5 <= stats[i, 4] <= 62 and max(stats[i, 2:4]) <= 10
    ]
    if not dots:
        return prior
    center = min(dots, key=lambda p: np.linalg.norm(p - 12))
    anchor = c.xy(center + [x - 12, y - 12], 0.072) - offset
    delta = anchor - prior
    if np.linalg.norm(delta) < 0.026:
        prior += delta * [0.86, 0.25]
    return prior


def desk_scene(c):
    h, s, v, ok = channels(c)
    gray = list(components(c, (s < 62) & (v > 153) & ok, 0.019, 70, 5))
    boards = [
        a for a in gray if 0.225 < a.l < 0.49 and 0.085 < a.w < 0.23 and a.xy[1] < 0.02
    ]
    board = max(boards, key=lambda a: a.l, default=None)
    # The pad and a black fingertip can form one component. Retain the
    # flat rear rectangle in that case, clipping at the near desk edge.
    pad_mask = (v < 53) & ok
    # Keep the pad's rectangular rear portion when the front touches
    # the wrist rest or the mouse shadow.
    pad_top = (v < 45) & (np.arange(len(v))[:, None] < 0.49 * len(v))
    # The conservative robot mask can also cut away the right edge.
    clipped = v < 53
    clipped[round(len(v) * 0.509) :] = False
    pads = [
        a
        for mask in (pad_mask, clipped, pad_top)
        for a in components(c, mask, 0.005, 780, 6)
        if 0.105 < a.w < 0.27
        and 0.14 < a.l < 0.32
        and a.xy[0] > 0.14
        and a.solid > 0.76
    ]
    # The clock can be beside the near edge of the keyboard. Remove
    # connected keycaps before closing the clock silhouette.
    ivory = (s < 85) & (v > 152) & ok
    if board is not None:
        keys = np.zeros_like(v)
        cv2.fillConvexPoly(keys, cv2.convexHull(board.contour), 1)
        ivory &= keys == 0
    clocks = [
        a
        for a in components(c, ivory, 0.041, 105, 5)
        if 0.052 < a.w < 0.122
        and a.l < 0.158
        and -0.49 < a.xy[0] < 0.08
        and -0.31 < a.xy[1] < 0.125
        and a.solid > 0.68
    ]
    if not clocks:
        # The thin keyboard outline can connect to the clock's white
        # shell. Break the connection before closing holes in the dial.
        shell = cv2.morphologyEx(
            np.uint8(ivory), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        clocks = [
            a
            for a in components(c, shell, 0.041, 140, 5)
            if 0.052 < a.w < 0.122
            and a.l < 0.158
            and -0.49 < a.xy[0] < 0.08
            and -0.31 < a.xy[1] < 0.125
            and a.solid > 0.60
        ]
    rows, cols = h.shape
    # The cabinet has a white horizontal top above a darker drawer.
    # Measure the front lip, then move one clock radius onto the shelf.
    white = (s < 44) & (v > 202)
    band = white[:, round(0.078 * cols) : round(0.24 * cols)]
    edges = np.where((band.mean(1) > 0.70) & (np.arange(rows) < 0.29 * rows))[0]
    lip = edges[-1] if len(edges) else 0.246 * rows
    cabinet = c.xy([0.209 * cols, lip], 0.18)
    cabinet[1] = np.clip(cabinet[1] + 0.060, 0.165, 0.232)
    jobs = []
    if clocks:
        # The white monitor foot can be wider than the clock. Prefer
        # the near-square shell with a shaded dial below the monitor.
        a = min(
            clocks,
            key=lambda a: (
                abs(a.w - 0.084)
                + abs(a.l - 0.112)
                + 0.06 * (1 - a.solid)
                + 0.035 * (a.xy[0] > 0)
            ),
        )
        xy = clock_center(c, a, h, s, v)
        jobs.append(
            Job(
                replace(a, xy=xy, h=0.082, jaw=0),
                cabinet,
                0.18,
                "clock",
                clearance=0.263,
            )
        )
    if pads:
        pad = min(pads, key=lambda p: abs(p.w - 0.187) + abs(p.l - 0.226))
        # Separate mid-gray shells from the much darker pad. Color alone
        # can pick out only the small illuminated strip on a gaming mouse.
        red = ((h < 8) | (h > 168)) & (s > 135) & (v > 145)
        # Include violet LEDs in the shell. The black mat can touch the
        # mouse in projection, so exclude its interior first.
        mat = np.zeros_like(v)
        cv2.fillConvexPoly(mat, cv2.convexHull(pad.contour), 1)
        neutral = (
            ((s < 103) & (v > 24) & (v < 146)) | ((h >= 105) & (h < 164) & (v > 54))
        ) & (mat == 0)
        colors = (h > 36) & (s > 42) & (v > 55)
        mice = []
        white = (s < 90) & (v > 158)
        shell = white | ((s < 100) & (v < 62))
        # Remove thin connections to the wrist rest while preserving
        # the dark shell around the illuminated logo.
        body = cv2.morphologyEx(
            np.uint8(neutral & (v > 30)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        for mask in (red, shell & ok, white & ok, neutral & ok, body, colors & ok):
            for a in components(c, mask, 0.022, 64, 6):
                if (
                    0.015 < a.xy[0] < 0.485
                    and -0.325 < a.xy[1] < 0.125
                    and (not jobs or np.linalg.norm(a.xy - jobs[0].obj.xy) > 0.068)
                    and 0.033 < a.w < 0.095
                    and 0.059 < a.l < 0.152
                    and a.solid > 0.64
                    and np.linalg.norm(a.xy - pad.xy) > 0.082
                    and (
                        board is None
                        or abs(a.xy[0] - board.xy[0]) > board.l * 0.49
                        or abs(a.xy[1] - board.xy[1]) > board.w * 0.60
                    )
                ):
                    mice.append(a)
        if not mice:
            # A violet logo can be the only bright part of a dark shell.
            # Separate its shadow from the mat before fitting the body.
            shell = (s < 130) & (v > 40) & (v < 142) & (mat == 0)
            led = (h > 100) & (h < 164) & (s > 64) & (v > 70)
            for a in components(c, shell | led, 0.022, 130, 4):
                if (
                    0.015 < a.xy[0] < 0.49
                    and -0.325 < a.xy[1] < 0.125
                    and 0.043 < a.w < 0.104
                    and 0.075 < a.l < 0.157
                    and a.solid > 0.67
                ):
                    x, y, w, h_box = cv2.boundingRect(a.contour)
                    if led[y : y + h_box, x : x + w].sum() > 8:
                        mice.append(a)
        if mice:
            a = min(
                mice,
                key=lambda a: (
                    abs(a.l - 0.111)
                    + abs(a.w - 0.067)
                    - 0.035 * a.solid
                    - 0.032 * (a.color[0] > 155)
                    + 0.040 * (a.xy[0] > 0.44)
                ),
            )
            jobs.append(
                Job(
                    replace(a, h=0.041),
                    pad_center(c, pad, v),
                    0.005,
                    turn=unwrap(0, a.jaw, pi) - a.jaw,
                )
            )
    figure = figure_base(c, h, s, v, ok)
    if figure is not None:
        jobs.append(figure_job(c, figure, s, v, ok))
    if board:
        board = replace(board, xy=c.xy(cv2.minAreaRect(board.contour)[0], 0.01))
    return jobs, board


def plant_pose(c):
    """Locate the yellow pot and distinguish a prostrate green stem."""
    h, s, v, _ = channels(c)
    gold = (h > 15) & (h < 36) & (s > 95) & (v > 142)
    green = (h >= 36) & (h < 96) & (s > 44) & (v > 96)
    for pot in components(c, gold, 0.036, 100, 5):
        if not (-0.54 < pot.xy[0] < 0.08 and -0.26 < pot.xy[1] < 0.12):
            continue
        # Shaded ivory on the face of the clock can look yellow near
        # green shoulders. Require saturated orange inside the pot.
        x0, y0, width, height = cv2.boundingRect(pot.contour)
        crop = np.s_[y0 : y0 + height, x0 : x0 + width]
        if np.count_nonzero(gold[crop] & (h[crop] < 24) & (s[crop] > 135)) < 40:
            continue
        uv = np.array(cv2.minAreaRect(pot.contour)[0])
        y, x = np.nonzero(green)
        delta = np.column_stack((x, y)) - uv
        near = delta[np.linalg.norm(delta, axis=1) < 100]
        if len(near) < 120:
            continue
        stem = np.median(near, axis=0)
        if stem[1] < -14:
            return c.xy(uv, 0.030), None
        axis = c.xy(uv + stem, 0.035) - pot.xy
        if np.linalg.norm(axis) > 0.065:
            return pot.xy, np.arctan2(axis[1], axis[0])


def draw_stem_forward(agent, src, bearing):
    # The rear jaw catches the cabinet above a stem lying along the
    # drawer. Hook the narrow neck with the closed tool and draw it out.
    p = src + 0.051 * direction(bearing)
    start = p + [0, 0.038]
    end = p - [0, 0.105]
    q = agent.joints("left")
    path = []
    for xy, z in [
        (start, 0.12),
        (start, 0.010),
        *((xy, 0.010) for xy in np.linspace(start, end, 10)[1:]),
        (end, 0.14),
    ]:
        q = down(agent.camera, "left", xy, z, 0, q)
        if q is None:
            return
        path.append(move("draw stem", "left", q, 0, 0.056, minimum=3))
    yield from path


def center_pot(agent, stand):
    # After righting the plant the stem may slip through the pads before
    # reaching the stand. Push the bottom rather than squeezing it again.
    pot = plant_pose(agent.camera)
    if pot is None or pot[1] is not None:
        return
    src = pot[0]
    delta = stand - src
    distance = np.linalg.norm(delta)
    if not 0.045 < distance < 0.145 or delta[1] < 0.040:
        return
    axis = delta / distance
    start = src - 0.069 * axis
    end = stand - 0.043 * axis
    yaw = np.arctan2(axis[1], axis[0]) + pi / 2
    q = agent.joints("left")
    path = []
    for xy, z in [
        (start, 0.148),
        (start, 0.014),
        *((xy, 0.014) for xy in np.linspace(start, end, 17)[1:]),
        (end - 0.055 * axis, 0.016),
        (end - 0.055 * axis, 0.148),
    ]:
        q = down(agent.camera, "left", xy, z, yaw, q)
        if q is None:
            return
        path.append(move("center pot", "left", q, 0.22, 0.060, minimum=2))
    yield from path


def raise_plant(agent, src, bearing, dst):
    """Pinch the stem just above the rim, then roll it upright in free space."""
    c = agent.camera
    base = c.robot["left"]
    # The pot trails the pinched stem after rotation. Account for the
    # offset of the foot before lowering it onto the small platform.
    dst = dst + [0, 0.021]
    az = np.arctan2(*(dst - base[0][:2])[::-1])
    exit_xy = dst - 0.11 * direction(az)
    src = src + 0.052 * direction(bearing)
    bottom = 0.084
    for tilt in (0.30, 0.40, 0.20, 0.48, 0.12):
        frame = R_downward(bearing + pi / 2, -tilt, bearing)
        upright = R_downward(az + pi / 2, pi / 2 - tilt, az)
        path = []
        for xy, z, r in (
            (src, 0.16, frame),
            (src, 0.070, frame),
            (src, 0.032, frame),
            (src, 0.086, frame),
            (src, 0.19, frame),
            (dst, 0.21, upright),
            (dst, 0.129, upright),
            (dst, bottom, upright),
            (exit_xy, bottom, upright),
            (exit_xy, 0.24, upright),
        ):
            q = solve_ik(base, [*xy, c.z + z], r, iterations=0)
            if q is None or (path and np.max(abs(q - path[-1])) > pi):
                break
            path.append(q)
        else:
            break
    else:
        return
    yield move("above pot", "left", path[0], 1)
    yield move("straddle pot", "left", path[1], 1, 0.05, 2)
    yield move("straddle pot", "left", path[2], 1, 0.03, 2, 6)
    yield move("pinch pot", "left", path[2], 0, stay=6, minimum=10)
    yield move("raise pot", "left", path[3], 0, 0.034, 2, 8)
    yield None
    if agent.aperture("left") < 0.055:
        yield move("miss", "left", path[3], 1)
        return
    yield move("raise pot", "left", path[4], 0, 0.035, 2)
    # A direct cross-body sweep arcs into the drawer. Translate the
    # horizontal pot over the open desk before righting it beside the stand.
    lane = dst - [0, 0.292]
    for p, r in ((lane, frame), (lane, upright), (dst - [0, 0.132], upright)):
        q = solve_ik(base, [*p, c.z + 0.19], r, iterations=0)
        if q is not None:
            yield move("right plant", "left", q, 0, 0.034, 2)
    yield move("carry plant", "left", path[5], 0, 0.04, 2)
    yield move("land pot", "left", path[6], 0, 0.033)
    yield move("land pot", "left", path[7], 0, 0.025, 5, 12)
    yield move("free pot", "left", path[7], 1, minimum=20, stay=6)
    yield move("back away", "left", path[8], 1, 0.046, 2)
    yield move("withdraw", "left", path[9], 1, 0.075)


def clear_pedestal(agent, job):
    # Lift on the near side before slewing to the stand. A direct
    # interpolation from the cabinet to home also crosses this strip.
    q = down(
        agent.camera,
        "left",
        np.array([-0.46, -0.26]),
        job.clearance,
        0,
        agent.joints("left"),
    )
    if q is not None:
        yield move("clear pedestal", "left", q, 1, 0.075)


def disk_center(c, prior, radius=0.042, reach=0.05, height=0.006):
    """Find a dark foot by the contrast across the near half of its rim."""
    _, _, v, _ = channels(c)
    angles = np.linspace(-pi - 0.35, 0.35, 39)
    dirs = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    span = np.arange(-reach, reach + 0.001, 0.003)
    grid = np.stack(np.meshgrid(span, span), axis=-1).reshape(-1, 2)

    def sample(r):
        xy = prior + grid[:, None, :] + r * dirs
        p = np.concatenate([xy, np.full((*xy.shape[:2], 1), c.z + height)], axis=-1)
        uv = np.rint(c.project(p)).astype(int)
        return v[
            uv[:, :, 1].clip(0, len(v) - 1), uv[:, :, 0].clip(0, v.shape[1] - 1)
        ].astype(float)

    inner = sample(radius - 0.006)
    outer = sample(radius + 0.006)
    score = ((inner < 88) & (outer > 92) & (outer - inner > 34)).mean(1)
    i = np.argmax(score - np.linalg.norm(grid, axis=1))
    return prior + grid[i], score[i]


def slide_pedestal(agent, prior, dst):
    """Push a broad circular base below its center of mass.

    The hands protrude far beyond the neck and can catch a descending
    finger. The near rim stays visible even on a figure facing sideways.
    Follow its tangent around the corner of the drawer.
    """
    c = agent.camera
    side = "left"
    radius = 0.068
    src, strength = disk_center(c, prior, radius, 0.088, 0.009)
    if strength < 0.49 or src[0] > dst[0] - 0.105 or src[1] > dst[1] - 0.090:
        return False
    control = np.array([dst[0], min(dst[1] - 0.103, src[1] + 0.70 * (dst[0] - src[0]))])
    contacts = []
    for t in np.linspace(0, 1, 49):
        center = (1 - t) ** 2 * src + 2 * t * (1 - t) * control + t**2 * dst
        tangent = (1 - t) * (control - src) + t * (dst - control)
        normal = tangent / np.linalg.norm(tangent)
        az = max(0.84, np.arctan2(*normal[::-1]))
        p = center - (radius + 0.008 - 0.010 * t) * normal
        if t == 0:
            contacts.extend((p - 0.052 * normal, z, az) for z in (0.232, 0.103, 0.011))
            contacts.append((p - 0.027 * normal, 0.011, az))
        contacts.append((p, 0.011, az))
    contacts.extend((p - 0.052 * normal, z, az) for z in (0.011, 0.107, 0.226))
    for tilt in (0.98, 0.86, 1.12, 0.74, 0.63):
        path = []
        for xy, z, az in contacts:
            frame = R_downward(az + pi / 2, tilt, az)
            q = solve_ik(c.robot[side], [*xy, c.z + z], frame, iterations=0)
            if q is None or (path and np.max(abs(q - path[-1])) > pi):
                break
            path.append(q)
        else:
            for i, q in enumerate(path):
                sweeping = 3 <= i < len(path) - 3
                yield move(
                    "slide foot" if sweeping else "clear foot",
                    side,
                    q,
                    0.32,
                    0.030 if sweeping else 0.071,
                    minimum=3 if sweeping else 5,
                )
            return True
    return False


def place_figure(agent, job, retry_height=None):
    c = agent.camera
    a = job.obj
    side = arms(c, a.xy, job.dst)[0]
    yield from agent.switch(side)
    _, s, v, ok = channels(c)
    job.dst[:] = figure_job(c, a, s, v, ok).dst
    measured = False
    if a.h == 0.164 and a.xy[0] < -0.32:
        # The clock can move the circular foot while clearing the desk.
        # Locate the near arc again, clear of the returning fingers.
        radial = job.dst - c.robot[side][0][:2]
        depth = 0.013 * radial / np.linalg.norm(radial)
        foot, score = disk_center(c, a.xy - depth, reach=0.042)
        if score > 0.52 and np.linalg.norm(foot + depth - a.xy) < 0.036:
            measured = True
            a = replace(a, xy=foot + depth)
    if side == "left" and a.xy[0] < -0.27:
        yield from clear_pedestal(agent, job)
    if a.h == 0.178 and side == "left":
        yield None
        if (yield from slide_pedestal(agent, a.xy, stand_center(c, s, v, ok))):
            return
    for label, xy, z, width, height, offset in [
        ("inspect stand", job.dst, job.z, 0.039, 0.202, 0.100),
        ("inspect figurine", a.xy, 0.012, 0.080, 0.227, 0.065),
    ]:
        if a.h in (0.178, 0.152, 0.155) and xy is a.xy:
            # The nearest wrist edge here is a fist on an outstretched
            # arm. It can be many centimetres from the torso.
            continue
        near = c.robot[side][0][:2] - xy
        view = xy + offset * near / np.linalg.norm(near)
        scan = down(c, side, view, height, 0, agent.joints(side))
        if scan is None:
            continue
        yield move(label, side, scan, 1, stay=2)
        yield None
        center, _, _ = wrist_servo_refine(
            agent.camera, side, xy, z, width, 0, xy is a.xy
        )
        if not measured and np.linalg.norm(center - xy) < (
            0.016 if xy is a.xy else 0.010
        ):
            xy[:] = center

    # The far stand often requires a tilted wrist. Match that orientation
    # at pickup so reaching forward does not tip the base of the figurine.
    base = c.robot[side]
    az = np.arctan2(*(job.dst - base[0][:2])[::-1])
    # Grip below flared shoulders. Keep the same 12 mm retry offset
    # even when the refreshed contour changes the estimated height.
    grip = 0.065 if a.w > 0.055 else 0.056
    if a.h == 0.155:
        # Close under the branches. Squeezing the tapered base tends
        # to expel the pot or roll it when the jaws start lifting.
        grip = 0.080
    elif a.h == 0.164:
        # The arms hang free, but the helmet is above the shoulders and
        # approximately centred on the round base.
        grip = 0.159 if a.xy[1] > -0.07 else 0.171
        if not measured and a.xy[1] < -0.12:
            # Where the clock and the foot overlapped, hold the wider
            # lower edge of the helmet during the lateral carry.
            grip = 0.162
    elif a.h == 0.178:
        # Broad shoulders hide the waist. Close at the narrower neck.
        grip = 0.148
    elif a.h == 0.152:
        grip = 0.084
    if retry_height is not None:
        grip = retry_height
    high = grip > 0.11
    landing = grip + job.z
    if not high:
        # Keep the wrist to the right of the drawer edge when lowering
        # a figure by the waist. A radial wrist can hang on the lip.
        az = pi / 2
    # Enclose the stem from the front. Lifting straight through the head
    # after release can topple even a correctly centered figurine.
    entry = a.xy - 0.098 * direction(az)
    exit_xy = job.dst - 0.098 * direction(az)
    # Approach from the front, below the shoulders. A shallow tilt
    # forces a diagonal descent at the limit of the arm's reach.
    if high:
        # Descend from above. Sliding horizontally at this height can
        # hook the outstretched arm of a figure with broad shoulders.
        clearance = max(job.clearance, grip + 0.075)
        lift = grip + 0.037
        entry = a.xy - 0.065 * direction(az)
        exit_xy = job.dst - 0.061 * direction(az)
    else:
        clearance = job.clearance
        lift = grip + 0.042
    # Approach the waist from the front below the arms. Keep the
    # wrist nearly horizontal through the whole insertion and exit.
    # Translate the foot into the gap only once it has cleared the
    # monitor. A direct descent beside the bezel can stop above the desk.
    approach = job.dst if high else job.dst - [0, 0.101]
    for tilt in np.arange(0.72 if high else 1.13, 1.48, 0.04):
        frame = R_downward(az + pi / 2, tilt, az)
        path = []
        for xy, z in (
            (entry, clearance),
            (a.xy, lift) if high else (entry, grip),
            (a.xy, grip),
            (a.xy, lift),
            (a.xy, clearance),
            (approach, clearance),
            (approach, landing + (0.061 if high else 0.068)),
            (approach, landing + (0.038 if high else 0.030)),
            (job.dst, landing + 0.021),
            (job.dst, landing),
            (job.dst, landing + (0.054 if high else 0.016)),
            (exit_xy, clearance if high else landing + 0.016),
            (exit_xy, clearance),
        ):
            q = solve_ik(base, [*xy, c.z + z], frame, iterations=0)
            if q is None or (path and np.max(abs(q - path[-1])) > pi):
                break
            path.append(q)
        else:
            break
    else:
        yield from transfer(agent, job)
        return
    yield move("approach stem" if high else "hover", side, path[0], 1, 0.12)
    yield move("above head" if high else "approach stem", side, path[1], 1, 0.063, 2)
    # Keep the open pads level through the final approach. Subdivide
    # to avoid cutting a diagonal through the pedestal or the shoulders.
    middle = solve_ik(base, [*((entry + a.xy) / 2), c.z + grip], frame, iterations=0)
    if not high and middle is not None and np.max(abs(middle - path[2])) < pi:
        yield move("enter torso", side, middle, 1, 0.04, minimum=5)
    yield move("touch", side, path[2], 1, 0.036, 3, 7)
    yield move("enclose torso", side, path[2], 0.84, 0.04, 2, 6)
    yield move("pinch", side, path[2], 0, stay=7, minimum=15)
    yield move("lift", side, path[3], 0, 0.041, 1, 10 if high else 6)
    yield None
    aperture = agent.aperture(side)
    agent.mem.setdefault("torso_grasps", []).append((grip, aperture))
    if aperture < 0.055:
        yield move("miss", side, path[3], 1)
        yield move("withdraw", side, path[0], 1)
        if retry_height is None and agent.frames < 448:
            # Try the lower torso only if the pedestal is still in place
            # and the silhouette is still upright after the empty pinch.
            yield clear_view(agent)
            yield None
            fresh = agent.camera
            obj = figure_base(fresh, *channels(fresh))
            # A late empty pinch can slide the still-upright foot by one radius.
            slid = agent.frames >= 360 and obj is not None and obj.h == a.h
            if (
                obj is not None
                and np.linalg.norm(obj.xy - a.xy) < (0.055 if slid else 0.032)
                and upright_silhouette(fresh, obj.xy, 0, obj.h)
            ):
                yield from place_figure(
                    agent, replace(job, obj=obj), retry_height=grip - 0.012
                )
        return
    yield move(
        "lift clear",
        side,
        path[4],
        0,
        0.033 if high else 0.055,
        minimum=9 if high else 1,
    )
    # Joint interpolation over the full lateral span rolls the wrist.
    # Keep the same tool frame at intermediate Cartesian anchors.
    route = np.linspace(a.xy, approach, 5)[1:-1]
    if a.h in (0.164, 0.178) or a.xy[0] < -0.25:
        # Finish lateral travel in front of the drawer and only then
        # advance to the stand. A diagonal path clips the front corner.
        via = np.array([approach[0] - 0.030, min(a.xy[1], -0.046)])
        route = np.vstack(
            (np.linspace(a.xy, via, 4)[1:], np.linspace(via, approach, 4)[1:-1])
        )
    for p in route:
        q = solve_ik(base, [*p, c.z + clearance], frame, iterations=0)
        if q is not None and np.max(abs(q - path[5])) < pi:
            yield move(
                "carry", side, q, 0, 0.023 if high else 0.052, minimum=13 if high else 5
            )
    yield move(
        "carry", side, path[5], 0, 0.023 if high else 0.052, minimum=13 if high else 5
    )
    yield None
    if agent.aperture(side) < 0.025:
        yield move("miss", side, path[5], 1)
        return
    for q in path[6:8]:
        yield move("lower figurine", side, q, 0, 0.044, 1, 4)
    if not high:
        for p in np.linspace(approach, job.dst, 5)[1:-1]:
            q = solve_ik(base, [*p, c.z + landing + 0.026], frame, iterations=0)
            if q is not None and np.max(abs(q - path[8])) < pi / 2:
                yield move("enter stand", side, q, 0, 0.026, minimum=6)
    yield move("lower figurine", side, path[8], 0, 0.044, 1, 5)
    if a.h in (0.164, 0.152):
        # Gripping high magnifies a small rotation into a large error at
        # the foot. Observe the near arc just before the disk touches down.
        yield None
        dst = stand_center(c, s, v, ok)
        radius = 0.042 if a.h == 0.164 else 0.036
        foot, strength = disk_center(agent.camera, dst, radius, 0.064, height=0.025)
        offset = dst - foot
        if strength > 0.54 and 0.019 < np.linalg.norm(offset) < 0.066:
            corrected = job.dst + 0.78 * offset
            route = []
            for z in (landing + 0.021, landing, landing + (0.054 if high else 0.016)):
                q = solve_ik(base, [*corrected, c.z + z], frame, iterations=0)
                if q is None or np.max(abs(q - path[8])) > pi / 2:
                    break
                route.append(q)
            else:
                yield move("align disk", side, route[0], 0, 0.020, minimum=9)
                path[9:11] = route[1:]
    yield move("lower figurine", side, path[9], 0, 0.025, minimum=10)
    yield move("settle upright", side, path[9], 0, stay=3)
    yield move("release", side, path[9], 1, stay=8, minimum=20)
    # Start vertically, then clear the shoulders before lifting past the head.
    yield move("rise", side, path[10], 1, 0.035, minimum=5)
    yield move("clear stem", side, path[11], 1, 0.046, minimum=7)
    yield move("withdraw", side, path[12], 1, 0.062)


def standing_on_base(c, job):
    """Require a visible foot and a vertical silhouette above the stand."""
    _, s, v, _ = channels(c)
    x, y = np.rint(c.project([*job.dst, c.z + job.z])).astype(int)
    base = np.s_[y - 5 : y + 6, x - 5 : x + 6]
    if ((s[base] < 58) & (v[base] > 105)).mean() > 0.38:
        return False  # the gray top is still exposed
    return upright_silhouette(c, job.dst, job.z, job.obj.h)


def upright_silhouette(c, xy, z, size):
    h, s, v, ok = channels(c)
    ink = ok & ((v < 82) | ((s > 65) & ((h > 18) | (h < 6))) | ((s > 128) & (v > 158)))
    for height in (0.016, 0.48 * size, 0.76 * size):
        x, y = np.rint(c.project([*xy, c.z + z + height])).astype(int)
        if not (10 <= x < v.shape[1] - 10 and 6 <= y < v.shape[0] - 6):
            return False
        window = np.s_[y - 6 : y + 7, x - 10 : x + 11]
        if ink[window].mean() < 0.15:
            # The bowed green neck can project to one side of its pot.
            neck = np.s_[max(0, y - 10) : y + 11, max(0, x - 23) : x + 24]
            if (
                height < 0.7 * size
                or np.count_nonzero(
                    (h[neck] > 34) & (h[neck] < 95) & (s[neck] > 65) & ok[neck]
                )
                < 60
            ):
                return False
    return True


def place_clock(agent, job):
    """Carry the clock upright even at full extension over the drawer."""
    c = agent.camera
    side = "left"
    src, dst = job.obj.xy, job.dst
    grip = 0.041
    # At the keyboard edge the near pad can catch only the curved
    # front of the case. Seat the clock farther between the fingers.
    if src[0] > -0.14 and src[1] < 0.065:
        src = src + [0, 0.017]
    elif src[1] > -0.075:
        src = src + [0, 0.009]
    # A changing radial tilt rotates a tall object during lift. Approach
    # the clock from the front, then back out along the same bearing.
    close = np.linalg.norm(src - c.robot[side][0][:2]) < 0.39 or src[0] < -0.32
    for tilt in (1.18, 1.22, 1.25, 1.28, 1.32, 1.39):
        # Keep wrist roll near zero across the base centerline. The
        # opposite jaw convention crosses +/-pi with the clock loaded.
        rotation = R_downward(pi, tilt, pi / 2)
        points = [
            (src - [0, 0.080], 0.145),
            (src - [0, 0.080], grip),
            (src - [0, 0.027], grip),
            (src, grip),
            (src, 0.132),
            (src, 0.277),
            (dst - [0, 0.105], 0.277),
            (dst, 0.277),
            (dst, job.z + grip + 0.006),
            (dst - [0, 0.094], job.z + grip + 0.006),
            (dst - [0, 0.094], 0.295),
        ]
        if close:
            # A front approach beside the keyboard folds the elbow
            # against its stop. Lower open jaws astride the clock.
            points[:3] = [(src, 0.165), (src, 0.112), (src, 0.068)]
        path = [
            solve_ik(
                c.robot[side],
                [*p, c.z + z],
                # At the near edge a nearly horizontal pickup folds
                # the elbow against its stop. Tilt only after lifting.
                R_downward(pi, 0.98, pi / 2) if src[1] < -0.19 and i < 5 else rotation,
                iterations=0,
            )
            for i, (p, z) in enumerate(points)
        ]
        if all(q is not None for q in path):
            break
    else:
        yield from transfer(agent, job)
        return
    yield from agent.switch(side)
    for i, q in enumerate(path[:4]):
        yield move("enclose clock", side, q, 1, 0.105 if not i else 0.047, 1, 4)
    yield move("pinch", side, path[3], 0, stay=6)
    yield move("lift", side, path[4], 0, 0.046, 2)
    yield None
    if agent.aperture(side) < 0.035:
        yield move("miss", side, path[4], 1)
        yield from transfer(agent, replace(job, obj=replace(job.obj, jaw=pi / 2)))
        return
    for q in path[5:8]:
        yield move("carry clock", side, q, 0, 0.049, 2)
    yield move("land", side, path[8], 0, 0.034, 3, 6)
    yield move("release", side, path[8], 1, stay=5)
    for q in path[9:]:
        yield move("withdraw", side, q, 1, 0.046, minimum=6)


def keyboard_push(agent, c, board, dst):
    # Two closed fingers act as a fence. Both follow the same rigid rear edge.
    yaw = unwrap(board.jaw - pi / 2, 0, pi)
    prev = {s: agent.joints(s) for s in c.robot}
    path = []
    # Friction at the front edge cannot reliably shift the keyboard
    # sideways. Push the short end first, then square up with both arms.
    center = board.xy.copy()
    dx = dst[0] - center[0]
    if abs(dx) > 0.009:
        sign = np.sign(dx)
        side = "left" if dx > 0 else "right"
        edge = center - sign * (board.l / 2 + 0.013) * direction(yaw)
        lateral = []
        q = prev[side]
        for x, z in [
            (-sign * 0.016, 0.094),
            (-sign * 0.016, 0.011),
            *[(t * dx, 0.011) for t in np.linspace(0, 1, 10)],
            (dx, 0.094),
        ]:
            q = down(c, side, edge + [x, 0], z, 0, q)
            if q is None:
                break
            lateral.append(move("keyboard side", side, q, 0, 0.053, minimum=2))
        else:
            center[0] += dx
            prev[side] = q
            path.extend(lateral)
    for t, z in (
        [(0, 0.098), (0, 0.011)]
        + [(t, 0.011) for t in np.linspace(0.05, 1, 20)]
        + [(1, 0.098)]
    ):
        goals = {}
        for side, sign in (("left", -1), ("right", 1)):
            angle = yaw * max(0, 1 - 2.5 * t)
            p = center + t * (dst - center) + sign * 0.37 * board.l * direction(angle)
            p -= (board.w / 2 + 0.015 - 0.005 * t) * direction(angle + pi / 2)
            q = down(c, side, p, z, angle, prev[side])
            if q is None:
                return
            goals[side] = (q, 0.0)
            prev[side] = q
        path.append(Step("keyboard fence", goals, 0.055, minimum=2))
    yield from path
    yield Step("open", {s: (q, 1) for s, q in prev.items()}, stay=3)


def place_mouse(agent, job):
    """Rotate the shell toward the monitor without rolling it onto its side."""
    c = agent.camera
    a = job.obj
    side = arms(c, a.xy, job.dst)[0]
    yield from agent.switch(side)
    near = c.robot[side][0][:2] - a.xy
    view = a.xy + 0.054 * near / np.linalg.norm(near)
    scan = down(c, side, view, 0.16, a.jaw, agent.joints(side))
    if scan is not None:
        yield move("inspect mouse", side, scan, 1, 0.13)
        yield None
        xy, _, _ = wrist_servo_refine(agent.camera, side, a.xy, 0.025, a.w, a.jaw, True)
        if np.linalg.norm(xy - a.xy) < 0.012:
            a.xy = xy

    # Independent radial tilts at pickup and drop rolled the dark mouse
    # by over 20 degrees on the far pad. Keep the jaw line horizontal.
    # A strongly rotated, dark shell can roll when the fingers catch
    # its curved top. Grasp closer to the flat base and ease it open.
    curved = abs(job.turn) > 0.65 and np.mean(a.color) < 105
    grip = 0.012 if curved else 0.017
    for tilt in np.arange(0, 0.95, 0.045):
        frame = R_downward(pi - job.turn, tilt, pi / 2 - job.turn)
        landing = rot(2, job.turn) @ frame
        path = []
        for p, z, orientation in (
            (a.xy, 0.135, frame),
            (a.xy, 0.044, frame),
            (a.xy, grip, frame),
            (a.xy, 0.151, frame),
            (job.dst, 0.151, landing),
            (job.dst, 0.046, landing),
            (job.dst, grip + job.z + 0.002, landing),
        ):
            q = solve_ik(c.robot[side], [*p, c.z + z], orientation, iterations=0)
            if q is None or (path and np.max(abs(q - path[-1])) > pi):
                break
            path.append(q)
        else:
            break
    else:
        yield from transfer(agent, job)
        return
    yield move("hover", side, path[0], 1)
    yield move("descend", side, path[1], 1, 0.066)
    yield move("touch", side, path[2], 1, 0.042, 2, 4)
    yield move("pinch", side, path[2], 0, stay=6)
    yield move("lift", side, path[3], 0, 0.052, 1)
    yield None
    if agent.aperture(side) < 0.035:
        yield move("miss", side, path[3], 1)
        yield from transfer(agent, job)
        return
    yield move("carry", side, path[4], 0, 0.061, 2)
    yield move("approach landing", side, path[5], 0, 0.052)
    yield move("land", side, path[6], 0, 0.035, 2, 5)
    yield move("release", side, path[6], 1, stay=4, minimum=16 if curved else 1)
    yield move("withdraw", side, path[4], 1, 0.064)


def organize_table(agent, c):
    jobs, board = desk_scene(c)
    dst = frame_center(c, board) if board else None
    clock = next((job for job in jobs if job.mode == "clock"), None)
    figure = next((job for job in jobs if job.mode == "figure"), None)

    def move_figure(job):
        # Broad green shoulders already localize the torso. An unrelated
        # gold patch below them is insufficient evidence of a fallen pot.
        plant = plant_pose(c) if job.obj.h < 0.17 else None
        if plant is not None:
            clear = clear_view(agent)
            if first is job:
                clear.stay = 24
            yield clear
            yield None
            agent.last = None
            now = agent.camera
            src, bearing = plant_pose(now) or plant
            job.dst[:] = stand_center(now, *channels(now)[1:])
            if bearing is not None and src[1] > -0.10 and abs(np.sin(bearing)) < 0.35:
                yield from draw_stem_forward(agent, src, bearing)
                yield clear_view(agent)
                yield None
                src, bearing = plant_pose(agent.camera) or (src, bearing)
            if bearing is not None:
                yield from raise_plant(agent, src, bearing, job.dst)
            else:
                pot = replace(job.obj, xy=src, h=0.155)
                yield from place_figure(agent, figure_job(now, pot, *channels(now)[1:]))
        else:
            yield from place_figure(agent, job)
        yield reset(agent)
        agent.last = None
        yield None
        agent.mem["figure_upright"] = standing_on_base(agent.camera, job)

    # The clock approach sweeps a strip directly in front of the clock.
    # Clear a figure in that strip before lowering the wrist.
    first = None
    if clock is not None and figure is not None:
        dx, dy = clock.obj.xy - figure.obj.xy
        # A clock carried over the stand can topple a freshly righted
        # plant. Move the clock first unless the figure blocks its pickup.
        if abs(dx) < (0.106 if figure.obj.h == 0.155 else 0.060) and 0 < dy < 0.24:
            first = figure
            yield from move_figure(figure)
    if clock is not None:
        guard = figure is not None and first is None and figure.obj.xy[0] < -0.27
        if guard:
            yield from clear_pedestal(agent, figure)
            above = down(
                c,
                "left",
                clock.obj.xy - [0, 0.080],
                figure.clearance,
                0,
                agent.joints("left"),
            )
            if above is not None:
                yield move("above clock", "left", above, 1, 0.088)
        yield from place_clock(agent, clock)
        if guard:
            yield from clear_pedestal(agent, figure)
        # Removing the clock can reveal a pedestal. A parked wrist can
        # also hide the mouse in the opening view.
        if len(jobs) < 3:
            yield clear_view(agent)
            yield None
            agent.last = None
            visible, _ = desk_scene(agent.camera)
            known = {j.mode for j in jobs}
            jobs.extend(j for j in visible if j.mode not in known)
    for job in jobs:
        if job.mode == "figure":
            if job is not first:
                yield from move_figure(job)
        elif job.mode != "clock":
            yield from place_mouse(agent, job)
    if board is not None and agent.frames < 905:
        if agent.last:
            yield reset(agent)
            yield None
        # Earlier grasps may have nudged the keyboard or uncovered part
        # of the frame. Refit before computing the two contact lines.
        fresh = agent.camera
        if not np.array_equal(c.rgb, fresh.rgb):
            _, updated = desk_scene(fresh)
            if updated is not None and abs(updated.l - board.l) < 0.07:
                board = updated
                dst = frame_center(fresh, board)
        yield from keyboard_push(agent, c, board, dst)
    if figure is not None and agent.frames < 926 and plant_pose(c) is not None:
        yield reset(agent)
        yield None
        yield from center_pot(agent, figure.dst)


def tile_feature(patch):
    """Compare ink against the white substrate under different exposures."""
    rgb = cv2.resize(patch, (18, 24), interpolation=cv2.INTER_AREA).astype("f")
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.85)
    white = np.percentile(rgb, 90, axis=(0, 1))
    ink = np.maximum(0, (white - rgb) / np.maximum(white, 60))
    gray = ink.mean(2)
    red, green, blue = np.moveaxis(ink, 2, 0)
    data = np.dstack([gray, 1.6 * (green - red), 1.25 * (green - blue)])
    # Keep spatial edge polarity as well as the pooled orientation
    # histogram. A blue border and a filled glyph can have similar tints.
    dy, dx = np.gradient(gray)
    data = np.dstack([data, 1.4 * dx, 1.4 * dy])
    data -= data.mean((0, 1))
    spatial = data / max(0.15, np.linalg.norm(data))
    palette = np.array(
        [
            np.maximum(x, 0).sum()
            for x in (green - red, red - green, green - blue, blue - green, ink.min(2))
        ]
    )
    edges = np.histogram(
        np.arctan2(dy, dx) % pi, bins=6, range=(0, pi), weights=np.hypot(dx, dy)
    )[0]
    return spatial, palette / max(1, palette.sum()), edges / max(1, edges.sum())


def matching_triplet(faces, discard):
    """Score a common orientation of the discard against all three faces."""
    features = [tile_feature(x) for x in faces]
    target, color, edges = tile_feature(discard)

    def cost(a, b):
        x, p, e = a
        y, q, f = b
        # Small registration errors are common between the flat and standing planes.
        corr = cv2.matchTemplate(
            np.pad(x, ((2, 2), (2, 2), (0, 0))).astype("f"), y.astype("f"), cv2.TM_CCORR
        ).max()
        return 1 - corr + 0.86 * np.linalg.norm(p - q) + 0.34 * np.linalg.norm(e - f)

    inverted = target[::-1, ::-1].copy()
    inverted[:, :, -2:] *= -1
    refs = [(target, color, edges), (inverted, color, edges)]

    # At head resolution ink can cover the whole crop. Retain its mean
    # tint, and downweight end faces occluded by a black parked finger.
    def tint(rgb):
        r, g, b = rgb.mean((0, 1))
        return np.array([r - g, b - g])

    bias = [min(0.85, 0.065 * np.linalg.norm(tint(x) - tint(discard))) for x in faces]
    visible = [(x.mean(2) < 48).mean() < 0.10 for x in faces]
    scores = []
    for i in range(len(faces) - 2):
        ids = [j for j in range(i, i + 3) if visible[j]]
        if len(ids) < 2:
            ids = list(range(i, i + 3))
        pairs = list(combinations(ids, 2))
        consistency = np.mean([cost(features[x], features[y]) for x, y in pairs])
        match = min(
            np.mean([cost(features[j], ref) + bias[j] for j in ids]) for ref in refs
        )
        scores.append(match + 0.95 * consistency + 0.12 * (3 - len(ids)))
    return int(np.argmin(scores))


def head_match(faces, discard):
    """Use same-camera ink correlation when the head view is unambiguous."""
    # Taper the seams and the shaded bottom rim. At this resolution their
    # gradients can be stronger than the marks in the middle of a tile.
    window = cv2.createHanningWindow((18, 24), cv2.CV_32F)[:, :, None]

    def ink(patch):
        x = tile_feature(patch)[0][:, :, :3] * window
        return (x / max(0.15, np.linalg.norm(x))).astype("f")

    ref = ink(discard)
    scores = np.zeros((len(faces), 2))
    visible = np.array([(x.mean(2) < 48).mean() < 0.10 for x in faces])
    for i, face in enumerate(faces):
        if visible[i]:
            x = np.pad(ink(face), ((3, 3), (2, 2), (0, 0)))
            for j, target in enumerate((ref, ref[::-1, ::-1])):
                scores[i, j] = cv2.matchTemplate(x, target, cv2.TM_CCORR).max()
    runs = []
    for i in range(len(faces) - 2):
        n = visible[i : i + 3].sum()
        runs.append(scores[i : i + 3].sum(0).max() / n if n >= 2 else 0)
    second, best = np.argsort(runs)[-2:]
    if runs[best] > 0.54 and runs[best] - runs[second] > 0.06:
        return int(best)


def tile_row(c):
    _, s, v, _ = channels(c)
    mask = np.uint8((s < 71) & (v > 147))
    mask[: round(len(mask) * 0.396)] = 0
    rows = cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 17), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[0]
    for t in sorted(rows, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(t)
        if w < 0.38 * mask.shape[1] or h > 0.115 * len(mask):
            continue
        # The front faces taper towards the table. Derive the pitch
        # from the horizontal top edges, not the shadow at the base.
        band = mask[y : y + h, x : x + w].mean(1)
        solid = np.where(band > 0.73)[0]
        if len(solid) < 4:
            continue
        top = y + solid[0]
        # Closing across seams can also connect a bright wrist edge to
        # the row. Refit the span to the unclosed tops before fitting pitch.
        support = mask[top + 2 : top + 8, x : x + w].mean(0)
        bright = np.flatnonzero(support > 0.6)
        if len(bright) > 0.8 * w:
            x += bright[0]
            w = bright[-1] - bright[0] + 1
        # Fit the seams in the bright *top* strip. The standing faces
        # can be in shadow, and the end tiles can overlap a parked finger.
        strip = v[top + 2 : top + max(5, round(w * 0.035)), x : x + w].mean(0)
        profile = cv2.GaussianBlur(strip[None], (11, 1), 3)[0] - strip
        fits = []
        for count in (13, 14):
            for span in np.linspace(0.956, 1.014, 30):
                pitch = w * span / count
                seams = w / 2 + (np.arange(1, count) - count / 2) * pitch
                for shift in range(-3, 4):
                    strength = np.interp(seams + shift, np.arange(w), profile)
                    fits.append(
                        (np.median(strength) + strength.mean(), count, pitch, shift)
                    )
        score, count, pitch, shift = max(fits)
        if score < 3:
            count, pitch, shift = 14, w / 14, 0
        mid = x + w / 2 + shift
        offsets = np.arange(count + 1) - (count - 1) / 2
        z = 0.062
        for _ in range(3):
            uv = [[mid + i * pitch, top + 0.26 * pitch] for i in offsets]
            centers = c.xy(uv, z)
            z = 1.31 * np.linalg.norm(centers[1] - centers[0])
        # The base of a standing face projects toward the principal
        # point. A rectangular crop cuts off the outer tiles' glyphs.
        faces = []
        taper = (c.org[2] - c.z - z) / (c.org[2] - c.z)
        for i in offsets[:-1]:
            u = mid + (i + np.array([-0.48, 0.48, 0.48, -0.48])) * pitch
            u[2:] = c.K[0, 2] + (u[2:] - c.K[0, 2]) * taper
            v = top + pitch * np.array([0.44, 0.44, 1.07, 1.07])
            faces.append(rectified(c.rgb, np.column_stack((u, v))))
        return centers, faces


def discard_box(c):
    _, s, v, ok = channels(c)
    # Only the gap between the standing rows can contain a face-up discard.
    # It may already be present in the first observation.
    rows, cols = v.shape
    gap = np.zeros_like(ok)
    gap[
        round(0.37 * rows) : round(0.48 * rows), round(0.34 * cols) : round(0.66 * cols)
    ] = True
    choices = [
        a
        for a in components(c, gap & (v > 153) & (s < 77) & ok, 0.031, 65, 4)
        if 0.021 < a.w < 0.074 and 0.031 < a.l < 0.099 and abs(a.xy[0]) < 0.285
    ]
    if choices:
        a = max(choices, key=lambda a: a.w * a.l)
        uv = cv2.boxPoints(cv2.minAreaRect(a.contour))
        if np.linalg.norm(uv[1] - uv[0]) > np.linalg.norm(uv[2] - uv[1]):
            uv = np.roll(uv, 1, axis=0)
        # The visible near side is also white. Map to the table and
        # trim this strip before using the same corners in both cameras.
        flat = c.unproject_plane(uv, 0.031)
        near, far = np.argsort(flat[:, 1]).reshape(2, 2)
        width = np.linalg.norm(flat[far[0]] - flat[far[1]])
        flat[near, 1] = np.maximum(flat[near, 1], flat[far, 1].mean() - 1.34 * width)
        return c.project(flat).astype("f")


def rectified(rgb, uv, *, full=False):
    H = cv2.getPerspectiveTransform(
        np.float32(uv), np.float32([[0, 0], [35, 0], [35, 47], [0, 47]])
    )
    patch = cv2.warpPerspective(rgb, H, (36, 48))
    return patch if full else patch[5:-5, 4:-4]


def discarded(c):
    box = discard_box(c)
    if box is not None:
        return rectified(c.rgb, box)


def wrist_faces(c, centers, faces, box, patch):
    """Rectify standing faces in XZ and the flat discard in XY."""
    pitch = np.linalg.norm(centers[1] - centers[0])
    masks = {s: c.wrist_finger_mask(s) for s in c.wrists}

    def best(world, fallback):
        score = 160
        for side, view in c.wrists.items():
            if np.min((world - view.org) @ view.R[:, 2]) <= 0.02:
                continue
            uv = view.project(world).astype("f")
            if np.any(uv < 0) or np.any(uv >= np.array(view.rgb.shape[1::-1]) - 1):
                continue
            area = cv2.contourArea(uv)
            if area < score or rectified(masks[side], uv).mean() > 5:
                continue
            candidate = rectified(view.rgb, uv)
            if np.median(candidate) > 118 and np.ptp(candidate) > 19:
                score, fallback = area, candidate
        return fallback

    corners = pitch * np.array(
        [[-0.5, -0.31, 1.31], [0.5, -0.31, 1.31], [0.5, -0.31, 0], [-0.5, -0.31, 0]]
    )
    faces = [best(corners + [*p, c.z], face) for p, face in zip(centers, faces)]
    flat = c.unproject_plane(box, 0.62 * pitch)
    return faces, best(flat, patch)


def ink_triplet(faces, discard):
    """Register the ink in wrist crops under a common half-turn."""

    def ink(patch):
        rgb = cv2.resize(patch, (24, 32)).astype("f")
        white = np.percentile(rgb, 90, axis=(0, 1))
        stain = np.clip((white - rgb) / np.maximum(white, 40), 0, 1)
        stain = cv2.GaussianBlur(stain.astype("f"), (5, 5), 1)
        r, g, b = np.moveaxis(stain, 2, 0)
        channels = np.dstack((stain.mean(2), 1.5 * (g - r), b - g))
        channels -= channels.mean((0, 1))
        return channels / max(0.01, np.linalg.norm(channels))

    def similarity(x, y):
        padded = np.pad(x, ((4, 4), (3, 3), (0, 0)))
        return cv2.matchTemplate(padded, y, cv2.TM_CCORR).max()

    row = [ink(x) for x in faces]
    target = ink(discard)
    scores = np.array(
        [[similarity(x, t) for x in row] for t in (target, target[::-1, ::-1])]
    )
    runs = []
    for i in range(len(row) - 2):
        pairs = combinations(row[i : i + 3], 2)
        agreement = np.mean([similarity(a, b) for a, b in pairs])
        runs.append(scores[:, i : i + 3].mean(1).max() + 0.35 * agreement)
    return int(np.argmax(runs))


def tile_read_pose(c, side, points, candidates):
    """Choose a reachable view that contains the whole printed surface."""
    origin, rotation = pose(c.state, side)
    view = c.wrists[side]
    offset = rotation.T @ (view.org - origin)
    optical = rotation.T @ view.R
    size = np.array(view.rgb.shape[1::-1])
    best = None
    quality = -np.inf
    for xyz, frame in candidates:
        camera = xyz + frame @ (offset - [TIP, 0, 0])
        local = (points - camera) @ (frame @ optical)
        if local[:, 2].min() < 0.04:
            continue
        uvw = local @ view.K.T
        uv = uvw[:, :2] / uvw[:, 2:] / size
        lower, upper = uv.min(0), uv.max(0)
        # Keep the row above the two fingertips in the lower corners.
        # A clipped top can lose the only stroke separating two glyphs.
        margin = min(*lower, 1 - upper[0], 0.64 - upper[1])
        score = min(margin, 0.08) + 0.05 * np.prod(upper - lower)
        if score > quality:
            q = solve_ik(c.robot[side], xyz, frame, iterations=0)
            if q is not None and abs(q[0]) < 1.66 and q[2] < 2.44:
                quality, best = score, q
    return best


def scan_tiles(agent, c, centers):
    goals = {}
    pitch = np.linalg.norm(centers[1] - centers[0])
    for side, index in (("left", 3), ("right", len(centers) - 5)):
        p = centers[index]
        corners = np.array(
            [
                [p[0] + dx * pitch, p[1] - 0.31 * pitch, c.z + dz * pitch]
                for dx in (-3.5, 3.5)
                for dz in (0, 1.31)
            ]
        )
        q = tile_read_pose(
            c,
            side,
            corners,
            (
                (
                    np.array([p[0], p[1] - distance, c.z + 0.182]),
                    R_downward(pi, tilt, pi / 2),
                )
                for distance in (0.144, 0.154, 0.164)
                for tilt in np.arange(0.50, 0.91, 0.04)
            ),
        )
        if q is not None:
            goals[side] = (q, 1)
    if goals:
        yield Step("read faces", goals, 0.12, stay=3)
        yield None


def wall_end(c):
    h, s, v, ok = channels(c)
    green = (h > 31) & (h < 85) & (s > 55) & (v > 97) & ok
    tiles = [
        a
        for a in components(c, green, 0.062, 22, 3)
        if a.xy[0] < -0.20 and 0.023 < a.l < 0.165 and a.w > 0.01
    ]
    if tiles:
        a = max(tiles, key=lambda a: a.xy[1])
        # The stack's green lower tier projects below the top layer.
        # Anchor the near tile to the far edge of the two-tile top.
        uv = a.contour[:, 0]
        rear_y = c.xy([np.median(uv[:, 0]), uv[:, 1].min()], 0.062)[1]
        if a.l > 0.087 and a.w > 0.046:
            return replace(a, xy=np.array([a.xy[0], rear_y - 0.073]), jaw=0)
        return a


def staged_tile(c, meet, pitch):
    """Recover translation and yaw from the green back after the left hand clears."""
    h, s, v, ok = channels(c)
    green = (h > 31) & (h < 85) & (s > 55) & (v > 97) & ok
    for a in components(c, green, 0.62 * pitch, 45):
        yaw = unwrap(a.jaw, 0, pi)
        if (
            np.linalg.norm(a.xy - meet) < 1.2 * pitch
            and 0.7 * pitch < a.w < 1.25 * pitch
            and 1.08 * pitch < a.l < 1.85 * pitch
            and a.solid > 0.78
            and abs(yaw) < 0.5
        ):
            return a.xy, yaw
    return meet, 0.0


def draw_tile(agent, c, tile, dst, pitch=0.049):
    """Turn the flat wall tile lengthwise at the relay, then stand it up."""
    # Keep both the open staging fingers and the right arm's approach
    # on the near side of the standing row even when the center is full.
    meet = np.array([0.0, min(-0.211, dst[1] - 2.65 * pitch)])
    left = "left"
    # The long dimension of the wall tile is along X. Preserve the
    # pickup tilt while yawing it to -Y, so the relay lands face down.
    for tilt in (0.42, 0.52, 0.62, 0.72):
        frame = R_downward(pi, tilt, pi / 2)
        path = []
        for xy, z, yaw in [
            (tile.xy, 0.148, 0),
            (tile.xy, 1.02 * pitch, 0),
            (tile.xy, 0.154, 0),
            (meet, 0.151, -pi / 2),
            (meet, 0.36 * pitch, -pi / 2),
        ]:
            q = solve_ik(
                c.robot[left], [*xy, c.z + z], rot(2, yaw) @ frame, iterations=0
            )
            if q is None:
                break
            path.append(q)
        else:
            break
    else:
        return
    for i, q in enumerate(path):
        yield move("draw wall", left, q, float(i < 2), 0.14 if not i else 0.071, 1)
        if i == 1:
            yield move("pinch tile", left, q, 0, stay=5)
        if i == 2:
            yield None
            if agent.aperture(left) < 0.05:
                yield move("miss", left, q, 1)
                return
    yield move("stage", left, path[-1], 1, stay=4)
    yield move("clear tile", left, path[-2], 1, 0.13)
    yield replace(reset(agent, [left]), speed=0.15, stay=1)
    yield None
    return (yield from stand_tile(agent, meet, dst, pitch))


def stand_tile(agent, meet, dst, pitch, retry=False):
    c = agent.camera
    right = "right"
    # Leave room for the inside finger, then slide the gap closed.
    outside = dst + [0.031, 0]
    meet, yaw = staged_tile(c, meet, pitch)
    agent.mem["relay_pose"] = (*meet, yaw)
    # Use the measured bearing for the regrasp only. Remove the yaw
    # before rolling the tile upright so its face stays parallel to the row.
    # Keep one continuous wrist roll. In particular the zero-flip IK
    # branch can jump from -2 to +3 radians with a tile between the jaws.
    for tilt in (1.18, 1.25, 1.31, 1.11):
        frame = R_downward(pi, tilt, pi / 2)
        route = []
        pickup = rot(2, yaw) @ frame
        # The relay yaw took the wall's +X end to -Y. This roll takes
        # that end to +Z and the green back from +Z to +Y.
        upright = rot(0, -pi / 2) @ frame
        for xy, z, orientation in [
            (meet, 0.165, pickup),
            (meet, 0.11, pickup),
            (meet, (0.31 if retry else 0.34) * pitch, pickup),
            (meet, 0.154, pickup),
            (outside, 0.158, rot(0, -pi / 4) @ frame),
            (outside, 0.094, upright),
            (outside, 0.67 * pitch, upright),
        ]:
            q = solve_ik(c.robot[right], [*xy, c.z + z], orientation, iterations=0)
            if q is None or (route and np.max(abs(q - route[-1])) > pi):
                break
            route.append(q)
        else:
            break
    else:
        return
    for i, q in enumerate(route):
        yield move("stand tile", right, q, float(i < 3), 0.145 if not i else 0.06, 1)
        if i == 2:
            yield move("pinch tile", right, q, 0, stay=6)
        if i == 3:
            yield None
            if agent.aperture(right) < 0.05:
                yield move("miss", right, q, 1)
                if not retry and agent.frames <= 416:
                    # A fingertip can slide the tile as the jaws close.
                    # Clear the head view and refit before a lower pinch.
                    clear = solve_ik(
                        c.robot[right],
                        [meet[0] + 0.15, meet[1], c.z + 0.165],
                        frame,
                        iterations=0,
                    )
                    if clear is None:
                        return
                    yield move("clear relay", right, clear, 1, 0.13)
                    yield None
                    return (yield from stand_tile(agent, meet, dst, pitch, retry=True))
                return
    # The inside finger must fit between the last standing tile and
    # the staged tile until it has risen above the row.
    opening = min(1.0, (0.5 * pitch + 0.008) / 0.044)
    yield move("seat tile", right, route[-1], 0, stay=3)
    yield move("release tile", right, route[-1], opening, stay=3, minimum=8)
    yield move("clear row", right, route[-2], opening, 0.058)
    prev = route[-2]
    # An X-only push misses a tile that slipped toward the robot during
    # the roll. Regrasp across its narrow faces, with both pads inside
    # the tile's X footprint. This centers Y without brushing the neighbor.
    # Lift the base clear before translating. Dragging it on the table
    # can leave the tile behind even when the gripper reaches the target.
    if agent.frames < 496:
        height = 0.655 * pitch
        for xy, z, grip, label, ticks, stay in (
            (outside, 0.108, 1, "align faces", 3, 0),
            (outside, height, 1, "align faces", 5, 0),
            (outside, height, 0, "center tile", 5, 4),
            (outside, height + 0.004, 0, "lift upright", 3, 0),
            (dst, height + 0.004, 0, "carry upright", 8, 1),
            (dst, height, 0, "seat upright", 3, 2),
            (dst, height, 1, "free faces", 6, 2),
            (dst, 0.108, 1, "free faces", 4, 0),
        ):
            q = down(c, right, xy, z, pi / 2, prev)
            if q is None:
                return
            yield move(
                label,
                right,
                q,
                grip,
                0.15 if z > 0.1 else 0.064,
                minimum=ticks,
                stay=stay,
            )
            prev = q
    # Observe with both fingers outside the row. Approach the measured
    # outer edge and stop at one pitch from the last standing neighbor.
    prev = down(c, right, dst + [0.090, 0], 0.114, pi / 2, prev)
    if prev is None:
        return
    yield move("inspect row", right, prev, 0, 0.11)
    yield None
    gap = replacement_gap(agent.camera, dst, pitch)
    agent.mem["replacement_gap"] = gap
    edge = 0.5 * pitch + 0.012
    start = edge + max(gap, 0.031) + 0.012
    # Accumulated pitch error can put the seam left of the search window.
    refit = not gap and agent.frames <= 544
    shift = replacement_gap(agent.camera, dst, pitch, refit=True) if refit else 0
    for dx, z, label in [
        (start, 0.021, "square tile"),
        (edge + (gap or 0.031), 0.021, "close gap" if gap else "square tile"),
        (edge + 0.010, 0.021, "square tile"),
        (edge - shift, 0.021, "square tile"),
        (0.070, 0.021, "square tile"),
        (0.070, 0.115, "square tile"),
    ]:
        prev = down(c, right, dst + [dx, 0], z, pi / 2, prev)
        if prev is None:
            return
        yield move(
            label,
            right,
            prev,
            0,
            0.11 if z > 0.10 else 0.059,
            minimum=12 if dx < edge else 4 if dx < 0.070 else 3,
            stay=4 if dx <= edge else 0,
        )
    yield move("open", right, prev, 1, stay=2)
    return True


def replacement_gap(c, dst, pitch, *, refit=False):
    """Measure the gap between bright tops or, on refit, the neighbor's inward offset."""
    left, center, right = c.project(
        [[dst[0] + i * pitch, dst[1], c.z + 1.31 * pitch] for i in (-1, 0, 1)]
    )
    scale = right[0] - center[0]
    y = round(center[1]) - (round(0.1 * scale) if refit else 0)
    x = round(left[0]) - (round(0.6 * scale) if refit else 0)
    end = round(right[0])
    if x < 0 or end > c.rgb.shape[1] or not 2 <= y < len(c.rgb) - 2:
        return 0
    strip = c.rgb[y - 2 : y + 3, x:end]
    white = (strip.min(2) > 148).mean(0) >= 0.6
    # Reject a single seam, an occluded top or a missing neighbor.
    if not len(white) or not white[0]:
        return 0
    dark = np.flatnonzero(~white)
    for gap in np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1):
        if not (0.20 if refit else 0.28) * scale < len(gap) < 0.82 * scale:
            continue
        shift = (center[0] - x - gap[0]) / scale - 0.5
        if refit and not 0.18 < shift < 0.60:
            continue
        if not refit and abs(gap[0] - 0.5 * scale) > 0.24 * scale:
            continue
        visible = white[gap[-1] + 1 : gap[-1] + 1 + round(0.55 * scale)]
        if visible.sum() >= 0.45 * scale:
            return pitch * shift if refit else pitch * len(gap) / scale
    return 0


def tile_surface(c, xy, z):
    """Check for a light tile surface at a predicted point in the head view."""
    u, v = np.rint(c.project([*xy, c.z + z])).astype(int)
    if not 5 <= u < c.rgb.shape[1] - 5 or not 5 <= v < c.rgb.shape[0] - 5:
        return False
    patch = c.rgb[v - 5 : v + 6, u - 5 : u + 6]
    return bool(((np.ptp(patch, axis=2) < 42) & (patch.max(2) > 158)).mean() > 0.5)


def make_kong(agent, c):
    # Track the returning wrist below the stationary upper arm. Allow a
    # small exposure change when the opponent moves out of the scene.
    initial = HomeGate.crop(c)[32:].astype(float)
    row = tile_row(c)
    wall = wall_end(c)
    stable = 0
    while agent.frames < 390:
        yield None
        now = agent.camera
        # The moving arm can leave and return between sampled frames.
        # Require both a visible discard and a sustained home silhouette.
        delta = HomeGate.crop(now)[32:] - initial
        exposure = np.clip(np.median(delta, axis=(0, 1)), -12, 12)
        diff = np.max(abs(delta - exposure), axis=2)
        home = (diff > 29).mean() < 0.021 and diff.mean() < 12
        if not home and initial.std() > 10:
            current = HomeGate.crop(now)[32:].astype(float)
            home = (
                current.std() > 10
                and np.corrcoef(initial.ravel(), current.ravel())[0, 1] > 0.88
            )
        box = discard_box(now) if home else None
        # Contour points are pixel centers. Include the outer half pixel
        # of ink in the small head crop, keeping the wrist geometry intact.
        patch = None
        if box is not None:
            bounds = box + 0.5 * np.sign(box - box.mean(0))
            patch = rectified(now.rgb, bounds, full=True)
        stable = stable + 1 if patch is not None else 0
        if stable >= 3:
            break
    else:
        return
    if not row:
        return
    centers, faces = row
    head = head_match(faces, patch)
    yield from scan_tiles(agent, c, centers)
    original = faces
    faces, _ = wrist_faces(agent.camera, centers, faces, box, patch)
    # Frame the discard separately. The face on the table is viewed
    # almost head-on by a downward wrist just behind the printed area.
    pitch = np.linalg.norm(centers[1] - centers[0])
    flat = c.unproject_plane(box, 0.62 * pitch)
    discarded_xy = flat.mean(0)[:2]
    reader = arms(c, discarded_xy, discarded_xy)[0]
    q = tile_read_pose(
        c,
        reader,
        flat,
        (
            (
                np.array([*discarded_xy, c.z + 0.175]) - [0, distance, 0],
                R_downward(pi, tilt, pi / 2),
            )
            for distance in (0.024, 0.045, 0.065, 0.085, 0.11)
            for tilt in np.arange(0.0, 0.86, 0.05)
        ),
    )
    if q is not None:
        yield move("read discard", reader, q, 1, 0.14, 2)
        yield None
        _, patch = wrist_faces(agent.camera, centers, faces, box, patch)
    sampled = sum(a is not b for a, b in zip(original, faces))
    if sampled >= len(faces) - 2:
        i = ink_triplet(faces, patch)
    else:
        i = matching_triplet(faces, patch) if head is None else head
    agent.mem["triplet"] = i
    side = arms(c, centers[i + 1], centers[i + 1])[0]
    park = reset(agent, [s for s in c.robot if s != side])
    for j, p in enumerate(centers[i : i + 3]):
        # Bias the outer contacts inward so the finger corners cannot
        # catch a fourth tile. Keep the central push on the measured seam grid.
        p = p + [(1 - j) * 0.09 * pitch, 0]
        prev = agent.joints(side)
        # Short tool dimension along the row, above the final fallen tile.
        for k, (offset, z) in enumerate(
            [
                (-1.03 * pitch, 0.113),
                (-0.82 * pitch, 1.08 * pitch),
                (-0.55 * pitch, 1.08 * pitch),
                (0.03 * pitch, 1.05 * pitch),
                (0.46 * pitch, 1.01 * pitch),
                (0.46 * pitch, 0.115),
            ]
        ):
            q = down(c, side, p + [0, offset], z, pi / 2, prev)
            if q is None:
                return
            # Park the other wrist during the first unloaded approach.
            # Both arms finish above the tiles before contact begins.
            if j == 0 and k == 0:
                yield Step(
                    "declare kong", {side: (q, 0), **park.goals}, 0.14, minimum=4
                )
            else:
                speed, ticks = (0.095, 3) if z > 0.1 else (0.062, 4)
                yield move("declare kong", side, q, 0, speed, minimum=ticks)
            prev = q
    yield replace(reset(agent), speed=0.16)
    yield None
    # Check white faces on the table and the replacement at standing
    # height. Record the two checks independently for replay.
    now = agent.camera
    agent.mem["revealed"] = tuple(
        k
        for k, p in enumerate(centers[:-1])
        if tile_surface(now, p + [0, 1.35 * pitch], 0.62 * pitch)
    )
    if wall and agent.frames < 445:
        # If the declared set was at the right edge, the new neighbor
        # is the last tile still standing, not the end of the old row.
        neighbor = centers[i - 1] if i + 3 == len(faces) else centers[-2]
        dst = neighbor + [pitch, 0]
        if not (yield from draw_tile(agent, c, wall, dst, pitch)):
            return
        yield None
        agent.mem["remaining_gap"] = replacement_gap(agent.camera, dst, pitch)
        # Returning home can sweep an open finger over the new end tile.
        # The rules permit finishing with both grippers open and clear.
        agent.holding = True
        agent.mem["replacement_visible"] = tile_surface(agent.camera, dst, 1.31 * pitch)
