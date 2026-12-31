"""Locate the vessel axes from visible body, neck and opening contours."""

from copy import copy
from dataclasses import replace

import cv2
import numpy as np

from .language import distance
from .vision import Item, background, edge_maps, fit_circle_3d


def middle(t):
    x, y, w, h = cv2.boundingRect(t)
    return np.array([x + (w - 1) / 2, y + (h - 1) / 2])


def cup_opening(c, cup, items, height):
    # A red handle can move the silhouette center by half a rim radius.
    x, y, w, h = cv2.boundingRect(cup.contour)
    # With a contrasting table the body proposal can contain *only*
    # the red wall. Its pale opening is then above the bounding box.
    wall_only = cup.color[0] - max(cup.color[1:]) > 100 and cup.w < 0.064
    approx = c.xy([x + 0.42 * w, y + (-0.45 if wall_only else 0.28) * h], height)
    choices = []
    for r in items:
        u, v = middle(r.contour)
        if not (
            x - 0.18 * w < u < x + 0.98 * w
            and y - (0.95 if wall_only else 0.35) * h < v < y + 0.62 * h
            and r.solid > 0.68
        ):
            continue
        center, d, err = fit_circle_3d(c, r.contour, height)
        if 0.034 < d < 0.088 and err < 0.15:
            cost = (
                err
                + abs(d - 0.057) * 3
                + np.linalg.norm(center - approx) * 3
                + 0.0005 * np.ptp(r.color)
            )
            choices.append((cost, center))
    return min(choices, key=lambda a: a[0])[1] if choices else approx


def _cup_evidence(c, a):
    """Look for a red wall below a lighter opening, even on a red table."""
    x, y, w, h = cv2.boundingRect(a.contour)
    rgb = c.rgb[y : y + h, x : x + w].astype(float)
    red = rgb[:, :, 0] - rgb[:, :, 1:].max(2)
    top = rgb[: h // 2].mean(2)
    wall = rgb[h // 2 :].mean(2)
    contrast = np.percentile(top, 80) - np.median(wall)
    return np.mean(red[h // 2 :] > 83) + np.clip(contrast / 125, 0, 1)


def _foreground(xy, *, bottle=False):
    # A bottle can stand behind the mug, still in front of the back row.
    return abs(xy[0]) <= (0.30 if bottle else 0.26) and -0.19 <= xy[1] <= (
        0.115 if bottle else 0.05
    )


def _cavities(c):
    """A shaded inner wall can survive even when the outer wall disappears."""
    height = 0.083
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    shadow = cv2.GaussianBlur(gray, (0, 0), 17).astype(float) - gray
    visible = c.robot_mask_head() == 0
    for threshold in (10, 20, 32, 5):
        mask = np.uint8((shadow > threshold) & visible)
        for t in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(t)
            if not (16 <= w <= 65 and 0.4 * w < h < 1.1 * w):
                continue
            if cv2.contourArea(t) < 0.58 * w * h:
                continue
            xy, d, error = fit_circle_3d(c, t, height)
            if not (abs(xy[0]) < 0.22 and -0.18 <= xy[1] <= 0.05):
                continue
            if not (0.040 < d < 0.074 and error < 0.085):
                continue
            # The near inner wall is shaded, with a lighter rim just
            # beyond it. Require this across the throat, not at one pixel.
            toward = c.org[:2] - xy
            toward /= max(np.linalg.norm(toward), 1e-6)
            across = np.array([-toward[1], toward[0]])
            strip = xy + d * np.linspace(-0.22, 0.22, 7)[:, None] * across
            shifts = np.array([0, 0.28, 0.56])[:, None, None] * d * toward
            pts = (strip + shifts).reshape(-1, 2)
            uv = c.project(np.c_[pts, np.full(len(pts), c.z + height)])
            samples = cv2.remap(
                gray, uv.astype("f").reshape(3, -1, 2), None, cv2.INTER_LINEAR
            )
            center, inside, rim = samples.mean(axis=1)
            if rim - inside < 16 or inside > center + 5:
                continue
            quality = 1.3 - 6 * error + min(0.25, (rim - inside) / 240)
            color = np.median(c.rgb[y : y + h, x : x + w], axis=(0, 1))
            yield Item(xy, d, d, height, 0, color, quality, t, 1.0)


def _partial_pair(c, pool, items, cluttered=False):
    cups = sorted(
        pool,
        key=lambda a: (
            a.quality
            - 0.7 * abs(np.log(a.w / 0.087))
            - 1.1 * distance(a, "red")
            + 0.72 * _cup_evidence(c, a)
            - 0.55 * abs(np.log(a.l / a.w / 1.2))
            - 0.9 * np.linalg.norm(a.xy)
        ),
        reverse=True,
    )
    for cup in cups:
        dst = cup_opening(c, cup, items, 0.083)
        if not cluttered or _foreground(dst):
            break
    else:
        return
    caps = [
        p
        for p in items
        if 0.013 < p.w < 0.05
        and p.l < 0.092
        and np.max(p.color) < 117
        and p.solid > 0.55
    ]
    options = []
    # Deduplication may keep the full bottle outline instead of its body.
    # Reconsider overlapping shoulder contours when paired with a cap.
    for a in items:
        if not (
            0.042 < a.w
            and 0.05 < a.l
            and abs(a.xy[0]) < 0.435
            and -0.24 < a.xy[1] < 0.25
        ):
            continue
        if a is cup or a.w > 0.116 or a.l > 0.193:
            continue
        uv = middle(a.contour)
        # The body contour is shorter than the entire bottle. Keep the
        # centerline fixed when moving the contact up to 45% of total height.
        body = c.xy(uv, 0.054)
        if cluttered and not _foreground(body, bottle=True):
            continue
        if np.linalg.norm(body - dst) < 0.067:
            continue
        pairs = []
        for cap in caps:
            neck_uv = middle(cap.contour)
            if neck_uv[1] > uv[1] - 9:
                continue
            neck = c.xy(neck_uv, 0.146)
            error = np.linalg.norm(neck - body)
            if error < 0.052:
                # A shadow on the shoulder can align perfectly with the
                # label below it. Prefer the burgundy neck over this pair.
                red = cap.color[0] - max(cap.color[1:])
                cost = error + 0.2 * abs(cap.w - 0.031)
                cost += 0.030 * np.clip((24 - red) / 14, 0, 1)
                pairs.append((cost, neck_uv))
        h = 0.17
        bonus = 0
        if pairs:
            error, neck_uv = min(pairs, key=lambda a: a[0])
            bonus = 1.35 - 18 * error
            # Intersect the neck ray with the vertical through the body.
            ray = c.xy(neck_uv, 0) - c.org[:2]
            z = (c.org[2] - c.z) * (
                1 - np.dot(body - c.org[:2], ray) / max(1e-6, ray @ ray)
            )
            # A partial label shifts the body midpoint along the camera
            # ray. Limit its influence on both height and pickup depth.
            h = float(np.clip(0.75 * h + 0.25 * (z + 0.024), 0.151, 0.198))
            body = 0.35 * body + 0.65 * c.xy(neck_uv, h - 0.024)
        score = (
            a.quality
            + bonus
            - 0.85 * abs(np.log(a.w / 0.071))
            - 0.42 * abs(np.log(a.l / a.w / 1.36))
            - 0.007 * np.ptp(a.color)
            - 1.6 * np.linalg.norm(body)
            - 0.75 * np.linalg.norm(body - dst)
        )
        # The partial proposal's long side is the body length. Stereo
        # needs the cap diameter as its initial ring size.
        options.append((score, replace(a, xy=body, h=h, l=0.028)))
    if options:
        return max(options, key=lambda v: v[0])[1], replace(cup, xy=dst, h=0.083)


def _vase_bodies(c, valid, gray, vase, items):
    """Generate silhouettes independently of the upstream vase proposal."""
    dev, threshold = background(c.rgb, valid)
    masks = [dev > max(15, threshold), gray < np.percentile(gray[valid], 35) * 0.57]
    masks.extend(edge_maps(c.rgb))
    contours = [a.contour for a in items if a.l > 0.085]
    if vase is not None:
        contours.append(vase.contour)
    for mask in masks:
        binary = cv2.morphologyEx(
            np.uint8((mask > 0) & valid), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        contours.extend(
            cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        )
    seen = set()
    for t in contours:
        x, y, w, h = cv2.boundingRect(t)
        if (x, y, w, h) in seen or not (
            18 <= w <= 122 and 37 <= h <= 147 and 0.65 * w < h < 4.8 * w
        ):
            continue
        seen.add((x, y, w, h))
        if cv2.contourArea(t) < 0.26 * w * h:
            continue
        # Use the top band even for a completely black interior connected
        # to the stem. Perspective can displace it far from the belly.
        top = t[:, 0][t[:, 0, 1] < y + min(h * 0.33, w * 0.4)]
        if len(top) < 6:
            continue
        left, right = np.percentile(top[:, 0], [3, 97])
        mouth = np.array([(left + right) / 2, y + min(0.31 * (right - left), 0.24 * h)])
        # The belly can enter the top third on one side only. Fit just
        # the back arc at rim height, before the silhouette widens.
        arc = t[t[:, 0, 1] < y + min(13, 0.20 * h)]
        rim_fit = 0
        if len(arc) >= 16:
            center, diameter, err = fit_circle_3d(c, arc, 0.145)
            uv = c.project([*center, c.z + 0.145])
            if (
                0.039 < diameter < 0.078
                and err < 0.085
                and np.ptp(c.xy(arc[:, 0], 0.145)[:, 0]) > 0.72 * diameter
                and x < uv[0] < x + w
                and y + 4 < uv[1] < y + 0.30 * h
            ):
                mouth = uv
                rim_fit = 0.42 - 3 * err
        xy = c.xy(mouth, 0.145)
        if abs(xy[0]) > 0.415 or not -0.23 < xy[1] < 0.25:
            continue
        foot = c.project([*xy, c.z])
        # A standing vessel should continue down the projected vertical.
        miss = abs(foot[0] - x - w / 2) / w + abs(foot[1] - y - h * 0.86) / h
        patch = c.rgb[y : y + h, x : x + w].astype(float)
        yellow = np.minimum(patch[:, :, 0], patch[:, :, 1]) - patch[:, :, 2]
        if np.mean(yellow > 68) > 0.27:
            continue
        strength = np.mean(dev[y : y + h, x : x + w] > threshold)
        score = strength + 0.6 * min(1, h / 65) - 0.85 * miss + rim_fit
        yield score, mouth, w, h


def _opening_guess(c, vase, items, estimate):
    """Score mouth candidates against an upright body, including solid black rims."""
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    valid = c.robot_mask_head() == 0
    roi = np.zeros_like(gray)
    for height in (0, 0.165):
        c.hull(
            roi,
            np.array(
                [[x, y, c.z + height] for x in (-0.46, 0.46) for y in (-0.26, 0.26)]
            ),
        )
    valid &= roi > 0
    if not valid.any():
        return estimate
    bodies = list(_vase_bodies(c, valid, gray, vase, items))
    candidates = []
    for score, uv, w, h in bodies:
        xy = c.xy(uv, 0.145)
        candidates.append((score - min(0.45, 3 * np.linalg.norm(xy - estimate)), xy))
    # Contrast against the local rim survives colored lighting and patterns.
    local = cv2.GaussianBlur(gray, (0, 0), 10).astype(float) - gray
    for mask in [local > 24, gray < 78, gray < 120, gray < 158]:
        for t in cv2.findContours(
            np.uint8(mask & valid), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )[0]:
            x, y, w, h = cv2.boundingRect(t)
            if not (
                12 <= w <= 57
                and 0.22 * w < h < 1.18 * w
                and cv2.contourArea(t) > 0.38 * w * h
            ):
                continue
            uv = middle(t)
            xy = c.xy(uv, 0.145)
            if abs(xy[0]) > 0.415 or not -0.23 < xy[1] < 0.25:
                continue
            support = max(
                (
                    score - 2 * np.linalg.norm(uv - top) / bw
                    for score, top, bw, bh in bodies
                    if abs(uv[1] - top[1]) < 0.26 * bh
                ),
                default=-1,
            )
            contrast = np.mean(local[y : y + h, x : x + w])
            if support < -0.35 or contrast < 8:
                continue
            score = (
                support
                + min(1.3, contrast / 48)
                - 0.012 * abs(w - 32)
                - 0.35 * abs(h / w - 0.63)
                - min(0.45, 3 * np.linalg.norm(xy - estimate))
            )
            candidates.append((score, xy))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else estimate


def _local_foreground(rgb):
    """Compare against a neighborhood wider than the shoulder or handle.

    The diamonds on a woven table change all channels together. Discount
    that variation but retain large brightness changes on neutral vessels.
    """
    smooth = cv2.GaussianBlur(rgb, (5, 5), 1.2)
    small = cv2.resize(smooth, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    table = cv2.resize(cv2.medianBlur(small, 27), rgb.shape[1::-1])
    residual = smooth.astype(np.int16) - table
    chroma = np.ptp(residual, axis=2)
    light = abs(residual.mean(axis=2))
    for threshold in (13, 50):
        mask = np.uint8((chroma > threshold) | (light > 56))
        yield cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _outlines(c, *, bottles=False):
    """Keep whole tall silhouettes even when generic proposals split at a label."""
    visible = c.robot_mask_head() == 0
    roi = np.zeros_like(visible, np.uint8)
    c.hull(roi, np.array([[x, y, c.z] for x in (-0.48, 0.48) for y in (-0.27, 0.30)]))
    valid = visible & (roi > 0)
    dev, threshold = background(c.rgb, valid)
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    dark = (
        gray < np.clip(np.median(gray[valid]) * 0.56, 30, 76)
        if valid.any()
        else gray < 50
    )
    masks = [
        dev > max(14, threshold),
        dev > max(25, 1.6 * threshold),
        dark,
        *edge_maps(c.rgb),
    ]
    if bottles:
        # Cast shadows can join the foot to the wood grain, making the
        # bottle appear much taller. Keep the neutral wall and burgundy
        # neck connected without extending the wall through the shadow.
        r, g, _ = cv2.split(c.rgb.astype(np.int16))
        wall = (np.ptp(c.rgb, axis=2) < 35) & (gray > 76)
        neck = (g < 48) & (r > g + 12)
        masks.append(
            cv2.morphologyEx(
                np.uint8(wall | neck), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
            )
        )
        masks.extend(_local_foreground(c.rgb))
    seen = set()
    for mask in masks:
        binary = cv2.morphologyEx(
            np.uint8((mask > 0) & visible), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            rect = cv2.boundingRect(t)
            x, y, w, h = rect
            if rect in seen or not (14 <= w <= 150 and 23 <= h <= 195 and h > 0.54 * w):
                continue
            seen.add(rect)
            area = cv2.contourArea(t)
            if area < 0.24 * w * h:
                continue
            xy = c.xy(middle(t), 0.065)
            if abs(xy[0]) > 0.45 or abs(xy[1]) > 0.31:
                continue
            crop = np.zeros((h, w), np.uint8)
            cv2.drawContours(crop, [t - [x, y]], -1, 1, -1)
            fg = crop != 0
            color = np.median(c.rgb[y : y + h, x : x + w][fg], axis=0)
            support = np.mean(dev[y : y + h, x : x + w][fg] > threshold)
            solid = area / max(1, cv2.contourArea(cv2.convexHull(t)))
            yield Item(xy, 0, 0, 0, 0, color, solid + 0.55 * support, t, solid)


def _profile(c, item):
    """Rectify onto the table. A vertical axis projects radially away from
    the camera. Its near tangent is on the foot, the far one on the lip.
    """
    t = item.contour
    pts = c.xy(t[:, 0]) - c.org[:2]
    radial = pts.mean(axis=0)
    radial /= max(np.linalg.norm(radial), 1e-6)
    lateral = np.array([-radial[1], radial[0]])
    depth = pts @ radial
    along = (depth - depth.min()) / max(1e-6, np.ptp(depth))
    body = pts[(along > 0.08) & (along < 0.42)] @ lateral
    neck = pts[along > 0.86] @ lateral
    if min(len(body), len(neck)) < 6:
        return
    width = np.ptp(body)
    if not 0.025 < width < 0.19:
        return
    # Back arc only. A handle, a flared stem and even a jet-black interior
    # leave this tangent intact. Use the neck span for very small caps.
    arc = t[depth >= depth.max() - min(0.022, 0.42 * np.ptp(neck))]
    if len(arc) < 6:
        return
    center, diameter, err = fit_circle_3d(c, arc, 0)
    if not 0.80 * np.ptp(neck) < diameter < 1.55 * np.ptp(neck) or err > 0.085:
        diameter = np.ptp(neck)
        center = (
            c.org[:2]
            + radial * (depth.max() - diameter / 2)
            + lateral * (neck.min() + neck.max()) / 2
        )
        err = 0.10
    ray = center - c.org[:2]
    distance = np.linalg.norm(ray)
    if distance < 0.16:
        return
    axis = ray / distance
    # The base diameter is slightly smaller than the apparent width of
    # the projected wall. Exclude the handle from a mug's base estimate.
    lower = (pts @ axis).min()
    base = lower + 0.46 * width
    foot_support = 0.0
    front = t[(pts @ axis) < lower + 0.016]
    if len(front) >= 12:
        foot, span, residual = fit_circle_3d(c, front, 0)
        tangent = (foot - c.org[:2]) @ axis
        gap = np.linalg.norm(foot - c.org[:2] - tangent * axis)
        if residual < 0.055 and gap < 0.015 and 0.45 * width < span < 1.1 * width:
            base = tangent
            if gap < 0.006 and residual < 0.035:
                foot_support = 0.28
                # A narrow cylindrical neck can form its own closed outline.
                # Require a broad footprint or an independently visible wall.
                if 0.050 < span < 0.085 and diameter < 0.075:
                    width = min(width, 1.25 * span)
        elif gap > 0.020 and span < 0.6 * width:
            # A cast shadow extending towards the camera gives implausible
            # height. Revert to the separate neck/shoulder model.
            return
    scale = base / distance
    height = (1 - scale) * (c.org[2] - c.z)
    xy = c.org[:2] + scale * ray
    if not (0.025 < height < 0.28 and abs(xy[0]) < 0.41 and abs(xy[1]) < 0.24):
        return
    # Sideways displacement of a shadow or a second object joined to the foot.
    miss = abs((body.min() + body.max()) / 2 - (xy - c.org[:2]) @ lateral)
    score = item.quality + foot_support - 4 * err - 20 * miss
    return replace(item, xy=xy, w=width, l=diameter * scale, h=height, quality=score)


def _profiles(c, *, bottles=False):
    for item in _outlines(c, bottles=bottles):
        p = _profile(c, item)
        if p is not None:
            yield p


def _at_height(c, a, z):
    scale = (c.org[2] - c.z - z) / (c.org[2] - c.z - a.h)
    return replace(a, h=z, xy=c.org[:2] + scale * (a.xy - c.org[:2]), l=a.l * scale)


def _over_foot(c, rim, foot):
    """Keep the distance measured at the foot when refining the rim ray."""
    distance = np.linalg.norm(foot - c.org[:2])
    scale = distance / max(1e-6, np.linalg.norm(rim.xy - c.org[:2]))
    height = rim.h + (1 - scale) * (c.org[2] - c.z - rim.h)
    return _at_height(c, rim, height)


def _stereo(c, a, bounds):
    """Test the head rim cone in each visible wrist. A stripe can support
    one arc, so require a distinct maximum distributed around the circle.
    """
    z = np.arange(*bounds, 0.001)
    scale = (c.org[2] - c.z - z) / (c.org[2] - c.z - a.h)
    centers = c.org[:2] + scale[:, None] * (a.xy - c.org[:2])
    angles = np.arange(64) * np.pi / 32
    ring = np.c_[np.cos(angles), np.sin(angles)] * (a.l / 2)
    best = 0.0
    result = a
    for side, view in getattr(c, "wrists", {}).items():
        if (np.r_[a.xy, c.z + a.h] - view.org) @ view.R[:, 2] < 0.10:
            continue
        edges = cv2.Canny(cv2.GaussianBlur(view.rgb, (3, 3), 0.8), 25, 65)
        edges[c.wrist_finger_mask(side) != 0] = 0
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        xyz = np.empty((len(z), len(ring), 3))
        xyz[:, :, 2] = c.z + z[:, None]
        for factor in (1.0, 0.92, 1.08):
            xyz[:, :, :2] = centers[:, None] + scale[:, None, None] * ring * factor
            uv = view.project(xyz).astype("f")
            d = cv2.remap(dist, uv, None, cv2.INTER_LINEAR, borderValue=50)
            support = np.exp(-0.5 * (d / 2.2) ** 2).reshape(len(z), 8, -1).mean(2)
            score = support.mean(1)
            i = score.argmax()
            if (
                score[i] > max(0.51, best)
                and score[i] - np.median(score) > 0.22
                and np.sum(support[i] > 0.35) >= 5
            ):
                best = score[i]
                result = _at_height(c, a, z[i])
    return result


def inspected_rim(c, side, rim, bounds, reference=None):
    """Use the close wrist bearing to correct both coordinates of the opening.

    Sliding along the head ray alone cannot correct a lateral error, e.g.
    when only a crescent of the throat was visible in the head image.
    """
    first = reference is None
    if first:
        reference = c
    estimate = _stereo(c, rim, bounds) if first else rim
    view = c.wrists[side]
    bearing = reference.project([*rim.xy, c.z + rim.h])
    gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 20, 55)
    edges[c.wrist_finger_mask(side) != 0] = 0
    # A handle or a painted wall can join the rim to a much larger
    # contour. Also fit the arcs close to the stereo prediction.
    contours = list(cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0])
    pixels = cv2.findNonZero(edges)
    if pixels is None:
        return estimate
    pixels = pixels.reshape(-1, 1, 2)
    radial = np.linalg.norm(view.xy(pixels[:, 0], estimate.h) - estimate.xy, axis=1)
    contours.append(pixels[abs(radial - estimate.l / 2) < 0.005])
    choices = []
    for contour in contours:
        if len(contour) < 48:
            continue
        # Changing the horizontal fit plane scales the entire ring about
        # the camera, leaving the center bearing unchanged.
        xy, diameter, error = fit_circle_3d(view, contour, rim.h)
        if error > 0.075 or not 0.015 < diameter < 0.155:
            continue
        rays = view.xy(contour[:, 0], rim.h) - xy
        sectors = np.floor(np.arctan2(rays[:, 1], rays[:, 0]) * 6 / np.pi)
        if len(np.unique(sectors)) < 10:
            continue
        uv = view.project([*xy, c.z + rim.h])
        point = reference.triangulate(bearing, view, uv)
        if point is None:
            continue
        z = point[2] - c.z
        if not bounds[0] <= z < bounds[1]:
            continue
        fitted = _at_height(reference, rim, z)
        center = view.xy(uv, z)
        miss = np.linalg.norm(center - fitted.xy)
        diameter *= (view.org[2] - c.z - z) / (view.org[2] - c.z - rim.h)
        ratio = diameter / max(fitted.l, 1e-6)
        if miss > 0.009 or not 0.70 < ratio < 1.45:
            continue
        if not first and (
            miss > 0.002 or abs(z - rim.h) > 0.009 or abs(ratio - 1) > 0.08
        ):
            continue
        cost = error + 8 * miss + 0.12 * abs(np.log(ratio)) + abs(z - estimate.h)
        choices.append((cost, replace(fitted, xy=center, l=diameter)))
    return min(choices, key=lambda p: p[0])[1] if choices else estimate


def paired_rim(head, rim, first, second, side):
    """Fit one circle in both wrist images, independent of the initial depth.

    A dark crescent can anchor the head ray below the opening and make
    sequential stereo lock onto a short neck. Allow a small bearing change
    and require support on opposite sides in both close views.
    """
    views = []
    for c in (first, second):
        view = c.wrists[side]
        gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 20, 55)
        edges[c.wrist_finger_mask(side) != 0] = 0
        views.append((view, cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)))
    angle = np.arange(32) * np.pi / 16
    unit = np.c_[np.cos(angle), np.sin(angle)]
    ray = (rim.xy - head.org[:2]) / (head.org[2] - head.z - rim.h)
    center = np.array([0, 0, 0.164, 0.040])
    coarse = np.arange(-0.012, 0.013, 0.004)
    grids = [
        coarse,
        coarse,
        np.arange(-0.068, 0.069, 0.004),
        np.arange(-0.024, 0.025, 0.004),
    ]
    for sigma in (4.2, 2.0, 1.25):
        candidates = center + np.stack(np.meshgrid(*grids), -1).reshape(-1, 4)
        dx, dy, z, r = candidates.T
        xy = rim.xy + candidates[:, :2] - (z - rim.h)[:, None] * ray
        rings = xy[:, None, :] + r[:, None, None] * unit
        pts = np.dstack([rings, np.broadcast_to(head.z + z[:, None], rings.shape[:2])])
        evidence = []
        for view, dist in views:
            uv = view.project(pts).astype("f")
            d = cv2.remap(dist, uv, None, cv2.INTER_LINEAR, borderValue=50)
            sectors = np.exp(-0.5 * (d / sigma) ** 2).reshape(len(d), 8, 4).mean(2)
            evidence.append(
                0.65 * sectors.mean(1)
                + 0.35 * np.minimum(sectors[:, :4], sectors[:, 4:]).mean(1)
            )
        quality = np.minimum(*evidence)
        score = (
            0.5 * quality + 0.25 * (evidence[0] + evidence[1]) - 5 * np.hypot(dx, dy)
        )
        score -= 1.5 * abs(z - 0.15) + 2 * abs(r - 0.5 * rim.l)
        score[(z < 0.096) | (z > 0.235) | (r < 0.015) | (r > 0.066)] = -np.inf
        i = score.argmax()
        center = candidates[i]
        grids = [np.arange(-4, 5) * (0.001 if sigma > 3 else 0.00035)] * 4
    if quality[i] > 0.55:
        return replace(rim, xy=xy[i], h=z[i], l=2 * r[i])


def _rim(c, xy, height, radii, search):
    """Fit a horizontal ring, requiring contrast around the circumference.

    The dark area may just be a crescent on the near wall. Sample across
    both sides of each projected edge, including the far arc. Cap contrast
    per sample so a handle or a painted line cannot dominate the fit.
    """
    theta = np.arange(40) * np.pi / 20
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    origin = xy
    for step in (0.003, 0.001):
        n = round(search / step)
        grid = np.arange(-n, n + 1) * step
        centers = xy + np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        radii = np.arange(*radii, step)
        rings = centers[:, None, None, :] + radii[None, :, None, None] * unit
        samples = []
        for sign in (-1, 1):
            pts = (rings + sign * 0.0025 * unit).reshape(-1, 2)
            uv = c.project(np.c_[pts, np.full(len(pts), c.z + height)])
            uv = uv.astype("f").reshape(-1, len(unit), 2)
            samples.append(cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR).astype("f"))
        diff = np.max(abs(samples[0] - samples[1]), axis=2)
        arcs = np.minimum(1, diff / 85).reshape(len(centers), len(radii), 8, -1).mean(3)
        score = arcs.mean(2) + 0.3 * np.percentile(arcs, 25, axis=2)
        score -= 4 * np.linalg.norm(centers - origin, axis=1)[:, None]
        i, j = np.unravel_index(score.argmax(), score.shape)
        xy, radius = centers[i], radii[j]
        search, radii = 0.004, (radius - 0.004, radius + 0.005)
    if score[i, j] > 0.42 and np.count_nonzero(arcs[i, j] > 0.24) >= 5:
        return xy, 2 * radius


def cap_ring(c, side, cap, first=None):
    """Check a suspect head bearing against two independent wrist circles."""
    view = c.wrists[side]
    gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 20, 55)
    edges[c.wrist_finger_mask(side) != 0] = 0
    choices = []
    for t in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(t) < 48:
            continue
        xy, d, error = fit_circle_3d(view, t, cap.h)
        miss = np.linalg.norm(xy - cap.xy)
        if error < 0.035 and 0.016 < d < 0.043 and miss < 0.025:
            choices.append((error + 2 * miss, replace(cap, xy=xy, l=d)))
    if not choices:
        return
    ring = min(choices, key=lambda p: p[0])[1]
    if first is None:
        return ring
    a = first.project([*cap.xy, c.z + cap.h])
    b = view.project([*ring.xy, c.z + cap.h])
    point = first.triangulate(a, view, b)
    if point is None or np.linalg.norm(first.org - view.org) < 0.05:
        return
    z = point[2] - c.z
    if 0.145 <= z < 0.255 and abs(z - cap.h) < 0.022:
        prior, current = _at_height(first, cap, z), _at_height(view, ring, z)
        if (
            np.linalg.norm(prior.xy - current.xy) < 0.002
            and abs(prior.l - current.l) < 0.003
        ):
            return replace(current, xy=point[:2])


def _silhouette_pair(c, pool, items):
    """Pair a narrow neck and broad shoulder with a separate short cylinder."""
    outlines = list(_outlines(c, bottles=True))
    # Several masks can describe the same tall object, whose midpoint
    # can project far behind its foot. Require spatially distinct clutter.
    border = []
    for a in outlines:
        if (abs(a.xy[0]) > 0.265 or a.xy[1] > 0.135) and all(
            np.linalg.norm(a.xy - xy) > 0.08 for xy in border
        ):
            border.append(a.xy)
    # A left-side bottle and a stray edge on an otherwise bare table
    # should not exclude the very bottle we need to pick up.
    cluttered = len(border) >= 3 or (
        len(border) == 2
        and np.ptp(border, axis=0).max() > 0.16
        and not any(_cup_evidence(c, a) > 1.1 for a in pool)
    )
    profiles = [p for a in outlines if (p := _profile(c, a)) is not None]
    bottles = [
        p
        for p in profiles
        if p.quality > 0.55
        and 0.148 < p.h < 0.255
        and 0.044 < p.w < 0.105
        and 0.012 < p.l < min(0.047, 0.68 * p.w)
        and (not cluttered or _foreground(p.xy, bottle=True))
    ]
    cups = [
        p
        for p in profiles
        if 0.042 < p.h < 0.12
        and 0.042 < p.l < 0.10
        and 0.042 < p.w < (0.135 if cluttered else 0.122)
        and p.l > 0.44 * p.w
        and (not cluttered or _foreground(p.xy))
    ]
    if cluttered and bottles and not cups:
        # A shadow joined to the foot overestimates mug height. Check
        # the back arc at mug height before considering flat round props.
        for p in profiles:
            if 0.12 <= p.h < 0.145 and p.quality > 1.1 and 0.045 < p.l < 0.08:
                mug = _at_height(c, p, 0.083)
                if np.linalg.norm(mug.xy) < 0.14 and _rim(
                    c, mug.xy, mug.h, (0.021, 0.045), 0.009
                ):
                    cups.append(mug)
    if cluttered or (bottles and not cups):
        for opening in _cavities(c):
            if not bottles:
                # If both silhouettes split, anchor the partial search
                # at the cavity before scoring the red bottle as a mug.
                pool = [opening]
                break
            if all(np.linalg.norm(p.xy - opening.xy) > 0.032 for p in cups):
                cups.append(opening)
    if cluttered and bottles and not cups:
        # A similar-colored wall can disappear into the table while the
        # opening survives. Keep the measured neck instead of letting
        # the red bottle become the "red cup" in the partial fallback.
        for item in items:
            if item.solid < 0.75 or not 0.036 < item.w < 0.09:
                continue
            xy, diameter, error = fit_circle_3d(c, item.contour, 0.083)
            if _foreground(xy) and 0.041 < diameter < 0.079 and error < 0.14:
                cups.append(
                    replace(
                        item,
                        xy=xy,
                        l=diameter,
                        h=0.083,
                        quality=item.quality - 10 * error,
                    )
                )
    pairs = []
    for bottle in bottles:
        for cup in cups:
            gap = np.linalg.norm(bottle.xy - cup.xy)
            if not 0.084 < gap < 0.56:
                continue
            score = (
                bottle.quality
                + cup.quality
                - 6 * abs(bottle.h - 0.18)
                - 10 * abs(bottle.w - 0.071)
                - 12 * abs(bottle.l - 0.028)
                - 9 * abs(cup.h - 0.08)
                - 12 * abs(cup.l - 0.062)
                - np.linalg.norm(cup.xy)
            )
            pairs.append((score, bottle, cup))
    if pairs:
        _, bottle, cup = max(pairs, key=lambda pair: pair[0])
        # A dark neck band can terminate a high-contrast silhouette
        # below the cap. Compare only silhouettes sharing the same foot,
        # so a shadow extending the base cannot lengthen the lever.
        same_foot = [
            p
            for p in bottles
            if np.linalg.norm(p.xy - bottle.xy) < 0.009
            and p.quality >= bottle.quality - 0.24
            and abs(p.l - bottle.l) < 0.009
        ]
        bottle = max(same_foot, key=lambda p: p.h)
    else:
        if cluttered and bottles:
            return
        partial = _partial_pair(c, pool, items, cluttered)
        if partial is None:
            return
        bottle, cup = partial
        # A split bottle does not invalidate a measured cup height.
        nearby = [p for p in cups if np.linalg.norm(p.xy - cup.xy) < 0.04]
        if nearby:
            cup = max(nearby, key=lambda p: p.quality)
    if cluttered and (bottle.h < 0.16 or bottle.l > 0.04):
        # Texture can split the neck or attach a neighboring prop to it.
        # Refit only a suspect silhouette, retaining the same footprint.
        smooth = copy(c)
        smooth.rgb = cv2.GaussianBlur(c.rgb, (0, 0), 1.4)
        for p in _profiles(smooth, bottles=True):
            if not (0.19 < p.h < 0.25 and 0.02 < p.l < 0.036 and 0.06 < p.w < 0.105):
                continue
            if p.quality > 0.85 and np.linalg.norm(p.xy - bottle.xy) < 0.025:
                bottle = p
                break
    # At home the cap may be above the wrist image. A match on the neck
    # band can move a good footprint outside the workspace before inspection.
    measured = _stereo(c, bottle, (0.145, 0.246))
    # For a clipped or merged cap, require a red neck band over the same foot.
    invalid = measured.h <= 0.145 or measured.l > 0.040
    if cluttered and invalid and measured.h >= bottle.h - 0.03:
        for p in items:
            red = max(p.color[1:]) + 38 < p.color[0] < 115
            if not (
                red and 0.016 < p.w < 0.04 and 0.044 < p.l < 0.085 and p.solid > 0.9
            ):
                continue
            xy = c.xy(middle(p.contour), 0.19)
            if np.linalg.norm(xy - bottle.xy) < 0.05:
                measured = replace(bottle, xy=xy, h=0.22, l=0.03)
                break
    if measured.h >= bottle.h - 0.03:
        bottle = measured
    rim = _rim(c, cup.xy, cup.h, (0.021, 0.045), 0.009)
    if rim is not None:
        cup = _over_foot(c, replace(cup, xy=rim[0], l=rim[1]), cup.xy)
    cup = _stereo(c, cup, (0.042, 0.12))
    if cluttered and not (_foreground(bottle.xy, bottle=True) and _foreground(cup.xy)):
        return
    return bottle, cup


def _cup_ring(c):
    # Find a closed raised rim independently of the segmented outer wall.
    # Look for a smooth interior and a consistent edge around the circle.
    theta = np.arange(32) * np.pi / 16
    unit = np.c_[np.cos(theta), np.sin(theta)]
    xy = np.stack(
        np.meshgrid(np.arange(-0.13, 0.131, 0.005), np.arange(-0.16, 0.051, 0.005)), -1
    ).reshape(-1, 2)
    r = np.arange(0.026, 0.050, 0.004)
    for _ in range(2):
        rings = xy[:, None, None, :] + r[None, :, None, None] * unit

        def sample(offset, rings=rings):
            pts = (rings + offset * unit).reshape(-1, 2)
            uv = c.project(np.c_[pts, np.full(len(pts), c.z + 0.081)])
            return cv2.remap(
                c.rgb, uv.astype("f").reshape(-1, 32, 2), None, cv2.INTER_LINEAR
            ).astype("f")

        inner, edge, outer = sample(-0.005), sample(0), sample(0.005)
        contrast = np.maximum(abs(inner - outer), abs(inner - edge)).max(2)
        arc = np.minimum(1, contrast / 56).reshape(-1, 8, 4).mean(2)
        texture = np.abs(inner - np.roll(inner, 1, 1)).mean((1, 2))
        score = arc.mean(1) + 0.5 * np.percentile(arc, 25, axis=1) - 0.015 * texture
        score = score.reshape(len(xy), -1) - 1.4 * np.linalg.norm(xy, axis=1)[:, None]
        i, j = np.unravel_index(score.argmax(), score.shape)
        center, radius, quality = xy[i], r[j], score[i, j]
        grid = np.arange(-0.005, 0.006, 0.001)
        xy = center + np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        r = radius + grid
    if quality > 0.92:
        return _circle_item(c, center, 0.081, radius, quality)


def _circle_item(c, xy, z, r, score):
    theta = np.arange(40) * np.pi / 20
    ring = xy + r * np.c_[np.cos(theta), np.sin(theta)]
    uv = c.project(np.c_[ring, np.full(len(ring), c.z + z)])
    contour = np.rint(uv).astype(np.int32).reshape(-1, 1, 2)
    return Item(xy, 2 * r, 2 * r, z, 0, np.zeros(3), score, contour, 1)


def _neck_axis(c, cup):
    """Fit the band, collar and two wall edges together in the head view."""
    r, g, b = cv2.split(c.rgb.astype("f"))
    neck = (r < 160) & (g < 71) & (r > g + 6) & (r > 0.66 * b)
    # Under strongly tinted light the band can look almost neutral.
    neck |= (r < 105) & (g < 90) & (b < 110)
    neck &= c.robot_mask_head() == 0
    mask = cv2.blur(neck.astype("f"), (9, 9))
    y, x = np.where(mask[::3, ::3] > 0.47)
    uv = np.stack([x, y], axis=1) * 3
    xy = c.xy(uv, 0.19)
    valid = (
        (abs(xy[:, 0]) < 0.30)
        & (xy[:, 1] > -0.246)
        & (xy[:, 1] < 0.065)
        & (np.linalg.norm(xy - cup.xy, axis=1) > 0.105)
    )
    uv = uv[valid]
    if not len(uv):
        return
    # Bound the size of the OpenCV maps even on a burgundy table.
    uv = uv[:: max(1, int(np.ceil(len(uv) / 3000)))]
    heights = np.arange(0.182, 0.237, 0.006)
    for _ in range(2):
        d = c.xy(uv, 0) - c.org[:2]
        scale = 1 - (heights - 0.025) / (c.org[2] - c.z)
        centers = c.org[:2] + d[:, None, :] * scale[:, None]
        centers = centers.reshape(-1, 2)
        h = np.tile(heights, len(uv))
        axis = centers - c.org[:2]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        perp = np.c_[-axis[:, 1], axis[:, 0]]

        def sample(z, offsets, centers=centers, perp=perp):
            pts = (
                centers[:, None, :]
                + perp[:, None, :] * np.array(offsets)[None, :, None]
            )
            z = np.broadcast_to(z, (len(centers),))
            p = np.dstack([pts, np.broadcast_to(c.z + z[:, None], pts.shape[:2])])
            return cv2.remap(
                c.rgb, c.project(p).astype("f"), None, cv2.INTER_LINEAR
            ).astype("f")

        score = 0
        walls = 0
        for z, radius in [
            (h - 0.026, 0.014),
            (h - 0.038, 0.014),
            (0.05, 0.034),
            (0.092, 0.034),
        ]:
            a = sample(
                z, [-radius - 0.008, -radius + 0.007, 0, radius - 0.007, radius + 0.008]
            )
            inside = a[:, 1:4]
            delta = abs(a[:, [0, 4]] - inside[:, [0, 2]]).max(2)
            score += np.clip(delta / 100, 0, 1).mean(1)
            if radius < 0.02:
                red, green, blue = inside.transpose(2, 0, 1)
                score += (
                    (red < 165) & (green < 72) & (red > green + 5) & (red > 0.6 * blue)
                ).mean(1)
            else:
                # Credit a wall only if both flanks differ from the axis.
                support = abs(a[:, [0, 4]] - inside[:, 1:2]).max(2)
                walls += np.clip(support / 75, 0, 1).min(1)
                score -= np.minimum(1, inside.std(1).mean(1) / 60) * 0.5
        # A dark prop above bare table can resemble a neck and collar.
        # Require edges at the two expected wall cross sections as well.
        score -= 2 * np.maximum(0, 0.85 - walls)
        # A tall prop without shoulders does not narrow under the collar.
        lower = sample(h - 0.125, [-0.022, 0.022])
        upper = sample(h - 0.055, [-0.022, 0.022])
        score += np.minimum(1, abs(lower - upper).max(2) / 80).mean(1)
        # The projected foot is a tangent on the table. It disambiguates
        # different heights that project to the same neck centre. Bracket
        # the base more tightly so a near-shifted axis loses foot support.
        pts = (
            centers[:, None, :]
            - axis[:, None, :] * np.array([0.021, 0.036])[None, :, None]
        )
        p = np.dstack([pts, np.full(pts.shape[:2], c.z)])
        foot = cv2.remap(
            c.rgb, c.project(p).astype("f"), None, cv2.INTER_LINEAR
        ).astype("f")
        score += np.minimum(1, abs(foot[:, 0] - foot[:, 1]).max(1) / 100)
        band = sample(h - 0.03, [-0.007, 0, 0.007])
        for z in [h, h - 0.048]:
            score += 0.55 * np.minimum(
                1, abs(band - sample(z, [-0.007, 0, 0.007])).max(2) / 90
            ).mean(1)
        score -= 23 * abs(h - 0.22)
        # Recheck the near row after changing depth along the head ray.
        score[(centers[:, 1] > 0.065) | (abs(centers[:, 0]) > 0.30)] = -np.inf
        i = np.argmax(score)
        center, height, quality = centers[i], h[i], score[i]
        grid = np.arange(-3, 4)
        uv = uv[i // len(heights)] + np.stack(np.meshgrid(grid, grid), -1).reshape(
            -1, 2
        )
        heights = height + grid * 0.002
    if quality > 4.95:
        return _circle_item(c, center, height, 0.015, quality)


def bottle_pair(c, pool, items):
    """Recover a missing bottle or a swapped pair on a patterned surface."""
    pair = _silhouette_pair(c, pool, items)
    if pair:
        bottle, cup = pair
        if (
            0.20 <= bottle.h <= 0.235
            and bottle.xy[1] < 0.065
            and abs(cup.xy[0]) < 0.115
            and -0.16 < cup.xy[1] < 0.05
            and 0.04 < cup.l < 0.11
        ):
            return pair
    ring = _cup_ring(c)
    if ring is None:
        return pair
    axis = _neck_axis(c, ring)
    if axis is None:
        return pair
    if (
        pair
        and np.linalg.norm(cup.xy - ring.xy) < 0.022
        and abs(cup.h - ring.h) < 0.015
    ):
        ring = cup
    return axis, ring


def _yellow(a):
    return min(a.color[:2]) - a.color[2] > 64 and abs(a.color[0] - a.color[1]) < 55


def _vase(profiles, estimate):
    choices = []
    for a in profiles:
        if not (a.quality > 0.60 and 0.095 < a.h < 0.235 and 0.032 < a.l < 0.145):
            continue
        if _yellow(a):
            continue
        score = (
            a.quality
            - min(0.45, 3 * np.linalg.norm(a.xy - estimate))
            - 3 * abs(a.h - 0.145)
        )
        score += 0.30 * (max(a.color) < 55)
        choices.append((score, a))
    if choices:
        return max(choices, key=lambda p: p[0])[1]


def vase_opening(c, vase, items, estimate):
    a = _vase(_profiles(c), estimate)
    if a is not None and a.l >= a.w:
        # A black trumpet's opening can be continuous with its stem.
        guess = _at_height(c, a, 0.145).xy
    else:
        guess = _opening_guess(c, vase, items, estimate)
    rim = _rim(c, guess, 0.145, (0.018, 0.061), 0.021)
    return rim[0] if rim is not None else guess


def _cup_lip(c, src):
    """Pivot around the middle of the lip when both boundaries are visible."""
    edges = cv2.Canny(cv2.GaussianBlur(c.rgb, (3, 3), 0.8), 25, 55)
    for t in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(t) < 35 or np.linalg.norm(c.xy(middle(t), src.h) - src.xy) > 0.020:
            continue
        center, diameter, error = fit_circle_3d(c, t, src.h)
        if (
            error < 0.05
            and 0.001 < src.l - diameter < 0.008
            and np.linalg.norm(center - src.xy) < 0.004
        ):
            return replace(src, xy=(center + src.xy) / 2, l=(diameter + src.l) / 2)
    return src


def ball_job(c, job):
    """Refine the planned pickup and rim together before computing IK."""
    profiles = list(_profiles(c))
    # The yellow wall may have merged with a shadow. Replace its bounding
    # box center only with a supported axis of the expected cup height.
    sources = [
        p
        for p in profiles
        if _yellow(p)
        and p.quality > 1.2
        and 0.055 < p.h < 0.108
        and 0.045 < p.l < 0.081
    ]
    if sources:
        src = max(sources, key=lambda p: p.quality)
        if np.linalg.norm(src.xy - job.obj.xy) < 0.02:
            job.obj = _cup_lip(c, src)
    a = _vase(profiles, job.dst)
    if a is None:
        if job.target is None:
            return job
        a = replace(job.target, h=job.z, xy=job.dst)
    # A flared mouth and visible foot constrain height, but the belly of
    # a round vase can hide the foot or form a second, false rim.
    top = _at_height(c, a, job.z)
    rim = _rim(c, job.dst, job.z, (0.018, 0.061), 0.009)
    xy, diameter = rim if rim is not None else (job.dst, top.l)
    measured = replace(top, xy=xy, l=diameter)
    if a.l >= 0.70 * a.w and np.linalg.norm(top.xy - xy) <= 0.016:
        measured = _over_foot(c, measured, a.xy)
    a = _stereo(c, measured, (0.096, 0.235))
    job.dst, job.z, job.target = a.xy, a.h, a
    return job
