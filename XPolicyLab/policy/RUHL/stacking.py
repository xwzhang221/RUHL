"""Track an exposed top face or rim on its own height plane."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np

from .vision import (
    VERTS,
    Item,
    RimSpan,
    bowls,
    cube_outlines,
    edge_maps,
    fit_cube_3d,
    proposals,
    select_consistent_group,
    unique,
)
from .vision import blocks as legacy_blocks


def _exposed_top(c, a, dist, sparse):
    """A shadow can swallow the base, leaving just the square lid segmented."""
    if a.l > 1.26 * a.w or a.solid < 0.85:
        return
    w = (a.w + a.l) / 2
    pts = c.xy(a.contour[:, 0], w).astype("f")
    xy, (u, v), angle = cv2.minAreaRect(pts)
    fill = cv2.contourArea(pts) / max(1e-8, u * v)
    w = (u + v) / 2
    if not 0.020 < w < (0.052 if sparse else 0.035) or fill < 0.74:
        return
    yaw = np.deg2rad(angle)
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    corners = VERTS[[0, 2, 6, 4], :2] @ axes * w + xy
    # Sample the near face between the crease and its projected contact
    # edge. A card has table pixels on both sides of that contact edge.
    near = np.argmin(
        np.linalg.norm((corners + np.roll(corners, 1, 0)) / 2 - c.org[:2], axis=1)
    )
    t = np.linspace(0.12, 0.88, 11)[:, None]
    points = corners[near] * t + corners[near - 1] * (1 - t)
    low, high = [
        c.project(np.c_[points, np.full(len(points), c.z + z)]) for z in (0, w)
    ]
    uv = np.rint(
        low + np.array([-0.36, 0, 0.45, 1.35])[:, None, None] * (high - low)
    ).astype(int)
    x, y = uv[..., 0].clip(0, dist.shape[1] - 1), uv[..., 1].clip(0, dist.shape[0] - 1)
    contact = np.mean(dist[y[1], x[1]] < 2.2)
    outside, _, side, top = np.median(c.rgb[y, x], axis=1)
    shading = np.linalg.norm(top - side)
    if shading < 14 or np.linalg.norm(side - outside) < 12 or contact < 0.18:
        return
    score = fill + 0.5 * contact + min(0.55, shading / 115) - 1.3 * abs(np.log(u / v))
    return replace(
        a, xy=np.array(xy), w=w, h=w, l=w, jaw=yaw, fit=1 - contact, quality=score
    )


def _cube_pool(c, items):
    """Compare the observed contour with both a standing cube and a flat patch."""
    maps = edge_maps(c.rgb)
    edges = next(maps)
    strong = cv2.distanceTransform(255 - next(maps), cv2.DIST_L2, 3)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    # Count distinct regions, not the many masks of each face. Two close
    # cubes can share a single elongated outline in the head projection.
    foreground = [
        a
        for a in items
        if a.w > 0.017
        and a.l > 0.022
        and a.quality > 0.92
        and abs(a.xy[0]) < 0.41
        and -0.23 < a.xy[1] < 0.15
    ]
    sparse = len(unique(foreground, 0.047, 7)) <= 6
    parents = [
        a.contour
        for a in items
        if 0.09 < a.l < 0.30 and a.l > 2.6 * a.w and a.solid > 0.74
    ]
    candidates = []
    compact = [
        a
        for a in items
        if 0.017 < a.w < 0.092
        and a.l < 0.135
        and a.l / a.w < 2.25
        and a.solid > 0.72
        and abs(a.xy[0]) < 0.405
        and -0.25 < a.xy[1] < 0.165
    ]

    def prior(a):
        return (
            a.quality
            - 3 * max(0, abs(a.xy[0]) - 0.28)
            - 5 * max(0, abs(a.xy[1] + 0.055) - 0.10)
        )

    seen = set()
    for a in sorted(compact, key=prior, reverse=True):
        rect = cv2.boundingRect(a.contour)
        if rect in seen or len(seen) >= 105:
            continue
        seen.add(rect)
        top_face = _exposed_top(c, a, dist, sparse)
        if top_face is not None:
            candidates.append(
                replace(top_face, quality=top_face.quality + prior(a) - 1.0)
            )
        xy, w, yaw, err = fit_cube_3d(c, a.contour, a.xy, a.w)
        if not 0.018 <= w <= 0.058 or err > 1.85:
            continue

        # Remove the vertical parallax before testing aspect. The metric
        # bounding rectangle of a true cube including its sides can be 2:1.
        co, si = np.cos(yaw), np.sin(yaw)
        axes = np.array([[co, -si], [si, co]])
        xyz = np.array([*xy, c.z]) + VERTS * w
        xyz[:, :2] = xy + (xyz[:, :2] - xy) @ axes.T
        model = c.project(xyz)
        obs = c.xy(a.contour[:, 0], w / 2)
        span = np.ptp(obs @ axes, axis=0)
        expected = np.ptp(c.xy(model, w / 2) @ axes, axis=0)
        dims = w + span - expected
        if dims.min() <= 0 or dims.max() > (1.55 if sparse else 1.38) * dims.min():
            continue
        if not sparse and w >= 0.032 and (dims.min() < 0.030 or dims.max() > 0.058):
            continue
        area = cv2.contourArea(a.contour)
        fill = area / max(1, cv2.contourArea(cv2.convexHull(model.astype("f"))))
        if not 0.65 < fill < 1.17:
            continue

        # A flat printed rectangle can have a convincing outer silhouette.
        # Check for the extra crease where its top should meet a vertical face.
        top = model[[1, 3, 7, 5]]
        t = np.linspace(0.12, 0.88, 9)[:, None, None]
        uv = np.rint(top + t * (np.roll(top, 1, axis=0) - top)).astype(int)
        support = (
            dist[
                uv[..., 1].clip(0, dist.shape[0] - 1),
                uv[..., 0].clip(0, dist.shape[1] - 1),
            ]
            < 1.8
        ).mean(0)
        flat = cv2.minAreaRect(obs.astype("f"))[1]
        rectangularity = cv2.contourArea(obs.astype("f")) / max(1e-8, np.prod(flat))
        square_patch = min(flat) > 0.87 * max(flat) and rectangularity > 0.84
        if err > 0.65 and (
            square_patch or (rectangularity > 0.94 and support.min() < 0.23)
        ):
            continue
        x, y, b, h = rect
        texture = min(1.0, c.rgb[y : y + h, x : x + b].std((0, 1)).max() / 40)
        # Soft cast shadows can fit the silhouette, but few of their
        # boundaries survive the high-gradient edge pass.
        x, y = a.contour[:, 0].T
        sharp = np.mean(strong[y, x] < 2.5)
        quality = (
            prior(a)
            - 1.8 * max(0, 0.90 - sharp)
            - 0.56 * err
            - abs(1 - fill)
            + 0.45 * support.mean()
            + 0.32 * support.min()
            + 0.46 * texture
            - 0.85 * abs(np.log(w / (0.041 if w >= 0.032 else 0.025)))
        )
        candidates.append(
            replace(a, xy=xy, w=w, h=w, l=w, jaw=yaw, fit=err, quality=quality)
        )

    def nested(a):
        center = tuple(a.contour[:, 0].mean(0))
        return any(
            b.solid > 0.76
            and 1.55 * a.w < b.w < 0.21
            and 3.15 * a.w < b.l < 0.30
            and cv2.pointPolygonTest(b.contour, center, True) > 4
            for b in items
        )

    # An elongated outline can enclose *two* differently textured cubes.
    # Quarantine its children until we know whether the ordinary pool is short.
    clean, contained = [], {}
    for a in candidates:
        if a.quality < 0.48:
            continue
        if not sparse:
            center = tuple(a.contour[:, 0].mean(0))
            parent = next(
                (
                    i
                    for i, t in enumerate(parents)
                    if cv2.pointPolygonTest(t, center, False) >= 0
                ),
                None,
            )
            if parent is not None:
                contained.setdefault(parent, []).append(a)
                continue
            if nested(a):
                continue
        clean.append(a)

    pool = unique(clean, 0.047, 24, 0.85)
    if len(pool) < 3:
        for children in contained.values():
            pair = unique(children, 0.047, 3, 0.85)
            if len(pair) != 2:
                continue
            a, b = pair
            if (
                min(a.quality, b.quality) > 1.1
                and np.linalg.norm(a.color - b.color) > 85
                and abs(a.w - b.w) < 0.007
                and any(abs(p.w - (a.w + b.w) / 2) < 0.006 for p in pool)
            ):
                clean.extend(children)
        pool = unique(clean, 0.047, 24, 0.85)

    # A top-only interpretation of a whole silhouette overestimates both
    # height and parallax. Resolve competing scales before spatial suppression.
    if len(pool) == 3 and np.ptp([a.w for a in pool]) >= 0.012:
        size = np.median([a.w for a in pool])
        consistent = unique(
            [a for a in clean if abs(a.w - size) < 0.006], 0.047, 3, 0.85
        )
        if len(consistent) == 3:
            return consistent
    return pool


def _contrast_cubes(c):
    """Fit lids and shaded sides against the local table, even on patterned mats."""
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB)
    delta = cv2.absdiff(lab, cv2.medianBlur(lab, 41))
    contrast = np.linalg.norm(delta.astype("f"), axis=2)
    contrast[c.robot_mask_head() != 0] = 0
    items = []
    for threshold in (28, 38, 57):
        mask = np.uint8(contrast > threshold)
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(t)
            if min(w, h) < 9 or max(w, h) > 48:
                continue
            solid = cv2.contourArea(t) / max(1, cv2.contourArea(cv2.convexHull(t)))
            if solid >= 0.77:
                xy, dims, _ = cv2.minAreaRect(c.xy(t[:, 0], 0.018).astype("f"))
                rgb = c.rgb[y + h // 2, x + w // 2].astype(float)
                items.append(
                    Item(
                        np.array(xy),
                        *sorted(dims),
                        0.018,
                        0,
                        rgb,
                        solid + 0.34,
                        t,
                        solid,
                    )
                )
    return _cube_pool(c, items)


def _square_lids(c):
    """Find aligned top faces without requiring closed silhouettes."""
    ppm, z = 600, 0.030
    origin = np.array([330, 120])
    scale = np.array([1, -1]) / ppm
    # Leave a full filter margin beyond the outermost reachable centers.
    corners = np.float32([[0, 0], [660, 0], [660, 324], [0, 324]])
    src = c.project(np.c_[(corners - origin) * scale, np.full(4, c.z + z)])
    H = cv2.getPerspectiveTransform(src.astype("f"), corners)
    rgb = cv2.warpPerspective(c.rgb, H, (660, 324)).astype("f")
    valid = cv2.warpPerspective(255 - c.robot_mask_head(), H, (660, 324))
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.7)

    # Differential contrast normal to each side of a horizontal square.
    def edges(axis):
        delta = np.roll(rgb, 2, axis) - np.roll(rgb, -2, axis)
        return np.minimum(abs(delta).max(2), 65) / 65

    dx, dy = edges(1), edges(0)
    seeds = []
    for r in range(6, 16):
        length = 2 * r - 3
        gx = cv2.blur(dx, (1, length))
        gy = cv2.blur(dy, (length, 1))
        sides = [
            np.roll(g, sign * r, axis)
            for g, axis in ((gx, 1), (gy, 0))
            for sign in (-1, 1)
        ]
        score = (
            sum(sides)
            + np.minimum.reduce(sides)
            - 1.5 * cv2.blur(dx + dy, (length - 4,) * 2)
        )
        good = (
            (score > 1.75)
            & (score == cv2.dilate(score, np.ones((7, 7), np.uint8)))
            & (valid == 255)
        )
        good[:25] = good[-25:] = False
        good[:, :25] = good[:, -25:] = False
        y, x = np.nonzero(good)
        seeds.extend(zip(score[y, x], x, y, [r] * len(x)))
    if not seeds:
        return []
    quality, u, v, r = np.array(sorted(seeds, reverse=True)[:500]).T
    centers = (np.stack([u, v], 1) - origin) * scale
    # Locate the actual gradient peak along each normal. A broad edge
    # can otherwise favor an undersized lid with a uniform interior.
    strengths = []
    for axis in (1, 0):
        d = np.abs(np.roll(rgb, 1, axis) - np.roll(rgb, -1, axis)).max(2)
        d = cv2.blur(d, (1, 7) if axis else (7, 1))
        for sign in (-1, 1):
            span = (r[:, None] + np.arange(-3, 4)) * sign
            x = u[:, None] + (span if axis else 0)
            y = v[:, None] + (0 if axis else span)
            weights = d[y.astype(int), x.astype(int)] ** 2
            strengths.append((weights * span).sum(1) / np.maximum(weights.sum(1), 1))
    left, right, back, front = np.array(strengths)
    refined = centers + np.stack([left + right, front + back], 1) * scale / 2
    radius = np.clip((right - left + front - back) / 4, r - 1, r + 1)
    # Reproject the measured width and center at the implied lid height.
    height = c.org[2] - c.z
    size = 2 * r / ppm

    def on_lid_plane(centers, span):
        size = span * height / (height - z + span)
        rays = c.project(np.c_[centers, np.full(len(size), c.z + z)])
        return c.xy(rays, size[:, None]), size

    xy, size = on_lid_plane(centers, size)
    color = rgb[v.astype(int), u.astype(int)]
    projected = c.project(
        np.c_[xy, np.full(len(size), c.z)][:, None] + size[:, None, None] * VERTS
    )
    # A cube has a shaded wall between its lid crease and table contact.
    t = np.linspace(0.2, 0.8, 7)[:, None]
    front = projected[:, 1, None] * t + projected[:, 5, None] * (1 - t)
    back = projected[:, 3, None] * t + projected[:, 7, None] * (1 - t)
    low = projected[:, 0, None] * t + projected[:, 4, None] * (1 - t)

    def band(p):
        x, y = np.rint(p).astype(int).T
        return (
            c.rgb[y.clip(0, c.rgb.shape[0] - 1), x.clip(0, c.rgb.shape[1] - 1)]
            .astype(float)
            .transpose(1, 0, 2)
        )

    lid = band(0.6 * front + 0.4 * back)
    wall = band(0.52 * front + 0.48 * low)
    outside = band(1.32 * low - 0.32 * front)
    light = (lid - wall).max(2)
    shade = np.clip(light / 65, -0.5, 1).mean(1)
    contact = np.minimum(1, abs(outside - wall).max(2) / 40).mean(1)
    variation = np.maximum(lid.std(1), wall.std(1)).max(1)
    quality = quality + shade + 0.6 * contact - np.minimum(1.5, variation / 30)
    # A bright cap on an elongated object can have four edges too.
    # Check whether the busy surface continues beyond the far edge.
    beyond = np.stack([band(back + k * (back - front)) for k in (0.3, 0.6, 0.9)])
    quality -= np.minimum(1.5, beyond.std(0).max(2).mean(1) / 30)
    quality[contact < 0.25] = 0
    quality -= 8 * np.maximum(0, abs(xy[:, 1] + 0.06) - 0.11)
    # Resolve the size only after testing for a wall at the seed.
    centers = (centers + refined) / 2
    width = 2 * radius / ppm
    xy, size = on_lid_plane(centers, width)
    return [
        Item(p, w, w, w, -np.pi / 2, col, q, np.int32(t[[1, 3, 7, 5], None]), 1)
        for p, w, col, q, t in zip(xy, size, color, quality, projected)
    ]


def _lid_group(c):
    """Prefer a triple of equally sized, differently textured small blocks."""
    lids = unique(_square_lids(c), 0.04, 15)
    if len(lids) < 3 or lids[1].quality < 4.6:
        return []

    def score(group):
        widths = np.array([a.w for a in group])
        colors = np.array([a.color for a in group])
        separation = np.linalg.norm(colors - np.roll(colors, 1, 0), axis=1)
        if separation.min() < 35:
            return -np.inf
        diversity = np.minimum(1, separation / 85).sum()
        return (
            sum(a.quality for a in group)
            + 0.85 * diversity
            - 11 * np.std(np.log(widths))
        )

    group = max(combinations(lids, 3), key=score)
    if (
        not np.isfinite(score(group))
        or min(a.quality for a in group) < 3.45
        or np.ptp([a.w for a in group]) > 0.007
    ):
        return []
    # All three widths passed the agreement check. Averaging reduces
    # pixel quantization in the support height, used twice at the top.
    w = np.mean([a.w for a in group])
    # For widely spaced blocks, oppose lateral slip during the long
    # trip toward the center with the closing axis of the fingers.
    center = np.median([a.xy for a in group], axis=0)
    result = []
    for a in group:
        dx, dy = abs(a.xy - center)
        jaw = 0.0 if dx > max(0.16, dy) else a.jaw
        result.append(
            replace(a, h=w, xy=c.xy(c.project([*a.xy, c.z + a.h]), w), jaw=jaw)
        )
    return result


def blocks(c, items, language=False, align=False, return_pool=False):
    """Prefer a coherent triple. Preserve smaller-scale and ordered tasks."""
    if language or align:
        return legacy_blocks(c, items, language, align, return_pool)
    if not return_pool and items:
        aligned = _lid_group(c)
        if aligned and (
            aligned[0].h < 0.036
            or np.ptp([a.w for a in aligned]) < 0.003
            or min(a.quality for a in aligned) > 4.8
        ):
            return aligned
    pool = _cube_pool(c, items)
    families = ((0.030, 0.058), (0.018, 0.036))
    complete = any(sum(lo <= a.w <= hi for a in pool) >= 3 for lo, hi in families)
    if not complete or (len(pool) == 3 and min(a.quality for a in pool) < 0.9):
        # Preserve the ordinary clutter ranking. Run the same 3-D edge,
        # crease and scale checks on supplemental local Lab silhouettes.
        extra = list(cube_outlines(c))
        if extra:
            pool = unique(pool + _cube_pool(c, extra), 0.047, 24, 0.85)
    if return_pool:
        return pool
    if len(pool) < 3:
        pool = unique(pool + _contrast_cubes(c), 0.047, 24, 0.85)
    # Keep the smaller cube family separate so a label on a distractor
    # cannot fill a vacancy in a full-size group.
    groups = []
    for lo, hi in families:
        options = [a for a in pool if lo <= a.w <= hi]
        group = select_consistent_group(options, size_weight=7.5)
        if group:
            groups.append(group)
    if not groups:
        return []

    def score(group):
        sizes = np.log([a.w for a in group])
        return len(group), sum(a.quality for a in group) - 7.5 * np.std(sizes)

    best = max(groups, key=score)
    height = np.median([a.w for a in best])
    return [replace(a, h=height) for a in best]


def top_center(c, center, z, target, rim):
    """Match a perimeter in a small orthographic crop. None means insufficient support."""
    if rim:
        # The motion support plane includes a release adjustment. Project
        # the visible lip at its physical height, also after a nested drop.
        z = max(z, target.h)
    xy = perimeter_center(c, center, z, target.w, target.jaw, rim)
    # Only the lift observation can reveal that the second bowl slid.
    # Lower the pending nest once, respecting _route's minimum rise.
    nest = getattr(target, "nest_job", None)
    if nest and xy is not None and np.linalg.norm(xy - center) > 0.12 * target.w:
        nest.z = max(0.012 + 0.69 * nest.obj.h, z - 0.005 - 0.31 * nest.obj.h)
    return xy


def perimeter_center(c, center, z, w, jaw, rim):
    """Fit a visible horizontal outline on a known support plane."""
    radius = 0.042 if rim else 0.016
    ppm = 650 if rim else 1000
    n = int(np.ceil((radius + 0.8 * w + 0.008) * ppm))
    corners = np.float32([[0, 0], [2 * n, 0], [2 * n, 2 * n], [0, 2 * n]])
    uv = c.project(
        np.c_[center + (corners - n) * [1 / ppm, -1 / ppm], np.full(4, c.z + z)]
    )
    H = cv2.getPerspectiveTransform(uv.astype("f"), corners)
    rgb = cv2.warpPerspective(c.rgb, H, (2 * n + 1,) * 2)
    valid = cv2.warpPerspective(255 - c.robot_mask_head(), H, (2 * n + 1,) * 2)
    edges = next(edge_maps(rgb))
    edges[valid < 250] = 0
    if not edges.any():
        return None
    dist = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    t = np.arange(64) * np.pi / 32
    outline = np.stack((np.cos(t), np.sin(t)), 1)
    if not rim:
        outline /= np.max(abs(outline), axis=1, keepdims=True)
    templates = []
    for yaw in [0] if rim else jaw + np.array([-0.20, 0, 0.20]):
        u, v = np.cos(yaw), np.sin(yaw)
        for scale in (0.96, 1, 1.04):
            templates.append((outline @ [[u, -v], [-v, -u]]) * (w * ppm * 0.5 * scale))
    shapes = np.array(templates)
    best = np.zeros(2)
    for extent, step in ((int(ppm * radius), 3), (3, 1)):
        ticks = np.arange(-extent // step, extent // step + 1) * step
        offsets = best + np.stack(np.meshgrid(ticks, ticks), -1).reshape(-1, 2)
        px = (
            np.rint(shapes[:, None] + offsets[None, :, None] + n)
            .astype(int)
            .clip(0, 2 * n)
        )
        xx, yy = px[..., 0], px[..., 1]
        d = dist[yy, xx]
        good = valid[yy, xx] > 250
        costs = np.where(good, np.minimum(d, 4), 3).mean(2) + 0.023 * np.linalg.norm(
            offsets, axis=1
        )
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        best = offsets[j]
    hits = ((d[i, j] < 2.1) & good[i, j]).reshape(4, 16).mean(1)
    if hits.mean() < 0.60 or np.count_nonzero(hits > 0.43) < 3 or costs[i, j] > 2.25:
        return None
    result = center + best * [1 / ppm, -1 / ppm]
    if rim and z > 1.12 * 0.42 * w:
        # The lower lip can remain the dominant edge. Reproject it
        # before mistaking its parallax for movement of the stack.
        lower = c.project([*center, c.z + 0.42 * w])
        apparent = c.xy(lower, z)
        if np.linalg.norm(result - apparent) < np.linalg.norm(result - center) * 0.6:
            return None
    # Only a second lip supported in every quadrant can override the drift limit.
    limit = 0.30 if z >= 1.2 * 0.42 * w and hits.min() >= 0.68 else 0.12
    if rim and np.linalg.norm(result - center) > limit * w:
        return None
    return result


def rim_job(a, dst, height, target):
    from .skills import Job

    # _grasp uses 0.44 * w as the signed radial offset on both ends.
    # Keep the measured diameter on the target and in the pickup's l.
    # On wide bowls the wall slopes inward by several millimetres
    # between the lip and the pinch. Aim closer to the inner surface.
    wide = a.w > 0.14
    span = RimSpan(a.w, observed=wide, inset=0.0075 if wide else 0.0035)
    grasp = replace(a, w=span, l=a.w)
    # A high wrist at full extension rolls the bowl on its rim. Wide
    # bowls have ample clearance at a lower, more upright carry height.
    clearance = 0.235 if a.w >= 0.11 else 0.285
    # _route subtracts .69*h and adds 5 mm, with a minimum 17 mm lift.
    # Leave the carried lip 10 mm above the last rim where feasible.
    plane = max(0, height + 0.005 - 0.31 * a.h) if height else 0.0
    if height and wide:
        # The tip closes at .57*h. Limit its overlap with the receiver
        # to 12 mm so that opening the outside finger doesn't lever the
        # supporting wall. The carried lip still enters the receiver.
        plane = max(plane, height + 0.12 * a.h - 0.017)
    target = replace(target, h=height) if target is not None else None
    job = Job(grasp, dst, plane, "rim", target=target, clearance=clearance)
    if target is not None and height > 1.2 * a.h:
        target.nest_job = job
    return job


def _carton_path(c, job, side, initial):
    """Check the same jaw branch as transfer, including the interpolated arc."""
    from .arm import TIP, chain
    from .motion import _grasp, _route, down, interpolate, move

    a = job.obj
    _, jaw, grip, _ = _grasp(job, side, c, False)
    directed = job.mode == "pack"
    period = 2 * np.pi if directed else np.pi
    for flip in (0, np.pi) if directed else (0,):
        angle = jaw + flip
        q = initial
        for h in (max(0.101, a.h + 0.062), grip + 0.03, grip):
            q = down(c, side, a.xy, h, angle, q, period)
            if q is None:
                break
        if q is None:
            continue
        path = _route(c, side, a.xy, job.dst, angle, grip, job, q)
        if path is None:
            continue
        base = c.robot[side]
        pick, drop = [chain(t, base)[-1][1] for t in (q, path[3])]
        if not directed and pick[:, 1] @ drop[:, 1] < 0.999:
            # The undirected table stage must preserve the object's front.
            return None
        key = side + "_arm_joint_state"
        hold = {key: path[0], side + "_ee_joint_state": np.zeros(1)}
        speed = 0.072 if directed else 0.09
        for _ in interpolate(hold, move("carry", side, path[1], 0, speed)):
            p, r = chain(hold[key], base)[-1]
            if p[2] + TIP * r[2, 0] < c.z + 0.27:
                return None
        return pick, drop, path[-1]
    return None


def carton_routes(c, jobs):
    """Stage bulky or thin objects when a direct reach would tip the payload."""
    from .skills import arms

    if not jobs:
        return []
    initial = {
        side: np.asarray(
            getattr(c, "state", {}).get(side + "_arm_joint_state", np.zeros(6))
        ).reshape(6)
        for side in c.robot
    }
    last, prev = None, None

    def route(job, side):
        return _carton_path(c, job, side, prev if side == last else initial[side])

    def handoff(j, first, second):
        a = j.obj
        # Reserve space for the complete footprint, including missed picks.
        points = [
            np.array([x, y])
            for x in (0, -0.055, 0.055)
            for y in (-0.205, -0.25, -0.285)
        ]

        def gap(p):
            return min(
                np.linalg.norm(p - other.obj.xy) - (a.l + other.obj.l) / 2
                for other in jobs
            )

        for p in sorted(points, key=gap, reverse=True):
            if gap(p) < 0.012 or np.linalg.norm(p - j.dst) < 0.22:
                continue
            stage = replace(j, dst=p, mode="relay", z=0, turn=0, side=first)
            finish = replace(j, obj=replace(a, xy=p), side=second)
            if route(stage, first) is None:
                continue
            path = _carton_path(c, finish, second, initial[second])
            if path is not None:
                return stage, finish, path[-1]

    result = []
    for j in jobs:
        a = j.obj
        first = arms(c, a.xy, a.xy)[0]
        second = arms(c, j.dst, j.dst)[0]
        best = None
        for side in arms(c, a.xy, j.dst):
            path = route(j, side)
            if path is None:
                continue
            pick, drop, end = path
            # At full extension one finger touches down before its mate.
            # For long payloads a tilted release also lowers one end below
            # the flap before the gripper reaches the floor lane.
            # A wheeled body can roll away as the lower finger makes
            # contact. Stage it if a cross-table pick tilts past 17 deg.
            tilt_limit = 0.24 if a.h < 0.026 else 0.42
            if j.pack_role == "car":
                tilt_limit = 0.30
            risk = max(
                np.linalg.norm(pick[:2, 0]) / tilt_limit,
                np.linalg.norm(drop[:2, 0]) * a.l / 0.076,
            )
            if best is None or risk < best[0]:
                best = risk, side, end
        if first != second and (best is None or best[0] > 1):
            relay = handoff(j, first, second)
            if relay:
                stage, finish, prev = relay
                result.extend([stage, finish])
                last = second
                continue
        if best is None:
            # The shared primitive can still split a long directed turn
            # across the two arms if a zero-turn stage is infeasible.
            result.append(j)
            last = None
        else:
            _, last, prev = best
            result.append(replace(j, side=last))
    return result


def _glaze_contrast(rgb, valid, color, r):
    """Score a full disk against a thin band just outside its lip."""
    rgb = rgb.astype("f")
    gain = np.clip((rgb @ color) / max(1, color @ color), 0.25, 1.4)
    delta = np.linalg.norm(rgb - gain[..., None] * color, axis=2) + abs(gain - 1) * 65
    affinity = np.clip((105 - delta) / 50, 0, 1).astype("f") * (valid > 250)
    kernel = np.zeros((2 * r + 13,) * 2, "f")
    center = (r + 6, r + 6)
    cv2.circle(kernel, center, r - 2, 1, -1)
    inside = cv2.filter2D(affinity, -1, kernel / kernel.sum())
    cv2.circle(kernel, center, r + 5, 1, -1)
    cv2.circle(kernel, center, r + 1, 0, -1)
    outside = cv2.filter2D(affinity, -1, kernel / kernel.sum())
    return np.where(inside > 0.60, inside - outside, 0)


def _recover_rim(c, dst, top, height, short=False):
    """Look for a touching or displaced bowl beyond the usual table crop."""
    size = top.w
    r = 27 if short else 24
    scale = np.array([1, -1]) * size / (2 * r)
    n = 6 * r + 16
    # With an incomplete first plan the third bowl need not be near
    # the pile. Rectify the full pickup area for that case only.
    if short:
        w, h = np.ceil(np.array([1.20, 0.75]) / scale[0]).astype(int)
        origin = np.array([-w / 2, -round(0.28 / scale[0])]) * scale
    else:
        w = h = 2 * n
        origin = dst - n * scale
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    points = origin + corners * scale
    uv = c.project(np.c_[points, np.full(4, c.z + top.h)])
    H = cv2.getPerspectiveTransform(uv.astype("f"), corners)
    shape = (w + 1, h + 1)
    rgb = cv2.warpPerspective(c.rgb, H, shape)
    valid = cv2.warpPerspective(255 - c.robot_mask_head(), H, shape)
    if short:
        score = _glaze_contrast(rgb, valid, top.color, r)
        score[:r] = score[-r:] = 0
        score[:, :r] = score[:, -r:] = 0
        threshold = 0.47
    else:
        delta = np.linalg.norm(rgb.astype("f") - top.color, axis=2)
        inside = (delta < 90) & (valid > 250)
        score = cv2.distanceTransform(inside.astype("uint8"), cv2.DIST_L2, 5)
        threshold = 0.62 * r
    y, x = np.nonzero(
        (score > threshold) & (score == cv2.dilate(score, np.ones((15, 15), np.uint8)))
    )
    if not len(x):
        return None
    centers = origin + np.stack([x, y], 1) * scale
    matches = []
    for j in np.argsort(-score[y, x])[:8]:
        p = centers[j]
        if short and (abs(p[0]) > 0.49 or not -0.29 < p[1] < 0.17):
            continue
        if not 0.74 * size < np.linalg.norm(p - dst) < (0.70 if short else 2.6 * size):
            continue
        xy = perimeter_center(c, p, top.h, size, 0, True)
        if xy is not None and all(np.linalg.norm(xy - q) > 0.4 * size for q in matches):
            matches.append(xy)
    if len(matches) != 1:
        return None
    receiver = perimeter_center(c, dst, height, size, 0, True)
    if receiver is None or np.linalg.norm(receiver - matches[0]) < 0.7 * size:
        return None
    retry = rim_job(replace(top, xy=matches[0]), receiver, height, top)
    # Change the contact radius after a failed inner-wall pinch.
    if np.linalg.norm(matches[0] - receiver) < 0.9 * size:
        retry.obj.w = RimSpan(size)
    return retry


def _separate_rims(c, pool, dst, top, height, xy):
    """Resolve a displaced loose bowl and the nested pair after withdrawal."""
    size = top.w

    def similar(a):
        if np.linalg.norm(a.color - top.color) < 64:
            return True
        # A reflection fills the center of a glazed bowl after nesting.
        # Accept a brightness change only for a strongly supported lip
        # with matching chromaticity and diameter.
        gain = (a.color @ top.color) / max(1, top.color @ top.color)
        return (
            a.quality > 1.05
            and abs(a.w - size) < 0.08 * size
            and 0.3 < gain < 3.4
            and np.linalg.norm(a.color - gain * top.color) < 25
        )

    matches = [
        a
        for a in pool
        if a.quality > 0.82 and abs(a.w - size) < 0.17 * size and similar(a)
    ]

    def on_plane(a, z):
        return c.xy(c.project([*a.xy, c.z + a.h]), z)

    if xy is not None:
        # A verified raised rim can have a poor single-bowl fit, e.g.
        # when both nested lips are visible on a patterned surface.
        spares = [a for a in matches if np.linalg.norm(a.xy - xy) > 0.9 * size]
        if len(spares) != 1:
            return None
        spare = spares[0]
        if len(matches) != 2 and (
            abs(spare.w - size) > 0.06 * size or spare.quality < 1.05
        ):
            return None
    else:
        if len(matches) != 2:
            return None
        # A glancing landing can push the pair farther than the loose
        # bowl. At single-bowl height the elevated rim appears larger.
        spare, receiver = sorted(matches, key=lambda a: a.w)
        displaced = (
            abs(spare.w - size) < 0.04 * size
            and 1.04 * size < receiver.w < 1.13 * size
            and receiver.w - spare.w > 0.04 * size
            and min(a.quality for a in matches) > 1.0
        )
        if displaced:
            src = on_plane(spare, top.h)
            if perimeter_center(c, src, top.h, size, 0, True) is None:
                return None
        else:
            receiver, spare = sorted(matches, key=lambda a: np.linalg.norm(a.xy - dst))
        seed = on_plane(receiver, height)
        if not displaced and np.linalg.norm(seed - dst) > 0.46 * size:
            return None
        xy = perimeter_center(c, seed, height, size, 0, True)
        precise = receiver.fit < 0.06 and receiver.quality > 1.05
        if xy is None and not displaced and precise:
            xy = seed
    if xy is None or np.linalg.norm(xy - spare.xy) < 0.9 * size:
        return None
    # A loose lip can be clipped by the stack. Use the shared diameter
    # for parallax and let the wrist check it at the new pickup.
    src = on_plane(spare, top.h)
    loose = replace(spare, xy=src, w=size, l=size, h=top.h)
    return rim_job(loose, xy.copy(), height, top)


def repair(c, jobs, placed):
    """Recover a loose object after a drop or a confirmed missed lift."""
    from .skills import Job

    if not placed or not jobs:
        return None
    rim = jobs[0].mode == "rim"
    originals = [replace(j.obj, w=j.obj.l) if rim else j.obj for j in jobs]
    base = jobs[0].target
    if base is not None:
        originals.append(base)
    short = len(jobs) == 1 and base is not None
    staged_pair = not rim and base is None and len(jobs) == len(placed) == 2
    if len(originals) != 3 and not (short or staged_pair):
        return None
    dst = jobs[-1].dst
    size = np.median([a.w for a in originals])
    h = np.median([a.h for a in originals])
    height = h * (1.3 if rim else 2)
    if not rim and (
        np.ptp([a.w for a in originals]) > 0.010 or (base is None and len(placed) < 2)
    ):
        return None
    top = placed[0].obj if base is not None else placed[-1].obj
    if rim:
        top = replace(top, w=top.l)
    xy = top_center(c, dst, height, top, rim)
    if staged_pair:
        # Two picks to a free spot can leave an initially masked cube.
        # Require the raised support and a single distinct table lid.
        if xy is None or np.linalg.norm(xy - dst) > 0.4 * size:
            return None
        apparent = c.xy(c.project([*xy, c.z + height]), h)
        spare = unique(
            [
                a
                for a in _square_lids(c)
                if a.quality > 4.0
                and abs(a.w - h) < 0.005
                and min(np.linalg.norm(a.xy - p) for p in (xy, apparent)) > 1.3 * size
            ],
            0.04,
        )
        if len(spare) != 1:
            return None
        return Job(replace(spare[0], h=h), xy.copy(), height, "stack", target=top)
    items = proposals(c) if rim or xy is not None else []
    if xy is None and rim and size > 0.13 and len(placed) < len(jobs):
        # A missed pinch and three separate lips leave time for one fresh pick.
        fresh = bowls(c, items)
        if len(fresh) == 3 and abs(fresh[0].w - size) < 0.01:
            receiver, _, spare = sorted(fresh, key=lambda a: np.linalg.norm(a.xy - dst))
            if np.linalg.norm(receiver.xy - dst) > 0.04:
                return None
            retry = rim_job(spare, receiver.xy.copy(), receiver.h, receiver)
            retry.obj.w = RimSpan(spare.w, observed=True)
            return retry
    if rim:
        pool = bowls(c, items, return_pool=True)
        if len(placed) + int(base is not None) >= 2:
            extra = _separate_rims(c, pool, dst, top, height, xy)
            if extra is None:
                extra = _recover_rim(c, dst, top, height, short)
            if extra is not None or short:
                return extra
        if xy is None:
            return None
    elif xy is None:
        return None
    elif short or np.linalg.norm(xy - dst) > min(0.012, 0.4 * size):
        pool, missing = [], []
    else:
        missing = [j.obj for j in jobs if j not in placed]
        if size < 0.035:
            # Legacy silhouette fits can be better on small pale blocks.
            # Keep an independent face fit for a dark block in its shadow.
            pool = legacy_blocks(c, items, return_pool=True)
            if missing:
                extra = [
                    a
                    for a in blocks(c, items, return_pool=True)
                    if any(np.linalg.norm(a.xy - b.xy) < 0.018 for b in missing)
                ]
                pool = pool + extra
        else:
            pool = blocks(c, items, return_pool=True)
    loose = []
    for a in pool:
        # A head fit is only evidence of support. It must never translate
        # the command or the exclusion radius for a cube stack.
        d = np.linalg.norm(a.xy - (xy if rim else dst))
        if not rim:
            # A failed pinch supplies a strong identity check. Relax the
            # contour residual only for a re-observation at that source.
            retry = any(
                np.linalg.norm(a.xy - b.xy) < 0.018
                and np.linalg.norm(a.color - b.color) < 68
                for b in missing
            )
            # A second-level top projects beyond the base when the same
            # pixels are fitted as a table cube. Exclude both projections.
            apparent = c.xy(c.project([*xy, c.z + height]), a.w / 2)
            if np.linalg.norm(a.xy - apparent) < size:
                continue
            if a.fit > (1.8 if retry else 1.45) or abs(a.w - size) > 0.006:
                continue
        if d < size * (0.82 if rim else 1.12) or not 0.78 * size < a.w < 1.23 * size:
            continue
        if a.quality < (0.55 if rim else 0.30):
            continue
        error = min(np.linalg.norm(a.color - b.color) for b in originals)
        near = min(np.linalg.norm(a.xy - b.xy) for b in originals)
        if error > 68 or (d > max(0.15, 1.85 * size) and near > 0.045):
            continue
        loose.append(a)
    if (
        not rim
        and not loose
        and len(pool) < 3
        and np.linalg.norm(xy - dst) < 1.1 * size
    ):
        # Reject even a complete tower's lid projected onto the table.
        pool = blocks(c, items) if short else _contrast_cubes(c)
        drift = np.linalg.norm(xy - dst)
        shifted = not short and 0.35 * size < drift < 0.6 * size
        if shifted:
            # A fallen lid can share a shadow with the shifted support.
            # Verify the final payload color below before picking it up.
            faces = [a for a in _square_lids(c) if a.quality > 3.8]
            pool = unique(pool + faces, 0.025)
        lids = [c.xy(c.project([*xy, c.z + level * h]), h / 2) for level in (2, 3)]
        for a in pool:
            d = np.linalg.norm(a.xy - xy)
            if abs(a.w - size) >= 0.005 or a.fit >= 1.45 or d <= 1.12 * size:
                continue
            if any(np.linalg.norm(a.xy - p) < size for p in lids):
                continue
            dark = abs(a.xy[0]) > 0.22 and max(a.color) < 80
            match = d < 0.15 and np.linalg.norm(a.color - jobs[-1].obj.color) < 55
            if (short and dark) or (not short and match):
                loose.append(a)
        # If the middle cube slid, aim inside the overlap with the base
        # so the upper pair's center of mass remains on the footprint.
        dst = (xy + dst) / 2 if shifted else xy
        height -= 0.002
    if not rim and missing:
        loose = unique(loose, 0.025)
    # A single spare is consistent with a two-object stack. Avoid disturbing
    # a complete stack on the strength of an arbitrary clutter detection.
    if len(loose) != 1:
        return None
    if rim:
        return rim_job(loose[0], xy, height, top)
    return Job(replace(loose[0], h=h), dst.copy(), height, "stack", target=top)
