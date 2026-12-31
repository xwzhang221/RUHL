"""RGB geometry for threading mug handles and sweeping into a level pan."""

from dataclasses import dataclass, replace
from math import atan2, pi

import cv2
import numpy as np

from .arm import TIP, WRIST_CAM_IN_EE, R_downward, chain, rot, solve_ik, unwrap
from .motion import clear_view, down, interpolate, move, reset
from .regions import channels, components
from .skills import arms, direction
from .vision import Item, background, proposals, unique


def angle(v):
    return atan2(v[1], v[0])


def unit(v):
    return v / max(1e-8, np.linalg.norm(v))


def _table_roi(c):
    roi = np.zeros(c.rgb.shape[:2], np.uint8)
    corners = [[x, y, c.z] for x in (-0.51, 0.51) for y in (-0.32, 0.30)]
    c.hull(roi, np.array(corners))
    ok = c.robot_mask_head() == 0
    return (roi > 0) & ok, ok


def table(c):
    """Estimate the dominant surface and its local illumination from visible table."""
    visible, ok = _table_roi(c)
    sample = c.rgb[::4, ::4][visible[::4, ::4]]
    if not len(sample):
        return visible, visible
    bins = (sample.astype(int) // 32) @ [64, 8, 1]
    mode = np.median(sample[bins == np.bincount(bins).argmax()], axis=0)
    dev, cutoff = background(c.rgb, visible)
    delta = c.rgb.astype("f") - mode.astype("f")
    contrast = np.max(abs(delta), axis=2)
    # Light ceramic on a pale table and wood on tan can have little Lab
    # contrast. Only use the low-noise test when the surface supports it.
    chroma = np.ptp(delta, axis=2)
    noise = np.percentile(np.ptp(sample - mode, axis=1), 75)
    low_noise = (chroma > max(14, 2.2 * noise)) & (dev > cutoff * 0.57)
    return visible, ok & (((dev > cutoff) & (contrast > 15)) | low_noise)


def _fork_scores(c, dist, center, drift, heights, angles, spans, slopes):
    """Fit two opposite rising rods jointly, including the transition off each cap."""
    z, yaw, radius, slope = (
        a.ravel() for a in np.meshgrid(heights, angles, spans, slopes)
    )
    axis = np.c_[np.cos(yaw), np.sin(yaw)]
    # Sample from the outer half of each shaft, through the cap to background.
    along = radius[:, None] * np.linspace(0.40, 0.98, 9)
    along = np.column_stack((along, radius + 0.009, radius + 0.016))
    level = c.z + z[:, None] + (along - radius[:, None]) * slope[:, None]
    # Measure lateral distances from the visible pole. Small calibration
    # errors in a head image grow with height above the table.
    pole = c.project(np.dstack((np.broadcast_to(center, (*level.shape, 2)), level)))
    correction = drift(pole[..., 1]) - pole[..., 0]
    scores = []
    for sign in (-1, 1):
        points = center + sign * axis[:, None] * along[..., None]
        uv = c.project(np.dstack((points, level))).astype("f")
        uv[..., 0] += correction
        u, v = uv.transpose(2, 0, 1)
        support = cv2.remap(dist, u, v, cv2.INTER_LINEAR)
        inside = np.minimum(support[:, :-2], 3).mean(1)
        beyond = np.minimum(support[:, -2:], 2).mean(1)
        scores.append(inside - 0.27 * beyond)
    score = np.mean(scores, axis=0) + 0.2 * np.minimum(*scores)
    return score, z, yaw, radius, slope


def _fork(c, dist, center, drift, heights, angles, spans, slopes, paired=False):
    score, z, yaw, radius, slope = _fork_scores(
        c, dist, center, drift, heights, angles, spans, slopes
    )
    if paired:
        # The lower and upper forks share a bearing. A nearby object
        # can match a single pair of sticks against a patterned table.
        upper = [
            _fork_scores(
                c,
                dist,
                center,
                drift,
                np.asarray(heights) * ratio,
                angles,
                spans,
                slopes,
            )[0]
            for ratio in (1.88, 1.92, 1.96)
        ]
        score = 0.5 * (score + np.max(upper, axis=0))
    k = score.argmax()
    return score[k], z[k], yaw[k], radius[k], slope[k]


def rack(c):
    fit = _rack_fit(c)
    if fit:
        return fit[:2]


def _rack_fit(c):
    h, s, v, ok = channels(c)
    visible, fg = table(c)
    wood = (h >= 9) & (h <= 37) & (s > 25) & (s < 171) & (v > 163) & ok
    # The upper arms may be against the back wall, outside the table model.
    # Above the projected tabletop a large continuous patch matching the
    # wood hue is generally background. Retain only contrasting rods there.
    if (~visible).any() and wood[~visible].mean() > 0.23:
        wood &= fg
    else:
        wood &= fg | ~visible
    wood = cv2.morphologyEx(np.uint8(wood), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dist = cv2.distanceTransform(wood, cv2.DIST_L2, 5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(wood)
    best = None
    for i in range(1, n):
        x, y, w, length, area = stats[i]
        if length < 65 or area < 650:
            continue
        _, r, _, uv = cv2.minMaxLoc(dist, mask=np.uint8((labels == i) & visible))
        if r < 10 or uv[1] - y < 2.2 * r:
            continue
        center = c.xy(uv, 0.015)
        if abs(center[0]) > 0.27 or abs(center[1]) > 0.25:
            continue
        # Require a thin, continuous stem rising from a much wider foot.
        ys = np.arange(y, uv[1] - int(r))
        widths = (labels[ys, x : x + w] == i).sum(1)
        score = r * np.count_nonzero((widths > 3) & (widths < 1.22 * r))
        if score and (best is None or score > best[0]):
            best = score, i, np.array(uv), r
    if best is None:
        return
    _, i, base, r = best
    # The distance maximum on the elliptical foot can drift sideways by
    # several pixels. Bisect horizontal chords before projecting to the table.
    yy, xx = np.nonzero(labels == i)
    chords = []
    for row in range(base[1] - int(r * 0.42), base[1] + int(r * 0.42)):
        xs = xx[(yy == row) & (abs(xx - base[0]) < 1.9 * r)]
        if len(xs) > 1.6 * r:
            chords.append((xs.min() + xs.max()) / 2)
    center = c.xy([np.median(chords) if chords else base[0], base[1]], 0.015)
    ridge = (dist[yy, xx] >= 0.24 * r) & (yy < base[1] - 1.4 * r)
    x0 = c.project([*center, c.z + 0.015])[0]
    tilt = np.median((xx[ridge] - x0) / (yy[ridge] - base[1])) if ridge.any() else 0

    def drift(v):
        return x0 + tilt * (v - base[1])

    # Extrema fail when a perpendicular branch crosses the lower pair,
    # or a cap is clipped. Fit the projected V, then reuse its yaw upstairs.
    _, z, yaw, span, _ = _fork(
        c,
        dist,
        center,
        drift,
        np.arange(0.138, 0.211, 0.004),
        np.arange(-0.84, 0.85, 0.04),
        np.arange(0.068, 0.114, 0.008),
        [0.39],
    )
    score, z, yaw, span, slope = _fork(
        c,
        dist,
        center,
        drift,
        z + np.arange(-7, 8) * 0.001,
        yaw + np.arange(-4, 5) * 0.02,
        span + np.arange(-4, 5) * 0.002,
        np.arange(0.24, 0.57, 0.04),
    )
    if score < 0.85:
        return
    upper_score, top, *_ = _fork(
        c,
        dist,
        center,
        drift,
        # Taller apparent racks can put the upper tier beyond a fixed
        # height gap. Still require image support on the projected rods.
        np.arange(z + 0.14, max(z + 0.191, 2.18 * z), 0.001),
        [yaw],
        [span],
        [slope],
    )
    branches = []
    lower = c.xy(np.c_[xx, yy], z)
    for h, a in ((z, yaw), (top, yaw), ((z + top) / 2, yaw + pi / 2)):
        if h != z and upper_score < 0.60:
            continue
        for sign in (-1, 1):
            axis = sign * direction(a)
            tip = center + span * axis
            if h == z:
                # R17 localized each lower cap separately. The symmetric
                # fit can shift BOTH caps sideways with respect to the
                # actual pixels (especially on an off-center rack).
                near = lower[np.linalg.norm(lower - tip, axis=1) < 0.024]
                if len(near) >= 12:
                    along = near @ axis
                    cap = np.median(near[along > along.max() - 0.009], axis=0)
                    if np.linalg.norm(cap - tip) < 0.019:
                        tip = cap
                        axis = unit(tip - center)
            if a != yaw:
                line = np.linspace(
                    [*center, c.z + h - slope * span], [*tip, c.z + h], 24
                )
                uv = c.project(line)
                pole = c.project(np.c_[np.tile(center, (len(line), 1)), line[:, 2]])
                uv[:, 0] += drift(pole[:, 1]) - pole[:, 0]
                uv = np.rint(uv).astype(int)
                valid = (uv >= 0).all(1) & (uv < wood.shape[::-1]).all(1)
                x, y = uv[valid].T
                if len(x) < 18 or wood[y, x].mean() < 0.62:
                    continue
            branches.append((tip, axis, h))
    return center, branches, slope


ANGLES = np.arange(64) * pi / 32
RADII = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def _rim(view, xy, height, radius, edges, spread=0.021):
    """Maximize circular edge support in a horizontal plane, ignoring the loop."""
    delta = np.linspace(-spread, spread, 11)
    dx, dy, dr = np.meshgrid(delta, delta, np.arange(-0.012, 0.013, 0.003))
    centers = np.column_stack((dx.ravel(), dy.ravel())) + xy
    sizes = radius + dr.ravel()
    pts = centers[:, None, :] + sizes[:, None, None] * RADII
    uv = np.rint(
        view.project(np.dstack((pts, np.full(pts.shape[:2], view.z + height))))
    ).astype(int)
    u, v = uv.transpose(2, 0, 1)
    inside = (uv >= 0).all(2) & (uv < edges.shape[::-1]).all(2)
    hits = edges[v.clip(0, len(edges) - 1), u.clip(0, edges.shape[1] - 1)] * inside
    score = (
        hits.mean(1) - 0.10 * (np.hypot(dx, dy).ravel() / spread) - 6 * abs(dr.ravel())
    )
    k = score.argmax()
    return centers[k], sizes[k], score[k]


def _edges(rgb):
    gray = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0.7), cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 23, 54)
    return np.exp(-0.42 * cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3) ** 2)


def _handle(view, xy, h, r, mask, prior=None):
    # Back-project the cylindrical body's silhouette. Pixels inside this hull
    # are wall parallax, even when they extend far beyond the projected rim.
    face = xy + r * RADII
    hull = np.vstack([np.c_[face, np.full(len(face), view.z + z)] for z in (0, h)])
    outer = np.uint8(mask)
    cv2.fillConvexPoly(
        outer, cv2.convexHull(np.rint(view.project(hull)).astype(np.int32)), 0
    )
    lengths = r + np.linspace(0.006, 0.041, 13)
    pts = xy + RADII[:, None, :] * lengths[None, :, None]
    scores = []
    for level in (0.38, 0.62, 0.84):
        uv = np.rint(
            view.project(np.dstack((pts, np.full(pts.shape[:2], view.z + h * level))))
        ).astype(int)
        u, v = uv.transpose(2, 0, 1)
        valid = (uv >= 0).all(2) & (uv < outer.shape[::-1]).all(2)
        hits = outer[v.clip(0, len(outer) - 1), u.clip(0, outer.shape[1] - 1)] * valid
        scores.append(hits.mean(1))
    score = np.max(scores, 0)
    score = (score * 2 + np.roll(score, 1) + np.roll(score, -1)) / 4
    if prior is not None:
        if score.max() < 0.24:
            return prior
        score += 0.12 * (RADII @ direction(prior))
    return ANGLES[score.argmax()]


def mugs(c, center, exclusion=0.136):
    visible, fg = table(c)
    h, s, v, _ = channels(c)
    # Saturated dark glazes can differ from the table almost only in hue.
    glaze = (s > 125) & (h >= 14) & (h <= 39) & (v > 52)
    if (glaze & visible).sum() > 0.18 * visible.sum():
        glaze &= fg
    # At the near corners, a raised rim projects beyond the table mask.
    # Keep the visible ceramic there even when its lower half is obscured.
    elevated = np.zeros_like(visible, np.uint8)
    c.hull(
        elevated,
        np.array([[x, y, c.z + 0.10] for x in (-0.50, 0.50) for y in (-0.30, 0.23)]),
    )
    visible = visible | ((elevated != 0) & (c.robot_mask_head() == 0))
    # A shadow can merge the body with the tabletop in the generic
    # foreground. Split out coherent ceramic colors before fitting rims.
    pale = (s < 58) & (v > 148)
    pink = (h > 128) & (s > 27) & (v > 102)
    colors = [glaze]
    for shade in (pale, pink):
        if (shade & visible).sum() < 0.14 * visible.sum():
            colors.append(shade)
    mask = visible & (fg | np.logical_or.reduce(colors))
    edges = _edges(c.rgb)
    items = []
    candidates = (
        proposals(c)
        + list(components(c, mask, 0.047, 170, 4))
        + [a for shade in colors for a in components(c, visible & shade, 0.047, 135, 3)]
    )
    for a in candidates:
        if not (
            0.041 < a.w < 0.147
            and 0.057 < a.l < 0.190
            and a.solid > 0.45
            and a.l < 2 * a.w
        ):
            continue
        if np.linalg.norm(a.xy - center) < exclusion or abs(a.xy[1]) > 0.32:
            continue
        x, y, w, l = cv2.boundingRect(a.contour)
        local = mask[y : y + l, x : x + w]
        if glaze[y : y + l, x : x + w].mean() > 0.24:
            local = glaze[y : y + l, x : x + w]
        fill = local.mean()
        if fill < 0.26:
            continue
        d = cv2.distanceTransform(np.pad(np.uint8(local), 1), cv2.DIST_L2, 5)
        _, radius, _, uv = cv2.minMaxLoc(d)
        if radius < 6:
            continue
        start = np.array(uv) + [x - 1, y - 1]
        width = np.clip(a.w, 0.066, 0.099)
        height = 0.082 if width < 0.09 else 0.073
        estimate = c.xy(start, 0.060)
        point, r, score = _rim(c, estimate, height, width / 2, edges, 0.026)
        # Estimate the loop from ceramic matching the body. A neighboring
        # shadow or the rack foot can otherwise win over a thin handle.
        ceramic = mask
        for shade in colors:
            if shade[y : y + l, x : x + w].mean() > 0.32:
                ceramic = visible & shade
                break
        phi = _handle(c, point, height, r, ceramic)
        quality = (
            score
            + 0.47 * float(glaze[y : y + l, x : x + w].mean() > 0.24)
            + 0.42 * fill
            + 0.17 * a.solid
            - 0.17 * abs(a.l / a.w - 1.25)
        )
        items.append(replace(a, xy=point, h=height, w=2 * r, jaw=phi, quality=quality))
    # In clutter, rank distinct rim hypotheses by how much stronger the
    # rim edge is than the texture just inside and outside it.
    distinct = unique(items, 0.088)
    if len(distinct) > 5:

        def evidence(a):
            core = _rim_support(c, a, edges)
            return (
                core
                + 0.21 * a.quality
                - 2.5 * max(0, a.xy[1] - 0.04)
                - 7 * max(0, 0.057 - a.w)
            )

        distinct.sort(key=evidence, reverse=True)
    return distinct[:3]


def _rim_support(c, obj, edges):
    radius = obj.w / 2
    face = obj.xy + radius * RADII
    samples = np.stack([face + d * RADII for d in (-0.008, 0, 0.008)])
    uv = c.project(
        np.dstack((samples, np.full(samples.shape[:2], c.z + obj.h)))
    ).astype("f")
    inside, ring, outside = cv2.remap(edges, uv, None, cv2.INTER_LINEAR)
    return ring.mean() - 0.25 * (inside.mean() + outside.mean())


def _loop_angle(view, xy, h, r, mask, prior):
    """Score both attachments and the rounded outside of the handle."""
    angles = np.arange(128) * pi / 64
    rays = np.c_[np.cos(angles), np.sin(angles)]
    arc = np.linspace(-pi / 2, pi / 2, 19)
    outer = r + 0.004 + np.array([0.019, 0.026, 0.033])[:, None] * np.cos(arc)
    dz = h * (0.54 + 0.30 * np.sin(arc))

    def sample(radius):
        pts = xy + rays[:, None, None] * radius[..., None]
        uv = view.project(
            np.concatenate(
                (pts, np.broadcast_to(view.z + dz, pts.shape[:-1])[..., None]), axis=-1
            )
        )
        return cv2.remap(
            mask.astype("f"),
            uv.reshape(len(rays), -1, 2).astype("f"),
            None,
            cv2.INTER_LINEAR,
        ).reshape(pts.shape[:-1])

    support = sample(outer)
    contrast = support - 0.55 * sample(outer + 0.013)
    score = np.mean(contrast, 2).max(1)
    i = np.argmax(score + 0.14 * (rays @ direction(prior)))
    if score[i] < 0.45:
        return prior
    return angles[i]


def wrist_mug(c, side, mug):
    view = c.wrists[side]
    valid = c.wrist_finger_mask(side) == 0
    edges = _edges(view.rgb) * valid
    # Compare rim support at the same 3D center in both views. The wrist
    # alone cannot distinguish a smaller, closer rim from a larger one.
    head_edges = _edges(c.rgb)
    best = None
    for z in mug.h + np.arange(-0.018, 0.021, 0.006):
        seed = c.xy(c.project([*mug.xy, c.z + mug.h]), z)
        p, r, score = _rim(view, seed, z, mug.w / 2, edges)
        uv = np.rint(c.project(np.c_[p + r * RADII, np.full(64, c.z + z)])).astype(int)
        uv = uv[(uv >= 0).all(1) & (uv < head_edges.shape[::-1]).all(1)]
        if not len(uv) or score < 0.18:
            continue
        total = score + 0.6 * head_edges[uv[:, 1], uv[:, 0]].mean()
        if best is None or total > best[0]:
            best = total, p, r, z
    if best is None:
        return mug
    _, p, r, z = best
    if np.linalg.norm(p - mug.xy) > 0.033 or not 0.024 < r < 0.055:
        return mug
    dev, cutoff = background(view.rgb, valid)
    phi = _handle(view, p, z, r, (dev > cutoff) & valid, mug.jaw)
    phi = _loop_angle(view, p, z, r, (dev > cutoff) & valid, phi)
    return replace(mug, xy=p, w=2 * r, h=z, jaw=phi)


def _room(path, diameter, occupied):
    """Check entire insertion segments against previously suspended cups."""
    for center, width in occupied:
        segments = np.diff(path, axis=0)
        along = ((center - path[:-1]) * segments).sum(1)
        t = np.clip(along / np.maximum((segments**2).sum(1), 1e-9), 0, 1)
        nearest = path[:-1] + t[:, None] * segments
        if np.min(np.linalg.norm(nearest - center, axis=1)) < max(
            0.089, (diameter + width) / 2 + 0.010
        ):
            return False
    return True


def _rack_clear(path, mug, up, center, branches, branch, slope):
    # A tilted mug can intersect the post even if its loop clears the peg.
    # Sample the body axis and the other dowels in the same table frame.
    spine = path[:, None, :] + np.linspace(-0.42, 0.42, 5)[
        :, None
    ] * mug.h * np.asarray(up).reshape(-1, 1, 3)
    if np.min(np.linalg.norm(spine[..., :2] - center, axis=-1)) < mug.w / 2 + 0.010:
        return False
    for other in branches:
        if other is branch:
            continue
        tip, axis, z = other
        if np.min(abs(z - path[:, 2])) > mug.h + 0.080:
            continue
        d = np.linspace(0, np.linalg.norm(tip - center), 10)
        peg = np.r_[tip, z] - d[:, None] * np.r_[axis, slope]
        if np.min(np.linalg.norm(spine[:, :, None] - peg, axis=-1)) < mug.w / 2 + 0.005:
            return False
    return True


def hook_plan(
    agent,
    c,
    mug,
    branch,
    occupied=(),
    only=None,
    slope=0.39,
    retry=False,
    center=None,
    branches=(),
    visual=False,
):
    """Preflight with the loop as the tool center, including loaded wrist tilt."""
    tip, axis, z = branch
    radial = direction(mug.jaw)
    grip = max(0.028, mug.h - (0.034 if retry else 0.026))
    wall = (0.48 if retry else 0.45) * mug.w
    pick = mug.xy - wall * radial
    loop = np.r_[(wall + 0.50 * mug.w + 0.017) * radial, 0.54 * mug.h - grip]
    # Approach above and outside. Center the opening before crossing the cap,
    # slide along the measured incline, then let the inner edge take the load.
    # The body is beside the peg. Test its actual rotated clearance below
    # instead of subtracting the body radius from the available insertion.
    span = np.linalg.norm(tip - center) if center is not None else 0.092

    short = visual and span < 0.078
    preload = 0.013 if short else (0.007 if visual else 0.012)

    def insertion(seat):
        thread = min(0.035, seat + (0.0 if short else 0.003))
        return np.array(
            [
                [*(tip + d * axis), c.z + z + dz]
                for d, dz in (
                    (0.044, 0.032),
                    (0.023, 0.023 * slope if visual else 0.015),
                    (0.007, 0.007 * slope),
                    (-thread, -thread * slope),
                    (-seat, -seat * slope - preload),
                )
            ]
        )

    seat = np.clip(span - 0.057, 0.027, 0.035)
    paths = [insertion(seat)]
    if short:
        # Seat the first handle well inside the cap. The opposing mug
        # can stop earlier if the two bodies would otherwise touch.
        paths = [insertion(d) for d in (0.031, 0.024, 0.016)]
    elif 0.078 <= span < 0.085:
        paths.append(insertion(0.028))
    normal = np.array([-axis[1], axis[0]])
    for handle in sorted([normal, -normal], key=lambda u: -u[1]):
        target = angle(handle)
        for side in arms(c, pick, tip - 0.09 * handle):
            if only and side != only:
                continue
            for flip in (0, pi):
                jaw = mug.jaw + flip
                high = down(c, side, pick, 0.164, jaw, agent.joints(side), 2 * pi)
                if high is None:
                    continue
                low = down(c, side, pick, grip, jaw, high, 2 * pi)
                if low is None:
                    continue
                base = c.robot[side]
                R0 = chain(low, base)[-1][1]
                az = angle(tip - 0.09 * handle - base[0][:2])
                # Try the R17 radial wrist first at each tilt. Also solve
                # around the dowel for distant or pitched pickups.
                frame = rot(2, angle(axis))
                aligned = frame.T @ rot(2, target - mug.jaw) @ R0
                sign = np.sign(normal @ direction(az))
                poses = (
                    (R, centerline)
                    for tilt in np.arange(0.0, 1.36, 0.075)
                    for centerline in paths
                    for R in (
                        R_downward(target + flip, tilt, az),
                        frame @ rot(0, sign * tilt) @ aligned,
                    )
                )
                for R, centerline in poses:
                    rotate = R @ R0.T
                    offset = rotate @ loop
                    body = (
                        centerline[-1]
                        - rotate @ np.r_[(0.50 * mug.w + 0.017) * radial, 0.0]
                    )
                    dst = body - [0, 0, c.z]
                    body_path = centerline - centerline[-1] + dst
                    if not _room(body_path, mug.w, occupied):
                        continue
                    if center is not None and not _rack_clear(
                        body_path, mug, rotate[:, 2], center, branches, branch, slope
                    ):
                        continue
                    path = [high, low, high]
                    points = centerline - offset
                    # Pull the inside finger free along the approach axis
                    # before moving radially, so the rim is not dragged off.
                    clear = points[-1] - 0.062 * R[:, 0]
                    for xyz in [*points, clear, clear + np.r_[0.054 * axis, 0.02]]:
                        q = solve_ik(base, xyz, R, iterations=0)
                        if q is None or abs(q[5] - path[-1][5]) > pi:
                            break
                        path.append(q)
                    if len(path) == 10:
                        return side, path, dst


def _transfer(c, side, path, mug, tree, occupied):
    """Preflight the loaded joint arc. A direct swing can cross the post."""
    center, branches, slope = tree
    base = c.robot[side]
    hand, R0 = chain(path[1], base)[-1]
    pinch = hand + TIP * R0[:, 0]
    local = R0.T @ (np.r_[mug.xy, c.z + 0.54 * mug.h] - pinch)
    from_hand = local + [TIP, 0, 0]

    def clear(start, end):
        if abs(end[5] - start[5]) >= pi:
            return False
        samples = [chain(q, base)[-1] for q in np.linspace(start, end, 19)]
        body = np.array([p + R @ from_hand for p, R in samples])
        body[:, 2] -= c.z
        up = np.array([R @ R0[2] for _, R in samples])
        return _room(body, mug.w, occupied) and _rack_clear(
            body, mug, up, center, branches, None, slope
        )

    start, end = path[2:4]
    moves = []
    for height in (0.295, 0.258, 0.218):
        lift = down(c, side, pinch[:2], height, mug.jaw, start)
        if (
            lift is not None
            and max(abs(lift[5] - q[5]) for q in (start, end)) < pi / 2
            and clear(start, lift)
        ):
            moves.append(move("lift clear", side, lift, 0, 0.073))
            start = lift
            break
    if clear(start, end):
        return moves
    hand, R = chain(end, base)[-1]
    body = hand + R @ from_hand
    # Approach the selected side from the front, already oriented for
    # insertion. Keep the body outside the entire fork during the turn.
    outer = np.copysign(0.155, body[0] - center[0])
    for dx, dy in ((body[0] - center[0], -0.175), (outer, -0.175), (-outer, -0.25)):
        for height in (0.235, 0.175, 0.305):
            point = np.r_[center + [dx, dy], c.z + height] - R @ local
            via = solve_ik(base, point, R, iterations=0)
            if via is not None and clear(start, via) and clear(via, end):
                return [*moves, move("round rack", side, via, 0, 0.073)]


def _patch(c, xyz):
    u, v = np.rint(c.project(xyz + [0, 0, c.z])).astype(int)
    if not (0 <= u < c.rgb.shape[1] and 0 <= v < c.rgb.shape[0]):
        return np.empty((0, 0, 3), np.uint8)
    return c.rgb[max(0, v - 19) : v + 20, max(0, u - 19) : u + 20].copy()


def _suspended(before, first, last, mug):
    """Require new, stable ceramic above the predicted body center."""
    if not last.size or before.shape != last.shape or first.shape != last.shape:
        return False

    def support(image):
        changed = cv2.absdiff(before, image).max(2) > 26
        ceramic = np.linalg.norm(image.astype("f") - mug.color, axis=2) < 78
        return changed & ceramic

    # A hanging mug can swing and change highlights. Require overlapping
    # ceramic at the same height after withdrawal, even as shading changes.
    early, late = support(first), support(last)
    evidence = early & late
    if evidence.sum() < 0.60 * (early | late).sum():
        return False
    # A tabletop rim may overlap the lower edge of the patch. Require
    # support across its upper half too, after the wrist has withdrawn.
    return evidence.mean() > 0.15 and evidence[: len(last) // 2].mean() > 0.13


def _hover(c, side, mug, q):
    # Center the wrist optical axis, compensating its offset from the fingers.
    _, R = chain(q, c.robot[side])[-1]
    distance = (0.164 + 0.051 * R[2, 2] - mug.h) / max(0.35, -R[2, 0])
    delta = R[:, 2] * 0.051 + distance * R[:, 0]
    p = mug.xy - delta[:2]
    look = solve_ik(c.robot[side], [*p, c.z + 0.164], R, iterations=0)
    return q if look is None or abs(look[5] - q[5]) > 1.4 else look


def _fits(agent, steps, limit):
    # Count actual smoothstep commands plus slack at the RGB chunk barriers.
    state = agent.hold.copy()
    return (
        agent.frames + sum(1 for step in steps for _ in interpolate(state, step))
        <= limit
    )


def _post(c):
    """Locate the upright by two projected rails ending in a circular foot."""
    edge = cv2.morphologyEx(
        cv2.GaussianBlur(c.rgb, (3, 3), 0.8),
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8),
    ).max(2)
    edge = cv2.GaussianBlur(np.clip((edge.astype("f") - 8) / 38, 0, 1), (5, 5), 1.15)
    edge[c.robot_mask_head() != 0] = 0
    xy = np.stack(
        np.meshgrid(np.arange(-0.25, 0.251, 0.004), np.arange(-0.07, 0.085, 0.004)), 2
    ).reshape(-1, 2)
    heights = c.z + np.linspace(0.041, 0.278, 35)
    poles = np.dstack(
        (
            np.broadcast_to(xy[:, None], (len(xy), len(heights), 2)),
            np.broadcast_to(heights, (len(xy), len(heights))),
        )
    )

    def support(pts):
        return cv2.remap(edge, c.project(pts).astype("f"), None, cv2.INTER_LINEAR).mean(
            1
        )

    sides = [support(poles + [x, 0, 0]) for x in (-0.0105, 0.0105)]
    score = np.minimum(*sides) + 0.22 * sum(sides) - 0.45 * support(poles)
    ids = np.argsort(score)[-120:]
    bases = xy[ids]
    circles = []
    for radius in np.arange(0.048, 0.082, 0.003):
        ring = bases[:, None] + radius * RADII
        circles.append(support(np.dstack((ring, np.full(ring.shape[:2], c.z + 0.006)))))
    foot = np.max(circles, 0)
    best = np.argmax(score[ids] + foot)
    if score[ids[best]] < 0.22 or foot[best] < 0.23:
        return
    center = bases[best]
    u, v = np.rint(c.project(poles[ids[best]])).astype(int).T
    ok = (v >= 0) & (v < len(edge)) & (u >= 0) & (u < edge.shape[1])
    if ok.sum() < 12:
        return
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    ref = np.median(lab[v[ok], u[ok]], axis=0)
    delta = np.linalg.norm((lab - ref) * [0.50, 1, 1], axis=2)
    mask = np.uint8((delta < 49) & (c.robot_mask_head() == 0))
    return center, mask


def _post_tree(c):
    fit = _post(c)
    if fit is None:
        return
    center, mask = fit
    rgb = cv2.GaussianBlur(c.rgb, (3, 3), 0.7).astype("f")
    response = []
    for dy in (5, 8):
        sides = [
            np.linalg.norm(rgb - np.roll(rgb, delta, axis=0), axis=-1)
            for delta in (dy, -dy)
        ]
        response.append(np.minimum(*sides))
    dist = cv2.GaussianBlur(
        np.clip(np.maximum(*response) / 10, 0, 3) * mask, (3, 3), 0.7
    )
    p, q = c.project(np.array([[*center, c.z], [*center, c.z + 0.3]]))

    def drift(v):
        return p[0] + (q[0] - p[0]) * (v - p[1]) / (q[1] - p[1])

    score, z, yaw, span, slope = _fork(
        c,
        dist,
        center,
        drift,
        np.arange(0.140, 0.206, 0.004),
        np.arange(-0.78, 0.79, 0.04),
        np.arange(0.066, 0.106, 0.004),
        [0.42],
        True,
    )
    if score < 1:
        return
    score, z, yaw, span, slope = _fork(
        c,
        dist,
        center,
        drift,
        z + np.arange(-5, 6) * 0.001,
        yaw + np.arange(-4, 5) * 0.01,
        span + np.arange(-4, 5) * 0.001,
        np.arange(0.34, 0.51, 0.04),
    )
    _, top, *_ = _fork(
        c,
        dist,
        center,
        drift,
        np.arange(z + 0.13, z + 0.202, 0.001),
        [yaw],
        [span],
        [slope],
    )
    branches = []
    for h, a in ((z, yaw), (top, yaw), ((z + top) / 2, yaw + pi / 2)):
        for sign in (-1, 1):
            axis = sign * direction(a)
            branches.append((center + span * axis, axis, h))
    return center, branches, slope


def _rim_candidates(c, center):
    # Rectify a plane near the rim so that circular openings cast circular
    # votes even at the far sides of the head image.
    ppm = 500
    h = 0.073
    y, x = np.mgrid[0:205, 0:500]
    plane = np.dstack(
        ((x - 250) / ppm, (32 - y) / ppm, np.full_like(x, c.z + h, dtype=float))
    )
    uv = c.project(plane).astype("f")
    rgb = cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR)
    mask = cv2.remap(c.robot_mask_head(), uv, None, cv2.INTER_NEAREST)
    edges = cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.55), 30, 73)
    edges[mask != 0] = 0
    smooth = cv2.GaussianBlur(edges.astype("f") / 255, (5, 5), 0.92)
    results = []
    for r in range(13, 27):
        kernel = np.zeros((2 * r + 3,) * 2, np.uint8)
        cv2.circle(kernel, (r + 1, r + 1), r, 255, 1, cv2.LINE_AA)
        scores = cv2.filter2D(
            smooth,
            -1,
            kernel.astype("f") / kernel.sum(),
            borderType=cv2.BORDER_CONSTANT,
        )
        valid = (scores == cv2.dilate(scores, np.ones((9, 9), np.uint8))) & (
            scores > 0.21
        )
        for j, i in zip(*np.where(valid)):
            xy = plane[j, i, :2]
            if (
                np.linalg.norm(xy - center) < 0.125
                or not -0.294 < xy[1] < 0.035
                or abs(xy[0]) > 0.46
            ):
                continue
            results.append([*xy, r / ppm, scores[j, i]])
    if not results:
        return []
    candidates = np.array(results)
    xy = candidates[:, :2]
    r = candidates[:, 2]

    def sample(d, src):
        pts = xy[:, None] + (r[:, None, None] + d) * RADII
        proj = c.project(np.dstack([pts, np.full(pts.shape[:2], c.z + h)])).astype("f")
        return cv2.remap(src, proj, None, cv2.INTER_LINEAR)

    edges = _edges(c.rgb)
    ring = np.maximum.reduce([sample(d, edges) for d in (-0.0015, 0, 0.0015)])
    arcs = ring.reshape(len(ring), 8, -1).mean(2)
    inner = sample(-0.011, edges)
    outer = sample(0.009, edges)
    # A mug has a nearly unbroken lip. Distractors often have a small
    # number of strong edges but no circular opening.
    quality = (
        ring.mean(1)
        + 0.65 * np.quantile(arcs, 0.18, axis=1)
        - 0.44 * inner.mean(1)
        - 0.24 * outer.mean(1)
    )
    quality += 0.26 * candidates[:, 3] - 0.08 * abs(r - 0.037) / 0.012
    # Strong, narrow edges all around the opening matter more than
    # matching two sides of a square box or a few interior markings.
    col = c.rgb.astype("f")
    lips = [sample(d, col) for d in (-0.006, -0.003, 0, 0.003, 0.006)]
    contrasts = np.maximum.reduce(
        [np.linalg.norm(lips[i + 1] - lips[i], axis=2) for i in range(4)]
    )
    strength = np.quantile(np.clip(contrasts / 75, 0, 1), 0.23, axis=1)
    interior = sample(-0.017, col)
    texture = np.linalg.norm(interior - np.median(interior, axis=1)[:, None], axis=2)
    clutter = np.mean(np.clip((texture - 22) / 70, 0, 1), 1)
    quality += 0.62 * strength - 0.22 * clutter
    # The narrow, flared openings have an extra concentric edge just
    # inside the lip. Their inner wall is still visible in a smaller ring.
    core = np.concatenate(
        [sample(-r[:, None, None] * f, col) for f in (0.43, 0.64, 0.84)], axis=1
    )
    detail = np.std(core, axis=1).mean(1)
    quality -= 0.28 * np.clip((detail - 29) / 10, 0, 1)
    quality += (
        0.21 * (r <= 0.028) * strength * np.clip((inner.mean(1) - 0.45) / 0.22, 0, 1)
    )
    order = np.argsort(-quality)
    out = []
    for i in order:
        if any(np.linalg.norm(xy[i] - a.xy) < 0.082 for a in out):
            continue
        u, v = np.rint(c.project([*xy[i], c.z + h])).astype(int)
        color = np.median(c.rgb[v - 6 : v + 7, u - 6 : u + 7], axis=(0, 1))
        out.append(
            Item(
                xy[i], 2 * r[i], 2 * r[i] + 0.03, h, pi / 2, color, quality[i], None, 1
            )
        )
        if len(out) == 6:
            break
    return out


def _survey_pose(c, center):
    # Observe the forks obliquely with both tiers inside the image.
    focus = np.r_[center, c.z + 0.212]
    best = None
    for side, sign in (("left", -1), ("right", 1)):
        for dx in (0.29, 0.22, 0.15):
            for dy in (0.28, 0.34):
                origin = focus + [sign * dx, -dy, 0.074]
                ray = unit(focus - origin)
                right = unit(np.cross(ray, [0, 0, 1]))
                for roll in (pi / 2, -pi / 2, 0, pi):
                    cam = np.column_stack((right, np.cross(ray, right), ray)) @ rot(
                        2, roll
                    )
                    R = cam @ np.array(
                        [[0, -1, 0], [-0.5, 0, -0.8660254], [0.8660254, 0, -0.5]]
                    )
                    tip = origin + R @ (np.array([TIP, 0, 0]) - WRIST_CAM_IN_EE)
                    q = solve_ik(c.robot[side], tip, R, iterations=0)
                    if q is None:
                        continue
                    cost = np.linalg.norm(q) - 3 * dx + 2 * (dy - 0.28)
                    if best is None or cost < best[0]:
                        best = cost, side, q, origin, cam
    return best


def _refine_tree(c, view, tree):
    """Fit the two parallel forks jointly to the visible edges in both cameras."""
    center = tree[0]
    # The two visible designs differ in fork length and spacing. Fit each
    # as a rigid assembly, allowing small changes in scale and base height.
    images = []
    for camera in (c, view):
        rgb = cv2.GaussianBlur(camera.rgb, (3, 3), 0.65).astype("f")
        edge = cv2.morphologyEx(rgb, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(
            2
        )
        images.append((camera, cv2.GaussianBlur(np.minimum(edge / 80, 1), (3, 3), 0.7)))

    def support(camera, edge, points, cap):
        uv = camera.project(points)
        tangent = uv[:, -1] - uv[:, 0]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-6)
        normal = tangent[:, ::-1] * [1, -1]
        # Sample projected dowel edges and penalize a textured centreline.
        width = (
            camera.K[0, 0]
            * 0.005
            / np.maximum(0.1, (points - camera.org) @ camera.R[:, 2])
        )

        def sample(pts):
            return cv2.remap(edge, pts.astype("f"), None, cv2.INTER_LINEAR)

        side = normal[:, None] * width[:, :, None]
        sides = sample(uv + side) + sample(uv - side) - 0.6 * sample(uv)
        end = sample(
            camera.project(cap)[:, None] + np.arange(-1, 2)[:, None] * normal[:, None]
        )
        return sides.mean(1) + 0.24 * end.mean(1)

    def evaluate(param):
        xy = param[:, :2]
        bearing, radius, low, high, rise = param[:, 2:].T
        axes = np.c_[np.cos(bearing), np.sin(bearing)]
        distances = radius[:, None] * np.linspace(0.24, 0.96, 11)
        score = np.zeros(len(xy))
        for height in (low, high):
            level = (
                c.z + height[:, None] + (distances - radius[:, None]) * rise[:, None]
            )
            for sign in (-1, 1):
                points = np.dstack(
                    [xy[:, None] + sign * axes[:, None] * distances[:, :, None], level]
                )
                cap = np.c_[xy + sign * axes * radius[:, None], c.z + height]
                for camera, edge in images:
                    score += support(camera, edge, points, cap)
        return score

    scan = np.indices((3, 5, 39, 3)).reshape(4, -1).T - [1, 2, 19, 1]
    poses = scan * [0.005, 0.006, 0.04, 0.004] + [*center, 0, 0]
    params = []
    for span, bottom, top in ((0.088, 0.178, 0.344), (0.069, 0.164, 0.302)):
        params.append(
            np.c_[
                poses[:, :3],
                np.full(len(poses), span),
                bottom + poses[:, 3],
                top + poses[:, 3],
                np.full(len(poses), 0.415),
            ]
        )
    params = np.vstack(params)
    best = params[evaluate(params).argmax()]
    initial = best.copy()
    step = np.array([0.003, 0.004, 0.03, 0.002, 0.002, 0.002, 0.026])
    grid = np.indices((3,) * 7).reshape(7, -1).T - 1
    for scale in (1, 0.5, 0.25, 0.125):
        param = best + scale * grid * step
        score = evaluate(param) - 0.042 * np.sum(
            ((param - initial) / step) ** 2, axis=1
        )
        best = param[score.argmax()]
    xy = best[:2]
    yaw, radius, low, high, rise = best[2:]
    if radius < 0.078:
        # Depth and height are strongly correlated on the compact fork.
        # Regularize the level against the fitted rack scale.
        low = 0.164 + 0.35 * (low - 0.164)
        high = 0.302 + 0.35 * (high - 0.302)
    pegs = []
    for z, a in [(low, yaw), (high, yaw), ((low + high) / 2, yaw + pi / 2)]:
        for sign in (-1, 1):
            axis = sign * direction(a)
            pegs.append((xy + radius * axis, axis, z))
    return xy, pegs, rise


def _rack_view(agent, c, center):
    """Look across the post from the side to resolve peg height vs depth."""
    pose = _survey_pose(c, center)
    if pose is not None:
        _, side, q, _, _ = pose
        yield move("survey pegs", side, q, 1, stay=3)
        yield None
        return agent.camera.wrists[side]
    poses = []
    focus = np.r_[center, c.z + 0.157]
    for side, sign in (("left", -1), ("right", 1)):
        prev = agent.joints(side)
        for dx in (0.28, 0.21, 0.14):
            for dy in (0.24, 0.30):
                origin = focus + [dx * sign, -dy, 0.12]
                ray = unit(focus - origin)
                R = R_downward(angle(ray) + pi / 2, np.arccos(-ray[2]), angle(ray))
                tip = origin + R @ (np.array([TIP, 0, 0]) - WRIST_CAM_IN_EE)
                q = solve_ik(c.robot[side], tip, R, iterations=0)
                if q is None or abs(q[5] - prev[5]) > pi:
                    continue
                cost = np.max(abs(q - prev)) - 2 * dx
                poses.append((cost, side, q))
    if poses:
        _, side, q = min(poses, key=lambda p: p[0])
        yield move("survey pegs", side, q, 1, stay=3)
        yield None
        view = agent.camera.wrists[side]
        return view


def _rod_score(view, points, shaft):
    """Signed silhouette support across a dowel and past its visible cap."""
    h, s, v = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
    wood = (h >= 8) & (h <= 38) & (s > 24) & (s < 175) & (v > 148)
    image = cv2.GaussianBlur(wood.astype("f"), (5, 5), 1.1)
    normal = unit(np.cross(shaft, view.org - points[0]))
    along = points[:, None, :] + np.linspace(-0.039, 0.0, 9)[:, None] * shaft
    past = points[:, None, :] + np.array([0.010, 0.016])[:, None] * shaft
    probes = np.concatenate(
        [along, along + 0.010 * normal, along - 0.010 * normal, past], axis=1
    )
    uv = view.project(probes).astype("f")
    hits = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
    return (
        hits[:, :9].mean(1) - 0.32 * hits[:, 9:27].mean(1) - 0.33 * hits[:, 27:].mean(1)
    )


def _joint_caps(c, view, tree):
    """Fit opposite caps and the second fork with shared upright and span."""
    center, branches, slope = tree
    bottom, top = branches[0][2], branches[2][2]
    arm = branches[3][0] - center
    initial = np.r_[center, angle(arm), np.linalg.norm(arm), bottom, top]
    # Preserve the rack's shape even if a hand hides one peg or the wood
    # continues into a similar-colored background in one view.
    scale = np.array([0.009, 0.017, 0.145, 0.013, 0.019, 0.021])
    grid = np.indices((3,) * 6).reshape(6, -1).T - 1
    proposal = initial
    for step in (0.7, 0.35, 0.175, 0.0875):
        search = proposal + grid * step * scale
        centers = search[:, :2]
        yaw, radius, lower, upper = search[:, 2:].T
        vector = radius[:, None] * np.c_[np.cos(yaw), np.sin(yaw)]
        evidence = []
        supported = 0
        for i, (_, axis, _) in enumerate(branches[:4]):
            side = (-1 if i % 2 == 0 else 1) * vector
            z = lower if i < 2 else upper
            points = np.c_[centers + side, c.z + z]
            shaft = np.r_[axis, slope]
            a = _rod_score(c, points, shaft)
            b = _rod_score(view, points, shaft)
            supported += int(np.max(np.minimum(a, b)) > 0.47)
            evidence.append(a + b + 0.25 * np.minimum(a, b))
        if supported < 2:
            return tree
        score = np.sum(evidence, 0) - 0.065 * np.sum(
            ((search - initial) / scale) ** 2, 1
        )
        proposal = search[score.argmax()]
    xy = proposal[:2]
    yaw, radius, low, high = proposal[2:]
    result = []
    for i, (_, old, _) in enumerate(branches):
        axis = direction(yaw + (pi / 2 if i >= 4 else 0))
        if axis @ old < 0:
            axis = -axis
        h = low if i < 2 else high if i < 4 else (low + high) / 2
        result.append((xy + radius * axis, axis, h))
    return xy, result, slope


def _stereo_pegs(c, view, tree):
    """Refine caps in the two calibrated views before planning insertion."""
    center, branches, slope = tree
    if len(branches) >= 4:
        # A distractor aligned with one dowel can pull every cap out of
        # register in a joint fit. Isolate the caps in cluttered views.
        region = np.zeros(c.rgb.shape[:2], np.uint8)
        corners = [
            [center[0] + dx, center[1] + dy, c.z + h]
            for dx in (-0.24, 0.24)
            for dy in (-0.11, 0.11)
            for h in (0.04, 0.35)
        ]
        c.hull(region, np.array(corners))
        edges = cv2.Canny(cv2.GaussianBlur(c.rgb, (5, 5), 1), 50, 100)
        if np.count_nonzero(edges & region) < 0.045 * np.count_nonzero(region):
            return _joint_caps(c, view, tree)
    offsets = np.indices((17, 17, 21)).reshape(3, -1).T * 0.0025 - [0.020, 0.020, 0.025]
    offsets = np.vstack([np.zeros(3), offsets])
    result = []
    for tip, axis, z in branches:
        points = np.r_[tip, c.z + z] + offsets
        shaft = np.r_[axis, slope]
        a = _rod_score(c, points, shaft)
        b = _rod_score(view, points, shaft)
        quality = a + b - 5 * np.linalg.norm(offsets, axis=1)
        k = quality.argmax()
        if min(a[k], b[k]) > 0.47 and quality[k] > quality[0] + 0.09:
            p = np.mean(
                points[
                    (quality > quality[k] - 0.05)
                    & (np.linalg.norm(offsets - offsets[k], axis=1) < 0.01)
                ],
                axis=0,
            )
            result.append((p[:2], unit(p[:2] - center), p[2] - c.z))
        else:
            result.append((tip, axis, z))
    return center, result, slope


def _mug_view(c, side, mug, prev):
    """Aim the calibrated wrist at the rim without clipping the handle."""
    base = c.robot[side]
    az = angle(mug.xy - base[0][:2])
    choices = []
    for tilt in (pi / 6, 0.38, 0.64, 0.25):
        for da in (0, -0.45, 0.45, -0.9, 0.9, -1.4, 1.4):
            # The camera looks 30 degrees inward relative to the fingers.
            R = R_downward(az + da + pi / 2, tilt, az + da)
            axis = R @ [np.cos(pi / 6), 0, -0.5]
            for dist in (0.19, 0.16, 0.22):
                tip = (
                    np.r_[mug.xy, c.z + mug.h]
                    - dist * axis
                    + R @ (np.array([TIP, 0, 0]) - WRIST_CAM_IN_EE)
                )
                q = solve_ik(base, tip, R, iterations=0)
                if q is None or abs(q[5] - prev[5]) > pi:
                    continue
                cost = (
                    6 * abs(tilt - pi / 6)
                    + 5 * abs(dist - 0.19)
                    + 0.12 * abs(da)
                    + 0.1 * np.max(abs(q - prev))
                )
                choices.append((cost, q))
        if choices:
            return min(choices, key=lambda x: x[0])[1]


def _overhead_mug(c, side, mug, head):
    view = c.wrists[side]
    if not np.any(cv2.Canny(view.rgb, 23, 54)):
        return mug
    edges = _edges(view.rgb)
    head_edges = _edges(head.rgb)
    best = None
    for z in np.arange(0.054, 0.093, 0.003):
        seed = head.xy(head.project([*mug.xy, head.z + mug.h]), z)
        xy, r, score = _rim(view, seed, z, mug.w / 2, edges, 0.016)
        uv = head.project(np.c_[xy + r * RADII, np.full(64, head.z + z)])
        if score < 0.08 or not 0.023 < r < 0.053:
            continue
        score += (
            0.74
            * cv2.remap(head_edges, uv[None].astype("f"), None, cv2.INTER_LINEAR).mean()
        )
        if best is None or score > best[0]:
            best = score, xy, r, z
    if best is None or best[0] < 0.44:
        return mug
    _, xy, r, z = best
    # Refine the centre and radius together. Apparent size in just one
    # image cannot disambiguate a raised rim from the flared shoulder.
    p = np.r_[xy, z, r]
    grid = np.indices((5,) * 4).reshape(4, -1).T - 2
    for step in (0.003, 0.0015, 0.00075, 0.000375):
        test = p + grid * step * [0.8, 1, 1.5, 0.55]
        test = test[
            (test[:, 2] >= 0.053)
            & (test[:, 2] <= 0.095)
            & (test[:, 3] >= 0.023)
            & (test[:, 3] <= 0.053)
        ]
        if not len(test):
            return mug
        xyz = np.dstack(
            [
                test[:, None, :2] + test[:, None, 3:] * RADII,
                np.broadcast_to(c.z + test[:, None, 2], (len(test), 64)),
            ]
        )

        def support(cam, image):
            return cv2.remap(
                image, cam.project(xyz).astype("f"), None, cv2.INTER_LINEAR
            ).mean(1)

        wrist_score = support(view, edges)
        idx = np.argmax(wrist_score + 0.72 * support(head, head_edges))
        p = test[idx]
    if wrist_score[idx] < 0.50 or p[2] < 0.056:
        return mug
    xy, z, r = p[:2], p[2], p[3]

    phi = _protrusion(view, xy, z, r, mug.jaw)
    if r < 0.027:
        r = 0.029
    return replace(mug, xy=xy, h=z, w=2 * r, jaw=phi)


def _protrusion(view, xy, z, r, prior):
    angles = np.arange(360) * pi / 180
    rays = np.c_[np.cos(angles), np.sin(angles)]
    radii = np.arange(0.020, 0.091, 0.001)
    pts = xy + rays[:, None] * radii[:, None]
    uv = view.project(
        np.dstack((pts, np.full(pts.shape[:2], view.z + 0.84 * z)))
    ).astype("f")
    polar = cv2.remap(view.rgb, uv, None, cv2.INTER_LINEAR).astype("f")

    # Symmetric color contrast with the annulus on either side.
    def contrast(x, y):
        return np.clip(np.linalg.norm(x - y, axis=2) / 65 - 0.24, 0, 1)

    def profile(n):
        right, left = np.roll(polar, n, axis=0), np.roll(polar, -n, axis=0)
        return np.minimum(
            contrast(polar, right), contrast(polar, left)
        ) - 0.45 * contrast(right, left)

    signal = (profile(13) + profile(19) + profile(27)) / 3
    signal -= 0.22 * contrast(polar, np.median(polar, axis=0))[:, -10:].mean(
        1, keepdims=True
    )
    region = (radii >= r + 0.001) & (radii <= r + 0.029)
    signal = signal[:, region].mean(1)
    smooth = sum(np.roll(signal, i) for i in range(-4, 5)) / 9
    best = np.argmax(smooth + 0.017 * (rays @ direction(prior)))
    weights = np.maximum(0, signal) * ((rays @ rays[best]) > 0.96)
    return angle(weights @ rays) if smooth[best] > 0.12 else prior


def _loop_camera(c, side, focus, axis):
    """Prefer a shallow viewing angle down the peg, ahead of the rack."""
    base = c.robot[side]
    best = None
    for distance in (0.32, 0.27, 0.37, 0.42):
        for turn in (0, 0.16, -0.16, 0.32, -0.32):
            look = direction(angle(axis) + turn)
            for rise in (0.04, 0.18, 0.32, -0.10):
                ray = unit(np.r_[look, -rise])
                right = unit(np.cross(ray, [0, 0, 1]))
                for roll in (pi / 2, -pi / 2, 0, pi):
                    cam = np.column_stack((right, np.cross(ray, right), ray)) @ rot(
                        2, roll
                    )
                    R = cam @ np.array(
                        [[0, -1, 0], [-0.5, 0, -0.8660254], [0.8660254, 0, -0.5]]
                    )
                    tip = (
                        focus
                        - distance * ray
                        + R @ (np.array([TIP, 0, 0]) - WRIST_CAM_IN_EE)
                    )
                    if (
                        tip[1] > -0.105
                        or tip[0] * axis[0] > 0.045
                        or tip[2] < c.z + 0.13
                    ):
                        continue
                    q = solve_ik(base, tip, R, iterations=0)
                    if q is None:
                        continue
                    cost = (
                        abs(turn)
                        + abs(rise) * 0.65
                        + abs(distance - 0.27) * 1.5
                        + 0.1 * np.linalg.norm(q)
                    )
                    if best is None or cost < best[0]:
                        best = cost, q, tip, ray
    return best


def _loop_patch(view, focus, axis):
    """Rectify a vertical plane normal to the branch at one mm per pixel."""
    lateral = np.r_[-axis[1], axis[0], 0] * np.sign(axis[0])
    dz, dx = np.mgrid[80:-80:-1, -80:80]
    points = focus + 0.001 * (dx[..., None] * lateral + dz[..., None] * [0, 0, 1])
    return cv2.remap(view.rgb, view.project(points).astype("f"), None, cv2.INTER_LINEAR)


def _eye(rgb):
    """Find the opening inside a handle in a rectified side view."""
    # A contrasting painted handle can merge with the background along the
    # nearly white wall. Close its two attachments with their convex hull.
    red, green, blue = cv2.split(rgb.astype(np.int16))
    mask = np.uint8((red > 105) & (red - np.maximum(green, blue) > 72))
    for arc in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(arc) < 210:
            continue
        inside = np.zeros_like(mask)
        cv2.fillConvexPoly(inside, cv2.convexHull(arc), 1)
        yy, xx = np.where((inside != 0) & (mask == 0))
        if 360 < len(xx) < 1300:
            pt = np.array([np.median(xx), np.median(yy)]) - 80
            if np.linalg.norm(pt) < 37:
                return 0, pt, None, len(xx)
    gray = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0.75), cv2.COLOR_RGB2GRAY)
    best = None
    wall = np.median(rgb[30:100, 130:155], axis=(0, 1))
    delta = np.linalg.norm(rgb - wall, axis=2)
    masks = [cv2.Canny(gray, low, low * 2) for low in (4, 8, 14, 25, 50)]
    masks.extend(np.uint8(delta > level) * 255 for level in (12, 21, 34, 46))
    for edges in masks:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, w, h = cv2.boundingRect(contour)
            if not (14 <= w <= 65 and 14 <= h <= 65):
                continue
            area = cv2.contourArea(contour)
            if area < 195 or area > 1800 or area < 0.38 * w * h:
                continue
            rect = cv2.minAreaRect(contour)
            pt = np.asarray(rect[0]) - [80, 80]
            if min(rect[1]) < 14 or np.linalg.norm(pt) > 45:
                continue
            # Painted detail on the mug can also form a closed contour.
            # A hole shows the background on the far side of the handle.
            a, b = np.int32(np.rint(rect[0]))
            middle = np.median(rgb[b - 3 : b + 4, a - 3 : a + 4], axis=(0, 1))
            wall = np.median(rgb[b - 4 : b + 5, 130:155], axis=(0, 1))
            score = (
                np.clip((np.linalg.norm(middle - wall) - 12) / 25, 0, 2)
                + min(2, np.std(gray[b - 6 : b + 7, a - 6 : a + 7]) / 13)
                + abs(area - 780) / 1500
                + np.linalg.norm(pt) / 55
                + abs(min(rect[1]) - 24) / 36
                + abs(max(rect[1]) - 39) / 45
            )
            if best is None or score < best[0]:
                best = score, pt, rect[1], area
    return best


def _adjust_entry(c, side, path, branch, focus, view, moves):
    """Re-solve insertion and retreat together about the observed opening."""
    _, axis, _ = branch
    patch = _loop_patch(view, focus, axis)
    hole = _eye(patch)
    dx, dy = hole[1] if hole else (0, 0)
    lateral = np.r_[-axis[1], axis[0], 0] * np.sign(axis[0])
    error = 0.001 * (dx * lateral - np.array([0, 0, dy]))
    base = c.robot[side]
    p, R = chain(path[3], base)[-1]
    anchor = p + TIP * R[:, 0]
    local = np.r_[branch[0] + 0.044 * axis, c.z + branch[2] + 0.032] - anchor
    # On a pale, flared body the far edge of a white loop sometimes
    # disappears into the background. Use the wall angle for a partial arc.
    body = patch[55:118, 22:55].astype(float)
    if (
        np.linalg.norm(local) > 0.092
        and np.median(np.ptp(body, 2)) < 10
        and np.median(body) > 145
        and (hole is None or hole[3] < 620)
        and np.linalg.norm(error) < 0.019
    ):
        error = 0.016 * R[:, 0] - 0.014 * np.sign(R[:, 1] @ lateral) * R[:, 1]
    elif hole is None:
        print("NOHOLE")
        return
    if (
        np.linalg.norm(local) > 0.095
        and np.median(body[:, :, 2]) < np.median(body[:, :, 0]) - 30
        and np.median(body[:, :, 2]) > 75
    ):
        # The inner edge is partially hidden on rounded mugs.
        error += -0.003 * lateral + [0, 0, 0.005]
    # A foreshortened loop on a pitched wrist is not in the nominal
    # plane. Recover its depth along the ray using the grasp plane.
    ray = unit(focus + error - view.org)
    if abs(ray @ R[:, 2]) > 0.65 and -R[2, 0] < 0.70:
        depth = -error @ R[:, 2] / (ray @ R[:, 2])
        error += np.clip(depth, -0.013, 0.013) * (ray - [0, 0, 0.40 * (ray[:2] @ axis)])
    az = angle(anchor - base[0])
    delta = rot(2, az)
    for tilt in (0, 0.045, 0.09, 0.135, 0.18, 0.225, 0.27):
        adjust = delta @ rot(1, -tilt) @ delta.T
        offset = adjust @ (local + error) - local
        revised = []
        for q in path[3:]:
            hand, orientation = chain(q, base)[-1]
            target = hand + TIP * orientation[:, 0] - offset
            new = solve_ik(base, target, adjust @ R, iterations=0)
            if new is None or abs(new[5] - q[5]) > 1:
                break
            revised.append(new)
        if len(revised) == 7:
            for move_, j in zip(moves, [0, 1, 2, 3, 4, 4, 5, 6]):
                move_.goals[side] = (revised[j], move_.goals[side][1])
            print("CORRECT", np.round(error, 4), tilt)
            return
    print("NOIK", error)


def _present(c, side, path, branch):
    """Keep the insertion orientation while exposing the loop to the free wrist."""
    tip, axis, z = branch
    sign = 1 if side == "right" else -1
    if sign * axis[0] < 0.66:
        return
    base = c.robot[side]
    p, R = chain(path[3], base)[-1]
    start = np.r_[tip + 0.044 * axis, c.z + z + 0.032]
    offset = start - (p + TIP * R[:, 0])
    other = "left" if side == "right" else "right"
    for x in (0.18, 0.22, 0.135, 0.27):
        for y in (-0.155, -0.12, -0.19):
            focus = np.array([sign * x, y, c.z + np.clip(z + 0.032, 0.18, 0.285)])
            q = solve_ik(base, focus - offset, R, iterations=0)
            if q is None or max(abs(q[5] - path[i][5]) for i in (2, 3)) > pi:
                continue
            camera = _loop_camera(c, other, focus, axis)
            if camera:
                return other, q, camera[1], focus


def hang_mugs(agent, c):
    head = c
    surveyed = all(np.any(cv2.Canny(v.rgb, 23, 54)) for v in c.wrists.values())
    tree = _post_tree(c) if surveyed else None
    if not tree or abs(tree[0][1]) > 0.10:
        tree = _rack_fit(c) or tree or _post_tree(c)
    if not tree:
        yield reset(agent)
        return
    center, branches, slope = tree
    view = (yield from _rack_view(agent, c, center)) if surveyed else None
    if view is not None:
        tree = _refine_tree(c, view, tree)
        center, branches, slope = tree
    items = _rim_candidates(head, center) if surveyed else []
    if len(items) < 3:
        for candidate in mugs(head, center):
            if all(np.linalg.norm(candidate.xy - p.xy) > 0.08 for p in items):
                items.append(candidate)
    extra = items[3:]
    items = items[:3]
    # Reserve easy lower branches for the best supported outer mugs.
    # Leave the central mug flexible for either arm on the third approach.
    items.sort(key=lambda a: (abs(a.xy[0]) < 0.18, -a.quality))
    occupied = []
    pending = [(a, False) for a in items + extra]
    while pending and len(occupied) < 3 and branches and agent.frames < 660:
        mug, retry = pending.pop(0)
        options = sorted(
            branches,
            key=lambda b: (
                np.linalg.norm(b[0] - mug.xy)
                + 0.33 * b[2]
                + 1.5 * (abs(b[1][0]) < 0.66)
                + 0.4 * (b[1][0] * mug.xy[0] < 0 and abs(mug.xy[0]) > 0.065)
                + 0.9
                * (b[2] > 0.29 and abs(mug.xy[0]) <= 0.065 and center[0] * b[1][0] < 0)
            ),
        )

        def select(a, options=options, retry=retry):
            for branch in options:
                assigned = "left" if branch[1][0] < 0 else "right"
                plan = hook_plan(
                    agent,
                    agent.camera,
                    a,
                    branch,
                    occupied,
                    assigned,
                    slope,
                    retry,
                    center,
                    tree[1],
                    visual=surveyed,
                )
                if plan:
                    # Inspecting the loop replaces the direct swing. It can
                    # be feasible even when that swing intersects the post.
                    if surveyed:
                        pose = _present(agent.camera, plan[0], plan[1], branch)
                        if pose is not None:
                            return branch, plan, [], pose
                    carry = _transfer(agent.camera, plan[0], plan[1], a, tree, occupied)
                    if carry is not None:
                        return branch, plan, carry, None

        observer = None
        if surveyed:
            # Choose a viewing arm from the pickup position. Decide on the
            # carrying arm only after observing the actual handle bearing.
            side = "left" if mug.xy[0] < 0 else "right"
            observer = side
            look = _mug_view(agent.camera, side, mug, agent.joints(side))
            if look is None:
                continue
            hover = move("rim hover", side, look, 1, 0.115, stay=2)
            if view is not None:
                other = "left" if side == "right" else "right"
                hover.goals[other] = clear_view(agent).goals[other]
                view = None
            yield hover
            yield None
            updated = _overhead_mug(agent.camera, side, mug, head)
            if updated is mug:
                continue
            mug = updated
        choice = select(mug)
        if not choice:
            continue
        branch, (side, path, dst), carry, pose = choice
        before = _patch(c, dst)
        # Enter and leave the wall pinch vertically. The high approach
        # often needs more tilt, which can knock a light mug onto its side.
        base = agent.camera.robot[side]
        hand, R = chain(path[1], base)[-1]
        approach = hand + TIP * R[:, 0]
        approach[2] = agent.camera.z + mug.h + 0.016
        near = solve_ik(base, approach, R, iterations=0)
        straight = near is not None and abs(near[5] - path[1][5]) < pi
        # Allow the inner finger's 18 mm shoulder to pass the opposite
        # wall on narrow cups. Close only after settling below the rim.
        opening = np.clip((0.95 * mug.w - 0.025) / 0.044, 0.33, 0.51)
        pick = [move("align rim", side, path[0], opening, 0.085)]
        if observer is not None and observer != side:
            pick[0].goals[observer] = clear_view(agent).goals[observer]
        if straight:
            pick.append(move("above wall", side, near, opening, 0.067))
        pick.extend(
            [
                move("straddle rim", side, path[1], opening, 0.046, stay=2),
                move("pinch rim", side, path[1], 0, stay=5, minimum=7),
            ]
        )
        if straight:
            pick.append(move("lift wall", side, near, 0, 0.045))
        pick.append(move("raise mug", side, path[2], 0, 0.058, stay=2))
        if pose is not None:
            other, q, cam, focus = pose
            inspect = move("show handle", side, q, 0, 0.069, stay=3)
            inspect.goals[other] = (cam, 1)
            carry = [inspect]
        carry.extend(
            [
                move("present loop", side, path[3], 0, 0.058, minimum=16, stay=3),
                move("above tip", side, path[4], 0, 0.048, minimum=4),
                move("center loop", side, path[5], 0, 0.042, minimum=6),
                move("thread branch", side, path[6], 0, 0.035, minimum=11),
                move("load branch", side, path[7], 0, 0.03, stay=3, minimum=5),
                move("free rim", side, path[7], 0.43, stay=3, minimum=7),
                move("clear mug", side, path[8], 0.43, 0.052),
                move("back away", side, path[9], 1, 0.072),
                clear_view(agent),
            ]
        )
        if pose is not None:
            carry[1].goals = {other: clear_view(agent).goals[other], **carry[1].goals}
        if not _fits(agent, [*pick, *carry], 775):
            break
        yield from pick
        yield None
        gap = agent.aperture(side)
        print(
            "CARRY",
            side,
            np.round(np.r_[mug.xy, mug.w, mug.h, mug.jaw], 3),
            round(gap, 3),
            "tip",
            np.round(np.r_[branch[0], branch[2]], 3),
            "body",
            np.round(dst, 3),
        )
        if gap < 0.0001:
            yield move("miss", side, path[2], 1)
            if not retry and (not surveyed or not pending or mug.quality > 1.82):
                # Return directly to the wrist observation above this cup.
                # Refit its rim before a deeper, more outward second pinch.
                pending.insert(0, (mug, True))
            continue
        for step in carry:
            yield step
            if step.label == "show handle":
                yield None
                _adjust_entry(
                    agent.camera,
                    side,
                    path,
                    branch,
                    focus,
                    agent.camera.wrists[other],
                    carry[1:],
                )
            if step.label == "clear view" or (surveyed and step.label == "load branch"):
                yield None
        first = _patch(agent.camera, dst)
        yield None
        last = _patch(agent.camera, dst)
        if _suspended(before, first, last, mug):
            agent.mem.setdefault("suspended", []).append(np.r_[branch[0], branch[2]])
        # A suspended mug projects onto the foot of the rack in the head
        # view. Do not attempt a tabletop re-grasp at that projection.
        occupied.append((dst, mug.w))
        branches = [b for b in branches if b is not branch]
        c = agent.camera
    yield reset(agent)


@dataclass
class Tool:
    item: Item
    grip: np.ndarray
    head: np.ndarray
    axis: np.ndarray
    reach: float
    height: float
    bearing: float
    relative: bool = False


def tool_geometry(c, a, pan):
    # The scoop handle is raised above its lip. Projecting it at brush
    # height systematically shifts the pinch point away from the camera.
    height = 0.041 if pan else 0.013
    pts = c.xy(a.contour[:, 0], height)
    axis = direction(a.jaw + pi / 2)
    lateral = direction(a.jaw)
    along = pts @ axis
    ends = [pts[along < along.min() + 0.052], pts[along > along.max() - 0.052]]
    if np.ptp(ends[0] @ lateral) > np.ptp(ends[1] @ lateral):
        axis = -axis
    along = pts @ axis
    shaft = pts[along < along.min() + (0.068 if pan else 0.104)]
    # Fit both sides of the narrow shaft, excluding the hook hole and
    # angled bristle block. A whole-tool rectangle biases brush yaw.
    _, vectors = np.linalg.eigh(np.cov(shaft.T))
    u = vectors[:, -1]
    if abs(u @ axis) > 0.90:
        axis = u * np.sign(u @ axis)
    lateral = np.array([-axis[1], axis[0]])
    along = pts @ axis
    center = np.median(shaft @ lateral)
    if not pan:
        # A skewed or clipped end cap contributes many contour points on
        # just one side. Bisect the shaft at the actual pinch station.
        station = pts[abs(along - along.min() - 0.047) < 0.014] @ lateral
        if len(station) >= 6:
            lo, hi = np.percentile(station, [10, 90])
            if 0.012 < hi - lo < 0.036:
                center = 0.5 * (lo + hi)
    tail = axis * along.min() + lateral * center
    grip = tail + axis * (0.040 if pan else 0.047)
    headpts = pts[along > along.max() - (0.061 if pan else 0.087)]
    if pan:
        # Measure the front lip at the table plane, not at handle height.
        lip = c.xy(a.contour[along > along.max() - 0.017, 0], 0.004)
        far = np.median(lip @ axis)
        head = grip + axis * (far - grip @ axis - 0.073)
        bearing = angle(axis)
    else:
        head = headpts.mean(0)
        # Find the long outer bristle edge. The molded neck bends relative
        # to the shaft, so aligning the shaft alone leaves a diagonal face.
        bearing = angle(axis)
        outline = cv2.approxPolyDP(pts.astype("f"), 0.006, True)[:, 0]
        best = -np.inf
        for a0, a1 in zip(outline, np.roll(outline, -1, axis=0)):
            mid = (a0 + a1) * 0.5
            edge = a1 - a0
            if (mid - grip) @ axis < 0.088 or abs(edge @ axis) < 0.044:
                continue
            if abs(unit(edge) @ axis) < 0.83:
                continue
            score = (mid - grip) @ lateral
            if score > best:
                best = score
                head = mid
                bearing = unwrap(angle(edge), angle(axis), pi)
    return Tool(a, grip, head, axis, np.linalg.norm(head - grip), height, bearing)


def _yellow(c):
    h, s, v, ok = channels(c)
    visible, fg = table(c)
    return visible & ok & fg & (h >= 15) & (h <= 39) & (s > 33) & (v > 156)


def _yellow_tools(c):
    yellow = _yellow(c)
    tools = list(components(c, yellow, 0.018, 160, 3))
    pans = [a for a in tools if 0.115 < a.w < 0.30 and 0.155 < a.l < 0.405]
    brushes = [a for a in tools if 0.025 < a.w < 0.112 and 0.15 < a.l < 0.35]
    if not pans or not brushes:
        # Isolate the broad scoop by thickness, then trace its narrow tail.
        # This also handles a brush touching the outside of the pan.
        d = cv2.distanceTransform(np.uint8(yellow), cv2.DIST_L2, 5)
        _, r, _, uv = cv2.minMaxLoc(d)
        if r < 14:
            return
        head = c.xy(uv, 0.041)
        y, x = np.nonzero(yellow)
        pts = c.xy(np.c_[x, y], 0.041) - head
        # A real shaft occupies a long, narrow strip with background on
        # BOTH sides. Counting yellow pixels alone favors touching bristles.
        rays = np.arange(128) * pi / 64
        axes = np.c_[np.cos(rays), np.sin(rays)]
        side = axes[:, ::-1] * [-1, 1]
        scores = np.zeros(len(axes))
        for across, weight in ((0, 1), (-0.023, -0.6), (0.023, -0.6)):
            strip = (
                head
                + axes[:, None, :] * np.linspace(0.084, 0.164, 19)[None, :, None]
                + across * side[:, None, :]
            )
            uv = np.rint(
                c.project(np.dstack((strip, np.full(strip.shape[:2], c.z + 0.041))))
            ).astype(int)
            u, v = uv.transpose(2, 0, 1)
            scores += weight * yellow[
                v.clip(0, len(yellow) - 1), u.clip(0, yellow.shape[1] - 1)
            ].sum(1)
        back = axes[scores.argmax()]
        along, across = pts @ back, abs(pts @ [-back[1], back[0]])
        near = ((abs(along) < 0.081) & (across < 0.078)) | (
            (along > 0) & (along < 0.213) & (across < 0.022)
        )
        scoop = np.zeros_like(yellow)
        scoop[y[near], x[near]] = True
        pans = [a for a in components(c, scoop, 0.021, 280, 4) if a.w > 0.108]
        brushes = [
            a
            for a in components(c, yellow & ~scoop, 0.013, 140, 5)
            if 0.13 < a.l < 0.355 and a.w < 0.114
        ]
    if pans and brushes:
        pan = tool_geometry(c, max(pans, key=lambda a: a.w), True)
        brush = tool_geometry(c, max(brushes, key=lambda a: a.l), False)
        # A yellow tabletop can produce tool-sized reflections, or leave
        # just the brush head and a few centimetres of shaft.
        if pan.item.solid > 0.52 and 0.085 < brush.reach < 0.215:
            return pan, brush


def _contrast(c):
    visible, _ = _table_roi(c)
    dev, cutoff = background(c.rgb, visible)
    return np.where(visible, dev, 0), cutoff


def _lit_handle(c, tool):
    # Contrast silhouettes include the cast shadow. Across the pinch
    # station, center on the raised, illuminated ridge if one is visible.
    side = tool.axis[::-1] * [-1, 1]
    across = np.arange(-40, 41) * 0.001
    along = np.linspace(-0.023, 0.023, 15)
    grid = tool.grip + along[:, None, None] * tool.axis + across[:, None] * side
    uv = c.project(np.dstack((grid, np.full(grid.shape[:2], c.z + tool.height))))
    patch = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    light = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[:, :, 0]
    ridge = np.convolve(np.median(light, axis=0), np.ones(15) / 15, "valid")
    shift = across[7 + ridge.argmax()]
    if abs(shift) > 0.026 or ridge.max() < np.median(light) + 8:
        return tool
    grip = tool.grip + shift * side
    head = tool.head + shift * side if tool.height > 0.025 else tool.head
    return replace(tool, grip=grip, head=head, reach=np.linalg.norm(head - grip))


def _silhouettes(c, dev, cutoff, pan):
    # Prefer strong Lab contrast. On nearly matching surfaces, close the
    # narrow breaks between the lit rim, shaft and their shaded outlines.
    for scale in (1.45, 0.60):
        for a in components(c, dev > scale * cutoff, 0.013, 140, 5):
            if abs(a.xy[1]) > 0.27:  # Front edge of the table and mounting plate
                continue
            if pan:
                if not (0.115 < a.w < 0.225 and 0.19 < a.l < 0.32 and a.solid > 0.65):
                    continue
            elif not (0.025 < a.w < 0.110 and 0.16 < a.l < 0.31 and a.solid > 0.48):
                continue
            tool = tool_geometry(c, a, pan)
            pts = c.xy(a.contour[:, 0], tool.height)
            along = pts @ tool.axis
            across = pts @ (tool.axis[::-1] * [-1, 1])
            tail = np.ptp(across[along < along.min() + 0.045])
            head = np.ptp(across[along > along.max() - 0.060])
            if 0.09 < tool.reach < 0.205 and head > (1.6 if pan else 1.15) * tail:
                yield _lit_handle(c, replace(tool, relative=True))


def _loose_objects(c, dev, cutoff):
    """Compact enclosed edges at toy scale, including nearly neutral paper."""
    visible, _ = _table_roi(c)
    smooth = cv2.GaussianBlur(c.rgb, (5, 5), 1)
    edge = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(
        2
    )
    # Separate a bright face from its shadow or a neighbor, then look for
    # closed outlines at successively lower contrasts, independent of hue.
    hue, sat, val = cv2.split(cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV))
    masks = [
        dev > max(10, cutoff),
        ((hue < 8) | (hue > 157)) & (sat > 125) & (val > 140),
        (hue > 17) & (hue < 36) & (sat > 140) & (val > 156),
        (hue > 76) & (hue < 138) & (sat > 90) & (val > 110),
        (sat > 192) & (val > 168),
    ]
    masks.extend(edge > threshold for threshold in (65, 48, 35, 23, 16))
    masks.extend([(sat < 63) & (val > 190), val < 65])
    points = []
    for index, mask in enumerate(masks):
        for a in components(c, mask & visible, 0.012, 32, 3):
            if not (
                -0.12 < a.xy[0] < 0.44
                and abs(a.xy[1]) < 0.23
                and 0.010 < a.w < 0.068
                and 0.014 < a.l < min(0.103, 3 * a.w)
                and a.solid > 0.43
            ):
                continue
            # A tiny patch of texture can have a strong edge without
            # enough supporting pixels for an object. Check its neighborhood.
            u, v = np.rint(c.project([*a.xy, c.z + 0.012])).astype(int)
            patch = edge[max(0, v - 10) : v + 11, max(0, u - 10) : u + 11]
            if index == 0:
                if a.solid < 0.53 or np.count_nonzero(patch > 20) < 25:
                    continue
            else:
                count = np.count_nonzero(patch > 26)
                if count < 95 and np.count_nonzero(patch > 33) < 45:
                    continue
                if cv2.contourArea(a.contour) < 60 and count < 120:
                    continue
            if any(np.linalg.norm(a.xy - q) < 0.039 for q in points):
                continue
            # A grain line or knot often has a steep gradient but covers
            # little area. Measure local color contrast against an annulus.
            if 24 <= v < len(edge) - 24 and 24 <= u < edge.shape[1] - 24:
                x, y = np.ogrid[-24:25, -24:25]
                radius = x * x + y * y
                rgb = smooth[v - 24 : v + 25, u - 24 : u + 25].astype("f")
                ring = (radius >= 18**2) & (radius <= 24**2)
                center = radius < 11**2
                delta = abs(rgb - np.median(rgb[ring], axis=0)).max(2)
                contrast = np.percentile(delta[center], 75)
                noise = np.median(delta[ring])
                if contrast < max(18, 1.65 * noise) and np.median(patch) < 20:
                    continue
            points.append(a.xy)
    return points


def _outline_tool(c, pan, exclude=None, near=None):
    tools = (_fit_tool(c, pan, exclude, near, size) for size in (1.22, 1.0))
    return max(
        (t for t in tools if t is not None),
        key=lambda t: t.item.quality * t.item.l,
        default=None,
    )


def _fit_tool(c, pan, exclude, near, size):
    """Match raised shaft edges and the working end in metric coordinates."""
    height = 0.041 if pan else 0.013
    visible, _ = _table_roi(c)
    if exclude is not None:
        mask = np.zeros_like(visible, np.uint8)
        cv2.drawContours(mask, [exclude], -1, 1, -1)
        visible &= cv2.dilate(mask, np.ones((17, 17), np.uint8)) == 0
    blur = cv2.GaussianBlur(c.rgb, (5, 5), 0.9)
    edge = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    score = np.clip((edge.max(2).astype("f") - 7) / 29, 0, 1)
    gray = cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY)
    hole = np.clip((cv2.blur(gray, (23, 23)).astype("f") - gray) / 60, 0, 1)
    hole[~visible] = 0
    score[~visible] = 0
    score = cv2.GaussianBlur(score, (5, 5), 1.2)
    # Rectify first so the same template can rotate anywhere on the table.
    scale = 0.003
    grid = np.stack(np.meshgrid(np.arange(-175, 176), np.arange(-115, 116)), 2) * scale
    uv = c.project(np.dstack((grid, np.full(grid.shape[:2], c.z + height))))
    field = cv2.remap(score, uv.astype("f"), None, cv2.INTER_LINEAR)
    shadow = cv2.remap(hole, uv.astype("f"), None, cv2.INTER_LINEAR)
    light = cv2.remap(
        np.clip((gray.astype("f") - 90) / 90, 0, 1) * visible,
        uv.astype("f"),
        None,
        cv2.INTER_LINEAR,
    )
    shaft = 0.082 if pan else 0.115
    along = np.arange(0.008, shaft, scale)
    sides = np.array([[d, y] for d in along for y in (-0.012, 0.012)])
    interior = np.array([[d, y] for d in along for y in (-0.026, 0, 0.026)])
    if pan:
        angles = np.linspace(pi / 2, 3 * pi / 2, 55)
        arc = [0.159, 0] + 0.075 * np.c_[np.cos(angles), np.sin(angles)]
        blade = np.array(
            [[d, y] for d in np.linspace(0.16, 0.222, 20) for y in (-0.074, 0.074)]
        )
        head = np.vstack((arc, blade))
    else:
        head = np.array(
            [
                [0.134 + d, y - d * 0.25]
                for d in np.arange(0, 0.088, scale)
                for y in (-0.009, 0.040)
            ]
        )
    tail = np.array([[0.002, y] for y in np.linspace(-0.01, 0.01, 10)])
    shape = size * np.vstack((sides, interior, head, tail))
    weights = np.repeat(
        [1.0, -0.56, 0.66, 0.8], list(map(len, [sides, interior, head, tail]))
    )
    best = None
    for theta in np.arange(0, 2 * pi, pi / 48):
        pixels = np.rint(shape @ rot(2, theta)[:2, :2].T / scale).astype(int)
        origin = pixels.min(0)
        width, length = pixels.max(0) - origin + 1
        kernel = np.zeros((length, width), "f")
        x, y = (pixels - origin).T
        np.add.at(kernel, (y, x), weights)
        votes = cv2.matchTemplate(field, kernel, cv2.TM_CCORR)
        dx, dy = (
            np.rint(
                (0.021 if pan else 0.034)
                * np.array([np.cos(theta), np.sin(theta)])
                / scale
            ).astype(int)
            - origin
        )
        votes += (6 if pan else 24) * shadow[
            dy : dy + votes.shape[0], dx : dx + votes.shape[1]
        ]
        for offset in (0.010, 0.05, 0.075):
            i, j = (
                np.rint(
                    offset * np.array([np.cos(theta), np.sin(theta)]) / scale
                ).astype(int)
                - origin
            )
            votes += 15 * light[j : j + votes.shape[0], i : i + votes.shape[1]]
        if near is not None:
            expected_tail = near - 0.071 * np.array([np.cos(theta), np.sin(theta)])
            distance = np.linalg.norm(
                grid[: votes.shape[0], : votes.shape[1]]
                - origin * scale
                - expected_tail,
                axis=2,
            )
            votes[distance > 0.125] = 0
            votes -= 100 * distance
        elif pan:
            # Prefer a scoop with an accessible handle on the left.
            votes -= 28 * max(0, 0.5 - np.cos(theta))
        elif not pan:
            # A brush must be reachable for pickup by the handing arm.
            votes[
                grid[: votes.shape[0], : votes.shape[1], 0] - origin[0] * scale > 0.11
            ] = 0
        _, value, _, loc = cv2.minMaxLoc(votes)
        if best is None or value > best[0]:
            best = value, grid[loc[1], loc[0]] - origin * scale, theta
    value, tail, theta = best
    if value < (75 if near is not None else 82):
        return
    axis = direction(theta)
    lateral = axis[::-1] * [-1, 1]
    grip = tail + (0.041 if pan else 0.071) * axis
    if pan:
        edge = tail + (0.23 * size) * axis
        head = edge - 0.073 * axis
        bearing = theta
    else:
        head = tail + size * (0.174 * axis + 0.027 * lateral)
        bearing = theta - 0.245
    outline = np.vstack((shape, [[0.225 * size, 0.0]]))
    pts = tail + outline @ rot(2, theta)[:2, :2].T
    contour = cv2.convexHull(
        np.int32(np.rint(c.project(np.c_[pts, np.full(len(pts), c.z + height)])))
    )
    mask = np.zeros_like(visible, np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, -1)
    if not mask.any():
        return
    color = np.median(c.rgb[mask != 0], axis=0)
    item = Item(
        head,
        np.ptp(outline[:, 1]),
        0.225 * size,
        2 * height,
        theta - pi / 2,
        color,
        value,
        contour,
        1.0,
    )
    return Tool(
        item, grip, head, axis, np.linalg.norm(head - grip), height, bearing, True
    )


def sweep_scene(c, objects=False):
    pair = None
    if objects:
        pan = _outline_tool(c, True)
        # The two tools share a scale. Lock the brush dimensions to the
        # much larger pan before fitting a partially occluded neck.
        brush = pan and _fit_tool(c, False, pan.item.contour, None, pan.item.l / 0.225)
        if brush:
            pair = pan, brush
    pair = pair or _yellow_tools(c)
    if not pair or objects:
        dev, cutoff = _contrast(c)
        if not pair:
            pan = next(_silhouettes(c, dev, cutoff, True), None)
            brush = next(_silhouettes(c, dev, cutoff, False), None)
            if pan is None or brush is None:
                return
            pair = pan, brush
        candidates = _loose_objects(c, dev, cutoff)
        if objects:
            candidates = [
                p for p in candidates if -0.03 < p[0] < 0.375 and abs(p[1]) < 0.19
            ]
    else:
        candidates = blocks(c)
    targets = [
        p
        for p in candidates
        if all(
            cv2.pointPolygonTest(
                t.item.contour, tuple(c.project([*p, c.z + 0.011])), True
            )
            < -3
            for t in pair
        )
    ]
    return pair[0], pair[1], targets


def blocks(c, lip=None):
    h, s, v, _ = channels(c)
    visible, fg = table(c)
    # Keep neutral white faces and separate differently colored neighbors.
    colors = [
        (s < 76) & (v > 172),
        (h >= 15) & (h < 38) & (s > 91) & (v > 155),
        (h >= 38) & (h <= 128) & (s > 75) & (v > 106),
        (((h > 128) & (s > 58)) | ((h < 8) & (s > 86))) & (v > 135),
    ]
    if lip is not None:
        # The scoop itself spans both the white and yellow thresholds.
        # Split off neutral ceramic and saturated faces even when touching it.
        colors[0] &= ~((h >= 15) & (h <= 39) & (s > 33))
        colors[3] |= (h >= 8) & (h < 15) & (s > 120) & (v > 165)
        # A light pink face beside the shaded wall can be less
        # saturated than the tabletop. Preserve its contiguous top.
        colors.append((h < 8) & (s > 54) & (v > 170))
        colors.append(colors[1] & (s > 168))
    items = []
    for mask in colors:
        for a in components(c, mask & visible & fg, 0.011, 10, 2):
            if lip is not None and (
                0.016 < a.w < 0.031
                and 0.038 < a.l < 0.064
                and 1.95 * a.w <= a.l < 2.65 * a.w
                and a.solid > 0.81
            ):
                # Two touching faces often form one elongated component.
                # Keep both centers so a far-end cube cannot be skipped.
                axis = direction(a.jaw + pi / 2)
                for sign in (-1, 1):
                    items.append(replace(a, xy=a.xy + sign * axis * a.l / 4))
                continue
            if (
                0.008 < a.w < 0.044
                and 0.011 < a.l < 0.060
                and a.l < 1.95 * a.w
                and -0.10 < a.xy[0] < 0.46
                and abs(a.xy[1]) < 0.24
                and a.solid > 0.61
            ):
                items.append(a)
    return [a.xy for a in unique(items, 0.014)]


def _brush_near(c, previous, radius=0.16):
    """Find the resting brush independently of the (often held) dustpan."""
    options = []
    if previous.relative and previous.item.quality > 1:
        candidate = _fit_tool(c, False, None, previous.grip, previous.item.l / 0.225)
        if candidate and np.linalg.norm(candidate.grip - previous.grip) < min(
            radius, 0.062
        ):
            return _brush_pose(previous, candidate.grip, candidate.axis)
        return
    if previous.relative:
        tools = _silhouettes(c, *_contrast(c), False)
    else:
        tools = (
            tool_geometry(c, a, False)
            for a in components(c, _yellow(c), 0.013, 140, 3)
            if 0.025 < a.w < 0.110 and 0.155 < a.l < 0.34
        )
    for tool in tools:
        shift = np.linalg.norm(tool.grip - previous.grip)
        if shift < radius and 0.085 < tool.reach < 0.215:
            error = abs(tool.reach - previous.reach)
            if tool.reach < previous.reach - 0.025:
                # A crossing arm can hide the blade while exposing the
                # entire shaft. Keep the last complete tool dimensions.
                tool = _brush_pose(previous, tool.grip, tool.axis)
            options.append((shift + error, tool))
    return min(options, key=lambda pair: pair[0])[1] if options else None


def _brush_pose(tool, grip, axis):
    """Propagate a new shaft pose to the bent neck and the bristle edge."""
    turn = unwrap(angle(axis), angle(tool.axis)) - angle(tool.axis)
    return replace(
        tool,
        grip=grip,
        axis=axis,
        head=grip + rot(2, turn)[:2, :2] @ (tool.head - tool.grip),
        bearing=tool.bearing + turn,
    )


def _brush_center(view, mask, tool):
    # Sample complete cross sections. Combining percentiles from the whole
    # crop biases the pinch toward a neighboring yellow cube or the scoop.
    side = np.array([-tool.axis[1], tool.axis[0]])
    along = np.linspace(-0.029, 0.034, 22)
    across = np.arange(-45, 46) * 0.001
    grid = tool.grip + along[:, None, None] * tool.axis + across[:, None] * side
    uv = view.project(np.dstack((grid, np.full(grid.shape[:2], view.z + 0.013))))
    rows = cv2.remap(np.uint8(mask), uv.astype("f"), None, cv2.INTER_NEAREST)
    rows = cv2.morphologyEx(rows, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    # A valid shaft is bordered by background on both sides.
    samples = []
    for d, row in zip(along, rows):
        ends = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        centers = [
            (across[i] + across[j - 1]) / 2
            for i, j in ends
            if 0 < i and j < len(row) and 12 <= j - i <= 36
        ]
        if centers:
            samples.append((d, min(centers, key=abs)))
    if len(samples) < 8:
        return tool
    a, b = np.array(samples).T
    # Reject the hole and neighboring cubes relative to a line. Clipping
    # about a constant median discards both ends of an angled shaft.
    i, j = np.triu_indices(len(a), 1)
    wide = a[j] - a[i] > 0.018
    if not wide.any():
        return tool
    slope = np.median(((b[j] - b[i]) / (a[j] - a[i]))[wide])
    residual = b - slope * a
    good = abs(residual - np.median(residual)) < 0.004
    if good.sum() < 8 or np.ptp(a[good]) < 0.021:
        return tool
    slope, shift = np.polyfit(a[good], b[good], 1)
    if abs(slope) > 0.65 or abs(shift) > 0.030:
        return tool
    grip = tool.grip + shift * side
    axis = unit(tool.axis + slope * side)
    return _brush_pose(tool, grip, axis)


def _shaft(c, side, tool):
    """Correct lateral error and parallax using the hover view of the handle."""
    view = c.wrists[side]
    clear = c.wrist_finger_mask(side) == 0
    if tool.relative:
        dev, cutoff = background(view.rgb, clear)
        mask = clear & (dev > cutoff)
    else:
        h, s, v = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
        mask = (h >= 13) & (h <= 40) & (s > 29) & (v > 124) & clear
    if tool.height < 0.025:
        return _brush_center(view, mask, tool)
    y, x = np.nonzero(mask)
    if len(x) < 90:
        return tool
    uv = np.c_[x, y]
    tangent = np.array([-tool.axis[1], tool.axis[0]])
    p = tool.grip
    head_uv = c.project([*p, c.z + tool.height])
    best = None
    for z in np.linspace(max(0.008, tool.height - 0.018), tool.height + 0.015, 8):
        candidate = c.xy(head_uv, z)
        pts = view.xy(uv, z) - candidate
        along = pts @ tool.axis
        across = pts @ tangent
        keep = (abs(along) < 0.021) & (abs(across) < 0.027)
        if keep.sum() < 75:
            continue
        lo, hi = np.percentile(across[keep], [3, 97])
        if not 0.010 < hi - lo < 0.038:
            continue
        shift = (hi + lo) * 0.5
        cost = abs(shift) + 0.18 * abs(z - tool.height)
        if best is None or cost < best[0]:
            best = cost, candidate + shift * tangent, z
    if best is None:
        return tool
    _, grip, z = best
    return replace(tool, grip=grip, height=z, reach=np.linalg.norm(tool.head - grip))


def _carry(
    agent,
    side,
    tool,
    heading,
    goal,
    stage=False,
    pitch=0.0,
    preload=False,
    steady=False,
):
    """Use a directed wrist rotation so the brush cannot reverse at handoff."""
    base = agent.camera.robot[side]
    brush = stage or side == "right"
    opening = 1.0 if brush else 0.78
    for attempt in range(3 if brush else 2):
        turn = unwrap(heading, angle(tool.axis)) - angle(tool.axis)
        for flip in (0, pi):
            jaw = angle(tool.axis) + pi / 2 + flip
            above = down(
                agent.camera, side, tool.grip, 0.145, jaw, agent.joints(side), 2 * pi
            )
            if above is None:
                continue
            low = down(agent.camera, side, tool.grip, tool.height, jaw, above, 2 * pi)
            if low is None:
                continue
            final = down(agent.camera, side, goal, 0.138, jaw + turn, low, 2 * pi)
            if final is not None:
                break
        else:
            return
        yield move("handle hover", side, above, opening, 0.092, stay=2)
        yield None
        refined = _shaft(agent.camera, side, tool)
        if brush:
            correction = refined.bearing - tool.bearing
            jaw += correction
            turn -= correction
        tool = refined
        height = max(0.009, tool.height - 0.004 * attempt)
        if brush:
            # The pads extend 7 mm below TIP. Leave table clearance while
            # closing below the crown of the round handle.
            # With the arm folded, contact with the table stopped both
            # fingers at 13 mm before they could close around the shaft.
            close_in = stage and (
                np.linalg.norm(tool.grip - base[0][:2]) < 0.34
                or (tool.axis[1] > 0.96 and tool.grip[1] < 0)
            )
            staged = side == "right" and tool.grip[1] < -0.24
            height = 0.015 if close_in or staged or tool.relative or attempt else 0.010
        low = down(agent.camera, side, tool.grip, height, jaw, above, 2 * pi)
        if low is None:
            return
        if steady:
            # At long reach the usual high approach has a much larger
            # tilt than the grasp. Use a common, lower clearance pose
            # and keep the wrist inclination through lift and transfer.
            hover = down(agent.camera, side, tool.grip, 0.112, jaw, above, 2 * pi)
            if hover is not None:
                pickup = chain(hover, base)[-1][1]
                close = solve_ik(
                    base, [*tool.grip, agent.camera.z + height], pickup, iterations=0
                )
                across = solve_ik(
                    base,
                    [*goal, agent.camera.z + 0.112],
                    rot(2, turn) @ pickup,
                    iterations=0,
                )
                if (
                    close is not None
                    and across is not None
                    and abs(close[5] - hover[5]) < pi
                    and abs(across[5] - hover[5]) < pi
                ):
                    low, above, final = close, hover, across
                    yield move("level approach", side, above, opening, 0.060)
        # Pitch along the shaft at pickup to extend reach in +Y during
        # sweeping. The jaw remains horizontal and the blade stays level.
        if pitch:
            directed = R_downward(jaw, pitch, angle(tool.axis))
            pitched = solve_ik(
                base, [*tool.grip, agent.camera.z + height], directed, iterations=0
            )
            if pitched is not None and abs(pitched[5] - above[5]) < pi:
                low = pitched
        # Keep the tool level at both contacts, including when the pickup
        # requires a tilted wrist. A 10 degree pitch error can lift the lip 3 cm.
        R = rot(2, turn) @ chain(low, base)[-1][1]
        land = solve_ik(base, [*goal, agent.camera.z + height], R, iterations=0)
        if land is None or abs(land[5] - final[5]) > pi:
            # A farther placement can need more tilt than the pick. Solve
            # backwards from the landing so their relative rotation is yaw.
            land = down(agent.camera, side, goal, height, jaw + turn, final, 2 * pi)
            if land is None:
                return
            level = chain(land, base)[-1][1]
            adjusted = solve_ik(
                base,
                [*tool.grip, agent.camera.z + height],
                rot(2, -turn) @ level,
                iterations=0,
            )
            if adjusted is None or abs(adjusted[5] - above[5]) >= pi:
                return
            low, R = adjusted, level
        if side == "left" and not stage:
            # Preload the leading edge. A level handle can leave the
            # mouth high enough for a small block to wedge underneath.
            tilt = rot(1, 0.052 if preload else 0.0)
            pressed = tilt @ R
            press = solve_ik(
                base, [*goal, agent.camera.z + height - 0.0015], pressed, iterations=0
            )
            if press is not None and abs(press[5] - final[5]) < pi:
                land, R = press, pressed
        if pitch:
            hover = solve_ik(base, [*goal, agent.camera.z + 0.138], R, iterations=0)
            if hover is not None and abs(hover[5] - low[5]) < pi:
                final = hover
        if brush:
            # Descend vertically over the corrected center. Reversing the
            # same motion avoids a sideways tug while breaking contact.
            straight = solve_ik(
                base,
                [*tool.grip, agent.camera.z + 0.145],
                chain(low, base)[-1][1],
                iterations=0,
            )
            if straight is not None and abs(straight[5] - low[5]) < pi:
                above = straight
                yield move("center shaft", side, above, opening, 0.08)
        yield move("straddle handle", side, low, opening, 0.055, stay=2)
        yield move("grasp handle", side, low, 0, stay=6)
        if tool.relative:
            yield None
            state = agent.obs["state"]
            hand, frame = chain(state[side + "_arm_joint_state"], base)[-1]
            measured = hand + TIP * frame[:, 0] - [0, 0, agent.camera.z]
            print(
                "CONTACT",
                side,
                np.round(measured, 3),
                round(float(state[side + "_ee_joint_state"][0]), 3),
            )
        # Break contact vertically before tilting a long tool for transport.
        lift = solve_ik(
            base,
            [*tool.grip, agent.camera.z + height + 0.048],
            chain(low, base)[-1][1],
            iterations=0,
        )
        if lift is not None:
            yield move("lift handle", side, lift, 0, 0.050, minimum=5)
        yield move("lift tool", side, above, 0, 0.062, stay=1)
        yield None
        aperture = agent.aperture(side)
        print(
            "TOOL",
            side,
            "brush" if brush else "pan",
            np.round(tool.grip, 3),
            round(jaw, 2),
            round(height, 3),
            round(aperture, 3),
        )
        if aperture < 0.022:
            yield move("miss", side, above, 1)
            if brush and attempt < 2:
                yield reset(agent, [side])
                yield None
                seen = _brush_near(agent.camera, tool)
                if seen is not None:
                    tool = seen
                    if not stage:
                        heading = pi / 2 + angle(tool.axis) - tool.bearing
                # Move off the hole on a fresh shaft, never accumulate
                # offsets along a displaced handle after a second miss.
                step = 0.015 if not attempt else -0.009
                grip = tool.grip + step * tool.axis
                tool = replace(tool, grip=grip, reach=np.linalg.norm(tool.head - grip))
            elif not brush and not attempt:
                grip = tool.grip + tool.axis * 0.016
                tool = replace(tool, grip=grip, reach=np.linalg.norm(tool.head - grip))
                goal[:] += 0.016 * direction(heading)
            continue
        yield move("position " + side, side, final, 0, 0.076)
        if stage or side == "left":
            ready = solve_ik(
                base, [*goal, agent.camera.z + height + 0.035], R, iterations=0
            )
            if ready is not None and abs(ready[5] - final[5]) < pi:
                yield move("level tool", side, ready, 0, 0.062)
            yield move("set down", side, land, 0, 0.051, stay=3)
        if stage:
            yield move("stage brush", side, land, 1, stay=3)
            yield move("clear brush", side, final, 1, 0.084)
            yield reset(agent, [side])
            yield None
        return jaw + turn, tool, land, R


def _working_offset(tool, heading):
    return rot(2, heading - angle(tool.axis))[:2, :2] @ (tool.head - tool.grip)


def _opening(c, lip, material=None):
    """Locate the common right edge of the scoop on unobstructed scanlines."""
    if material is None:
        h, s, v, ok = channels(c)
        material = (h >= 15) & (h <= 39) & (s > 33) & (s < 178) & (v > 156) & ok
    # A loaded pan can slide. Find long runs of scoop material without assuming
    # x[0] is inside the scoop. Vote across rows to ignore covered parts
    # of the lip, narrow handles and detached blocks.
    x = np.arange(-0.27, 0.094, 0.002)
    y = np.arange(-0.155, 0.157, 0.004)
    grid = np.stack(np.meshgrid(x, y), axis=2) + lip
    uv = c.project(np.dstack((grid, np.full(grid.shape[:2], c.z + 0.004))))
    sample = cv2.remap(np.uint8(material), uv.astype("f"), None, cv2.INTER_NEAREST)
    sample = cv2.morphologyEx(sample, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    width = 28
    runs = np.lib.stride_tricks.sliding_window_view(sample, width, axis=1).all(2)
    rows, cols = np.nonzero(runs[:, :-1] & (sample[:, width:] == 0))
    edges = x[cols + width - 1]
    # A loaded scoop can retreat more than a mouth width. Require the
    # same multi-row agreement before trusting a more distant edge.
    for limit in (0.078, 0.195):
        valid = abs(edges) < limit
        if valid.sum() < 16:
            continue
        same = abs(edges - np.median(edges[valid])) < 0.011
        if same.sum() >= 16:
            ys = y[rows[same]]
            dy = 0.5 * (ys.max() + ys.min()) if np.ptp(ys) >= 0.100 else 0.0
            return lip + [np.median(edges[same]), dy], 0.0
    # If the pan pivoted, no two horizontal rows need agree. Look for
    # its long straight edge with scoop material only on the inside.
    best = None
    for contour in cv2.findContours(
        np.uint8(material), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        if cv2.contourArea(contour) < 1200:
            continue
        outline = c.xy(cv2.approxPolyDP(contour, 4, True)[:, 0], 0.004)
        for p, q in zip(outline, np.roll(outline, 1, axis=0)):
            edge = p - q
            mid = (p + q) / 2
            if (
                not 0.096 < np.linalg.norm(edge) < 0.202
                or np.linalg.norm(mid - lip) > 0.21
            ):
                continue
            normal = unit(edge[::-1] * [1, -1]) * np.sign(edge[1])
            if normal[0] < 0.58:
                continue
            line = np.linspace(p, q, 17)
            strips = line + np.array([-0.049, -0.021, 0.016])[:, None, None] * normal
            uv = c.project(np.dstack((strips, np.full(strips.shape[:2], c.z + 0.004))))
            inside, near, outside = cv2.remap(
                np.uint8(material), uv.astype("f"), None, cv2.INTER_NEAREST
            ).mean(1)
            score = inside + near - outside
            if score > 1.25 and (best is None or score > best[0]):
                best = score, mid, angle(normal)
    return best[1:] if best else (lip, None)


def _mouth(c, lip):
    return _opening(c, lip)[0]


def _outside(c, mouth, group, park, candidates=None):
    # Allow for half a cube plus projection error on the raised front lip.
    return [
        p
        for p in (blocks(c, mouth) if candidates is None else candidates)
        if (
            p[0] > mouth[0] - 0.025
            or (p[0] > mouth[0] - 0.115 and abs(p[1] - mouth[1]) > 0.075)
        )
        and p[0] < max(mouth[0] + 0.155, group[:, 0].max() + 0.115)
        and abs(p[1] - mouth[1]) < max(0.23, np.ptp(group[:, 1]) + 0.06)
        # Exclude the parked bristles as well as the gripper. Their
        # exposed yellow tip can look exactly like another small cube.
        and not (
            abs(p[0] - park[0]) < 0.075 and park[1] - 0.055 < p[1] < park[1] + 0.215
        )
    ]


def _inspect(c, lip, group, park, pan, objects):
    candidates = material = None
    if pan.relative or objects:
        dev, cutoff = _contrast(c)
        candidates = _loose_objects(c, dev, cutoff)
        if pan.relative:
            # Match the scoop finish even on a high-contrast patterned
            # table. Keep shadowed areas that differ mainly in lightness.
            lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
            color = cv2.cvtColor(np.uint8([[pan.item.color]]), cv2.COLOR_RGB2LAB)[0, 0]
            delta = (lab - color) * np.float32([0.5, 1, 1])
            material = (np.linalg.norm(delta, axis=2) < 33) & (dev > 0.55 * cutoff)
    mouth, yaw = _opening(c, lip, material)
    if objects:
        # A light tabletop can join the scoop in a long run. The rigid
        # grip constrains how far its edge can move between observations.
        if np.linalg.norm(mouth - lip) > 0.055:
            mouth, yaw = lip, 0.0
        # Reject fragments on the raised side walls and the parked broom.
        # Their shadows can extend beyond the projected mask of the gripper.
        candidates = [
            p
            for p in candidates
            if (p[0] > mouth[0] - 0.012 or abs(p[1] - mouth[1]) > 0.090)
            and p[0] < group[:, 0].max() + 0.062
            and group[:, 1].min() - 0.116 < p[1] < group[:, 1].max() + 0.105
        ]
    remaining = _outside(c, mouth, group, park, candidates)
    return mouth, yaw, remaining


def _pending_rows(reference, current, group, attempted, mouth, seen):
    """Recover unchanged pieces masked by a transient shadow or reflection."""
    remaining = list(seen)
    for p in group:
        if p[0] < mouth[0] - 0.015 or any(
            np.linalg.norm(p - q) < 0.035 for q in remaining
        ):
            continue
        if any(abs(p[1] - q[1]) < 0.051 and p[0] <= q[0] + 0.028 for q in attempted):
            continue
        u, v = np.rint(current.project([*p, current.z + 0.012])).astype(int)
        if not (8 <= u < current.rgb.shape[1] - 8 and 8 <= v < len(current.rgb) - 8):
            continue
        crop = np.s_[v - 8 : v + 9, u - 8 : u + 9]
        change = cv2.absdiff(reference[crop], current.rgb[crop]).max(2)
        if np.percentile(change, 75) < 25:
            remaining.append(p)
    # A persistent patch shouldn't monopolize the remaining strokes.
    fresh = [
        p
        for p in remaining
        if sum(abs(p[1] - q[1]) < 0.036 and p[0] <= q[0] + 0.025 for q in attempted) < 2
    ]
    return fresh or remaining


def _realign(agent, mouth, yaw, targets, lane=None):
    """Back the scoop clear of a spill before sliding its mouth across."""
    base = agent.camera.robot["left"]
    prev = agent.joints("left")
    hand, R = chain(prev, base)[-1]
    grip = hand + TIP * R[:, 0]
    arm = mouth - grip[:2]
    if not 0.12 < np.linalg.norm(arm) < 0.28:
        return
    goal = np.array([min(p[0] for p in targets) - 0.034, np.mean(targets, axis=0)[1]])
    if lane is not None:
        goal = np.array([min(mouth[0], goal[0]), lane])
    # Withdraw along the old opening normal, then cancel any yaw slip
    # about the handle. Keep the pan on the table at the loaded pitch.
    distance = np.clip(0.034 - np.min((targets - mouth) @ direction(yaw)), 0, 0.12)
    back = grip[:2] - distance * direction(yaw)
    final = goal - rot(2, -yaw)[:2, :2] @ arm
    # A spill at the far corner can be beyond the left arm's reach.
    # Still withdraw fully and move as far across as the loaded pose allows.
    for y in np.linspace(final[1], back[1], 11):
        q = solve_ik(base, [final[0], y, grip[2]], rot(2, -yaw) @ R, iterations=0)
        if q is not None and abs(q[5] - prev[5]) < pi:
            goal[1] += y - final[1]
            final[1] = y
            break
    else:
        return
    steps = []
    for a, b, stop in ((grip[:2], back, 0), (back, final, -yaw)):
        n = max(
            int(np.ceil(np.linalg.norm(b - a) / 0.027)), int(np.ceil(abs(stop) / 0.14))
        )
        for f in np.linspace(0, 1, n + 1)[1:]:
            xyz = np.r_[a + f * (b - a), grip[2]]
            q = solve_ik(base, xyz, rot(2, f * stop) @ R, iterations=0)
            if q is None or abs(q[5] - prev[5]) > pi:
                return
            steps.append(move("align pan", "left", q, 0, 0.045, minimum=3))
            prev = q
    if steps and _fits(agent, steps, 840):
        return steps, goal, final


def _stroke(
    c,
    prev,
    level,
    offset,
    target,
    lip,
    cleanup=False,
    shift=0.0,
    depth=0.012,
    bend_limit=1.0,
    row=False,
    spacing=0.017,
):
    """Rotate the whole grasp about the working edge, not the wrist center."""
    base = c.robot["right"]
    if row:
        # Keep the bent neck outside the side walls. Translate the blade
        # across the row, tapering lateral error before crossing the lip.
        start = target + [0.054, 0]
        end = lip - [0.058, 0]
        count = max(10, int(np.ceil(np.linalg.norm(start - end) / spacing)))
        sweep = [(p, 0.0) for p in np.linspace(start, end, count + 1)]
    elif cleanup:
        # Approach the outside corner obliquely, then square the blade
        # before entering. A diagonal finish can snag the side wall.
        end = lip - [0.040, 0]
        dx, dy = target - lip
        lane = np.clip(np.clip(dy, -0.016, 0.016), shift - 0.026, shift + 0.026)
        bend = np.clip(np.arctan2(dy - lane, max(0.036, dx)), -bend_limit, bend_limit)
        start = target + 0.045 * direction(bend)
        entry = lip + [min(dx - 0.008, 0.018), lane]
        end[1] += lane
        count = max(3, int(np.ceil(np.linalg.norm(target - entry) / 0.020)))
        sweep = [(p, bend) for p in np.linspace(start, target, 4)[:-1]]
        sweep.extend(
            (target + f * (entry - target), bend * min(1, (1 - f) * 2))
            for f in np.linspace(0, 1, count + 1)
        )
        sweep.extend((p, 0.0) for p in np.linspace(entry, end, 6)[1:])
    else:
        end = lip - [0.080, 0]
        outward = unit(target - end)
        start = target + 0.055 * outward
        sweep = [(p, angle(outward)) for p in np.linspace(start, end, 15)]
    # Preflight the full path, including the loaded withdrawal. The brush
    # stays square with the stroke as the target moves between observations.
    samples = [
        ("behind blocks", *sweep[0], 0.095),
        ("lower bristles", *sweep[0], depth),
    ]
    samples.extend(("sweep inward", p, yaw, depth) for p, yaw in sweep[1:])
    samples.append(("raise brush", *sweep[-1], 0.095))
    path = []
    for label, p, yaw, z in samples:
        turn = rot(2, yaw)
        R = turn @ level
        delta = turn[:2, :2] @ (offset + [0, shift])
        q = solve_ik(base, [*(p - delta), c.z + z], R, iterations=0)
        if q is None and z > 0.05:
            # The extended arm can reach the tabletop but not the high
            # withdrawal with a vertical wrist. Tilt only in free space,
            # verifying clearance at both ends of the bristle edge.
            q = down(c, "right", p - delta, z, angle(R[:, 1]), prev, 2 * pi)
            if q is not None:
                hand, actual = chain(q, base)[-1]
                rotate = actual @ R.T
                edge = hand + TIP * actual[:, 0] + rotate @ np.r_[delta, 0]
                if edge[2] - 0.045 * abs((rotate @ turn)[2, 1]) < c.z + 0.050:
                    return
        if q is None or abs(q[5] - prev[5]) > pi:
            return
        speed = 0.048 if label == "sweep inward" else 0.078
        path.append(move(label, "right", q, 0, speed, minimum=2))
        prev = q
    return path


def _sweep_row(points):
    # Clear the near row first. Otherwise the handle and right gripper
    # sweep through it on the way to the pan, scattering unswept pieces.
    points = np.asarray(points)
    low = points[:, 1].min()
    row = points[points[:, 1] <= low + 0.066]
    center = (low + row[:, 1].max()) / 2
    # Start clear of the entire blade, including neighbors near its tip.
    behind = points[points[:, 1] <= center + 0.075, 0].max()
    return np.array([behind, center])


def sweep_blocks(agent, c):
    objects = "objects" in str(agent.obs.get("instruction", "")).lower()
    scene = sweep_scene(c, objects)
    if not scene or not scene[2]:
        yield reset(agent)
        return
    pan, brush, targets = scene
    rows = (
        objects
        or abs(unwrap(brush.bearing, angle(brush.axis)) - angle(brush.axis)) > 0.12
    )
    handoff = brush.grip[0] < -0.08 or (rows and brush.grip[0] < 0.045)
    if handoff:
        # Keep the bristles clear of the pan landing and the nearest cube.
        # A far-side pickup needs more tilt. Keep the handoff closer
        # to the left shoulder so the same tilt works at both ends.
        stage_x = 0.095 if brush.relative and brush.grip[1] > 0.10 else 0.134
        stage = np.array([stage_x, -0.286])
        # Long bristles pointing into the workspace can disturb the front
        # row or get trapped under the pan before the right hand arrives.
        stage_yaw = 0.28 if rows else pi / 2
        placed = yield from _carry(agent, "left", brush, stage_yaw, stage, True)
        if not placed:
            yield reset(agent)
            return
        # A resting tool may slip in the jaws. Reacquire it instead of
        # assuming the commanded orientation survived the handoff.
        fresh = None if objects else sweep_scene(agent.camera, objects)
        if fresh and np.linalg.norm(fresh[1].grip - stage) < 0.09:
            pan, brush = fresh[:2]
        else:
            brush = _brush_pose(placed[1], stage, direction(stage_yaw))
            if brush.relative and not objects:
                brush = _brush_near(agent.camera, brush, 0.09) or brush
    group = np.array(targets)
    mid = group[:, 1].mean()
    if rows:
        mid = min(_sweep_row(group)[1], 0.090)
    clearance = 0.055 if rows else 0.036
    lip = np.array([np.clip(group[:, 0].min() - clearance, -0.076, 0.20), mid])
    steady = not objects and np.linalg.norm(pan.grip - c.robot["left"][0][:2]) > 0.535
    if steady:
        # Pinch the solid portion between the hanging hole and the scoop,
        # reducing the moment on the tilted jaws without moving the lip.
        grip = pan.grip + 0.022 * pan.axis
        pan = replace(pan, grip=grip, reach=np.linalg.norm(pan.head - grip))
    left = lip - [0.073, 0] - _working_offset(pan, 0)
    held = yield from _carry(
        agent, "left", pan, 0, left, preload=handoff, steady=steady
    )
    if held is None:
        yield reset(agent)
        return
    pan_jaw = held[0]
    lip = left + _working_offset(held[1], 0) + [0.073, 0]
    # Moving the scoop may have nudged the brush since staging. The left
    # arm now hides the pan handle, so a complete scene fit can fail.
    yield None
    brush = _brush_near(agent.camera, brush) or brush
    if rows and not brush.relative:
        # Reflections and gaps between tufts can split the long edge in
        # the yellow contour. Fit the entire shaft and neck as a unit.
        scale = 1.22 if pan.reach > 0.14 else 1.0
        fitted = _fit_tool(agent.camera, False, None, brush.grip, scale)
        if fitted and np.linalg.norm(fitted.grip - brush.grip) < 0.055:
            brush = replace(fitted, relative=False)
    pitch = np.clip(3 * (group[:, 1].max() - 0.065), 0, 0.30)
    # Observe from beyond the rightmost block. The unloaded return never
    # passes back through cubes resting at the entrance.
    # Account for the bent head as well as the wrist. Leave at least
    # 13 cm between the lip and working edge where table space allows.
    edge_x = _working_offset(brush, pi / 2 + angle(brush.axis) - brush.bearing)[0]
    min_park = max(0.36, lip[0] + 0.13 - min(0, edge_x))
    park = np.array([np.clip(group[:, 0].max() + 0.165, min_park, 0.45), -0.243])
    attempted = []
    realigned = False
    alignments = 0
    for attempt in range(2):
        heading = pi / 2 + angle(brush.axis) - brush.bearing
        held = yield from _carry(agent, "right", brush, heading, park, pitch=pitch)
        if not held:
            break
        _, brush, landing, level = held
        held_pose = agent.joints("right")
        offset = _working_offset(brush, pi / 2 + angle(brush.axis) - brush.bearing)
        yield None
        while agent.aperture("right") >= 0.022:
            mouth, yaw, remaining = _inspect(
                agent.camera, lip, group, park, pan, objects
            )
            if objects and not attempted and not alignments:
                # The unloaded view keeps small pale pieces visible before
                # the arm and pan obscure the edge of the group.
                remaining = list(group)
            elif objects:
                remaining = _pending_rows(
                    c.rgb, agent.camera, group, attempted, mouth, remaining
                )
            if not remaining:
                # Let the blocks settle. A single empty frame can also be
                # caused by a retreating arm masking the entrance.
                yield None
                mouth, yaw, remaining = _inspect(
                    agent.camera, mouth, group, park, pan, objects
                )
            agent.mem["sweep_remaining"] = remaining
            if not remaining or agent.frames >= 880:
                break
            # A block beside the wall cannot be pushed through it. Bring
            # the mouth back in front of the spill, then observe it anew.
            spill = [
                p
                for p in remaining
                if p[0] < mouth[0] - 0.025
                or (p[0] < mouth[0] + 0.025 and abs(p[1] - mouth[1]) > 0.064)
            ]
            lane = None
            needs_alignment = spill or (yaw is not None and abs(yaw) > 0.22)
            if rows:
                target = _sweep_row(remaining)
                lane = min(target[1], 0.10)
                yaw = yaw or 0.0
                needs_alignment = (
                    spill or abs(lane - mouth[1]) > 0.021 or abs(yaw) > 0.15
                )
            if needs_alignment and not realigned and yaw is not None and alignments < 5:
                realigned = True
                correction = _realign(
                    agent,
                    mouth,
                    yaw,
                    np.array(remaining if rows else spill or remaining),
                    lane,
                )
                if correction:
                    steps, lip, left = correction
                    alignments += 1
                    pan_jaw -= yaw
                    yield from steps
                    yield None
                    continue

            path = None
            if rows:
                realigned = False
                repeats = sum(np.linalg.norm(target - q) < 0.020 for q in attempted)
                for contact in (0.0, 0.018, 0.032):
                    path = _stroke(
                        agent.camera,
                        held_pose,
                        level,
                        offset,
                        target,
                        mouth,
                        shift=contact,
                        depth=0.018 if not repeats else 0.014,
                        row=True,
                        spacing=0.011 if objects else 0.017,
                    )
                    if path:
                        break
            if not path:
                # Prioritize the farthest visible block. If it did not move,
                # service the other lanes before trying that same line again.
                def priority(p, mouth=mouth):
                    repeats = sum(np.linalg.norm(p - q) < 0.014 for q in attempted)
                    return repeats, -np.linalg.norm(p - mouth + [0.080, 0])

                for target in sorted(remaining, key=priority):
                    repeats = priority(target)[0]
                    short = (
                        realigned
                        or target[0] < mouth[0]
                        or repeats > 0
                        or (
                            bool(attempted)
                            and (yaw is not None or objects or pan.relative)
                        )
                    )
                    # Vary contact across the blade on a stalled block. Try
                    # its outer third if the centered approach is unreachable.
                    side = np.sign(target[1] - mouth[1])
                    shift = (0, 0.016, -0.016)[repeats % 3] * side
                    for cleanup, contact, limit in (
                        (short, shift, 0.26 if objects else 1.0),
                        (True, 0.026 * side, 0.55),
                        (True, 0.036, 0.18),
                        (True, 0.036, 0.0),
                        (not short, 0, 1.0),
                    ):
                        path = _stroke(
                            agent.camera,
                            held_pose,
                            level,
                            offset,
                            target,
                            mouth,
                            cleanup,
                            contact,
                            0.016 if objects else (0.010 if repeats % 2 else 0.012),
                            limit,
                        )
                        if path:
                            break
                    if path:
                        break
            if not path:
                break
            path.append(move("inspect sweep", "right", held_pose, 0, 0.087))
            # Reserve the final commands for the vertical set-down,
            # both releases and the return home.
            if not _fits(agent, path, 925):
                break
            attempted.append(target)
            yield from path
            yield None
        else:
            # The brush can fall during transport after a good lift.
            yield move("miss", "right", held_pose, 1)
            if attempt or agent.frames > 550:
                break
            yield reset(agent, ["right"])
            yield None
            brush = _brush_near(agent.camera, replace(brush, grip=park), 0.32)
            if brush is None:
                break
            continue
        # Keep the last few centimetres vertical, including when the
        # inspection pose needed a different pitch from the tabletop.
        ready = solve_ik(
            agent.camera.robot["right"],
            [*park, agent.camera.z + 0.050],
            level,
            iterations=0,
        )
        if ready is not None and abs(ready[5] - landing[5]) < pi:
            yield move("level brush", "right", ready, 0, 0.070)
        yield move("park brush", "right", landing, 0, 0.057, stay=2)
        yield move("release tool", "right", landing, 1, stay=4)
        yield move("clear tool", "right", held_pose, 1, 0.078)
        break
    yield move("release tool", "left", agent.joints("left"), 1, stay=4)
    q = down(agent.camera, "left", left, 0.119, pan_jaw, agent.joints("left"), 2 * pi)
    if q is not None:
        yield move("clear tool", "left", q, 1, 0.076)
    yield reset(agent)
