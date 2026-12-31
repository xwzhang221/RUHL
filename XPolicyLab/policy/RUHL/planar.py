"""Feedback pushes on the tabletop and bimanual garment folds."""

from math import atan2, pi

import cv2
import numpy as np

from .arm import chain, unwrap
from .memory_skills import t_pose
from .motion import Step, clear_view, down, interpolate, move, reset
from .regions import components
from .skills import arms, direction
from .vision import background, edge_maps


def _box(c, width, near, far):
    mask = np.zeros(c.rgb.shape[:2], np.uint8)
    c.hull(mask, np.array([[x, y, c.z] for x in (-width, width) for y in (near, far)]))
    return mask > 0


def _table(c, cloth=False):
    """Sample mainly bare tabletop, excluding the central work and robot."""
    valid = _box(c, 0.45, -0.335, 0.235) & (c.robot_mask_head() == 0)
    sample = valid & ~_box(c, 0.31, -0.255, 0.105) if cloth else valid
    pixels = c.rgb[::4, ::4][sample[::4, ::4]]
    if not len(pixels):
        return valid, np.zeros_like(valid, float), 14
    median = np.median(pixels, axis=0)
    # Reject peripheral clutter before fitting the smooth lighting field.
    spread = np.linalg.norm(pixels - median, axis=1)
    radius = max(32, 2.6 * np.median(spread))
    sample = sample & (
        np.linalg.norm(c.rgb.astype("f") - median.astype("f"), axis=2) < radius
    )
    dev, threshold = background(c.rgb, sample)
    return valid, dev, threshold


def _t_masks(c, pad, foreground):
    if not pad:
        # Split saturated foreground by overlapping hue intervals. Pooling
        # all hues connects the shaft to adjacent clutter on busy tables.
        h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
        vivid = foreground & (s > 90) & (v > 165)
        yield vivid & (s > 135) & (v > 195)
        for hue in range(0, 180, 30):
            distance = cv2.absdiff(h, hue)
            yield vivid & ((distance <= 17) | (distance >= 163))
        return
    # White balance from the projected robot. Keep a raw view as well when
    # the arms are mostly out of sight or the estimate includes the table.
    white = c.rgb[c.robot_mask_head() != 0]
    gain = np.ones(3)
    if len(white) > 100:
        white = np.percentile(white, 96, axis=0)
        gain = np.clip(white.max() / np.maximum(white, 40), 1, 2.1)
    for rgb in (c.rgb, np.clip(c.rgb * gain, 0, 255).astype(np.uint8)):
        _, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        yield foreground & (s < 65) & (v > 57) & (v < 218)
        if np.max(gain) < 1.06:
            break
    yield foreground & (s < 104) & (v > 60) & (v < 224)
    # Saturated ambient light can tint the whole decal even after white
    # balance. Its value is still well below the bright top of the block.
    yield foreground & (s < 150) & (v > 60) & (v < 210)
    # On coarse surfaces even a close color match can leave many small
    # T-like patches. A decal has a continuous, low-texture interior.
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    grain = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    smooth = (grain <= 10) & (gray > 55) & (gray < 212) & foreground
    yield (cv2.dilate(np.uint8(smooth), kernel) > 0) & (c.rgb.max(2) < 216)
    # Under a strong cast the pad can differ more in chroma than in
    # brightness from the floor. Break narrow connections along grout.
    grain = cv2.morphologyEx(c.rgb, cv2.MORPH_GRADIENT, kernel).max(2)
    interior = (grain <= 6) & (gray > 55) & (c.rgb.max(2) < 213) & foreground
    interior = cv2.morphologyEx(np.uint8(interior), cv2.MORPH_OPEN, kernel)
    yield cv2.dilate(interior, kernel) > 0
    blur = cv2.GaussianBlur(rgb, (3, 3), 0.8)
    contrast = cv2.absdiff(blur, cv2.GaussianBlur(blur, (0, 0), 12))
    yield (s < 65) & (contrast.max(2) > 10) & (v > 60) & (v < 218)


def _matte_masks(c, valid):
    # Gray paint under colored light can have greater HSV saturation than
    # the floor. Work independently of the fitted floor noise band and
    # break narrow grout lines before fitting the metric edges.
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    chroma = np.linalg.norm(lab[..., 1:] - 128, axis=2)
    matte = valid & (abs(lab[..., 0] - 144) < 28) & (c.rgb.max(2) < 204)
    for limit in (32, 64):
        yield (
            cv2.morphologyEx(
                np.uint8(matte & (chroma < limit)),
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8),
            )
            > 0
        )


# Metric template, local +x points from stem to crossbar. Fit scale because
# contour pixels are slightly inset and there is perspective foreshortening.
_T = 0.001 * np.array(
    [
        [-35, -9],
        [17, -9],
        [17, -28],
        [35, -28],
        [35, 28],
        [17, 28],
        [17, 9],
        [-35, 9],
    ]
)


def _clipped_t_seed(points, yaw):
    """Recover one occluded wing from the complete shaft and opposite wing.

    The box midpoint is biased toward the visible wing. Anchor the lateral
    coordinate on the narrow half of the shaft and score fixed-size faces.
    Only use this fallback on a verified raised surface.
    """
    angles = yaw + np.deg2rad(np.arange(-24, 25))
    axes = np.stack([np.cos(angles), np.sin(angles)])
    normals = axes[::-1] * np.array([[-1], [1]])
    x, y = points @ axes, points @ normals
    length = np.ptp(x, axis=0)
    mid = (x.min(0) + x.max(0)) / 2
    x -= mid
    shaft = np.nanmedian(np.where(x < 0.006, y, np.nan), axis=0)
    y -= shaft
    stem = np.maximum(abs(x) - 0.035, abs(y) - 0.009)
    bar = np.maximum(abs(x - 0.026) - 0.009, abs(y) - 0.028)
    loss = np.maximum(np.minimum(stem, bar) + 0.001, 0).mean(0)
    k = loss.argmin()
    wings = [np.mean((x[:, k] > 0.014) & (s * y[:, k] > 0.015)) for s in (-1, 1)]
    if (
        0.064 < length[k] < 0.076
        and loss[k] < 0.00065
        and min(wings) < 0.03
        and max(wings) > 0.08
        and np.mean(x[:, k] < -0.014) > 0.15
    ):
        center = axes[:, k] * mid[k] + normals[:, k] * shaft[k]
        return center, angles[k], 0.070


def _fit_t(points, contour, clipped_seed=None):
    center, yaw, length = clipped_seed or t_pose(points)
    if not 0.046 < length < 0.102:
        return
    scale = length / 0.070
    edges = np.roll(_T, -1, axis=0) - _T
    normals = edges[:, ::-1] * [-1, 1]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # Directed initializer resolves pi. Refine with robust point-to-edge
    # residuals, so one bright corner cannot set the entire bounding box.
    for _ in range(6):
        axes = np.stack((direction(yaw), direction(yaw + pi / 2)))
        local = (contour - center) @ axes.T
        offset = local[:, None] / scale - _T
        t = np.clip((offset * edges).sum(2) / (edges**2).sum(1), 0, 1)
        distances = np.linalg.norm(offset - t[..., None] * edges, axis=2)
        nearest = distances.argmin(1)
        n = normals[nearest]
        span = (n * _T[nearest]).sum(1)
        residual = (local * n).sum(1) - scale * span
        rot = local[:, 0] * n[:, 1] - local[:, 1] * n[:, 0]
        jac = np.column_stack((n, rot, span))
        weights = 1 / np.sqrt(1 + (distances.min(1) / 0.003) ** 2)
        step = np.linalg.lstsq(jac * weights[:, None], residual * weights, rcond=None)[
            0
        ]
        center += step[:2] @ axes
        yaw += np.clip(step[2], -0.12, 0.12)
        scale = np.clip(scale + step[3], 0.77, 1.31)
    u, v = (
        (points - center)
        @ np.stack((direction(yaw), direction(yaw + pi / 2))).T
        / scale
    ).T
    support = min(np.mean((u > 0.013) & (s * v > 0.013)) for s in (-1, 1))
    if (support < 0.025 and clipped_seed is None) or np.mean(u < -0.014) < 0.05:
        return
    inside = (abs(u) < 0.038) & (abs(v) < 0.031) & ((u > 0.014) | (abs(v) < 0.012))
    score = inside.mean() - 65 * np.minimum(distances.min(1), 0.012).mean()
    score -= 0.32 * abs(scale - 1)
    if score > 0.51:
        return score, center, yaw % (2 * pi), points


def _top_face(c, roi, x, y, foreground):
    """Fit the height whose projected side walls explain the silhouette.

    A top pixel at height h and its footprint share XY. Project that XY
    back onto the table, sweeping the top outline toward the camera. Only
    the newly exposed pixels count, including at the two concave corners.
    """
    rgb = c.rgb[y : y + roi.shape[0], x : x + roi.shape[1]]
    value = rgb.max(2)
    peak = np.percentile(value[roi > 0], 85)
    top = np.uint8((roi > 0) & (value >= 0.83 * peak))
    color = np.uint8(np.median(rgb[top > 0], axis=0))
    hue = int(cv2.cvtColor(color[None, None], cv2.COLOR_RGB2HSV)[0, 0, 0])
    contours = cv2.findContours(top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    outline = max(contours, key=cv2.contourArea)
    if cv2.contourArea(outline) < 0.29 * roi.sum():
        return
    uv = outline[:, 0] + [x, y]
    heights = np.arange(0, 0.043, 0.001)
    xy = c.xy(uv[None], heights[:, None, None])
    bands = c.project(np.dstack((xy, np.full(xy.shape[:2], c.z))))
    pixels = np.rint(bands).astype(np.int32)
    x, y, w, h = cv2.boundingRect(pixels.reshape(-1, 2))
    if x < 0 or y < 0 or y + h > c.rgb.shape[0] or x + w > c.rgb.shape[1]:
        return
    # Shading reduces value on the walls. Match their chromaticity to
    # the measured top, including the wrap at the red end of the hue wheel.
    hsv = cv2.cvtColor(c.rgb[y : y + h, x : x + w], cv2.COLOR_RGB2HSV)
    distance = cv2.absdiff(hsv[:, :, 0], hue)
    wall = ((distance <= 9) | (distance >= 171)) & (hsv[:, :, 1] > 90)
    wall &= foreground[y : y + h, x : x + w]
    pixels -= [x, y]
    face = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face, [pixels[0]], 1)
    swept = face.copy()
    scores = []
    for polygon in pixels:
        cv2.fillPoly(swept, [polygon], 1)
        side = swept - face
        # Maximizing covered wall minus covered background minimizes
        # symmetric difference with the observed silhouette.
        scores.append(2 * np.count_nonzero(side & wall) - int(side.sum()))
    k = int(np.argmax(scores))
    if heights[k] < 0.006 or scores[k] < 0.08 * face.sum():
        return
    j, i = np.nonzero(face)
    # A one-pixel step in the swept mask can move the discrete maximum
    # several mm. Interpolate the peak before projecting the measured face.
    weights = np.maximum(np.array(scores) - scores[k] + 0.10 * face.sum(), 0)
    height = np.average(heights, weights=weights)
    points = c.xy(np.stack([x + i, y + j], 1), height)
    contour = c.xy(uv, height)
    fit = _fit_t(points, contour)
    if fit is None and 0.0011 < cv2.contourArea(xy[k].astype("f")) < 0.00185:
        seed = _clipped_t_seed(points, t_pose(points)[1])
        if seed is not None:
            fit = _fit_t(points, contour, seed)
    return fit, height


def _chroma(rgb):
    residual = rgb - np.mean(rgb)
    return residual / max(1, np.linalg.norm(residual))


def t_object(c, pad=False, prior=None, table=None, heights=None, appearance=None):
    valid, dev, threshold = _table(c) if table is None else table
    foreground = dev > threshold
    masks = _t_masks(c, pad, foreground)

    # A similarly colored randomized surface may be within the global noise
    # threshold of the object. Retry with a lower Lab floor only when
    # regular segmentation cannot produce a supported directed template.
    def primary():
        yield from masks
        if best is None:
            loose = dev > max(3.5, 0.35 * threshold)
            _, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
            if pad:
                # The arm mask can be empty or mostly shadow. Retry the
                # raw decal under a strong cast without the gain estimate.
                yield foreground & (s < 180) & (v > 60) & (v < 210)
                yield next(_t_masks(c, True, loose))
            else:
                # A saturated face can lie inside the fitted floor's
                # noise band. Use hue alone before admitting dark walls.
                yield from _t_masks(c, False, valid)
                yield loose & (s > 90) & (v > 85)
        if best is None and pad:
            # The decal can have the same mean gray as a textured table.
            # Its interior is smoother, even with a lighting gradient.
            gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
            kernel = np.ones((3, 3), np.uint8)
            grain = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
            smooth = (grain <= 3) & (np.ptp(c.rgb, axis=2) < 32)
            yield cv2.dilate(np.uint8(smooth & (gray > 57) & (gray < 218)), kernel) > 0

    def candidates():
        for mask in primary():
            yield mask, False
        if best is None and pad:
            # Never re-rank a supported decal using a broader color mask.
            for mask in _matte_masks(c, valid):
                yield mask, True

    if not pad:
        valid = cv2.dilate(np.uint8(valid), np.ones((25, 25), np.uint8)) > 0
    best = best_height = None
    seen = set()
    z = 0.0 if pad else 0.010
    # During a turn the stem can sweep outside the initial search area.
    # Allow a wider workspace only when reacquiring a known block.
    tracking = not pad and prior is not None and appearance is not None
    near = -0.335 if tracking else -0.275
    for rank, (mask, fallback) in enumerate(candidates()):
        for a in components(c, mask & valid, z, 65, 3):
            if not (
                0.026 < a.w < 0.090
                and 0.041 < a.l < 0.111
                and 0.38 < a.solid < 0.93
                and abs(a.xy[0]) < 0.43
                and near < a.xy[1] < 0.145
            ):
                continue
            key = a.contour.tobytes()
            if key in seen:
                continue
            x, y, w, h = cv2.boundingRect(a.contour)
            roi = np.zeros((h, w), np.uint8)
            cv2.drawContours(roi, [a.contour - np.int32([x, y])], -1, 1, -1)
            core = cv2.erode(roi, np.ones((5, 5), np.uint8)) > 0
            colors = c.rgb[y : y + h, x : x + w][core]
            # Closing the dim rim of the raised block can manufacture a
            # full T around a bright, saturated face (yellow brick). Check
            # for a hollow mask before marking the contour as seen.
            if (
                pad
                and len(colors)
                and mask[y : y + h, x : x + w][roi > 0].mean() < 0.5
                and np.median(np.ptp(colors, axis=1)) > 100
                and np.percentile(colors.max(1), 75) > 215
            ):
                continue
            seen.add(key)
            j, i = np.nonzero(roi)
            similarity = 0.0
            if not pad:
                # Test the interior independently of the thresholded rim.
                # A tinted decal can itself be a saturated T (orange light).
                if len(colors) < 20:
                    continue
                color = np.median(colors, axis=0)
                if np.median(np.max(abs(colors - color), axis=1)) > 34:
                    continue
                if appearance is not None:
                    similarity = _chroma(color) @ appearance
                    if similarity < 0.87:
                        continue
            points = c.xy(np.stack([x + i, y + j], 1), z)
            fit = _fit_t(points, c.xy(a.contour[:, 0], z))
            raised = None if pad else _top_face(c, roi, x, y, foreground)
            face = raised[0] if raised else None
            if face and (fit is None or face[0] > fit[0] - 0.03):
                fit = face
            if fit is None:
                continue
            score, center, yaw, points = fit
            # Require strong geometric support in the peripheral clutter.
            tracked = (
                prior is not None
                and similarity > 0.97
                and np.linalg.norm(center - prior) < 0.075
            )
            if (
                not tracked
                and (abs(center[0]) > 0.30 or center[1] > 0.05)
                and score < 0.68
            ):
                continue
            if pad:
                # A tuft of grass can tie the decal on shape. Use texture
                # only to break close calls in the primary search.
                spread = np.inf
                if len(colors):
                    spread = np.median(abs(colors - np.median(colors, axis=0)).max(1))
                if fallback and (score < 0.74 or spread > 14):
                    continue
                if spread > 14:
                    score -= 0.18
            if (
                not pad
                and fit is not face
                and color.max() < 200
                and np.ptp(color) < 130
            ):
                continue
            if fit is face:
                # Prefer verified height over a clean crop of just the
                # same bright surface projected at silhouette mid-height.
                score += 0.065
            else:
                # Hue bins are peers. Their ordering carries no information.
                score -= 0.017 * (rank if pad else 1) + 0.24 * abs(a.solid - 0.69)
            if prior is not None:
                gap = np.linalg.norm(center - prior)
                # A glancing push can move the T far from the intended
                # contact. Widen the gate only for a matching, well-fit face.
                limit = 0.25 if score > 0.72 and similarity > 0.97 else 0.16
                if gap > (0.012 if pad else limit):
                    continue
                score -= gap * 2
            if best is None or score > best[0]:
                best = score, center, yaw, points
                best_height = raised[1] if fit is face else None
    if best:
        _, center, yaw, points = best
        if heights is not None and best_height is not None:
            # The block height is invariant. Reproject the winning surface
            # using the accumulated height to reduce frame-to-frame jitter.
            heights.append(best_height)
            scale = (c.org[2] - c.z - np.median(heights)) / (
                c.org[2] - c.z - best_height
            )
            origin = c.org[:2]
            center = origin + scale * (center - origin)
            points = origin + scale * (points - origin)
        return center, yaw, points


def _partial_pad(c, obj, table):
    """Recover a pad already obscured in the very first clear view.

    Score the visible part of each directed template, with the projected
    block excluded from both the foreground and the missing-area penalty.
    """
    valid, dev, threshold = table
    foreground = dev > threshold
    gray = next(_t_masks(c, True, foreground))
    # Include the darker sides in the occlusion mask as well as the top.
    _, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    block = foreground & (s > 90) & (v > 85)
    step = 0.0015
    y, x = np.mgrid[-75:76, -75:76]
    uv = c.project(
        np.dstack((obj[0][0] + x * step, obj[0][1] + y * step, np.full(x.shape, c.z)))
    ).astype("f")
    visible = cv2.remap(np.float32(valid & ~block), uv, None, cv2.INTER_NEAREST)
    observed = cv2.remap(np.float32(gray), uv, None, cv2.INTER_NEAREST) * visible
    area = observed.sum()
    if not 135 < area < 1450:
        return
    y, x = np.mgrid[-31:32, -31:32] * step
    best = None
    for angle in np.deg2rad(np.arange(0, 360, 2)):
        co, si = direction(angle)
        u, v = x * co + y * si, abs(y * co - x * si)
        shape = np.float32(
            (abs(u) <= 0.036) & (v <= 0.029) & ((u > 0.016) | (v <= 0.010))
        )
        match = cv2.matchTemplate(observed, shape, cv2.TM_CCORR)
        exposed = cv2.matchTemplate(visible, shape, cv2.TM_CCORR)
        score = 2 * match / (area + exposed)
        _, peak, _, xy = cv2.minMaxLoc(score)
        if peak > 0.80 and (best is None or peak > best[0]):
            center = obj[0] + (np.array(xy) - (score.shape[0] - 1) / 2) * step
            best = peak, center, angle
    if best:
        return best[1:]


def _mass(obj):
    return obj[0] + 0.009 * direction(obj[1])


def _t_iou(obj, goal):
    """Intersect stem and crossbar separately, in the table plane."""
    axes = np.stack([direction(goal[1]), direction(goal[1] + pi / 2)])

    def parts(pose):
        theta = pose[1] - goal[1]
        rotation = np.stack([direction(theta), direction(theta + pi / 2)])
        local = (pose[0] - goal[0]) @ axes.T + _T @ rotation
        # Keep collinear edges exactly parallel in OpenCV's float32 clipper.
        xy = np.float32(np.round(local * 1000, 3))
        return xy[[0, 1, 6, 7]], xy[[2, 3, 4, 5]]

    block, pad = parts(obj), parts(goal)
    area = sum(cv2.contourArea(rect) for rect in pad)
    overlap = sum(cv2.intersectConvexConvex(a, b)[0] for a in block for b in pad)
    return overlap / (2 * area - overlap)


# Leave a margin for pose noise at the physical alignment tolerance.
_YAW_TOL = np.deg2rad(2.0)
_XY_TOL = 0.0022
_FINE_RANGE = 0.025


def _turn(obj, goal):
    center, yaw, _ = obj
    goal_yaw = goal[1]
    err = unwrap(goal_yaw, yaw) - yaw
    axis, normal = direction(yaw), direction(yaw + pi / 2)
    delta = _mass(goal) - _mass(obj)
    x, y = delta @ axis, delta @ normal
    offset = goal[0] - center
    if np.linalg.norm(offset) < _FINE_RANGE and _axial_tap(
        offset @ axis, offset @ normal, err
    ):
        return 0.0
    # A long side push on the narrow stem is unstable. Turn to face
    # the travel direction, drive through the mass, then finish yaw.
    # Plan between the two pivots so the final turn lands on the pad.
    gap = goal[0] + 0.025 * direction(goal_yaw) - center - 0.025 * axis
    if np.linalg.norm(gap) > 0.105 and abs(y) > 0.057:
        angle = atan2(gap[1], gap[0])
        err = unwrap(angle, yaw, pi) - yaw
    elif abs(x) >= 0.065 and abs(x) >= abs(y):
        return 0.0
    return np.clip(err, -1.50, 1.50) if abs(err) >= _YAW_TOL else 0.0


def _axial_tap(x, y, err):
    # A slightly off-center push along the stem can correct both errors.
    # Require the contact to stay inside the shorter end of the face.
    margin = 0.006 if x > 0 else 0.021
    return (
        abs(x) > max(0.004, abs(y))
        and _YAW_TOL <= abs(err) < 0.16
        and 0.024**2 * abs(err) < margin * abs(x)
    )


def _gray_gap(c, obj, goal, tint=None):
    """Look for exposed pad inside its fixed outline, beyond the footprint.

    A raised top can obscure the far edge even when the base is misaligned.
    Only use positive evidence from the visible part of the decal.
    """

    def outline(pose):
        center, yaw = pose[:2]
        axes = np.stack((direction(yaw), direction(yaw + pi / 2)))
        xy = center + _T @ axes
        uv = np.rint(c.project(np.c_[xy, np.full(len(xy), c.z)])).astype(np.int32)
        mask = np.zeros(c.rgb.shape[:2], np.uint8)
        cv2.fillPoly(mask, [uv], 1)
        return mask

    pad = outline(goal)
    footprint = outline(obj)
    exposed = (pad > 0) & (footprint == 0)
    rgb = c.rgb[exposed]
    gray = (np.ptp(rgb, axis=1) < 36) & (rgb.min(1) > 55) & (rgb.max(1) < 224)
    if tint is not None:
        gray |= np.max(abs(rgb - tint), axis=1) < 24
    threshold = 0.022 * pad.sum()
    if gray.sum() <= threshold:
        return False
    # Ignore isolated single-pixel raster fringes. Keep connected strips
    # even when dilating the estimated footprint would hide most of them.
    strip = np.zeros_like(pad)
    strip[exposed] = gray
    beyond = strip & (1 - cv2.dilate(footprint, np.ones((3, 3), np.uint8)))
    if beyond.sum() > threshold:
        return True
    centers = c.project(np.array([[*pose[0], c.z] for pose in (obj, goal)]))
    if np.linalg.norm(centers[0] - centers[1]) < 0.8:
        return False
    areas = cv2.connectedComponentsWithStats(strip)[2][1:, cv2.CC_STAT_AREA]
    return np.any(areas > threshold)


def push_segment(obj, goal, retry=0, turn=None, radius=0.011, fine=False):
    """First and last contact and initial jaw bearing for one stroke.

    Use a face normal through the center of friction. A diagonal ray from
    behind the mass can catch a wing first and rotate the block instead.
    """
    center, yaw, _ = obj
    axis, normal = direction(yaw), direction(yaw + pi / 2)
    delta = _mass(goal) - _mass(obj)
    err = unwrap(goal[1], yaw) - yaw
    gap = np.linalg.norm(goal[0] - center)
    # 'fine' forces a correction for a visible sliver even within tolerance.
    if not fine and gap < _XY_TOL and abs(err) < _YAW_TOL:
        return
    micro = gap < _FINE_RANGE
    radius = max(0.006, radius - min(retry, 2) * 0.002)
    if micro:
        delta = goal[0] - center
    x, y = delta @ axis, delta @ normal
    if turn is None:
        turn = _turn(obj, goal)
    if turn:
        # The free stem is clear of both wings. Move tangentially, then
        # follow the rotating face instead of continuing through empty air.
        sign = np.sign(turn)
        d = -sign * normal
        # Near the pad tap the distal stem, 41 mm behind the mass.
        # Under uniform pressure the pivot lies rho^2 / lever ahead of it.
        lever = 0.041 if micro else 0.033
        start = _mass(obj) - lever * axis - (0.009 + radius) * d
        pivot = _mass(obj) + (0.024**2 / lever if micro else 0.016) * axis
        ray = start - pivot
        end = pivot + np.cos(turn) * ray + np.sin(turn) * ray[::-1] * [-1, 1]
        return start, end, yaw
    if abs(x) >= abs(y):
        d = np.sign(x) * axis
        start = center - (0.035 + radius) * d
        if micro and _axial_tap(x, y, err):
            # Torque / force = -lateral offset. Rho is the radius of
            # gyration used for the distal-stem turn above.
            start -= (0.024**2 * err / x) * normal
        travel = abs(x)
    else:
        d = np.sign(y) * normal
        # Keep the closed fingers just inside the reentrant corner.
        offset = min(0.009, 0.017 - radius) if micro else 0.006
        start = center + offset * axis - (0.009 + radius) * d
        travel = abs(y)
    # Leaving 35% of each component often costs two extra round trips.
    # Dampen the last millimetres where contact error dominates.
    gain = (0.92 if travel > 0.004 else 0.80) if micro else 0.86
    travel = min(0.135, gain * travel)
    return start, start + travel * d, atan2(d[1], d[0]) + pi / 2


def _cost(agent, steps):
    hold = agent.hold.copy()
    return sum(1 for step in steps for _ in interpolate(hold, step))


def _push_path(agent, side, start, end, jaw, turn, micro=False, wrist_offset=0):
    if turn:
        d = -np.sign(turn) * direction(jaw + pi / 2)
        # Circular arc through the two contacts. The pivot includes the
        # translation induced by a one-sided torque on the tabletop.
        delta = end - start
        pivot = (start + end) / 2 + delta[::-1] * [-1, 1] / (2 * np.tan(turn / 2))
        ray = start - pivot
        spacing = 0.27 if micro else 0.32
        angles = np.linspace(0, turn, 1 + int(np.ceil(abs(turn) / spacing)))
        points = [
            (pivot + np.cos(t) * ray + np.sin(t) * ray[::-1] * [-1, 1], jaw + t)
            for t in angles
        ]
        out = -np.sign(turn) * direction(jaw + turn + pi / 2)
    else:
        d = out = direction(jaw - pi / 2)
        spacing = 0.019 if micro else 0.023
        count = 1 + int(np.ceil(np.linalg.norm(end - start) / spacing))
        points = [(p, jaw) for p in np.linspace(start, end, max(2, count))]
    approach = start - (0.009 if micro else 0.016) * d
    retreat = end - 0.012 * out
    path = []
    prev = agent.joints(side)
    previous_xy = approach
    # Tip extends ~7 mm past the nominal IK point. Keep the closed pair
    # below the top face but clear of the table. Separate before lifting.
    for label, p, z, angle in [
        ("clear T", approach, 0.094, jaw),
        ("approach T", approach, 0.014, jaw),
        *(("push", p, 0.014, a) for p, a in points),
        ("back away", retreat, 0.014, jaw + turn),
        ("clear T", retreat, 0.094, jaw + turn),
    ]:
        q = down(agent.camera, side, p, z, angle + wrist_offset, prev)
        if q is None or (path and abs(q[-1] - prev[-1]) > 1.1):
            return
        speed = 0.18 if z > 0.07 else (0.075 if label == "approach T" else 0.062)
        minimum = (
            2 if label == "back away" or (label == "push" and len(points) == 2) else 3
        )
        if (
            label == "push"
            and abs(turn) < 0.55
            and (micro or np.linalg.norm(end - start) < 0.065)
        ):
            # Limit impact speed both at first contact and over the nudge.
            length = np.linalg.norm(p - previous_xy)
            minimum = max(3, int(np.ceil(length / 0.003 - 1e-6)))
            speed = 0.04
        path.append(move(label, side, q, 0, speed, minimum=minimum))
        previous_xy = p
        prev = q
    return path


def _observe_push(path, side):
    # Swing the raised tool outboard without unwinding every joint. This
    # leaves room for several more observation/contact cycles near the pad.
    q = path[-1].goals[side][0].copy()
    q[0] += 0.49 if side == "left" else -0.49
    # The observation barrier adds at least one more stationary frame.
    return move("inspect T", side, q, 0, 0.165, stay=1)


def _stroke(agent, obj, goal, stalled, radius, tint):
    """Try a shorter stroke if the full arc meets a joint or time limit."""
    gap = np.linalg.norm(goal[0] - obj[0])
    turn = _turn(obj, goal)
    settling = gap < _XY_TOL and not turn
    fine = settling and _gray_gap(agent.camera, obj, goal, tint)
    # A complete stored outline also covers the hidden far edge. Allow
    # another gentle tap after subpixel motion, without a 2 mm deeper bite.
    if settling and stalled < 2 and _t_iou(obj, goal) < 0.95:
        fine |= len(goal) > 2 and goal[2] is not None and gap > 0.0006
        err = unwrap(goal[1], obj[1]) - obj[1]
        if fine and abs(err) > np.deg2rad(1.25):
            turn = err
    if settling and fine and not stalled:
        # A subpixel overestimate of finger radius can consume most of
        # the final tap. Back off that estimate toward nominal by at most
        # a quarter millimetre, without increasing the stall correction.
        radius -= np.clip(radius - 0.011, 0, 0.00025)
    for scale in (1.0, 0.5, 0.25):
        angle = turn * scale
        segment = push_segment(
            obj, goal, 0 if settling else stalled, angle, radius, fine
        )
        if segment is None:
            return
        start, end, jaw = segment
        if not angle:
            end = start + scale * (end - start)
        choices = arms(agent.camera, start, end)
        if stalled >= 3:
            choices.reverse()
        for side in choices:
            path = _push_path(agent, side, start, end, jaw, angle, gap < _FINE_RANGE)
            if path is None and angle:
                # A turn can cross a wrist limit even with a reachable
                # fingertip arc. Reorient the closed pair on the same arc.
                path = _push_path(
                    agent, side, start, end, jaw, angle, gap < _FINE_RANGE, pi / 2
                )
            if path is None:
                continue
            if gap < 0.18:
                view = _observe_push(path, side)
            else:
                view = clear_view(agent)
                view.speed = 0.18
            path.append(view)
            if agent.frames + _cost(agent, path + [reset(agent)]) + 8 <= 592:
                return path, angle, end - start


def push(agent):
    heights = []
    # The initial open-arm pose can mask a wing or bias the lighting
    # estimate. Try the other stationary view before abandoning the task.
    for attempt in range(2):
        if attempt:
            yield reset(agent)
            yield None
        table = _table(agent.camera)
        obj = t_object(agent.camera, table=table, heights=heights)
        if obj is None:
            continue
        goal = t_object(agent.camera, True, table=table)
        if goal is None:
            goal = _partial_pad(agent.camera, obj, table)
        if goal is not None:
            break
    else:
        return
    tint = None
    if len(goal) > 2:
        # Remember a colored cast while the whole pad is still visible.
        # The last few exposed pixels are too few to re-estimate it.
        c = agent.camera
        xy = goal[2]
        uv = c.project(np.c_[xy, np.full(len(xy), c.z)])
        x, y = np.rint(uv).astype(int).T
        color = np.median(c.rgb[y, x], axis=0)
        if np.ptp(color) >= 36:
            tint = color
    # Track the color at the junction, away from both the wall and decal.
    c = agent.camera
    junction = obj[0] + 0.017 * direction(obj[1])
    x, y = np.rint(
        c.project(np.r_[junction, c.z + (np.median(heights) if heights else 0.01)])
    ).astype(int)
    appearance = _chroma(np.median(c.rgb[y - 2 : y + 3, x - 2 : x + 3], axis=(0, 1)))
    yield from _push_servo(agent, obj, goal, heights, tint, appearance)


def _push_servo(agent, obj, goal, heights, tint=None, appearance=None):
    # Freeze the pad while it is unobstructed. Always reobserve the block
    # after withdrawing, including after an unsuccessful first contact.
    stalled = 0
    # The contour fit permits scale changes, whereas push_segment uses a
    # nominal template. The extra reach at the ends is much larger than
    # at the sides. Do not transfer an axial correction to a side tap.
    length = np.ptp(obj[2] @ direction(obj[1]))
    extra = np.clip((length - 0.070) / 2, 0, 0.006)
    radii = [0.011 + extra * 9 / 35, 0.011 + extra]
    while agent.frames < 592:
        delta = goal[0] - obj[0]
        if np.linalg.norm(delta) >= _FINE_RANGE:
            delta = _mass(goal) - _mass(obj)
        axial = not _turn(obj, goal) and abs(delta @ direction(obj[1])) >= abs(
            delta @ direction(obj[1] + pi / 2)
        )
        index = int(axial)
        radius = radii[index]
        stroke = _stroke(agent, obj, goal, stalled, radius, tint)
        if stroke is None:
            return
        path, turn, travel = stroke
        error = (goal[0] - obj[0]) * 1000
        yaw_error = np.rad2deg(unwrap(goal[1], obj[1]) - obj[1])
        trace = (
            f" gap={error[0]:.1f},{error[1]:.1f} yaw={yaw_error:.1f}"
            f" angle={np.rad2deg(obj[1]):.1f} r={radius * 1000:.1f}"
            f" turn={np.rad2deg(turn):.1f} move={np.linalg.norm(travel) * 1000:.1f}"
            f" h={np.median(heights) * 1000 if heights else 0:.1f}/{len(heights)}"
            f" span={np.ptp(obj[2] @ direction(obj[1])) * 1000:.1f}"
            f" pos={obj[0][0] * 1000:.1f},{obj[0][1] * 1000:.1f}"
        )
        for step in path:
            step.label += trace
        yield from path
        yield None
        prior = obj[0] + (0 if turn else travel)
        fresh = t_object(
            agent.camera, prior=prior, heights=heights, appearance=appearance
        )
        # A parked wrist can still hide a wing. Try both open-arm views
        # before giving up visual contact. Never push a stale position.
        for view in (clear_view(agent), reset(agent)):
            if (
                fresh is not None
                or agent.frames + _cost(agent, [view, reset(agent)]) + 8 > 592
            ):
                break
            yield view
            yield None
            fresh = t_object(
                agent.camera, prior=prior, heights=heights, appearance=appearance
            )
        if fresh is None:
            return
        rotation = unwrap(fresh[1], obj[1]) - obj[1]
        motion = np.hypot(np.linalg.norm(fresh[0] - obj[0]), 0.035 * rotation)
        # Estimate the closed fingers' effective contact offset from a
        # measured straight stroke. A smaller fingertip leaves a constant
        # shortfall, even on a short final nudge. Ignore glancing blows.
        if not turn and not stalled and motion > 0.0015 and np.linalg.norm(travel) > 0:
            d = travel / np.linalg.norm(travel)
            miss = fresh[0] - prior
            if abs(rotation) < 0.12 and np.linalg.norm(miss) < 0.009:
                radii[index] = np.clip(radius + 0.6 * (miss @ d), 0.008, 0.016)
        micro = np.linalg.norm(goal[0] - obj[0]) < _FINE_RANGE
        stalled = stalled + 1 if motion < (0.00065 if micro else 0.0015) else 0
        obj = fresh


def _wrinkles(c, bare, core, lab, dev, threshold):
    """Recover low-contrast folds when the shirt and tabletop share a hue."""
    if not bare[::4, ::4].any():
        return False
    hsv = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV)
    h, s, _ = np.median(hsv[core], axis=0)
    wood_h = np.median(hsv[::4, ::4, 0][bare[::4, ::4]])
    if min(abs(h - wood_h), 180 - abs(h - wood_h)) > 14:
        return False
    # Compare local luminance and chromatic variance to bare table grain.
    # Glossy prints can alternate between highlight and dark folds within
    # a single patch, far from the median chroma of the flat torso.
    mean = cv2.blur(lab, (7, 7))
    energy = (cv2.blur(lab**2, (7, 7)) - mean**2).sum(2)
    floor = np.percentile(energy[bare], 70)
    if np.percentile(energy[core], 75) < max(36, floor):
        return False
    hue = abs(hsv[..., 0].astype("f") - h)
    similar = (np.minimum(hue, 180 - hue) < 12) & (
        abs(hsv[..., 1].astype("f") - s) < 52
    )
    # An isolated high-contrast boundary (notably a black finger on
    # wood) also has high energy. Require an extended patch of texture
    # before letting it change the cuff axis or the torso silhouette.
    texture = similar & (energy > max(42, 1.45 * floor))
    # Low-contrast wrinkles need a broad patch. At a distinct print edge,
    # allow patches with a shifted hue if the local color is still close.
    dense = cv2.blur(texture.astype("f"), (11, 11)) > 0.73
    chroma = np.median(lab[core, 1:], axis=0)
    related = np.linalg.norm(mean[..., 1:] - chroma, axis=2) < 23
    print_edge = related & (dev > threshold) & (energy > max(64, 2 * floor))
    return (dense & similar) | print_edge


def _fabric_region(c):
    """Separate printed fabric from textured tables using patch statistics."""
    valid = _box(c, 0.32, -0.365, 0.11) & (c.robot_mask_head() == 0)
    torso = valid & _box(c, 0.052, -0.16, -0.066)
    # Sample the table on either side of the garment, and just above it.
    bare = _box(c, 0.44, -0.32, 0.19) & ~_box(c, 0.325, -0.36, 0.095)
    bare &= c.robot_mask_head() == 0
    if not torso.any() or not bare.any():
        return
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    mean = cv2.blur(lab, (11, 11))
    std = np.sqrt(np.maximum(cv2.blur(lab**2, (11, 11)) - mean**2, 0))
    patches = np.dstack((mean, std))
    cloth = np.median(patches[torso], axis=0)
    floor = np.median(patches[bare], axis=0)
    noise = np.median(abs(patches[torso] - cloth), axis=0)
    scale = np.maximum(noise, [9, 4, 4, 6, 3, 3])
    # Weight channels by separation relative to within-fabric variation.
    delta = (cloth - floor) / scale
    if np.linalg.norm(delta) < 1:
        return
    projection = (patches - floor) @ (delta / scale)
    mask = valid & (projection > 0.60 * (delta @ delta))
    # Dark props can be farther along the same color axis as the print.
    mask &= np.linalg.norm((patches - cloth) / scale, axis=2) < 4.5
    kernel = np.ones((7, 7), np.uint8)
    clean = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    if filled[torso].mean() < 0.6:
        return
    return c.xy(np.argwhere(filled)[:, ::-1], 0.004)


def _cloth_points(c, extend=True):
    """Fill print holes and keep the large component over the work area."""
    valid, dev, threshold = _table(c, cloth=True)
    core = valid & _box(c, 0.050, -0.13, -0.045)
    if not core.any():
        return
    level = np.median(dev[core])
    # Reject deep shadows and exposed black gripper tips on bright garments.
    value = c.rgb.max(axis=2)
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    bare = valid & ~_box(c, 0.31, -0.255, 0.105)
    sample = bare if bare[::4, ::4].any() else valid
    # On a rotated garment one corner of a flared hem can fall below
    # the table sampling box. Extend only the segmentation region.
    if extend:
        valid = valid | (_box(c, 0.32, -0.36, -0.32) & (c.robot_mask_head() == 0))
    delta = lab[..., 1:] - np.median(lab[::4, ::4, 1:][sample[::4, ::4]], axis=0)
    color = np.median(delta[core], axis=0)
    bright = value > 0.38 * np.median(value[core])
    if np.linalg.norm(color) > 10:
        # Project toward the garment chroma, not merely away from the
        # table. This separates sleeve tips from attached arm shadows.
        print_mask = (dev > 26) & (value > np.median(value[core]))
        bright &= (delta @ color > 0.52 * (color @ color)) | print_mask

    def masks():
        # The fitted illumination field can absorb a pale sleeve where
        # the table has a specular highlight. Compare with fabric sampled
        # inside the torso, preserving the color step at the cuff even if
        # both materials are close to the predicted background.
        cloth = np.median(lab[core], axis=0)
        table = np.median(lab[::4, ::4][sample[::4, ::4]], axis=0)
        weight = np.array([0.46, 1, 1], dtype="f")
        contrast = np.linalg.norm((cloth - table) * weight)
        grain = cv2.morphologyEx(
            lab[..., 0], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
        )
        # Light fabric on warm wood can have almost identical chroma.
        # The global deviation mask also admits the dark cast shadow
        # beyond a cuff. Preserve the polarity of the luminance step.
        pale = cloth[0] > table[0] + 38 and np.linalg.norm(color) < 16
        if pale or (
            contrast > 18
            and level < 34
            and np.median(grain[core]) < max(16, np.median(grain[sample]))
        ):
            distance = np.linalg.norm((lab - cloth) * weight, axis=2)
            close = distance < min(13 if pale else 10, 0.41 * contrast)
            # Separate nearby props before closing over thin printed seams.
            close &= _box(c, 0.315, -0.36 if extend else -0.285, 0.125)
            yield (
                cv2.morphologyEx(
                    np.uint8(close), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
                )
                > 0
            )
        body = (dev > max(threshold, min(0.45 * level, 36))) & bright
        if level < 46:
            body |= _wrinkles(c, bare, core, lab, dev, threshold)
        yield body
        yield dev > threshold
        yield list(edge_maps(c.rgb))[1] > 0

    for mask in masks():
        pieces = []
        clean = cv2.morphologyEx(
            np.uint8(mask & valid), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for a in components(c, (clean > 0) & valid, 0.004, 2900, 5):
            if not (0.14 < a.l < 0.76 and 0.10 < a.w < 0.49 and a.solid > 0.31):
                continue
            contour = c.xy(a.contour[:, 0], 0.004)
            area = cv2.contourArea(contour.astype("f"))
            distance = np.linalg.norm(a.xy - [0, -0.085])
            if 0.016 < area < 0.168 and distance < 0.16:
                pieces.append((area / (1 + 6 * distance), a.contour))
        if pieces:
            contour = max(pieces, key=lambda p: p[0])[1]
            filled = np.zeros_like(valid, np.uint8)
            cv2.drawContours(filled, [contour], -1, 1, -1)
            y, x = np.nonzero(filled)
            return c.xy(np.column_stack((x, y)), 0.004)


def _ends(points, axis):
    """Find each sleeve's own longitudinal axis before insetting the pinch.

    A band parallel to the torso cuts off one corner of a diagonal cuff.
    Estimate the distal sleeve direction from its outer several centimetres,
    then take a short band across the full end seam.
    """
    along = points @ axis
    tips = []
    for sign in (-1, 1):
        outer = np.percentile(sign * along, 99.85)
        sleeve = points[sign * along > outer - 0.077]
        outward = sign * axis
        if len(sleeve) > 40:
            values, vectors = np.linalg.eigh(np.cov(sleeve.T))
            tangent = vectors[:, 1]
            if values[1] > 1.55 * values[0] and abs(tangent @ axis) > 0.33:
                # Clipping a drooping cuff at the outer band biases its
                # principal axis downward. Blend back toward the span
                # instead of selecting just one corner of the end seam.
                tangent *= np.sign(tangent @ outward)
                outward = tangent + max(0, 0.65 - tangent @ outward) * 2 * outward
                outward /= np.linalg.norm(outward)
        u = sleeve @ outward
        band = sleeve[u > np.percentile(u, 99.6) - 0.024]
        tips.append(np.mean(band, axis=0))
    return np.array(tips)


def _folded_torso(points, axis, center):
    """Measure both hem corners and the shoulder line in the cuff frame."""
    up = axis[::-1] * [-1, 1]
    x, y = (points - center) @ axis, (points - center) @ up
    core = y[abs(x) < 0.062]
    if len(core) < 100:
        return
    bottom, top = np.percentile(core, [0.6, 99.4])
    if not 0.135 < top - bottom < 0.405:
        return
    # Use the continuous run containing the midline, ignoring any separate
    # sleeve on the same scan line. Estimate the torso width near the hem.
    spans = []
    for depth in np.arange(0.012, 0.064, 0.006):
        band = np.sort(x[(abs(x) < 0.165) & (abs(y - bottom - depth) < 0.004)])
        for run in np.split(band, np.where(np.diff(band) > 0.008)[0] + 1):
            if len(run) > 20 and run[0] < 0 < run[-1] and 0.112 < np.ptp(run) < 0.307:
                spans.append([run[0], run[-1]])
    if not spans:
        return
    left, right = np.median(spans, axis=0)
    mid = (left + right) / 2
    half = min(0.108, (right - left) / 2 - 0.014)
    # Center the landing on the neckline. The shoulder width can be biased
    # by a partially tucked sleeve, so limit how far it shifts the hem.
    collar = x[(abs(x - mid) < 0.105) & (y > top - 0.027)]
    if len(collar) < 25:
        return
    neck = mid + np.clip(np.mean(np.percentile(collar, [1, 99])) - mid, -0.031, 0.031)
    hem, shoulders = [], []
    for sign in (-1, 1):
        u = mid + sign * half
        strip = y[abs(x - u) < 0.007]
        if len(strip) < 20:
            return
        low = np.percentile(strip, 0.5)
        if not 0.11 < top - low < 0.42:
            return
        # Sample the local boundary independently for a sloped or puckered
        # edge. Keep the outer finger beyond the hem during closure.
        if not np.any(abs(strip - low - 0.013) < 0.005):
            return
        hem.append(center + u * axis + (low + 0.013) * up)
        v = neck + sign * half
        seam = y[abs(x - v) < 0.009]
        if len(seam) < 15:
            return
        high = np.clip(np.percentile(seam, 99.5), top - 0.039, top + 0.014)
        shoulders.append(center + v * axis + high * up)
    return np.array(hem), np.array(shoulders)


def _hem_fold(points, axis, hem, shoulders):
    """Grasp near both corners and preserve the measured span throughout."""
    up = axis[::-1] * [-1, 1]
    mid = hem.mean(0)
    neck_x = (shoulders.mean(0) - mid) @ axis
    # Undo the side inset of _folded_torso. A 15% margin on each side
    # keeps the jaws on fabric even when a corner is slightly curled.
    half = 0.35 * ((hem[1] - hem[0]) @ axis + 0.028)
    x, y = (points - mid) @ axis, (points - mid) @ up
    picks, drops = [], []
    for u in (-half, half):
        strip = y[abs(x - u) < 0.006]
        if len(strip) < 30:
            return
        bottom = np.percentile(strip, 0.5)
        # Reserve a little over 25 mm at each *local* hem. A detached
        # sleeve or shadow below it must not determine the grasp.
        inset = 0.027
        if not np.any(abs(strip - bottom - inset) < 0.004):
            return
        picks.append(mid + u * axis + (bottom + inset) * up)
        # A flared hem can extend beyond the shoulder. Measure the line
        # just inside it, avoiding both the sleeve bulge and the neckline.
        seam = y[abs(x - neck_x - 0.76 * u) < 0.008]
        if len(seam) < 30:
            return
        top = np.percentile(seam, 99.5)
        drops.append(mid + (neck_x + u) * axis + top * up)
    if np.min((np.array(drops) - picks) @ up) < 0.10:
        return
    return np.array(picks), np.array(drops)


def garment(c, points=None):
    if points is None:
        points = _cloth_points(c)
    if points is None:
        return
    # The two cuff tips span the diameter even for a tilted garment.
    hull = cv2.convexHull(points.astype("f"))[:, 0].astype(float)
    span = hull[:, None] - hull
    axis = span.reshape(-1, 2)[np.argmax((span**2).sum(2))]
    if np.linalg.norm(axis) < 0.28:
        return
    axis /= np.linalg.norm(axis)
    for _ in range(2):
        cuffs = _ends(points, axis)
        axis = cuffs[1] - cuffs[0]
        if np.linalg.norm(axis) < 0.25:
            return
        axis /= np.linalg.norm(axis)
    center = cuffs.mean(0)
    up = axis[::-1] * [-1, 1]
    # At the shoulders the fabric is continuous from sleeve to torso.
    # At the hem there are gaps on either side, below the underarms.
    x, y = (points - center) @ axis, (points - center) @ up
    core = y[abs(x) < 0.06]
    if len(core) < 100:
        return
    lo, hi = np.percentile(core, [1, 99])
    # For drooping sleeves the inner forearm is closer to the shoulder
    # than the cuff. A fixed-width band can instead sample the distal end
    # of a small shirt, or the flared bottom of a wide jacket.
    reach = abs(x) / (np.linalg.norm(cuffs[1] - cuffs[0]) / 2)
    forearms = y[(reach > 0.62) & (reach < 0.80)]
    slope = np.median(forearms) if len(forearms) else 0
    mid = (lo + hi) / 2
    if abs(slope) > 0.02 and slope * mid > 0:
        flipped = slope < 0
    else:
        wings = y[(abs(x) > 0.105) & (abs(x) < 0.15)]
        flipped = np.median(wings) < mid if len(wings) else axis[0] < 0
    if flipped:
        axis, up, cuffs = -axis, -up, cuffs[::-1]
    torso = _folded_torso(points, axis, center)
    # A flared hem can bias the wing vote. The paired arc requires a
    # forward fold, so check the other hypothesis before moving a cuff.
    if up[1] < 0 and (torso is None or np.any(torso[1][:, 1] <= torso[0][:, 1])):
        axis, up, cuffs = -axis, -up, cuffs[::-1]
        torso = _folded_torso(points, axis, center)
    if torso is None:
        return
    hem, shoulders = torso
    # Aim inside the opposite underarm, leaving room for the cuff width.
    collar = shoulders.mean(0)
    height = (collar - hem.mean(0)) @ up
    targets = collar + 0.74 * (shoulders[::-1] - collar) - 0.24 * height * up
    return cuffs, targets, hem, shoulders


def _release_clearance(c, side, dst, z, jaw, q, opening):
    """Keep the lower opening finger from raking a folded cuff back out."""
    lift = 0.0
    # Raising the wrist can itself increase the tilt at full reach.
    # Recheck the projected finger envelope from Camera._fingers.
    for _ in range(2):
        _, r = chain(q, c.robot[side])[-1]
        low = z + lift - abs(r[2]) @ [0.007, 0.044 * opening + 0.010, 0.012]
        if low >= 0.0039:
            break
        extra = 0.004 - low
        raised = down(c, side, dst, z + lift + extra, jaw, q)
        if raised is None:
            break
        lift += extra
        q = raised
    return q, lift


def fold_arc(agent, sides, sources, dests):
    previous = {s: agent.joints(s) for s in sides}
    steps = []
    paired = len(sides) == 2
    opening = 0.46 if paired else 0.55
    span = np.mean(np.linalg.norm(dests - sources, axis=1))
    # Finger pads extend about 7 mm below the nominal tip. Keep enough
    # opening to straddle the seam as the pads meet the table.
    if paired:
        if np.any(dests[:, 1] <= sources[:, 1]):
            return
        # Lift vertically until the edge is free. Both jaws then follow
        # the changing normal of the hem through to the shoulder seam.
        arc = [
            ("hover", 0, 0.094, 0.61),
            ("pin fabric", 0, 0.006, 0.61),
            ("pinch", 0, 0.006, 0),
            ("lift", 0, 0.029, 0),
            ("raise", 0, 0.052, 0),
            ("carry", 0.24, 0.064, 0),
            ("fold", 0.5, 0.069, 0),
            ("carry", 0.76, 0.061, 0),
            ("lower", 0.97, 0.034, 0),
            ("tuck", 1, 0.020, 0),
            # The far wrist tilts. Free the fabric here and finish
            # opening on withdrawal so the low finger clears the table.
            ("release", 1, 0.020, opening),
            ("withdraw", 1, 0.104, 1.0),
        ]
    else:
        # A short sleeve comes under tension early in the lift. Seat
        # the pads a little lower for the shorter carries.
        pinch = np.interp(span, [0.30, 0.36], [0.0055, 0.0065])
        arc = [
            ("hover", 0, 0.094, 0.52),
            ("pin fabric", 0, pinch, 0.52),
            ("pinch", 0, pinch, 0),
            ("raise", 0.065, 0.078, 0),
            ("fold", 0.50, min(0.137, 0.44 * span), 0),
            ("lower", 0.93, 0.074, 0),
            ("tuck", 1, 0.019, 0),
            ("release", 1, 0.019, opening),
            ("withdraw", 1, 0.104, 1.0),
        ]
    landing = {}
    for label, t, z, g in arc:
        goals = {}
        if paired:
            edge = (sources[1] - sources[0]) * (1 - t) + (dests[1] - dests[0]) * t
            jaw = atan2(edge[1], edge[0]) + pi / 2
        for side, src, dst in zip(sides, sources, dests):
            if not paired:
                jaw = atan2(*(dst - src)[::-1])
            c = agent.camera
            xy = src * (1 - t) + dst * t
            height = z + landing.get(side, 0)
            q = down(c, side, xy, height, jaw, previous[side])
            if q is None:
                return
            if label == "tuck":
                q, landing[side] = _release_clearance(c, side, dst, z, jaw, q, opening)
            goals[side] = (q, g)
            previous[side] = q
        speed = 0.112 if label == "hover" else 0.073
        if paired and label in (
            "pin fabric",
            "raise",
            "carry",
            "fold",
            "lower",
        ):
            speed = 0.056
        stay = 1
        if label in ("pinch", "release"):
            stay = 6 if paired else 4
        elif paired and label == "tuck":
            speed, stay = 0.040, 2
        steps.append(Step(label, goals, speed, stay, 4))
    yield from steps
    return True


def _fold_path(agent, sides, sources, dests):
    if len(sides) == 2:
        return list(fold_arc(agent, sides, sources, dests))
    # Only shorten a sleeve tuck if the far side is unreachable.
    for scale in (1.0, 0.93, 0.86):
        path = list(
            fold_arc(agent, sides, sources, sources + scale * (dests - sources))
        )
        if path:
            return path
    return []


def _fabric_samples(c, xy):
    """Small fixed table patches, independent of the global garment mask."""
    uv = c.project(np.c_[xy, np.full(len(xy), c.z + 0.004)])
    x, y = np.rint(uv).astype(int).T
    dy, dx = np.mgrid[-4:5, -4:5]
    rows = np.clip(y[:, None] + dy.ravel(), 0, c.rgb.shape[0] - 1)
    cols = np.clip(x[:, None] + dx.ravel(), 0, c.rgb.shape[1] - 1)
    return np.median(c.rgb[rows, cols], axis=1)


def _sleeve_order(current, center, axis):
    # Re-evaluate after both initial folds. With room for just one more
    # tuck, prefer the farthest exposed cuff over a partially folded one.
    yield 0
    yield 1
    reach = np.array([-1, 1]) * ((current - center) @ axis)
    yield from np.argsort(-reach)


def fold(agent):
    # Glare near the robot can merge with a pale hem. Keep the crop
    # that actually supports a torso and two cuffs for subsequent views.
    for segment in (_cloth_points, lambda c: _cloth_points(c, False), _fabric_region):
        points = segment(agent.camera)
        if points is not None:
            scene = garment(agent.camera, points)
            if scene is not None:
                break
    else:
        return
    cuffs, targets, hem, shoulders = scene
    sides = ("left", "right") if cuffs[0, 0] < cuffs[1, 0] else ("right", "left")
    axis = cuffs[1] - cuffs[0]
    axis /= np.linalg.norm(axis)
    center = shoulders.mean(0)
    half_width = np.linalg.norm(shoulders[1] - center)
    up = axis[::-1] * [-1, 1]
    original = pair = _hem_fold(points, axis, hem, shoulders)
    sites = cuffs
    if pair is not None:
        # Sample either side of each hem. A shadow across the chest can
        # truncate the segmentation while the actual edge hasn't moved.
        sites = np.vstack((cuffs, pair[0] - 0.018 * up, pair[0] - 0.036 * up))
    reference = _fabric_samples(agent.camera, sites)
    distinct_hem = original is not None and np.all(
        abs(reference[2:4] - reference[4:]).max(1) > 24
    )
    current = cuffs.copy()
    attempts = np.zeros(2, int)
    # First give each side a turn. Check the silhouette after release in
    # the original torso frame, even when only ONE sleeve remains extended.
    for i in _sleeve_order(current, center, axis):
        sign = 2 * i - 1
        extension = sign * ((current[i] - center) @ axis) - half_width
        if extension <= 0.045:
            continue
        source = current[[i]]
        if attempts[i]:
            # The bulge of a tucked sleeve can still project a little
            # beyond the shoulder. Retry only a clearly extended cuff,
            # taking a fresh bite along the sleeve toward its shoulder.
            reach = sign * ((cuffs[i] - center) @ axis) - half_width
            if extension < 0.32 * reach:
                continue
            # After a successful tuck the flared hem can become the
            # outermost point. Do not pull a hem corner across the torso.
            if pair is None or np.linalg.norm(current[i] - pair[0][i]) < 0.065:
                continue
            inward = shoulders[i] - current[i]
            source = source + 0.011 * inward / np.linalg.norm(inward)
        path = _fold_path(agent, [sides[i]], source, targets[[i]])
        if not path:
            continue
        for step in path:
            # Short sleeves have less slack during the lift. Wait for
            # the pads to settle before gathering the cuff on these.
            if step.label == "pin fabric" and extension < 0.15:
                step.stay = 3
            step.label += (
                f" {sides[i]} pick={source[0, 0]:.3f},{source[0, 1]:.3f}"
                f" reach={extension:.3f} retry={attempts[i]}"
            )
        path.append(clear_view(agent))
        if attempts[i]:
            finish = _fold_path(agent, sides, *pair)
            if agent.frames + _cost(agent, path + finish + [reset(agent)]) + 8 > 488:
                continue
        attempts[i] += 1
        yield from path
        yield None
        change = abs(_fabric_samples(agent.camera, sites) - reference).max(1)
        # A fragmented, low-contrast mask can lose the untouched sleeve.
        # Keep its measured cuff while its local appearance is unchanged.
        stationary = change[:2] < 16
        current[stationary] = cuffs[stationary]
        current[~stationary & (attempts > 0)] = center
        points = segment(agent.camera)
        if points is None:
            continue
        observed = _ends(points, axis)
        # Reject attached shadows or arm pixels beyond the original reach.
        plausible = np.array([-1, 1]) * ((observed - cuffs) @ axis) < 0.032
        # A sleeve can cross the chest, but an apparent tip well beyond
        # the shoulder line usually belongs to a nearby prop.
        plausible &= (observed - shoulders) @ up < 0.055
        update = plausible & ~stationary
        current[update] = observed[update]
        fresh = _folded_torso(points, axis, center)
        if fresh is None:
            continue
        candidate = _hem_fold(points, axis, *fresh)
        shift = fresh[1].mean(0) - center
        if candidate is None or np.linalg.norm(shift) > 0.045:
            continue
        # A broken mask can shorten the torso to just the folded cuffs.
        # Keep the previous edge if it disappears behind a print or shadow.
        if pair is not None:
            if np.max((candidate[0] - pair[0]) @ up) > 0.045:
                continue
            if np.ptp(candidate[0] @ axis) < 0.84 * np.ptp(pair[0] @ axis):
                continue
        if distinct_hem and np.all(change[2:] < 16):
            # Keep the original span for both hands. Recenter the
            # landing without stretching one side of a stationary hem.
            pair = original[0], original[1] + fresh[1].mean(0) - shoulders.mean(0)
        else:
            pair = candidate
        targets += shift
        center += shift
    # The two arms share the interpolation clock. Agent.run resets both
    # after release and the open-gripper withdrawal.
    if pair is None:
        return
    finish = _fold_path(agent, sides, *pair)
    for step in finish:
        step.label += f" hem={pair[0].round(3).ravel().tolist()}"
    if not finish or agent.frames + _cost(agent, finish + [reset(agent)]) > 488:
        return
    yield from finish
    # If both sides slipped free, remeasure the edge. Never reopen a
    # compact fold or pull on just one caught corner. Budget the observation
    # barrier and the return home even when no retry will fit.
    view = clear_view(agent)
    if agent.frames + _cost(agent, [view, reset(agent)]) + 8 > 488:
        return
    yield view
    yield None
    points = segment(agent.camera)
    if points is None:
        return
    # Check each half of the released rectangle. A high lower boundary
    # on either side means that edge has already folded over. Only grasp
    # again when *both* sides still extend almost to the original hem.
    origin = pair[0].mean(0)
    x = (points - origin) @ axis / np.ptp(pair[0] @ axis)
    y = (points - origin) @ up / ((pair[1].mean(0) - origin) @ up)
    for sign in (-1, 1):
        strip = y[(sign * x > 0.2) & (sign * x < 0.5)]
        if len(strip) < 30 or np.percentile(strip, 3) > 0.13:
            return
    torso = _folded_torso(points, axis, center)
    if torso is None:
        return
    retry = _hem_fold(points, axis, *torso)
    if retry is None or np.max(np.linalg.norm(retry[0] - pair[0], axis=1)) > 0.034:
        return
    path = _fold_path(agent, sides, *retry)
    if agent.frames + _cost(agent, path + [reset(agent)]) <= 488:
        yield from path
