"""RGB tower assembly, from paired supports to the triangular cap."""

from dataclasses import dataclass, replace
from math import pi
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .arm import TIP, R_downward, chain, solve_ik, unwrap
from .vision import Item, unique

if TYPE_CHECKING:
    from .skills import Job


@dataclass
class Layer:
    """A load-bearing roof with two pending support jobs.

    Agent routes roofs to this module. Keep the underlying board job
    separate so the shared grasp primitive still uses board geometry.
    """

    board: "Job"
    mode = "roof"


def _split_faces(c, t, size):
    """Bisect a double face along the axis giving two normal footprints."""
    pts = c.xy(t[:, 0], 0.04).astype("f")
    xy, dims, angle = cv2.minAreaRect(pts)
    angle = np.deg2rad(angle)
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    # Distinguish two parallel neighbours from a single elongated support.
    ratio = cv2.contourArea(pts) / np.prod(size)
    if not 1.48 < ratio < 2.7:
        return [t]
    x, y, w, h = cv2.boundingRect(t)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [t - (x, y)], 1)
    v, u = np.nonzero(mask)
    pixels = np.int32(np.c_[u + x, v + y])
    points = c.xy(pixels, 0.04).astype("f")
    # For staggered neighbours the shorter side of the outer box can
    # span both pieces. Score the actual halves, including corner contact.
    polygon = cv2.approxPolyDP(pts, 0.002, True)[:, 0]
    edges = polygon - np.roll(polygon, 1, axis=0)
    longest = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    longest /= np.linalg.norm(longest)
    principal = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    seam = 0.0 if cv2.contourArea(pts) > 0.9 * np.prod(dims) else 0.002
    best, parts = 0.85, [t]
    for axis in (*axes, principal, longest, [-longest[1], longest[0]]):
        projection = (points - xy) @ axis
        # Exclude the rasterized seam when fitting the two rectangles.
        masks = (projection > seam, projection < -seam)
        halves = [points[k] for k in masks]
        if min(map(len, halves)) < 0.3 * len(points):
            continue
        cost = sum(
            np.linalg.norm(np.sort(cv2.minAreaRect(half)[1]) / size - 1)
            for half in halves
        )
        if cost < best:
            best = cost
            parts = [cv2.convexHull(pixels[k]) for k in masks]
    return parts


def support_grasp(a, neighbor):
    """Pinch the ends if the usual closing path runs through the next face."""
    co, si = np.cos(a.jaw), np.sin(a.jaw)
    across, along = abs((neighbor.xy - a.xy) @ [[co, -si], [si, co]])
    if along < min(across, neighbor.l / 2 + 0.009) and across < neighbor.w / 2 + 0.055:
        return replace(a, jaw=a.jaw + pi / 2)
    return a


def supports(c, items, boards):
    """Fit bright upper faces separately from the darker vertical sides."""

    def free(xy):
        return (
            abs(xy[0]) < 0.47
            and -0.19 < xy[1] < 0.18
            and all(
                abs(xy[0] - b.xy[0]) > b.l / 2 + 0.01
                or abs(xy[1] - b.xy[1]) > 0.65 * b.w
                for b in boards
            )
        )

    white = (c.rgb.min(2) > 218) & (np.ptp(c.rgb, axis=2) < 24)
    visible = c.robot_mask_head() == 0
    mask = np.uint8(white & visible)
    # Recover a partially masked top only from pixels connected to it.
    mask = cv2.dilate(mask, np.ones((33, 33), np.uint8)) & np.uint8(white)
    contours = []
    sizes = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 70 or not free(c.xy(middle(t), 0.04)):
            continue
        pts = c.xy(t[:, 0], 0.04).astype("f")
        w, l = sorted(cv2.minAreaRect(pts)[1])
        if 0.018 < w < 0.115 and 0.034 < l < 0.18:
            contours.append(t)
            if w < 0.045 and l < 0.08 and l > 1.24 * w:
                sizes.append([w, l])
    # When both pairs touch there is no isolated face for calibration.
    # Infer the scale from half the occupied area, excluding singletons.
    if not sizes:
        for t in contours:
            pts = c.xy(t[:, 0], 0.04).astype("f")
            w, l = sorted(cv2.minAreaRect(pts)[1])
            if w > 0.045 or l > 0.085:
                scale = np.sqrt(cv2.contourArea(pts) / (2 * 0.03 * 0.05))
                sizes.append(np.array([0.03, 0.05]) * np.clip(scale, 0.95, 1.25))
    size = np.median(sizes, axis=0) if sizes else np.array([0.03, 0.05])
    height = float(np.clip(size[0] + 0.003, 0.033, 0.05))

    def face(t):
        pts = c.xy(t[:, 0], height).astype("f")
        xy, (w, l), angle = cv2.minAreaRect(pts)
        dims = np.sort([w, l])
        error = np.linalg.norm(dims / size - 1)
        fill = cv2.contourArea(pts) / max(w * l, 1e-8)
        if error > 0.52 or fill < 0.55:
            return
        x, y = np.int32(middle(t))
        jaw = np.deg2rad(angle) + (pi / 2 if w > l else 0)
        return Item(
            np.array(xy),
            *dims,
            height,
            jaw,
            c.rgb[y, x].astype(float),
            3 + fill - error,
            t,
            fill,
        )

    pool = []
    for outline in contours:
        for t in _split_faces(c, outline, size):
            a = face(t)
            if a is not None:
                pool.append(a)

    # Retain lower-contrast proposals when glare or an arm hides a top edge.
    for a in items:
        if (
            0.023 < a.w < 0.077
            and 0.035 < a.l < 0.112
            and a.solid > 0.7
            and np.min(a.color) > 145
            and np.ptp(a.color) < 38
            and free(a.xy)
        ):
            quality = a.quality + np.min(a.color) / 190 - 0.6 * abs(np.log(a.w / 0.047))
            pool.append(replace(a, quality=quality, h=height))
    found = unique(pool, 0.024, 8)
    if len(found) == 3:
        # A parked finger's projected envelope can hide an entire top.
        # Use only a single matching white rectangle at the mask boundary
        # on the deficient side. Leave every complete plan unchanged.
        missing = -np.sign(sum(np.sign(a.xy[0]) for a in found))
        border = cv2.dilate(np.uint8(visible), np.ones((33, 33), np.uint8))
        candidates = []
        for t in cv2.findContours(
            np.uint8(white), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y = np.int32(middle(t))
            if visible[y, x] or not border[y, x] or cv2.contourArea(t) < 70:
                continue
            a = face(t)
            if (
                a is not None
                and missing * a.xy[0] > 0
                and free(a.xy)
                and a.solid > 0.75
                and np.all(abs([a.w, a.l] / size - 1) < 0.24)
                and all(np.linalg.norm(b.xy - a.xy) > 0.03 for b in found)
            ):
                candidates.append(a)
        if len(candidates) == 1:
            found.extend(candidates)
    # Preserve the two original sides whenever both have two candidates.
    # Near the centreline use left-to-right rank instead of dropping a piece.
    sides = [[a for a in found if sign * a.xy[0] > 0][:2] for sign in (-1, 1)]
    chosen = sides[0] + sides[1] if all(len(s) == 2 for s in sides) else found[:4]
    return sorted(chosen, key=lambda a: a.xy[0])


def base_jaw(points, prior):
    """Find the cap's bottom edge without swapping axes on square silhouettes."""
    hull = cv2.convexHull(np.float32(points))
    polygon = cv2.approxPolyDP(hull, 0.045 * cv2.arcLength(hull, True), True)[:, 0]
    if len(polygon) < 3:
        return prior
    ends = np.roll(polygon, -1, axis=0)
    edges = ends - polygon
    lengths = np.linalg.norm(edges, axis=1)
    if len(polygon) == 3:
        # The base of an isosceles profile joins the two equal sides.
        index = np.argmin(abs(np.roll(lengths, 1) - np.roll(lengths, -1)))
    else:
        # In the oblique view the near edge lies on the support plane.
        valid = (lengths > 0.55 * lengths.max()) & (abs(edges[:, 0]) > abs(edges[:, 1]))
        if not valid.any():
            return prior
        index = np.argmin(np.where(valid, (polygon + ends)[:, 1], np.inf))
    dx, dy = edges[index]
    return unwrap(np.arctan2(dy, dx) + pi / 2, prior, pi)


def _green(rgb):
    # The cap can look yellow-green under warm light.
    r, g, b = cv2.split(rgb.astype("f"))
    return (g > b + 38) & (g > r * 0.90) & (g > 66)


def _tan(rgb):
    """Bright, more yellow than red in Lab, even on warm table grain."""
    light, red, yellow = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f"))
    return (
        (light > 145) & (red > 124) & (red < 146) & (yellow > 145) & (yellow - red > 10)
    )


def _visible_color(color, visible):
    """Extend a visible seed through at most 20 px of projected arm mask."""
    color = np.uint8(color)
    mask = color * visible
    for _ in range(5):
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)) & color
    return mask


def roof_parts(c, items):
    def outer(a):
        return (
            0.20 < abs(a.xy[0]) < 0.455
            and -0.19 < a.xy[1] < 0.13
            and 0.018 < a.w < 0.079
            and 0.03 < a.l < 0.143
            and a.solid > 0.55
        )

    pool = [a for a in items if outer(a)]
    visible = c.robot_mask_head() == 0
    for flat, mask in ((False, _green(c.rgb)), (True, _tan(c.rgb))):
        height = 0.013 if flat else 0.037
        # Fit the flat board at its top and the prism near mid-height.
        plane = height if flat else height * 0.55
        color = cv2.morphologyEx(
            np.uint8(mask), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        mask = _visible_color(color, visible)
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(t)
            if area < 80:
                continue
            pts = c.xy(t[:, 0], plane).astype("f")
            xy, (w, l), yaw = cv2.minAreaRect(pts)
            x, y = np.int32(middle(t))
            col = c.rgb[y, x].astype(float)
            a = Item(
                np.array(xy),
                min(w, l),
                max(w, l),
                height,
                np.deg2rad(yaw) + (pi / 2 if w > l else 0),
                col,
                1.49,
                t,
                area / max(1, cv2.contourArea(cv2.convexHull(t))),
            )
            if outer(a):
                # A strip of table grain can be closer to the cap's mirror
                # position than the actual board. Prefer an intact tan face.
                if flat and cv2.contourArea(pts) > 0.76 * w * l:
                    a.quality += 1.5
                pool.append(a)
    caps = [
        a
        for a in pool
        if a.color[1] > 0.9 * a.color[0] and a.color[1] > a.color[2] + 36
    ]
    wood = [
        a
        for a in pool
        if a.color[0] > 166
        and a.color[0] > a.color[1] * 1.05
        and a.color[1] > a.color[2] + 18
        and a.w > (0.024 if a.l > 0.065 else 0.029)
    ]
    boards = [a for a in wood if a.l > max(0.065, 1.19 * a.w)]
    if not boards:
        # Only accept a compact tan top piece when the long profile is absent.
        boards = [a for a in wood if a.l < 0.07 and a.color[0] > 1.12 * a.color[1]]
    pairs = [(a, b) for a in boards for b in caps if a.xy[0] * b.xy[0] < 0]
    if not pairs:
        # The small board and triangle can start on the same side.
        pairs = [
            (a, b) for a in boards for b in caps if np.linalg.norm(a.xy - b.xy) > 0.05
        ]
    if not pairs:
        return []
    roof, cap = max(
        pairs,
        key=lambda pair: (
            sum(a.quality for a in pair)
            - 10 * abs(abs(pair[0].xy[0]) - abs(pair[1].xy[0]))
            - 8 * abs(pair[0].l - 0.091)
            - 6 * abs(pair[1].w - 0.046)
        ),
    )

    # A generic proposal can include the dark front and side faces. Use the
    # short axis of the coloured top alone, especially on oblique bricks.
    face = _tan_face(c, roof, roof.xy, 0.013)
    if face is not None:
        roof = face
    jaw = base_jaw(c.xy(cap.contour[:, 0], 0), cap.jaw)
    return roof, replace(cap, jaw=jaw)


def middle(t):
    return (t[:, 0].min(0) + t[:, 0].max(0)) * 0.5


def _tan_face(c, a, center, z, *, shadow=False):
    """Fit the same tan surface at pickup and on the pale upper board."""
    source = z <= 0.02
    if source:
        mask = _tan(c.rgb)
    elif shadow:
        # Moving into shadow changes RGB distance from the source. Separate
        # the more saturated top from the pale deck and dark front edge.
        r, g, b = cv2.split(c.rgb.astype("f"))
        mask = _tan(c.rgb) & (r - g > 23) & (r - b > 52)
    else:
        rgb = c.rgb.astype("f")
        r, g, b = cv2.split(rgb)
        mask = (
            (r - g > 21)
            & (r - b > 48)
            & (r < 1.39 * g)
            & (np.linalg.norm(rgb - a.color, axis=2) < 45)
        )
    mask &= c.robot_mask_head() == 0
    k = 5 if shadow else 3
    mask = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 120:
            continue
        pts = c.xy(t[:, 0], z).astype("f")
        xy, (w, h), angle = cv2.minAreaRect(pts)
        # A source proposal can include a shadow and both side faces.
        # Once picked, compare the released face to the refined size.
        if (
            np.linalg.norm(xy - center) < (0.035 if source else 0.024)
            and (0.50 if source else 0.65) * a.w < min(w, h) < 1.22 * a.w
            and (0.65 if source else 0.80) * a.l < max(w, h) < 1.18 * a.l
            and max(w, h) > 1.25 * min(w, h)
            and cv2.contourArea(pts) > (0.76 if source else 0.80) * w * h
        ):
            jaw = np.deg2rad(angle) + (pi / 2 if w > h else 0)
            return replace(
                a, xy=np.array(xy), w=min(w, h), l=max(w, h), jaw=jaw, contour=t
            )


def _refresh_top(c, job):
    """Reacquire a moved source while preserving its intended landing axis."""
    a = job.obj
    desired = a.jaw + job.turn
    if job.mode == "roof":
        face = _tan_face(c, a, a.xy, a.h)
        if face is None:
            # The initial proposal may have been grain beside a masked
            # support. Search both ends again once the supports are gone.
            pair = roof_parts(c, [])
            if not pair:
                return
            face = pair[0]
            a.color = face.color
        a.xy, a.jaw, a.w, a.l = face.xy, unwrap(face.jaw, a.jaw, pi), face.w, face.l
    else:
        # Use the same envelope as the initial fit. Clipping the near edge
        # at refresh can move a stationary prism by a full centimetre.
        mask = _visible_color(_green(c.rgb), c.robot_mask_head() == 0)
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(t) < 80:
                continue
            xy = c.xy(middle(t), a.h * 0.55)
            if np.linalg.norm(xy - a.xy) > 0.038:
                continue
            pts = c.xy(t[:, 0], 0)
            w, l = sorted(cv2.minAreaRect(pts.astype("f"))[1])
            if 0.025 < w < 0.075 and l < 0.095:
                a.xy, a.jaw = xy, base_jaw(pts, a.jaw)
                break
    job.turn = desired - a.jaw


def _deck_mask(c):
    # White supports touch the underside in projection. Isolate warm wood
    # first so their front edges cannot drag the measured deck forward.
    r, g, b = cv2.split(c.rgb.astype(float))
    visible = c.robot_mask_head() == 0
    wood = (
        (r > 168) & (g > 145) & (b > 88) & (r - b > 21) & (g > b + 10) & (r < 1.25 * g)
    )
    return np.uint8(wood & visible)


def _deck_face(c, center, z, length):
    """Comparable head-view scales for the same intact top before/after a move."""
    mask = _deck_mask(c)
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 200:
            continue
        pts = c.xy(t[:, 0], z).astype("f")
        xy, (w, h), angle = cv2.minAreaRect(pts)
        dims = (w, h)
        if (
            mask[tuple(np.int32(middle(t))[::-1])]
            and 0.034 < min(dims) < 0.083
            and abs(max(dims) - length) < 0.09 * length
            and np.linalg.norm(np.subtract(xy, center)) < 0.028
            and cv2.contourArea(pts) > 0.9 * np.prod(dims)
        ):
            jaw = np.deg2rad(angle) + (pi / 2 if w > h else 0)
            return np.array(xy), jaw, max(dims)


def _head_changed(c, previous, rgb):
    """A new camera observation counts even if the scene returned to its old pose.

    Some callers also update an existing view in place. A single frozen
    observation can guide the pickup but cannot report its outcome.
    """
    return c is not previous or not np.array_equal(rgb, c.rgb)


def _source(c, job):
    """A full face on the table, independent of the grasp aperture."""
    a = job.obj
    if job.mode == "roof":
        face = _tan_face(c, a, a.xy, a.h)
        if face is not None:
            return face.xy, face.jaw, face.l
    else:
        return _deck_face(c, a.xy, a.h, a.l)


def _center_pick(job, xy, jaw):
    a = job.obj
    target = a.jaw + job.turn
    a.xy = xy
    a.jaw = unwrap(jaw, a.jaw, pi)
    job.turn = target - a.jaw


def deck_height(c, center, expected):
    # Intersect the visible deck midpoint ray with the expected support axis.
    # A small lateral slip is ambiguous in one view, so bound the correction.
    mask = _deck_mask(c)
    candidates = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 200:
            continue
        xy = c.xy(t[:, 0], expected)
        width, depth = np.ptp(xy, axis=0)
        if not (0.13 < width < 0.27 and 0.032 < depth < 0.115):
            continue
        ray = c.xy(middle(t)) - c.org[:2]
        height = (c.org[2] - c.z) * (
            1 - (center - c.org[:2]) @ ray / max(1e-7, ray @ ray)
        )
        if abs(height - expected) < 0.03 and abs(np.mean(xy[:, 0]) - center[0]) < 0.04:
            candidates.append(height)
    if not candidates:
        return expected
    return expected + np.clip(0.65 * (np.median(candidates) - expected), -0.012, 0.012)


def deck_pose(c, origin, z, length, depth=None, prior=0.0):
    """Prefer a complete board. Recover a cropped board from its far edge."""
    mask = _deck_mask(c)
    best = edge = None
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 180:
            continue
        pts = c.xy(t[:, 0], z).astype("f")
        xy, (w, h), angle = cv2.minAreaRect(pts)
        if depth:
            # The near edge can be hidden by the camera mount or merge
            # with the wider deck below. A full far edge still fixes XY.
            polygon = cv2.approxPolyDP(pts, 0.002, True)[:, 0]
            for p, q in zip(polygon, np.roll(polygon, 1, axis=0)):
                dx, dy = q - p
                error = abs(np.hypot(dx, dy) - length)
                yaw = unwrap(np.arctan2(dy, dx), 0, pi)
                if error > 0.055 * length or abs(yaw - prior) > 0.2:
                    continue
                normal = np.array([-np.sin(yaw), np.cos(yaw)])
                center = (p + q) / 2 - depth * 0.5 * normal
                distance = np.linalg.norm(center - origin)
                if distance < 0.022 and (edge is None or error + distance < edge[0]):
                    edge = (error + distance, center, yaw)
            if min(w, h) < 0.86 * depth:
                continue
        # Reject fragments and trapezoids before moving both upper supports.
        area = cv2.contourArea(pts)
        if area < 0.78 * w * h:
            continue
        delta = np.array(xy) - origin
        yaw = unwrap(np.deg2rad(angle) + (pi / 2 if h > w else 0), 0, pi)
        if not (
            0.76 * length < max(w, h) < 1.22 * length
            and 0.028 < min(w, h) < 0.11
            and abs(yaw) < 0.28
            and np.linalg.norm(delta) < 0.03
        ):
            continue
        score = abs(max(w, h) - length) + np.linalg.norm(delta)
        if best is None or score < best[0]:
            best = (score, origin + delta, float(yaw))
    if best is None:
        best = edge
    return best[1:] if best else (origin.copy(), prior)


def _prism_grip(t, prior, center, angle):
    """Recover the two table edges parallel to the ridge, in wrist pixels."""
    jaw = unwrap(-np.deg2rad(angle), prior, pi / 2)
    axis = np.array([np.cos(jaw), -np.sin(jaw)])
    # The elevated ridge projects beyond the front and back of the
    # footprint. Only the side edges have both endpoints on the table.
    corners = cv2.approxPolyDP(cv2.convexHull(t), 1.5, True)[:, 0]
    ends = np.roll(corners, -1, axis=0)
    along = (ends - corners) @ axis
    if along.size:
        i, j = np.argmax(along), np.argmin(along)
        edges = np.array([ends[i] - corners[i], corners[j] - ends[j]])
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) > 24 and np.all(edges @ axis > 0.98 * lengths):
            dx, dy = edges.sum(0)
            center = (corners[i] + ends[i] + corners[j] + ends[j]) / 4
            jaw = unwrap(np.arctan2(-dy, dx), prior, pi)
    return center, jaw


def refine_piece(c, side, a, mode):
    """Fit a rectangular footprint rather than a square on elongated pieces."""
    # Intersect the prism's base edges with the table. A mid-height
    # projection shifts them towards the offset wrist camera.
    plane = 0.0 if mode == "cap" else a.h
    patch, valid = c.wrist_metric_patch(side, a.xy, plane, 0.079, 1000, True)
    if mode == "roof":
        mask = _tan(patch)
    elif mode == "cap":
        mask = _green(patch)
    else:
        mask = (np.min(patch, 2) > 168) & (np.ptp(patch, 2) < 28)
    binary = cv2.morphologyEx(
        np.uint8(mask & (valid > 0)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    for t in sorted(
        cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
        reverse=True,
    ):
        xy, (w, h), angle = cv2.minAreaRect(t.astype("f"))
        offset = (np.array(xy) - len(patch) // 2) * [0.001, -0.001]
        limit = 0.035 if mode in ("cap", "roof") else 0.013
        if np.linalg.norm(offset) > limit or not (
            0.58 * a.w < min(w, h) / 1000 < 1.3 * a.w
            and 0.60 * a.l < max(w, h) / 1000 < 1.35 * a.l
        ):
            continue
        fill = cv2.contourArea(t) / max(1, w * h)
        if fill < 0.74:
            continue
        if mode == "pillar" and (
            np.linalg.norm(offset) > 0.010 or min(w, h) < 720 * a.w
        ):
            continue
        if mode == "cap":
            xy, a.jaw = _prism_grip(t, a.jaw, xy, angle)
            offset = (np.array(xy) - len(patch) // 2) * [0.001, -0.001]
        elif max(w, h) > 1.12 * min(w, h):
            period = pi / 2 if mode == "pillar" else pi
            a.jaw = unwrap(-np.deg2rad(angle) + (pi / 2 if w > h else 0), a.jaw, period)
            if mode == "roof":
                a.w, a.l = min(w, h) / 1000, max(w, h) / 1000
        a.xy = a.xy + offset
        return


def _placed_pose(c, side, job, z=None):
    """Measure a visible, released piece on its own support plane."""
    a = job.obj
    if z is None:
        z = job.z + a.h * (0.55 if job.mode == "cap" else 1)
    patch, valid = c.wrist_metric_patch(side, job.dst, z, 0.077, 1000, True)
    mask = np.uint8(
        (np.linalg.norm(patch.astype(float) - a.color, axis=2) < 48) & (valid > 0)
    )
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for t in sorted(outlines, key=cv2.contourArea, reverse=True):
        center, (w, h), angle = cv2.minAreaRect(t)
        delta = (np.array(center) - len(patch) // 2) * [0.001, -0.001]
        if np.linalg.norm(delta) > 0.03 or not (
            0.72 * a.w < min(w, h) / 1000 < 1.3 * a.w
            and 0.75 * a.l < max(w, h) / 1000 < 1.25 * a.l
        ):
            continue
        if job.mode == "cap":
            yaw = base_jaw(t[:, 0] * [1, -1], pi / 2) - pi / 2
        else:
            if cv2.contourArea(t) < 0.78 * w * h:
                continue
            yaw = -np.deg2rad(angle) + (pi / 2 if h > w else 0)
        return delta, unwrap(yaw, 0, pi)


def _height_correction(c, z, center, other, org):
    """Triangulate two observations reprojected to the same nominal plane."""
    ray = (center - c.org[:2]) / (c.org[2] - c.z - z)
    baseline = ray - (other - org[:2]) / (org[2] - c.z - z)
    if baseline @ baseline > 0.16:
        error = center - other
        dz = error @ baseline / (baseline @ baseline)
        if abs(dz) < 0.009 and np.linalg.norm(error - dz * baseline) < 0.003:
            return dz


def _roof_pose(c, job, wrist, observation):
    """Reproject the released top, keeping lateral slip distinct from height."""
    z = job.z + job.obj.h
    face = _tan_face(c, job.obj, job.dst, z)
    if face is None:
        face = _tan_face(c, job.obj, job.dst, z, shadow=True)
    if face is None:
        return
    distance = c.org[2] - c.z - z
    ray = (face.xy - c.org[:2]) / distance
    # The head alone resolves scale poorly on a short brick. Limit that
    # correction to a millimetre unless we also saw the top from the wrist.
    dz = np.clip(distance * (1 - job.obj.l / face.l), -0.001, 0.001)
    if wrist is not None and observation is not None:
        other = job.dst + observation[0]
        height = _height_correction(c, z, face.xy, other, wrist.org)
        if height is not None:
            dz = height
    return face.xy - dz * ray, unwrap(face.jaw - pi / 2, 0, pi), z + dz


def _empty_travel(agent, step):
    """Use a short speed ramp for empty travel along the same joint segment."""
    start = {
        s: (agent.joints(s), agent.hold[s + "_ee_joint_state"][0]) for s in step.goals
    }
    # Limit each increment so the shared interpolator emits one action.
    # Two end increments at 2/3 speed leave count - 2/3 full increments.
    distance = max(
        max(np.max(abs(q - start[s][0])) / 0.198, abs(g - start[s][1]) / 0.095)
        for s, (q, g) in step.goals.items()
    )
    count = max(2, int(np.ceil(distance + 2 / 3)))
    for i in range(1, count):
        t = (i - 1 / 3) / (count - 2 / 3)
        goals = {}
        for s, (q, g) in step.goals.items():
            p, opening = start[s]
            goals[s] = p + t * (q - p), opening + t * (g - opening)
        yield replace(step, label="transit", goals=goals, speed=0.2, stay=0)
    frame = agent.frames
    yield replace(step, speed=0.2, stay=0)
    return agent.frames != frame


def _wrist_deck(c, side, job):
    """Use both end faces when visible, otherwise keep the head's long-axis fit."""
    a = job.obj
    half = a.l / 2 + 0.025
    rgb, valid = c.wrist_metric_patch(side, a.xy, a.h, half, 1000, True)
    r, g, b = cv2.split(rgb.astype("f"))
    mask = np.uint8((r > 168) & (g > 145) & (r - b > 21) & (r < 1.25 * g) & (valid > 0))
    # A camera boundary through the board shifts a bounding-box centre.
    interior = cv2.erode(valid, np.ones((5, 5), np.uint8), borderValue=0)
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 0.75 * a.w * a.l * 1e6:
            continue
        xy, (w, h), angle = cv2.minAreaRect(t)
        offset = (np.array(xy) - len(rgb) // 2) * [0.001, -0.001]
        if (
            np.linalg.norm(offset) < 0.018
            and abs(max(w, h) / 1000 - a.l) < 0.09 * a.l
            and abs(min(w, h) / 1000 - a.w) < 0.18 * a.w
            and cv2.contourArea(t) > 0.89 * w * h
            and np.all(interior[t[:, 0, 1], t[:, 0, 0]])
        ):
            jaw = -np.deg2rad(angle) + (pi / 2 if w > h else 0)
            _center_pick(job, a.xy + offset, jaw)
            return min(w, h) / 1000
    yaw = unwrap(a.jaw - pi / 2, 0, pi)
    edges = _edges(c, side, a.xy, a.h, yaw)
    if edges and abs(edges[0]) < 0.012:
        offset, angle, width = edges
        _center_pick(job, a.xy + [0, offset], angle + pi / 2)
        return width


def _edges(c, side, center, z, yaw):
    """Fit the two parallel long edges in the central wrist strip, in metres."""
    patch, valid = c.wrist_metric_patch(side, center, z, 0.078, 1000, True)
    r, g, b = cv2.split(patch.astype("f"))
    wood = (r > 150) & (r - b > 19) & (g - b > 8) & (r < 1.31 * g) & (valid > 0)
    lines = []
    for x in range(38, 119, 4):
        rows = np.flatnonzero(wood[:, x])
        if len(rows) < 25:
            continue
        # Reject fingers, image borders and cuts through another layer.
        lo, hi = rows[0], rows[-1]
        if lo < 2 or hi > 154 or not valid[lo - 2, x] or not valid[hi + 2, x]:
            continue
        if 38 <= hi - lo <= 98 and len(rows) > 0.92 * (hi - lo):
            lines.append((x - 78, 78 - (lo + hi) / 2, hi - lo + 1))
    if len(lines) < 8:
        return
    x, y, w = np.array(lines).T
    slope, offset = np.polyfit(x, y, 1)
    angle = np.arctan(slope)
    if (
        abs(angle - yaw) < 0.18
        and abs(offset) < 18
        and np.std(w) < 3
        and np.std(y - slope * x) < 2
    ):
        return offset * 0.001, angle, np.median(w) * np.cos(angle) * 0.001


def _seated(c, job, center, yaw, z):
    """Check the interior at both ends on the expected horizontal plane.

    A tipped plank can still produce a plausible long edge. Require wood
    across the depth of each end, not just a line through the midpoint.
    """
    a = job.obj
    along, across = np.meshgrid(
        a.l * np.array([-0.42, -0.36, -0.30, 0.30, 0.36, 0.42]),
        a.w * np.linspace(-0.32, 0.32, 7),
    )
    co, si = np.cos(yaw), np.sin(yaw)
    points = center + np.c_[along.ravel(), across.ravel()] @ [[co, si], [-si, co]]
    uv = np.rint(c.project(np.c_[points, np.full(len(points), c.z + z)])).astype(int)
    x, y = uv.T
    h, w = c.rgb.shape[:2]
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        return False
    if job.mode == "roof":
        r, g, b = cv2.split(c.rgb.astype("f"))
        wood = _tan(c.rgb) & (r - g > 21) & (r - b > 48) & (c.robot_mask_head() == 0)
    else:
        wood = _deck_mask(c)
    samples = wood[y, x].reshape(7, 2, 3)
    return bool(np.all(samples.mean(axis=(0, 2)) >= 0.70))


def _measure(agent, board, width, length):
    """Use wrist magnification for height and a clear head frame for XY."""
    from .motion import clear_view

    expected = board.z + board.obj.h
    yaw = unwrap(board.obj.jaw + board.turn - pi / 2, 0, pi)
    yield None
    c, side = agent.camera, agent.last
    edges = _edges(c, side, board.dst, expected, yaw)
    heights = []
    if width and edges and hasattr(c, "wrists"):
        # In the metric image a surface above the assumed plane appears
        # enlarged by (camera_z - expected) / (camera_z - actual).
        distance = c.wrists[side].org[2] - c.z - expected
        correction = distance * (1 - width / edges[2])
        if 0 < distance < 0.3 and abs(correction) < 0.016:
            heights.append(expected + correction)
    if not (yield from _empty_travel(agent, clear_view(agent))):
        yield None
    agent.last = None
    # At full reach a finger can hide one wrist edge. The ratio of head
    # lengths is independent of lateral slip, unlike a midpoint-ray estimate.
    if length:
        head = agent.camera
        face = _deck_face(head, board.dst, expected, length)
        if face:
            apparent = face[2]
            correction = (head.org[2] - head.z - expected) * (1 - length / apparent)
            estimate = expected + correction
            # Thresholding a long edge a few pixels shorter can imply a
            # centimetre of height error. Without wrist corroboration,
            # reject a scale correction that moves an already centred
            # footprint off the support axis.
            ray = (face[0] - head.org[:2]) / (head.org[2] - head.z - expected)
            delta = face[0] - board.dst
            consistent = (
                abs(estimate - heights[0]) < 0.006
                if heights
                else np.linalg.norm(delta - correction * ray)
                <= np.linalg.norm(delta) + 0.003
            )
            if abs(correction) < 0.012 and consistent:
                heights.append(estimate)
    z = (
        float(np.mean(heights))
        if heights
        else deck_height(agent.camera, board.dst, expected)
    )
    if edges and z != expected:
        edges = _edges(c, side, board.dst, z, yaw)
    center, angle = deck_pose(
        agent.camera, board.dst, z, board.obj.l, width or board.obj.w, yaw
    )
    if edges:
        offset, angle, _ = edges
        center[1] = board.dst[1] + offset + (center[0] - board.dst[0]) * np.tan(angle)
    return center, angle, z


def _clear_board_ends(board, lower, upper):
    """Pick an obstructed support before putting a deck in its finger path."""
    from .skills import direction

    def obstructed(a):
        fingers = a.xy + np.array([[-0.049], [0.049]]) * direction(a.jaw)
        gap = abs(fingers - board.dst) - np.array([board.obj.l, board.obj.w]) / 2
        # Include the pad width and the block itself. A finger can be
        # beyond an end even when the block is underneath the deck.
        block = abs(a.xy - board.dst) - np.array([board.obj.l, board.obj.w]) / 2
        return np.any(gap.max(axis=1) < 0.016) or block.max() < a.l / 2 + 0.006

    for first, later in zip(lower, upper):
        if obstructed(later.obj) and not obstructed(first.obj):
            # Exchange sources on the same side, including their rotations.
            first.obj, later.obj = support_grasp(later.obj, first.obj), first.obj
            first.turn, later.turn = later.turn, first.turn


def _align_board(c, board, pair):
    """Fit both released tops after withdrawal, before the board hover."""
    white = (c.rgb.min(2) > 218) & (np.ptp(c.rgb, axis=2) < 24)
    mask = np.uint8(white & (c.robot_mask_head() == 0))
    faces = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 70:
            continue
        pts = c.xy(t[:, 0], board.z).astype("f")
        xy, dims, _ = cv2.minAreaRect(pts)
        if cv2.contourArea(pts) > 0.78 * np.prod(dims):
            faces.append((np.array(xy), np.sort(dims)))
    centers, corrections = [], []
    # A withdrawing arm may hide a support in the head view. Retain the
    # pair of wrist centres taken at their respective release times.
    wrist_pair = all(
        wrist is not None and np.linalg.norm(wrist[0] - support.dst) < 0.012
        for support, wrist in pair
    )
    for support, wrist in pair:
        size = np.array([support.obj.w, support.obj.l])
        candidates = [
            xy
            for xy, dims in faces
            if np.linalg.norm(xy - support.dst) < 0.018
            and np.all(abs(dims / size - 1) < 0.24)
        ]
        if len(candidates) != 1:
            if not wrist_pair:
                return
            centers = [observation[0] for _, observation in pair]
            corrections.clear()
            break
        center = candidates[0]
        centers.append(center)
        if wrist is not None:
            dz = _height_correction(c, board.z, center, *wrist)
            if dz is not None:
                corrections.append(dz)
    span = centers[1] - centers[0]
    yaw = unwrap(board.obj.jaw + board.turn - pi / 2, 0, pi)
    turn = np.arctan2(span[1], span[0]) - yaw
    if abs(turn) > 0.12 or np.ptp(corrections or [0]) > 0.005:
        return
    dz = np.mean(corrections) if corrections else 0
    midpoint = np.mean(centers, axis=0)
    board.dst = midpoint - dz * (midpoint - c.org[:2]) / (c.org[2] - c.z - board.z)
    board.z += dz
    board.turn += turn


def _layer(agent, board):
    from .skills import direction, finish_tower
    from .vision import proposals

    pending = list(agent.jobs)
    if len(pending) < 2 or any(j.mode != "pillar" for j in pending[:2]):
        return False
    # Measure both ends in the unobstructed view, before the second
    # support arm can cover one of them. Recheck just before the pick.
    initial = _source(agent.camera, board)
    if len(pending) >= 5 and isinstance(pending[2], Layer):
        # The highest deck needs much more elbow extension than the first.
        # Stay on the centreline, leaving the rear edge of the source plank
        # clear of both lower supports and their open pads.
        near = board.obj.xy[1] + board.obj.w / 2
        margin = max(s.obj.l for s in pending[:2]) / 2 + 0.014
        y = min(board.dst[1], max(-0.057, near + margin))
        for part in (board, *pending[:2]):
            part.dst[1] = y
        _clear_board_ends(board, pending[:2], pending[3:5])
    # Finish each withdrawal before starting another pick. In particular,
    # neither arm waits with a loaded gripper beside the central workspace.
    pair = []
    for _ in range(2):
        support = agent.jobs.popleft()
        placed, _ = yield from _single(agent, support)
        if not placed:
            return False
        wrist = None
        if pair or agent.last in getattr(agent.camera, "wrists", {}):
            yield None
            c, side = agent.camera, agent.last
            if side in getattr(c, "wrists", {}):
                pose = _placed_pose(c, side, support, board.z)
                if pose is not None:
                    wrist = support.dst + pose[0], c.wrists[side].org
        pair.append((support, wrist))
    # At the source hover the forearm can hide both support tops.
    _align_board(agent.camera, board, pair)
    # The last support arm is already elevated and near the board source.
    board.side = agent.last
    source = _source(agent.camera, board) or initial
    length = None
    if source:
        xy, jaw, length = source
        _center_pick(board, xy, jaw)
    for attempt in range(2):
        before = agent.camera, agent.camera.rgb.copy()
        placed, width = yield from _single(agent, board)
        if not placed:
            return False
        center, yaw, z = yield from _measure(agent, board, width, length)
        # A repeated frame supplies no new visual evidence. With a fresh
        # view, never propagate a planned pose through a missing deck.
        fresh = _head_changed(agent.camera, *before)
        if not fresh:
            break
        source = _source(agent.camera, board)
        if source is None:
            if not _seated(agent.camera, board, center, yaw, z):
                return False
            break
        if attempt:
            return False
        _center_pick(board, *source[:2])
    if agent.jobs and isinstance(agent.jobs[0], Layer):
        upper, left, right = list(agent.jobs)[:3]
        span = np.linalg.norm(right.dst - left.dst) / 2
        for sign, job in zip((-1, 1), (left, right)):
            job.dst = center + sign * span * direction(yaw)
            job.turn += yaw
            job.z = z
        upper.board.dst = center
        upper.board.turn += yaw
        # Both pairs have the same thickness. The lower top height is
        # measured from the table, so reuse it as the upper pair thickness.
        correction = np.clip(z - board.z - board.obj.h, -0.006, 0.006)
        upper.board.z = z + board.z + correction
    else:
        if fresh:
            # The thin board and its fingers may displace the deck even
            # after a clean release. Its ends remain visible past the roof.
            agent.mem["tower_deck"] = board, center.copy(), yaw, z
        if not agent.jobs:
            agent.jobs.extend(
                finish_tower(agent.camera, proposals(agent.camera), center, z)
            )
        for piece in agent.jobs:
            piece.dst, piece.z = center.copy(), z
            piece.turn += yaw
            z += piece.obj.h
    return True


def _vertical_path(c, side, job, start, grip):
    """Choose one wrist attitude reachable throughout seating and retraction."""
    base = c.robot[side]
    pillar = job.mode == "pillar"
    board = job.mode == "board"
    clearance = job.obj.h + 0.005 if pillar else max(0.024, job.obj.h)
    if board:
        # Include the low edge of the carried board in the 50 mm margin.
        clearance = 0.050 + 0.32 * job.obj.w
    # The pick tip includes table height and any retry depth. Allow for
    # floating point round-off at the 2 mm lower bound.
    point = np.array([*job.dst, grip + job.z + 0.002 + 1e-12])
    axis = chain(start, base)[-1][1][:, 1]
    jaw = np.arctan2(axis[1], axis[0])
    radial = job.dst - base[0][:2]
    # At full extension a radial lean puts one open finger below the
    # board. Bias the lean along the long edge to reduce that difference.
    across = np.array([np.cos(jaw), np.sin(jaw)])
    lean = radial - (0.35 if pillar else 0.58) * (radial @ across) * across
    if board or job.mode == "roof":
        # Lean across the narrow dimension so the two ends stay level.
        lean = (radial @ across) * across
    for direction in (lean, radial):
        az = np.arctan2(direction[1], direction[0])
        for tilt in np.arange(0, 0.76, 0.025):
            rotation = R_downward(jaw, tilt, az)
            clear = solve_ik(
                base, point + [0, 0, clearance], rotation, start, iterations=0
            )
            # Near full elbow extension joint interpolation bows out by
            # several millimetres, even with perfectly vertical endpoints.
            if clear is None or clear[2] > 2.63:
                continue
            heights = (2 * clearance / 3, clearance / 3, 0) if board else (0.024, 0)
            descent = []
            for height in heights:
                q = solve_ik(
                    base, point + [0, 0, height], rotation, clear, iterations=0
                )
                if q is None:
                    break
                descent.append(q)
            else:
                return clear, descent


def _board_motion(agent, job):
    """Verify all three planks before crossing the table and before descent."""
    from .motion import _grasp, _route, down, move
    from .skills import arms

    c, a = agent.camera, job.obj
    side = job.side or arms(c, a.xy, job.dst)[0]
    yield from agent.switch(side)
    thin = job.mode == "roof"

    def holding():
        gap = 0.088 * agent.aperture(side)
        return (0.45 if thin else 0.35) * a.w < gap < a.w + 0.016

    for attempt in range(2):
        before = agent.camera, agent.camera.rgb.copy()
        hover = down(c, side, a.xy, 0.101, a.jaw, agent.joints(side))
        if hover is None:
            return False
        yield move("hover", side, hover, 1.0)
        if thin:
            yield None
            target = a.jaw + job.turn
            refine_piece(agent.camera, side, a, job.mode)
            job.turn = target - a.jaw
        _, jaw, grip, opening = _grasp(job, side, c, attempt)
        if thin:
            # Pad tips extend past the tool centre. Avoid dragging them
            # across the table when closing on the 13 mm board.
            grip = 0.008 if attempt else 0.0095
        pre = down(c, side, a.xy, grip + 0.030, jaw, hover)
        if pre is None:
            return False
        low = down(c, side, a.xy, grip, jaw, pre)
        if low is None:
            return False
        path = _route(c, side, a.xy, job.dst, jaw, grip, job, low)
        if path is None:
            return False
        yield move("descend", side, pre, opening, 0.068, minimum=4)
        yield move("touch", side, low, opening, 0.041, stay=1, minimum=4)
        yield move("pinch", side, low, 0, 0.04, stay=4)
        yield move("lift", side, path[0], 0, minimum=6)
        yield None
        waypoint = path[0]
        if holding():
            # Bound the peak speed of the smoothstep arc, including short
            # joint moves near full reach.
            travel = np.linalg.norm(job.dst - a.xy)
            yield move(
                "carry",
                side,
                path[1],
                0,
                0.09,
                minimum=int(np.ceil(1.5 * travel / 0.030)),
            )
            yield None
            waypoint = agent.joints(side)
            # Only use fresh RGB as evidence that the source is occupied.
            fresh = _head_changed(agent.camera, *before)
            still = _source(agent.camera, job) if fresh else None
            if holding() and still is None:
                break
            if still:
                _center_pick(job, *still[:2])
        yield move("miss", side, waypoint, 1.0, stay=2)
        if attempt:
            return False
        if not thin:
            yield None
            face = _source(agent.camera, job)
            if face:
                _center_pick(job, *face[:2])

    yield move("approach landing", side, path[2], 0, 0.063, minimum=5)
    yield move("land", side, path[3], 0)
    delivered = True
    if thin:
        yield None
        # A closing gap at touchdown is ambiguous until the hand clears.
        delivered = True if holding() else None
    yield move("release", side, path[3], opening, 0.04)
    yield move("withdraw", side, path[4], opening, 0.082, minimum=6)
    return delivered


def _single(agent, job, relay=True):
    """Coalesce a switch with the next hover, preserving observation barriers."""
    from .motion import transfer as move_piece

    program = (
        _board_motion(agent, job)
        if job.mode in ("board", "roof")
        else move_piece(agent, job, relay)
    )
    returning = {}
    width = None
    landing = clearance = None
    top = job.mode in ("roof", "cap")
    board = job.mode == "board"
    lift_opening = None
    fresh = False
    while True:
        try:
            step = next(program)
        except StopIteration as done:
            return done.value, width
        if step is None:
            # If hover ended exactly at a chunk boundary, act() already
            # supplied a view from the completed pose.
            if not fresh:
                yield None
            fresh = False
            continue
        fresh = False
        if step.label == "descend":
            # Only the empty approach above the last 30 mm of the pickup.
            step = replace(step, speed=0.08)
        if step.label == "lift":
            step = replace(step, speed=0.077, stay=0)
        if step.label == "withdraw":
            step = replace(step, speed=0.098)
        if step.label == "home":
            # Overlap only an empty return and a far, opposite-side hover.
            sign = 1 if "left" in step.goals else -1
            if sign * job.obj.xy[0] > 0.135:
                returning = step.goals
                continue
        if returning:
            step = replace(step, goals=returning | step.goals)
            returning = {}
        if top and step.label == "lift":
            # Ease the thin board and prism off the table before slewing.
            step = replace(step, minimum=12)
        if top and step.label == "carry":
            # Joint distance can be small even for a long, fast lateral arc.
            step = replace(step, minimum=15, speed=0.075)
        if step.label == "touch":
            side, (q, _) = next(iter(step.goals.items()))
            p, r = chain(q, agent.camera.robot[side])[-1]
            grip = p[2] + TIP * r[2, 0]
        # The board needs its full footprint clear at the end of the carry.
        if step.label == ("carry" if board else "approach landing"):
            side, (q, g) = next(iter(step.goals.items()))
            path = _vertical_path(agent.camera, side, job, q, grip)
            if path:
                clearance, descent = path
                landing = descent[-1]
                if board:
                    lift_opening = float(agent.aperture(side))
                    step = replace(step, goals={side: (clearance, g)})
                else:
                    step = replace(step, goals={side: (descent[0], g)}, minimum=6)
        if board and step.label == "approach landing" and landing is not None:
            # Split the vertical stroke to limit bow under joint interpolation.
            yield replace(
                step, goals={side: (descent[0], step.goals[side][1])}, minimum=3
            )
            # Both ends are level but the low long edge seats first. Ease
            # through the measured lift aperture in the last ~22 mm so
            # the deck can level out without being driven into the supports.
            step = replace(
                step,
                label="seat",
                goals={side: (descent[1], max(0, lift_opening - 0.04))},
                minimum=4,
            )
        if landing is not None and step.label in ("land", "release"):
            g = step.goals[side][1]
            if board and step.label == "land":
                g = min(1, lift_opening + 0.04)
            step = replace(step, goals={side: (landing, g)})
        if step.label == "land":
            step = replace(step, speed=0.024, minimum=8, stay=2)
        if step.label == "release":
            # Keep the landing pose fixed while the fingers open.
            step = replace(step, minimum=7, stay=2)
        if step.label == "release" and top:
            side, (q, g) = next(iter(step.goals.items()))
            if job.mode == "cap":
                yield None
            opening = min(g, float(agent.aperture(side)) + 0.055)
            yield replace(
                step, label="unload", goals={side: (q, opening)}, minimum=4, stay=1
            )
            step = replace(step, minimum=8, stay=3)
        if step.label == "withdraw" and top and clearance is not None:
            step = replace(
                step, goals={side: (clearance, step.goals[side][1])}, speed=0.05
            )
        if step.label == "withdraw" and job.mode in ("pillar", "board"):
            # A tilted wrist can sweep a fingertip into the deck when it
            # changes pitch. First retract at the exact release orientation.
            side, (_, g) = next(iter(step.goals.items()))
            q = agent.joints(side)
            base = agent.camera.robot[side]
            p, rotation = chain(q, base)[-1]
            above = p + TIP * rotation[:, 0] + [0, 0, 0.015]
            clear = solve_ik(base, above, rotation, q, iterations=0)
            if clear is not None:
                yield replace(
                    step,
                    label="lift clear",
                    goals={side: (clear, g)},
                    speed=0.04,
                    minimum=3,
                )
                step = replace(step, minimum=4)
            if clearance is not None and job.mode == "pillar":
                yield replace(
                    step, label="lift clear", goals={side: (clearance, g)}, minimum=3
                )
                step = replace(step, minimum=3)
            elif clearance is not None:
                step = replace(step, goals={side: (clearance, g)})
        if step.label in ("hover", "home"):
            fresh = yield from _empty_travel(agent, step)
        else:
            yield step
        if board and step.label == "hover":
            if not fresh:
                yield None
            width = _wrist_deck(agent.camera, agent.last, job)
            fresh = False
        if step.label == "miss":
            landing = clearance = lift_opening = None
        if step.label == "miss" and top:
            # Reacquire with open fingers before the next hover.
            yield None
            _refresh_top(agent.camera, job)
            desired = job.obj.jaw + job.turn
            refine_piece(agent.camera, agent.last, job.obj, job.mode)
            job.turn = desired - job.obj.jaw


def transfer(agent, job, relay=True):
    if isinstance(job, Layer):
        return (yield from _layer(agent, job.board))
    if job.mode not in ("roof", "cap"):
        placed, _ = yield from _single(agent, job, relay)
        return placed
    for attempt in range(2):
        # Refit the now isolated source after the second deck measurement.
        _refresh_top(agent.camera, job)
        before = (agent.camera, agent.camera.rgb.copy()) if job.mode == "roof" else None
        placed, _ = yield from _single(agent, job, relay)
        uncertain = job.mode == "roof" and placed is None
        if not placed and not uncertain:
            return False
        result = yield from _check_top(agent, job, before, uncertain)
        if result is not None:
            return result
        if attempt:
            return False


def _supported_top(deck, obj, center, yaw):
    """Check the central half of the thin board against the measured deck."""
    board, origin, angle, _ = deck
    co, si = np.cos(angle), np.sin(angle)
    offset = abs((center - origin) @ [[co, -si], [si, co]])
    co, si = abs(np.cos(yaw - angle)), abs(np.sin(yaw - angle))
    extent = np.array([obj.l, obj.w]) @ [[co, si], [si, co]] / 4
    return offset[0] <= obj.l / 4 and np.all(
        offset + extent <= [board.obj.l / 2, board.obj.w / 2]
    )


def _check_top(agent, job, before, uncertain=False):
    """Return None only for a recoverable board still visible at the source."""
    from .motion import reset

    yield None
    if uncertain and not _head_changed(agent.camera, *before):
        return False
    intended = unwrap(job.obj.jaw + job.turn - pi / 2, 0, pi)
    first = _placed_pose(agent.camera, agent.last, job)
    measured = None
    if first is not None:
        yield None
        measured = _placed_pose(agent.camera, agent.last, job)
        if measured is not None and (
            np.linalg.norm(measured[0] - first[0]) > 0.004
            or abs(unwrap(measured[1], first[1], pi) - first[1]) > 0.08
        ):
            if job.mode != "roof":
                return False
            # Fingers can crop different edges on successive wrist views.
            # Confirm the board from the unobstructed head view instead.
            measured = None
            uncertain = True
    z = job.z + job.obj.h
    if job.mode != "roof" or not agent.jobs or agent.jobs[0].mode != "cap":
        if measured is None:
            return not uncertain
        delta, yaw = measured
        return (
            np.linalg.norm(delta) <= 0.012
            and abs(unwrap(yaw, intended, pi) - intended) <= 0.17
        )

    # Clear the hand before checking either board, even without wrist RGB.
    wrist = getattr(agent.camera, "wrists", {}).get(agent.last)
    fresh = yield from _empty_travel(agent, reset(agent, [agent.last]))
    agent.last = None
    if not fresh:
        yield None
    c = agent.camera
    changed = _head_changed(c, *before)
    if changed and _source(c, job) is not None:
        return None
    deck = agent.mem.get("tower_deck")
    if deck and not _seated(c, *deck):
        return False
    pose = _roof_pose(c, job, wrist, measured)
    supported = True
    if pose is not None:
        center, yaw, z = pose
        # A radial error alone cannot distinguish slip along the long edge
        # from overhang across the narrow edge. For larger offsets require
        # a complete head fit, supported centre and both visible ends.
        if np.linalg.norm(center - job.dst) > 0.012:
            supported = deck and _supported_top(deck, job.obj, center, yaw)
            uncertain = True
    else:
        center, yaw = job.dst, intended
        if measured is not None:
            delta, angle = measured
            if (
                np.linalg.norm(delta) <= 0.012
                and abs(unwrap(angle, intended, pi) - intended) <= 0.17
            ):
                center, yaw = job.dst + delta, angle
            else:
                # A stable crop of one side can bias both wrist readings.
                uncertain = True
    if uncertain and not (changed and deck):
        return False
    verify = uncertain or (pose is None and measured is None)
    cap = agent.jobs[0]
    if not supported or (changed and verify and not _seated(c, job, center, yaw, z)):
        # Let the withdrawing hand's shadow clear before looking farther
        # back. Check both pale ends under the newly measured tan centre.
        if not deck or cap.obj.xy[0] >= 0:
            return False
        for _ in range(3):
            yield None
        c = agent.camera
        board, origin, angle, height = deck
        axis = np.array([np.cos(angle), np.sin(angle)])
        back = np.array([-axis[1], axis[0]])
        pose = _roof_pose(c, replace(job, dst=origin + 0.010 * back), None, None)
        if pose is None or not _seated(c, *deck):
            return False
        center, yaw, z = pose
        delta = center - origin
        if (
            abs(delta @ axis) > job.obj.l / 4
            or not 0 < delta @ back < board.obj.w / 2
            or not _seated(c, board, center, angle, height)
            or not _seated(c, job, center, yaw, z)
        ):
            return False
    turn = unwrap(yaw, intended, pi) - intended
    if abs(turn) > 0.17:
        return False
    cap.dst = center.copy()
    cap.turn += turn
    cap.z = z
    return True
