"""RGB proposals, metric shape fitting and local, observation-driven refinement."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import pi

import cv2
import numpy as np

K3 = np.ones((3, 3), np.uint8)


@dataclass(eq=False)
class Item:
    xy: np.ndarray
    w: float
    l: float
    h: float
    jaw: float
    color: np.ndarray
    quality: float
    contour: np.ndarray
    solid: float
    fit: float = 0.0
    grasp_offset: np.ndarray = None

    def legacy(self):
        return {
            "xy": self.xy,
            "w": self.w,
            "l": self.l,
            "size": self.h,
            "jaw": self.jaw,
            "color": self.color,
            "solid": self.solid,
            "fit": self.fit,
        }


def background(rgb, mask):
    """Robust quadratic illumination field plus deterministic Lab modes."""
    mask = mask.astype(bool, copy=False)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    h, w = mask.shape
    u, v = np.meshgrid(
        np.linspace(-1, 1, w, dtype="f"), np.linspace(-1, 1, h, dtype="f")
    )
    terms = np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], axis=-1)
    xy = terms[::7, ::7][mask[::7, ::7]]
    vals = lab[::7, ::7][mask[::7, ::7]]
    if len(xy) < 30:
        return np.zeros_like(u), 14
    # Seed the field from the dominant low-gradient material. A least-squares
    # start can put the field between a saturated table and pale clutter.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    variation = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, K3)[::7, ::7][mask[::7, ::7]]
    smooth = variation <= np.percentile(variation, 65)
    bins = (vals[:, 0] // 48 * 256 + vals[:, 1] // 16 * 16 + vals[:, 2] // 16).astype(
        int
    )
    mode = np.bincount(bins[smooth]).argmax()
    core = (bins == mode) & smooth
    pixels = rgb[::7, ::7][mask[::7, ::7]]
    color = np.median(pixels[core], axis=0)
    chroma = np.median(vals[core, 1:], axis=0)
    good = (np.linalg.norm(vals[:, 1:] - chroma, axis=1) < 18) & (
        np.max(abs(pixels - color), axis=1) < 65
    )
    if not 0.28 < good.mean() < 0.78:
        good[:] = True
    scale = np.float32([0.55, 1, 1])
    cluttered = not good.all()
    for _ in range(3):
        coef = np.linalg.lstsq(xy[good], vals[good], rcond=None)[0]
        res = (vals - xy @ coef) * scale
        err = np.linalg.norm(res, axis=1)
        # Do not fit a second material just because it occupies >28% of the ROI.
        cutoff = np.percentile(err, 72)
        if cluttered:
            cutoff = min(cutoff, max(16, np.percentile(err, 42) * 3))
        good = err <= cutoff
    samples = res[good]
    centers = samples[
        np.argsort(samples[:, 0])[np.int32(np.linspace(0, len(samples) - 1, 5))]
    ]
    for _ in range(4):
        ids = ((samples[:, None] - centers) ** 2).sum(2).argmin(1)
        for i in np.unique(ids):
            centers[i] = samples[ids == i].mean(0)
    residual = (lab - (terms.reshape(-1, 6) @ coef).reshape(lab.shape)) * scale
    dev = np.minimum.reduce(
        [cv2.transform((residual - m) ** 2, np.ones((1, 3), "f")) for m in centers]
    )
    dev = np.sqrt(dev)
    return dev, float(
        np.clip(np.percentile(dev[::7, ::7][mask[::7, ::7]], 68) * 1.7, 10, 34)
    )


def edge_maps(rgb):
    blur = cv2.GaussianBlur(rgb, (3, 3), 0.8)
    gray = cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY)
    for low in (20, 55):
        edges = cv2.Canny(gray, low, 2 * low, L2gradient=True)
        for ch in cv2.split(blur):
            edges |= cv2.Canny(ch, low, 2 * low, L2gradient=True)
        yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, K3)
    yield cv2.morphologyEx(cv2.Canny(gray, 12, 26), cv2.MORPH_CLOSE, K3)


def proposals(c):
    robot = c.robot_mask_head()
    roi = np.zeros_like(robot)
    corners = np.array([[-0.545, -0.34], [0.545, -0.34], [0.545, 0.32], [-0.545, 0.32]])
    for h in (0, 0.14):
        c.hull(roi, np.c_[corners, np.full(4, c.z + h)])
    mask = (roi > 0) & (robot == 0)
    dev, threshold = background(c.rgb, mask)
    maps = [
        cv2.morphologyEx(np.uint8(dev > t), cv2.MORPH_CLOSE, K3)
        for t in (threshold, max(22, threshold * 1.65))
    ]
    maps.extend(edge_maps(c.rgb))
    hsv = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV)
    maps.append(np.uint8((hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 75)))
    maps.append(np.uint8((hsv[:, :, 1] < 67) & (hsv[:, :, 2] > 175)))
    # Include achromatic bodies even when a specular highlight splits the
    # contour or illumination makes a white ceramic wall look gray.
    sat, value = hsv[:, :, 1], hsv[:, :, 2]
    neutral = (sat < 60) & (value > 105)
    achromatic_start = len(maps)
    for region in (value < 62, neutral):
        maps.append(cv2.morphologyEx(np.uint8(region), cv2.MORPH_CLOSE, K3))
    # Grain against grain: look for compact changes in local edge energy
    # even when the two median colors are identical.
    gray = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY)
    energy = cv2.blur(cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, K3), (5, 5))
    baseline = cv2.blur(energy, (41, 41))
    texture_index = len(maps)
    maps.append(np.uint8(energy.astype(float) > baseline * 1.55 + 7))
    out = []
    for i, binary in enumerate(maps):
        binary[~mask] = 0
        for t in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(t)
            if not 38 < area < 47000:
                continue
            x, y, w, h = cv2.boundingRect(t)
            if i == texture_index and not (9 <= min(w, h) and max(w, h) <= 65):
                continue
            if achromatic_start <= i < texture_index and (h < 1.1 * w or h < 23):
                continue
            if min(w, h) < 5 or max(w, h) > 390:
                continue
            solid = area / max(1, cv2.contourArea(cv2.convexHull(t)))
            if solid < 0.30:
                continue
            uv = [x + (w - 1) * 0.5, y + (h - 1) * 0.5]
            if robot[int(uv[1]), int(uv[0])]:
                continue
            center = c.xy(uv, 0.022)
            if abs(center[0]) > 0.52 or not -0.33 < center[1] < 0.27:
                # A tall neck projects behind the foot on the table plane.
                if h < 1.3 * w:
                    continue
                center = c.xy(uv, 0.095)
                if abs(center[0]) > 0.46 or not -0.27 < center[1] < 0.26:
                    continue
            points = c.xy(t[:, 0], 0.022)
            (_, (a, b), theta) = cv2.minAreaRect(points.astype("f"))
            lo, hi = sorted([a, b])
            if lo < 0.008 or hi > 0.59:
                continue
            jaw = np.deg2rad(theta) + (pi / 2 if a > b else 0)
            crop = np.zeros((h, w), np.uint8)
            cv2.drawContours(crop, [t - [x, y]], -1, 1, -1)
            yy, xx = np.nonzero(crop)
            step = 1 + len(xx) // 150
            yy, xx = y + yy[::step], x + xx[::step]
            color = np.median(c.rgb[yy, xx], axis=0)
            contrast = min(1, float(dev[yy, xx].mean()) / (threshold * 2))
            quality = (
                solid + 0.36 * contrast + 0.06 * (i < 2) - 0.16 * (center[1] > 0.15)
            )
            if i == texture_index:
                quality -= 0.15
            out.append(
                Item(
                    center,
                    lo,
                    hi,
                    min(0.12, max(0.015, lo * 0.88)),
                    jaw,
                    color,
                    quality,
                    t,
                    solid,
                )
            )
    return sorted(out, key=lambda a: -a.quality)


def cube_outlines(c):
    """Separate neutral lids from shaded sides and tan faces from wood grain."""
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    light, red, yellow = cv2.split(lab)
    local = lab - cv2.blur(lab, (61, 61))
    contrast = local[..., 0]
    neutral = np.hypot(red - 128, yellow - 128) < 12
    dark = (light < 55) | (neutral & (light < 178))
    pale = (contrast > 28) & (yellow > 137)
    grain = (np.linalg.norm(local[..., 1:], axis=2) > 10) | (abs(contrast) > 34)
    robot = c.robot_mask_head()
    for mask in (dark, pale, grain):
        binary = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_CLOSE, K3)
        binary[robot != 0] = 0
        for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv2.boundingRect(t)
            if min(w, h) < 9 or max(w, h) > min(65, 1.85 * min(w, h)):
                continue
            area = cv2.contourArea(t)
            solid = area / max(1, cv2.contourArea(cv2.convexHull(t)))
            if solid < 0.77 or area < 0.5 * w * h:
                continue
            center = c.xy(t[:, 0].mean(0), 0.018)
            if abs(center[0]) > 0.405 or not -0.25 < center[1] < 0.165:
                continue
            crop = np.zeros((h, w), np.uint8)
            cv2.drawContours(crop, [t - [x, y]], -1, 1, -1)
            iy, ix = np.nonzero(crop)
            iy, ix = iy + y, ix + x
            # Reject a shadow without a neutral face or a sharp dark side.
            if mask is dark and (
                np.percentile(contrast[iy, ix], 25) > -28
                or np.mean(neutral[iy, ix]) < 0.12
            ):
                continue
            # Near-black faces have little dynamic range even across
            # the crease. Require a larger luminance step to the table.
            deep = mask is dark and np.median(contrast[iy, ix]) < -55
            if np.ptp(np.percentile(light[iy, ix], [10, 90])) < (6 if deep else 24):
                continue
            _, dims, angle = cv2.minAreaRect(c.xy(t[:, 0], 0.018).astype("f"))
            color = np.median(c.rgb[iy, ix], axis=0)
            yield Item(
                center,
                min(dims),
                max(dims),
                0.018,
                np.deg2rad(angle),
                color,
                solid + 0.34,
                t,
                solid,
            )


def packing_outlines(c):
    """Recover roofs, shoes and narrow handles independently of table color."""
    r, g, b = cv2.split(c.rgb.astype("f"))
    valid = c.robot_mask_head() == 0
    for mask in (
        (r < 76) & (g < 72) & (b < 74),
        (r > np.maximum(g, b) + 34) & (r > g * 1.9),
        (b - g > 8) & (r > b + 32),
        np.minimum(g, b) > r + 19,
        (np.minimum(r, np.minimum(g, b)) > 155) & (abs(r - b) < 52),
        (r > 195) & (g > 148) & (r - b > 44) & (g - b > 17),
        (b > r + 16) & (g > r + 8) & (b > 120),
        (r > 160) & (g > 134) & (g - b > 55) & (r - g < 55),
    ):
        # Bridge highlights and laces without absorbing the nearby shadow.
        mask = cv2.morphologyEx(
            np.uint8(mask), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        mask[~valid] = 0
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(t)
            if not 55 < area < 10500:
                continue
            xy, (w, l), angle = cv2.minAreaRect(c.xy(t[:, 0], 0.022).astype("f"))
            if area < 150 and (min(w, l) > 0.023 or max(w, l) < 0.055):
                continue
            solid = area / max(1, cv2.contourArea(cv2.convexHull(t)))
            jaw = np.deg2rad(angle) + (pi / 2 if w > l else 0)
            x, y, dx, dy = cv2.boundingRect(t)
            region = np.zeros((dy, dx), np.uint8)
            cv2.drawContours(region, [t - [x, y]], -1, 1, -1)
            color = np.median(c.rgb[y : y + dy, x : x + dx][region > 0], axis=0)
            yield Item(
                np.array(xy),
                min(w, l),
                max(w, l),
                0.022,
                jaw,
                color,
                solid + 0.35,
                t,
                solid,
            )


def shaft_center(c, mid, jaw, hammer):
    """Center on the bright shaft independently of its cast shadow and head."""
    normal = np.array([np.cos(jaw), np.sin(jaw)])
    along = np.linspace(-0.018, 0.018, 19)[:, None, None] * normal[::-1] * [-1, 1]
    offsets = np.arange(-20, 21) * 0.001
    xy = mid + along + offsets[:, None] * normal
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + 0.011)]))
    rgb = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    r, g, b = cv2.split(rgb.astype("f"))
    signal = (
        (r > 174) & (g > 124) & (r - b > 45)
        if hammer
        else (g > 148) & (b > 149) & (b > r - 30)
    )
    spans = signal.sum(1)
    good = (spans >= 5) & (spans <= 25) & ~signal[:, 0] & ~signal[:, -1]
    if good.sum() < 6:
        return mid
    shift = np.median(signal[good] @ offsets / spans[good])
    return mid + normal * np.clip(shift, -0.009, 0.009)


def packing_tip(c, a, role):
    """Resolve the sign of a long axis with role-specific RGB evidence."""
    normal = np.array([np.cos(a.jaw), np.sin(a.jaw)])
    axis = normal[::-1] * [-1, 1]
    t = np.linspace(-0.68, 0.68, 55)
    xy = (
        a.xy
        + t[:, None, None] * a.l * axis
        + np.arange(-21, 22)[:, None] * 0.001 * normal
    )
    uv = c.project(np.dstack([xy, np.full(xy.shape[:2], c.z + a.h)])).astype("f")
    r, g, b = cv2.split(cv2.remap(c.rgb, uv, None, cv2.INTER_LINEAR).astype("f"))
    mask = cv2.remap(c.robot_mask_head(), uv, None, cv2.INTER_NEAREST)
    if role == "car":
        # On a light body, the dark glass canopy ends earlier at the
        # hood than at the trunk. Use an interior strip to avoid wheels.
        strip = ((r + g + b) / 3)[:, 10:-10].mean(1)
        ends = (abs(t) > 0.20) & (abs(t) < 0.42)
        hood = [strip[ends & (sign * t > 0)].mean() for sign in (-1, 1)]
        if max(hood) > 115 and abs(hood[1] - hood[0]) > 14 and not mask[ends].any():
            return np.sign(hood[1] - hood[0]) * axis
        return None
    if role == "hammer":
        # A segmented wood shaft can omit the entire transverse metal
        # head. Search just beyond either end for an achromatic crossbar.
        metal = (r < 130) & (abs(r - b) < 34) & (mask == 0)
        scores = [metal[t * sign > 0.32].sum(1).max() for sign in (-1, 1)]
        if max(scores) > 19 and abs(scores[1] - scores[0]) > 10:
            return np.sign(scores[1] - scores[0]) * axis
        return None
    if role == "shoe":
        # A heel cavity is darker than the material on *both* sides.
        # Ignore the gripper and compare along the shoe, across several
        # scales, so a dark sidewall alone cannot reverse the turn.
        valid = mask == 0
        if a.color[0] > a.color[2] + 25:
            valid &= (r > g * 1.8) & (r > b * 1.6)
        contrast = np.zeros_like(r)
        for d in (6, 8, 10):
            inside = valid[d:-d] & valid[: -2 * d] & valid[2 * d :]
            dip = np.minimum(r[: -2 * d], r[2 * d :]) - r[d:-d]
            contrast[d:-d] = np.maximum(contrast[d:-d], np.where(inside, dip, 0))
        contrast[abs(t) > 0.40] = 0
        _, peak, _, (_, i) = cv2.minMaxLoc(cv2.blur(contrast, (13, 5)))
        # The fitted center moves away from a clipped end.
        clipped = (mask[t < -0.3] > 0).mean() - (mask[t > 0.3] > 0).mean()
        heel = t[i] + 0.16 * clipped
        if peak > 24 and abs(heel) > 0.075:
            return -np.sign(heel) * axis
        return None

    widths = ((g > 135) & (b > 110) & (b > r - 65)).sum(1)
    handle = np.median(widths[abs(t) < 0.2])
    thin = (widths >= 3) & (widths < min(12, 0.6 * handle)) & ~mask.any(1)
    difference = thin[t > 0.32].sum() - thin[t < -0.32].sum()
    if abs(difference) >= 4:
        return np.sign(difference) * axis
    # A colored electric handle can end at the fingers with the whole
    # white stem hidden. The unobscured blunt end is then the base.
    clipped = (mask[t > 0.3] > 0).mean() - (mask[t < -0.3] > 0).mean()
    if abs(clipped) > 0.35 and a.color[2] > a.color[0] + 24:
        return np.sign(clipped) * axis


def unique(items, min_dist=0.016, limit=30, ratio=0.48):
    kept = []
    for a in sorted(items, key=lambda a: -a.quality):
        if all(
            np.linalg.norm(a.xy - b.xy) > max(min_dist, ratio * max(a.w, b.w))
            for b in kept
        ):
            kept.append(a)
            if len(kept) >= limit:
                break
    return kept


def fit_circle_3d(c, contour, z_rel):
    """Fit the horizontal rim in the ray/plane intersection, trimming outliers."""
    points = c.xy(contour[:, 0], z_rel)
    keep = np.ones(len(points), bool)
    for _ in range(2):
        p = points[keep]
        coeff = np.linalg.lstsq(
            np.column_stack((p, np.ones(len(p)))), (p * p).sum(1), rcond=None
        )[0]
        center = coeff[:2] / 2
        r = np.linalg.norm(points - center, axis=1)
        radius = np.median(r)
        err = abs(r - radius)
        keep = err <= max(0.0015, 2 * np.median(err))
    return center, 2 * radius, float(err.mean() / max(0.001, radius))


ANGLES = np.arange(24) * pi / 12
DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
VERTS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0, 1)])


def fit_cube_3d(c, contour, center, width):
    """Batched silhouette support fit. Search yaw and iteratively update scale and xy."""
    angles = np.arange(-9, 10) * pi / 36
    verts = np.broadcast_to(VERTS, (len(angles), 8, 3)).copy()
    u, v = np.cos(angles)[:, None], np.sin(angles)[:, None]
    verts[:, :, 0] = VERTS[:, 0] * u - VERTS[:, 1] * v
    verts[:, :, 1] = VERTS[:, 0] * v + VERTS[:, 1] * u
    obs = (contour[:, 0] @ DIRS).max(0) + 0.28
    xy = np.tile(center, (len(angles), 1))
    widths = np.full(len(angles), width, dtype=float)
    for i in range(4):
        xyz = np.column_stack((xy, np.full(len(angles), c.z)))
        support = (c.project(xyz[:, None] + widths[:, None, None] * verts) @ DIRS).max(
            1
        )
        diff = obs - support
        if i == 3:
            break
        widths *= np.clip(obs.mean() / np.maximum(0.1, support.mean(1)), 0.72, 1.28)
        xy = c.xy(c.project(xyz) + diff @ DIRS.T / 12)
    errors = np.sqrt((diff * diff).mean(1))
    j = errors.argmin()
    return xy[j], widths[j], angles[j], errors[j]


def select_consistent_group(items, n=3, same_color=False, size_weight=3.8):
    options = unique(items, min_dist=0.026, limit=18, ratio=0.94)

    def score(group):
        sizes = np.log([a.w for a in group])
        cost = size_weight * np.std(sizes)
        if same_color:
            cost += np.linalg.norm(np.std([a.color for a in group], 0)) / 125
        return sum(a.quality for a in group) - cost

    if len(options) <= n:
        return options
    return list(max(combinations(options, n), key=score))


def blocks(c, items, language=False, align=False, return_pool=False):
    candidates = []
    bins = {}
    strict = not (language or align)
    if strict:
        # A cap or label on an elongated item can be square on its own.
        # Exclude only pixels inside a well-supported elongated parent.
        elongated = np.zeros(c.rgb.shape[:2], np.uint8)
        for parent in items:
            if (
                0.084 < parent.l < 0.235
                and parent.l > 2.65 * parent.w
                and parent.solid > 0.76
            ):
                cv2.drawContours(elongated, [parent.contour], -1, 1, -1)
        # Spend the bounded fit budget on compact, central proposals first.
        items = sorted(
            items,
            key=lambda a: (
                0.55 * abs(np.log(a.w / 0.034))
                + 0.35 * abs(np.log(a.l / a.w / 1.36))
                + max(0, abs(a.xy[0]) - 0.30)
                + max(0, abs(a.xy[1] + 0.06) - 0.12)
                - a.quality
            ),
        )
    for a in items:
        if not (
            0.016 < a.w < 0.079 and a.l < 0.103 and a.l / a.w < 2.15 and a.solid > 0.66
        ):
            continue
        if strict:
            u, v = np.int32(np.mean(a.contour[:, 0], axis=0))
            if elongated[v, u]:
                continue
        key = tuple(np.round(a.xy / 0.022))
        if bins.get(key, 0) >= 4 or len(candidates) >= 80:
            continue
        bins[key] = bins.get(key, 0) + 1
        xy, w, yaw, error = fit_cube_3d(c, a.contour, a.xy, a.w)
        if not 0.016 < w < 0.062:
            continue
        score = (
            a.quality
            - 0.43 * abs(np.log(w / (0.035 if language or align else 0.029)))
            - 0.32 * error
        )
        score -= 1.65 * max(0, abs(xy[0]) - 0.29) + 3 * max(
            0, abs(xy[1] + 0.06) - 0.115
        )
        if strict:
            # Raw contours include side faces. Test squareness against the
            # projected box at its fitted yaw rather than an image-space square.
            if error > 1.85 or a.solid < 0.73 or a.l / a.w > 1.98 or w > 0.047:
                continue
            score -= (
                0.37 * error
                + 0.66 * abs(np.log(w / 0.025))
                + 0.65 * max(0, a.l / a.w - 1.50)
            )
            score -= 3.3 * max(0, abs(xy[0]) - 0.28) + 4 * max(
                0, abs(xy[1] + 0.055) - 0.105
            )
        if language or align:
            score += 0.52 * (np.ptp(a.color) / 255)
        if align:
            score += (min(a.color[0], a.color[2]) - a.color[1]) / 190
        candidates.append(
            Item(xy, w, w, w, yaw, a.color, score, a.contour, a.solid, error)
        )
    if return_pool:
        return unique(candidates, 0.023)
    return select_consistent_group(
        candidates, same_color=align, size_weight=5.4 if strict else 3.8
    )


def circles(c, items, lo=0.063, hi=0.215, aspect=0.42):
    out = []
    for a in items:
        if not (0.72 * lo < a.w < 1.3 * hi and a.l < 1.65 * a.w and a.solid > 0.72):
            continue
        _, (b, d), _ = cv2.fitEllipse(a.contour)
        if min(b, d) < 0.42 * max(b, d):
            continue
        xy, w, err = fit_circle_3d(c, a.contour, aspect * a.w)
        if not lo < w < hi or err > 0.19:
            continue
        xy, w, err = fit_circle_3d(c, a.contour, aspect * w)
        score = a.quality - 4 * err - 0.19 * abs(np.log(w / np.sqrt(lo * hi)))
        score -= 2 * max(0, abs(xy[1] + 0.045) - 0.135)
        out.append(
            Item(xy, w, w, aspect * w, 0, a.color, score, a.contour, a.solid, err)
        )
    return unique(out, ratio=0.60)


class RimSpan(float):
    """Jaw command for _grasp (0.44 times span), retaining the physical lip."""

    def __new__(cls, diameter, observed=False, inset=0.0035):
        span = super().__new__(cls, (diameter - 2 * inset) / 0.88)
        span.diameter = diameter
        span.observed = observed
        span.inset = inset
        return span


def wrist_servo_refine(c, side, xy, z_rel, width, jaw, round_rim=False, placing=False):
    """Chamfer match the top perimeter, ignoring fingers and unsupported arcs."""
    cube = not round_rim and width <= 0.058
    contact = round_rim and not placing and isinstance(width, RimSpan)
    if contact:
        # transfer observes a second pickup hover only after the aperture
        # check failed. Keep the radius prior independent of both insets.
        inset = 0.0075 if width.observed else 0.0035
        width = RimSpan(width.diameter, True, inset)

    def fallback():
        # A held block can completely cover the target in the wrist
        # camera. Only accept an independently supported head outline.
        if cube and placing:
            from .stacking import perimeter_center

            center = perimeter_center(c, xy, z_rel, width, jaw, False)
            if center is not None and 0.0015 < np.linalg.norm(center - xy) < min(
                0.011, 0.38 * width
            ):
                return center, width, jaw
        return xy, width, jaw

    if round_rim and placing:
        # Undo the lip clearance adjustment from rim_job. All nested
        # bowls share a diameter and the same estimated height.
        z_rel += 0.31 * 0.42 * width - 0.005
    half = max(0.052, 0.65 * width + 0.023)
    patch, valid = c.wrist_metric_patch(side, xy, z_rel, half, 1000, True)
    maps = edge_maps(patch)
    edges = next(maps)
    small_pick = cube and not placing and width < 0.036
    if small_pick:
        # The crease between a black lid and its shaded wall can be
        # weaker than the cast shadow. Require a square below, as usual.
        next(maps)
        edges |= next(maps)
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
    edges[valid == 0] = 0
    if np.count_nonzero(edges) < 16:
        return fallback()
    dist = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    n = len(dist) // 2
    dist[valid == 0] = 5
    angle = np.arange(64) * 2 * pi / 64
    if round_rim:
        outline = np.stack((np.cos(angle), np.sin(angle)), 1) * 0.5
        rotations = [0.0]
    else:
        outline = np.stack((np.cos(angle), np.sin(angle)), 1)
        outline /= 2 * np.max(abs(outline), axis=1, keepdims=True)
        rotations = jaw + (
            np.linspace(-0.48, 0.48, 13) if small_pick else np.linspace(-0.20, 0.20, 7)
        )
    templates = []
    # Search the physical lip, independently of the inward jaw command.
    # Plain spans without an inset still use the 88% calibration.
    rim_pick = contact or (
        round_rim and not placing and abs(0.42 * 0.88 * width - z_rel) < 0.005
    )
    diameter = width.diameter if contact else (width * 0.88 if rim_pick else width)
    scales = (0.92, 1, 1.08)
    if rim_pick:
        scales = np.linspace(0.92, 1.08, 17) if contact else np.linspace(0.95, 1.05, 11)
    for a in rotations:
        for scale in scales:
            r = np.array([[np.cos(a), -np.sin(a)], [-np.sin(a), -np.cos(a)]])
            templates.append((outline @ r * diameter * scale * 1000, scale, a))
    points = np.stack([t[0] for t in templates])
    best = np.array([0.0, 0.0])
    # A 3 mm grid can skip the only basin supporting all four short
    # edges, especially on the second placement. Search at pixel pitch.
    search = ((12, 1),) if cube and placing else ((15, 3), (3, 1))
    for delta, step in search:
        grid = np.arange(-delta, delta + 1, step)
        offsets = best + np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        uv = (
            np.rint(points[:, None] + offsets[None, :, None] + n)
            .astype(int)
            .clip(0, 2 * n)
        )
        d = dist[uv[..., 1], uv[..., 0]]
        visible = valid[uv[..., 1], uv[..., 0]] > 0
        costs = np.minimum(d, 4).mean(2)
        if cube or rim_pick or placing:
            # A finger can cover an entire edge. Charge for missing data
            # without pulling the template off the three visible sides.
            costs -= 1.8 * (~visible).mean(2)
        costs += (0.018 if cube else 0.034) * np.linalg.norm(offsets, axis=1)
        costs += np.array([abs(s - 1) * 1.4 for _, s, _ in templates])[:, None]
        i, j = np.unravel_index(np.argmin(costs), costs.shape)
        best = offsets[j]
    if contact and np.mean(visible[i, j]) < 0.72:
        # A wide bowl often extends beyond the wrist crop. A partial arc
        # can constrain translation but cannot independently fix radius.
        i = len(templates) // 2
        j = costs[i].argmin()
        hits = d[i, j] < 2
        if (
            hits.sum() >= max(21, 0.72 * visible[i, j].sum())
            and sum(hits.reshape(8, 8).mean(1) >= 0.5) >= 3
            and np.linalg.norm(offsets[j]) < 12
        ):
            return xy + offsets[j] * [0.001, -0.001], width, jaw
        return fallback()
    if np.mean(d[i, j] < 2) < (0.5 if placing else 0.42) or costs[i, j] > 2.4:
        return fallback()
    if cube:
        # Texture stripes and the edge of the held block can support one
        # long segment. Require evidence in both perpendicular directions.
        hits = np.roll(d[i, j] < 2, 8).reshape(4, 16).mean(1)
        if min(hits[::2].max(), hits[1::2].max()) < 0.42:
            return fallback()
        if small_pick and (
            sum(hits > 0.4) < 3 or np.linalg.norm(best) > 0.55 * width * 1000
        ):
            return fallback()
        if placing and (
            sum(hits > 0.4) < 3 or np.linalg.norm(best) > 0.38 * width * 1000
        ):
            return fallback()
    _, scale, a = templates[i]
    if rim_pick or (round_rim and placing):
        # On a partial arc a change in radius looks like a translation.
        # Refine the head estimate only with support around the circle.
        hits = (d[i, j] < 2).reshape(8, 8).mean(1)
        if np.count_nonzero(hits >= 0.5) < 5:
            return fallback()
        if rim_pick:
            # The shared gripper consumes a span, not a diameter. Pass
            # the measured radius through without damping it a second time.
            if np.count_nonzero(hits >= 0.5) >= 6 and abs(scale - 1) > 0.015:
                bound = 0.012 if contact else 0.010
                measured = np.clip(
                    diameter * scale, z_rel / 0.42 - bound, z_rel / 0.42 + bound
                )
                width = (
                    RimSpan(measured, True, width.inset) if contact else measured / 0.88
                )
            if contact:
                return xy + best * [0.001, -0.001], width, jaw
            scale = 1
    return (
        xy + best * [0.001, -0.001],
        width * (1 + 0.6 * (scale - 1)),
        jaw if round_rim else a,
    )


def _hidden_rim(c, group, diameter):
    """Use two agreeing bowls to look for the visible arc behind a gripper."""
    height = 0.42 * diameter
    ppm = 500
    corners = np.float32([[0, 0], [520, 0], [520, 290], [0, 290]])
    xy = (corners - [260, 120]) * [1 / ppm, -1 / ppm]
    uv = c.project(np.c_[xy, np.full(4, c.z + height)])
    transform = cv2.getPerspectiveTransform(uv.astype("f"), corners)
    rgb = cv2.warpPerspective(c.rgb, transform, (520, 290))
    valid = cv2.warpPerspective(255 - c.robot_mask_head(), transform, (520, 290))
    edges = cv2.Canny(rgb, 32, 72)
    edges[cv2.erode(valid, K3) < 250] = 0
    radius = round(ppm * diameter / 2)
    kernel = np.zeros((2 * radius + 1,) * 2, np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1, 1)
    edges = cv2.dilate(edges, K3)
    score = cv2.filter2D(
        edges.astype("f") / 255,
        -1,
        kernel / kernel.sum(),
        borderType=cv2.BORDER_CONSTANT,
    )
    # In a textured scene, dozens of fully visible patches can outvote
    # a half-hidden lip. Rank only circles crossing the projected fingers.
    visibility = cv2.filter2D(
        np.float32(valid > 250),
        -1,
        kernel / kernel.sum(),
        borderType=cv2.BORDER_CONSTANT,
    )
    score /= np.maximum(0.5, visibility)
    score[(visibility > 0.95) | (visibility < 0.38)] = 0
    color = np.mean([a.color for a in group], axis=0)
    # A noisy table can support most of a ring. Check its exposed
    # interior before suppressing any neighboring center hypotheses.
    visible = np.float32(valid > 250)
    matches = visible * (np.linalg.norm(rgb - color, axis=2) < 75)
    window = (radius, radius)
    score *= cv2.blur(matches, window) / np.maximum(cv2.blur(visible, window), 0.28)
    for a in group:
        center = np.rint(a.xy * [ppm, -ppm] + [260, 120]).astype(int)
        cv2.circle(score, center, int(1.8 * radius), 0, -1)
    angle = np.arange(80) * pi / 40
    ring = radius * np.stack([np.cos(angle), np.sin(angle)], 1)
    for _ in range(6):
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        if peak < 0.34:
            break
        cv2.circle(score, (x, y), radius, 0, -1)
        if not radius <= x < 520 - radius or not radius <= y < 290 - radius:
            continue
        xx, yy = np.rint(ring + [x, y]).astype(int).T
        seen = valid[yy, xx] > 250
        hits = edges[yy, xx] > 0
        if seen.mean() > 0.94 or hits.mean() < 0.66 * seen.mean():
            continue
        xx, yy = np.rint(0.6 * ring + [x, y]).astype(int).T
        inside = rgb[yy, xx][valid[yy, xx] > 250]
        if len(inside) < 25 or np.linalg.norm(np.median(inside, 0) - color) > 55:
            continue
        xy = (np.array([x, y]) - [260, 120]) * [1 / ppm, -1 / ppm]
        contour = c.project(np.c_[xy + ring / ppm, np.full(80, c.z + height)])
        return Item(
            xy,
            diameter,
            diameter,
            height,
            0,
            color,
            peak,
            np.int32(contour[:, None]),
            1,
        )


def bowls(c, items, return_pool=False):
    """Add partially occluded rims using a metric Hough vote and radial edge support."""
    pool = [
        a for a in circles(c, items, 0.076, 0.229) if a.fit < 0.115 and a.solid >= 0.76
    ]
    ppm, h = 500, 0.055
    corners = np.array([[-0.56, 0.29], [0.56, 0.29], [0.56, -0.37], [-0.56, -0.37]])
    uv = c.project(np.c_[corners, np.full(4, c.z + h)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), np.float32([[0, 0], [560, 0], [560, 330], [0, 330]])
    )
    rgb = cv2.warpPerspective(c.rgb, H, (560, 330))
    valid = cv2.warpPerspective(255 - c.robot_mask_head(), H, (560, 330))
    gray = cv2.GaussianBlur(
        cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 5), (5, 5), 1.15
    )
    votes = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        1.1,
        38,
        param1=42,
        param2=22,
        minRadius=18,
        maxRadius=60,
    )
    if votes is not None:
        angles = np.arange(80) * pi / 40
        unit = np.stack([np.cos(angles), np.sin(angles)], 1)
        edges = cv2.Canny(gray, 20, 42)
        d = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
        for x, y, r in votes[0, :32]:
            if min(x, 560 - x, y, 330 - y) < r or not valid[int(y), int(x)]:
                continue
            # Compare the proposed rim with neighboring concentric circles.
            radii = r + np.arange(-6, 7)
            px = np.rint([x, y] + unit[None] * radii[:, None, None]).astype(int)
            xx, yy = px[:, :, 0].clip(0, 559), px[:, :, 1].clip(0, 329)
            support = ((d[yy, xx] < 1.6) & (valid[yy, xx] > 0)).mean(1)
            j = np.argmax(support[3:-3]) + 3
            arcs = ((d[yy[j], xx[j]] < 1.6) & (valid[yy[j], xx[j]] > 0)).reshape(8, 10)
            if support[j] < 0.53 or np.count_nonzero(arcs.mean(1) > 0.4) < 5:
                continue
            w = 2 * radii[j] / ppm
            # The Hough image is rectified at h, so its metric scale
            # changes when projecting the circle back to the rim plane.
            camera_z = c.org[2] - c.z
            w *= camera_z / (camera_z - h + 0.42 * w)
            if not 0.076 < w < 0.229:
                continue
            xy = np.array([x / ppm - 0.56, 0.29 - y / ppm])
            xy = c.xy(c.project([*xy, c.z + h]), w * 0.42)
            core = int(r * 0.48)
            color = np.median(
                rgb[int(y) - core : int(y) + core, int(x) - core : int(x) + core],
                axis=(0, 1),
            )
            ring = np.rint([x, y] + unit * radii[j] * 1.18).astype(int)
            surround = rgb[ring[:, 1].clip(0, 329), ring[:, 0].clip(0, 559)]
            contrast = np.linalg.norm(color - np.median(surround, axis=0))
            quality = (
                1.25 * support[j]
                - 0.74 * np.mean(support[[0, 1, -2, -1]])
                - 0.32 * abs(np.log(w / 0.132))
            )
            quality += min(0.46, contrast / 210)
            quality -= 2 * max(0, abs(xy[1] + 0.04) - 0.13)
            contour = c.project(
                np.c_[xy + unit * w * 0.5, np.full(len(unit), c.z + w * 0.42)]
            )
            pool.append(
                Item(
                    xy, w, w, w * 0.42, 0, color, quality, np.int32(contour[:, None]), 1
                )
            )
    if return_pool:
        return unique(pool, ratio=0.60)
    # A clock or a plate can be a stronger single circle than any bowl.
    # Require mutual agreement on diameter as well as interior appearance.
    group = select_consistent_group(pool, same_color=True, size_weight=9)
    if not group:
        return []
    diameter = np.median([a.w for a in group])
    color = np.median([a.color for a in group], axis=0)
    # Slightly clipped lips still constrain the center. Use the group
    # diameter for parallax and the radius of both grasp and release.
    same = [
        a
        for a in group
        if abs(a.w - diameter) < 0.16 * diameter
        and np.linalg.norm(a.color - color) < 100
    ]
    if not same:
        return []
    # If both edges of the painted lip are visible, pinch between
    # them. A single inner edge systematically underestimates the radius.
    diameters = []
    for a in same:
        widths = [a.w]
        for b in items:
            if (
                b.solid < 0.9
                or abs(b.w - diameter) > 0.033
                or np.linalg.norm(b.xy - a.xy) > 0.095
            ):
                continue
            center, w, err = fit_circle_3d(c, b.contour, a.h)
            if (
                err < 0.035
                and np.linalg.norm(center - a.xy) < 0.006
                and abs(w - a.w) < 0.014
            ):
                widths.append(w)
        diameters.append((min(widths) + max(widths)) / 2)
    diameter = np.clip(np.median(diameters), 0.08, 0.22)
    height = 0.42 * diameter
    result = [
        replace(
            a,
            xy=c.xy(c.project([*a.xy, c.z + a.h]), height),
            w=diameter,
            l=diameter,
            h=height,
        )
        for a in same
    ]
    if len(result) == 2:
        extra = _hidden_rim(c, result, diameter)
        if extra is not None:
            result.append(extra)
    return result
