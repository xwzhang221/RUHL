"""Pad row geometry and procedural glyph matching. No stored exemplars."""

from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from .vision import Item, circles, proposals, unique


def _pad_edges(c, chroma=False):
    """Recover separate rims when texture or shadows connect adjacent pads."""
    # Rectify at the support surface before looking for circular arcs.
    xy = np.float32([[-0.31, 0.21], [0.31, 0.21], [0.31, -0.21], [-0.31, -0.21]])
    uv = c.project(np.c_[xy, np.full(4, c.z + 0.003)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), np.float32([[0, 0], [496, 0], [496, 336], [0, 336]])
    )
    tile = cv2.warpPerspective(c.rgb, H, (496, 336))
    if chroma:
        # Pale wood on pale wood may differ only in hue. Remove common
        # illumination before voting for rims in the rectified view.
        rgb = tile.astype("f")
        residual = rgb - rgb.mean(axis=2, keepdims=True)
        background = np.median(residual[::4, ::4], axis=(0, 1))
        gray = np.uint8(
            np.minimum(255, 10 * np.linalg.norm(residual - background, axis=2))
        )
    else:
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1)
    votes = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        1,
        36,
        param1=55,
        param2=21,
        minRadius=17,
        maxRadius=37,
    )
    if votes is None:
        return
    theta = np.arange(48) * np.pi / 24
    rays = np.stack([np.cos(theta), np.sin(theta)], 1)
    for u, v, r in votes[0, :20]:
        if min(u, 496 - u, v, 336 - v) < r + 4:
            continue

        def sample(radius, u=u, v=v):
            x, y = np.rint([u, v] + rays * radius).astype(int).T
            return tile[y, x].astype(float)

        inner = sample(r * 0.68)
        color = np.median(inner, axis=0)
        if np.median(np.linalg.norm(inner - color, axis=1)) > 35:
            continue
        contrast = sample(r + 3) - color
        if chroma:
            contrast -= contrast.mean(1, keepdims=True)
        if np.mean(np.linalg.norm(contrast, axis=1) > (6 if chroma else 27)) < 0.52:
            continue
        center = np.array([u - 248, 168 - v]) / 800
        points = center + rays * r / 800
        contour = np.rint(
            c.project(np.c_[points, np.full(len(points), c.z + 0.003)])
        ).astype(np.int32)
        yield Item(center, r / 400, r / 400, 0.003, 0, color, 0.76, contour[:, None], 1)


def _rim_row(c):
    """Vote for a regular row using weak edges shared by several rims."""
    corners = np.float32([[-0.30, 0.13], [0.30, 0.13], [0.30, -0.22], [-0.30, -0.22]])
    uv = c.project(np.c_[corners, np.full(4, c.z + 0.003)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), np.float32([[0, 0], [300, 0], [300, 175], [0, 175]])
    )
    rgb = cv2.warpPerspective(c.rgb, H, (300, 175))
    smooth = cv2.GaussianBlur(rgb, (5, 5), 0.95)
    edge = (
        cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        .max(2)
        .astype("f")
    )
    edge = np.log1p(edge)
    y, x = np.mgrid[20:151, 143:158]
    best = -np.inf
    # Reward edges at the perimeter relative to the inner disk and
    # outer ring. Require individual support even for a strong row fit.
    radial = np.hypot(*np.mgrid[-27:28, -27:28])
    for r in range(14, 23):
        rim = abs(radial - r) < 1.3
        inner = radial < r - 3
        outer = (radial >= r + 3) & (radial <= r + 5)
        kernel = (
            rim / rim.sum() - 0.72 * inner / inner.sum() - 0.28 * outer / outer.sum()
        )
        score = cv2.filter2D(edge, -1, kernel.astype("f"))
        for pitch in range(2 * r, 2 * r + 7):
            for n in (4, 5):
                dx = (np.arange(n) - (n - 1) / 2) * pitch
                votes = np.array([score[y, np.rint(x + v).astype(int)] for v in dx])
                support = votes.mean(0) + 0.35 * votes.min(0) + 0.05 * (n - 4)
                ij = np.unravel_index(support.argmax(), support.shape)
                if support[ij] > best:
                    best = support[ij]
                    winner = (x[ij] + dx, y[ij], r, votes[:, ij[0], ij[1]])
    u, v, r, votes = winner
    if best < 0.48 or votes.min() < 0.18:
        return []
    result = []
    theta = np.arange(48) * np.pi / 24
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    for x0 in u:
        xy = np.array([x0 - 150, 65 - v]) / 500
        contour = c.project(np.c_[xy + unit * r / 500, np.full(len(unit), c.z + 0.003)])
        color = np.median(
            rgb[v - 7 : v + 8, round(x0) - 7 : round(x0) + 8], axis=(0, 1)
        )
        result.append(
            Item(
                xy,
                r / 250,
                r / 250,
                0.003,
                0,
                color,
                best,
                np.rint(contour).astype(np.int32)[:, None],
                1,
            )
        )
    return result


def pads(c, items):
    candidates = [
        p
        for p in circles(c, items, 0.041, 0.096, 0.05)
        if abs(p.xy[0]) < 0.245 and -0.17 < p.xy[1] < 0.08
    ]
    if len(candidates) < 5 or not any(
        sum(abs(p.xy[1] - a.xy[1]) < 0.012 for a in candidates) >= 5 for p in candidates
    ):
        candidates = unique(
            candidates + [p for p in _pad_edges(c) if p.xy[1] < 0.08], 0.028, 24
        )
    if not any(
        sum(abs(p.xy[1] - a.xy[1]) < 0.012 for a in candidates) >= 4 for p in candidates
    ):
        candidates = unique(
            candidates + [p for p in _pad_edges(c, chroma=True) if p.xy[1] < 0.08],
            0.028,
            24,
        )
    best, chosen = -np.inf, []
    for anchor in candidates:
        row = sorted(
            [
                p
                for p in candidates
                if abs(p.xy[1] - anchor.xy[1]) < 0.012
                and abs(p.w - anchor.w) < 0.018
                and np.linalg.norm(p.color - anchor.color) < 80
            ],
            key=lambda a: a.xy[0],
        )
        for n in (5, 4):
            for seq in combinations(row, n):
                x = np.array([p.xy[0] for p in seq])
                spacing = np.diff(x)
                if not 0.045 < spacing.mean() < 0.11 or np.ptp(spacing) > 0.016:
                    continue
                score = (
                    2 * n
                    - 60 * spacing.std()
                    - 8 * abs(x.mean())
                    + np.mean([p.quality for p in seq])
                )
                if score > best:
                    best, chosen = score, seq
    if chosen:
        # The pads share a row and pitch. Suppress ellipse jitter, but never
        # extrapolate a missing pad or pull a real center far from its fit.
        coords = np.array([a.xy for a in chosen])
        # A shadow along one edge can move even a good ellipse. Include
        # the centroid of the wooden face only when it fills the rim.
        for i, pad in enumerate(chosen):
            x, y, w, h = cv2.boundingRect(pad.contour)
            roi = c.rgb[y : y + h, x : x + w].astype("f")
            v, u = np.nonzero(np.linalg.norm(roi - pad.color, axis=2) < 45)
            if 0.56 * w * h < len(u) < 0.86 * w * h:
                face = c.xy(np.column_stack((u + x, v + y)), 0.003).mean(0)
                if np.linalg.norm(face - pad.xy) < 0.003:
                    coords[i] = (face + pad.xy) * 0.5
        index = np.arange(len(chosen))
        # A clipped middle rim biases both adjacent differences. Fit all
        # baselines, including the much more accurate end-to-end pitch.
        i, j = np.triu_indices(len(chosen), 1)
        pitch = np.median((coords[j, 0] - coords[i, 0]) / (j - i))
        if len(chosen) == 4 and abs(coords[:, 0].mean()) > 0.3 * pitch:
            # A faint end pad can leave a regular but off-center row.
            # Accept a longer fit only if all five rims have edge support.
            rims = _rim_row(c)
            if len(rims) == 5:
                return rims
        line = np.column_stack(
            (
                np.median(coords[:, 0] - pitch * index) + pitch * index,
                np.full(len(index), np.median(coords[:, 1])),
            )
        )
        chosen = [
            replace(a, xy=a.xy + np.clip(q - a.xy, -0.004, 0.004))
            for a, q in zip(chosen, line)
        ]
    return chosen or _rim_row(c)


def normalize(mask):
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return np.zeros((40, 40), np.uint8), 0.0
    s = 36 / max(w, h)
    affine = np.float32(
        [[s, 0, 20 - s * (x + w * 0.5)], [0, s, 20 - s * (y + h * 0.5)]]
    )
    return cv2.warpAffine(mask, affine, (40, 40), flags=cv2.INTER_NEAREST), w / h


@lru_cache(None)
def glyphs():
    masks, aspects, labels = [], [], []
    for d in range(10):
        for font in (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        ):
            for stroke in (4, 7):
                tile = np.zeros((76, 76), np.uint8)
                cv2.putText(tile, str(d), (14, 59), font, 2, 1, stroke)
                glyph, aspect = normalize(tile)
                masks.append(glyph)
                aspects.append(aspect)
                labels.append(d)
    # Some OpenCV builds render a slashed zero or a serif on one. Include
    # the unslashed ring and the simple molded strokes used on physical tiles.
    for d in (0, 1, 7):
        for stroke in (7, 11, 14):
            tile = np.zeros((76, 76), np.uint8)
            if d == 0:
                cv2.ellipse(tile, (38, 38), (14, 20), 0, 0, 360, 1, stroke)
            else:
                vertices = (
                    [(30, 25), (39, 18), (39, 58)]
                    if d == 1
                    else [(24, 18), (52, 18), (33, 58)]
                )
                cv2.polylines(tile, [np.int32(vertices)], False, 1, stroke)
            glyph, aspect = normalize(tile)
            masks.append(glyph)
            aspects.append(aspect)
            labels.append(d)
    return (
        np.array(masks),
        np.array(aspects),
        np.array(labels),
        np.array([hole_count(m) for m in masks]),
    )


def hole_count(mask):
    cnt, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    return sum(
        h[3] >= 0 and cv2.contourArea(t) > 0.009 * mask.sum()
        for h, t in zip(hier[0], cnt)
    )


@lru_cache(None)
def _tile_templates():
    from .articulation import _card_feature, _card_templates

    # Retain fine stroke asymmetry before the 40-pixel glyph normalization.
    # This helps resolve half-turns of 6/9 and nearly symmetric zeros.
    bank = []
    for font in (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
    ):
        for width in (3, 5, 6, 8):
            for value in range(10):
                tile = np.zeros((80, 80), np.uint8)
                cv2.putText(tile, str(value), (14, 60), font, 2, 1, width)
                feature, aspect = _card_feature(tile)
                bank.append((feature, aspect, value, hole_count(tile)))
    # The molded pieces have rounded ends and much thicker stems than
    # print fonts. Draw centerlines in a common 40 mm coordinate frame.
    strokes = {
        1: [(14, 14), (21, 9), (21, 41)],
        2: [(9, 15), (12, 10), (19, 8), (26, 9), (31, 14), (30, 20), (9, 41), (32, 41)],
        3: [
            (9, 9),
            (29, 9),
            (17, 23),
            (26, 23),
            (31, 28),
            (31, 35),
            (26, 40),
            (17, 42),
            (10, 39),
        ],
        4: [(26, 41), (26, 8), (7, 31), (33, 31)],
        5: [
            (30, 9),
            (12, 9),
            (10, 23),
            (20, 21),
            (27, 23),
            (31, 28),
            (30, 36),
            (24, 41),
            (15, 41),
            (9, 37),
        ],
        7: [(8, 9), (32, 9), (16, 41)],
    }
    ends = []
    for value, path in strokes.items():
        for width in (8, 11, 13):
            tile = np.zeros((52, 44), np.uint8)
            cv2.polylines(tile, [np.int32(path)], False, 1, width)
            x, y, w, h = cv2.boundingRect(tile)
            ends.append(
                np.rint(
                    (np.array(path)[[0, -1]] - [x, y]) * [23 / (w - 1), 35 / (h - 1)]
                ).astype(int)
            )
            feature, aspect = _card_feature(tile)
            bank.append((feature, aspect, value, hole_count(tile)))
    templates, aspects, labels, holes = (
        np.concatenate((base, np.array(extra)))
        for base, extra in zip(_card_templates(), zip(*bank))
    )

    ink = (templates > 0).astype("f").reshape(len(templates), -1)
    # For the molded strokes, compare end caps and the unpainted pockets
    # inside the convex hull separately. They occupy very little total area.
    pockets = []
    for face in templates[-len(ends) :]:
        mask = np.uint8(face > 0)
        hull = np.zeros_like(mask)
        cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(mask)), 1)
        pocket = (hull - mask).astype("f")
        pockets.append(pocket.ravel() / max(1, pocket.sum()))
    return (
        templates,
        aspects,
        labels,
        holes,
        ink,
        ink.sum(1),
        np.array(ends),
        np.array(pockets),
    )


def _one_or_seven(outline):
    """Rotation-invariant evidence for a compact hook or a deep bent stem.

    Measure the deepest indent relative to the long side. A serif or a
    damaged edge can affect a single measurement, so abstain unless the
    oriented aspect, missing area and bend depth agree.
    """
    short, long = sorted(cv2.minAreaRect(outline)[1])
    if short < 4 or long < 18:
        return None
    hull = cv2.convexHull(outline)
    deficit = 1 - cv2.contourArea(outline) / max(1, cv2.contourArea(hull))
    # Distance to the hull also works on pinched contours whose hull
    # indices are not monotonic (unsupported by convexityDefects).
    depth = (
        max(
            cv2.pointPolygonTest(hull, tuple(map(float, pt)), True)
            for pt in outline.reshape(-1, 2)
        )
        / long
    )
    if short / long < 0.54 and depth < 0.21 and deficit < 0.32:
        return 1
    if short / long > 0.58 and depth > 0.21 and deficit > 0.13:
        return 7
    return None


def recognize(mask, expected=None):
    """Return value and source yaw in the world frame (+y up).

    Reuse the card classifier's templates, including the rounded 3. The
    import is lazy because articulation imports the procedural glyph bank.
    """
    from .articulation import _card_feature

    mask = np.uint8(mask > 0)
    if not mask.any():
        return 0, 0.0
    templates, aspects, labels, holes, ink, areas, ends, pockets = _tile_templates()
    outlines, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    loops = [
        t
        for t, h in zip(outlines, tree[0])
        if h[3] >= 0 and cv2.contourArea(t) > 0.009 * mask.sum()
    ]
    count = len(loops)
    geometry = None
    if not count and expected is None:
        geometry = _one_or_seven(max(outlines, key=cv2.contourArea))
    x, y, w, h = cv2.boundingRect(mask)
    radius = int(np.ceil(np.hypot(w, h) / 2)) + 3
    center = (x + w // 2, y + h // 2)
    if count == 2:
        # The counters of a slashed zero are closer than those of an 8.
        a, b = (np.array(cv2.minAreaRect(t)[0]) for t in loops)
        stacked = np.linalg.norm(a - b) > 0.34 * max(w, h)
    if count == 1:
        loop = np.array(cv2.minAreaRect(loops[0])[0])
    results = {}
    serif = ((labels == 6) | (labels == 9)) & (holes == 2)

    def evaluate(angle):
        angle = (angle + 180) % 360 - 180
        if angle in results:
            return
        M = cv2.getRotationMatrix2D(center, -angle, 1)
        M[:, 2] += radius - np.array(center)
        sample = cv2.warpAffine(mask, M, (2 * radius + 1,) * 2)
        feature, aspect = _card_feature(sample)
        correlation = np.einsum("ijk,jk->i", templates, feature)
        # Foreground IoU makes the open ends and concavities count even
        # when most of the normalized bounding box is background.
        face = (feature.ravel() > 0).astype("f")
        overlap = np.einsum("ij,j->i", ink, face)
        iou = overlap / np.maximum(1, areas + face.sum() - overlap)
        scores = 0.80 * correlation + 0.20 * iou
        missing = (feature[ends[:, :, 1], ends[:, :, 0]] <= 0).mean(1)
        scores[-len(ends) :] -= 0.08 * missing + 0.1 * (pockets @ face)
        scores -= 0.22 * abs(holes - count) + 0.45 * abs(aspects - aspect)
        if count == 2 and stacked:
            # A thick serif on a 6 or 9 can close a second counter.
            # Preserve strong two-counter template matches in that case.
            scores[labels == 8] += 0.50
            scores[serif] += 0.50 * np.clip((correlation[serif] - 0.91) / 0.055, 0, 1)
        if count == 1:
            _, top, _, height = cv2.boundingRect(sample)
            rel = (M[1, :2] @ loop + M[1, 2] - top + 0.5) / height
            if abs(rel - 0.5) > 0.10:
                scores[labels == (9 if rel < 0.5 else 6)] += 0.23
                scores[labels == 0] -= 0.13
        # For rotationally ambiguous glyphs prefer the smaller initial skew.
        # After release we know the identity, even if the tile has spun.
        if expected is not None:
            scores[labels != expected] = -np.inf
        scores[(labels == 1) & (correlation < 0.91)] -= np.clip(
            (aspect - 0.48) * 1.55, 0, 0.25
        )
        # Apply the same evidence to every rotation of the competing
        # templates. Keep the direction from the winning template.
        if geometry is not None:
            competitor = labels == (7 if geometry == 1 else 1)
            scores[competitor] -= 0.18 * (correlation[competitor] < 0.95)
        k = scores.argmax()
        value = int(labels[k])
        penalty = 0.00065 if value == 0 else 0.00025
        if correlation[k] > 0.94 and (value != 0 or correlation[k] > 0.995):
            # Preserve fine 6/9 stroke asymmetry even for a half turn.
            penalty = 0.000001 if correlation[k] > 0.995 else 0.000065
        if expected is None and value in (6, 9) and correlation[k] < 0.995:
            # Unknown source identity has a small-skew prior. A known
            # tile on a pad is allowed to have spun a full half-turn.
            penalty = 0.00045
        results[angle] = (scores[k] - penalty * abs(angle), value, angle)

    for angle in range(-180, 180, 10):
        evaluate(angle)
    for _, _, angle in sorted(results.values(), reverse=True)[:3]:
        for step in range(-8, 10, 2):
            evaluate(angle + step)
    score, value, angle = max(results.values())
    cardinal = round(angle / 90) * 90
    if (
        abs(angle - cardinal) <= 4
        and results[(cardinal + 180) % 360 - 180][0] >= score - 0.025
    ):
        angle = cardinal
    if value in (6, 9):
        # Rounded bowls give very similar template scores over a wide
        # angle range. Refine roll against the long side of the outline,
        # preserving the directed choice of loop and stem.
        _, (short, long), theta = cv2.minAreaRect(cv2.findNonZero(mask))
        axis = -theta + (90 if short > long else 0)
        delta = (axis - angle + 90) % 180 - 90
        if abs(delta) <= 16 and angle * (angle + delta) >= 0:
            angle += 0.5 * delta
    return value, np.deg2rad(angle)


def stroke_offset(mask, center, ppm=1000, jaw=None):
    """Prefer a solid central stroke over a thicker, off-axis junction."""
    dist = cv2.distanceTransform(np.uint8(mask > 0), cv2.DIST_L2, 5)
    if dist.max() == 0:
        return np.zeros(2)
    # Once the contact is 4 mm inside the face, extra thickness at a serif
    # is worth less than keeping the load centered between the fingertips.
    y, x = np.nonzero(dist >= min(0.0025 * ppm, dist.max()))
    delta = np.column_stack((x, y)) - center
    depth = 0.004 if jaw is None else 0.0025
    score = np.minimum(dist[y, x], depth * ppm) - 0.32 * np.linalg.norm(delta, axis=1)
    if jaw is not None:
        # A fingertip spans 24 mm perpendicular to closure. On a 4 the
        # nearest solid stroke is a leg, but both tips catch the crossbar.
        # Prefer a supported contact centered between the two outer edges
        # in that band, so closing does not translate the face before lift.
        ct, st = np.cos(jaw), np.sin(jaw)
        axes = np.array([[ct, -st], [-st, -ct]])
        along, across = (delta @ axes).T
        ink = (np.argwhere(mask)[:, ::-1] - center) @ axes
        bands, indices = np.unique(np.rint(across), return_inverse=True)
        midpoints = []
        for band in bands:
            edges = ink[np.abs(ink[:, 1] - band) <= 0.012 * ppm, 0]
            midpoints.append((edges.min() + edges.max()) / 2)
        score -= np.abs(along - np.asarray(midpoints)[indices])
    return delta[score.argmax()] * [1 / ppm, -1 / ppm]


def glyph_pose(item, mask, origin, ppm, expected=None):
    """Measure the bounds in the upright frame before computing a world offset."""
    value, yaw = recognize(mask, expected)
    y, x = np.nonzero(mask)
    if len(x) == 0:
        return value, item
    ct, st = np.cos(yaw), np.sin(yaw)
    R = np.array([[ct, -st], [st, ct]])
    upright = ((np.column_stack([x, y]) - origin) * [1, -1]) @ R
    center = (upright.min(0) + upright.max(0)) * 0.5 @ R.T
    width, height = (np.ptp(upright, axis=0) + 1) / ppm
    offset = stroke_offset(
        mask, origin + center * [1, -1], ppm, yaw if value in (4, 5, 6, 9) else None
    )
    if value in (1, 7):
        # Fit the center of the stem below the hook, where a finger can
        # close without catching the crossbar and twisting the tile.
        local = upright - center @ R
        # On a 7 the crossbar projects toward one finger along the
        # diagonal. Leave a full fingertip half-width below the bend.
        lower, upper = (-0.32, -0.09) if value == 7 else (-0.22, 0.10)
        band = local[
            (local[:, 1] > lower * height * ppm) & (local[:, 1] < upper * height * ppm)
        ]
        if len(band) and np.ptp(band[:, 0]) < 0.57 * height * ppm:
            contact = np.median(band, axis=0)
            if np.linalg.norm(contact) < (0.014 if value == 7 else 0.0075) * ppm:
                offset = R @ contact / ppm
                if value == 7:
                    offset *= min(1.0, 0.0078 / max(np.linalg.norm(offset), 1e-9))
    if value == 4:
        offset = 0.006 * np.array([st, -ct])
    if value == 0:
        # Straddle the two walls of the ring. Closing around the nearest
        # painted pixel instead pulls its center sideways by a full radius.
        offset = np.zeros(2)
    return value, replace(
        item, xy=item.xy + center / ppm, w=width, l=height, jaw=yaw, grasp_offset=offset
    )


def top_ink(tile, valid, region, adjustment=0.0):
    """Separate the lit glyph face from the darker extrusion and its shadow."""
    if not region.any() or not valid.any():
        return None
    rgb = tile.astype("f")
    bg = np.median(rgb[valid], axis=0)
    colors = rgb[region]
    # Direction of the most distinct face color, relative to the local table.
    delta = colors - bg
    length = np.linalg.norm(delta, axis=1)
    selected = colors[length >= np.percentile(length, 78)]
    axis = np.median(selected, axis=0) - bg
    if np.linalg.norm(axis) < 32:
        return None
    values = ((rgb - bg) @ axis) / (axis @ axis)
    # JPEG subsampling can erase the counters of a blue 8 in chroma.
    # The brightest face channel still resolves the darker holes.
    high = np.percentile(colors, 93, axis=0)
    ch = (high - bg).argmax()
    if np.linalg.norm(axis) < 85 and np.ptp(axis) > 28:
        # Reject brightness variation shared by all three channels.
        chroma = axis - axis.mean()
        values = (rgb - bg) @ chroma / (chroma @ chroma)
        binary = np.uint8(region & (values > 0.5 + adjustment))
    elif high[ch] - bg[ch] > 50:
        region = cv2.dilate(np.uint8(region), np.ones((11, 11), np.uint8)) > 0
        values = (rgb[:, :, ch] - bg[ch]) / (high[ch] - bg[ch])
        binary = np.uint8(region & (values > 0.66 + adjustment))
    else:
        binary = np.uint8(region & (values > 0.54 + adjustment))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
    options = [
        i
        for i in range(1, count)
        if stats[i, 4] > 100
        and np.linalg.norm(centers[i] - np.array(region.shape[::-1]) / 2) < 16
    ]
    if options:
        return np.uint8(labels == max(options, key=lambda i: stats[i, 4]))


def rectify_digit(c, item, painted=None):
    xy = c.xy(item.contour[:, 0], 0.015)
    lo, hi = xy.min(0), xy.max(0)
    center = (lo + hi) / 2
    corners = center + 0.049 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    uv = c.project(np.c_[corners, np.full(4, c.z + 0.015)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), np.float32([[0, 0], [97, 0], [97, 97], [0, 97]])
    )
    tile = cv2.warpPerspective(c.rgb, H, (98, 98))
    hull = np.zeros(tile.shape[:2], np.uint8)
    poly = np.int32((xy - center) * [990, -990] + 49)
    cv2.fillConvexPoly(hull, cv2.convexHull(poly), 1)
    # Segment the top by its dominant color, keeping holes in the glyph.
    lab = cv2.cvtColor(tile, cv2.COLOR_RGB2LAB).astype("f")
    center_color = cv2.cvtColor(np.uint8([[item.color]]), cv2.COLOR_RGB2LAB)[0, 0]
    diff = np.linalg.norm((lab - center_color) * [0.6, 1, 1], axis=2)
    mask = np.uint8((diff < 33) & (hull > 0))
    if mask.sum() < 0.24 * hull.sum():
        cv2.fillPoly(mask, [poly], 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ink = top_ink(tile, hull == 0, hull > 0)
    if ink is not None and ink.sum() > 0.16 * hull.sum():
        # The exposure search dilates its ROI. Do not rejoin a neighbor
        # separated by a narrow bridge in the original face mask.
        mask = ink & cv2.dilate(hull, np.ones((3, 3), np.uint8))
    source = replace(item, xy=center, h=0.014)
    origin = np.array([49.0, 49.0])
    if painted and (
        painted == "force" or np.median(tile[hull == 0]) < item.color.mean() + 40
    ):
        # Light falling on a molded stroke is smoother than the shadow
        # below it. Projecting onto a table-to-face axis can fill the
        # counters when the table itself is a brighter version of the ink.
        delta = np.linalg.norm(tile.astype("f") - item.color, axis=2)
        face = np.uint8((delta < 36) & (hull > 0))
        face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(face)
        if len(stats) > 1:
            lit = np.uint8(labels == 1 + stats[1:, 4].argmax())
            if lit.sum() > 0.27 * hull.sum():
                return glyph_pose(source, lit, origin, 990)
    reading = glyph_pose(source, mask, origin, 990)
    # At head resolution a filled counter can turn an 8 into a 6.
    # Likewise blur can shorten the horizontal stroke of a 7. Require
    # the missing structure at two independent exposure levels.
    value, pose = reading
    if ink is not None and (
        (value == 1 and pose.w > 0.50 * pose.l)
        or (value in (4, 6, 9) and hole_count(mask) < 2)
    ):
        alternatives = []
        for level in (0.08, 0.12, 0.16):
            face = top_ink(tile, hull == 0, hull > 0, level)
            if face is None or face.sum() < 0.5 * mask.sum():
                continue
            if value != 1 and hole_count(face) != 2:
                continue
            d, other = glyph_pose(source, face, origin, 990)
            if d == (7 if value == 1 else 8):
                if any(np.cos(other.jaw - yaw) > 0.97 for yaw in alternatives):
                    return d, other
                alternatives.append(other.jaw)
    return reading


def _separate_tiles(c, contour, width):
    """Cut an oversized face only where two tile-sized lobes meet.

    A glyph can have several distance peaks of its own. Look for a thin
    bridge across the long dimension in table coordinates instead.
    """
    points = c.xy(contour[:, 0], 0.015).astype("f")
    _, size, _ = cv2.minAreaRect(points)
    if not (1.08 * width < max(size) < 2.4 * width and min(size) < 1.05 * width):
        yield contour
        return
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, -1, offset=(-x, -y))
    v, u = np.nonzero(mask)
    xy = c.xy(np.column_stack((u + x, v + y)), 0.015)
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    along = xy @ axis
    density, edges = np.histogram(along, bins=25)
    k = 8 + density[8:17].argmin()
    if density[k] > 0.56 * min(density[:k].max(), density[k + 1 :].max()):
        yield contour
        return
    first = along < (edges[k] + edges[k + 1]) / 2
    pieces = []
    for take in (first, ~first):
        mask.fill(0)
        mask[v[take], u[take]] = 1
        parts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not parts:
            break
        part = max(parts, key=cv2.contourArea) + np.int32([x, y])
        _, size, _ = cv2.minAreaRect(c.xy(part[:, 0], 0.015).astype("f"))
        if not 0.47 * width < max(size) < 1.15 * width or cv2.contourArea(part) < 22:
            break
        pieces.append(part)
    yield from pieces if len(pieces) == 2 else [contour]


def _contrast_tiles(c, row, width):
    """Find visible colored faces even inside a conservative arm envelope."""
    rgb = c.rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    # Estimate the local table on a coarse grid. The median window spans
    # several faces so a colored tabletop need not be neutral or uniform.
    small = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    table = cv2.resize(cv2.medianBlur(small, 25), rgb.shape[1::-1])
    delta = cv2.absdiff(lab, table).astype("f")
    contrast = np.hypot(delta[:, :, 1], delta[:, :, 2])
    chroma = np.ptp(rgb, axis=2)
    bright = rgb.max(axis=2)
    mask = np.uint8(
        ((contrast > 17) | (delta[:, :, 0] > 48))
        & (bright > 75)
        & (chroma > 38)
        & ((c.robot_mask_head() == 0) | (chroma > 65))
    )
    for pad in row:
        cv2.drawContours(mask, [pad.contour], -1, 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    faces = (
        t
        for blob in contours
        if cv2.contourArea(blob) >= 22
        for t in _separate_tiles(c, blob, width)
    )
    for t in faces:
        area = cv2.contourArea(t)
        xy = c.xy(t[:, 0], 0.015)
        _, size, _ = cv2.minAreaRect(xy.astype("f"))
        w, length = sorted(size)
        if w < 0.005 or not 0.43 * width < length < 1.23 * width:
            continue
        center = (xy.min(0) + xy.max(0)) / 2
        x, y, u, v = cv2.boundingRect(t)
        face = np.zeros((v, u), np.uint8)
        cv2.drawContours(face, [t], -1, 1, -1, offset=(-x, -y))
        pixels = rgb[y : y + v, x : x + u][(face & mask[y : y + v, x : x + u]) != 0]
        solid = area / cv2.contourArea(cv2.convexHull(t))
        yield Item(
            center,
            w,
            length,
            0.014,
            0,
            np.median(pixels, axis=0),
            solid + 0.35,
            t,
            solid,
        )


def _face_group(c, items, row, width):
    """Rank repeated face colors without requiring saturated paint."""
    faces = []
    for a in items:
        if (
            not (abs(a.xy[0]) < 0.43 and -0.28 < a.xy[1] < 0.01)
            or not 0.41 * width < a.l < 0.82 * width
            or not 0.15 * width < a.w < 0.65 * width
            or a.solid < 0.45
            or min(np.linalg.norm(p.xy - a.xy) for p in row) < width * 0.90
        ):
            continue
        x, y, w, h = cv2.boundingRect(a.contour)
        if min(x, y) < 4:
            continue
        mask = np.zeros((h + 8, w + 8), np.uint8)
        cv2.drawContours(mask, [a.contour], -1, 1, -1, offset=(4 - x, 4 - y))
        patch = c.rgb[y - 4 : y + h + 4, x - 4 : x + w + 4]
        if patch.shape[:2] != mask.shape:
            continue
        pixels = patch[mask > 0]
        color = np.percentile(pixels, 72, axis=0)
        # On a bright surface the upper quantile can sample the table
        # through a counter. Preserve the majority paint in that case.
        median = np.median(pixels, axis=0)
        if np.ptp(median) > np.ptp(color) + 50:
            color = median
        if color.max() < 92:
            continue
        dark = np.percentile(patch.mean(2), 9)
        surround = np.median(patch[mask == 0], axis=0)
        contrast = np.linalg.norm(color - surround)
        quality = (
            a.solid
            - 2.2 * abs(a.l / width - 0.59)
            + min(0.45, (color.mean() - dark) / 120)
        )
        # A table seam can have the same length and hue as a digit.
        # The paint on a raised piece has either a local contrast edge
        # or a deep shadow right below it.
        if contrast < 48 and color.mean() - dark < 65:
            quality -= 0.65
        if np.ptp(color) > 65 and contrast > 85:
            quality += 0.65
        elif contrast > 45 and np.ptp(color) > np.ptp(surround) + 30:
            # Pastel objects on a tint of the same hue can be much
            # more saturated than the table, even across weak edges.
            quality += 0.80
        faces.append(replace(a, color=color, quality=quality))
    if len(faces) < len(row):
        return []

    def match(a):
        return unique(
            [
                replace(
                    b, quality=b.quality - 0.015 * np.linalg.norm(a.color - b.color)
                )
                for b in faces
                if np.linalg.norm(a.color - b.color) < 60
            ],
            0.85 * width,
            len(row),
        )

    group = max(map(match, faces), key=lambda seq: sum(a.quality for a in seq))
    return group


def _textured_table(c):
    """Check if table edges can compete with the glyphs in a color mask."""
    # Sample beyond the pad row while the arms are parked. This avoids
    # treating the edges of the objects themselves as background texture.
    xy = np.float32([[-0.36, 0.24], [0.36, 0.24], [0.36, 0.0], [-0.36, 0.0]])
    uv = c.project(np.c_[xy, np.full(4, c.z)])
    H = cv2.getPerspectiveTransform(
        uv.astype("f"), np.float32([[0, 0], [288, 0], [288, 96], [0, 96]])
    )
    patch = cv2.warpPerspective(c.rgb, H, (288, 96))
    smooth = cv2.GaussianBlur(patch, (5, 5), 1)
    edges = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return np.mean(edges.max(2) > 40) > 0.025


def _muted_faces(c, items, row):
    """Recover a full set of pale strokes even across a conservative arm mask."""
    y = np.mean([p.xy[1] for p in row])
    pads_xy = np.array([p.xy for p in row])

    def near_row(xy):
        return (
            abs(xy[0]) < 0.43
            and y - 0.21 < xy[1] < y + 0.04
            and np.linalg.norm(pads_xy - xy, axis=1).min() > 0.050
        )

    # A contour on one visible stroke can seed the entire set. Requiring
    # separate outlines of the same paint rejects most patterned surfaces.
    seeds = []
    for a in items:
        if (
            0.032 < a.l < 0.055
            and a.solid > 0.54
            and a.color.max() > 95
            and np.ptp(a.color) < 55
            and near_row(a.xy)
            and all(np.linalg.norm(col - a.color) > 18 for col in seeds)
        ):
            seeds.append(a.color.astype(float))
            if len(seeds) == 20:
                break

    best, group = 0, []
    for color in seeds:
        mask = cv2.inRange(c.rgb, color - 23, color + 23)
        seq = []
        for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(t) < 4 or cv2.contourArea(t) < 36:
                continue
            xy = c.xy(t[:, 0], 0.015)
            w, h = sorted(cv2.minAreaRect(xy.astype("f"))[1])
            if not 0.032 < h < 0.057 or not 0.009 < w < 0.050:
                continue
            mid = (xy.min(0) + xy.max(0)) / 2
            if not near_row(mid):
                continue
            u, v, du, dv = cv2.boundingRect(t)
            if min(u, v, mask.shape[1] - u - du, mask.shape[0] - v - dv) < 5:
                continue
            roi = np.s_[v - 5 : v + dv + 5, u - 5 : u + du + 5]
            patch = c.rgb[roi]
            region = np.zeros(patch.shape[:2], np.uint8)
            cv2.drawContours(region, [t], -1, 1, -1, offset=(5 - u, 5 - v))
            inside = (region > 0) & (mask[roi] > 0)
            if inside.sum() < 0.22 * du * dv:
                continue
            paint = np.median(patch[inside], axis=0)
            surround = np.median(patch[region == 0], axis=0)
            # A real piece has a shadow or a dark extruded edge. Reject
            # isolated bright flecks in the background and printed shapes.
            shadow = paint.mean() - np.percentile(patch.mean(2), 8)
            if np.linalg.norm(paint - surround) < 45 or shadow < 24:
                continue
            quality = 1 - abs(h - 0.045) * 60 + min(0.4, shadow / 190)
            solid = cv2.contourArea(t) / cv2.contourArea(cv2.convexHull(t))
            seq.append(Item(mid, w, h, 0.014, 0, paint, quality, t, solid))
        seq = unique(seq, 0.048, len(row))
        score = sum(a.quality for a in seq)
        if len(seq) == len(row) and score > best:
            best, group = score, seq
    return group


# Even one piece of clutter can take a real tile's place.
# A uniform tabletop seen through broken edges has very low
# color scatter too. Require contrast with the local background.
def _paint_cost(c, group):
    contrast = []
    for p in group:
        x, v, w, h = cv2.boundingRect(p.contour)
        patch = c.rgb[max(0, v - 6) : v + h + 6, max(0, x - 6) : x + w + 6]
        background = np.median(patch.reshape(-1, 3), axis=0)
        contrast.append(np.linalg.norm(p.color - background))
    spread = np.linalg.norm(np.std([p.color for p in group], axis=0))
    return spread + max(0, 45 - np.median(contrast))


def numbers(c, items):
    row = pads(c, items)
    if not row:
        return []
    y = np.mean([p.xy[1] for p in row])
    width = np.median([p.w for p in row])
    family = _face_group(c, items, row, width)
    painted = "auto"
    complete = (
        len(family) == len(row)
        and min(p.quality for p in family) > 0.20
        and np.median([np.ptp(p.color) / p.color.max() for p in family]) < 0.55
    )
    muted = _muted_faces(c, items, row)
    if muted and np.median([np.ptp(a.color) for a in muted]) < 50:
        if not complete or (
            any(
                min(np.linalg.norm(p.xy - a.xy) for p in family) > 0.024
                for a in muted
            )
            and _paint_cost(c, muted) < _paint_cost(c, family)
        ):
            family, complete, painted = muted, True, "force"
    if complete:
        ranked = sorted(
            [rectify_digit(c, a, painted=painted) for a in family], key=lambda x: -x[0]
        )
        return [(a, p.xy, value) for (value, a), p in zip(ranked, row)]
    angles = np.arange(16) * np.pi / 8
    ring = 0.68 * width * np.column_stack((np.cos(angles), np.sin(angles)))

    def candidate(a):
        x, v = a.xy
        if (
            abs(x) > 0.44
            or not -0.31 < v < min(0.08, y + 0.15)
            or not 0.43 * width < a.l < 1.23 * width
            or a.w > width * 0.88
            or a.solid < 0.41
            or np.max(a.color) < 65
            or np.ptp(a.color) < 32
            or min(np.linalg.norm(p.xy - a.xy) for p in row) < width * 0.74
        ):
            return None
        # Wood grain can supply a complete, same-color group of its own.
        # Compare to the local surround before counting a proposal.
        uv = c.project(np.c_[a.xy + ring, np.full(len(ring), c.z + 0.015)])
        u, v = np.clip(np.rint(uv).astype(int), 0, np.array(c.rgb.shape[1::-1]) - 1).T
        surround = np.median(c.rgb[v, u], axis=0)
        if np.linalg.norm(a.color - surround) < 38:
            lab = cv2.cvtColor(np.uint8([[a.color, surround]]), cv2.COLOR_RGB2LAB)
            if np.linalg.norm(np.diff(lab[0].astype(float), axis=0) * [0.6, 1, 1]) < 17:
                return None
        score = (
            a.quality
            - 0.9 * abs(np.log(a.l / (0.81 * width)))
            + 0.35 * np.ptp(a.color) / 255
        )
        return replace(a, quality=score)

    # A conservative robot mask can slice through a face without
    # covering the visible ink. Give a complete contrast outline a chance
    # to replace the clipped half even when the count looks correct.
    envelope = cv2.dilate(c.robot_mask_head(), np.ones((5, 5), np.uint8))
    pool = []
    clipped = False
    for a in filter(None, map(candidate, items)):
        u, v = a.contour[:, 0].T
        if envelope[v, u].any():
            clipped = True
            a = replace(a, quality=a.quality - 0.42)
        pool.append(a)
    pool = unique(pool, 0.024, 28)
    # A spurious proposal from a shadow or a gripper can also fill the
    # queue. Check support for a common face color before counting it.
    if clipped or not any(
        sum(np.linalg.norm(a.color - b.color) < 42 for b in pool) >= len(row)
        for a in pool
    ):
        pool.extend(filter(None, map(candidate, _contrast_tiles(c, row, width))))
        # A clipped edge contour can outrank a whole tile. Re-evaluate
        # duplicates with support from the other faces before suppression.
        if pool:
            colors = np.array([b.color for b in pool])
            pool = unique(
                [
                    replace(
                        b,
                        quality=b.quality
                        + 0.15
                        * min(5, np.sum(np.linalg.norm(colors - b.color, axis=1) < 48)),
                    )
                    for b in pool
                ],
                0.024,
                28,
            )
    if not pool:
        return []

    def match(p):
        return sum(
            sorted(
                [a.quality - 0.016 * np.linalg.norm(a.color - p.color) for a in pool],
                reverse=True,
            )[: len(row)]
        )

    ref = max(pool, key=match)
    seq = sorted(
        pool, key=lambda a: 0.016 * np.linalg.norm(a.color - ref.color) - a.quality
    )[: len(row)]
    # An absent source should trigger a fresh observation instead of a
    # grasp of the highest-scoring piece of unrelated clutter.
    seq = [a for a in seq if np.linalg.norm(a.color - ref.color) < 82]
    if len(seq) < len(row) == len(family):
        # A narrow stem clipped by the arm mask may fail the contrast
        # pass. Add only a spatially separate face whose paint matches
        # the complete group, retaining all successful contrast fits.
        for a in family:
            if (
                a.quality > 0.35
                and np.linalg.norm(a.color - ref.color) < 65
                and all(np.linalg.norm(a.xy - b.xy) > 0.67 * width for b in seq)
            ):
                seq.append(a)
                if len(seq) == len(row):
                    break
    ranked = sorted([rectify_digit(c, a) for a in seq], key=lambda x: -x[0])
    return [(a, p.xy, value) for (value, a), p in zip(ranked, row)]


def _painted_wrist(patch, visible, radius, a):
    """Identify a coherent lit face without including a dark sidewall."""
    rgb = patch.astype("f")
    distance = np.linalg.norm(rgb - a.color, axis=2)
    # Re-estimate the face color under local illumination. A bright
    # patterned table can be close to the head color over a large area.
    # Prefer the color concentrated inside the tile over the border.
    n = len(patch) // 2
    # A clipped head contour can move the wrist target off the tile.
    # Keep the outer annulus clear of the stroke in the wider retry.
    extra = max(0, n - 48)
    core = visible & (radius < 21 + extra) & (distance < 75)
    if core.sum() < 180:
        return None
    pixels = rgb[core]
    ring = (radius > n - 12) & (radius < n - 4) & visible
    if ring.sum() < 80:
        return None
    border = rgb[ring]
    samples = pixels[:: max(1, len(pixels) // 40)]

    def density(points):
        return np.mean(np.linalg.norm(points[::3, None] - samples, axis=2) < 20, axis=0)

    gain = density(pixels) - density(border)
    center = samples[gain.argmax()]
    if gain.max() < 0.06:
        return None
    distance = np.linalg.norm(rgb - center, axis=2)
    separation = np.percentile(distance[ring], 15)
    for threshold in (
        min(30, 0.54 * separation),
        min(42, 0.67 * separation),
        min(55, 0.83 * separation),
        24,
        34,
        48,
    ):
        raw = np.uint8((distance < threshold) & visible)
        mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
        for k in range(1, count):
            if not (
                310 < stats[k, 4] < 1600
                and np.linalg.norm(centers[k] - n) < 23 + extra / 2
            ):
                continue
            face = np.uint8(ids == k)
            if np.any((face > 0) & (radius >= n - 2)):
                continue
            # Closing can join the tips on a 3 or seal the open end
            # of a 6. Retain the original opening on a connected stroke.
            stroke = raw & face
            if hole_count(stroke) < hole_count(face):
                _, cc, sizes, _ = cv2.connectedComponentsWithStats(stroke)
                largest = np.uint8(cc == 1 + sizes[1:, 4].argmax())
                if largest.sum() > 0.94 * stroke.sum():
                    face = largest
            color = np.median(patch[face > 0], axis=0)
            value, seen = glyph_pose(
                replace(a, color=color), face, np.array([n, n]), 1000
            )
            # Check whether a putative loop survives removal of narrow
            # bridges. Restore part of the eroded width for the template
            # comparison without sealing the opening again.
            if value in (6, 8, 9) and hole_count(face) and separation > 65:
                # Include the shaded edge first so erosion does not cut
                # thin, continuous walls in a genuine figure eight.
                expanded = np.uint8((distance < 42) & visible)
                _, labels = cv2.connectedComponents(expanded)
                component = np.bincount(labels[stroke > 0])[1:]
                if not component.size:
                    continue
                broad = np.uint8(labels == 1 + component.argmax())
                core_mask = cv2.erode(broad, np.ones((5, 5), np.uint8))
                open_face = cv2.dilate(core_mask, np.ones((3, 3), np.uint8))
                if (
                    0.65 * face.sum() < open_face.sum() < 1.3 * face.sum()
                    and hole_count(open_face) == hole_count(face) - 1
                ):
                    other, pose = glyph_pose(
                        replace(a, color=color), open_face, np.array([n, n]), 1000
                    )
                    options = (6, 9) if value == 8 else (3, 5)
                    if other in options and abs(pose.jaw) < np.deg2rad(60):
                        value, seen = other, pose
            # A narrow hook cannot be a full crossbar. The closed ring
            # also has a clear center, unlike the waist of a figure eight.
            if value == 7 and seen.w < 0.48 * seen.l:
                value, seen = glyph_pose(
                    replace(a, color=color), face, np.array([n, n]), 1000, 1
                )
            if value in (6, 8, 9) and seen.w > 0.74 * seen.l:
                center_xy = np.rint(n + (seen.xy - a.xy) * [1000, -1000]).astype(int)
                if (
                    cv2.distanceTransform(1 - face, cv2.DIST_L2, 5)[
                        center_xy[1], center_xy[0]
                    ]
                    > 4
                ):
                    value, seen = glyph_pose(
                        replace(a, color=color), face, np.array([n, n]), 1000, 0
                    )
            if (
                0.039 < seen.l < 0.054
                and 0.013 < seen.w < 0.046
                and abs(seen.jaw) < np.deg2rad(62)
            ):
                return value, seen


def read_wrist(c, side, a, textured=True):
    """Suppress table pixels using a local border sample around one tile."""
    patch, valid = c.wrist_metric_patch(side, a.xy, a.h, 0.048, 1000, True)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype("f")
    n = len(valid) // 2
    y, x = np.indices(valid.shape) - n
    radius = np.hypot(x, y)
    border = lab[(radius > 35) & (radius < 44) & (valid != 0)]
    if len(border) < 100:
        return None
    residual = np.linalg.norm((lab - np.median(border, axis=0)) * [0.65, 1, 1], axis=2)
    visible = (valid != 0) & (radius < 36)
    if visible.sum() < 500:
        return None
    if textured:
        # Bright backgrounds can fill the gap of a 5 even with vivid
        # paint. Estimate the lit surface independently of the table.
        painted = _painted_wrist(patch, (valid != 0) & (radius < 47), radius, a)
        if painted is not None:
            return painted
        large, good = c.wrist_metric_patch(side, a.xy, a.h, 0.064, 1000, True)
        if len(good) > len(valid):
            r = np.hypot(*np.indices(good.shape) - len(good) // 2)
            painted = _painted_wrist(large, (good != 0) & (r < 63), r, a)
            # With the weaker position prior, require a color match
            # to the head view. A dark plank seam may mimic a thin 1.
            if painted is not None:
                if np.linalg.norm(painted[1].color - a.color) >= 40:
                    return None
                return painted
    threshold, _ = cv2.threshold(
        np.uint8(np.minimum(residual[visible], 255)), 0, 1, cv2.THRESH_OTSU
    )
    binary = np.uint8(residual > threshold)
    binary[(valid == 0) | (radius > 36) | (residual < max(10, threshold * 0.85))] = 0
    # A high-contrast pattern can dominate Otsu. Use the source color
    # from the head camera when it is distinct from the live surround.
    color = cv2.cvtColor(np.uint8([[a.color]]), cv2.COLOR_RGB2LAB)[0, 0].astype("f")
    if np.linalg.norm(color[1:] - np.median(border, axis=0)[1:]) > 28:
        distance = np.linalg.norm((lab - color) * [0.45, 1, 1], axis=2)
        colored = visible & (distance < 34) & (residual > 12)
        if 180 < colored.sum() < 2100 and (colored & (radius < 14)).sum() > 35:
            binary = np.uint8(colored)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
    candidates = [
        i
        for i in range(1, count)
        if 180 < stats[i, 4] < 2100
        and np.linalg.norm(centers[i] - n) < 14
        and 19 < max(stats[i, 2:4]) < 66
    ]
    if not candidates:
        return None
    k = max(candidates, key=lambda i: stats[i, 4])
    component = np.uint8(labels == k)
    region = cv2.dilate(component, np.ones((5, 5), np.uint8)) > 0
    # Bright wood and a yellow stem can have equal luminance. A shadow
    # around the stem then looks like a closed loop. Retain the chromatic
    # component when its hook is intact and the lit mask invents a hole.
    outline = max(
        cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    hook = not hole_count(component) and _one_or_seven(outline)
    # Vote over exposures like the upright card reader. Preserve the pose
    # and grasp point from the same threshold as the winning value.
    readings = []
    masks = []
    for adjustment in (0.0, -0.08, 0.08):
        ink = top_ink(patch, (radius > 35) & (valid != 0), region, adjustment)
        if ink is None or ink.sum() < 0.48 * stats[k, 4]:
            if adjustment:
                continue
            ink = np.uint8(labels == k)
        if hook and hole_count(ink) and np.mean(ink[component > 0]) < 0.75:
            ink = component
        if np.any((ink > 0) & (valid == 0)):
            continue
        if any(np.array_equal(ink, prior) for prior in masks):
            continue
        masks.append(ink)
        face = np.median(patch[ink > 0], axis=0)
        readings.append(glyph_pose(replace(a, color=face), ink, np.array([n, n]), 1000))
    if readings:
        values = [value for value, _ in readings]
        return max(readings, key=lambda pair: values.count(pair[0]))


def pad_correction(c, side, job, placed=()):
    """Regrasp only a complete, matching face on the intended pad."""
    # Do not reopen beside an eccentric grip: its placement uncertainty
    # adds to the maximum outside reach of a finger.
    neighbors = [p for p in placed if np.linalg.norm(job.dst - p.dst) < 0.085]
    if any(
        p.obj.grasp_offset is None or np.linalg.norm(p.obj.grasp_offset) > 0.010
        for p in neighbors
    ):
        return None
    a = job.obj
    patch, valid = c.wrist_metric_patch(side, job.dst, a.h + job.z, 0.046, 1000, True)
    n = len(valid) // 2
    yy, xx = np.indices(valid.shape) - n
    near = np.hypot(xx, yy) < 44
    colors = patch.astype(float)
    mask = np.uint8(
        near & (valid != 0) & (np.linalg.norm(colors - a.color, axis=2) < 60)
    )
    count, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
    faces = [
        i
        for i in range(1, count)
        if 165 < stats[i, 4] < 2000
        and 23 < max(stats[i, 2:4]) < 61
        and np.linalg.norm(centers[i] - n) < 20
    ]
    if len(faces) != 1:
        return None
    ink = np.uint8(ids == faces[0])
    if np.any(cv2.dilate(ink, np.ones((5, 5), np.uint8)) & ((valid == 0) | ~near)):
        return None
    value, seen = glyph_pose(replace(a, xy=job.dst), ink, np.array([n, n]), 1000)
    if value != job.digit:
        # A half-turn after release must undo the spin, never change identity.
        # On a sideways molded 3 the two thick lobes resemble a 6/9,
        # but have no enclosed loop. Check the known height and axis of
        # the newly deposited face before trusting its directed template.
        sideways = job.digit == 3 and value in (6, 9) and not hole_count(ink)
        if not sideways and {value, job.digit} != {6, 9}:
            return None
        _, seen = glyph_pose(
            replace(a, xy=job.dst), ink, np.array([n, n]), 1000, job.digit
        )
        if sideways:
            _, (w, h), angle = cv2.minAreaRect(cv2.findNonZero(ink))
            axis = np.deg2rad(-angle + (90 if w > h else 0))
            if (
                abs(np.sin(axis)) < 0.9
                or abs(np.cos(axis - seen.jaw)) < 0.95
                or abs(max(w, h) / 1000 - a.l) > 0.008
            ):
                return None
            if np.cos(axis - seen.jaw) < 0:
                axis += np.pi
            seen = replace(seen, jaw=(axis + np.pi) % (2 * np.pi) - np.pi)
    drift = np.linalg.norm(seen.xy - job.dst)
    if drift > 0.018 or (drift < 0.005 and abs(seen.jaw) < np.deg2rad(8)):
        return None
    # A fresh pinch can slide a narrow waist off the pad. In particular,
    # a shadow can reverse the apparent direction of an upright hook or
    # exchange the two similar loops of an 8.
    if drift < 0.009 and (
        value == 1
        or (value == 3 and abs(seen.jaw) < np.deg2rad(22))
        or (value == 8 and abs(seen.jaw) > np.deg2rad(165))
    ):
        return None
    # Check clearance at both ends of the turn. A centered sideways
    # tile can be straightened even if the neighboring pad is occupied.
    # Bound the sweep by a fully open digit finger plus the neighbor's
    # upright half-width; block re-entry on the crowded side of a slip.
    if (
        neighbors
        and value in (0, 8)
        and drift < 0.005
        and abs(seen.jaw) < np.deg2rad(30)
    ):
        # Small apparent changes of roll on round faces can be caused
        # by a shadow on the wood. Avoid risking a neighboring tile.
        return None
    for other in neighbors:
        clearance = 0.046 + other.obj.w / 2 + np.linalg.norm(seen.grasp_offset)
        if min(np.linalg.norm(other.dst - p) for p in (seen.xy, job.dst)) < clearance:
            return None
    return replace(job, obj=seen, turn=-seen.jaw, side=side)


def _read_source(agent, a):
    from .motion import down, move
    from .skills import arms

    for side in arms(agent.camera, a.xy, a.xy):
        scanned = False
        for height in (0.135, 0.09):
            q = down(agent.camera, side, a.xy, height, 0.0, agent.joints(side))
            if q is not None:
                yield from agent.switch(side)
                yield move("read digit", side, q, 1.0, 0.11, 2)
                yield None
                scanned = True
                reading = read_wrist(
                    agent.camera, side, a, agent.mem.get("digit_texture", True)
                )
                # A second unproductive descent per tile can exhaust
                # the time for long carries. Stop repeating the low
                # scan until a wrist view yields a usable face again.
                if reading is not None:
                    agent.mem["digit_scan_failed"] = False
                    return reading
                if agent.frames >= 175 or agent.mem.get("digit_scan_failed"):
                    return None
        # Try the lower view if the first scan was obscured. Crossing the
        # table is only useful if neither pose was reachable on this side.
        if scanned:
            agent.mem["digit_scan_failed"] = True
            return None


def _placement_order(jobs):
    """Place an offset grip before the pad its opening finger would enter."""
    from .motion import drop_offset

    def risk(j):
        # 0.74 maximum opening * 44 mm per side, 10 mm of fingertip,
        # and 4 mm of clearance. Preserve rank order for safe landings.
        center = j.dst[0] + drop_offset(j, j.obj.grasp_offset)[0]
        overlap = 0.0
        for other in jobs:
            if other is not j:
                gap = abs(other.dst[0] - center) - other.obj.w / 2
                overlap = max(overlap, 0.047 - gap)
        return overlap

    return sorted(jobs, key=risk, reverse=True)


def _pinch_bias(agent, job, adjustment=0.0):
    """Choose an axis that keeps both fingertips level on extended reaches."""
    from .arm import chain
    from .motion import down, drop_offset
    from .skills import arms

    a = job.obj
    preferred = np.deg2rad({7: -24, 2: -45}.get(job.digit, 0)) + adjustment
    if job.digit in (4, 5):
        return preferred
    source = a.xy + a.grasp_offset
    target = job.dst + drop_offset(job, a.grasp_offset)
    c = agent.camera
    side = job.side or arms(c, a.xy, job.dst)[0]
    # The minimum tilt in down() depends on radial reach. Measure the
    # approach axis at both ends, preserving the same directed tile turn.
    angles = preferred + np.deg2rad(np.arange(-90, 91, 3))
    # Do not sacrifice a cross-stem grip to gain the last millimetre
    # of levelness at a distant pad. Closing along a 1 or 7 ejects it.
    weight = 0.009 if job.digit in (1, 7) else 0.0025
    costs = weight * np.sin(angles - preferred) ** 2
    for point, height, turn in (
        (source, 0.0055, 0.0),
        (target, 0.006 + job.z, job.turn),
    ):
        yaw = a.jaw + turn
        q = down(c, side, point, height, yaw + preferred, agent.joints(side))
        if q is None:
            continue
        axis = chain(q, c.robot[side])[-1][1][:, 0]
        # R_downward makes the jaw perpendicular to this approach axis.
        slope = (
            axis[0] * np.cos(yaw + angles) + axis[1] * np.sin(yaw + angles)
        ) / axis[2]
        drop = 0.033 * np.abs(slope) / np.hypot(1, slope)
        costs += np.maximum(0, drop - 0.001)
    bias = angles[costs.argmin()]
    if job.digit == 1 and abs(bias - preferred) > np.deg2rad(24):
        return preferred
    return bias


def _jaw_span(grasp, bias):
    axis = np.array([np.cos(grasp.jaw), np.sin(grasp.jaw)])
    return (
        abs(grasp.w * np.cos(bias))
        + abs(grasp.l * np.sin(bias))
        + 2 * abs(grasp.grasp_offset @ axis)
    )


def _seven_grip(a, bias):
    """Keep the entire hook inside the open fingers on oblique reaches."""
    angle = a.jaw - np.deg2rad(24)
    stem = np.array([-np.sin(angle), np.cos(angle)])
    if abs(bias + np.deg2rad(24)) < np.deg2rad(10):
        # The near end of the hook can clip a closing fingertip and
        # flip the piece. Keep 3 mm of clearance along the straight stem.
        return replace(a, grasp_offset=a.grasp_offset - 0.003 * stem)
    if _jaw_span(replace(a, jaw=a.jaw + bias), bias) <= 0.088 * 0.74:
        return a
    # On a long reach the jaw can run along the diagonal instead of
    # across it. Slide back up the stem to center the opening.
    offset = a.grasp_offset + 0.12 * a.l * stem
    return replace(a, grasp_offset=offset)


def _vertical(agent, step):
    """Follow the tip line at every command, including tilted long reaches."""
    from .arm import TIP, chain, solve_ik
    from .motion import move

    side, (end, opening) = next(iter(step.goals.items()))
    start = agent.joints(side)
    base = agent.camera.robot[side]

    def tip(q):
        p, r = chain(q, base)[-1]
        return p + TIP * r[:, 0], r

    p, _ = tip(start)
    dst, _ = tip(end)
    # A single joint-space arc bows out by up to a finger width. Preserve
    # its feasible tilt progression while removing lateral motion.
    speed = {"lift": 0.060, "withdraw": 0.080}.get(step.label, step.speed)
    n = max(step.minimum, 8, int(np.ceil(np.max(abs(end - start)) / speed)))
    path = []
    for k in range(1, n):
        t = k / n
        f = t * t * (3 - 2 * t)
        trial = start + f * (end - start)
        pos, r = tip(trial)
        pos[:2] = p[:2] + f * (dst[:2] - p[:2])
        q = solve_ik(base, pos, r, trial, iterations=0)
        if q is None:
            # Near full extension a fixed tilt may be infeasible. Keep
            # the preflighted route intact if a sample cannot be solved.
            yield step
            return
        path.append(q)
    for q in path:
        yield move(step.label, side, q, opening, 0.16)
    yield replace(step, minimum=1, speed=0.16)


def _place(agent, job, retry=True, adjustment=0.0, support=0.0):
    """Allow at most two pinches, refreshing a displaced face after a miss."""
    from .arm import TIP, chain, solve_ik
    from .motion import transfer

    # Pinch perpendicular to the diagonal stem, keeping the directed
    # object rotation (and hence the landing offset) independent of the jaw.
    raise_by = 0.005 if not support else 0.0
    support += raise_by
    bias = _pinch_bias(agent, job, adjustment)
    first_choice = None
    if (
        job.digit == 2
        and np.linalg.norm(job.dst - job.obj.xy) > 0.34
        and abs(bias - adjustment + np.pi / 4) > np.pi / 4
    ):
        # The shortest reach may require closing along the diagonal. Try
        # the other arm if it can keep a cross-stem grip level instead.
        from .skills import arms

        bias = adjustment - np.pi / 6
        if not job.side:
            other = arms(agent.camera, job.obj.xy, job.dst)[1]
            alternate = replace(job, side=other)
            roll = _pinch_bias(agent, alternate, adjustment)
            if abs(roll - adjustment + np.pi / 4) < np.deg2rad(15):
                first_choice = roll, other
    rolls = [bias, bias + np.pi / 2, bias + np.pi / 4, bias - np.pi / 4]
    pinches = 0
    while rolls:
        if first_choice:
            bias, side = first_choice
            first_choice = None
        else:
            bias, side = rolls.pop(0), job.side
        grasp = replace(job.obj, jaw=job.obj.jaw + bias)
        span = _jaw_span(grasp, bias)
        # The shared route adds a 3 mm free drop. Settle the face within
        # 0.5 mm of its pad before opening, keeping the real pad z for OCR.
        # transfer rotates the world-space offset by job.turn exactly once.
        # Keep both the pad and that turn independent of the chosen roll.
        # A long cross-arm joint arc can dip 12 mm between equal-height
        # endpoints. Keep clearance through the middle of the carry too.
        route = replace(
            job, obj=grasp, side=side, z=job.z - 0.0025 + raise_by, clearance=0.155
        )
        program = transfer(agent, route)
        moved = False
        while True:
            try:
                step = next(program)
            except StopIteration as done:
                if moved or done.value:
                    return done.value
                # Neither arm passed preflight. Try a different roll
                # without changing the source pose or directed turn.
                break
            moved = True
            if step is None:
                yield None
                continue
            if step.label in ("hover", "descend", "touch"):
                # Keep the open fingertips off adjacent tiles on approach.
                side, (q, g) = next(iter(step.goals.items()))
                opening = np.clip((span + 0.016) / 0.088, 0.45, g)
                step = replace(step, goals={side: (q, opening)})
                if step.label == "hover":
                    step = replace(step, speed=0.14)
            if support and step.label in ("descend", "touch", "pinch"):
                # Correcting a face on wood requires a higher pickup. The
                # destination already includes the thickness of the pad.
                side, (q, g) = next(iter(step.goals.items()))
                base = agent.camera.robot[side]
                pos, rot = chain(q, base)[-1]
                tip = pos + TIP * rot[:, 0] + [0, 0, support]
                raised = solve_ik(base, tip, rot, q)
                if raised is None:
                    return False
                step = replace(step, goals={side: (raised, g)})
            if step.label == "pinch":
                step = replace(step, minimum=7)
            if job.digit in (3, 6, 9) and step.label in ("descend", "touch", "land"):
                # Avoid dragging the open stem sideways just before pinch
                # or after a long, tilted approach to a coaster.
                yield from _vertical(agent, step)
                continue
            if step.label in ("release", "withdraw"):
                # Open just beyond the held width, before rising between
                # pads. Keep the same opening throughout withdrawal.
                side, (q, g) = next(iter(step.goals.items()))
                if step.label == "release":
                    opening = (
                        g
                        if job.digit not in (1, 7)
                        else np.clip(agent.aperture(side) + 0.16, 0.45, g)
                    )
                step = replace(step, goals={side: (q, opening)}, minimum=7)
            if step.label in ("lift", "approach landing", "withdraw"):
                yield from _vertical(agent, step)
                continue
            if step.label == "carry":
                # Avoid an impulsive lateral acceleration on short moves.
                distance = np.linalg.norm(job.dst - grasp.xy)
                stride = 0.020 if job.digit in (3, 6, 9) else 0.027
                # Acceleration can twist thin stems, the projecting
                # crossbar of a four and oblique grips on an eight.
                oblique = abs(np.sin(bias)) > 0.5
                if distance > 0.26 and job.digit == 3:
                    # A diagonal pinch can hold just one lobe of a 3.
                    stride = 0.010 if oblique else 0.014
                elif job.digit == 7 or (
                    distance > 0.34
                    and (job.digit in (1, 2, 4) or (job.digit == 8 and oblique))
                ):
                    stride = 0.014
                # A low grip on the stem leaves the hook cantilevered.
                # Give short carries time to turn without spinning it out.
                minimum = 16 if job.digit == 7 else 9
                frames = max(minimum, int(np.ceil(distance / stride)))
                step = replace(step, minimum=frames)
            yield step
            if step.label in ("pinch", "land", "release"):
                yield None
            if step.label == "miss":
                pinches += 1
                if pinches >= 2 or not retry:
                    return False
                # The shared primitive would blindly retry at the old
                # point. Check the newly exposed face from lift height.
                yield None
                reading = read_wrist(
                    agent.camera,
                    agent.last,
                    job.obj,
                    agent.mem.get("digit_texture", True),
                )
                # A partial view after a miss can change the OCR label.
                # Keep the original rank and retry from the last reliable
                # pose unless the refreshed face agrees.
                if reading is not None and reading[0] == job.digit:
                    _, seen = reading
                    shifted = np.linalg.norm(seen.xy - job.obj.xy) > 0.003
                    spun = abs(np.sin(seen.jaw - job.obj.jaw)) > 0.15
                    job = replace(job, obj=seen, turn=-seen.jaw)
                    if shifted or spun:
                        rolls = [_pinch_bias(agent, job)]
                        break
                # A perpendicular retry on a thin stem closes along its
                # length and tends to eject it. Recenter across the stem.
                if job.digit in (1, 2, 7):
                    job = replace(
                        job,
                        obj=replace(job.obj, grasp_offset=job.obj.grasp_offset * 0.55),
                    )
                    rolls = [_pinch_bias(agent, job, np.deg2rad(14))]
                else:
                    rolls = [_pinch_bias(agent, job, np.pi / 2)]
                break
    return False


def _displaced(c, jobs, color):
    """Locate escaped faces beyond the small, finger-masked wrist patch.

    Reserve occupied pads first. A face can slide a whole pitch past an
    end pad, or stop between two pads. Only a fresh wrist read authorizes
    the subsequent pick. The head color comes from the initial head view.
    """
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB).astype("f")
    ref = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2LAB)[0, 0]
    mask = np.uint8(np.linalg.norm((lab - ref) * [0.4, 1, 1], axis=2) < 35)
    saturation = np.ptp(c.rgb, axis=2)
    mask[saturation < 0.68 * np.ptp(color)] = 0
    mask[(c.robot_mask_head() != 0) & (saturation < 85)] = 0
    centers = []
    for t in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(t) < 20:
            continue
        points = c.xy(t[:, 0], 0.010)
        extent = np.ptp(points, axis=0)
        if min(extent) > 0.009 and 0.026 < max(extent) < 0.069:
            centers.append((points.min(0) + points.max(0)) / 2)
    if not centers:
        return []
    distances = np.linalg.norm(
        np.array(centers)[:, None] - [job.dst for job in jobs], axis=2
    )
    occupied = distances.min(0) < 0.016
    if not occupied.any():
        return []
    fixes = []
    for i, point in enumerate(centers):
        if occupied.all() or distances[i].min() <= 0.016:
            continue
        # A failed lift can leave the digit several pads from its slot.
        sources = np.linalg.norm([job.obj.xy for job in jobs] - point, axis=1)
        near = np.minimum(sources, distances[i])
        j = np.where(occupied, np.inf, near).argmin()
        drift = distances[i, j]
        if near[j] > 0.13:
            continue
        # Avoid pinching a neighbor along with a tile between two slots.
        if any(
            k != i and np.linalg.norm(other - point) < 0.050
            for k, other in enumerate(centers)
        ):
            continue
        fixes.append((drift, jobs[j], point))
    # Prefer a short, isolated recovery over a second cross-table carry.
    # Keep the strongest source match for each unoccupied pad.
    best = {}
    for drift, job, point in fixes:
        score = min(drift, np.linalg.norm(job.obj.xy - point))
        slot = tuple(job.dst)
        if slot not in best or score < best[slot][0]:
            best[slot] = (score, (drift, job, point))
    return sorted(
        (fix for _, fix in best.values()), key=lambda fix: (fix[0] > 0.13, -fix[0])
    )


def _arrange(agent, jobs):
    from .motion import clear_view
    from .skills import Job

    c = agent.camera
    textured = _textured_table(c)
    agent.mem["digit_texture"] = textured
    row = pads(c, proposals(c)) if len(jobs) < 5 else []
    if len(jobs) < len(row):
        # Give the arms time to settle, then combine observations before
        # ranking. Never infer an unseen digit from the gap in a row.
        yield clear_view(agent)
        yield None
        c = agent.camera
        for a, _, value in numbers(c, proposals(c)):
            if len(jobs) < len(row) and all(
                np.linalg.norm(a.xy - j.obj.xy) > 0.025 for j in jobs
            ):
                jobs.append(Job(a, row[len(jobs)].xy, mode="digit", digit=value))
    pads_xy = (
        [p.xy for p in row]
        if len(row) == len(jobs)
        else sorted((job.dst for job in jobs), key=lambda p: p[0])
    )
    color = np.median([j.obj.color for j in jobs], axis=0)
    digits = []
    for job in sorted(jobs, key=lambda j: j.obj.xy[0]):
        reading = yield from _read_source(agent, job.obj)
        if reading and reading[0] == job.digit and job.digit in (1, 7):
            # A hook has asymmetric rotated bounds. Fuse centers only
            # when both independent readings agree on the directed pose.
            _, seen = reading
            if (
                np.cos(seen.jaw - job.obj.jaw) > 0.985
                and np.linalg.norm(seen.xy - job.obj.xy) < 0.009
            ):
                reading = (job.digit, replace(seen, xy=(job.obj.xy + seen.xy) / 2))
        if (
            reading is None
            and np.ptp(job.obj.color) < 33
            and job.obj.contour is not None
        ):
            alternate = rectify_digit(c, job.obj, painted="force")
            if 0.036 < alternate[1].l < 0.054 and abs(alternate[1].jaw) < np.deg2rad(
                55
            ):
                reading = alternate
        if textured and reading and np.ptp(job.obj.color) < 132:
            _, seen = reading
            if (
                not 0.032 < seen.l < 0.057
                or abs(seen.jaw) > np.deg2rad(65)
                or np.linalg.norm(seen.xy - job.obj.xy) > 0.031
            ) and abs(job.obj.jaw) < np.deg2rad(65):
                reading = None
        digits.append(reading or (job.digit, job.obj))
    digits.sort(key=lambda pair: -pair[0])
    for job, (value, a), p in zip(jobs, digits, pads_xy):
        job.obj, job.dst, job.turn, job.digit = a, p, -a.jaw, value
        job.z = 0.003
        if value == 7:
            job.obj = _seven_grip(a, _pinch_bias(agent, job))

    # Consume the queue here so the withdrawal observation still belongs to
    # this pad. The outer program performs the usual two-arm reset.
    order = _placement_order(jobs)
    jobs.clear()
    jobs.extend(order)
    placed = []
    missed = []
    while jobs:
        job = jobs.popleft()
        spare = agent.frames + 130 * len(jobs) + 205 < 920
        if not (yield from _place(agent, job, spare)):
            missed.append(job)
            continue
        yield None
        if agent.frames + 146 * len(jobs) + 175 < 960:
            fix = pad_correction(agent.camera, agent.last, job, placed)
            if fix is not None and (
                yield from _place(agent, fix, False, support=job.z)
            ):
                job = fix
        placed.append(job)

    # Empty lifts are cheaper than transfers. Spend remaining time on
    # one fresh approach per missed source, only if its face is still
    # there. Preserve its original slot even after other pads were filled.
    for job in missed:
        if agent.frames + 245 > 970:
            break
        reading = yield from _read_source(agent, job.obj)
        if reading is None or reading[0] != job.digit:
            continue
        _, seen = reading
        if agent.frames + 190 > 970:
            break
        retry = replace(job, obj=seen, turn=-seen.jaw)
        if (yield from _place(agent, retry, False, np.deg2rad(-20))):
            placed.append(retry)

    # A nonempty lift does not prove the piece stayed in the grasp. Recheck
    # the row after the last withdrawal, including pads with close neighbors.
    if len(placed) == len(order) and agent.frames + 215 < 970:
        yield clear_view(agent)
        yield None
        agent.last = None
        for drift, job, point in _displaced(agent.camera, placed, color):
            if agent.frames + 155 > 1010:
                break
            support = job.z if drift < 0.026 else 0.0
            source = replace(job.obj, xy=point, h=job.obj.h + support)
            reading = yield from _read_source(agent, source)
            if reading is None or reading[0] != job.digit:
                continue
            _, seen = reading
            if np.linalg.norm(seen.xy - job.dst) > 0.010:
                fix = replace(job, obj=seen, turn=-seen.jaw)
                yield from _place(agent, fix, False, support=support)


def scan_digits(agent, jobs):
    """Park the inactive arm out of view until the outer program resets both."""
    from .generalization import DollStart, place_dolls
    from .motion import clear_view

    program = place_dolls if jobs and isinstance(jobs[0], DollStart) else _arrange
    park = clear_view(agent)
    for step in program(agent, jobs):
        if step is not None and step.label == "home":
            step = replace(
                park,
                goals={s: park.goals[s] for s in step.goals},
                speed=0.14 if program is _arrange else 0.11,
            )
        yield step
