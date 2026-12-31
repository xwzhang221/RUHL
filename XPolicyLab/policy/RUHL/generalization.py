"""Select a consistent family of dolls and order moves around occupied slots."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np

from .regions import components
from .skills import Job, arms
from .vision import proposals, unique


class DollStart(Job):
    """Route a row through the existing scan_digits generator entry point.

    Agent.run dispatches by the first queued mode. Restore doll mode before
    executing any transfer, so all grasp and aperture logic remains shared.
    """


_BROAD_PROFILE = (1.45, 0.42, 0.40)


def _yellow_paint(color):
    # Orange crowns can also have little blue under a warm light.
    r, g, b = color
    return min(r, g) - b > 85 and g > 0.78 * r


def _reacquire(c, a, *, bright=False):
    """Refit a local upright body even if its silhouette includes a finger."""
    x, y = np.meshgrid(np.arange(-0.096, 0.097, 0.003), np.arange(-0.096, 0.097, 0.003))
    pos = a.xy + np.c_[x.ravel(), y.ravel()]
    shape = _BROAD_PROFILE if bright else (2.14, 0.39, 0.37)
    z = c.z + (shape[0] - shape[1]) * a.w
    uv = c.project(np.c_[pos, np.full(len(pos), z)])
    field, _ = _outline_fields(c)
    score, xy, lower = _outline_score(c, field, uv, a.w, shape)
    if bright:
        # An interrupted belly can shift the contour midpoint inwards.
        # Change it only when the two projected arcs give a better match.
        distance = np.linalg.norm(xy - a.xy, axis=1)
        best = np.argmax(score - 1.5 * distance)
        if (
            0.008 < distance[best] < 0.04
            and score[best] > max(0.32, score[len(score) // 2] + 0.07)
        ):
            return xy[best]
        return None
    paint, gold, red = _finish_score(c, _lacquer_mask(c), uv, xy, lower, a.w)
    total = score + paint - 0.7 * np.linalg.norm(xy - a.xy, axis=1)
    best = total.argmax()
    if total[best] > 0.44 and gold[best] > 0.35 and red[best] > 0.15:
        return xy[best]
    return None


def _yellow_bodies(c, height):
    r, g, b = c.rgb.astype("f").transpose(2, 0, 1)
    yellow = (r - b > 90) & (g - b > 83) & (g > 120)
    return components(c, yellow, height, 65, 3)


def _isolate_small(c, family):
    """Remove joined shadows and fingertip edges before comparing close widths."""
    small = sorted(family, key=lambda a: a.w)[:2]
    if small[1].w - small[0].w > 0.010 and small[0].w < 0.043:
        return family
    paint = list(_yellow_bodies(c, 0.036))
    result = list(family)
    for i, a in enumerate(family):
        if a is not small[0] and a is not small[1]:
            continue
        for b in paint:
            if (
                0.62 * a.w < b.w < a.w
                and b.solid > 0.84
                and np.linalg.norm(a.xy - b.xy) < 0.032
            ):
                result[i] = b
                break
    return result


def _refresh_bright(c, a, *, relay=False):
    """Recheck after an arm moves away. Allow extra travel after a release."""
    # At a handoff h encodes an elevated pinch. Use the observed width
    # for the silhouette plane, independent of the grasp height.
    height = min(0.080, 0.78 * a.w) if relay else 0.44 * a.h
    for peer in _yellow_bodies(c, height):
        joined = relay and peer.l > 2 * peer.w
        if (
            (joined or peer.solid > 0.85)
            and 0.73 * a.w < peer.w < 1.26 * a.w
            and 0.006 < np.linalg.norm(peer.xy - a.xy) < (0.070 if relay else 0.035)
        ):
            if joined:
                # A joined mask can have low solidity. Only use its arcs.
                found = _reacquire(c, replace(a, w=0.100), bright=True)
                if found is not None:
                    a.xy = found
            else:
                a.xy = peer.xy
            break


def _align_end(c, dst, width, metallic):
    """Regrasp one outlier only when the other four form the intended row."""
    group = dolls(c, proposals(c))
    if len(group) != 5:
        return None
    body = group[-1]
    front = np.array([a.xy for a in group[:-1]])
    level = np.median(front[:, 1])
    # Reject ambiguous ranks, tilted rows, and a distant or occupied end.
    if (
        np.min(np.diff(front[:, 0])) < 0.050
        or np.ptp(front[:, 1]) > 0.025
        or abs(level - dst[1]) > 0.026
        or not 0.80 < body.w / width < 1.25
        or min(dst[0], body.xy[0]) - front[-1, 0] < 0.105
        or abs(body.xy[1] - level) < 0.019
    ):
        return None
    if metallic:
        if not _metallic_family(c):
            return None
        obj = replace(body, h=0.15, jaw=np.pi / 2)
    else:
        if min(body.color[:2]) - body.color[2] < 75:
            return None
        obj = replace(body, h=0.166, jaw=np.pi / 2)
    return Job(
        obj,
        np.array([dst[0], level]),
        z=-0.002,
        mode="doll",
        clearance=0.212,
        side="right",
    )


def place_dolls(agent, jobs):
    from collections import deque

    from .motion import clear_view

    end = max(jobs, key=lambda job: job.dst[0])
    width = end.obj.w
    metallic = end.z == -0.002
    wide = not end.obj.fit and width > 0.09
    yield from _place_row(agent, jobs)
    # Wide or slippery bodies can settle outside the row despite a loaded
    # gripper reading. Allow one more transfer after the arms withdraw.
    if (wide or metallic) and agent.frames < 865:
        yield clear_view(agent)
        yield None
        agent.last = None
        repair = _align_end(agent.camera, end.dst, width, metallic)
        if repair is not None:
            yield from _place_row(agent, deque([repair]))


def _place_row(agent, jobs):
    from .digits import _vertical
    from .motion import clear_view, transfer

    jobs[0] = replace(jobs[0], mode="doll")
    largest = max(j.obj.w for j in jobs)
    while jobs:
        job = jobs.popleft()
        a = job.obj
        if (
            not a.fit
            and a.w < 0.062
            and _yellow_paint(a.color)
            and abs(a.xy[0]) > 0.30
            and agent.last is not None
        ):
            _refresh_bright(agent.camera, a)
        if job.obj.w < largest:
            # A diagonal second leg can be short in x but still swing a
            # slender doll off its foot. Include the full travel distance.
            if a.fit:
                narrow = a.w < 0.048
                across = np.linalg.norm(a.xy - job.dst) > 0.30
            elif a.w < 0.034 and a.h > 1.8 * a.w:
                narrow = across = np.linalg.norm(a.xy - job.dst) > 0.23
            else:
                across = abs(a.xy[0] - job.dst[0]) > 0.25
                narrow = across and (
                    0.039 < a.w < 0.058 or (a.w < 0.039 and a.h > 1.9 * a.w)
                )
            for step in transfer(agent, job):
                if step is not None and step.label == "carry":
                    if narrow and across:
                        step = replace(step, speed=0.052, stay=4)
                    # A short swing can finish in only a few ticks. Bound
                    # acceleration without slowing the entire approach.
                    if (
                        not a.fit
                        and a.w < 0.058
                        and _yellow_paint(a.color)
                        and np.linalg.norm(a.xy - job.dst) > 0.20
                    ):
                        step = replace(step, minimum=24)
                    elif a.fit and across and 0.040 < a.w < 0.048 and a.h < 1.45 * a.w:
                        # A squat body held low can rotate between the
                        # pads during the swing. Ease into the descent.
                        step = replace(step, speed=0.038, minimum=30)
                if step is not None and narrow and step.label == "release":
                    step = replace(step, minimum=9)
                if (
                    step is not None
                    and narrow
                    and across
                    and step.label in ("approach landing", "land", "withdraw")
                ):
                    yield from _vertical(agent, step)
                else:
                    yield step
            continue
        # A missed grasp can push a large body out from behind the arm.
        # Refresh its center before the primitive's orthogonal second try.
        missed = False
        released = False
        flush = job.z == -0.002
        wide = a.w > 0.095 and a.h > 0.150
        for step in transfer(agent, job):
            if step is None:
                yield None
            elif step.label == "miss":
                yield step
                if not missed and agent.frames + 120 * len(jobs) + 170 < 1000:
                    missed = True
                    yield clear_view(agent)
                    yield None
                    c = agent.camera
                    if flush:
                        found = _reacquire(c, job.obj)
                        if found is not None:
                            job.obj.xy = found
                            continue
                    if job.obj.w > 0.095 and not job.obj.fit:
                        # If the open jaw did not clear the belly, retry
                        # on the narrower upper curve.
                        job.obj.h = min(0.192, job.obj.h + 0.018)
                    group = dolls(c, proposals(c))
                    if not group:
                        continue
                    big = group[-1]
                    a = job.obj
                    if (
                        0.009 < np.linalg.norm(big.xy - a.xy) < 0.14
                        and 0.78 < big.w / largest < 1.28
                        and np.linalg.norm(big.color - a.color) < 80
                    ):
                        a.xy = big.xy.copy()
            elif wide and step.label == "carry":
                # A wide body hangs from the upper curve. Limit acceleration
                # during the swing, especially before a relay regrasp.
                yield replace(step, speed=0.052, minimum=18, stay=4)
            elif job.obj.fit and step.label == "carry":
                yield replace(step, speed=0.058, stay=4)
            elif (flush or wide) and step.label in ("descend", "touch"):
                # Keep the open fingers centered around the wide waist.
                yield from _vertical(agent, step)
            elif flush and step.label == "pinch":
                yield replace(step, minimum=9)
            elif step.label in ("lift", "approach landing", "land", "withdraw"):
                yield from _vertical(agent, step)
            elif step.label == "release":
                # Land already holds still for two ticks. Ease open to 1.0.
                released = True
                yield replace(step, minimum=9)
            else:
                yield step
        if jobs and np.linalg.norm(jobs[0].obj.xy - job.dst) < 0.002:
            if not released:
                # No second arm should descend onto an empty relay point.
                jobs.popleft()
            elif (
                wide
                and _yellow_paint(a.color)
                and np.linalg.norm(job.dst - agent.camera.robot[job.side][0][:2]) > 0.42
            ):
                # An extended wrist can leave the wide base rocking. Observe
                # where it settled once that arm has cleared the handoff.
                yield from agent.switch(jobs[0].side)
                yield None
                _refresh_bright(agent.camera, jobs[0].obj, relay=True)


def _silhouettes(c):
    """Compare each face with its local table, including the arm envelope.

    The envelope covers more than the fingers. Keep chromatic foreground
    inside it but require extra contrast there to reject the links themselves.
    """
    lab = cv2.cvtColor(c.rgb, cv2.COLOR_RGB2LAB)
    small = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    table = cv2.resize(cv2.medianBlur(small, 25), lab.shape[1::-1])
    delta = np.linalg.norm(cv2.absdiff(lab, table) * [0.65, 1, 1], axis=2)
    spread = np.ptp(c.rgb, axis=2)
    visible = (c.robot_mask_head() == 0) | (spread > 54)
    # Multiple thresholds preserve both a uniformly bright body and the dark
    # painted bands between reflective highlights on a lacquered doll.
    for mask in (
        (delta > 18) & (spread > 87),
        (delta > 24) & (spread > 45),
        (delta > 27) & visible,
    ):
        parts = list(components(c, mask, 0.036, 42, 5))
        # Closing fills highlights but can erase a narrow strip of table
        # between two bodies. Check the unclosed support for five peers
        # before trying to cut a silhouette that actually overlaps.
        kernel = np.ones((3, 3), np.uint8)
        cores = [
            a
            for a in components(c, cv2.erode(np.uint8(mask), kernel), 0.036, 42, 1)
            if a.solid > 0.82
            and 0.013 < a.w < 0.13
            and a.l < 3.15 * a.w
            and -0.28 < a.xy[1] < 0.10
        ]
        if 5 <= len(cores) <= 24:
            for a in cores:
                peers = [b for b in cores if np.linalg.norm(a.color - b.color) < 42]
                if (
                    len(peers) != 5
                    or sum(np.linalg.norm(a.color - b.color) < 42 for b in parts) != 4
                ):
                    continue
                # Restore each core separately so dilation cannot rejoin them.
                body = np.zeros(mask.shape, np.uint8)
                cv2.drawContours(body, [a.contour], -1, 1, -1)
                for outline in components(
                    c, cv2.dilate(body, kernel) & mask, 0.036, 42, 1
                ):
                    yield replace(outline, quality=1.24)
        vivid = [a for a in parts if np.ptp(a.color) > 95 and -0.28 < a.xy[1] < 0.10]
        if len(vivid) <= 24:
            # A finger can divide a single saturated body into two blobs.
            # Bridge only a narrow, dark interruption between matching faces.
            for a, b in combinations(vivid, 2):
                if (
                    min(a.w, b.w) > 0.05
                    or max(a.w, b.w) > 0.09
                    or np.linalg.norm(a.color - b.color) > 42
                ):
                    continue
                if np.linalg.norm(a.xy - b.xy) > 0.105:
                    continue
                x, y, w, h = cv2.boundingRect(a.contour)
                u, v, m, n = cv2.boundingRect(b.contour)
                # The leg of a U-shaped visible fragment may extend
                # underneath the other fragment in the image.
                if min(y + h, v + n) - max(y, v) < 0.65 * min(h, n) or not (
                    -0.6 * min(w, m) < max(u - x - w, x - u - m) < 0.5 * max(w, m)
                ):
                    continue
                xx, yy = (
                    np.rint(
                        np.linspace((x + w / 2, y + h / 2), (u + m / 2, v + n / 2), 21)
                    )
                    .astype(int)
                    .T
                )
                if (c.rgb[yy, xx].max(1) < 60).sum() < 3:
                    continue
                hull = cv2.convexHull(np.vstack((a.contour, b.contour)))
                center, size, _ = cv2.minAreaRect(c.xy(hull[:, 0], 0.036).astype("f"))
                if 0.060 < min(size) < 0.115 and max(size) < 0.22:
                    yield replace(
                        a,
                        xy=np.array(center),
                        w=min(size),
                        l=max(size),
                        solid=0.99,
                        quality=1.27 - 0.10 * min(size) / max(size),
                        contour=hull,
                    )
        yield from parts


def _lacquered(c, parts):
    """Join a red base to a gold crown interrupted by a black finger."""
    feet = [
        a
        for a in parts
        if 0.015 < a.w < 0.055
        and a.l < 0.08
        and a.color[0] > 3 * max(a.color[1:])
        and a.solid < 0.8
    ]
    if not feet:
        return
    r, g, b = c.rgb.astype("f").transpose(2, 0, 1)
    gold = (g - b > 30) & (g > 0.73 * r) & (r > 55)
    crowns = [
        a
        for a in components(c, gold, 0.036, 20, 5)
        if 0.009 < a.w < 0.065 and a.l < 0.085 and -0.25 < a.xy[1] < 0.18
    ]
    if not 4 <= len(crowns) <= 20:
        return
    for foot in feet:
        radial = foot.xy - c.org[:2]
        for cap in crowns:
            d = cap.xy - foot.xy
            length = np.linalg.norm(d)
            if not 0.055 < length < 0.13 or d @ radial < 0.85 * length * np.linalg.norm(
                radial
            ):
                continue
            uv = c.project(
                np.c_[np.linspace(foot.xy, cap.xy, 21), np.full(21, c.z + 0.036)]
            )
            x, y = np.clip(
                np.rint(uv).astype(int), 0, np.array(c.rgb.shape[1::-1]) - 1
            ).T
            if (c.rgb[y, x].max(1) < 60).sum() < 5:
                continue
            hull = cv2.convexHull(np.vstack((foot.contour, cap.contour)))
            center, size, _ = cv2.minAreaRect(c.xy(hull[:, 0], 0.036).astype("f"))
            if min(size) > 0.04 and max(size) < 3 * min(size):
                yield replace(
                    foot,
                    contour=hull,
                    xy=np.array(center),
                    w=min(size),
                    l=max(size),
                    color=(foot.color + cap.color) / 2,
                    solid=0.96,
                    quality=0.96 + min(size),
                )


def _split_pair(c, a):
    """Separate touching bodies at the saddle between two interior disks."""
    x, y, w, h = cv2.boundingRect(a.contour)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(mask, [a.contour], -1, 1, -1, offset=(1 - x, 1 - y))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = np.argwhere(
        (dist == cv2.dilate(dist, np.ones((9, 9), np.uint8)))
        & (dist > 0.56 * dist.max())
    )
    if len(peaks) < 2:
        return []
    # Subsample flat ridges. Two peaks on the same round belly have no
    # appreciable saddle, even if a specular highlight divides its paint.
    peaks = peaks[:: max(1, len(peaks) // 24)]
    p, q = max(
        combinations(peaks, 2), key=lambda pair: np.linalg.norm(pair[0] - pair[1])
    )
    r, s = dist[tuple(p)], dist[tuple(q)]
    length = np.linalg.norm(q - p)
    if length < max(0.86 * (r + s), 0.42 * max(w, h)):
        return []
    line = np.linspace(0, 1, 41)
    profile = dist[tuple(np.rint(p[:, None] + (q - p)[:, None] * line).astype(int))]
    cut = line[10:31][profile[10:31].argmin()]
    if profile[10:31].min() > 0.78 * min(r, s):
        return []
    cut = np.clip(cut, r / (r + s) - 0.08, r / (r + s) + 0.08)
    coords = np.argwhere(mask)
    first = (coords - p) @ (q - p) < cut * length**2
    # When both sides of the seam are visible, join the two concavities
    # instead of bisecting projected bodies of different radii.
    defects = cv2.convexityDefects(
        a.contour, cv2.convexHull(a.contour, returnPoints=False)
    )
    if defects is not None and len(defects) >= 2:
        two = sorted(defects.reshape(-1, 4), key=lambda d: -d[3])[:2]
        u, v = [a.contour[d[2], 0, ::-1] - [y - 1, x - 1] for d in two]
        axis = (v - u)[::-1] * [1, -1]
        if (
            two[1][3] > 256 * 0.24 * min(r, s)
            and abs(axis @ (q - p)) > 0.90 * length * np.linalg.norm(axis)
            and (p - u) @ axis * ((q - u) @ axis) < 0
        ):
            first = (coords - u) @ axis < 0
    parts = []
    for subset in (coords[first], coords[~first]):
        piece = np.zeros_like(mask)
        piece[tuple(subset.T)] = 1
        contours = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        t = max(contours, key=cv2.contourArea) + np.int32([x - 1, y - 1])
        center, size, _ = cv2.minAreaRect(c.xy(t[:, 0], 0.036).astype("f"))
        solid = cv2.contourArea(t) / max(1, cv2.contourArea(cv2.convexHull(t)))
        if min(size) < 0.024 or max(size) > 0.21 or solid < 0.65:
            return []
        parts.append(
            replace(
                a,
                xy=np.array(center),
                contour=t,
                w=min(size),
                l=max(size),
                solid=solid,
                quality=solid + 0.23,
            )
        )
    return parts


def _family(pool):
    """Compare whole five-member progressions, including the two extremes."""
    if len(pool) < 5:
        return []
    pool.sort(key=lambda a: 0.25 * a.w + 0.4 * a.l)
    idx = np.array(list(combinations(range(len(pool)), 5)))
    sizes = np.array([0.25 * a.w + 0.4 * a.l for a in pool])[idx]
    aspect = np.log([a.l / a.w for a in pool])[idx]
    colors = np.array([a.color for a in pool])[idx]
    quality = np.array([a.quality for a in pool])[idx]
    gaps = np.diff(sizes, axis=1)
    mean = sizes.mean(1)
    # Normalize by mean size so either a small or a large family can win.
    cost = (
        np.linalg.norm(colors.std(1), axis=1) / 42
        + 1.45 * aspect.std(1)
        + 3 * gaps.std(1) / mean
        + np.maximum(0, 0.09 - gaps.min(1) / mean) * 4
        - 1.3 * quality.mean(1)
    )
    return [pool[i] for i in idx[cost.argmin()]]


def _metallic_family(c, retry=False):
    """Connect reflected gold and red paint, retaining the dark waist.

    Require the two finishes on each silhouette. This prevents a field
    of yellow faces or patches of wood from enabling the metallic fit.
    """
    r, g, b = c.rgb.astype("f").transpose(2, 0, 1)
    red = (r > 54) & (g < 0.45 * r) & (b < 0.40 * r)
    gold = (g - b > 32) & (g > 0.72 * r) & (r > 55)
    # The table can supply reddish pixels through a reflective green
    # finish. Require saturated red paint as well as gold highlights.
    deep_red = red & (g < 0.30 * r) & (b < 0.32 * r)
    if deep_red.sum() < 150 or gold.sum() < 100:
        return []
    if retry:
        red &= g < 50  # Exclude reddish wood joined to the rear crown.

    def painted(a):
        if not (
            abs(a.xy[0]) < 0.46
            and -0.28 < a.xy[1] < 0.10
            and 0.015 < a.w < 0.105
            and a.l < min(0.23, 3.8 * a.w)
            and a.solid > (0.55 if retry else 0.60)
        ):
            return False
        x, y, w, h = cv2.boundingRect(a.contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [a.contour], -1, 1, -1, offset=(-x, -y))
        # The smallest base can have only a sliver of red visible.
        fraction = 0.01 if retry and a.w < 0.025 else 0.045
        return all(
            (mask & color[y : y + h, x : x + w]).sum() > fraction * mask.sum()
            for color in (red, gold)
        )

    bodies = [a for a in components(c, red | gold, 0.036, 45, 9) if painted(a)]
    if not retry and 2 <= len(bodies) < 5:
        return _metallic_family(c, retry=True)
    if retry and len(bodies) == 4:
        # A smaller rear doll can overlap the crown of a larger one.
        pair = max(bodies, key=lambda a: a.l)
        if pair.l > 0.16 and pair.l > 2.8 * pair.w:
            _, y, _, h = cv2.boundingRect(pair.contour)
            mask = np.zeros_like(red, dtype=np.uint8)
            cv2.drawContours(mask, [pair.contour], -1, 1, -1)
            mask[y + h // 3] = 0
            bodies = [a for a in bodies if a is not pair]
            bodies.extend(a for a in components(c, mask, 0.036, 45, 1) if painted(a))
        if len(bodies) != 5:
            # The silhouette split can separate a pair joined by the paint mask.
            bodies = [a for a in _doll_candidates(c, []) if painted(a)]
    return bodies if len(bodies) == 5 else []


def _doll_candidates(c, items):
    candidates = []
    silhouettes = list(_silhouettes(c))
    for a in silhouettes:
        if (
            0.015 < a.w < 0.14
            and 0.028 < a.l < 0.245
            and a.l < 3.15 * a.w
            and a.solid > 0.55
            and abs(a.xy[0]) < 0.49
            and -0.28 < a.xy[1] < 0.10
        ):
            candidates.append(
                replace(
                    a, quality=max(a.quality, a.solid + 0.18 * np.ptp(a.color) / 255)
                )
            )
    candidates.extend(_lacquered(c, silhouettes))
    # Look for missing members *before* filling holes with edge proposals.
    # The merged outline itself may exceed the single-body size limit.
    colored = unique(candidates, 0.047, 18, ratio=0.79)
    for a in silhouettes:
        if not (
            0.105 < a.l < 0.36
            and 0.04 < a.w < 0.19
            and a.solid < 0.94
            and abs(a.xy[0]) < 0.47
            and -0.28 < a.xy[1] < 0.10
        ):
            continue
        peers = [b for b in colored if np.linalg.norm(a.color - b.color) < 64]
        if 3 <= len(peers) < 5 and a.l > 1.45 * np.median([b.l for b in peers]):
            candidates.extend(_split_pair(c, a))
    # Edge proposals can rescue a neutral or low-contrast family. Prefer a
    # complete colored silhouette over an outline of an interior decoration.
    candidates.extend(
        replace(a, quality=a.solid - 0.57)
        for a in items
        if 0.016 < a.w < 0.14
        and 0.029 < a.l < min(0.245, 3.1 * a.w)
        and a.solid > 0.63
        and abs(a.xy[0]) < 0.49
        and -0.28 < a.xy[1] < 0.10
    )
    # Suppress neutral arm and table fragments before they consume the
    # candidate budget. Compare chromaticity independently of shadows.
    vivid = [
        a
        for a in candidates
        if a.quality > 0.62 and np.ptp(a.color) > 98 and a.xy[1] < 0.08
    ]
    if len(vivid) >= 5:
        # Bound the color comparisons on heavily textured tables.
        vivid = sorted(vivid, key=lambda a: -a.quality)[:80]
        colors = np.array([a.color for a in vivid])
        chroma = colors - colors.mean(1, keepdims=True)
        for anchor in range(len(vivid)):
            peers = [
                a
                for a, distance in zip(
                    vivid, np.linalg.norm(chroma - chroma[anchor], axis=1)
                )
                if distance < 47
            ]
            if len(unique(peers, 0.047, 6, ratio=0.79)) >= 5:
                candidates = peers
                break
    pool = unique(candidates, 0.047, 18, ratio=0.79)
    pool = [
        a
        for a in pool
        if not any(
            b.l > 1.5 * a.l
            and b.quality > a.quality - 0.12
            and np.linalg.norm(b.xy - a.xy) < b.l * 0.58
            and cv2.pointPolygonTest(
                b.contour, tuple(c.project([*a.xy, c.z + 0.036])), False
            )
            >= 0
            for b in pool
        )
    ]
    return _family(pool)


def _outline_fields(c):
    """Smoothed RGB gradient tensor, normalized to limit specular highlights."""
    rgb = cv2.GaussianBlur(c.rgb.astype("f"), (5, 5), 1)
    gx, gy = [cv2.Sobel(rgb, cv2.CV_32F, i, 1 - i) for i in (1, 0)]
    xx, yy, xy = [(p * q).sum(2) for p, q in ((gx, gx), (gy, gy), (gx, gy))]
    norm = xx + yy + 120**2
    field = np.stack((xx / norm, yy / norm, xy / norm), 2)
    return cv2.GaussianBlur(field, (7, 7), 1.2), rgb


def _outline_score(c, field, uv, width, shape):
    """Project a round head and belly on one vertical axis.

    Back-project the crown center at its own height. The two arcs face
    away from one another along the projected vertical. Use the pinhole
    Jacobian to expand each sphere along its apparent contour normals.
    """
    aspect, cap, belly = shape
    z = (aspect - cap) * width
    pos = c.xy(uv, z)
    top = np.c_[pos, np.full(len(pos), z + c.z)]
    base = top.copy()
    base[:, 2] = c.z + width * belly
    lower = c.project(base)
    vector = lower - uv
    axis = vector / np.maximum(0.01, np.linalg.norm(vector, axis=1, keepdims=True))
    cross = axis[:, ::-1] * [1, -1]
    dp = c.P[:2] - uv[:, :, None] * c.P[2]
    matrix = dp @ dp.transpose(0, 2, 1)

    def arc(center, xyz, radius, t):
        n = np.cos(t)[:, None] * axis[:, None] + np.sin(t)[:, None] * cross[:, None]
        shift = n @ matrix
        shift /= np.sqrt((n * shift).sum(2, keepdims=True))
        scale = radius * width / ((xyz - c.org) @ c.R[:, 2])
        return center[:, None] + scale[:, None, None] * shift, n

    a, na = arc(uv, top, cap, np.linspace(0.59, 1.41, 11) * np.pi)
    b, nb = arc(lower, base, 0.5, np.linspace(-0.48, 0.48, 11) * np.pi)
    side = np.array([0.5, -0.5]) * np.pi
    p, ns = arc(uv, top, cap, side)
    q, _ = arc(lower, base, 0.5, side)
    px = np.concatenate([a, b, 0.7 * p + 0.3 * q, 0.3 * p + 0.7 * q], 1).astype("f")
    n = np.concatenate([na, nb, ns, ns], 1).astype("f")
    xx, yy, xy = cv2.split(cv2.remap(field, px, None, cv2.INTER_LINEAR))
    x, y = n.transpose(2, 0, 1)
    # Reward normal edge energy and penalize tangential texture.
    align = xx * (x * x - 0.45 * y * y) + yy * (y * y - 0.45 * x * x) + 2.9 * xy * x * y
    score = (
        0.44 * align[:, :11].mean(1)
        + 0.33 * align[:, 11:22].mean(1)
        + 0.23 * align[:, 22:].mean(1)
    )
    return score, pos, lower


def _paint(c, rgb, uv, width, pos, lower, shape):
    """Compare crown and face separately across siblings in this image."""
    z = (shape[0] - shape[1]) * width
    depth = (np.c_[pos, np.full(len(pos), z + c.z)] - c.org) @ c.R[:, 2]
    focal = np.linalg.norm(c.P[0] - c.P[2] * (c.P[0] @ c.P[2]))
    size = width * focal / depth

    def patch(p, dy):
        offsets = np.stack(np.meshgrid([-0.15, 0, 0.15], dy), axis=-1).reshape(-1, 2)
        pixels = p[:, None] + size[:, None, None] * offsets
        return cv2.remap(rgb, pixels.astype("f"), None, cv2.INTER_LINEAR)

    top = patch(uv, [-0.16, -0.06, 0.04])
    light = patch(0.8 * uv + 0.2 * lower, [0.13, 0.24, 0.35, 0.46])
    cap = top.mean(1)
    face = np.sort(light, axis=1)[:, -4:].mean(1)
    uniform = np.linalg.norm(top.std(1), axis=1)
    lift = np.linalg.norm(face - cap, axis=1)
    return (
        cap,
        face,
        0.12 * np.clip(lift / 145, 0, 1) - 0.12 * np.clip(uniform / 80, 0, 1),
    )


def _lacquer_mask(c):
    r, g, b = c.rgb.astype("f").transpose(2, 0, 1)
    red = (r > 45) & (g < 0.46 * r) & (b < 0.44 * r)
    gold = (g - b > 26) & (g > 0.71 * r) & (r > 55)
    return cv2.GaussianBlur(np.stack((red, gold), 2).astype("f"), (5, 5), 1.2)


def _finish_score(c, mask, pixels, pos, lower, width):
    """Sample paint inside both ends, discounting a similarly painted surround."""
    axis = lower - pixels
    depth = (np.c_[pos, np.full(len(pos), width + c.z)] - c.org) @ c.R[:, 2]
    focal = np.linalg.norm(c.P[0] - c.P[2] * (c.P[0] @ c.P[2]))
    scale = width * focal / depth
    theta = np.arange(12) * np.pi / 6
    ring = np.c_[np.cos(theta), np.sin(theta)]

    def support(center, radius):
        samples = center[:, None] + scale[:, None, None] * radius * ring
        return cv2.remap(mask, samples.astype("f"), None, cv2.INTER_LINEAR).mean(1)

    top = support(pixels, 0.25)
    middle = support(pixels + 0.57 * axis, 0.33)
    foot = support(lower + 0.14 * axis, 0.34)
    outer = support(pixels + 0.5 * axis, 1.12)
    q = (
        top[:, 1]
        + foot[:, 0]
        + 0.4 * (top[:, 0] + foot[:, 1])
        + 0.75 * middle.sum(1)
        - outer.sum(1)
    )
    return 0.22 * q, top[:, 1], foot[:, 0]


def _match_row(c, fields, uv, grid, shape, widths, lacquer=None):
    field, rgb = fields
    choices = []
    for width in widths:
        pos = c.xy(uv, (shape[0] - shape[1]) * width)
        use = (abs(pos[:, 0]) < 0.46) & (pos[:, 1] > -0.28) & (pos[:, 1] < 0.018)
        pixels = uv[use]
        if len(pixels) < 50:
            return None
        score, pos, lower = _outline_score(c, field, pixels, width, shape)
        if lacquer is not None:
            bonus, gold, red = _finish_score(c, lacquer, pixels, pos, lower, width)
            score += bonus
        m = np.zeros(grid, "f")
        m.ravel()[use] = score
        peak = (m == cv2.dilate(m, np.ones((7, 7), np.uint8))).ravel()[use]
        ix = np.argsort(-score * peak)[:50]
        cap, face, bonus = _paint(c, rgb, pixels[ix], width, pos[ix], lower[ix], shape)
        if lacquer is not None:
            choices.append((score[ix], pos[ix], pixels[ix], gold[ix], red[ix]))
        else:
            choices.append((score[ix] + bonus, pos[ix], pixels[ix], cap, face))
    scores, positions, pixels, caps, faces = map(np.array, zip(*choices))
    # Keep competing assignments until the two largest sizes are visible.
    costs = -scores[0]
    ids = np.arange(len(costs))[:, None]
    for i in range(1, 5):
        prev = (np.arange(i), ids)

        def delta(m, prev=prev, i=i):
            return np.linalg.norm(m[prev][:, :, None, :] - m[i], axis=-1)

        diff = (
            0
            if lacquer is not None
            else (delta(caps) / 360 + delta(faces) / 520).mean(1)
        )
        overlap = delta(positions) < 0.078
        if lacquer is not None:
            overlap |= delta(pixels) < 0.03 * np.linalg.norm(c.P[1])
        val = costs[:, None] - scores[i] + diff + overlap.any(1) * 10
        a, b = np.unravel_index(np.argsort(val.ravel())[:100], val.shape)
        ids = np.c_[ids[a], b]
        costs = val[a, b]
    j = np.arange(5), ids[0]
    if lacquer is not None:
        if (
            (caps[j] > 0.35).sum() < 4
            or (faces[j] > 0.16).sum() < 3
            or min(scores[j]) < 0.32
        ):
            return None
        u, v = pixels[j].T
        colors = rgb[v, u]
    else:
        colors = caps[j]
    return -costs[0], positions[j], pixels[j], colors, scores[j], shape, widths


def _clutter_family(c, busy):
    """Search the reachable strip for a common 3-D profile and size progression."""
    from .vision import Item

    fields = _outline_fields(c)
    x, y = np.meshgrid(np.arange(0, c.rgb.shape[1], 2), np.arange(0, c.rgb.shape[0], 2))
    uv = np.c_[x.ravel(), y.ravel()]
    fits = []
    if not busy:
        # A closed paint mask can join two different sizes. Test one common
        # reflective profile with both finishes supported at separate sites.
        finish = _match_row(
            c,
            fields,
            uv,
            x.shape,
            (2.14, 0.39, 0.37),
            np.linspace(0.026, 0.072, 5),
            _lacquer_mask(c),
        )
        if finish is not None:
            fits.append(finish)
    for shape, diameter in (
        ((1.50, 0.39, 0.38), 0.070),
        ((1.70, 0.40, 0.42), 0.080),
        ((1.55, 0.39, 0.42), 0.086),
        ((1.82, 0.42, 0.40), 0.074),
        ((1.90, 0.44, 0.39), 0.077),
    ):
        widths = np.linspace(0.37, 1, 5) * diameter
        fit = _match_row(c, fields, uv, x.shape, shape, widths)
        if fit is not None:
            fits.append(fit)
    if not fits:
        return []
    # A strong arc on one cap can also explain the next size up. Prefer
    # matches supported across profile changes over an isolated peak.
    locations = np.array([f[1] for f in fits])

    def agreement(fit):
        distance = np.linalg.norm(locations - fit[1], axis=2)
        # Regularize the aspect ratio when weak edges leave two near-ties.
        aspect = fit[-2][0]
        return (
            fit[0]
            - 0.22 * np.minimum(distance / 0.05, 1).mean(0).sum()
            - 0.42 * abs(aspect - 1.70)
        )

    quality, centers, pixels, colors, scores, shape, widths = max(fits, key=agreement)
    # A merged pair can force a bright family through the outline search.
    # Refit the broader profile before projecting the crowns to the table.
    if all(_yellow_paint(color) for color in colors):
        wide = _match_row(
            c, fields, uv, x.shape, _BROAD_PROFILE, np.linspace(0.036, 0.100, 5)
        )
        if wide and min(wide[4]) > 0.28:
            quality, centers, pixels, colors, scores, shape, widths = wide
    print(
        "DOLL FIT",
        round(float(quality), 2),
        shape,
        pixels.tolist(),
        (100 * scores).astype(int).tolist(),
    )
    # Reflective finishes vary in color across the row. Accept a weaker
    # color match only if every size has independent outline support.
    if quality < 1.4 and (min(scores) < 0.30 or quality < 1.20):
        return []
    group = []
    for xy, color, score, w in zip(centers, colors, scores, widths):
        h = w * shape[0]
        theta = np.arange(24) * np.pi / 12
        ring = np.stack((np.cos(theta), np.sin(theta)), 1)
        pts = [
            c.project(np.c_[xy + w * r * ring, np.full(len(theta), z + c.z)])
            for r, z in ((0.5, w * shape[2]), (shape[1], h - w * shape[1]))
        ]
        contour = cv2.convexHull(np.rint(np.vstack(pts)).astype("i"))
        length = max(cv2.minAreaRect(c.xy(contour[:, 0], 0.5 * h).astype("f"))[1])
        group.append(Item(xy, w, length, h, 0.0, color, score, contour, 1.0, fit=score))
    return group


def _busy_table(c):
    """Look for unrelated edges on the table beyond the working strip.

    A few wood-grain contours can saturate a proposal count. Measure their
    support over a fixed physical area, independently of camera zoom.
    """
    region = np.zeros(c.rgb.shape[:2], np.uint8)
    c.hull(region, np.array([[x, y, c.z] for x in (-0.4, 0.4) for y in (0.115, 0.29)]))
    region[c.robot_mask_head() != 0] = 0
    edges = cv2.Canny(cv2.GaussianBlur(c.rgb, (5, 5), 1.0), 55, 120)
    return np.count_nonzero(region & edges) > 0.018 * max(1, np.count_nonzero(region))


def dolls(c, items, *, metallic_family=None, busy=None):
    if metallic_family is None:
        metallic_family = _metallic_family(c)
    family = metallic_family or _doll_candidates(c, items)
    # Grain can produce many false clutter proposals. Keep a complete,
    # high-contrast paint family when all five outlines are well supported.
    vivid = (
        family
        and all(a.quality > 1.0 and np.ptp(a.color) > 120 for a in family)
        and min(np.diff(sorted(a.w for a in family))) > 0.003
        and np.linalg.norm(np.std([a.color for a in family], axis=0)) < 30
    )
    if busy is None:
        busy = _busy_table(c)
    # A plain table does not ensure a clean silhouette: the white face
    # can disconnect a dark crown from its base. Conversely, a single
    # continuous yellow finish is well measured by the outer contour.
    continuous = family and all(
        a.color[1] > 130 and min(a.color[:2]) - a.color[2] > 65 for a in family
    )
    # A cut through two touching silhouettes may leave five detections
    # but truncate both bellies. Recover their common scale from the arcs.
    truncated = continuous and sum(a.solid < 0.84 for a in family) >= 2
    if continuous and not metallic_family:
        # A finger can leave a small fragment at the top of the largest
        # body. Test the same pixels against the unbroken paint mask.
        truncated = truncated or any(
            b.w > 2 * a.w and np.linalg.norm(b.xy - a.xy) < 0.65 * b.w
            for b in _yellow_bodies(c, 0.036)
            for a in family
        )
    if not metallic_family and (truncated or (not vivid and (busy or not continuous))):
        group = _clutter_family(c, busy)
        if group:
            return group
    if not family:
        return []

    if continuous and not metallic_family:
        family = _isolate_small(c, family)

    # Length on a horizontal plane includes the displacement of the crown
    # away from the optical center. Estimate the shared height/diameter ratio
    # from that displacement, then refit each contour at its own mid-height.
    # The two tapered ends together contribute about half a diameter.
    slopes = [np.linalg.norm(a.xy - c.org[:2]) / (c.org[2] - c.z) for a in family]
    ratios = [(a.l / a.w - 0.52) / s for a, s in zip(family, slopes) if s > 0.45]
    ratio = np.clip(np.median(ratios), 1.30, 2.10) if ratios else 1.32
    measured = []
    # A mask can include the shadow or lose part of the belly behind
    # a fingertip. The long axis is more reliable on slender painted dolls.
    slender = np.median([a.l / a.w for a in family]) > 1.95

    for a in family:
        width = a.w
        for _ in range(3):
            slope = np.linalg.norm(a.xy - c.org[:2]) / (c.org[2] - c.z)
            if slender:
                width = 0.22 * width + 0.78 * a.l / (0.52 + slope * ratio)
            height = np.clip(width * ratio, 0.032, 0.157)
            points = c.xy(a.contour[:, 0], 0.49 * height).astype("f")
            center, size, _ = cv2.minAreaRect(points)
            width, length = sorted(size)
            ray = np.asarray(center) - c.org[:2]
            if np.linalg.norm(ray) > 0.01:
                tangent = np.array([-ray[1], ray[0]]) / np.linalg.norm(ray)
                width = min(width, np.ptp(points @ tangent))
        # Reduce the weight of foreshortened length on the far side.
        slope = np.linalg.norm(center - c.org[:2]) / (c.org[2] - c.z)
        diameter = 0.72 * width + 0.28 * length / max(1, 0.52 + slope * ratio)
        if slender:
            # A reflection can truncate either extremity. Blend the
            # inferred height with the directly observed belly width.
            diameter = width = 0.55 * width + 0.45 * height / ratio
        # In perspective, even a symmetric tapered body has its visible
        # midpoint displaced toward the crown. Intersect the near support
        # ray with the table and the far one with the estimated crown plane.
        # Give the base more weight, and bound the change for occlusions.
        center = np.array(center)
        radial = center - c.org[:2]
        radial /= max(1e-6, np.linalg.norm(radial))
        uv = a.contour[:, 0]
        table = c.xy(uv)
        if slender and a.solid > 0.88:
            # The long axis of a tapered body need not pass through the
            # box center. Bisect the two outer rays across its belly.
            tangent = np.array([-radial[1], radial[0]])
            rays = table - c.org[:2]
            angles = np.arctan2(rays @ tangent, rays @ radial)
            center += (
                tangent
                * (angles.min() + angles.max())
                / 2
                * np.linalg.norm(center - c.org[:2])
            )
        foot = (table - center) @ radial
        crown = (c.xy(uv, height) - center) @ radial
        shift = 0.7 * (foot.min() + 0.23 * width) + 0.3 * (crown.max() - 0.20 * width)
        limit = (0.13 if slender and a.solid > 0.88 else 0.10) * width
        center += radial * np.clip(shift, -limit, limit)
        if metallic_family:
            # Glints on the waist can erase the projected diameter. The
            # crown-to-foot extent still separates two nearly equal widths.
            diameter = 0.25 * width + 0.75 * height / ratio
        measured.append(
            (
                diameter,
                replace(a, xy=center, w=width, l=length, h=height, jaw=0.0),
            )
        )
    ordered = [a for _, a in sorted(measured, key=lambda pair: pair[0])]
    # The split can hide one side of the larger doll. When that cuts
    # its width below its neighbor's, use the observed progression of
    # the other four to estimate clearance and the height of its waist.
    big, neighbor = ordered[-1], ordered[-2]
    # When the split leaves two nearly equal widths, the occluded belly
    # loses more diameter than the complete one. Require a shared seam
    # and a clear solidity difference before using that tie-break.
    if (
        neighbor.solid < 0.86
        and big.solid > neighbor.solid + 0.065
        and abs(big.w - neighbor.w) < 0.006
        and np.linalg.norm(big.xy - neighbor.xy) < 0.65 * (big.w + neighbor.w)
        and np.array_equal(big.color, neighbor.color)
    ):
        big, neighbor = neighbor, big
        ordered[-2:] = neighbor, big
    if big.solid < 0.87 and big.w <= neighbor.w:
        step = np.median(np.diff([a.w for a in ordered[:-1]]))
        width = neighbor.w + np.clip(step, 0, 0.016)
        ordered[-1] = replace(big, w=width, h=min(0.157, width * ratio))
    if (
        continuous
        and not metallic_family
        and big.w > 0.095
        and big.h < 1.8 * big.w
    ):
        # Shadows or fingers can shift one end of the box even when the
        # ranking is reliable. Check uncertain members at the family scale.
        for i, (a, w) in enumerate(zip(ordered, np.linspace(0.036, 0.100, 5))):
            h = w * _BROAD_PROFILE[0]
            if a.solid >= 0.94 and a.h < 1.12 * h:
                continue
            found = _reacquire(c, replace(a, w=w), bright=True)
            if found is not None:
                ordered[i] = replace(a, xy=found, h=h)
    if metallic_family and big.solid < 0.86:
        # A parked finger can hide the crown or tilt it away from its foot.
        # Blend the silhouette with the finish at the expected upright scale.
        found = _reacquire(c, replace(big, w=max(big.w, big.h / 2)))
        if found is not None and np.linalg.norm(found - big.xy) < big.w:
            ordered[-1] = replace(ordered[-1], xy=(big.xy + found) / 2)
    return ordered


def doll_slots(widths, compact=False):
    """Distribute the spare span in proportion to adjacent radii."""
    widths = np.asarray(widths, float)
    pairs = (widths[1:] + widths[:-1]) / 2
    gaps = pairs + 0.022
    if compact:
        # Allow for an open finger during each approach. Reserve extra
        # room for the final pair, within the two parked arm envelopes.
        gaps = np.maximum(gaps, 0.061 + np.maximum(widths[:-1], widths[1:]) / 2)
        preferred = np.maximum(gaps, [0.088, 0.094, 0.102, 0.128])
        if preferred.sum() <= 0.44:
            gaps = preferred
        span = np.clip(gaps.sum(), 0.415, 0.44)
    else:
        span = 0.52
        for floor in (0.121, 0.075, 0.055):
            required = np.maximum(gaps, floor)
            if required.sum() <= span:
                gaps = required
                break
    if gaps.sum() > span:
        return None
    weights = pairs - pairs.min() + 0.004
    gaps += (span - gaps.sum()) * weights / weights.sum()
    return np.r_[0, gaps.cumsum()] - span / 2


def order_dolls(c, items):
    metallic_family = _metallic_family(c)
    busy = _busy_table(c)
    group = dolls(c, items, metallic_family=metallic_family, busy=busy)
    if len(group) != 5:
        return []

    if group[-1].fit and group[-1].h > 2.0 * group[-1].w:
        metallic_family = group
    bright = all(_yellow_paint(a.color) for a in group)
    if metallic_family and not group[2].fit:
        mid = group[2]
        if mid.h > 2.14 * mid.w:
            found = _reacquire(c, mid)
            if found is not None and np.linalg.norm(found - mid.xy) < 0.015:
                group[2] = replace(mid, xy=found)
    xs = doll_slots([a.w for a in group], compact=True)
    if xs is None:
        return []

    # Leave the next finger approach clear even where the two bases fit.
    def gap(i, p, j, q):
        w, other = group[i].w, group[j].w
        return np.linalg.norm(p - q) - max(0.056, w / 2 + 0.014) - other / 2

    obstacles = unique(
        [
            b
            for b in (items if busy else ())
            if b.quality > 1.06
            and 0.022 < b.w < 0.14
            and b.l < 0.20
            and all(np.linalg.norm(a.xy - b.xy) > 0.6 * max(a.l, b.l) for a in group)
        ],
        0.05,
        12,
    )

    def fixed_margin(i, point):
        return min(
            (
                np.linalg.norm(point - b.xy) - max(0.056, group[i].w / 2) - b.l / 2
                for b in obstacles
            ),
            default=1.0,
        )

    def margin(i, point):
        return min(
            fixed_margin(i, point),
            min(gap(i, point, j, b.xy) for j, b in enumerate(group) if i != j),
        )

    def route(i, target):
        source = group[i].xy
        side = arms(c, source, target)[0]
        base = c.robot[side][0][:2]
        reach = max(np.linalg.norm(p - base) for p in (source, target))
        # A light body hanging from a low pinch can swing out during a
        # full-width sweep even if both endpoints are reachable.
        sweep = group[i].w < 0.040 and np.linalg.norm(source - target) > 0.59
        # A tilted grasp can slide off the upper curve of a wide body.
        # Hand it over before either arm needs to lean into the pickup.
        limit = 0.585
        if i == 4:
            limit = 0.49 if group[i].w > 0.095 else 0.515
        relay = (sweep or reach > limit) and source[0] * target[0] < 0
        return side, reach, relay

    # Keep the row where the arms can deliver it upright. Penalize
    # tilted endpoints, especially for a high grip amplifying base error.
    grip = np.maximum(0.019, [0.55 * a.h for a in group])
    vertical = 0.020 + np.sqrt(0.507**2 - (0.1432 + grip) ** 2)

    def row_cost(row):
        conflicts = [margin(i, p) < 0.005 for i, p in enumerate(row)]
        fixed = sum(fixed_margin(i, p) < 0.005 for i, p in enumerate(row))
        # An occupied slot can be cleared, fixed clutter cannot. Prioritize
        # placing the heaviest doll before its immediate neighbor.
        routes = [route(i, p) for i, p in enumerate(row)]
        tilt = sum(
            max(0, reach - vertical[i]) * grip[i]
            for i, (_, reach, relay) in enumerate(routes)
            if not relay
        )
        return (
            fixed,
            # A tall doll near a parked arm can be knocked over while
            # another slot is being cleared. Give it a free landing first.
            bool(metallic_family) and conflicts[-1] and group[-1].xy[1] < -0.22,
            # Avoid a two-way swap that would occupy the only handoff
            # point while a wide body still needs to cross the table.
            routes[-1][2]
            and group[-1].w > 0.095
            and any(
                gap(i, row[i], 4, group[-1].xy) <= 0.004
                and gap(4, row[4], i, group[i].xy) <= 0.004
                for i in range(4)
            ),
            # A short body bound for a handoff needs room for both open
            # fingers even after the tall end of the row is occupied.
            bool(metallic_family)
            and routes[0][2]
            and np.linalg.norm(group[0].xy - row[-1]) < 0.115,
            # Keep a tall end slot out of the approach corridor of a
            # wider-reaching neighbor on the same side.
            bool(metallic_family)
            and group[-1].xy[0] > 0
            and group[-2].xy[0] > row[-1, 0]
            and abs(row[-1, 1] - group[-2].xy[1]) < 0.11,
            sum(relay for _, _, relay in routes),
            round(tilt, 5),
            sum(conflicts) + 3 * conflicts[-1],
            abs(row[0, 1] + 0.128) + 0.4 * abs(row[:, 0].mean()),
        )

    row = min(
        (
            np.column_stack((xs + shift, np.full(5, y)))
            for shift in (0, -0.012, 0.012)
            for y in (
                -0.13,
                -0.17,
                -0.105,
                -0.09,
                -0.205,
                -0.055,
                -0.035,
                -0.235,
                -0.245,
            )
            if max(abs(xs + shift)) <= 0.22 + 1e-9
        ),
        key=row_cost,
    )
    pending = set(range(5))
    jobs = []

    def emit(i, target, side):
        a = group[i]
        # motion._grasp uses 55% of h. Only squat bodies need a higher
        # grip for jaw clearance. Keep tall lacquered dolls at the waist.
        grip_height = a.h
        # On a very small doll the usual pinch can ride up the neck.
        # Close lower around the belly to keep the foot under the tool.
        if a.fit and a.w < 0.048:
            grip_height = (0.82 if a.w < 0.034 else 0.90) * a.h
        # A long silhouette can overstate the height of the neck. Bound
        # the pinch by the visible belly diameter on smaller bodies.
        if bright and i == 1:
            grip_height = min(grip_height, 1.23 * a.w)
        if metallic_family and i < 3 and not a.fit:
            # A normal mid-size waist needs the full pinch height to
            # resist slip. Lower it only for an elongated silhouette.
            if i < 2 or a.h > 2.14 * a.w:
                grip_height = min(grip_height, 1.85 * a.w)
        if (a.w > 0.080 or i == 4) and a.h < 1.8 * a.w and (not a.fit or bright):
            grip_height = min(0.166, max(a.h * 1.14, a.w * 1.54))
        # On an extended reach keep both fingertips level. For touching
        # bodies close across the line of centers to avoid the other doll.
        origin = c.robot[side][0][:2]
        reach = max((a.xy, target), key=lambda p: np.linalg.norm(p - origin)) - origin
        nearest = min(
            (b for b in group if b is not a),
            key=lambda b: np.linalg.norm(a.xy - b.xy) - b.w / 2,
        )
        delta = nearest.xy - a.xy
        jaw = 0.0
        if np.linalg.norm(delta) < max(
            0.5 * (nearest.w + a.w) + 0.024,
            0.12 if nearest.h > 0.095 and a.w < 0.05 else 0.0,
        ):
            jaw = np.arctan2(-delta[0], delta[1])
        elif a.fit and a.w < 0.048 and np.linalg.norm(a.xy - c.org[:2]) > 0.30:
            # Parallax uncertainty lies along the viewing ray. Closing along
            # that axis lets both fingertips center the body.
            dx, dy = a.xy - c.org[:2]
            jaw = np.arctan2(dy, dx)
        elif np.linalg.norm(reach) > 0.46:
            jaw = np.arctan2(-reach[0], reach[1])
        # A tilted pick straightens at a nearby slot. The base swings
        # toward the shoulder by grip * sin(tilt). Bound compensation
        # because a compliant grasp transmits only some of the rotation.
        radius = np.linalg.norm(a.xy - origin)
        if (
            a.w < 0.045
            and radius > vertical[i]
            and np.linalg.norm(target - origin) < vertical[i]
        ):
            offset = grip[i] * (radius - vertical[i]) / 0.2417
            target = target + [0, min(0.0025, offset * (a.xy[1] - origin[1]) / radius)]
        if np.linalg.norm(target - a.xy) > 0.002:
            # Additional height tilts an extended wrist. Reserve it for
            # bodies near the swept path, allowing for joint-space bowing.
            travel = target - a.xy

            def under_path(b):
                t = np.clip((b.xy - a.xy) @ travel / (travel @ travel), 0.0, 1.0)
                return np.linalg.norm(b.xy - (a.xy + t * travel)) < 0.085 + 0.5 * (
                    b.w + a.w
                )

            overhead = max(
                (b.h for b in group if b is not a and (a.fit or under_path(b))),
                default=0.0,
            )
            jobs.append(
                Job(
                    replace(a, h=grip_height, jaw=jaw),
                    target.copy(),
                    # _route adds 3 mm. Seat only the largest metallic base at +1 mm.
                    z=-0.002 if metallic_family and i == 4 else -0.001,
                    mode="doll",
                    clearance=max(
                        0.19,
                        0.55 * grip_height + max(0.129, overhead + 0.016),
                    ),
                    side=side,
                )
            )
        group[i] = replace(a, xy=target.copy())

    def stage(i):
        # Both arms must reach the same upright regrasp without extending
        # towards the torso or parking a doll on a future landing.
        def score(point):
            room = min(
                margin(i, point),
                min(gap(i, point, j, p) for j, p in enumerate(row) if i != j),
            )
            reach = max(
                np.linalg.norm(point - base[0][:2]) for base in c.robot.values()
            )
            return (
                reach <= vertical[i] - 0.005,
                min(room, 0.045) - 1.25 * max(0, reach - 0.42) - 0.15 * abs(point[0]),
            )

        options = [
            np.array([x, y])
            for x in (0, -0.04, 0.04)
            for y in (-0.195, -0.23, -0.16, -0.135, -0.115, -0.095, -0.075)
        ]
        free = [
            p
            for p in options
            if margin(i, p) > 0.005 and np.linalg.norm(p - group[i].xy) > 0.06
        ]
        return max(free, key=score) if free else None

    while pending:
        free = [i for i in sorted(pending) if margin(i, row[i]) > 0.004]
        if not free and obstacles:
            # The best row can still intersect a texture proposal. Before
            # staging another blocker, distinguish actual occupied slots
            # from soft clutter costs already paid when choosing the row.
            free = [
                i
                for i in sorted(pending)
                if all(
                    i == j or gap(i, row[i], j, b.xy) > 0.004
                    for j, b in enumerate(group)
                )
            ]
        if not free:
            # Break a cycle by moving a blocker, never a previously staged
            # bystander. A cycle needs at most one such temporary move.
            blockers = [
                j
                for j in pending
                if any(
                    i != j and gap(i, row[i], j, group[j].xy) <= 0.004 for i in pending
                )
            ]
            if not blockers or len(jobs) >= 8:
                break
            i = min(blockers)
            point = stage(i)
            if point is None:
                break
            emit(i, point, arms(c, group[i].xy, point)[0])
            continue
        # Finish nearby picks with the active arm to avoid extra resets.
        active = jobs[-1].side if jobs else None

        def priority(j, active=active):
            side, _, _ = route(j, row[j])
            same = side == active
            stretched = np.linalg.norm(group[j].xy - c.robot[side][0][:2]) > vertical[j]
            return (j == 4, stretched, same, abs(row[j, 0]) > 0.09, j)

        i = max(free, key=priority)
        source, target = group[i].xy, row[i]
        side, _, relay = route(i, target)
        if relay:
            point = stage(i)
            if point is not None:
                emit(i, point, arms(c, source, point)[0])
                side = arms(c, point, target)[0]
        emit(i, target, side)
        pending.remove(i)
    if jobs:
        print(
            "DOLL ROUTE",
            [
                np.rint(np.r_[j.obj.xy, j.obj.h, j.dst] * 1000).astype(int).tolist()
                for j in jobs
            ],
        )
        jobs[0] = DollStart(**(vars(jobs[0]) | {"mode": "digit"}))
    return jobs
