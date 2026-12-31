"""Interpret only the given instruction and visible candidate regions."""

import re
from math import atan2, pi

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PALETTE = {
    "red": (230, 40, 36),
    "orange": (245, 133, 15),
    "yellow": (235, 213, 30),
    "green": (39, 178, 60),
    "blue": (45, 77, 206),
    "purple": (131, 50, 165),
    "pink": (224, 127, 171),
    "black": (30, 30, 30),
    "white": (235, 235, 235),
    "gray": (130, 130, 130),
    "brown": (119, 66, 30),
    "turquoise": (30, 210, 184),
    "violet": (140, 44, 205),
    "cyan": (36, 187, 211),
}


def distance(a, col):
    rgb = a["color"] if isinstance(a, dict) else a.color
    pair = np.uint8([[rgb, PALETTE[col]]])
    lab = cv2.cvtColor(pair, cv2.COLOR_RGB2LAB)[0].astype(float)
    hsv = cv2.cvtColor(pair, cv2.COLOR_RGB2HSV)[0].astype(float)
    hue = abs(hsv[0, 0] - hsv[1, 0])
    chroma = min(hsv[:, 1]) / 255
    return (
        np.linalg.norm((lab[0] - lab[1]) * [0.55, 1, 1])
        + 1.6 * min(hue, 180 - hue) * chroma
        + 0.17 * abs(hsv[0, 1] - hsv[1, 1])
    ) / 150


def ordered(text, things):
    colors = re.findall(
        r"\b(" + "|".join(PALETTE) + r")\b", text.replace("grey", "gray")
    )
    if not colors or not things:
        return []
    if re.search("top to bottom|top down|on top of|above the|on the .*block", text):
        colors.reverse()
    _, i = linear_sum_assignment([[distance(a, col) for a in things] for col in colors])
    return [things[k] for k in i]


def tasks(text, c, things):
    if not things:
        return []
    robots = c.robot
    sides = list(robots)
    reach = lambda x, s: np.linalg.norm(x - robots[s][0][:2])
    middle = np.mean([r[0][:2] for r in robots.values()], 0) + [0.0, 0.33]

    def arm(p, q):
        return min(
            sides, key=lambda s: max(reach(p, s), reach(q, s)) + 0.15 * reach(p, s)
        )

    def transfer(a, q, z=0.0, kind="place", rim=False):
        p = a["xy"]
        q = np.array(q)
        s = arm(p, q)
        jaw = a["jaw"]
        if rim:
            delta = robots[s][0][:2] - p
            u = delta / max(1e-4, np.linalg.norm(delta))
            offset = u * a["w"] * 0.39
            p = p + offset
            q = q + offset
            jaw = atan2(u[1], u[0])
        return s, p, q, a["size"], z, jaw, rim, kind

    def gap():
        spots = [
            middle + [x, y] for x in (0.0, -0.075, 0.075) for y in (0.0, -0.07, 0.07)
        ]
        return max(
            spots,
            key=lambda x: (
                min(np.linalg.norm(a["xy"] - x) for a in things)
                - 0.67 * np.linalg.norm(middle - x)
            ),
        )

    def area(x):
        return x["l"] * x["w"]

    def quality(a):
        return a["solid"] - 0.38 * abs(np.log(a["w"] / 0.046)) - 0.22 * a["fit"]

    things = sorted(things, key=quality, reverse=True)
    n = next(
        (
            n
            for t, n in [("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6)]
            if re.search(r"\b" + t + r"\b", text)
        ),
        3,
    )
    if re.search(r"\bstack\w*|tower|nest\b", text) and not re.search(
        "unstack|doll", text
    ):
        bowl = "bowl" in text
        pitch = 0.12 if bowl else 0.04
        things = sorted(
            things,
            key=lambda a: (
                abs(np.log(a["w"] / pitch))
                + 0.3 * abs(np.log(a["l"] / a["w"]))
                + 2 * (1 - a["solid"])
                + a["fit"]
            ),
        )
        things = [
            a
            for a in things
            if 0.48 * pitch < a["w"] < 1.65 * pitch and a["l"] < 2.3 * pitch
        ][: max(n, len(ordered(text, things)))]
        if len(things) < 2:
            return []
        if not bowl:
            for a in things:
                a["jaw"] += pi / 2

        def score(a):
            return 0.35 * abs(a["xy"][0]) + max(
                min(max(reach(a["xy"], s), reach(b["xy"], s)) for s in sides)
                for b in things
            )

        seq = ordered(text, things)
        goal = seq[0] if seq else min(things, key=score)
        rest = seq[1:] + sorted(
            [x for x in things if x is not goal and all(x is not y for y in seq)],
            key=lambda a: -a["size"],
        )
        z = goal["size"]
        target = goal["xy"]
        jobs = []
        if not bowl and any(
            min(max(reach(a["xy"], s), reach(target, s)) for s in sides) > 0.53
            for a in rest
        ):
            target = gap()
            rest.insert(0, goal)
            z = 0.0
        for a in rest:
            jobs.append(transfer(a, target, z, "stack", bowl))
            z += a["size"] * (0.3 if bowl else 1.0)
        return jobs
    order = ordered(text, things)
    objs = order + [a for a in things if all(a is not b for b in order)]
    if "leftmost" in text:
        objs.sort(key=lambda a: a["xy"][0])
    if "rightmost" in text:
        objs.sort(key=lambda a: -a["xy"][0])
    if re.search("press|tap|hit|strike|play.*(note|xylophone)", text):
        keys = sorted(things, key=lambda a: a["xy"][0])
        nums = [int(x) - 1 for x in re.findall(r"[1-9]", text)]
        targets = order or [keys[i] for i in nums if i < len(keys)] or keys[:n]
        return [transfer(a, a["xy"], kind="press") for a in targets]
    if re.search(r"swap|exchange|switch .*position", text) and len(objs) > 1:
        a, b = objs[:2]
        blank = gap()
        return [
            transfer(a, blank),
            transfer(b, a["xy"]),
            transfer(dict(a, xy=blank), b["xy"]),
        ]
    if re.search("align|in a (straight )?row|doll|largest number", text):
        row = objs[:n]
        size_order = sorted(row, key=area, reverse="largest to smallest" in text)
        center = np.mean([a["xy"] for a in row], 0)
        if "align" in text:
            return [transfer(a, [a["xy"][0], center[1]], kind="push") for a in row]
        return [
            transfer(a, center + [(i - (len(row) - 1) / 2) * 0.095, 0])
            for i, a in enumerate(size_order)
        ]
    if re.search("push|sweep|slide|fold|close the", text):
        goal = max(things, key=area)
        if "fold" in text:
            p = goal["xy"]
            x = goal["w"] * 0.38
            y = goal["l"] * 0.34
            return [
                transfer(dict(goal, xy=p + v, size=0.015), p - 0.42 * np.array(v))
                for v in ([-x, 0], [x, 0], [0, y])
            ]
        target = goal["xy"] if len(things) > 1 else middle
        return [
            transfer(a, target, kind="push")
            for a in objs[:8]
            if a is not goal or len(objs) == 1
        ]
    if re.search("pour|empty .* into", text) and len(objs) > 1:
        a, b = objs[:2]
        if not order:
            b, a = sorted(things, key=area, reverse=True)[:2]
        return [transfer(a, b["xy"], max(b["size"], 0.1), "pour", a["w"] > 0.092)]
    if (
        len(objs) == 1
        or ("pick" in text or "lift" in text or "grab" in text)
        and not re.search(r"\b(put|place|into|inside|on|drop|to the|in the)\b", text)
    ):
        a = objs[0]
        return [transfer(a, a["xy"], kind="hold")]
    dests = sorted(things, key=area, reverse=True)
    k = (
        2
        if len(things) > 2 and re.search("sort|classif|separate|baskets|bins", text)
        else 1
    )
    if len(order) > 1 and k == 1:
        dests = [order[-1]]
    dests = dests[:k]
    jobs = []
    for a in objs:
        if any(a is d for d in dests):
            continue
        if a["w"] > 0.15 or a["solid"] < 0.60:
            continue
        goal = min(dests, key=lambda b: np.linalg.norm(a["color"] - b["color"]))
        p = goal["xy"]
        if np.linalg.norm(a["xy"] - p) < goal["w"] * 0.32:
            continue
        insert = bool(re.search("insert|plug|key|slot|fasten|screw", text))
        z = goal["size"] * (0.55 if insert else 1.12)
        jobs.append(transfer(a, p, z, "insert" if insert else "place", a["w"] > 0.099))
        if len(jobs) >= 7 or re.search("only|exactly one", text):
            break
    return jobs
