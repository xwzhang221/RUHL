"""Two-arm transfer of upright bread from a rack to a two-slot toaster."""

from dataclasses import replace
from itertools import combinations
from math import pi

import cv2
import numpy as np

from .arm import R_downward, unwrap
from .articulation import _exclude_plain_table, _pose_path, _toaster, toast_scene
from .motion import Step, clear_view, move, reset
from .regions import components, channels
from .skills import direction


def _warm(rgb):
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    return (r > g + 16) & (g > 140) & (r > b - 10)


def _rack(c):
    # Rectify to a 2 mm grid and correlate the visible edges at their physical size.
    height = 0.129
    center = np.array([-0.19, -0.045])
    corners = np.float32([[0, 0], [300, 0], [300, 260], [0, 260]])
    xy = center + (corners - [150, 130]) * [0.002, -0.002]
    proj = c.project(np.c_[xy, np.full(4, c.z + height)])
    H = cv2.getPerspectiveTransform(proj.astype("f"), corners)
    rgb = cv2.warpPerspective(c.rgb, H, (300, 260))
    # The yellow crust reflects red and green even under colored lights.
    # Use local contrast to suppress table texture and large bright props.
    r, g, _ = cv2.split(rgb.astype("f"))
    lum = (r + g) * 0.5
    image = np.tanh((lum - cv2.GaussianBlur(lum, (0, 0), 3)) / 11)
    image *= np.clip((lum - 127) / 55, 0, 1)
    y, x = np.mgrid[46:-47:-1, -46:47] * 2
    best = None
    for yaw in np.arange(-0.48, 0.49, 0.02):
        u = np.abs(x * np.cos(yaw) + y * np.sin(yaw))
        t = np.abs(y * np.cos(yaw) - x * np.sin(yaw))
        d = np.minimum(abs(u - 13), abs(u - 39))
        inside = (d < 5) & (t < 52)
        outside = (d > 8) & (u < 50) & (t < 52)
        kernel = (inside / inside.sum() - outside / outside.sum()).astype("f")
        res = cv2.matchTemplate(image, kernel, cv2.TM_CCORR)
        _, score, _, (i, j) = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            best = score, center + np.array([i - 104, 84 - j]) * 0.002, yaw
    return best


def _slot_masks(rgb):
    value = rgb.max(axis=2)
    for threshold in (202, 174, 137, 110):
        yield value < threshold

    # A colored light can saturate one channel even inside a slot. A dark
    # table can also surround the entire toaster, hiding nested contours.
    mean = rgb.mean(axis=2)
    for threshold in range(228, 115, -8):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(mean < threshold)
        )
        keep = (stats[:, cv2.CC_STAT_AREA] >= 90) & (stats[:, cv2.CC_STAT_AREA] < 3000)
        keep[0] = False
        yield keep[labels]


def _parallel(c):
    # Narrow slits on a light body can remain distinct even in colored light.
    for mask in _slot_masks(c.rgb):
        candidates = [
            replace(b, jaw=unwrap(b.jaw, 0, pi))
            for b in components(c, mask, 0.14, 90, 2)
            if b.xy[0] > 0.025 and 0.009 < b.w < 0.048 and 0.093 < b.l < 0.164
        ]
        for a, b in combinations(candidates, 2):
            yaw = (a.jaw + b.jaw) * 0.5
            delta = b.xy - a.xy
            if (
                abs(yaw) < 0.55
                and abs(a.jaw - b.jaw) < 0.10
                and 0.028 < np.linalg.norm(delta) < 0.068
                and abs(delta @ direction(yaw + pi / 2)) < 0.012
            ):
                return [replace(i, jaw=yaw) for i in (a, b)]


def _tips(c):
    # Grid of 2 mm pixels at the height of the top crust. Fit the four
    # back tips, where the vertical ends and rack dividers cannot occlude them.
    center = np.array([-0.18, -0.04])
    corners = np.float32([[0, 0], [340, 0], [340, 320], [0, 320]])
    xy = center + (corners - [170, 160]) * [0.002, -0.002]
    proj = c.project(np.c_[xy, np.full(4, c.z + 0.129)])
    rgb = cv2.warpPerspective(
        c.rgb, cv2.getPerspectiveTransform(proj.astype("f"), corners), (340, 320)
    )
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    image = ((r > 184) & (g > 149) & (r > b + 12) & (r > g)).astype("f")
    y, x = np.mgrid[42:-43:-1, -42:43] * 2
    best = None
    for yaw in np.arange(-0.5, 0.51, 0.02):
        u = np.abs(x * np.cos(yaw) + y * np.sin(yaw))
        t = y * np.cos(yaw) - x * np.sin(yaw)
        d = np.minimum(abs(u - 13), abs(u - 39))
        inside = (d < 5.4) & (t < 52) & (t > 6)
        rear = (t > 54) & (t < 69) & (u < 46)
        sides = (d > 8) & (u < 50) & (t < 52) & (t > 6)
        kernel = (
            inside / inside.sum()
            - 0.62 * rear / rear.sum()
            - 0.38 * sides / sides.sum()
        ).astype("f")
        res = cv2.matchTemplate(image, kernel, cv2.TM_CCORR)
        _, score, _, (i, j) = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            best = score, center + np.array([i - 128, 118 - j]) * 0.002, yaw
    return best


def _wide_slots(c, pair):
    # The shaded wall inside a wide slot shifts its dark component inwards.
    # Fit both openings to the changes in brightness at the rim instead.
    center = np.mean([s.xy for s in pair], axis=0)
    corners = np.float32([[0, 0], [160, 0], [160, 210], [0, 210]])
    xy = center + (corners - [80, 105]) * [0.001, -0.001]
    uv = c.project(np.c_[xy, np.full(4, c.z + 0.155)])
    H = cv2.getPerspectiveTransform(uv.astype("f"), corners)
    image = cv2.warpPerspective(c.rgb.astype("f").mean(2), H, (160, 210))
    y, x = np.mgrid[90:-91:-1, -70:71]
    best = None
    for yaw in pair[0].jaw + np.arange(-0.16, 0.161, 0.01):
        u = abs(abs(x * np.cos(yaw) + y * np.sin(yaw)) - 24)
        v = abs(y * np.cos(yaw) - x * np.sin(yaw))
        inside = (u < 15) & (v < 74)
        rim = (u < 23) & (v < 82) & ((u > 17) | (v > 76))
        kernel = (rim / rim.sum() - inside / inside.sum()).astype("f")
        res = cv2.matchTemplate(image, kernel, cv2.TM_CCORR)
        _, score, _, (i, j) = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            best = score, center + np.array([i - 10, 15 - j]) * 0.001, yaw
    score, center, yaw = best
    if score < 22:
        return pair
    return [
        replace(
            pair[0],
            xy=c.xy(c.project([*(center + x * direction(yaw)), c.z + 0.155]), 0.14),
            jaw=yaw,
        )
        for x in (-0.024, 0.024)
    ]


def _scene(c):
    score, center, yaw = _rack(c)
    print("rack contrast", score, center, yaw, flush=True)
    scene = toast_scene(c)
    if scene:
        slices, pair, tab = scene
        if slices[-1].xy[0] < -0.01 and (
            score < 0.45
            or np.linalg.norm(np.mean([s.xy for s in slices], 0) - center) < 0.012
        ):
            return scene
    else:
        _, s, v, visible = channels(c)
        toaster = _toaster(c, s, v, _exclude_plain_table(c, visible))
        if toaster:
            pair, tab = toaster
        else:
            pair = _parallel(c)
            if not pair:
                return
            if np.linalg.norm(pair[0].xy - pair[1].xy) > 0.042:
                pair = _wide_slots(c, pair)
            tab = pair[0]
    if score < 0.40:
        value, center, yaw = _tips(c)
        if value < 0.34:
            return
    bread = [
        replace(pair[0], xy=center + i * direction(yaw), jaw=yaw)
        for i in (-0.039, -0.013, 0.013, 0.039)
    ]
    return bread, pair, tab


def _crust_edges(v, source):
    """Locate the two long edges when colored light hides the golden hue."""
    corners = np.float32([[0, 0], [120, 0], [120, 320], [0, 320]])
    axes = np.array([direction(source.jaw), direction(source.jaw - pi / 2)])
    xy = source.xy + (corners - [60, 160]) @ axes * 0.0005
    uv = v.project(np.c_[xy, np.full(4, v.z + 0.129)])
    H = cv2.getPerspectiveTransform(uv.astype("f"), corners)
    image = cv2.warpPerspective(v.rgb, H, (120, 320), borderMode=cv2.BORDER_REPLICATE)
    image = cv2.GaussianBlur(image.astype("f"), (9, 9), 1.6)
    # Saturate the response so one strong shadow cannot outweigh two edges.
    du = np.max(abs(image[:, 6:] - image[:, :-6]), axis=2)
    edge = np.minimum(du / 48, 1)
    y, x = np.mgrid[-105:106, -30:31]
    best = None
    for angle in np.arange(-0.12, 0.121, 0.01):
        d = abs(abs(x * np.cos(angle) - y * np.sin(angle)) - 10)
        band = (d < 2) & (abs(y) < 96)
        background = (d > 4) & (d < 9) & (abs(y) < 96)
        kernel = (band / band.sum() - background / background.sum()).astype("f")
        score = cv2.matchTemplate(edge, kernel, cv2.TM_CCORR)
        j, i = np.ogrid[: score.shape[0], : score.shape[1]]
        score -= 0.00018 * (i - 27) ** 2 + 0.000035 * (j - 55) ** 2
        _, value, _, (i, j) = cv2.minMaxLoc(score)
        if best is None or value > best[0]:
            center = source.xy + np.array([i - 27, j - 55]) @ axes * 0.0005
            best = value, replace(source, xy=center, jaw=source.jaw + angle)
    print("edge fit", best[0], flush=True)
    if best[0] > 0.12:
        return best[1]


def _crust(v, source):
    """Match a narrow golden strip and both of its edges in the top plane."""
    h, s, b = cv2.split(cv2.cvtColor(v.rgb, cv2.COLOR_RGB2HSV))
    mask = ((h >= 10) & (h <= 34) & (s > 52) & (b > 176)).astype("f")
    if np.mean(v.rgb[:, :, 2]) > np.mean(v.rgb[:, :, 0]):
        mask = _warm(v.rgb).astype("f")
    # Half-mm pixels. Negative bands penalize the table and broad side faces.
    strip = np.zeros((224, 42), "f")
    strip[7:-7, 11:-11] = 1
    strip[7:-7, :10] = strip[7:-7, -10:] = -0.52
    strip[:7, 11:-11] = strip[-7:, 11:-11] = -1
    best = None
    corners = np.float32([[0, 0], [160, 0], [160, 320], [0, 320]])
    for yaw in source.jaw + np.arange(-0.20, 0.201, 0.01):
        axes = np.array([direction(yaw), direction(yaw - np.pi / 2)])
        xy = source.xy + (corners - [80, 160]) @ axes * 0.0005
        uv = v.project(np.c_[xy, np.full(4, v.z + 0.129)])
        H = cv2.getPerspectiveTransform(uv.astype("f"), corners)
        image = cv2.warpPerspective(mask, H, (160, 320))
        score = cv2.matchTemplate(image, strip, cv2.TM_CCORR) / 4200
        y, x = np.ogrid[: score.shape[0], : score.shape[1]]
        score -= 0.00009 * (x - 59) ** 2 + 0.00005 * (y - 48) ** 2
        _, value, _, (i, j) = cv2.minMaxLoc(score)
        if best is None or value > best[0]:
            center = source.xy + np.array([i - 59, j - 48]) @ axes * 0.0005
            best = value, replace(source, xy=center, jaw=yaw)
    if best[0] > 0.28:
        return best[1]
    return _crust_edges(v, source)


def _relay_path(agent, source, slot):
    # A single wrist cannot reach both ends of the table with the same
    # tilt. Exchange the upright slice crosswise, pinching opposite ends.
    # Keep the lower crust clear of the near corner during the exchange.
    near = slot.xy[1] < -0.080 and slot.xy[0] < 0.235
    for side, sign, face in (("left", -1, source), ("right", 1, slot)):
        axis = direction(face.jaw + pi / 2)
        p = face.xy - 0.028 * axis
        exchange = np.array([sign * 0.028, -0.285 if near else -0.208])
        outside = exchange + [sign * 0.066, 0]
        for tilt in (0.69, 0.78, 0.88, 0.98):
            upright = R_downward(face.jaw + pi, tilt, face.jaw + pi / 2)
            handoff = R_downward(-sign * pi / 2, tilt, 0 if side == "left" else pi)
            # Split each quarter turn so IK keeps the same roll branch.
            halfway = face.jaw / 2 + (pi / 4 if side == "left" else 3 * pi / 4)
            turn = R_downward(halfway + pi / 2, tilt, halfway)
            midpoint = (p + outside) / 2
            if side == "left":
                points = [
                    ("over bread", p, 0.187, upright, 0.34, 1),
                    ("straddle slice", p, 0.099, upright, 0.34, 9),
                    ("grip slice", p, 0.099, upright, 0.0, 7),
                    ("lift slice", p, 0.221, upright, 0.0, 10),
                    ("turn slice", midpoint, 0.226, turn, 0.0, 8),
                    ("present slice", outside, 0.203, handoff, 0.0, 9),
                    ("hold upright", exchange, 0.173, handoff, 0.0, 7),
                    ("release handoff", exchange, 0.173, handoff, 0.45, 6),
                    ("clear handoff", outside, 0.215, handoff, 0.45, 8),
                ]
            else:
                points = [
                    ("receive slice", outside, 0.215, handoff, 0.47, 1),
                    ("straddle handoff", exchange, 0.173, handoff, 0.47, 8),
                    ("take slice", exchange, 0.173, handoff, 0.0, 7),
                    ("raise slice", outside, 0.292 if near else 0.246, handoff, 0.0, 9),
                    ("turn to slot", midpoint, 0.30 if near else 0.264, turn, 0.0, 8),
                    ("align slice", p, 0.282, upright, 0.0, 10),
                    ("enter slot", p, 0.213, upright, 0.0, 7),
                    ("insert slice", p, 0.174, upright, 0.0, 9),
                    ("free slice", p, 0.174, upright, 0.38, 6),
                    ("clear slot", p, 0.239, upright, 0.38, 8),
                ]
            path = _pose_path(agent, side, points)
            if path:
                break
        if not path:
            return
        if side == "left":
            give = path
    return give, path


def _transfer(agent, source, slot):
    paths = _relay_path(agent, source, slot)
    if not paths:
        return False
    give, take = paths
    yield Step("survey bread", {**give[0].goals, **take[0].goals}, stay=3)
    yield None
    refined = _crust(agent.camera.wrists["left"], source)
    if refined is None:
        return False
    print("refined", refined.xy, refined.jaw, flush=True)
    paths = _relay_path(agent, refined, slot)
    if not paths:
        return False
    give, take = paths
    yield from give[:2]
    yield None
    yield from give[2:4]
    yield None
    if agent.aperture("left") < 0.009:
        yield move("miss", "left", agent.joints("left"), 0.4)
        return False
    yield from give[4:-2]
    yield from take[1:3]
    yield None
    print(
        "handoff",
        agent.frames,
        agent.aperture("left"),
        agent.aperture("right"),
        flush=True,
    )
    yield from give[-2:]
    yield from take[3:6]
    yield None
    print("at slot", agent.aperture("right"), flush=True)
    if agent.aperture("right") < 0.009:
        return False
    yield from take[6:]
    yield None
    return True


def _slots(c, slots):
    return [
        replace(s, xy=c.xy(c.project([*s.xy, c.z + 0.14]), 0.155))
        for s in sorted(slots, key=lambda s: -s.xy[0])
    ]


def make_toast(agent, c):
    scene = _scene(c)
    if scene is None:
        print("no toast scene", flush=True)
        return
    bread, slots, tab = scene
    slots = _slots(c, slots)
    tab = replace(
        tab,
        xy=np.mean([s.xy for s in slots], axis=0) - 0.129 * direction(tab.jaw + pi / 2),
    )
    print(
        "toast",
        [np.round([*s.xy, s.jaw], 4) for s in (*bread, *slots, tab)],
        flush=True,
    )
    filled = 0
    for i in (3, 0, 2, 1, 3, 0):
        print("attempt", i, flush=True)
        if (yield from _transfer(agent, bread[i], slots[filled])):
            filled += 1
        yield clear_view(agent)
        yield None
        if filled == 2 or agent.frames > 1060:
            break
    if filled == 2:
        for dx, inset in (
            (0.047, 0.002),
            (0.053, 0.003),
            (-0.047, 0.002),
            (0.052, 0.001),
        ):
            if agent.frames > 1270:
                break
            yield from _press(agent, tab, dx, inset)


def _press(agent, tab, dx=0.047, inset=0.002):
    """Slide one open finger over the tab below the rim, press, then back out."""
    along = direction(tab.jaw + pi / 2)
    # At full aperture the inner finger pad is about 47 mm from tool center.
    # Centering closed jaws on the tab can pinch it and lift it on withdrawal.
    xy = tab.xy + dx * direction(tab.jaw) + inset * along
    outside = xy - 0.041 * along
    for roll in (0.0, 0.05, -0.05, 0.12, -0.12):
        r = R_downward(tab.jaw + roll, 0.36, tab.jaw + pi / 2)
        plan = _pose_path(
            agent,
            "right",
            [
                ("outside rim", outside, 0.164, r, 1.0, 1),
                ("below rim", outside, 0.110, r, 1.0, 6),
                ("above lever", xy, 0.105, r, 1.0, 6),
                ("touch lever", xy, 0.102, r, 1.0, 6),
                ("press lever", xy, 0.010, r, 1.0, 13),
                ("free lever", xy, 0.022, r, 1.0, 6),
                ("back out", outside, 0.022, r, 1.0, 7),
                ("clear lever", outside, 0.16, r, 1.0, 7),
            ],
        )
        if plan:
            plan[3].stay += 6
            plan[4].stay = 37
            if dx != 0.047:
                plan[4].minimum = 35
            yield from plan[:5]
            yield None
            yield from plan[5:]
            # Allow the spring-loaded lever to return before approaching again.
            yield clear_view(agent)
            yield None
            yield replace(reset(agent), stay=36)
            yield None
            return
