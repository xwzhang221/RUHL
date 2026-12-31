"""Turn-taking from the visible board, reserve row and opponent's home pose."""

import cv2
import numpy as np

from .motion import reset, transfer
from .regions import channels, components
from .skills import Job, direction
from .vision import fit_circle_3d, proposals, unique

LAST_START = 1100 - 90
MARK_THRESHOLD = 0.055

LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def choose_cell(state):
    for player in (1, 2):
        for line in LINES:
            values = [state[i] for i in line]
            if values.count(player) == 2 and 0 in values:
                return line[values.index(0)]
    return next((i for i in (4, 0, 2, 6, 8, 1, 3, 5, 7) if not state[i]), None)


def board_scene(c):
    _, _, v, valid = channels(c)
    boards = [
        a
        for a in components(c, (v < 80) & valid, 0.007, 2200, 9)
        if 0.135 < a.w < a.l + 0.001 and 0.16 < a.l < 0.26 and abs(a.xy[0]) < 0.17
    ]
    if not boards:
        return
    b = max(boards, key=lambda a: a.w)
    axis = direction(b.jaw)
    if abs(axis[0]) < 0.71:
        axis = axis[::-1] * [1, -1]
    if axis[0] < 0:
        axis = -axis
    up = axis[::-1] * [-1, 1]
    # Fit the two yellow dividers per axis in the rectified board.
    grid = np.arange(-110, 111) * 0.001
    xy = b.xy + grid[None, :, None] * axis + grid[:, None, None] * up
    uv = c.project(np.dstack((xy, np.full(xy.shape[:2], c.z + 0.008))))
    rgb = cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    gold = (
        (rgb[:, :, 0] > 98) & (rgb[:, :, 1] > 84) & (rgb[:, :, 0] > rgb[:, :, 2] + 34)
    )

    def divisions(profile):
        edges = []
        for sign in (-1, 1):
            band = (grid * sign > 0.018) & (grid * sign < 0.045) & (profile > 0.30)
            if not band.any():
                return np.arange(-1, 2) * (b.l + b.w) / 6
            edges.append(np.average(grid[band], weights=profile[band]))
        return np.mean(edges) + np.arange(-1, 2) * (edges[1] - edges[0])

    cells = np.array(
        [
            b.xy + x * axis + y * up
            for y in divisions(gold.mean(1))[::-1]
            for x in divisions(gold.mean(0))
        ]
    )
    rings = reserve(c, cells)
    if rings:
        return cells, rings


def reserve(c, cells):
    """Fit the inner or outer circular edges, including rings nudged out of line."""
    axis = cells[5] - cells[4]
    axis = axis / np.linalg.norm(axis)
    up = axis[::-1] * [-1, 1]
    rings = []
    for a in proposals(c):
        offset = a.xy - cells[4]
        if not (0.10 < -offset @ up < 0.25 and abs(offset @ axis) < 0.235):
            continue
        if not (0.018 < a.w and a.l < 0.068):
            continue
        center, diameter, error = fit_circle_3d(c, a.contour, 0.006)
        if not (0.021 < diameter < 0.064 and error < 0.14):
            continue
        a.xy, a.h, a.jaw = center, 0.013, 0.0
        a.quality += min(diameter, 0.046) * 5 - error
        rings.append(a)
    return unique(rings, 0.055, 5)


def cell_patches(c, cells):
    # Project each cell separately at piece height, including the far corners.
    grid = np.linspace(-0.35, 0.35, 21)
    dx, dy = np.meshgrid(grid, grid)
    offsets = np.stack([dx.ravel(), dy.ravel()], 1) @ (cells[[5, 7]] - cells[4])
    xy = cells[:, None, :] + offsets
    uv = c.project(np.dstack((xy, np.full(xy.shape[:2], c.z + 0.018))))
    return cv2.remap(c.rgb, uv.astype("f"), None, cv2.INTER_LINEAR).astype(np.int16)


def mark_fraction(rgb, empty):
    rg = rgb[:, :, :2].min(2)
    gain = rg - empty[:, :, :2].min(2)
    # Under a shadow the cross may only *lose blue*. Subtract the original
    # chroma too, so fixed gold dividers and exposure changes cancel.
    yellow = rg - rgb[:, :, 2]
    shift = gain - (rgb[:, :, 2] - empty[:, :, 2])
    gold = (yellow > 9) & (shift > 7) & ((gain > 10) | (shift > 12))
    # Downweight the outer band. A shifted cross still has strokes inside it,
    # while a glint on a divider can change a whole row at the patch edge.
    mask = (gold | (gain > 58)).reshape(len(rgb), 21, 21)
    return 0.2 * mask.mean((1, 2)) + 0.8 * mask[:, 4:-4, 4:-4].mean((1, 2))


def occupied(current, reference, empty=None):
    """Compare rectified patches or sample them from a camera and cell grid."""
    if empty is not None:
        current, reference = cell_patches(current, reference), empty
    return mark_fraction(current, reference) > MARK_THRESHOLD


def opponent(c, cells):
    # Stop above the changing X reserve. Compare the upper arm and palm,
    # excluding the tips which can retain a different aperture at rest.
    u, v = c.project([*cells[1], c.z + 0.008])
    _, center = c.project([*cells[4], c.z + 0.008])
    bottom = max(1, round(v - 2.6 * (center - v)))
    u = round(u)
    region = c.rgb[:bottom, max(0, u - 170) : u + 170]
    return cv2.resize(region, (100, 46)).astype(float)


def palm_home(frame, home):
    palm = frame[len(frame) // 2 :]
    ref = home[len(home) // 2 :]
    changed = abs(palm - ref) > 37
    if changed.mean() < 0.045:
        return True
    # The white palm can return in shadow (R13 ep7). Compare its pattern
    # independently of brightness, and reject an arm extending to either side.
    margin = frame.shape[1] // 3
    if changed[:, :margin].mean() > 0.05 or changed[:, -margin:].mean() > 0.05:
        return False
    center = np.s_[:, margin:-margin]
    a, b = palm[center], ref[center]
    a, b = a - a.mean((0, 1)), b - b.mean((0, 1))
    return np.sum(a * b) > 0.76 * np.linalg.norm(a) * np.linalg.norm(b)


def wait_for_opponent(agent, cells, home, empty, state):
    previous = candidate = None
    settled = quiet = 0
    departed = False
    for elapsed in range(0, LAST_START - agent.frames, 8):
        frame = opponent(agent.camera, cells)
        # The palm can already be home at the first observation. Never
        # require an observed departure, or override motion on a timeout.
        still = previous is not None and np.mean(abs(frame - previous) > 24) < 0.005
        previous = frame
        if not palm_home(frame, home):
            departed = True
            settled = quiet = 0
            candidate = None
            yield None
            continue
        # Our own releases are known. Only changes outside those cells can
        # be Xs, even when O and X have indistinguishable reflections.
        patches = cell_patches(agent.camera, cells)
        new = tuple(np.flatnonzero(occupied(patches, empty) & (state == 0)))
        quiet = quiet + 1 if still and candidate is not None else 0
        settled = settled + 1 if still and new == candidate else 0
        candidate = new
        if settled >= 3 and len(new) == 1:
            return int(new[0])
        # Give multiple simultaneous changes two more observations to resolve.
        ready = departed or elapsed >= 72
        if quiet >= 3 and ready and (len(new) < 2 or elapsed >= 88):
            # A marginal reflection can flicker across the cutoff. The
            # timeout relaxes only mark confidence, never arm stillness.
            evidence = mark_fraction(patches, empty)
            possible = np.flatnonzero((state == 0) & (evidence > 0.04))
            if len(possible):
                return int(possible[evidence[possible].argmax()])
            return -1
        yield None


def place_ring(agent, job, final):
    # Keep the shared ring grasp, feedback barrier and smooth interpolation.
    # Smoothstep peaks at 1.5x the requested speed (joint limit 0.20 rad/step).
    program = transfer(agent, job)
    while True:
        try:
            step = next(program)
        except StopIteration as done:
            return done.value
        if step is not None:
            if step.label == "hover":
                step.speed, step.stay = 0.132, 0
            elif step.label == "touch":
                step.stay = 1
            elif step.label == "pinch":
                step.stay = 4
            elif step.label == "lift":
                step.speed, step.stay = 0.075, 0
            elif step.label == "carry":
                step.speed, step.stay = 0.11, 0
            elif step.label == "approach landing":
                step.speed = 0.065
            elif step.label == "release":
                step.goals = {side: (q, 1.0) for side, (q, _) in step.goals.items()}
                step.stay = 3
                if final and agent.frames >= 920:
                    # Only opening the grippers is required on the last turn.
                    yield step
                    agent.holding = True
                    return True
            elif step.label == "withdraw":
                step.speed, step.minimum = 0.09, 4
        yield step


def play_board(agent):
    scene = board_scene(agent.camera)
    if scene is None:
        return
    cells, rings = scene
    rings = list(rings)
    home = opponent(agent.camera, cells)
    empty = cell_patches(agent.camera, cells)
    state = np.zeros(9, int)
    agent.mem["board"] = state
    for turn in range(5):
        if agent.frames >= LAST_START:
            return
        available = state.copy()
        if turn:
            # If multiple cells changed during the wait, keep every visible
            # mark out of the next choice without committing glare to memory.
            visible = (
                mark_fraction(cell_patches(agent.camera, cells), empty) > MARK_THRESHOLD
            )
            available[(state == 0) & visible] = 2
            # A previous approach can nudge a neighbor. Prefer a fresh
            # circle fit and retain the original estimate through glare.
            fresh = reserve(agent.camera, cells)
            if len(fresh) == 5 - turn:
                rings = fresh
            else:
                for a in rings:
                    for r in fresh:
                        if np.linalg.norm(r.xy - a.xy) < 0.041:
                            a.xy = r.xy
                            break
        cell = choose_cell(available)
        if cell is None or not rings:
            return
        # Use the outer ring on the destination side first. Save the
        # inner rings for late turns when a cross-table pick may be forced.
        target = cells[4, 0] + 2.5 * (cells[cell, 0] - cells[4, 0])
        a = rings.pop(np.argmin([abs(r.xy[0] - target) for r in rings]))
        final = turn == 4
        job = Job(a, cells[cell], 0.008, "ring", clearance=0.105)
        result = yield from place_ring(agent, job, final)
        if result:
            state[cell] = 1
        if final:
            return
        home_step = reset(agent)
        home_step.speed, home_step.stay = 0.128, 0
        yield home_step
        agent.last = None
        yield None
        if not result:
            return
        reply = yield from wait_for_opponent(agent, cells, home, empty, state)
        if reply is None:
            return
        if reply >= 0:
            state[reply] = 2
