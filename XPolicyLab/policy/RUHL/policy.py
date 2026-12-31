"""One cooperative action program per environment. Expensive sensing is event driven."""

import re
from collections import deque

import numpy as np

from . import memory_skills, router, skills, tower
from .assembly import fasteners, inspect_pegs, install, toy_jobs
from .board import play_board
from .coin import deposit
from .digits import scan_digits
from .eyes import Camera, sides
from .generalization import order_dolls
from .long_horizon import collect, put_bottles_into_dustbin
from .memory_skills import cover, refresh_sources
from .motion import align, clear_view, contact, interpolate, reset, transfer
from .pens import fill
from .planar import fold, push
from .pouring import pour
from .precision_skills import insert, play
from .skills import finish_tower, plan
from .stacking import repair
from .tower import deck_height, deck_pose
from .vision import proposals


class Agent:
    def __init__(self):
        self.program = None
        self.current = "init"
        self.last = None
        self.holding = False
        self.done = False
        self.motion = iter(())
        self.jobs = deque()
        self.frames = 0
        self.misses = 0
        self.mem = {}

    def summary(self):
        return f"{self.current} ({len(self.jobs)} pending, {self.misses} misses)"

    def joints(self, side):
        return self.hold[side + "_arm_joint_state"]

    def aperture(self, side):
        return float(self.obs["state"][side + "_ee_joint_state"][0])

    @property
    def camera(self):
        if self._camera is None:
            self._camera = Camera(self.obs)
        return self._camera

    def switch(self, side):
        if self.last and self.last != side:
            yield reset(self, [self.last])
        self.last = side

    def run(self):
        text = str(self.obs["instruction"]).lower()
        clear = re.search(
            r"stack.*(block|bowl)|largest.*number|into (the|a) box|wooden boards|cover.*blocks|t-shaped.*swap|mallet|tubes|nesting dolls|dustbin|coin|push.*t-shaped|pen holder|screw|fold.*clothes|stacking toy",
            text,
        )
        if clear or router.clear_needed(text):
            yield clear_view(self)
            yield None
        c = self.camera
        program = router.dispatch(self, text, c)
        if program is not None:
            yield from program
        elif "tic-tac-toe" in text or "tic tac toe" in text:
            yield from play_board(self)
        elif "coin" in text:
            yield from deposit(self)
        elif "push" in text and "t-shaped" in text:
            yield from push(self)
        elif "pen holder" in text:
            yield from fill(self)
        elif "fold" in text and "clothes" in text:
            yield from fold(self)
        elif "screw" in text or "stacking toy" in text:
            pieces = fasteners(c) if "screw" in text else toy_jobs(c)
            if pieces and pieces[0].mode == "peg":
                yield from inspect_pegs(self, pieces)
            for j in pieces:
                yield from install(self, j)
        elif "cover" in text and "blocks" in text:
            self.jobs.extend(cover(c, self.mem))
        elif "swap" in text and "t-shaped" in text:
            yield from memory_skills.swap_program(self, c)
        elif "xylophone" in text:
            yield from play(self)
        elif "tubes" in text and "rack" in text:
            yield from insert(self)
        elif "nesting dolls" in text:
            self.jobs.extend(order_dolls(c, proposals(c)))
        elif "dustbin" in text and "bottle" in text:
            yield from put_bottles_into_dustbin(self, c)
        elif "into the box" in text or "into a box" in text:
            yield from skills.pack_program(self, c)
        else:
            self.jobs.extend(plan(c, proposals(c), text))
        if self.jobs and self.jobs[0].mode == "digit":
            yield from scan_digits(self, self.jobs)
        stack_jobs = (
            [j for j in self.jobs if j.mode in ("stack", "rim")]
            if "order" not in text
            else []
        )
        bin_count = sum(j.mode == "bin" for j in self.jobs)
        placed_jobs = []
        while self.jobs:
            job = self.jobs.popleft()
            if job.mode == "align":
                yield from align(self, job)
            elif job.mode == "pour":
                if not (yield from pour(self, job)):
                    self.jobs.clear()
            elif job.mode in ("press", "push"):
                yield from contact(self, job)
            else:
                move = tower.transfer if job.mode in ("roof", "cap") else transfer
                placed = yield from move(self, job)
                if (
                    placed
                    and self.jobs
                    and (
                        (job.mode == "cover" and self.jobs[0].mode == "uncover")
                        or (
                            job.mode == "swap_t"
                            and len(self.jobs) == 1
                            and self.frames < 245
                        )
                    )
                ):
                    yield clear_view(self)
                    yield None
                    self.last = None
                    refresh_sources(self.camera, self.jobs, self.mem)
                if placed and job.mode == "board":
                    yield clear_view(self)
                    yield None
                    self.last = None
                    z = job.z + job.obj.h
                    center, yaw = deck_pose(self.camera, job.dst, z, job.obj.l)
                    if self.jobs and self.jobs[0].mode == "pillar":
                        for next_job in list(self.jobs)[:3]:
                            dx = next_job.dst[0] - job.dst[0]
                            next_job.dst = center + dx * np.array(
                                [np.cos(yaw), np.sin(yaw)]
                            )
                            next_job.turn += yaw
                    else:
                        z = deck_height(self.camera, center, z)
                        if not self.jobs:
                            self.jobs.extend(
                                finish_tower(
                                    self.camera, proposals(self.camera), center, z
                                )
                            )
                        for piece in self.jobs:
                            piece.z, piece.dst = z, center.copy()
                            piece.turn += yaw
                            z += piece.obj.h
                if not placed and job.mode in ("cover", "uncover", "swap_t"):
                    self.jobs.clear()
                if not placed and job.mode == "relay" and self.jobs:
                    self.jobs.popleft()
                if placed and stack_jobs:
                    placed_jobs.append(job)
                if not placed and job.mode in ("pillar", "board", "roof"):
                    self.jobs.clear()
                if not placed and job.mode in ("stack", "rim") and self.jobs:
                    # A failed lift never contributes a phantom layer.
                    next_job = self.jobs[0]
                    next_job.z = job.z
                    next_job.target = job.target
        if bin_count and self.frames < 552:
            yield clear_view(self)
            yield None
            self.last = None
            remaining = collect(self.camera)
            if 0 < sum(j.mode == "bin" for j in remaining) < bin_count:
                for job in remaining:
                    if self.frames > (455 if job.mode == "relay" else 562):
                        break
                    if not (yield from transfer(self, job)):
                        break
        if stack_jobs and placed_jobs:
            deadline = 640 if stack_jobs[0].mode == "rim" else 420
            if self.frames < deadline:
                yield clear_view(self)
                yield None
                self.last = None
                if self.frames < deadline:
                    extra = repair(self.camera, stack_jobs, placed_jobs)
                    if extra:
                        yield from transfer(self, extra)
        if not self.holding:
            yield reset(self)

    def act(self, o):
        self.obs = o
        self._camera = None
        if self.program is None:
            self.home = {
                s + "_" + field: np.nan_to_num(
                    np.asarray(o["state"][s + "_" + field], float).reshape(n),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                for s in sides
                for field, n in (("arm_joint_state", 6), ("ee_joint_state", 1))
            }
            self.hold = self.home.copy()
            self.program = self.run()
        out = []
        waiting = False
        for _ in range(8):
            while not waiting and not self.done:
                label = next(self.motion, None)
                if label:
                    self.current = label
                    break
                try:
                    step = next(self.program)
                except StopIteration:
                    self.done = True
                    self.current = "holding" if self.holding else "complete"
                    break
                if step is None:
                    # Finish the chunk at the last command. Resume only with new RGB.
                    waiting = True
                else:
                    self.misses += int(step.label == "miss")
                    self.motion = interpolate(self.hold, step)
            out.append({k: v.astype(np.float32) for k, v in self.hold.items()})
        self.frames += len(out)
        return out
