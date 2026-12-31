"""Three synchronized pinhole cameras in the local robot frame."""

from itertools import product

import cv2
import numpy as np

from .arm import WRIST_CAM_IN_EE, base, chain, pose

cv2.setNumThreads(1)
sides = ("left", "right")
CORNERS = np.array(list(product([-1, 1], repeat=3)))


class View:
    def __init__(self, data, shift, table):
        T = np.asarray(data["extrinsic_matrix"], float)
        self.K = np.asarray(data["intrinsic_matrix"], float)
        self.R = T[:3, :3] * [1, -1, -1]
        self.org = T[:3, 3] - shift
        self.rgb = np.asarray(data["color"])
        self.z = table
        self.P = self.K @ self.R.T
        self.inv = np.linalg.inv(self.P)

    def project(self, p):
        u = (np.asarray(p) - self.org) @ self.P.T
        return u[..., :2] / np.where(abs(u[..., 2:]) < 1e-9, 1e-9, u[..., 2:])

    def unproject_ray(self, uv):
        uv = np.asarray(uv, float)
        d = uv @ self.inv[:, :2].T + self.inv[:, 2]
        return self.org, d / np.linalg.norm(d, axis=-1, keepdims=True)

    def unproject_plane(self, uv, z_rel=0.0):
        origin, d = self.unproject_ray(uv)
        return origin + d * (
            (self.z + z_rel - origin[2])
            / np.where(abs(d[..., 2:]) < 1e-9, 1e-9, d[..., 2:])
        )

    def xy(self, uv, height=0.0):
        return self.unproject_plane(uv, height)[..., :2]

    def triangulate(self, uv, other, other_uv):
        o, a = self.unproject_ray(uv)
        p, b = other.unproject_ray(other_uv)
        lengths, _, rank, _ = np.linalg.lstsq(
            np.column_stack((a, -b)), p - o, rcond=None
        )
        if rank < 2 or min(lengths) <= 0:
            return None
        return (o + p + a * lengths[0] + b * lengths[1]) * 0.5

    def hull(self, mask, vertices):
        if np.min((vertices - self.org) @ self.R[:, 2]) < 0.001:
            return
        uv = self.project(vertices)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255)


class Camera(View):
    def __init__(self, o):
        self.state = o["state"]
        self.robot = {s: base(self.state, s) for s in sides}
        table = np.mean([b[0][2] for b in self.robot.values()])
        wrists = {s: o["vision"]["cam_" + s + "_wrist"] for s in sides}
        shifts = []
        for s, w in wrists.items():
            p, r = pose(self.state, s)
            shifts.append(
                np.asarray(w["extrinsic_matrix"])[:3, 3] - p - r @ WRIST_CAM_IN_EE
            )
        self.shift = np.mean(shifts, axis=0)
        super().__init__(o["vision"]["cam_head"], self.shift, table)
        self.wrists = {s: View(w, self.shift, table) for s, w in wrists.items()}

    def _fingers(self, s, state):
        p, r = pose(state, s)
        half = 0.044 * float(state[s + "_ee_joint_state"][0])
        for sign in (-1, 1):
            for x, length, width in ((0.106, 0.019, 0.009), (0.137, 0.015, 0.005)):
                center = [x, sign * (half + width), 0.0]
                yield p + (center + CORNERS * [length, width, 0.012]) @ r.T

    def robot_mask_head(self, state=None):
        """Project conservative link envelopes along the exact joint chain."""
        state = self.state if state is None else state
        mask = np.zeros(self.rgb.shape[:2], np.uint8)
        for s in sides:
            frames = chain(state[s + "_arm_joint_state"], self.robot[s])
            for (a, _), (b, _), radius in zip(
                frames, frames[1:], (0.05, 0.044, 0.039, 0.034, 0.032, 0.029)
            ):
                self.hull(mask, np.vstack((a + radius * CORNERS, b + radius * CORNERS)))
            p, r = pose(state, s)
            for center, half in (
                ([0.042, 0, 0], [0.049, 0.054, 0.034]),
                (WRIST_CAM_IN_EE, [0.018, 0.048, 0.016]),
            ):
                self.hull(mask, p + (center + CORNERS * half) @ r.T)
            for box in self._fingers(s, state):
                self.hull(mask, box)
        # Central mounting plate and upright behind the front edge.
        for center, half in (
            ([0, -0.565, self.z + 0.025], [0.122, 0.054, 0.027]),
            ([0, -0.62, self.z + 0.16], [0.031, 0.032, 0.16]),
        ):
            self.hull(mask, center + CORNERS * half)
        return cv2.dilate(mask, np.ones((5, 5), np.uint8))

    def wrist_finger_mask(self, side):
        v = self.wrists[side]
        m = np.zeros(v.rgb.shape[:2], np.uint8)
        for box in self._fingers(side, self.state):
            v.hull(m, box)
        return cv2.dilate(m, np.ones((5, 5), np.uint8))

    def wrist_metric_patch(
        self, side, center_xy, z_rel, half_m=0.065, ppm=1000, with_mask=False
    ):
        """Return +x right, +y up, with an optional visibility mask."""
        v = self.wrists[side]
        n = round(half_m * ppm)
        pixels = np.float32([[0, 0], [2 * n, 0], [2 * n, 2 * n], [0, 2 * n]])
        xy = center_xy + (pixels - n) * [1 / ppm, -1 / ppm]
        xyz = np.c_[xy, np.full(4, self.z + z_rel)]
        H = cv2.getPerspectiveTransform(v.project(xyz).astype("f"), pixels)
        shape = (2 * n + 1,) * 2
        rgb = cv2.warpPerspective(v.rgb, H, shape)
        valid = cv2.warpPerspective(
            255 - self.wrist_finger_mask(side), H, shape, flags=cv2.INTER_NEAREST
        )
        if np.dot(np.mean(xyz, axis=0) - v.org, v.R[:, 2]) <= 0:
            valid.fill(0)
        rgb[valid == 0] = 0
        return (rgb, valid) if with_mask else rgb
