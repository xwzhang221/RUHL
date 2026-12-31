"""Metric connected components from instruction-specific RGB masks."""

from math import pi

import cv2
import numpy as np

from .vision import Item


def channels(c):
    h, s, v = cv2.split(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2HSV))
    return h, s, v, c.robot_mask_head() == 0


def components(c, mask, z, area=45, close=3):
    binary = cv2.morphologyEx(
        np.uint8(mask), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)
    )
    for t in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        count = cv2.contourArea(t)
        if count < area:
            continue
        points = c.xy(t[:, 0], z)
        xy, (a, b), theta = cv2.minAreaRect(points.astype("f"))
        if abs(xy[0]) > 0.56 or not -0.35 < xy[1] < 0.35 or min(a, b) < 0.003:
            continue
        x, y, w, h = cv2.boundingRect(t)
        roi = np.zeros((h, w), np.uint8)
        cv2.drawContours(roi, [t - np.int32([x, y])], -1, 1, -1)
        color = np.median(c.rgb[y : y + h, x : x + w][roi > 0], axis=0)
        solid = count / max(1, cv2.contourArea(cv2.convexHull(t)))
        yield Item(
            np.array(xy),
            min(a, b),
            max(a, b),
            2 * z,
            np.deg2rad(theta) + (pi / 2 if a > b else 0),
            color,
            solid,
            t,
            solid,
        )
