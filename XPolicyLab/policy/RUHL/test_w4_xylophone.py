"""Check a pin from two wrist poses before changing impact depth.

If every motion finishes but one end of a row misses, compare the residual
along the row for well separated landmarks. A change with index suggests
checking spacing as well as translation. This needs a static row and a
usable camera baseline. Geometry alone cannot establish physical contact.
"""

import numpy as np
import pytest

from .precision_skills import _strike_centers


def _reference(row):
    direction = row[-1] - row[0]
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    spans = np.linspace(0.062, 0.045, 8)
    offsets = np.outer(spans, normal)
    return np.stack([row - offsets, row + offsets]), np.arange(8)


def test_wrist_parallax_on_compressed_row():
    """Live RGB replay in mm. Observations are ray intersections at Z=45 mm.

    Each pair views the same fastener from two different hovers. Estimate
    its depth without assuming that the nominal plane was right. The pin
    and strike center should have the same coordinate along the row.
    """
    row = np.array(
        [
            [-199.2, -15.6],
            [-159.3, -21.8],
            [-120.3, -27.8],
            [-81.2, -33.9],
            [-42.2, -39.9],
            [-2.4, -46.1],
            [36.7, -52.2],
            [76.5, -58.3],
        ]
    )
    # Green, light blue, blue and violet, with their wrist optical centers.
    origins = np.array(
        [
            [[-207.1, -54.8, 140.1], [-10.9, -87.0, 140.4]],
            [[-169.0, -65.6, 140.4], [25.7, -96.7, 140.4]],
            [[-89.5, -74.2, 140.4], [66.1, -102.0, 140.4]],
            [[-89.5, -74.2, 140.4], [66.1, -102.0, 140.4]],
        ]
    )
    points = np.array(
        [
            [[-109.6, 22.1], [-72.4, 16.1]],
            [[-68.8, 12.3], [-31.2, 6.6]],
            [[-19.1, 3.2], [10.6, -2.0]],
            [[15.5, -3.1], [45.1, -8.2]],
        ]
    )
    slopes = (points - origins[:, :, :2]) / (origins[:, :, 2:] - 45)
    difference = slopes[:, 0] - slopes[:, 1]
    depth = ((points[:, 1] - points[:, 0]) * difference).sum(1) / (difference**2).sum(1)
    pins = points + depth[:, None, None] * slopes
    np.testing.assert_allclose(pins[:, 0], pins[:, 1], atol=1)
    axis = row[-1] - row[0]
    axis /= np.linalg.norm(axis)
    targets = 1000 * _strike_centers(row / 1000, _reference(row / 1000))
    error = (row[3:7] - pins.mean(1)) @ axis
    adjusted = (targets[3:7] - pins.mean(1)) @ axis
    assert error.max() > 15
    assert np.all(abs(adjusted) < abs(error))
    assert max(abs(adjusted)) < 10


@pytest.mark.parametrize("yaw", [-0.32, 0.0, 0.28])
@pytest.mark.parametrize("pitch", [0.031, 0.040, 0.043])
def test_pitch_correction_is_bounded_and_preserves_midspan(yaw, pitch):
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    row = [-0.05, 0.035] + pitch * np.outer(np.arange(8) - 3.5, axis)
    unchanged = row.copy()
    targets = _strike_centers(row, _reference(row))
    np.testing.assert_array_equal(row, unchanged)
    np.testing.assert_array_equal(targets[-1], row[-1])
    shifts = targets - row
    np.testing.assert_allclose(shifts @ [-axis[1], axis[0]], 0, atol=1e-12)
    assert np.all(np.diff(shifts @ axis) > 0)
    assert np.linalg.norm(shifts[0]) <= min(0.4 * pitch, 0.016) + 1e-12
    np.testing.assert_array_equal(_strike_centers(row, (None, None)), row)
