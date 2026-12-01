"""Check the geometry of the plotted trajectory, not its visual style."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
import numpy as np


TOLERANCE = 0.06  # 6% of the table radius
SPACING = 0.012

# Independently calculated reference vertices for the starter parameters:
# r=1, p=(0.5, 0.7), v=(1, -0.4), T=20.
# The prefix of 19 vertices covers about 19 units of travel; the full
# reference allows either speed convention and an imprecise final segment.
REFERENCE = np.array([
    ( 0.50000000,  0.70000000),
    ( 0.82035171,  0.57185932),
    ( 0.85028582, -0.52632122),
    (-0.14598709, -0.98928649),
    (-0.96606868, -0.25828531),
    (-0.62020531,  0.78443953),
    ( 0.47418171,  0.88042700),
    ( 0.99628046, -0.08616984),
    ( 0.31597176, -0.94876860),
    (-0.74568217, -0.66630181),
    (-0.90737486,  0.42032233),
    ( 0.02604004,  0.99966090),
    ( 0.92802731,  0.37251217),
    ( 0.70998162, -0.70422021),
    (-0.36493844, -0.93103165),
    (-0.99941555, -0.03418420),
    (-0.42770148,  0.90392004),
    ( 0.66020403,  0.75108630),
    ( 0.95131157, -0.30823090),
    ( 0.09428446, -0.99554530),
    (-0.87653424, -0.48133950),
    (-0.78946679,  0.61379328),
    (-0.48291503,  0.71825413),
])


def sample_line(vertices):
    """Sample segments uniformly, even if only bounce points were plotted."""
    vertices = np.asarray(vertices, dtype=float)
    if len(vertices) == 0:
        return np.empty((0, 2))
    finite = np.isfinite(vertices).all(axis=1)
    a, b = vertices[:-1], vertices[1:]
    valid = finite[:-1] & finite[1:]
    a, b = a[valid], b[valid]
    counts = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / SPACING), 1, 400).astype(int)
    indices = np.repeat(np.arange(len(a)), counts)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    fractions = (np.arange(len(indices)) - offsets) / counts[indices]
    samples = a[indices] + fractions[:, None] * (b[indices] - a[indices])
    return np.concatenate((vertices[finite], samples))


def plotted_points(ax):
    """Accept polylines, separately plotted chords and sampled scatter plots."""
    groups = []
    for line in ax.lines:
        if not line.get_visible():
            continue
        vertices = line.get_xydata()
        if line.get_linestyle() in ("None", "none", "", " "):
            groups.append(vertices)
        else:
            groups.append(sample_line(vertices))
    for collection in ax.collections:
        if not collection.get_visible():
            continue
        if isinstance(collection, LineCollection):
            groups.extend(sample_line(seg) for seg in collection.get_segments())
        elif isinstance(collection, PathCollection):
            groups.append(np.ma.asarray(collection.get_offsets(), dtype=float).filled(np.nan))
    if not groups:
        return np.empty((0, 2))
    points = np.concatenate(groups)
    return points[np.isfinite(points).all(axis=1)]


def interior(points):
    # Ignore the circular outline and the immediate vicinity of the wall.
    # The chords in this particular example reach well inside this annulus.
    points = points[np.linalg.norm(points, axis=1) < 0.97]
    # Give each small spatial cell equal weight, irrespective of how densely
    # the student's time-stepping algorithm sampled it.
    _, indices = np.unique(np.floor(points / (SPACING / 2)), axis=0, return_index=True)
    return points[indices]


def coverage(source, target):
    """Fraction of source points lying within TOLERANCE of target."""
    if not len(source) or not len(target):
        return 0.0
    matched = 0
    for batch in np.array_split(source, max(1, (len(source) + 127) // 128)):
        distances = np.sum((batch[:, None] - target[None, :]) ** 2, axis=2)
        matched += np.count_nonzero(np.min(distances, axis=1) <= TOLERANCE**2)
    return float(matched / len(source))


class TestBilliards(unittest.TestCase):
    def test_plotted_trajectory(self):
        expected = interior(sample_line(REFERENCE[:19]))
        allowed = interior(sample_line(REFERENCE))
        snapshots = []

        def capture(*args, **kwargs):
            snapshots.extend(plotted_points(ax) for num in plt.get_fignums()
                             for ax in plt.figure(num).axes)

        plt.close("all")
        try:
            with patch.object(plt, "show", side_effect=capture):
                runpy.run_path(str(Path(__file__).with_name("billiards.py")), run_name="__main__")
                capture()
        finally:
            plt.close("all")

        scores = []
        for points in snapshots:
            if not len(points):
                continue
            actual = interior(points)
            # A small overshoot is acceptable, but not motion outside the table.
            if np.max(np.linalg.norm(points, axis=1)) > 1.05:
                continue
            scores.append((coverage(expected, actual), coverage(actual, allowed)))
        self.assertTrue(
            any(a >= 0.90 and b >= 0.90 for a, b in scores),
            "Expected a billiard trajectory covering at least 90% of the "
            "reference and having at least 90% of its interior points close "
            f"to it (tolerance {TOLERANCE}). Coverage scores: {scores}",
        )


if __name__ == "__main__":
    unittest.main()
