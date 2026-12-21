"""Value-asserting tests for the arm swing angle and range-of-motion steps."""

import numpy as np
import pytest
from scipy.signal import find_peaks

from paradigma.feature_extraction import (
    compute_angle,
    compute_range_of_motion,
    extract_angle_extremes,
    remove_moving_average_angle,
)

FS = 100


def _rom_from_velocity(velocity, fs=FS):
    time = np.arange(len(velocity)) / fs
    angle = compute_angle(time, velocity)
    angle = np.asarray(remove_moving_average_angle(angle, fs))
    extrema, _, _ = extract_angle_extremes(angle, fs)
    return compute_range_of_motion(angle, extrema), extrema


def _random_swing_signals(n_signals=300):
    rng = np.random.default_rng(0)
    for _ in range(n_signals):
        n = int(rng.integers(300, 3000))
        x = np.cumsum(rng.normal(0, 1, n))
        x = x - np.convolve(x, np.ones(101) / 101, mode="same")
        yield 10 * x + 20 * np.sin(
            2 * np.pi * rng.uniform(0.6, 1.4) * np.arange(n) / FS
            + rng.uniform(0, 2 * np.pi)
        )


def _assert_kept_extrema_are_most_extreme_candidates(x, extrema, minima):
    """Each kept extremum beats every same-type candidate between its kept
    neighbours, so merging never keeps the weaker of two peaks."""
    distance = FS / 1.75
    candidate_maxima = find_peaks(x, distance=distance, prominence=2)[0]
    candidate_minima = find_peaks(-x, distance=distance, prominence=2)[0]
    bounds = [-1, *extrema, len(x)]
    for k, e in enumerate(extrema, start=1):
        lo, hi = bounds[k - 1], bounds[k + 1]
        if e in minima:
            between = candidate_minima[
                (candidate_minima > lo) & (candidate_minima < hi)
            ]
            assert x[e] <= x[between].min()
        else:
            between = candidate_maxima[
                (candidate_maxima > lo) & (candidate_maxima < hi)
            ]
            assert x[e] >= x[between].max()


@pytest.mark.parametrize("phase", [0.0, np.pi / 4, np.pi / 2, np.pi])
def test_range_of_motion_independent_of_start_phase(phase):
    """A 1 Hz swing with a true 40 deg range gives ~40 deg whatever the phase
    at segment start (previously ~20 deg when starting mid-swing)."""
    t = np.arange(0, 20, 1 / FS)
    amplitude = 20.0  # half range, so the true range of motion is 40 deg
    angle_true = amplitude * np.sin(2 * np.pi * 1.0 * t + phase)
    velocity = np.gradient(angle_true, 1 / FS)

    rom, extrema = _rom_from_velocity(velocity)

    # Ignore the first and last swing, where the moving average is truncated
    assert np.median(rom[1:-1]) == pytest.approx(40.0, abs=1.5)
    # One extreme per half cycle: ~2 per second over 20 s
    assert len(extrema) == pytest.approx(40, abs=2)


def test_compute_angle_keeps_sign():
    time = np.arange(0, 2, 1 / FS)
    velocity = -10.0 * np.ones_like(time)
    angle = compute_angle(time, velocity)
    assert angle[-1] == pytest.approx(-10.0 * time[-1], rel=1e-6)


def test_extrema_alternate_including_segment_end():
    """No two consecutive extrema of the same type, also at the end of the
    segment (previously the alternation loop stopped early)."""
    for x in _random_swing_signals():
        extrema, minima, _ = extract_angle_extremes(x, FS)
        is_min = [e in set(minima) for e in extrema]
        assert all(a != b for a, b in zip(is_min, is_min[1:]))


def test_kept_extrema_are_the_most_extreme_candidates():
    """Merging same-type neighbours never keeps the weaker of two peaks."""
    for x in _random_swing_signals():
        extrema, minima, _ = extract_angle_extremes(x, FS)
        _assert_kept_extrema_are_most_extreme_candidates(x, extrema, set(minima))
