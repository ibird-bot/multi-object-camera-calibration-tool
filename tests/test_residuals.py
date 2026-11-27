"""Error vs radius on a rig: each camera's corners measured from its own centre."""

from __future__ import annotations

import numpy as np
import pytest

from mlti_cal.report.residuals import ResidualStats, error_vs_radius


def _two_camera_stats() -> ResidualStats:
    """Every corner sits 10 px from ITS camera's centre; cam_b's error is 3x cam_a's."""
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = 10.0 * np.c_[np.cos(angles), np.sin(angles)]
    points = np.vstack([ring + (100.0, 100.0), ring + (900.0, 500.0)])
    errors = np.r_[np.full(16, 1.0), np.full(16, 3.0)]
    cams = np.array(["cam_a"] * 16 + ["cam_b"] * 16)
    return ResidualStats(
        errors=errors,
        vectors=np.c_[errors, np.zeros(32)],
        points=points,
        camera_ids=cams,
        board_ids=np.array(["b"] * 32),
        frame_ids=np.array(["f"] * 32),
    )


CENTRES = {"cam_a": (100.0, 100.0), "cam_b": (900.0, 500.0)}


def test_pooled_radii_come_from_each_cameras_own_centre():
    evr = error_vs_radius(_two_camera_stats(), CENTRES)
    # All 32 corners are 10 px from their own centre: one occupied bin, at ~10 px.
    occupied = [c for c, n in zip(evr["bin_centres"], evr["counts"], strict=True) if n]
    assert len(occupied) == 1
    assert occupied[0] == pytest.approx(10.0, abs=1.0)


def test_one_centre_for_the_whole_rig_spreads_the_other_camera_out():
    """The old behaviour, still available with a single (cx, cy): kept for callers."""
    evr = error_vs_radius(_two_camera_stats(), CENTRES["cam_a"])
    assert sum(1 for n in evr["counts"] if n) == 2


def test_per_camera_curve_keeps_only_that_camera():
    stats = _two_camera_stats()
    a = error_vs_radius(stats, CENTRES, camera_id="cam_a")
    b = error_vs_radius(stats, CENTRES, camera_id="cam_b")
    assert sum(a["counts"]) == sum(b["counts"]) == 16
    assert np.nanmax(a["rms_px"]) == pytest.approx(1.0)
    assert np.nanmax(b["rms_px"]) == pytest.approx(3.0)
    assert error_vs_radius(stats, CENTRES, camera_id="nobody")["bin_centres"] == []


def test_the_report_carries_a_curve_per_camera():
    from mlti_cal.io.synthetic import generate_dataset
    from mlti_cal.problem.initialize import initialize_system
    from mlti_cal.problem.reprojection import build_problem
    from mlti_cal.report.report import build_report

    system, _ = generate_dataset(num_cameras=2, num_frames=6, seed=0)
    initialize_system(system)
    report = build_report(build_problem(system), system)
    assert set(report.error_vs_radius_per_camera) == set(system.cameras)
    assert sum(report.error_vs_radius["counts"]) == sum(
        sum(c["counts"]) for c in report.error_vs_radius_per_camera.values()
    )
    assert "error_vs_radius_per_camera" in report.to_dict()
