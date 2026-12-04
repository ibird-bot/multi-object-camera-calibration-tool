"""Checks that used to let bad input through."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mlti_cal.detectors.charuco import CharucoBoardSpec
from mlti_cal.models.camera import available_models, get_model
from mlti_cal.plugins.contract import ContractError
from mlti_cal.plugins.function_model import _self_test

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", sorted(available_models()))
def test_every_registered_model_passes_the_jacobian_self_test(name):
    _self_test(get_model(name), name, has_jacobian=True)


@pytest.mark.parametrize("column", [0, 2])
def test_one_wrong_column_is_caught_beside_much_larger_ones(column):
    """5% off in fx or cx scored 4e-5 against the whole matrix and passed."""

    class Wrong(type(get_model("pinhole_radtan"))):
        def d_project(self, params, X):
            uv, J_p, J_X = super().d_project(params, X)
            J_p = J_p.copy()
            J_p[:, :, column] *= 1.05
            return uv, J_p, J_X

    with pytest.raises(ContractError, match=f"column {column}"):
        _self_test(Wrong(), "wrong", has_jacobian=True)


def test_the_example_lens_plugins_still_load(tmp_path, monkeypatch):
    import shutil

    from mlti_cal.detectors.registry import PLUGIN_ERRORS, load_plugin_dir

    shutil.copy(ROOT / "examples" / "plugins" / "my_lens.py", tmp_path / "my_lens.py")
    before = dict(PLUGIN_ERRORS)
    load_plugin_dir(str(tmp_path))
    assert {k: v for k, v in PLUGIN_ERRORS.items() if k not in before} == {}


@pytest.mark.parametrize(
    "change",
    [
        {"squares_x": 1},
        {"squares_y": 0},
        {"square_length": -0.04, "marker_length": -0.05},
        {"marker_length": 0.0},
        {"marker_id_offset": -1},
    ],
)
def test_an_impossible_charuco_board_is_refused(change):
    board = dict(id="b", squares_x=5, squares_y=5, square_length=0.04, marker_length=0.03)
    with pytest.raises(ValueError):
        CharucoBoardSpec(**{**board, **change})


def test_default_model_comparison_refuses_other_lens_models():
    from mlti_cal.io.synthetic import generate_dataset
    from mlti_cal.report.crossval import compare_models

    system, _ = generate_dataset(num_frames=6, model_name="double_sphere", seed=0)
    with pytest.raises(ValueError, match="double_sphere"):
        compare_models(system)


def test_cross_validation_uses_the_solve_options(monkeypatch):
    from mlti_cal.io.synthetic import generate_dataset, seed_ground_truth_poses
    from mlti_cal.report.crossval import cross_validate
    from mlti_cal.solvers import SolveOptions
    from mlti_cal.solvers.scipy_backend import ScipyBackend

    seen = []
    real = ScipyBackend.solve

    def spy(self, problem, options=None):
        seen.append(options)
        return real(self, problem, options)

    monkeypatch.setattr(ScipyBackend, "solve", spy)
    system, gt = generate_dataset(num_frames=6, seed=0, init_perturbation=False)
    seed_ground_truth_poses(system, gt)
    wanted = SolveOptions(max_iterations=3, function_tolerance=1e-3, extra={"method": "trf"})
    cross_validate(system, k=2, solve_options=wanted)
    assert len(seen) == 4
    for options in seen:
        assert options.max_iterations == 3
        assert options.function_tolerance == 1e-3
        assert options.extra == {"method": "trf"}
    assert np.isfinite(wanted.max_iterations)
