"""A config's `initialization` block and name must reach the solve and survive a save."""

from __future__ import annotations

import json
import os

import pytest

from mlti_cal.io.config import CalibrationConfig

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

DATA = {
    "name": "my_rig",
    "cameras": [{"id": "cam0", "model": "pinhole_radtan", "image_dir": "nowhere"}],
    "boards": [
        {
            "id": "board_A",
            "kind": "charuco",
            "squares_x": 5,
            "squares_y": 5,
            "square_length": 0.04,
            "marker_length": 0.03,
        }
    ],
    "initialization": {"min_views_per_camera": 7, "translation_average": "mean"},
}


def _write(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(DATA), encoding="utf-8")
    return path


def test_cli_calibrate_passes_the_initialization_block(tmp_path, monkeypatch):
    from mlti_cal.cli import main as cli

    seen = {}

    class Stop(Exception):
        pass

    def fake_build(config):
        return object(), {"per_camera": {}}

    def fake_init(system, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(cli, "build_system_from_config", fake_build)
    monkeypatch.setattr(cli, "plugin_stat_lines", lambda stats: [])
    monkeypatch.setattr(cli, "initialize_system", fake_init)
    args = cli.build_parser().parse_args(["calibrate", str(_write(tmp_path))])
    with pytest.raises(Stop):
        cli.cmd_calibrate(args)
    assert seen["settings"].min_views_per_camera == 7
    assert seen["settings"].translation_average == "mean"


def test_gui_open_then_save_keeps_initialization_and_name(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from mlti_cal.gui.detection_view import DetectionView
    from mlti_cal.gui.optimization_view import OptimizationView
    from mlti_cal.gui.session import Session

    app = QApplication.instance() or QApplication([])
    session = Session()
    view, solve = DetectionView(session), OptimizationView(session)
    view._apply_config(CalibrationConfig.load(_write(tmp_path)))
    # The Solve tab runs the bootstrap with what the file said.
    assert solve._init_settings().min_views_per_camera == 7
    saved = view._collect_config()
    assert saved.name == "my_rig"
    assert saved.initialization.min_views_per_camera == 7
    assert saved.initialization.translation_average == "mean"
    view.close()
    solve.close()
    app.processEvents()
