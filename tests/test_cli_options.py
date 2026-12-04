"""`--option` values reach the backends with their types; one job at a time per session."""

from __future__ import annotations

import os

import pytest

from mlti_cal.cli import main as cli
from mlti_cal.solvers.catalog import parse_option

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_false_is_false():
    """ "false" left as text is truthy, and turned the Ceres flag on."""
    assert parse_option("ceres", "use_nonmonotonic_steps", "false") == (False, True)
    assert parse_option("ceres", "use_inner_iterations", "True") == (True, True)
    with pytest.raises(ValueError, match="true or false"):
        parse_option("ceres", "use_inner_iterations", "flase")


def test_numbers_are_numbers_and_unknown_keys_pass_through():
    assert parse_option("scipy", "f_scale", "2.5") == (2.5, True)
    assert parse_option("scipy", "x_scale", "1.0") == (1.0, True)
    assert parse_option("scipy", "x_scale", "jac") == ("jac", True)
    assert parse_option("scipy", "dense_column_limit", "50") == (50, True)
    assert parse_option("scipy", "nonsense", "7") == ("7", False)
    with pytest.raises(ValueError, match="expected int"):
        parse_option("scipy", "dense_column_limit", "many")


def test_shared_options_become_fields_not_ignored_extras(capsys):
    args = cli.build_parser().parse_args(
        [
            "demo",
            "--option",
            "num_threads",
            "4",
            "--option",
            "function_tolerance",
            "1e-6",
            "--option",
            "method",
            "lm",
            "--option",
            "typo",
            "1",
        ]
    )
    options = cli._solve_options(args)
    assert options.num_threads == 4
    assert options.function_tolerance == 1e-6
    assert options.extra == {"method": "lm", "typo": "1"}
    assert "typo" in capsys.readouterr().err


def test_settings_topic_is_not_fixed_when_the_parser_is_built():
    args = cli.build_parser().parse_args(["settings", "a_plugin_loaded_later"])
    assert args.topic == "a_plugin_loaded_later"
    assert cli.cmd_settings(args) == 2  # still refused if nothing registers it


def test_a_job_on_one_tab_blocks_the_others():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QWidget

    from mlti_cal.gui.session import Session, busy

    app = QApplication.instance() or QApplication([])
    session = Session()
    solve_tab, report_tab, stranger = QWidget(), QWidget(), QWidget()
    solve_tab.session = report_tab.session = session
    session._live_jobs = {object()}
    assert busy(solve_tab) and busy(report_tab)
    assert not busy(stranger)
    app.processEvents()
