"""
Headless entry point.

Every number the GUI shows comes from this same code path, so a CLI run and a
GUI run cannot disagree. This is also what makes batch/CI calibration possible.

    mlti-cal backends                      what can actually run here
    mlti-cal backends --describe ceres     the solver option catalog with guidance
    mlti-cal settings charuco             every Charuco detector knob, with guidance
    mlti-cal demo                          synthetic end-to-end + honesty check
    mlti-cal calibrate config.json         real images
    mlti-cal compare                       every backend on one problem
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from mlti_cal.detectors.registry import implemented_kinds
from mlti_cal.io.config import (
    CalibrationConfig,
    build_system_from_config,
    export_json,
    export_opencv_yaml,
    plugin_stat_lines,
)
from mlti_cal.options import render_options
from mlti_cal.problem.initialize import initialize_system
from mlti_cal.problem.loss import make_loss
from mlti_cal.problem.reprojection import build_problem, extr_key, intr_key, pose_key, write_back
from mlti_cal.problem.settings import INIT_CATALOG, INIT_SUMMARY
from mlti_cal.report.report import build_report
from mlti_cal.report.settings import REPORT_CATALOG, REPORT_SUMMARY
from mlti_cal.solvers import SolveOptions, backend_status, get_backend
from mlti_cal.solvers.catalog import CATALOG, describe, parse_option


def _truth_blocks(gt) -> dict:
    out = {}
    for cid, p in gt.camera_params.items():
        out[intr_key(cid)] = p
    for cid, e in gt.camera_extrinsics.items():
        out[extr_key(cid)] = e
    for (frame, board), pose in gt.board_poses.items():
        out[pose_key(frame, board)] = pose
    return out


def settings_topics() -> dict:
    """
    Everything the GUI can change, printable from the terminal. Same catalogs
    the panels are built from, so the two cannot drift apart. A function
    because `--plugins` registers detectors after this module is imported.
    """
    return {
        # One topic per IMPLEMENTED detector, named after the detector rather
        # than after "detection": these are ArUco/Charuco parameters and always
        # were, and a checkerboard detector brings its own topic rather than
        # inherit options that mean nothing to it.
        **{kind.id: (kind.summary, kind.catalog) for kind in implemented_kinds()},
        "initialization": (INIT_SUMMARY, INIT_CATALOG),
        "report": (REPORT_SUMMARY, REPORT_CATALOG),
    }


#: The topics known at import, without any `--plugins` folder.
SETTINGS_TOPICS = settings_topics()


def cmd_settings(args) -> int:
    known = settings_topics()
    topics = [args.topic] if args.topic else sorted(known)
    for name in topics:
        if name not in known:
            print(
                f"ERROR: unknown topic {name!r}; known: {sorted(known)} "
                f"(solver options live under `mlti-cal backends --describe`)",
                file=sys.stderr,
            )
            return 2
        summary, options = known[name]
        print(render_options(name, summary, options))
    return 0


def cmd_backends(args) -> int:
    if args.describe:
        print(describe(args.describe))
        return 0
    print(f"{'backend':<10} {'usable':<8} notes")
    print("-" * 78)
    for name, (ok, why) in backend_status().items():
        summary = CATALOG.get(name, {}).get("summary", "").split(".")[0]
        print(f"{name:<10} {'yes' if ok else 'NO':<8} {summary if ok else why[:120]}")
    return 0


def _solve_options(args) -> SolveOptions:
    """`--option KEY VALUE` pairs, each converted to the type its backend reads."""
    options = SolveOptions(max_iterations=args.max_iterations, verbose=args.verbose)
    for key, text in args.option or []:
        value, known = parse_option(args.backend, key, text)
        if not known:
            print(
                f"WARNING: --option {key}: not a known {args.backend} option, passed as text",
                file=sys.stderr,
            )
        # The options every backend shares are fields, not `extra`: left in
        # `extra` they were silently ignored.
        if key != "verbose" and key != "extra" and hasattr(options, key):
            setattr(options, key, value)
        else:
            options.extra[key] = value
    return options


def _solve_and_report(system, args, truth=None) -> int:
    loss = make_loss(args.loss, args.loss_scale)
    problem = build_problem(system, loss=loss)
    print(f"problem: {problem.num_residuals} residuals, {problem.num_free_params} free params")

    ok, why = backend_status().get(args.backend, (False, "unknown backend"))
    if not ok:
        print(f"ERROR: backend {args.backend!r} cannot run here:\n  {why}", file=sys.stderr)
        return 2

    try:
        options = _solve_options(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    result = get_backend(args.backend).solve(problem, options)
    write_back(system, problem)
    print(result.summary())

    report = build_report(
        problem,
        system,
        solve_result=result,
        pixel_noise_std=args.pixel_noise,
        default_range_m=args.range,
        do_crossval=args.crossval,
        solve_options=options,
        truth_values=truth,
    )
    print()
    print(report.text_summary())

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report.save_json(out / "report.json")
    export_json(system, out / "calibration.json")
    export_opencv_yaml(system, out / "calibration.yaml")
    print(
        f"\nwritten: {out / 'report.json'}, {out / 'calibration.json'}, {out / 'calibration.yaml'}"
    )
    return 0


def cmd_demo(args) -> int:
    from mlti_cal.io.synthetic import generate_dataset

    print(
        f"generating synthetic data: {args.cameras} camera(s), {args.frames} frames, "
        f"noise {args.noise} px"
    )
    system, gt = generate_dataset(
        num_cameras=args.cameras,
        num_frames=args.frames,
        pixel_noise_std=args.noise,
        outlier_fraction=args.outliers,
        seed=args.seed,
    )
    initialize_system(system)
    args.pixel_noise = args.noise
    return _solve_and_report(system, args, truth=_truth_blocks(gt))


def cmd_calibrate(args) -> int:
    config = CalibrationConfig.load(args.config)
    print(
        f"config: {config.name} -- {len(config.cameras)} camera(s), {len(config.boards)} board(s)"
    )
    system, stats = build_system_from_config(config)
    for cid, s in stats["per_camera"].items():
        print(f"  {cid}: {s['detections']} detections over {s['images']} images")
    for line in plugin_stat_lines(stats):
        print(f"  {line}")
    initialize_system(system, settings=config.initialization)
    args.pixel_noise = config.pixel_noise_std
    return _solve_and_report(system, args)


def cmd_compare(args) -> int:
    """Run every usable backend on the identical problem and tabulate."""
    from mlti_cal.io.synthetic import generate_dataset

    system, _ = generate_dataset(
        num_cameras=args.cameras,
        num_frames=args.frames,
        pixel_noise_std=args.noise,
        seed=args.seed,
    )
    initialize_system(system)
    problem = build_problem(system)
    base = problem.get_state()

    print(f"{problem.num_residuals} residuals, {problem.num_free_params} free params\n")
    print(f"{'backend':<10} {'ok':<5} {'iters':>7} {'time_s':>9} {'final_cost':>14} {'rms_px':>9}")
    print("-" * 78)
    rows = []
    for name, (ok, _why) in backend_status().items():
        if not ok:
            print(f"{name:<10} {'-':<5} {'-':>7} {'-':>9} {'unavailable':>14} {'-':>9}")
            continue
        problem.set_state(base)
        try:
            r = get_backend(name).solve(problem, SolveOptions(max_iterations=args.max_iterations))
        except Exception as exc:
            print(f"{name:<10} FAIL  {exc}")
            continue
        rows.append((name, r))
        print(
            f"{name:<10} {'yes' if r.success else 'NO':<5} {r.iterations:>7} "
            f"{r.time_seconds:>9.3f} {r.final_cost:>14.6f} {r.final_rms_px:>9.4f}"
        )
    if len(rows) > 1:
        costs = np.array([r.final_cost for _, r in rows])
        spread = float(costs.max() - costs.min()) / max(abs(costs.min()), 1e-12)
        print(f"\nrelative spread in final cost across backends: {spread:.3e}")
        print(
            "backends agree"
            if spread < 1e-6
            else "WARNING: backends disagree -- at least one has not converged"
        )
    return 0


def cmd_plugins_list(args) -> int:
    import mlti_cal.detectors  # noqa: F401  (runs plug-in discovery)
    from mlti_cal.plugins.check import list_plugins

    print("\n".join(list_plugins()))
    return 0


def cmd_plugins_check(args) -> int:
    import mlti_cal.detectors  # noqa: F401  (the registry the checks build against)
    from mlti_cal.plugins.check import check_file

    passed, lines = check_file(args.file, image=args.image, points=args.points)
    print("\n".join(lines))
    print("PASSED" if passed else "FAILED")
    return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mlti-cal", description=__doc__.split("\n")[1])
    p.add_argument(
        "--plugins",
        action="append",
        default=[],
        metavar="FOLDER",
        help="also load the plug-ins in this folder (repeatable); "
        "~/.mlti_cal/plugins is always searched",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--backend", default="scipy", help="scipy | ceres")
        sp.add_argument("--max-iterations", type=int, default=300, dest="max_iterations")
        sp.add_argument("--loss", default=None, help="trivial | huber | cauchy | soft_l1")
        sp.add_argument("--loss-scale", type=float, default=2.0, dest="loss_scale")
        sp.add_argument(
            "--range",
            type=float,
            default=1.5,
            help="range in metres for the projection-uncertainty map",
        )
        sp.add_argument("--crossval", action="store_true", help="k-fold held-out error")
        sp.add_argument("-o", "--output", default="Output", help="output directory")
        sp.add_argument("-v", "--verbose", action="store_true")
        sp.add_argument(
            "--option",
            nargs=2,
            action="append",
            metavar=("KEY", "VALUE"),
            help="backend-specific option, repeatable",
        )

    st = sub.add_parser("settings", help="every detection/bootstrap/report knob, with guidance")
    # No `choices=`: they would be fixed before --plugins is loaded.
    st.add_argument("topic", nargs="?", help="one topic; omit for all of them")
    st.set_defaults(func=cmd_settings)

    b = sub.add_parser("backends", help="which solvers can run here")
    b.add_argument("--describe", metavar="BACKEND", help="print the option catalog")
    b.set_defaults(func=cmd_backends)

    d = sub.add_parser("demo", help="synthetic end-to-end run with honesty check")
    d.add_argument("--cameras", type=int, default=2)
    d.add_argument("--frames", type=int, default=20)
    d.add_argument("--noise", type=float, default=0.3)
    d.add_argument("--outliers", type=float, default=0.0)
    d.add_argument("--seed", type=int, default=7)
    common(d)
    d.set_defaults(func=cmd_demo)

    c = sub.add_parser("calibrate", help="calibrate from a config + real images")
    c.add_argument("config")
    common(c)
    c.set_defaults(func=cmd_calibrate)

    pl = sub.add_parser("plugins", help="list loaded plug-ins, or check one file")
    plsub = pl.add_subparsers(dest="plugins_command", required=True)
    pll = plsub.add_parser("list", help="plug-in folders, what loaded, what failed and why")
    pll.set_defaults(func=cmd_plugins_list)
    plc = plsub.add_parser("check", help="run the contract checks on one plug-in file")
    plc.add_argument("file")
    plc.add_argument("--image", help="also run detect() on this picture")
    plc.add_argument("--points", help="and match what it finds against this points file")
    plc.set_defaults(func=cmd_plugins_check)

    m = sub.add_parser("compare", help="every backend on one problem")
    m.add_argument("--cameras", type=int, default=2)
    m.add_argument("--frames", type=int, default=12)
    m.add_argument("--noise", type=float, default=0.3)
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--max-iterations", type=int, default=500, dest="max_iterations")
    m.set_defaults(func=cmd_compare)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # The ONE place a handler is installed. Library modules only ever call
    # `log.debug(...)`; without this they are silent, which is what an embedder
    # importing the package wants. `-v` is what turns them on for a terminal
    # run, and it also still drives the solver's own iteration printing.
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.WARNING,
        format="%(message)s",
        stream=sys.stderr,
    )
    if args.plugins:
        from mlti_cal.detectors.registry import PLUGIN_ERRORS, load_plugin_dir

        for folder in args.plugins:
            if not Path(folder).is_dir():
                print(f"ERROR: --plugins {folder}: no such folder", file=sys.stderr)
                return 2
            load_plugin_dir(folder)
        for where, detail in PLUGIN_ERRORS.items():
            last = detail.strip().splitlines()[-1]
            print(f"WARNING: plug-in {where} not loaded: {last}", file=sys.stderr)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
