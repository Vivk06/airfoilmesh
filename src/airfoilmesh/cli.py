"""Command line entry point for standalone mesh preparation."""

import argparse
import json
import sys
from pathlib import Path

from .api import fetch_airfoil, generate_mesh, prepare_airfoil
from .inspection import inspect_mesh, write_report
from .su2_file import su2_mesh_to_vtu


def build_parser():
    parser = argparse.ArgumentParser(prog="airfoilmesh")
    sub = parser.add_subparsers(dest="command", required=True)
    airfoil = sub.add_parser("airfoil", help="prepare a Selig surface")
    airfoil.add_argument("--recipe")
    airfoil.add_argument("--fetch")
    airfoil.add_argument("--output-dir")
    airfoil.add_argument("--starter-recipe", action="store_true")
    airfoil.add_argument("--level")
    airfoil.add_argument("--geometry")
    airfoil.add_argument("--output")
    generate = sub.add_parser(
        "generate", help="generate one mesh level and quality report"
    )
    generate.add_argument("--recipe", required=True)
    generate.add_argument("--level")
    generate.add_argument("--geometry")
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--threads", type=int, default=0)
    inspect = sub.add_parser("inspect", help="measure an SU2 mesh")
    inspect.add_argument("mesh")
    inspect.add_argument("--wall", action="append")
    inspect.add_argument("--symmetry", default="SYMMETRY")
    inspect.add_argument("--farfield", default="FARFIELD")
    inspect.add_argument("--report-prefix")
    for name in ("convert", "view"):
        convert = sub.add_parser(name, help="convert SU2 mesh to VTU")
        convert.add_argument("mesh")
        convert.add_argument("--output", required=True)
        convert.add_argument("--boundary")
        convert.add_argument("--merged")
        convert.add_argument("--markers", nargs="+")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "airfoil":
            if args.fetch:
                if not args.output_dir:
                    raise ValueError("--fetch requires --output-dir")
                result = fetch_airfoil(
                    args.fetch, args.output_dir, starter_recipe=args.starter_recipe
                )
            elif args.recipe and args.output:
                result = {
                    "surface": str(
                        prepare_airfoil(
                            args.recipe,
                            args.output,
                            level=args.level,
                            geometry=args.geometry,
                        )
                    )
                }
            else:
                raise ValueError(
                    "airfoil requires --recipe and --output, or --fetch and --output-dir"
                )
        elif args.command == "generate":
            result = generate_mesh(
                args.geometry,
                args.recipe,
                args.output_dir,
                level=args.level,
                threads=args.threads,
            )
            result.pop("measurements")
        elif args.command == "inspect":
            result = inspect_mesh(
                args.mesh,
                wall_markers=args.wall or ("AIRFOIL",),
                symmetry_marker=args.symmetry,
                farfield_marker=args.farfield,
            )
            prefix = args.report_prefix or str(Path(args.mesh).with_suffix(".quality"))
            write_report(result, prefix)
        else:
            result = su2_mesh_to_vtu(
                args.mesh, args.output, args.boundary, args.markers, args.merged
            )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"airfoilmesh: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
