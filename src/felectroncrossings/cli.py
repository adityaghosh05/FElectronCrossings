"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Sequence

from .api import FElectronCrossings
from .crossings import DEFAULT_DIRECTIONS


def _parse_parameter(value: str) -> tuple[str, float]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Parameters must use NAME=VALUE.")
    name, raw = value.split("=", 1)
    try:
        return name.strip(), float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid numeric value in {value!r}.") from exc


def _parse_direction(value: str) -> tuple[str, tuple[float, float, float]]:
    raw = value.strip()
    compact = re.sub(r"[\[\]\(\)\s,]", "", raw)

    if compact in DEFAULT_DIRECTIONS:
        return compact, DEFAULT_DIRECTIONS[compact]

    pieces = re.split(r"[,:\s]+", raw.strip("[]() "))
    pieces = [piece for piece in pieces if piece]
    if len(pieces) != 3:
        raise argparse.ArgumentTypeError(
            "Direction must be a known label such as 111 or three values such as 1,1,2."
        )
    try:
        vector = tuple(float(piece) for piece in pieces)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid direction {value!r}.") from exc
    return raw, vector  # preserve custom label


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--symmetry", required=True)
    parser.add_argument("--ion", default="Ce3+")
    parser.add_argument("--J", type=float, default=None)
    parser.add_argument("--g-j", type=float, default=None)
    parser.add_argument(
        "--direction",
        action="append",
        type=_parse_direction,
        help="Repeat for multiple directions. Examples: 100, 111, or 1,1,2.",
    )
    parser.add_argument("--eb-max", type=float, default=50.0)
    parser.add_argument("--plot-points", type=int, default=5001)
    parser.add_argument("--output", type=Path, default=Path("felectroncrossings_results"))
    parser.add_argument(
        "--enforce-cubic-relation",
        action="store_true",
        help="Replace B44 by 5 B40 when cubic symmetry is requested.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="felectron-crossings")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    stevens = subparsers.add_parser("stevens", help="Analyze supplied Stevens parameters.")
    _add_common(stevens)
    stevens.add_argument(
        "--param",
        action="append",
        type=_parse_parameter,
        required=True,
        help="Repeat NAME=VALUE in meV.",
    )

    cif = subparsers.add_parser("cif", help="Estimate parameters from a CIF using PyCrystalField.")
    _add_common(cif)
    cif.add_argument("cif_path", type=Path)
    cif.add_argument(
        "--import-cif-json",
        default="{}",
        help="JSON dictionary forwarded to PyCrystalField.importCIF.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    directions = dict(args.direction or [
        ("100", DEFAULT_DIRECTIONS["100"]),
        ("111", DEFAULT_DIRECTIONS["111"]),
    ])

    common = {
        "symmetry": args.symmetry,
        "ion": args.ion,
        "J": args.J,
        "g_j": args.g_j,
        "enforce_cubic_relation": args.enforce_cubic_relation,
    }

    if args.mode == "stevens":
        analysis = FElectronCrossings.from_stevens(
            parameters=dict(args.param),
            **common,
        )
    else:
        try:
            import_kwargs = json.loads(args.import_cif_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid --import-cif-json: {exc}") from exc
        if not isinstance(import_kwargs, dict):
            raise SystemExit("--import-cif-json must decode to a JSON object.")
        analysis = FElectronCrossings.from_cif(
            args.cif_path,
            import_cif_kwargs=import_kwargs,
            **common,
        )

    result = analysis.run(
        directions=directions,
        eb_max_mev=args.eb_max,
        plot_points=args.plot_points,
    )
    output = result.save(args.output)
    print(result.crossings.to_string(index=False))
    print(f"\nSaved results to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
