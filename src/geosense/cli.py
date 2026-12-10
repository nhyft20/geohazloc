# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""``geosense`` command line interface."""
from __future__ import annotations

import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="geosense",
        description="GeoSense ID - extract places and coordinates from Scopus metadata.")
    ap.add_argument("--version", action="version", version=f"geosense-id {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    from . import audit, gazetteer_build, geoparser

    p = sub.add_parser("build-gazetteer", help="download GeoNames and build the gazetteer (once)")
    gazetteer_build.add_arguments(p)
    p.set_defaults(func=gazetteer_build.run)

    p = sub.add_parser("parse", help="geoparse a Scopus CSV/XLSX export")
    geoparser.add_parse_arguments(p)
    p.set_defaults(func=geoparser.run_parse)

    p = sub.add_parser("selftest", help="run a few built-in example sentences")
    p.add_argument("--gazetteer", default=str(geoparser.DEF_GAZ))
    p.set_defaults(func=lambda a: geoparser.run_parse(argparse.Namespace(**_selftest_args(a))))

    p = sub.add_parser("audit", help="sample, hand-label and score results (precision / recall)")
    audit.add_arguments(p)
    p.set_defaults(func=audit.run)
    return ap


def _selftest_args(a) -> dict:
    return dict(input=None, out="", gazetteer=a.gazetteer, id_col="EID", year_col="Year", text_cols=[],
                context_cols=[], extra_cols=[], limit=0, rebuild_cache=False, gliner="", save_dropped=False,
                ner_spans="", export_texts="", reject_list="", accept_list="", selftest=True)


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
