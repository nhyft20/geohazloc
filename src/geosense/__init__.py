# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""GeoSense ID: geoparsing of Scopus (and other bibliographic) metadata with GeoNames."""
from .geoparser import Gazetteer, GeoParser, geoparse, load_gazetteer, make_parser, run_table, OUT_COLS

__version__ = "0.1.0"
__all__ = ["Gazetteer", "GeoParser", "geoparse", "load_gazetteer", "make_parser", "run_table", "OUT_COLS",
           "__version__"]
