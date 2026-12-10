# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""Where GeoSense keeps its large, downloaded files (gazetteer + alias-index cache)."""
from __future__ import annotations

import os
from pathlib import Path


def home_dir() -> Path:
    """``$GEOSENSE_HOME`` or ``~/.geosense``."""
    env = os.environ.get("GEOSENSE_HOME")
    return Path(env).expanduser() if env else Path.home() / ".geosense"


def default_gazetteer_path() -> Path:
    """``$GEOSENSE_GAZETTEER`` or ``<home>/gazetteer/geosense_gazetteer.tsv``."""
    env = os.environ.get("GEOSENSE_GAZETTEER")
    return Path(env).expanduser() if env else home_dir() / "gazetteer" / "geosense_gazetteer.tsv"


def cache_dir() -> Path:
    return home_dir() / "cache"
