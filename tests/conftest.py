# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
import os
import tempfile

# keep the alias-index cache of the tests out of the user's ~/.geosense (must be set before importing geosense)
os.environ.setdefault("GEOSENSE_HOME", tempfile.mkdtemp(prefix="geosense_test_"))

import pytest

# geonameid, name, asciiname, alternatenames, lat, lon, fclass, fcode, cc, cc2, admin1..4, population
_ROWS = [
    ("1643084", "Republic of Indonesia", "Republic of Indonesia", "Indonesia", -5, 120, "A", "PCLI", "ID", "", "00", "", "", "", 267663435),
    ("1621176", "Daerah Istimewa Yogyakarta", "Daerah Istimewa Yogyakarta", "Yogyakarta,Special Region of Yogyakarta", -7.8, 110.4, "A", "ADM1", "ID", "", "10", "", "", "", 3457491),
    ("1626351", "Kabupaten Sleman", "Kabupaten Sleman", "Sleman,Sleman Regency", -7.7, 110.35, "A", "ADM2", "ID", "", "10", "3404", "", "", 1093110),
    ("1645528", "Gunung Merapi", "Gunung Merapi", "Merapi,Mount Merapi,Mt. Merapi", -7.54, 110.446, "T", "VLC", "ID", "", "07", "", "", "", 0),
    ("1650357", "Kota Bandung", "Kota Bandung", "Bandung,Bandung City", -6.9, 107.6, "P", "PPLA2", "ID", "", "30", "3273", "", "", 2394873),
    ("1626203", "Sungai Gendol", "Sungai Gendol", "Gendol River,Kali Gendol", -7.62, 110.47, "H", "STM", "ID", "", "10", "", "", "", 0),
    ("2111149", "Sendai", "Sendai", "Sendai", 38.26, 140.87, "P", "PPLA", "JP", "", "34", "", "", "", 1045986),
]


def _line(r):
    gid, name, asc, alt, lat, lon, fc, fcode, cc, cc2, a1, a2, a3, a4, pop = r
    return "\t".join([gid, name, asc, alt, str(lat), str(lon), fc, fcode, cc, cc2, a1, a2, a3, a4, str(pop), "", "", "", "2020-01-01"])


@pytest.fixture(scope="session")
def tiny_gazetteer_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("gaz") / "tiny_gazetteer.tsv"
    p.write_text("\n".join(_line(r) for r in _ROWS) + "\n", encoding="utf-8")
    return p


@pytest.fixture(scope="session")
def tiny_gazetteer(tiny_gazetteer_path):
    from geosense import load_gazetteer
    return load_gazetteer(tiny_gazetteer_path)
