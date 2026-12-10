# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
import pandas as pd

from geosense import OUT_COLS, geoparse
from geosense.gazetteer_build import indonesian_aliases


def test_aliases_regency_and_compass():
    a = indonesian_aliases("Kabupaten Aceh Timur")
    assert {"Aceh Timur", "Aceh Timur Regency", "East Aceh", "East Aceh Regency"} <= a


def test_aliases_strait_and_spelling():
    assert "Malaka Strait" in indonesian_aliases("Selat Malaka")
    assert "West Java" in indonesian_aliases("Jawa Barat")


def test_geoparse_output_schema(tiny_gazetteer):
    df = pd.DataFrame({"EID": ["A1"], "Year": ["2020"], "Title": ["Lahars of Mount Merapi"],
                       "Abstract": ["Lahars flowed along the Gendol River in Sleman Regency."],
                       "Author Keywords": ["lahar"]})
    out = geoparse(df, gazetteer=tiny_gazetteer)
    assert list(out.columns) == OUT_COLS
    assert (out["EID"] == "A1").all()


def test_finds_volcano_river_regency(tiny_gazetteer):
    df = pd.DataFrame({"EID": ["A1"], "Year": ["2020"], "Title": ["Lahars of Mount Merapi"],
                       "Abstract": ["Lahars flowed along the Gendol River in Sleman Regency."],
                       "Author Keywords": [""]})
    out = geoparse(df, gazetteer=tiny_gazetteer)
    got = set(out.loc[out["keep_for_map"].astype(str).str.lower() == "true", "geonameid"].astype(str))
    assert "1645528" in got          # Gunung Merapi
    assert "1626203" in got          # Sungai Gendol
    assert "1626351" in got          # Kabupaten Sleman


def test_country_is_not_mapped(tiny_gazetteer):
    df = pd.DataFrame({"EID": ["A2"], "Year": ["2019"], "Title": ["Hazard in the Republic of Indonesia"],
                       "Abstract": ["A national overview for Indonesia."], "Author Keywords": [""]})
    out = geoparse(df, gazetteer=tiny_gazetteer)
    ind = out[out["geonameid"].astype(str) == "1643084"]
    assert len(ind) >= 1
    assert (ind["granularity"] == "broad").all()
    assert not (ind["keep_for_map"].astype(str).str.lower() == "true").any()


def test_missing_eid_column_gets_synthetic_ids(tiny_gazetteer):
    df = pd.DataFrame({"Title": ["Mount Merapi"], "Abstract": ["Lahars near Mount Merapi."], "Author Keywords": [""]})
    out = geoparse(df, gazetteer=tiny_gazetteer)
    assert len(out) and out["EID"].astype(str).str.startswith("DOC").all()


def test_text_without_places_gives_no_rows(tiny_gazetteer):
    df = pd.DataFrame({"EID": ["A3"], "Year": ["2016"], "Title": ["A statistical test"],
                       "Abstract": ["We introduce a Kalman filter based test."], "Author Keywords": [""]})
    out = geoparse(df, gazetteer=tiny_gazetteer)
    assert not (out["keep_for_map"].astype(str).str.lower() == "true").any()
