"""Minimal Python example. Run `geosense build-gazetteer` once before this."""
import pandas as pd
from geosense import geoparse

df = pd.read_csv("examples/sample_scopus.csv", encoding="utf-8-sig")
entities = geoparse(df)                       # one row per place mention
mapped = entities[entities["keep_for_map"].astype(str).str.lower() == "true"]

print(mapped[["EID", "mention", "name", "latitude", "longitude", "confidence"]].to_string(index=False))
mapped.to_csv("sample_entities.csv", index=False)
