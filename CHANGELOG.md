# Changelog

## 0.1.0 - 2026-12-10
First packaged release, built from the v2 research script.

- Context-based disambiguation of GeoNames candidates (feature type, cue words, population, distance to anchors).
- Explicit coordinates in the text are extracted and used as anchors.
- Optional GLiNER verification (local, or GPU spans prepared in Google Colab).
- Country-level mentions such as "Indonesia" are kept but flagged `granularity=broad` and not mapped.
- Publisher copyright lines (e.g. "(c) Elsevier, Amsterdam") are blanked before parsing.
- `geohazloc build-gazetteer`, `geohazloc parse`, `geohazloc selftest`, `geohazloc audit` commands (the `geosense` command works as an alias) and a small Python API (`geoparse`).
