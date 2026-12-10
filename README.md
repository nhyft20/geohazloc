<p align="center">
  <img src="assets/logo.svg" alt="GeoHazLoc logo" width="520">
</p>

<p align="center">
  <a href="https://github.com/nhyft20/geohazloc/actions/workflows/ci.yml"><img alt="tests" src="https://github.com/nhyft20/geohazloc/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="PyTorch (optional)" src="https://img.shields.io/badge/PyTorch-optional-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Hugging Face GLiNER (optional)" src="https://img.shields.io/badge/GLiNER-optional-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Google Colab GPU" src="https://img.shields.io/badge/Colab-GPU%20ready-F9AB00?logo=googlecolab&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
  <img alt="Data: GeoNames CC BY 4.0" src="https://img.shields.io/badge/data-GeoNames%20CC%20BY%204.0-blue">
</p>

# GeoHazLoc: Tracing Geological Hazard Study Locations in Scopus Metadata

**Turn a pile of Scopus metadata into a table of places and coordinates.**

GeoHazLoc reads the title, abstract and author keywords of each paper in a Scopus export, finds the place names in them
(provinces, regencies, cities, volcanoes, rivers, islands, seas, explicit `0.20°S, 100.32°E` coordinates, ...),
and resolves each name to a [GeoNames](https://www.geonames.org/) record with latitude and longitude, a confidence score and a
`keep_for_map` flag. It is tuned for Indonesian studies (English abstracts that use Indonesian place names, "Kabupaten X" / "X Regency",
"Gunung Merapi" / "Mount Merapi", ...) but works for any country covered by the gazetteer you build.

It is useful when you have **thousands of Scopus records** and want to know *where* the research happened: maps of publication
density, study-area coverage per province, hazard-vs-research gaps, and so on. The main use case is geological hazard research (earthquakes, volcanic eruptions, tsunamis, landslides): which hazard zones are studied a lot, and which hardly at all. The same engine can later be extended to other
bibliographic sources.

- Context-based disambiguation: "Merapi" resolves to the volcano, not a village; "Toba" to the lake, not a city in Japan.
- Foreign places are recognised and are *not* forced onto an Indonesian namesake ("Sendai", "Amsterdam").
- Countries, seas and oceans are kept but flagged `granularity = broad` and are not mapped.
- Publisher copyright lines ("© Elsevier, Amsterdam") are removed before parsing.
- Optional GLiNER named-entity recognition, which can run on a free Google Colab GPU.
- Everything that is rejected can be written to a `_dropped.csv` file together with the reason.

## Install

Requires Python 3.9 or newer.

```bash
pip install git+https://github.com/nhyft20/geohazloc.git
```

With the optional NER extra (GLiNER + PyTorch; only needed if you run GLiNER on your own machine):

```bash
pip install "geohazloc[ner] @ git+https://github.com/nhyft20/geohazloc.git"
```

From a clone (for development and tests):

```bash
git clone https://github.com/nhyft20/geohazloc.git
cd geohazloc
pip install -e ".[dev]"
pytest
```

## Quick start

**1. Build the gazetteer once** (about 1 minute, ~60 MB; downloads GeoNames for Indonesia and all world cities above 15,000 people):

```bash
geohazloc build-gazetteer
# other countries too:  geohazloc build-gazetteer --countries ID MY SG
```

It is stored in `~/.geosense/` (change with the `GEOSENSE_HOME` or `GEOSENSE_GAZETTEER` environment variables).

**2. Try the built-in test sentences and the example file:**

```bash
geohazloc selftest
geohazloc parse --input examples/sample_scopus.csv --out sample_entities.csv --save-dropped
```

**3. Run it on your own Scopus export.** In Scopus choose *Export > CSV* and include at least `EID`, `Year`, `Title`, `Abstract`
and `Author Keywords`:

```bash
geohazloc parse --input scopus.csv --out entities.csv --save-dropped
```

Several files can be given after `--input`; `.xlsx` is accepted too. Other column names:
`--id-col`, `--year-col`, `--text-cols Title Abstract "Author Keywords"`, `--extra-cols` (columns copied to the output),
`--context-cols` (columns put in front of the text, e.g. a known province). If the input has no `EID` column, document ids are generated.

### From Python

```python
import pandas as pd
from geosense import geoparse

df = pd.read_csv("scopus.csv", encoding="utf-8-sig")
entities = geoparse(df)                                    # one row per place mention
mapped = entities[entities["keep_for_map"].astype(str).str.lower() == "true"]
mapped.to_csv("entities_mapped.csv", index=False)
```

`examples/quickstart.py` is a runnable version of this.

## Output columns

One row per place mention per document.

| Column | Meaning |
|---|---|
| `EID`, `Year` | document id and publication year from the input |
| `mention` | the text as written in the document |
| `name`, `geonameid` | the GeoNames record the mention was resolved to |
| `latitude`, `longitude` | coordinates of that record, or the coordinates written in the text |
| `feature_class`, `feature_code` | GeoNames feature type (e.g. `ADM1`, `VLC`, `STM`) |
| `country_code`, `admin1_code` ... `admin4_code`, `population` | GeoNames attributes |
| `granularity` | `province`, `regency_city`, `district`, `village`, `natural_feature`, `point`, `other` or `broad` (country, sea, ocean, continent) |
| `n_candidates` | how many GeoNames records share this name |
| `score`, `confidence` | ranking score and a 0-1 confidence |
| `keep_for_map` | `True` when `confidence >= 0.5` and `granularity != broad`: the rows to plot |
| `cue`, `reasons`, `method` | what supported the decision (cue word, distance to other places in the document, ...) and how the mention was found (`gazetteer`, `text_coords`) |

With `--save-dropped`, `<out>_dropped.csv` lists every rejected mention with the reason, so you can check what was thrown away.
Custom word lists can be supplied with `--reject-list` and `--accept-list` (one alias per line).

## Optional: GLiNER on a Colab GPU

The gazetteer part is fast (a few minutes for ~40,000 abstracts on a laptop CPU). GLiNER adds a language-model check that labels each
mention (river, fault, volcano, person, organisation, ...), which removes names of people/institutions and helps with foreign towns.
It is slow on a CPU, so run it in Google Colab:

```bash
geohazloc parse --input scopus.csv --export-texts texts_for_ner.parquet     # 1. local: export the texts
```

2. Upload `texts_for_ner.parquet` to `MyDrive/geosense/` and run [`notebooks/colab_gliner_spans.py`](notebooks/colab_gliner_spans.py) in Colab
   with a GPU runtime (T4 is enough). It writes `ner_spans.parquet` and can resume after a disconnect.
3. Download `ner_spans.parquet` and run:

```bash
geohazloc parse --input scopus.csv --ner-spans ner_spans.parquet --out entities.csv --save-dropped
```

You can also run GLiNER locally with `--gliner urchade/gliner_multi-v2.1` (needs the `[ner]` extra). Use the **v2.1** model
(Apache-2.0); the older `gliner_multi` model is CC BY-NC.

## Measuring quality

`geohazloc audit sample` draws a random sample of documents, with the output of two runs side by side, into an Excel workbook.
Fill the columns `benar_nama` and `benar_koordinat` with 1 or 0 and run `geohazloc audit score --file <workbook>` to get precision and an
approximate recall. On the author's own audit of Indonesian disaster papers (200 documents) the v2 pipeline reached about 99% precision
and an estimated 77% recall. The packaged gazetteer is rebuilt from GeoNames and is not byte-identical to the one used in that audit
(about 98% of mapped document-location pairs coincide on a 3,000-abstract check), so please audit a sample of your own corpus.

## Known limitations

- Without NER, single-word names that are also ordinary words can be dropped for lack of evidence; add a cue word ("Lombok Island")
  or use GLiNER, or put the name in your `--accept-list`.
- Names that appear inside a longer name (for example "Koro" in "Palu-Koro Fault") can produce a low-confidence false positive. Rows with
  `confidence` between 0.5 and 0.7 deserve a quick manual look.
- The country-level coverage depends on the gazetteer you build; non-Indonesian places are limited to cities above 15,000 inhabitants unless
  you pass more `--countries`.

## Data and licences

- **Code:** MIT, see [LICENSE](LICENSE).
- **GeoNames** data are CC BY 4.0. Credit [GeoNames](https://www.geonames.org/) when you publish results. The gazetteer is downloaded on your machine and is not part of this repository.
- **Scopus** metadata and abstracts are subject to Elsevier's terms and must not be redistributed. Do not commit your Scopus export or
  outputs that contain abstract text; share EIDs and coordinates instead. The `.gitignore` of this repository already excludes them.
  `examples/sample_scopus.csv` is synthetic.
- **GLiNER** models are downloaded from Hugging Face; check the licence of the model you use (`urchade/gliner_multi-v2.1`: Apache-2.0).

## Cite

If this software helps your research, please cite it (see [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button).

## Roadmap

Other bibliographic sources (OpenAlex, Web of Science, Dimensions), more languages, a map/dashboard example, and a PyPI release.
Issues and pull requests are welcome.

Indonesian version: [README.id.md](README.id.md).
