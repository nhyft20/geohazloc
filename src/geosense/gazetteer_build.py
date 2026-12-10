# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""
Build the GeoSense gazetteer from the public GeoNames dumps (https://download.geonames.org/export/dump/).

    geosense build-gazetteer                       # Indonesia + world cities (>15,000 people)
    geosense build-gazetteer --countries ID MY SG  # full coverage of several countries

The result is one tab-separated file in the standard GeoNames layout (19 columns, no header).
It contains

  * every GeoNames record of the chosen countries (``<CC>.zip``),
  * world cities with more than 15,000 inhabitants (``cities15000.zip``), so that foreign
    place names in an abstract can be recognised and not forced onto an Indonesian namesake,
  * the countries (``data/countries.tsv``) and seas / oceans / continents (``data/extras.tsv``)
    shipped with this package,
  * generated aliases for Indonesian names, because abstracts are written in English and often drop
    the administrative prefix: "Kabupaten Aceh Besar" -> "Aceh Besar" / "Aceh Besar Regency",
    "Selat Malaka" -> "Malaka Strait", "Jawa Barat" -> "West Java".

GeoNames data are licensed CC BY 4.0: credit GeoNames when you publish results.
"""
from __future__ import annotations

import csv
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .paths import default_gazetteer_path

BASE_URL = "https://download.geonames.org/export/dump/"
DATA_DIR = Path(__file__).resolve().parent / "data"
COLS = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude", "fclass", "fcode",
        "cc", "cc2", "admin1", "admin2", "admin3", "admin4", "population", "elevation", "dem", "tz", "mod"]

# Indonesian direction word -> English
DIRS = {"utara": "North", "selatan": "South", "timur": "East", "barat": "West", "tengah": "Central",
        "pusat": "Central", "tenggara": "Southeast", "barat daya": "Southwest",
        "barat laut": "Northwest", "timur laut": "Northeast"}
# administrative prefix -> English type word ("Kabupaten Aceh Besar" -> "Aceh Besar Regency")
ADMIN_PREFIX = {"kabupaten": "Regency", "kota": "City", "provinsi": "Province", "propinsi": "Province",
                "kecamatan": "District", "kelurahan": "Village", "desa": "Village", "nagari": "Village"}
# geographic type word -> (English word, English forms)  ("Selat Malaka" -> "Malaka Strait", "Strait of Malaka")
TYPE_WORDS = {"selat": ("Strait", ("{b} Strait", "Strait of {b}")), "teluk": ("Bay", ("{b} Bay", "Bay of {b}")),
              "danau": ("Lake", ("Lake {b}", "{b} Lake")), "pulau": ("Island", ("{b} Island",)),
              "kepulauan": ("Islands", ("{b} Islands",)), "gunung": ("Mount", ("Mount {b}",)),
              "sungai": ("River", ("{b} River",)), "kali": ("River", ("{b} River",)),
              "laut": ("Sea", ("{b} Sea",)), "tanjung": ("Cape", ("Cape {b}",)),
              "bukit": ("Hill", ("{b} Hill",)), "waduk": ("Reservoir", ("{b} Reservoir",))}
SPELLING = {"jawa": "Java", "djawa": "Java", "sumatera": "Sumatra", "sumatra": "Sumatra"}
# a few well-known names that GeoNames only knows under another primary name
MANUAL_ALIASES = {"1624114": ["Nusa Tenggara", "Nusatenggara", "Nusa Tenggara Islands"],      # Lesser Sunda Islands
                  "1214593": ["Malacca Strait", "Strait of Malacca", "Malaka Strait"]}          # Selat Malaka


def _download(url: str, dest: Path) -> None:
    print(f"[download] {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "geosense-id (+https://github.com/)"})
    t0, got = time.time(), 0
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  {got / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print(f"\r  {got / 1e6:6.1f} MB in {time.time() - t0:.0f} s          ", flush=True)


def _read_zip(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as fh:
            return pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"), sep="\t", header=None, names=COLS,
                               dtype=str, quoting=csv.QUOTE_NONE, na_filter=False, on_bad_lines="skip")


def _read_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=COLS, dtype=str, quoting=csv.QUOTE_NONE,
                     na_filter=False, encoding="utf-8")
    return df.fillna("")


def _strip_prefix(toks):
    """Remove a leading administrative prefix. Returns (rest_tokens, english_suffix_or_None)."""
    low = [t.lower() for t in toks]
    if low[:2] == ["daerah", "istimewa"]:
        return toks[2:], "Province"
    if low[:3] == ["daerah", "khusus", "ibukota"]:
        return toks[3:], "Province"
    if low[:2] == ["kota", "administrasi"]:
        return toks[2:], "City"
    if low[0] in ADMIN_PREFIX:
        return toks[1:], ADMIN_PREFIX[low[0]]
    return toks, None


def indonesian_aliases(name: str) -> set[str]:
    """English / short aliases of one Indonesian name.

    'Kabupaten Aceh Timur' -> 'Aceh Timur', 'Aceh Timur Regency', 'Regency Aceh Timur', 'East Aceh', 'East Aceh Regency'
    'Selat Malaka'         -> 'Malaka Strait', 'Strait of Malaka'
    'Jawa Barat'           -> 'West Java', 'West Jawa'
    """
    toks = name.replace(",", " ").split()
    if len(toks) < 2 and not (toks and toks[0].lower() in TYPE_WORDS):
        return set()
    if len(toks) >= 2 and toks[0].lower() == "daerah" and toks[1].lower() == "tingkat":
        return set()
    out: set[str] = set()
    rest, suffix = _strip_prefix(toks)
    if suffix:
        if not rest:
            return set()
        base = " ".join(rest)
        out |= {base, f"{base} {suffix}", f"{suffix} {base}"}
    else:
        base = " ".join(rest)
        if len(rest) >= 2 and rest[0].lower() in TYPE_WORDS:
            core = " ".join(rest[1:])
            out |= {f.format(b=core) for f in TYPE_WORDS[rest[0].lower()][1]}
    # compass words: "Aceh Timur" -> "East Aceh"
    rt = rest
    for n in (2, 1):                                    # "barat daya" before "barat"
        tail = " ".join(rt[-n:]).lower()
        if len(rt) > n and tail in DIRS:
            direction, core = DIRS[tail], rt[:-n]
            core_s = " ".join(core)
            forms = {f"{direction} {core_s}"}
            eng = " ".join(SPELLING.get(t.lower(), t) for t in core)
            if eng != core_s:
                forms.add(f"{direction} {eng}")
            out |= forms
            if suffix:
                out |= {f"{f} {suffix}" for f in forms}
            break
    out.discard(name)
    return out


def add_indonesian_aliases(df: pd.DataFrame) -> pd.DataFrame:
    sel = df.index[df["cc"] == "ID"]
    names, asc, alt = df["name"].to_dict(), df["asciiname"].to_dict(), df["alternatenames"].to_dict()
    n_new = n_rec = 0
    for i in sel:
        existing = [a for a in alt[i].split(",") if a]
        have = {a.lower() for a in existing} | {names[i].lower(), asc[i].lower()}
        new: set[str] = set()
        for src in {names[i], asc[i], *existing}:
            new |= indonesian_aliases(src)
        new = {a for a in new if len(a) >= 4 and a.lower() not in have}
        if new:
            alt[i] = ",".join(existing + sorted(new))
            n_new += len(new)
            n_rec += 1
    for gid, extra in MANUAL_ALIASES.items():
        hit = df.index[df["geonameid"] == gid]
        for i in hit:
            alt[i] = ",".join([a for a in alt[i].split(",") if a] + extra)
    df["alternatenames"] = pd.Series(alt)
    print(f"[aliases] {n_new:,} aliases added to {n_rec:,} Indonesian records "
          f"(prefix-free names, English type words, compass words)", flush=True)
    return df


def build(out: Path | None = None, countries=("ID",), world_cities: bool = True,
          indonesian_aliases: bool = True, workdir: Path | None = None, keep_downloads: bool = False) -> Path:
    out = Path(out) if out else default_gazetteer_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(workdir) if workdir else out.parent / "downloads"
    work.mkdir(parents=True, exist_ok=True)
    countries = [c.upper() for c in countries]

    parts, used = [], []
    for cc in countries:
        z = work / f"{cc}.zip"
        if not z.exists():
            _download(f"{BASE_URL}{cc}.zip", z)
        used.append(z)
        parts.append(_read_zip(z, f"{cc}.txt"))
        print(f"[read] {cc}: {len(parts[-1]):,} records", flush=True)
    if world_cities:
        z = work / "cities15000.zip"
        if not z.exists():
            _download(f"{BASE_URL}cities15000.zip", z)
        used.append(z)
        cities = _read_zip(z, "cities15000.txt")
        cities = cities[~cities["cc"].isin(countries)]
        parts.append(cities)
        print(f"[read] world cities (>15,000 people): {len(cities):,} records outside {countries}", flush=True)
    for fn in ("countries.tsv", "extras.tsv"):
        parts.append(_read_tsv(DATA_DIR / fn))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("geonameid").reset_index(drop=True)
    if indonesian_aliases:
        df = add_indonesian_aliases(df)
    df = df[COLS]
    df.to_csv(out, sep="\t", header=False, index=False, quoting=csv.QUOTE_NONE, quotechar="\x01", encoding="utf-8")
    if not keep_downloads:
        for z in used:
            z.unlink(missing_ok=True)
        try:
            work.rmdir()
        except OSError:
            pass
    print(f"[done] {len(df):,} records -> {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)
    return out


def add_arguments(ap) -> None:
    ap.add_argument("--out", default="", help=f"output TSV (default: {default_gazetteer_path()})")
    ap.add_argument("--countries", nargs="+", default=["ID"], help="ISO country codes with full coverage (default: ID)")
    ap.add_argument("--no-world-cities", action="store_true", help="skip cities15000 (foreign places will not be recognised)")
    ap.add_argument("--no-aliases", action="store_true", help="do not add generated Indonesian/English aliases")
    ap.add_argument("--keep-downloads", action="store_true", help="keep the downloaded GeoNames zip files")


def run(a) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    build(a.out or None, a.countries, not a.no_world_cities, not a.no_aliases,
          keep_downloads=a.keep_downloads)
