# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""
GeoSense ID - geoparser
=======================
Extract place names + coordinates from free text (title / abstract / keywords of Scopus
exports and similar bibliographic metadata) with an offline gazetteer (GeoNames) and
context-based disambiguation.

How it works (short version)
  1. Every gazetteer candidate of an alias is kept (the old v1 kept only one per alias).
  2. A candidate is chosen by a score: feature type (island / mountain / river / regency /
     village ...), cue words ("Mount", "River", "Regency", "Fault" ...), population and the
     abstract context (distance to unambiguous places, same province).
  3. Village-level names are only accepted when the context supports them.
  4. Explicit coordinates in the text (e.g. "0.20 deg S, 100.32 deg E") are extracted and
     used as anchors.
  5. Audit columns: geonameid, original mention, confidence, reasons, number of candidates.
  6. Optional: GLiNER zero-shot NER as an extra verifier (--gliner, or GPU spans from Colab
     through --ner-spans).

Command line (after ``pip install geosense-id``)
  geosense build-gazetteer
  geosense selftest
  geosense parse --input scopus.csv --out geosense_entities.csv --save-dropped

Python
  from geosense import geoparse
  entities = geoparse(df)            # df = pandas DataFrame read from a Scopus CSV export
"""
from __future__ import annotations

import argparse
import csv
import math
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import cache_dir, default_gazetteer_path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"                 # reject_list.txt, accept_list.txt, countries.tsv, extras.tsv
CFG_DIR = DATA_DIR                       # kept for backwards compatibility with the v2 script
DEF_GAZ = default_gazetteer_path()       # ~/.geosense/gazetteer/geosense_gazetteer.tsv (or $GEOSENSE_GAZETTEER)
CACHE_DIR = cache_dir()                  # ~/.geosense/cache (alias index pickles)

# ----------------------------------------------------------------------------------
# Parameter yang boleh Anda tuning
# ----------------------------------------------------------------------------------
MAX_NGRAM = 6                 # panjang alias maksimum (jumlah kata)
POP_WEIGHT, POP_CAP = 0.35, 1.6
FOREIGN_SMALL_PENALTY = 3.0   # kota/desa kecil di luar Indonesia (Toba di Jepang, Bali di Kamerun) kalah dari padanan Indonesia
ID_BONUS = 2.0                # korpus Anda berfokus Indonesia (0.6 terlalu lemah: 'Bali' kalah oleh Bali di Kamerun)
CUE_BONUS = 3.0               # bonus bila kata penanda cocok dengan tipe fitur
CTX_WEIGHT = 1.0
ANCHOR_MARGIN = 2.0           # mention dianggap "jangkar" bila unik atau margin skor >= ini
WEAK_SUPPORT_KM = 300         # desa/dusun harus berada <= jarak ini dari jangkar
FAR_PENALTY_KM = 1500         # kandidat sangat jauh dari pusat jangkar -> penalti
ID_BBOX = (-11.5, 6.5, 94.5, 141.5)  # lat_min, lat_max, lon_min, lon_max

# ----------------------------------------------------------------------------------
# Kelompok fitur GeoNames + prior
# ----------------------------------------------------------------------------------
GROUP_OF: dict[str, str] = {}


def _g(group: str, codes: str) -> None:
    for c in codes.split():
        GROUP_OF[c] = group


_g("country", "PCLI PCLD PCLF PCLS PCLIX PCL")   # sovereign states / dependencies (ID.zip lists Indonesia as PCLI)
_g("adm1", "ADM1 ADM1H")
_g("adm2", "ADM2 ADM2H")
_g("adm3", "ADM3 ADM3H")
_g("adm4", "ADM4 ADM4H ADM5")
_g("admd", "ADMD ADMDH")
_g("city", "PPLC PPLA PPLA2")
_g("town", "PPLA3 PPLA4 PPLA5")
_g("village", "PPL PPLX PPLQ PPLL PPLW PPLH PPLF PPLS PPLR PPLG")
_g("island", "ISL ISLS ISLF ISLM ISLT")   # ATOL sengaja dikeluarkan: "Merapi" (atol kecil) mengalahkan Gunung Merapi
_g("volcano", "VLC")
_g("mount", "MT MTS PK PKS HLL HLLS MNT MNTS RDGE RDGB")
_g("river", "STM STMI STMS STMM STMX STMH STMC CNL CNLA DLTA")
_g("water", "BAY BAYS GULF STRT CHNM CHN LK LKS LKI LGN RSV INLT COVE")
_g("sea", "SEA")
_g("ocean", "OCN")
_g("continent", "CONT")

BASE = {"country": 6.5, "adm1": 6.0, "city": 5.5, "adm2": 5.0, "island": 5.0, "volcano": 4.2,
        "sea": 4.5, "ocean": 4.5, "continent": 4.5, "mount": 3.3, "water": 3.2, "town": 3.0,
        "adm3": 3.0, "river": 3.0, "admd": 2.0, "village": 1.4, "adm4": 1.0, "other": 0.8}
BROAD = {"country", "continent", "ocean", "sea"}
# kode fitur GeoNames yang BUKAN lokasi studi (institusi/bangunan/akomodasi) -> tidak pernah jadi kandidat
BAD_FCODES = {"UNIV", "SCH", "SCHC", "SCHA", "SCHN", "BLDG", "GHSE", "HTL", "HSP", "HSPC", "HSPD", "SALT",
              "MUS", "OFC", "LIBR", "BANK", "CH", "MSQE", "TMPL", "THTR", "MALL", "MKT", "RSTN", "RSTNQ"}
WEAK = {"village", "adm4", "other"}
# radius (km) agar mention dianggap "didukung konteks"; fitur besar boleh lebih jauh dari jangkar
SUPPORT_KM = {"adm1": 600, "island": 600, "sea": 600, "adm2": 300, "city": 300, "volcano": 300,
              "mount": 300, "river": 300, "water": 300, "adm3": 200, "town": 200, "admd": 200,
              "village": 150, "adm4": 150, "other": 150}
GRANULARITY = {"country": "broad", "continent": "broad", "ocean": "broad", "sea": "broad",
               "adm1": "province", "adm2": "regency_city", "city": "regency_city",
               "adm3": "district", "town": "district", "adm4": "village", "village": "village",
               "admd": "district", "island": "natural_feature", "volcano": "natural_feature",
               "mount": "natural_feature", "river": "natural_feature", "water": "natural_feature",
               "other": "other"}

# kata penanda tipe fitur (kata tepat sebelum / sesudah nama)
CUE_BEFORE = {"mount": "mount", "mt": "mount", "gunung": "mount", "gn": "mount",
              "sungai": "river", "kali": "river", "pulau": "island", "island": "island",
              "kota": "city", "city": "city", "kabupaten": "adm2", "kab": "adm2",
              "regency": "adm2", "provinsi": "adm1", "province": "adm1",
              "kecamatan": "adm3", "kec": "adm3", "district": "adm3", "subdistrict": "adm3",
              "desa": "adm4", "kelurahan": "adm4", "village": "adm4", "kampung": "adm4",
              "teluk": "water", "selat": "water", "danau": "water", "lake": "water",
              "sesar": "fault"}
CUE_AFTER = {"volcano": "mount", "mountain": "mount", "peak": "mount", "river": "river",
             "basin": "river", "watershed": "river", "delta": "river", "island": "island",
             "islands": "island", "archipelago": "island", "city": "city", "regency": "adm2",
             "district": "adm3", "subdistrict": "adm3", "village": "adm4", "province": "adm1",
             "bay": "water", "gulf": "water", "strait": "water", "sea": "water", "lake": "water",
             "fault": "fault", "faults": "fault", "sesar": "fault"}
CUE_GROUPS = {"mount": {"volcano", "mount"}, "river": {"river"}, "island": {"island"},
              "city": {"city", "adm2", "town"}, "adm2": {"adm2", "city"}, "adm1": {"adm1"},
              "adm3": {"adm3", "town"}, "adm4": {"adm4", "village"}, "water": {"water", "sea"},
              "fault": {"river", "mount", "adm3", "town"}}
LABEL_TO_CUE = {"volcano": "mount", "mountain": "mount", "river": "river", "island": "island",
                "regency": "adm2", "city": "city", "province": "adm1", "district": "adm3",
                "village": "adm4", "fault": "fault", "sea": "water", "bay": "water", "lake": "water"}
NER_LABELS = ["province", "regency", "city", "district", "village", "volcano", "mountain",
              "river", "island", "fault", "sea", "bay", "lake", "country", "organization", "person"]
NER_NEG = {"organization", "person"}   # label "pembuang": mention yang tumpang-tindih dengan ini bukan tempat
NER_MIN = 0.5    # skor minimum span lokasi GLiNER agar dihitung sebagai dukungan
# kata generik yang boleh ada di span NER selain nama itu sendiri ("Semeru Volcano" mendukung "Semeru",
# tetapi "Tuban Karst Area" TIDAK mendukung "Karst", "Mahakam Delta" TIDAK mendukung "Delta")
SPAN_GENERIC = {"the", "of", "s", "area", "region", "zone", "complex", "volcano", "volcanic", "mountain",
                "mount", "mt", "gunung", "gn", "island", "islands", "pulau", "sea", "bay", "gulf", "strait",
                "selat", "teluk", "lake", "danau", "river", "sungai", "kali", "basin", "watershed", "fault",
                "sesar", "province", "provinsi", "regency", "kabupaten", "kab", "city", "kota", "district",
                "kecamatan", "village", "desa", "peninsula", "archipelago"}
# varian nama yang dicoba bila penanda (kata/NER) menunjuk tipe fitur tertentu
CUE_VARIANTS = {"mount": ["gunung {}", "mount {}", "mt {}", "{} volcano", "{} mountain"],
                "river": ["sungai {}", "kali {}", "{} river"],
                "island": ["pulau {}", "{} island", "{} islands"],
                "water": ["{} sea", "{} bay", "teluk {}", "danau {}", "lake {}", "{} strait", "selat {}"]}
# nama institusi ("Universitas Gadjah Mada", "Bandung Institute of Technology", "Bank Indonesia") bukan lokasi
ORG_BEFORE = {"university", "universitas", "universiti", "institut", "institute", "politeknik", "polytechnic",
              "bank", "fakultas", "faculty", "ministry", "kementerian", "yayasan", "pt", "cv"}
ORG_AFTER = {"university", "universitas", "universiti", "institut", "institute", "politeknik", "polytechnic",
             "fakultas", "faculty"}

GID = {name: i for i, name in enumerate(BASE)}
BROAD_CODES = [GID[x] for x in BROAD]
CUE_NAMES = CUE_GROUPS
CUE_CODES = {k: [GID[x] for x in v] for k, v in CUE_GROUPS.items()}

COMMON_FALLBACK = {"baru", "lama", "besar", "kecil", "tengah", "atas", "bawah", "sari", "jaya",
                   "maju", "makmur", "sejahtera", "harapan", "indah", "sentosa", "mulya", "mulia",
                   "rejo", "sukses", "damai", "subur", "tani", "karya", "mandiri", "bersama",
                   "lestari", "sumber", "tunas", "bukit", "lembah"}
try:  # opsional: pip install wordfreq
    from wordfreq import zipf_frequency
except Exception:  # pragma: no cover
    zipf_frequency = None

TOK = re.compile(r"[^\W_]+", re.UNICODE)


def norm_key(s: str) -> str:
    return " ".join(TOK.findall(str(s).lower()))


# baris hak cipta penerbit ("© 2004 Elsevier Science B.V., Amsterdam.", "licensee MDPI, Basel, Switzerland.")
# bukan lokasi studi. Dikosongkan dengan spasi sepanjang aslinya agar offset span NER tetap cocok.
COPYRIGHT_RE = re.compile(r"(?:©|\(c\)\s*\d{4}|copyright\s*(?:©|\(c\))?\s*\d{4}).{0,250}?"
                          r"(?:all rights reserved\.?|switzerland\.?|\.(?=\s|$)|$)", re.I | re.S)


def blank_copyright(text: str) -> str:
    return COPYRIGHT_RE.sub(lambda m: " " * len(m.group()), text)


def ner_match(ner_spans, text, s, e, key):
    """Kembalikan (label_lokasi, veto). Span lokasi hanya mendukung mention bila skornya >= NER_MIN
    DAN inti span (tanpa kata generik) sama dengan inti mention. Span person/organization >= 0.6
    yang menutup mention menjadi veto, kecuali ada span lokasi yang cocok dengan skor lebih tinggi."""
    core_key = [t for t in key.split() if t not in SPAN_GENERIC]
    pos, neg = None, None
    for (a, b, lab, sc) in ner_spans:
        if not (a < e and b > s):
            continue
        if lab in NER_NEG:
            # nama tempat di UJUNG nama organisasi ("Dr. Soetomo Hospital Surabaya", "Politeknik Negeri
            # Batam") biasanya memang lokasinya -> bukan veto. Nama orang selalu veto.
            trailing = lab == "organization" and not text[e:b].strip(" .,'’s")
            if sc >= 0.6 and a <= s and b >= e and not trailing and (neg is None or sc > neg[1]):
                neg = (lab, sc)
            continue
        if sc < NER_MIN or not core_key:
            continue
        core_span = [t for t in TOK.findall(text[a:b].lower()) if t not in SPAN_GENERIC]
        if core_span == core_key and (pos is None or sc > pos[1]):
            pos = (lab, sc)
    if neg and (pos is None or neg[1] > pos[1]):
        return None, True
    return (pos[0] if pos else None), False


def org_context(toks, i, L, brk) -> bool:
    """True bila mention toks[i:i+L] adalah bagian nama institusi."""
    if i > 0 and not brk[i]:
        p1 = toks[i - 1][2]
        if p1 in ORG_BEFORE:
            return True
        if p1 in ("of", "for", "dan", "and") and i > 1 and toks[i - 2][2] in ORG_BEFORE:
            return True
    j = i + L
    for k in (j, j + 1):
        if k < len(toks) and not any(brk[j:k + 1]) and toks[k][2] in ORG_AFTER:
            return True
    return False


CORPUS_LC: dict[str, int] = {}   # berapa kali kata muncul dengan huruf kecil di korpus Anda
CORPUS_TOT: dict[str, int] = {}  # total kemunculan (huruf besar + kecil)


def build_corpus_stats(texts, gaz) -> None:
    """Statistik data-driven: kata yang di korpus sering muncul dengan huruf kecil
    ("human", "rate", "part", "mine", ...) hampir pasti kata biasa, bukan nama tempat."""
    singles = {k for k in gaz.index if " " not in k}
    lc, tot = defaultdict(int), defaultdict(int)
    for t in texts:
        for m in TOK.finditer(t):
            w = m.group()
            k = w.lower()
            if k in singles:
                tot[k] += 1
                if w[0].islower():
                    lc[k] += 1
    CORPUS_LC.clear(); CORPUS_LC.update(lc)
    CORPUS_TOT.clear(); CORPUS_TOT.update(tot)


def is_common_word(key: str) -> bool:
    if key in COMMON_FALLBACK:
        return True
    lc = CORPUS_LC.get(key, 0)
    if lc >= 3 and lc / max(1, CORPUS_TOT.get(key, 0)) >= 0.3:
        return True
    if zipf_frequency is None or " " in key:
        return False
    return max(zipf_frequency(key, "en"), zipf_frequency(key, "id")) >= 3.4


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742.0 * np.arcsin(np.sqrt(a))


def read_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(norm_key(line))
    return out


# ----------------------------------------------------------------------------------
# Gazetteer + indeks alias
# ----------------------------------------------------------------------------------
GAZ_COLS = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude",
            "fclass", "fcode", "cc", "cc2", "admin1", "admin2", "admin3", "admin4", "population"]


class Gazetteer:
    def __init__(self, path: Path, rebuild: bool = False):
        path = Path(path)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = f"{path.stat().st_size}_{int(path.stat().st_mtime)}"
        cache = CACHE_DIR / f"alias_index_{stamp}.pkl"
        t0 = time.time()
        print(f"[gazetteer] membaca {path.name} ...", flush=True)
        df = pd.read_csv(path, sep="\t", header=None, usecols=range(15), names=GAZ_COLS,
                         dtype=str, quoting=csv.QUOTE_NONE, na_filter=False,
                         on_bad_lines="skip", encoding="utf-8")
        df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
        df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        pop = pd.to_numeric(df["population"], errors="coerce").fillna(0).clip(lower=0)

        grp = df["fcode"].map(GROUP_OF).fillna("other")
        # Negara: record ADM1 tanpa kode negara. Di gazetteer gabungan, negara yang sama (mis. Republic of
        # Indonesia, 1643084) muncul DUA kali: sekali tanpa cc, sekali dengan cc=ID -> yang kedua dulu
        # dianggap "provinsi". Sekarang semua record ber-geonameid negara dikelompokkan sebagai country.
        country_ids = set(df.loc[(df["fcode"] == "ADM1") & (df["cc"] == ""), "geonameid"])
        grp[df["geonameid"].isin(country_ids) & (df["fcode"] == "ADM1")] = "country"
        grp[df["fcode"].isin(["ZN", "ZNB"])] = "continent"   # blok antarnegara (ASEAN dst.), bukan lokasi titik
        self.df = df
        self.bad = df["fcode"].isin(BAD_FCODES).to_numpy()
        self.pop = pop.to_numpy()
        self.group = grp.to_numpy()
        self.gcode = grp.map(GID).to_numpy()
        base = grp.map(BASE).to_numpy(dtype=np.float32)
        base += np.minimum(POP_CAP, POP_WEIGHT * np.log10(1 + pop.to_numpy())).astype(np.float32)
        base += np.where(df["cc"].to_numpy() == "ID", ID_BONUS, 0.0).astype(np.float32)
        foreign_small = ((df["cc"].to_numpy() != "ID") & (df["cc"].to_numpy() != "")
                         & (pop.to_numpy() < 500000)
                         & ~grp.isin(["adm1", "country", "continent", "ocean", "sea", "island"]).to_numpy())
        base -= np.where(foreign_small, FOREIGN_SMALL_PENALTY, 0.0).astype(np.float32)
        self.base = base
        self.lat = df["lat"].to_numpy(dtype=np.float64)
        self.lon = df["lon"].to_numpy(dtype=np.float64)
        a1 = df["admin1"].to_numpy()
        self.adm1key = np.where((a1 == "") | (a1 == "00") | (a1 == "0"), "",
                                df["cc"].to_numpy() + ":" + a1)

        if cache.exists() and not rebuild:
            with open(cache, "rb") as f:
                self.index = pickle.load(f)
            print(f"[gazetteer] indeks alias dimuat dari cache ({len(self.index):,} alias)", flush=True)
        else:
            print("[gazetteer] membangun indeks alias (sekali saja, ~1-2 menit) ...", flush=True)
            idx: dict[str, list[int]] = defaultdict(list)
            names, asc, alt = df["name"].to_numpy(), df["asciiname"].to_numpy(), df["alternatenames"].to_numpy()
            for i in range(len(df)):
                seen = set()
                for a in (names[i], asc[i], *alt[i].split(",")):
                    k = norm_key(a)
                    if len(k) < 4 or k in seen or k.replace(" ", "").isdigit():
                        continue
                    seen.add(k)
                    idx[k].append(i)
            self.index = dict(idx)
            with open(cache, "wb") as f:
                pickle.dump(self.index, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.first_tokens = {k.split(" ", 1)[0] for k in self.index}
        print(f"[gazetteer] {len(df):,} record, {len(self.index):,} alias, {time.time() - t0:.0f} detik", flush=True)

    def record(self, i: int) -> dict:
        r = self.df.iloc[i]
        return {"geonameid": r["geonameid"], "name": r["name"], "latitude": r["lat"],
                "longitude": r["lon"], "feature_class": r["fclass"], "feature_code": r["fcode"],
                "country_code": r["cc"], "admin1_code": r["admin1"], "admin2_code": r["admin2"],
                "admin3_code": r["admin3"], "admin4_code": r["admin4"], "population": r["population"]}


# ----------------------------------------------------------------------------------
# Koordinat eksplisit di dalam teks
# ----------------------------------------------------------------------------------
_DEG = r"(?:°|º|˚|\ufffd|deg\.?|degrees?)"
_HEM_TOKEN = re.compile(
    r"(?P<deg>\d{1,3}(?:[.,]\d+)?)\s*(?P<dm>" + _DEG + r")?\s*"
    r"(?:(?P<min>\d{1,2}(?:[.,]\d+)?)\s*(?:['′’]|min)\s*)?"
    r"(?:(?P<sec>\d{1,2}(?:[.,]\d+)?)\s*(?:\"|″|”|''|’’|sec)\s*)?"
    r"(?P<hem>[NSEW])\b")
_LATLON_WORDS = re.compile(
    r"lat(?:itude)?\.?\s*(?:of|[:=])?\s*(?P<lat>-?\d{1,2}\.\d+)\D{1,25}?"
    r"lon(?:g|gitude)?\.?\s*(?:of|[:=])?\s*(?P<lon>-?\d{1,3}\.\d+)", re.I)
_DEC_PAIR = re.compile(r"\(?\s*(?P<lat>-?\d{1,2}\.\d{2,})\s*[,;]\s*(?P<lon>-?\d{2,3}\.\d{2,})\s*\)?")


def _tok_value(m) -> float:
    v = float(m.group("deg").replace(",", "."))
    if m.group("min"):
        v += float(m.group("min").replace(",", ".")) / 60.0
    if m.group("sec"):
        v += float(m.group("sec").replace(",", ".")) / 3600.0
    return -v if m.group("hem") in "SW" else v


def extract_text_coords(text: str) -> list[tuple[float, float, float, str]]:
    """Kembalikan [(lat, lon, confidence, potongan_teks)]."""
    t = text.replace("\u2212", "-")
    out: list[tuple[float, float, float, str]] = []
    toks = []
    for m in _HEM_TOKEN.finditer(t):
        dec2 = "." in m.group("deg") and len(m.group("deg").split(".")[-1]) >= 2
        if not (m.group("dm") or m.group("min") or dec2):
            continue  # tanpa tanda derajat: abaikan (hindari "5 N", "10 S")
        toks.append((m.start(), m.end(), m.group("hem"), _tok_value(m)))
    for a, b in zip(toks, toks[1:]):
        if a[2] in "NS" and b[2] in "EW" or a[2] in "EW" and b[2] in "NS":
            gap = t[a[1]:b[0]]
            if len(gap) <= 25 and not re.search(r"[.;]\s+[A-Z]", gap):
                lat, lon = (a[3], b[3]) if a[2] in "NS" else (b[3], a[3])
                if abs(lat) <= 90 and abs(lon) <= 180:
                    out.append((lat, lon, 0.95, t[a[0]:b[1]]))
    for m in _LATLON_WORDS.finditer(t):
        lat, lon = float(m.group("lat")), float(m.group("lon"))
        if abs(lat) <= 90 and abs(lon) <= 180:
            out.append((lat, lon, 0.9, m.group(0)))
    for m in _DEC_PAIR.finditer(t):
        lat, lon = float(m.group("lat")), float(m.group("lon"))
        if ID_BBOX[0] <= lat <= ID_BBOX[1] and ID_BBOX[2] <= lon <= ID_BBOX[3]:
            out.append((lat, lon, 0.6, m.group(0)))
    uniq, seen = [], set()
    for lat, lon, c, s in out:
        k = (round(lat, 2), round(lon, 2))
        if k not in seen:
            seen.add(k)
            uniq.append((lat, lon, c, s))
    return uniq


# ----------------------------------------------------------------------------------
# NER opsional (GLiNER)
# ----------------------------------------------------------------------------------
def chunk_text(text: str, size: int = 1000):
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("; ", start, end))
            if cut > start + 200:
                end = cut + 1
        out.append((start, text[start:end]))
        start = end
    return out


class NerHelper:
    """pip install gliner  -> model zero-shot untuk label lokasi (mis. urchade/gliner_multi-v2.1)."""

    def __init__(self, model_name: str, threshold: float = 0.5):
        from gliner import GLiNER  # impor malas: hanya bila --gliner dipakai
        self.model = GLiNER.from_pretrained(model_name)
        self.th = threshold

    def __call__(self, text: str):
        spans = []
        for off, chunk in chunk_text(text):
            for e in self.model.predict_entities(chunk, NER_LABELS, threshold=self.th):
                spans.append((off + e["start"], off + e["end"], e["label"], float(e["score"])))
        return spans


class CachedNer:
    """Span GLiNER yang sudah dihitung di Colab (GPU): file CSV/parquet kolom EID,start,end,label,score.
    Offset karakter mengacu ke teks yang dibangun build_text() (sama persis dengan --export-texts)."""

    def __init__(self, path: str, min_score: float = 0.5):
        p = Path(path)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"EID": str})
        self.by_eid: dict = defaultdict(list)
        df = df[df["score"] >= min_score]
        for e, a, b, lab, sc in zip(df["EID"], df["start"], df["end"], df["label"], df["score"]):
            self.by_eid[e].append((int(a), int(b), str(lab), float(sc)))
        self.cur = None
        print(f"[ner-cache] {len(df):,} span untuk {len(self.by_eid):,} dokumen", flush=True)

    def set(self, eid):
        self.cur = eid

    def __call__(self, text: str):
        return self.by_eid.get(self.cur, [])


def build_text(row, ctxc, cols) -> str:
    parts = [str(row[c]) for c in ctxc + cols if isinstance(row[c], str) and row[c].strip()]
    return ". ".join(parts)


# ----------------------------------------------------------------------------------
# Parser utama
# ----------------------------------------------------------------------------------
class GeoParser:
    def __init__(self, gaz: Gazetteer, reject: set[str], accept: set[str], ner=None):
        self.gaz, self.reject, self.accept, self.ner = gaz, reject, accept, ner

    # -- filter leksikal -----------------------------------------------------------
    def lex_ok(self, key, L, span, text, start, allcaps_text, cands) -> bool:
        if key in self.reject and key not in self.accept:
            return False
        first = span[0][3]
        if L == 1:
            if not first[0].isupper():
                return False
            if len(first) > 1 and first.isupper() and not allcaps_text:
                return False  # singkatan: BMKG, DEM, GPS ...
            pre = text[:start].rstrip()
            if (not pre or pre[-1] in ".!?:") and is_common_word(key):
                return False
        elif not any(t[3][0].isupper() for t in span):
            if self.gaz.base[cands].max() < 4.0:
                return False  # frasa huruf kecil hanya boleh bila nama "kuat" (provinsi, pulau, dst.)
        return True

    # -- parse satu teks -----------------------------------------------------------
    def parse(self, text: str):
        g = self.gaz
        text = blank_copyright(text or "")
        toks = [(m.start(), m.end(), m.group().lower(), m.group()) for m in TOK.finditer(text)]
        n = len(toks)
        brk = [False] * n
        for i in range(1, n):
            gap = text[toks[i - 1][1]:toks[i][0]]
            if any(ch in ",;:!?()[]\n\r" for ch in gap) or ("." in gap and len(toks[i - 1][2]) > 3):
                brk[i] = True
        letters = sum(ch.isalpha() for ch in text)
        allcaps_text = letters > 0 and sum(ch.isupper() for ch in text) > 0.6 * letters
        ner_spans = self.ner(text) if (self.ner and text.strip()) else []

        pre_dropped: list = []
        # 1) deteksi mention: longest-match, token-aligned, tanpa melintasi tanda baca
        mentions, i = [], 0
        while i < n:
            if toks[i][2] not in g.first_tokens:
                i += 1
                continue
            done = False
            for L in range(min(MAX_NGRAM, n - i), 0, -1):
                if any(brk[i + 1:i + L]):
                    continue
                key = " ".join(t[2] for t in toks[i:i + L])
                cands = g.index.get(key)
                if cands is None:
                    continue
                cands = np.asarray(cands, dtype=np.int64)
                cands = cands[~g.bad[cands]]
                if cands.size == 0:
                    continue
                if not self.lex_ok(key, L, toks[i:i + L], text, toks[i][0], allcaps_text, cands):
                    continue
                s, e = toks[i][0], toks[i + L - 1][1]
                cb = CUE_BEFORE.get(toks[i - 1][2]) if i > 0 and not brk[i] else None
                ca = CUE_AFTER.get(toks[i + L][2]) if i + L < n and not brk[i + L] else None
                ner_label, ner_veto = ner_match(ner_spans, text, s, e, key) if ner_spans else (None, False)
                veto = ("ner_org_person" if ner_veto
                        else "institution_name" if org_context(toks, i, L, brk) else None)
                if veto and key not in self.accept:
                    pre_dropped.append({"mention": text[s:e], "reason": veto, "n_candidates": len(cands),
                                        "cand_name": "", "cand_code": ""})
                    i += L
                    done = True
                    break
                cue = cb or ca or (LABEL_TO_CUE.get(ner_label) if ner_label else None)
                # alias yang sudah memuat kata penanda ("Mount Merapi", "Java Island"):
                # gabungkan juga kandidat nama telanjangnya ("Merapi", "Java")
                stripped = None
                if L >= 2 and toks[i][2] in CUE_BEFORE:
                    stripped, cue = " ".join(t[2] for t in toks[i + 1:i + L]), cue or CUE_BEFORE[toks[i][2]]
                elif L >= 2 and toks[i + L - 1][2] in CUE_AFTER:
                    stripped, cue = " ".join(t[2] for t in toks[i:i + L - 1]), cue or CUE_AFTER[toks[i + L - 1][2]]
                extra = [x for x in g.index.get(stripped, []) if not g.bad[x]] if stripped else []
                if cue == "fault":  # sesar sering dinamai dari sungainya (Opak, Cimandiri, ...)
                    extra += [x for x in g.index.get(key + " river", []) if not g.bad[x]]
                # penanda menunjuk tipe tertentu ("Semeru" + NER volcano) tapi belum ada kandidat bertipe itu
                # -> cadangan: coba juga "gunung semeru" dst. (tidak dipakai bila sudah ada yang cocok)
                if cue in CUE_VARIANTS:
                    have = np.union1d(cands, np.asarray(extra, dtype=np.int64)) if extra else cands
                    if not np.isin(g.gcode[have], CUE_CODES[cue]).any():
                        base_name = stripped or key
                        for pat in CUE_VARIANTS[cue]:
                            extra += [x for x in g.index.get(pat.format(base_name), []) if not g.bad[x]]
                if extra:
                    cands = np.union1d(cands, np.asarray(extra, dtype=np.int64))
                mentions.append({"s": s, "e": e, "key": key, "orig": text[s:e], "L": L,
                                 "cands": cands, "cue": cue, "ner": ner_label})
                i += L
                done = True
                break
            if not done:
                i += 1

        # 2) skor awal (tipe fitur + penanda + populasi)
        for m in mentions:
            c = m["cands"]
            s0 = g.base[c].astype(np.float64)
            if m["cue"]:
                s0 = s0 + CUE_BONUS * np.isin(g.gcode[c], CUE_CODES[m["cue"]])
            order = np.argsort(-s0)
            top = int(order[0])
            close = s0 >= s0[top] - ANCHOR_MARGIN
            m["s0"] = s0
            m["top0"] = top
            # spread = seberapa jauh kandidat-kandidat "sama kuat" dari pilihan teratas (km).
            # Kecil = tidak ambigu secara spasial (mis. kabupaten & ibukotanya), besar = ambigu.
            m["spread"] = float(hav(g.lat[c[top]], g.lon[c[top]], g.lat[c[close]], g.lon[c[close]]).max())

        # 3) jangkar: koordinat eksplisit + mention tak ambigu (bukan negara/benua/laut, bukan desa)
        coords = extract_text_coords(text)
        anchors = [(la, lo, "", -1 - j) for j, (la, lo, cf, sn) in enumerate(coords)]
        for k, m in enumerate(mentions):
            ci = m["cands"][m["top0"]]
            gr = g.group[ci]
            if gr in BROAD or (gr in WEAK and not m["cue"]):
                continue
            # kandidat yang kelak pasti dibuang tidak boleh jadi jangkar (mis. "Hot Springs" di AS
            # menyeret "Merapi" ke 11.000 km): kata biasa tanpa penanda, atau nama asing tanpa penanda/NER
            if not (m["cue"] or m["ner"]):
                if m["L"] == 1 and is_common_word(m["key"]):
                    continue
                if g.df["cc"].iat[ci] != "ID" and g.pop[ci] < 500000:
                    continue
            if m["spread"] <= 50:
                anchors.append((g.lat[ci], g.lon[ci], g.adm1key[ci], k))

        # 4) skor akhir dengan konteks + gerbang kualitas
        rows, dropped = [], list(pre_dropped)
        for k, m in enumerate(mentions):
            c, s = m["cands"], m["s0"].copy()
            A = [a for a in anchors if a[3] != k]
            dmin = np.full(len(c), np.inf)
            same = np.zeros(len(c), dtype=bool)
            if A:
                alat = np.array([a[0] for a in A])
                alon = np.array([a[1] for a in A])
                d = hav(g.lat[c][:, None], g.lon[c][:, None], alat[None, :], alon[None, :])
                dmin = d.min(axis=1)
                prox = np.select([dmin <= 50, dmin <= 150, dmin <= 400, dmin <= 1000],
                                 [1.5, 1.0, 0.5, 0.0], default=-1.0)
                for kk in {a[2] for a in A if a[2]}:
                    same |= (g.adm1key[c] == kk)
                ctx = prox + 0.6 * same
                if len(A) >= 2:
                    dc = hav(g.lat[c], g.lon[c], float(np.median(alat)), float(np.median(alon)))
                    ctx = ctx - np.where(dc > FAR_PENALTY_KM, 1.5, 0.0)
                ctx = np.where(np.isin(g.gcode[c], BROAD_CODES), 0.0, ctx)  # negara/benua/laut: tanpa penalti jarak
                s = s + CTX_WEIGHT * ctx
            order = np.argsort(-s)
            b = int(order[0])
            ci = int(c[b])
            gr = g.group[ci]
            dist_best = hav(g.lat[c], g.lon[c], g.lat[ci], g.lon[ci])
            far = dist_best > 50  # kandidat lain yang benar-benar beda lokasi
            margin = 4.0 if not far.any() else min(4.0, float(s[b] - s[far].max()))
            near = bool(dmin[b] <= WEAK_SUPPORT_KM or same[b])
            supported = bool(dmin[b] <= SUPPORT_KM.get(gr, 300) or same[b] or gr in BROAD)
            cue_match = bool(m["cue"]) and gr in CUE_NAMES[m["cue"]]
            cue_strong = cue_match and m["cue"] != "fault"
            weak = gr in WEAK

            reason = None
            is_id = g.df["cc"].iat[ci] == "ID"
            if m["L"] == 1 and not cue_strong and not m["ner"] and is_common_word(m["key"]):
                reason = "common_word"
            elif (not is_id and not cue_match and not m["ner"] and gr not in BROAD
                  and gr not in ("adm1", "island") and g.pop[ci] < 500000):
                reason = "foreign_unsupported"   # korpus Indonesia: nama asing butuh penanda/NER atau kota besar
            elif weak and not cue_strong and not m["ner"]:
                if not near and not (m["L"] >= 2 and len(c) <= 3 and is_id):
                    reason = "weak_unsupported"
            if reason:
                dropped.append({"mention": m["orig"], "reason": reason, "n_candidates": len(c),
                                "cand_name": g.df["name"].iat[ci], "cand_code": g.df["fcode"].iat[ci]})
                continue

            conf = (0.30 + 0.08 * margin + (0.15 if not far.any() else 0) + (0.12 if cue_match else 0)
                    + (0.15 if supported else 0) + (0.10 if m["ner"] else 0)
                    + (0.05 if m["L"] > 1 else 0) - (0.10 if weak else 0))
            if np.isfinite(dmin[b]) and not supported:
                conf -= 0.15   # ada jangkar tapi jauh -> kurang meyakinkan
            if (not is_id and m["L"] == 1 and not cue_match and not m["ner"]
                    and gr not in BROAD and gr not in ("adm1", "island")):
                conf *= 0.6    # kata tunggal non-Indonesia tanpa penanda: sering nama orang/istilah
            conf = float(min(0.99, max(0.05, conf)))
            rec = g.record(ci)
            flags = [f"cand={len(c)}", f"grp={gr}"]
            if m["cue"]:
                flags.append(f"cue={m['cue']}" + ("" if cue_match else "(tdk_cocok)"))
            if np.isfinite(dmin[b]):
                flags.append(f"jarak_jangkar={dmin[b]:.0f}km")
            if same[b]:
                flags.append("provinsi_sama")
            if m["ner"]:
                flags.append(f"ner={m['ner']}")
            if m["cue"] == "fault":
                flags.append("nama_sesar_perkiraan")
                conf *= 0.7
            if rec["country_code"] == "ID" and not (ID_BBOX[0] <= rec["latitude"] <= ID_BBOX[1]
                                                    and ID_BBOX[2] <= rec["longitude"] <= ID_BBOX[3]):
                flags.append("koordinat_di_luar_bbox_ID")
                conf *= 0.5
            rows.append({**rec, "Entity": m["key"], "mention": m["orig"], "granularity": GRANULARITY[gr],
                         "n_candidates": len(c), "score": round(float(s[b]), 2),
                         "confidence": round(conf, 2), "cue": m["cue"] or "",
                         "reasons": ";".join(flags), "method": "gazetteer", "_s": m["s"], "_e": m["e"]})

        for (la, lo, cf, sn) in coords:
            rows.append({"geonameid": "", "name": "", "latitude": la, "longitude": lo,
                         "feature_class": "", "feature_code": "COORD", "country_code": "",
                         "admin1_code": "", "admin2_code": "", "admin3_code": "", "admin4_code": "",
                         "population": "", "Entity": f"coord {la:.4f},{lo:.4f}", "mention": sn,
                         "granularity": "point", "n_candidates": 0, "score": 0.0,
                         "confidence": cf, "cue": "", "reasons": "koordinat_eksplisit_di_teks",
                         "method": "text_coords", "_s": -1, "_e": -1})

        # dedup per geonameid (ambil confidence tertinggi)
        best: dict = {}
        for r in rows:
            kk = r["geonameid"] or r["Entity"]
            if kk not in best or r["confidence"] > best[kk]["confidence"]:
                best[kk] = r
        rows = sorted(best.values(), key=lambda r: r["_s"])
        for r in rows:
            r["keep_for_map"] = bool(r["confidence"] >= 0.5 and r["granularity"] != "broad")

        unmatched = [(text[a:b], lab, round(sc, 2)) for (a, b, lab, sc) in ner_spans
                     if not any(r["_s"] < b and r["_e"] > a for r in rows if r["_s"] >= 0)]
        for r in rows:
            r.pop("_s"), r.pop("_e")
        return rows, dropped, unmatched


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
OUT_COLS = ["EID", "Year", "Entity", "mention", "name", "geonameid", "latitude", "longitude",
            "feature_class", "feature_code", "country_code", "admin1_code", "admin2_code",
            "admin3_code", "admin4_code", "population", "granularity", "n_candidates", "score",
            "confidence", "keep_for_map", "cue", "reasons", "method"]

SELFTEST = [
    ("kototabang", "Intraseasonal variations of precipitation are investigated using the Equatorial "
     "Atmospheric Radar (EAR) facilities at Kototabang, west Sumatra, Indonesia (0.20\u00b0S, 100.32\u00b0E, "
     "864. m above sea level)."),
    ("kototabang_rusak", "Radar facilities at Kototabang, west Sumatra, Indonesia (0.20\ufffdS, 100.32\ufffdE, 864. m)."),
    ("sulawesi", "Palaeomagnetic data from the East Arm of Sulawesi constrain the history of the Balantak "
     "ophiolite, close to Halmahera and the Molucca Sea."),
    ("merapi", "The 2010 eruption of Mount Merapi affected Sleman and Magelang, with lahars along the Gendol "
     "River and the Opak Fault in Bantul, Yogyakarta."),
    ("lombok", "Flooding in Lombok and Kalimantan followed heavy rainfall. Baru and Sari were affected."),
    ("lembang", "Landslides near the Lembang Fault, West Java, threaten Bandung city and Lembang district."),
]


def run_selftest(parser: GeoParser):
    for name, txt in SELFTEST:
        rows, dropped, _ = parser.parse(txt)
        print(f"\n=== {name}\n{txt[:140]}...")
        for r in rows:
            print(f"  {r['mention']!r:24} -> {r['name'] or '-':26} {r['feature_code']:5} "
                  f"({r['latitude']:.3f},{r['longitude']:.3f}) conf={r['confidence']:.2f} | {r['reasons']}")
        for d in dropped:
            print(f"  [dibuang] {d['mention']!r} ({d['reason']}, kandidat={d['n_candidates']})")


def read_table(paths):
    frames = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() in (".xlsx", ".xls"):
            frames.append(pd.read_excel(p, dtype=str))
        else:
            frames.append(pd.read_csv(p, dtype=str, low_memory=False, encoding="utf-8-sig"))
    return pd.concat(frames, ignore_index=True)


def _read_list_opt(path, default: Path) -> set[str]:
    return read_list(Path(path) if path else default)


def run_table(df: pd.DataFrame, gaz: "Gazetteer", parser: "GeoParser", ner=None, *,
              id_col: str = "EID", year_col: str = "Year",
              text_cols=("Title", "Abstract", "Author Keywords"), context_cols=(), extra_cols=(),
              limit: int = 0, verbose: bool = True):
    """Geoparse every row of ``df``. Returns (entities, dropped, ner_unmatched) DataFrames."""
    df = df.copy()
    if id_col not in df.columns:                       # non-Scopus input: create a document id
        df[id_col] = [f"DOC{i:07d}" for i in range(len(df))]
        if verbose:
            print(f"[input] column {id_col!r} not found, created synthetic ids", flush=True)
    text_cols, context_cols, extra_cols = list(text_cols), list(context_cols), list(extra_cols)
    # case statistics are computed from the WHOLE input (abstracts only; title-case titles mislead)
    stat_cols = [c for c in text_cols if c in df.columns and "abstract" in c.lower()] or \
                [c for c in text_cols if c in df.columns]
    t_stats = time.time()
    build_corpus_stats((str(v) for c in stat_cols for v in df[c].dropna()), gaz)
    if verbose:
        print(f"[corpus] common-word statistics from {stat_cols}: {time.time() - t_stats:.0f} s", flush=True)
    if limit:
        df = df.head(limit)
    cols = [c for c in text_cols if c in df.columns]
    ctxc = [c for c in context_cols if c in df.columns]
    if not cols:
        raise SystemExit(f"None of the text columns {text_cols} exist in the input. "
                         f"Available columns: {list(df.columns)[:30]}")
    if verbose:
        print(f"[input] {len(df):,} rows; text columns={cols}; context={ctxc}", flush=True)

    out_rows, drop_rows, ner_rows, seen = [], [], [], set()
    t0 = time.time()
    for n, (_, row) in enumerate(df.iterrows(), 1):
        eid = row.get(id_col, "")
        if eid in seen:
            continue
        seen.add(eid)
        text = build_text(row, ctxc, cols)
        if not text:
            continue
        if isinstance(ner, CachedNer):
            ner.set(eid)
        rows, dropped, unmatched = parser.parse(text)
        for r in rows:
            r["EID"], r["Year"] = eid, row.get(year_col, "")
            for ec in extra_cols:
                r[ec] = row.get(ec, "")
            out_rows.append(r)
        for d in dropped:
            d["EID"] = eid
            drop_rows.append(d)
        for (t, lab, sc) in unmatched:
            ner_rows.append({"EID": eid, "text": t, "label": lab, "score": sc})
        if verbose and n % 2000 == 0:
            print(f"  {n:,}/{len(df):,} rows, {len(out_rows):,} entities, {time.time() - t0:.0f} s", flush=True)
    out = pd.DataFrame(out_rows).reindex(columns=OUT_COLS[:2] + extra_cols + OUT_COLS[2:])
    return out, pd.DataFrame(drop_rows), pd.DataFrame(ner_rows)


def load_gazetteer(path=None, rebuild: bool = False) -> "Gazetteer":
    path = Path(path) if path else DEF_GAZ
    if not path.exists():
        raise SystemExit(
            f"Gazetteer not found: {path}\n"
            "Build it once with:  geosense build-gazetteer\n"
            "or point to your own GeoNames-format TSV with --gazetteer / $GEOSENSE_GAZETTEER.")
    return Gazetteer(path, rebuild=rebuild)


def make_parser(gaz: "Gazetteer", ner=None, reject_list=None, accept_list=None) -> "GeoParser":
    return GeoParser(gaz, _read_list_opt(reject_list, DATA_DIR / "reject_list.txt"),
                     _read_list_opt(accept_list, DATA_DIR / "accept_list.txt"), ner)


def geoparse(df: pd.DataFrame, gazetteer=None, ner_spans=None, gliner: str = "", **kwargs) -> pd.DataFrame:
    """Convenience API: DataFrame in, entities DataFrame out (see OUT_COLS for the columns).

    Keyword arguments go to :func:`run_table` (id_col, year_col, text_cols, context_cols, ...).
    """
    gaz = gazetteer if isinstance(gazetteer, Gazetteer) else load_gazetteer(gazetteer)
    ner = CachedNer(ner_spans) if ner_spans else (NerHelper(gliner) if gliner else None)
    out, _, _ = run_table(df, gaz, make_parser(gaz, ner), ner, **kwargs)
    return out


def add_parse_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--input", nargs="+", help="CSV/XLSX with the text (Scopus export, ...)")
    ap.add_argument("--out", default="geosense_entities.csv")
    ap.add_argument("--gazetteer", default=str(DEF_GAZ), help="GeoNames-format TSV (default: built by build-gazetteer)")
    ap.add_argument("--id-col", default="EID")
    ap.add_argument("--year-col", default="Year")
    ap.add_argument("--text-cols", nargs="+", default=["Title", "Abstract", "Author Keywords"])
    ap.add_argument("--context-cols", nargs="*", default=[], help="columns put in front of the text (e.g. province)")
    ap.add_argument("--extra-cols", nargs="*", default=[], help="columns copied to the output")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (quick test)")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--gliner", default="", help="GLiNER model name, e.g. urchade/gliner_multi-v2.1")
    ap.add_argument("--save-dropped", action="store_true", help="also write <out>_dropped.csv with the reason")
    ap.add_argument("--ner-spans", default="", help="GLiNER spans made in Colab (csv/parquet: EID,start,end,label,score)")
    ap.add_argument("--export-texts", default="", help="write (EID,text) to csv/parquet for GLiNER in Colab, then exit")
    ap.add_argument("--reject-list", default="", help="custom reject list (one alias per line)")
    ap.add_argument("--accept-list", default="", help="custom accept list (one alias per line)")
    ap.add_argument("--selftest", action="store_true")


def run_parse(a: argparse.Namespace) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if a.export_texts:
        df0 = read_table(a.input).drop_duplicates(a.id_col)
        cols0 = [c for c in a.text_cols if c in df0.columns]
        ctx0 = [c for c in a.context_cols if c in df0.columns]
        out0 = pd.DataFrame({"EID": df0[a.id_col].to_numpy(),
                             "text": [build_text(r, ctx0, cols0) for _, r in df0.iterrows()]})
        out0 = out0[out0.text.str.strip() != ""]
        if a.export_texts.endswith(".parquet"):
            out0.to_parquet(a.export_texts, index=False)
        else:
            out0.to_csv(a.export_texts, index=False, encoding="utf-8")
        print(f"[export-texts] {len(out0):,} documents -> {a.export_texts}")
        return

    gaz = load_gazetteer(a.gazetteer, rebuild=a.rebuild_cache)
    ner = CachedNer(a.ner_spans) if a.ner_spans else (NerHelper(a.gliner) if a.gliner else None)
    parser = make_parser(gaz, ner, a.reject_list, a.accept_list)
    if a.selftest or not a.input:
        run_selftest(parser)
        return

    out, dropped, unmatched = run_table(
        read_table(a.input), gaz, parser, ner, id_col=a.id_col, year_col=a.year_col,
        text_cols=a.text_cols, context_cols=a.context_cols, extra_cols=a.extra_cols, limit=a.limit)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"[done] {len(out):,} entities from {out['EID'].nunique():,} documents -> {a.out}")
    if a.save_dropped:
        stem = Path(a.out).with_suffix("")
        dropped.to_csv(f"{stem}_dropped.csv", index=False, encoding="utf-8")
        if len(unmatched):
            unmatched.to_csv(f"{stem}_ner_unmatched.csv", index=False, encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="geosense-parse", description="GeoSense ID geoparser")
    add_parse_arguments(ap)
    run_parse(ap.parse_args(argv))


if __name__ == "__main__":
    main()
