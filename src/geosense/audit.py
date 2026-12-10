# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Muhammad Hanif
"""
GeoSense ID - alat audit/evaluasi
=================================
Tanpa pengukuran, "terasa lebih bagus" tidak bisa dibuktikan. Alat ini membuat sampel acak
dokumen, menampilkan hasil v1 dan v2 berdampingan untuk Anda beri label (benar/salah),
lalu menghitung precision (dan perkiraan recall) per versi.

  1) geosense audit sample --v1 ..\\data\\output_v1\\entity_disasteronly_again_6.csv ^
         --v2 ..\\output_v2\\entities_v2_scopus.csv --source ..\\data\\input\\scopus_disaster_only.csv ^
         --n 200 --out ..\\output_v2\\audit_sample.xlsx
  2) Buka audit_sample.xlsx, sheet "label": isi kolom benar_nama dan benar_koordinat (1/0).
     Sheet "terlewat": tulis nama lokasi yang ada di abstrak tapi tidak terdeteksi (pisahkan dengan ;).
  3) geosense audit score --file ..\\output_v2\\audit_sample.xlsx
"""
import argparse
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
YES = {"1", "y", "ya", "yes", "benar", "true", "t"}
NO = {"0", "n", "tidak", "no", "salah", "false", "f"}


def to_bin(v):
    s = str(v).strip().lower()
    return 1 if s in YES else 0 if s in NO else None


def cmd_sample(a):
    src = pd.read_csv(a.source, dtype=str, usecols=["EID", "Title", "Abstract"]).drop_duplicates("EID").set_index("EID")
    parts = []
    for tag, path in (("v1", a.v1), ("v2", a.v2)):
        d = pd.read_csv(path, dtype=str)
        d["versi"] = tag
        if "mention" not in d.columns:
            d["mention"] = d["Entity"]
        if "name" not in d.columns:
            d["name"] = ""
        if "confidence" not in d.columns:
            d["confidence"] = ""
        parts.append(d[["EID", "mention", "name", "feature_code", "latitude", "longitude", "confidence", "versi"]])
    allrows = pd.concat(parts, ignore_index=True)
    eids = sorted(set(allrows.EID) & set(src.index))
    pick = pd.Series(eids).sample(min(a.n, len(eids)), random_state=a.seed).tolist()
    allrows = allrows[allrows.EID.isin(pick)].copy()
    allrows["kunci"] = (allrows.EID + "|" + allrows.latitude.astype(float).round(2).astype(str) + "|"
                        + allrows.longitude.astype(float).round(2).astype(str))
    # lokasi identik di v1 dan v2 cukup dilabel sekali
    merged = (allrows.groupby("kunci")
              .agg(EID=("EID", "first"), mention=("mention", "first"), name=("name", lambda s: next((x for x in s if x), "")),
                   feature_code=("feature_code", "first"), latitude=("latitude", "first"),
                   longitude=("longitude", "first"), confidence_v2=("confidence", lambda s: next((x for x in s if x), "")),
                   versi=("versi", lambda s: "+".join(sorted(set(s))))).reset_index(drop=True))
    merged["Title"] = merged.EID.map(src["Title"])
    merged["Abstract_awal"] = merged.EID.map(src["Abstract"]).fillna("").str.slice(0, 700)
    merged["benar_nama"] = ""
    merged["benar_koordinat"] = ""
    merged = merged.sort_values(["EID", "versi"])[["EID", "Title", "Abstract_awal", "mention", "name", "feature_code",
                                                   "latitude", "longitude", "confidence_v2", "versi",
                                                   "benar_nama", "benar_koordinat"]]
    missed = pd.DataFrame({"EID": pick, "Title": [src.loc[e, "Title"] for e in pick], "lokasi_terlewat": ""})
    petunjuk = pd.DataFrame({"petunjuk": [
        "benar_nama = 1 bila frasa tsb memang nama TEMPAT yang dibahas abstrak (bukan kata biasa/nama orang).",
        "benar_koordinat = 1 bila titik (lat, lon) jatuh pada tempat yang dimaksud abstrak (toleransi: kabupaten/pulau yang sama).",
        "Kolom versi menunjukkan hasil itu muncul di v1, v2, atau keduanya (dilabel sekali).",
        "Sheet 'terlewat': isi nama lokasi penting yang tidak terdeteksi sama sekali (untuk perkiraan recall)."]})
    with pd.ExcelWriter(a.out) as xw:
        merged.to_excel(xw, sheet_name="label", index=False)
        missed.to_excel(xw, sheet_name="terlewat", index=False)
        petunjuk.to_excel(xw, sheet_name="petunjuk", index=False)
    print(f"Sampel {len(pick)} dokumen, {len(merged)} baris untuk dilabel -> {a.out}")


def cmd_score(a):
    lab = pd.read_excel(a.file, sheet_name="label", dtype=str)
    mis = pd.read_excel(a.file, sheet_name="terlewat", dtype=str).fillna("")
    lab["bn"] = lab.benar_nama.map(to_bin)
    lab["bk"] = lab.benar_koordinat.map(to_bin)
    lab = lab.dropna(subset=["bn"])
    lab["bk"] = lab["bk"].where(lab["bn"] == 1, 0)  # nama salah -> koordinat otomatis salah
    n_missed = sum(len([x for x in str(t).split(";") if x.strip()]) for t in mis.lokasi_terlewat)
    union_ok = int((lab.bn == 1).sum())
    print(f"Baris berlabel: {len(lab)} | lokasi terlewat (dilaporkan): {n_missed}")
    for tag in ("v1", "v2"):
        d = lab[lab.versi.str.contains(tag)]
        if d.empty:
            continue
        ok_name, ok_xy = int((d.bn == 1).sum()), int(((d.bn == 1) & (d.bk == 1)).sum())
        recall = ok_xy / max(1, ok_xy + (union_ok - ok_xy) + n_missed) if union_ok else float("nan")
        print(f"\n[{tag}] baris={len(d)}  precision_nama={ok_name / len(d):.1%}  "
              f"precision_nama+koordinat={ok_xy / len(d):.1%}  perkiraan_recall_koordinat~{recall:.1%}")
    d2 = lab[lab.versi.str.contains("v2")].copy()
    if len(d2):
        d2["conf"] = pd.to_numeric(d2.confidence_v2, errors="coerce")
        d2["bin"] = pd.cut(d2.conf, [0, 0.5, 0.7, 0.85, 1.0], include_lowest=True)
        print("\nv2 per rentang confidence (ujilah ambang keep_for_map):")
        print(d2.groupby("bin", observed=True).apply(
            lambda g: pd.Series({"n": len(g), "prec_nama": (g.bn == 1).mean().round(3),
                                 "prec_koordinat": ((g.bn == 1) & (g.bk == 1)).mean().round(3)}),
            include_groups=False).to_string())
        print("\nv2 per jenis fitur (salah terbanyak):")
        print(d2.groupby("feature_code", observed=True).apply(
            lambda g: pd.Series({"n": len(g), "prec_koordinat": ((g.bn == 1) & (g.bk == 1)).mean().round(3)}),
            include_groups=False).sort_values("n", ascending=False).head(12).to_string())


def add_arguments(ap: argparse.ArgumentParser) -> None:
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw a random sample of documents to label by hand")
    s.add_argument("--v1", required=True, help="entities CSV of the first version/run")
    s.add_argument("--v2", required=True, help="entities CSV of the second version/run")
    s.add_argument("--source", required=True, help="the original Scopus CSV (needs EID, Title, Abstract)")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="audit_sample.xlsx")
    c = sub.add_parser("score", help="compute precision / approximate recall from the labelled workbook")
    c.add_argument("--file", required=True)


def run(args: argparse.Namespace) -> None:
    cmd_sample(args) if args.cmd == "sample" else cmd_score(args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="geosense audit")
    add_arguments(ap)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
