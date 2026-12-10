# -*- coding: utf-8 -*-
"""
GeoSense ID - GLiNER on Google Colab (GPU)  ->  NER spans for the geoparser
===========================================================================
Local steps (once):
    geosense parse --input scopus_export.csv --export-texts texts_for_ner.parquet
    -> upload texts_for_ner.parquet to Google Drive: MyDrive/geosense/texts_for_ner.parquet

On Colab: Runtime > Change runtime type > GPU (a T4 is enough), then run ALL cells below
(copy each "# %%" block into its own cell, or run the file as a single cell).
Result:  MyDrive/geosense/ner_spans.parquet   (columns EID,start,end,label,score)
         -> download it next to your CSV, then run locally:
    geosense parse --input scopus_export.csv --ner-spans ner_spans.parquet --out entities.csv --save-dropped
The script can be resumed if the Colab session is interrupted.
Model: urchade/gliner_multi-v2.1 (Apache-2.0). Do NOT use the older gliner_multi (CC BY-NC).
"""

# %% 1. Pasang paket & mount Drive
# !pip -q install gliner pyarrow
from google.colab import drive  # type: ignore
drive.mount("/content/drive")

# %% 2. Konfigurasi
import os, time
import pandas as pd
import torch
from gliner import GLiNER

WORK = "/content/drive/MyDrive/geosense"
IN_TEXTS = f"{WORK}/texts_for_ner.parquet"
OUT_SPANS = f"{WORK}/ner_spans.parquet"
PART_DIR = f"{WORK}/ner_parts"            # simpan bertahap agar bisa resume
MODEL = "urchade/gliner_multi-v2.1"       # multibahasa (Inggris + Indonesia). Alternatif: "knowledgator/gliner-x-base"
THRESH = 0.40                             # simpan span >= 0.40; geoparser menyaring lagi di sisi lokal
LABELS = ["province", "regency", "city", "district", "village", "volcano", "mountain",
          "river", "island", "fault", "sea", "bay", "lake", "country", "organization", "person"]
CHUNK_CHARS = 1000                        # harus SAMA dengan chunk_text() di geoparser (offset karakter)
BATCH = 32                                # turunkan ke 16 bila GPU kehabisan memori
PART_DOCS = 2000                          # simpan setiap 2000 dokumen
os.makedirs(PART_DIR, exist_ok=True)
assert torch.cuda.is_available(), "GPU belum aktif: Runtime > Change runtime type > GPU"
print("GPU:", torch.cuda.get_device_name(0))


def chunk_text(text: str, size: int = CHUNK_CHARS):
    """Salinan persis fungsi di geosense_geoparser_v2.py supaya offset sama."""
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


# %% 3. Muat model & data
model = GLiNER.from_pretrained(MODEL).to("cuda")
model.eval()
df = pd.read_parquet(IN_TEXTS)
print(f"{len(df):,} dokumen")

# %% 4. Jalankan per bagian (resume otomatis)
t0 = time.time()
for part, lo in enumerate(range(0, len(df), PART_DOCS)):
    f = f"{PART_DIR}/part_{part:04d}.parquet"
    if os.path.exists(f):
        continue
    sub = df.iloc[lo:lo + PART_DOCS]
    items = []                                   # (EID, offset, chunk_text)
    for eid, text in zip(sub["EID"], sub["text"]):
        for off, ch in chunk_text(str(text)):
            items.append((eid, off, ch))
    order = sorted(range(len(items)), key=lambda i: len(items[i][2]))   # panjang serupa -> batch efisien
    rows = []
    with torch.inference_mode():
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            texts = [items[i][2] for i in idx]
            preds = model.batch_predict_entities(texts, LABELS, threshold=THRESH, flat_ner=True)
            for i, ents in zip(idx, preds):
                eid, off, _ = items[i]
                for e in ents:
                    rows.append((eid, off + e["start"], off + e["end"], e["label"], float(e["score"])))
    pd.DataFrame(rows, columns=["EID", "start", "end", "label", "score"]).to_parquet(f, index=False)
    done = min(lo + PART_DOCS, len(df))
    print(f"bagian {part}: {done:,}/{len(df):,} dokumen, {len(rows):,} span, {time.time() - t0:.0f} detik", flush=True)

# %% 5. Gabungkan
parts = [pd.read_parquet(f"{PART_DIR}/{p}") for p in sorted(os.listdir(PART_DIR)) if p.endswith(".parquet")]
spans = pd.concat(parts, ignore_index=True)
spans.to_parquet(OUT_SPANS, index=False)
print(f"selesai: {len(spans):,} span, {spans.EID.nunique():,} dokumen -> {OUT_SPANS}")
print(spans.label.value_counts().to_string())
