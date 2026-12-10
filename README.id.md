<p align="center">
  <img src="assets/logo.svg" alt="Logo GeoHazLoc" width="520">
</p>

<p align="center">
  <a href="https://github.com/nhyft20/geohazloc/actions/workflows/ci.yml"><img alt="tests" src="https://github.com/nhyft20/geohazloc/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="PyTorch (opsional)" src="https://img.shields.io/badge/PyTorch-opsional-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="GLiNER (opsional)" src="https://img.shields.io/badge/GLiNER-opsional-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Google Colab GPU" src="https://img.shields.io/badge/Colab-GPU-F9AB00?logo=googlecolab&logoColor=white">
  <img alt="Lisensi MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

# GeoHazLoc: Pelacak Lokasi Studi Geological Hazard dari Metadata Scopus

**Ubah ribuan metadata Scopus menjadi tabel nama tempat dan koordinat.**

GeoHazLoc membaca judul, abstrak, dan kata kunci penulis dari ekspor Scopus, menemukan nama tempat di dalamnya
(provinsi, kabupaten/kota, gunung, sungai, pulau, laut, serta koordinat yang tertulis langsung seperti `0.20°S, 100.32°E`),
lalu memetakan tiap nama ke data [GeoNames](https://www.geonames.org/) lengkap dengan lintang-bujur, skor keyakinan (`confidence`),
dan penanda `keep_for_map`. Dirancang untuk riset tentang Indonesia (abstrak berbahasa Inggris dengan nama tempat Indonesia,
"Kabupaten X" / "X Regency", "Gunung Merapi" / "Mount Merapi"), tetapi bisa dipakai untuk negara lain.

Berguna ketika Anda punya **banyak metadata Scopus** dan ingin tahu *di mana* penelitian dilakukan: peta kepadatan publikasi,
cakupan lokasi studi per provinsi, kesenjangan riset kebencanaan, dan sebagainya. Kasus pemakaian utamanya adalah riset geological hazard (gempa bumi, letusan gunung api, tsunami, longsor): zona rawan mana yang banyak diteliti dan mana yang jarang. Mesin yang sama bisa dikembangkan ke sumber lain.

## Instalasi

Butuh Python 3.9 atau lebih baru.

```bash
pip install git+https://github.com/nhyft20/geohazloc.git
```

Dengan tambahan NER opsional (GLiNER + PyTorch, hanya jika GLiNER dijalankan di komputer sendiri):

```bash
pip install "geohazloc[ner] @ git+https://github.com/nhyft20/geohazloc.git"
```

## Cara pakai

**1. Bangun gazetteer sekali saja** (sekitar 1 menit, ~60 MB; mengunduh GeoNames Indonesia dan kota dunia > 15.000 penduduk):

```bash
geohazloc build-gazetteer
```

Hasilnya disimpan di `~/.geosense/` (ubah dengan variabel lingkungan `GEOSENSE_HOME` atau `GEOSENSE_GAZETTEER`).

**2. Coba contoh bawaan:**

```bash
geohazloc selftest
geohazloc parse --input examples/sample_scopus.csv --out sample_entities.csv --save-dropped
```

**3. Jalankan pada ekspor Scopus Anda.** Di Scopus pilih *Export > CSV* dan sertakan minimal kolom `EID`, `Year`, `Title`,
`Abstract`, dan `Author Keywords`:

```bash
geohazloc parse --input scopus.csv --out entities.csv --save-dropped
```

Boleh memberi beberapa file sekaligus setelah `--input`, dan `.xlsx` juga didukung. Nama kolom lain: `--id-col`, `--year-col`,
`--text-cols`, `--extra-cols` (kolom yang disalin ke hasil), `--context-cols`.

### Dari Python

```python
import pandas as pd
from geosense import geoparse

df = pd.read_csv("scopus.csv", encoding="utf-8-sig")
entities = geoparse(df)
mapped = entities[entities["keep_for_map"].astype(str).str.lower() == "true"]
mapped.to_csv("entities_mapped.csv", index=False)
```

## Kolom hasil

Satu baris per sebutan tempat per dokumen. Kolom terpenting: `mention` (teks asli), `name` dan `geonameid` (rekaman GeoNames),
`latitude`, `longitude`, `feature_code` (jenis fitur), `granularity` (`province`, `regency_city`, `district`, `village`,
`natural_feature`, `point`, `other`, atau `broad` untuk negara/laut/samudra/benua), `confidence` (0-1), dan `keep_for_map`
(`True` bila `confidence >= 0.5` dan bukan `broad`; baris inilah yang dipetakan). Penjelasan lengkap ada di [README.md](README.md).
Dengan `--save-dropped`, sebutan yang dibuang disimpan di `<out>_dropped.csv` beserta alasannya.

## Opsional: GLiNER di GPU Google Colab

GLiNER memberi label jenis tempat (sungai, sesar, gunung, orang, organisasi) sehingga nama orang/institusi terbuang dan kota asing lebih
akurat. Di CPU lambat, jadi jalankan di Colab:

```bash
geohazloc parse --input scopus.csv --export-texts texts_for_ner.parquet
```

Unggah `texts_for_ner.parquet` ke `MyDrive/geosense/`, jalankan [`notebooks/colab_gliner_spans.py`](notebooks/colab_gliner_spans.py)
di Colab dengan GPU (T4 cukup; bisa dilanjutkan bila sesi terputus), unduh `ner_spans.parquet`, lalu:

```bash
geohazloc parse --input scopus.csv --ner-spans ner_spans.parquet --out entities.csv --save-dropped
```

Gunakan model **`urchade/gliner_multi-v2.1`** (Apache-2.0); model lama `gliner_multi` berlisensi CC BY-NC.

## Mengukur kualitas

`geohazloc audit sample` mengambil sampel dokumen acak ke workbook Excel. Isi kolom `benar_nama` dan `benar_koordinat` dengan 1 atau 0,
lalu jalankan `geohazloc audit score --file <workbook>` untuk presisi dan perkiraan recall. Pada audit penulis (200 dokumen riset
kebencanaan Indonesia) pipeline v2 mencapai presisi sekitar 99% dan perkiraan recall 77%. Gazetteer paket ini dibangun ulang dari GeoNames
dan tidak identik dengan yang dipakai pada audit tersebut, jadi sebaiknya audit sampel dari korpus Anda sendiri.

## Data dan lisensi

- **Kode:** MIT ([LICENSE](LICENSE)), atas nama Muhammad Hanif.
- **GeoNames:** CC BY 4.0, sebutkan GeoNames saat mempublikasikan hasil. Gazetteer diunduh di komputer Anda, bukan bagian dari repositori.
- **Scopus:** metadata dan abstrak tunduk pada ketentuan Elsevier dan tidak boleh disebarluaskan. Jangan unggah ekspor Scopus atau hasil yang memuat
  teks abstrak ke GitHub; bagikan EID dan koordinatnya saja. `examples/sample_scopus.csv` adalah data sintetis.

Cara mengutip ada di [`CITATION.cff`](CITATION.cff). Masukan dan pull request dipersilakan.
