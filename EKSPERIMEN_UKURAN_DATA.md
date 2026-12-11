# Eksperimen Ukuran Data (di luar penulisan skripsi)

Tujuan: melihat model mana yang unggul di setiap jumlah data, apakah polanya tetap, dan apa penyebabnya bila model terbaik berganti-ganti.

## Desain

| Komponen | Isi |
|---|---|
| Data | `data/btcidr_candle_1menit_20261211_0552.csv`, 90.000 baris pertama (9 Okt 2026 06:28 – 10 Des 2026 18:27 UTC) |
| Ukuran | 5K, 10K, 15K, …, 90K baris candle 1 menit, **selalu dari baris nomor 1** |
| Pasangan | candle 1 menit h1/h5/h15/h30/h60 dan candle 5 menit h5/h15/h30/h60 (9 pasangan) |
| Split | 80:20, 70:30, 60:40 berurutan waktu, dengan purging berbasis waktu |
| Model | XGBoost, LightGBM, CatBoost, AdaBoost — **setelan bawaan, tanpa optimasi** (seed 42) |
| Harga | close |
| Model terbaik | MAE terkecil di data uji; Naive hanya pembanding |

Untuk mencari penyebab bila pemenang berganti:
1. **Kontrol uji tetap.** Jumlah data latih sama dengan skema utama, tetapi semua ukuran diuji di blok uji yang sama. Kalau pemenang stabil di kontrol tetapi berganti di skema utama, penyebabnya periode uji (kondisi pasar).
2. **Keyakinan pemenang.** Block bootstrap 1.000 kali pada error data uji. Pemenang yang menang di kurang dari 80% sampel ditandai tidak meyakinkan.
3. **Kondisi data uji.** Tren, volatilitas, persentase harga tetap, autokorelasi return, dan rasio volatilitas uji/latih.
4. **Sebaran prediksi.** Model yang tebakannya terlalu "berani" biasanya overfit noise.

## Cara menjalankan

Dari root repo, dengan venv aktif:

```bash
python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv
```

Supaya lebih cepat di Mac, buka 3 terminal dengan `--out` yang sama dan `--pasangan` yang berbeda:

```bash
python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv --pasangan candle_1m:1 candle_1m:5
python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv --pasangan candle_1m:15 candle_1m:30
python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv --pasangan candle_1m:60 candle_5m:5 candle_5m:15 candle_5m:30 candle_5m:60
```

Setelah ketiganya selesai, buat ringkasan gabungan:

```bash
python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv --ringkas-saja
```

Kalau proses berhenti di tengah, jalankan lagi perintah yang sama. Sel yang sudah selesai dilewati.

## Cara membuktikan hasil

1. **Log.** `hasil_ukuran_data/log_jalan_*.txt` mencatat setiap sel beserta jamnya. Setiap baris memuat nomor urut, ukuran, split, skema, jumlah data latih/uji, MAE vs Naive keempat model, pemenang, dan perkiraan sisa waktu.
2. **Metadata.** `metadata_*.json` mencatat commit git, SHA-256 script dan data, versi Python dan paket, CPU, serta argumen. SHA-256 data bisa dicek ulang dengan `shasum -a 256 data/btcidr_candle_1menit_20261211_0552.csv`.
3. **Cek ulang.** Perintah ini menjalankan ulang 5 sel acak dan membandingkan MAE-nya dengan hasil tersimpan. Di mesin yang sama, selisihnya harus Rp0.
   ```bash
   python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv --cek-ulang 5
   ```
4. **Commit hasilnya.** Commit folder `hasil_ukuran_data/` ke repo supaya log, metadata, dan hasil tersimpan bersama kode yang menghasilkannya.

## Keluaran

| File | Isi |
|---|---|
| `log_<mode>_<jam>.txt` | log lengkap per run |
| `metadata_<jam>.json` | lingkungan, data, argumen |
| `hasil_<dataset>_h<h>.csv` | MAE, RMSE, MAPE, MAE vs Naive, sebaran prediksi, keyakinan bootstrap per sel × model |
| `kondisi_<dataset>_h<h>.csv` | kondisi data uji per sel |
| `hasil_gabungan.csv` | gabungan semua hasil |
| `pemenang_utama.csv`, `pemenang_uji_tetap.csv` | pemenang, peringkat 2, selisih, keyakinan |
| `pola.txt` | pola pemenang per ukuran, horizon, split, dan analisis penyebab |
| `peta_pemenang.png` | peta warna pemenang tiap ukuran |
| `kurva_<dataset>_h<h>.png` | MAE vs Naive per ukuran |
