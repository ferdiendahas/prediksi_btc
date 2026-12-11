"""
EKSPERIMEN UKURAN DATA (di luar penulisan skripsi)
==================================================
Tujuan: melihat model mana yang unggul di setiap jumlah data, apakah ada pola,
dan apa penyebabnya bila model terbaik berganti-ganti.

Semua model memakai SETELAN BAWAAN (tanpa optimasi hyperparameter).

Desain:
  - Ukuran data: 5K, 10K, 15K, ... baris candle 1 menit, selalu diambil dari
    baris NOMOR 1 (5K = baris 1-5.000, 10K = baris 1-10.000, dst.).
  - Semua pasangan dataset x horizon: candle_1m h1/h5/h15/h30/h60 dan
    candle_5m h5/h15/h30/h60 (9 pasangan).
  - Split 80:20, 70:30, 60:40 berurutan waktu, dengan purging berbasis waktu.
  - Model terbaik = MAE terkecil di data uji (Naive hanya pembanding).

Untuk mencari PENYEBAB bila pemenang berganti:
  1. Skema KONTROL "uji tetap": jumlah data latih sama persis dengan skema utama,
     tetapi semua ukuran diuji di blok uji yang SAMA (bagian akhir data total,
     dengan porsi split yang sama). Bila pemenang stabil di kontrol tetapi
     berganti di skema utama -> penyebabnya periode uji (kondisi pasar).
  2. Keyakinan pemenang: block bootstrap error data uji. Pemenang yang menang
     di < 80% sampel bootstrap dianggap tidak meyakinkan (bisa noise).
  3. Kondisi data uji: tren, volatilitas, % harga tetap, autokorelasi return,
     perubahan volatilitas latih -> uji.
  4. Sebaran prediksi tiap model (std return prediksi): model yang tebakannya
     terlalu "berani" biasanya overfit noise.

Cara menjalankan (dari root repo prediksi_btc, venv aktif):
    # semua (9 pasangan x 3 split x 18 ukuran x 2 skema)
    python eksperimen_ukuran_data.py --csv data/btcidr_candle_1menit_20261211_0552.csv

    # lebih cepat: beberapa terminal sekaligus, --out SAMA, --pasangan berbeda
    python eksperimen_ukuran_data.py --csv data/... --pasangan candle_1m:1 candle_1m:5
    python eksperimen_ukuran_data.py --csv data/... --pasangan candle_1m:15 candle_1m:30
    python eksperimen_ukuran_data.py --csv data/... --pasangan candle_1m:60 candle_5m:5 candle_5m:15 candle_5m:30 candle_5m:60
    python eksperimen_ukuran_data.py --csv data/... --ringkas-saja      # setelah semua selesai

    # bukti: ulangi 5 sel acak dan bandingkan MAE dengan hasil tersimpan
    python eksperimen_ukuran_data.py --csv data/... --cek-ulang 5

Keluaran di --out (bawaan hasil_ukuran_data/):
  log_<mode>_<jam>.txt       log lengkap tiap run, tiap baris diberi jam
  metadata_<jam>.json        git commit, SHA-256 script dan data, versi paket, CPU, argumen
  hasil_<dataset>_h<h>.csv   satu baris per (skema, split, ukuran, model), termasuk Naive
  kondisi_<dataset>_h<h>.csv kondisi data uji per sel (skema utama)
  hasil_gabungan.csv         gabungan semua hasil (dibuat saat ringkas)
  pemenang_utama.csv, pemenang_uji_tetap.csv
  pola.txt                   ringkasan pola dan analisis penyebab
  peta_pemenang.png          pemenang tiap ukuran untuk tiap pasangan x split
  kurva_<dataset>_h<h>.png   MAE vs Naive per ukuran (per split)
Sel yang sudah selesai dilewati, jadi aman dihentikan lalu dijalankan lagi.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from btcpred import data as D, models as M, evaluate as E

MODELS = ["XGBoost", "LightGBM", "CatBoost", "AdaBoost"]
PASANGAN = [("candle_1m", 1), ("candle_1m", 5), ("candle_1m", 15), ("candle_1m", 30), ("candle_1m", 60),
            ("candle_5m", 5), ("candle_5m", 15), ("candle_5m", 30), ("candle_5m", 60)]
N_BOOT = 1000
KUNCI = ["skema", "dataset", "horizon_menit", "split", "ukuran"]
_LOG = None


def log(*args):
    """Cetak ke layar dan tulis ke file log (dengan jam), supaya proses bisa dibuktikan."""
    teks = " ".join(str(x) for x in args)
    print(teks)
    if _LOG is not None:
        jam = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(_LOG, "a", encoding="utf-8") as fh:
            for baris in teks.split("\n"):
                fh.write(f"[{jam}] {baris}\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def tulis_metadata(a, out, w, total):
    """Catat lingkungan, data, dan argumen: bukti bahwa hasil berasal dari data dan kode ini."""
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return ""
    import importlib.metadata as im
    paket = {}
    for k in ["pandas", "numpy", "scipy", "scikit-learn", "xgboost", "lightgbm", "catboost", "matplotlib"]:
        try:
            paket[k] = im.version(k)
        except Exception:
            paket[k] = None
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
    meta = dict(
        dijalankan=datetime.now().astimezone().isoformat(timespec="seconds"),
        perintah=" ".join(sys.argv),
        argumen=vars(a),
        git_commit=sh(["git", "rev-parse", "HEAD"]),
        git_status_bersih=sh(["git", "status", "--porcelain", "--", "eksperimen_ukuran_data.py", "btcpred",
                              "config.py"]) == "",
        sha256_script=sha256(__file__),
        python=sys.version.split()[0], os=platform.platform(), cpu=cpu, jumlah_core=__import__("os").cpu_count(),
        paket=paket,
        data=dict(file=str(a.csv), sha256=sha256(a.csv), baris_file=int(len(w)),
                  baris_dipakai=int(total), baris_1=str(w.iloc[0]), baris_terakhir_dipakai=str(w.iloc[total - 1])),
        seed=C.SEED, model=MODELS, setelan="bawaan (tanpa optimasi)", harga=C.HARGA["candle"],
    )
    f = out / f"metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"Metadata: {f}")
    log(f"  git commit {meta['git_commit'][:7] or '-'} | python {meta['python']} | {meta['cpu']} "
        f"({meta['jumlah_core']} core)")
    log(f"  data {Path(a.csv).name} | sha256 {meta['data']['sha256'][:16]}... | "
        f"{meta['data']['baris_file']:,} baris, dipakai {total:,}")


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", default=C.CANDLE_1M, help="CSV candle 1 menit (ekspor collector)")
    a.add_argument("--total", type=int, default=90000, help="total baris candle 1 menit")
    a.add_argument("--step", type=int, default=5000, help="kenaikan ukuran (baris)")
    a.add_argument("--ukuran", nargs="+", type=int, help="daftar ukuran manual, mis. 5000 10000")
    a.add_argument("--pasangan", nargs="+", help="mis. candle_5m:5 candle_1m:1 (bawaan: 9 pasangan)")
    a.add_argument("--splits", nargs="+", type=float, default=[0.8, 0.7, 0.6], help="porsi data latih")
    a.add_argument("--tanpa-kontrol", action="store_true", help="lewati skema kontrol uji tetap")
    a.add_argument("--out", default="hasil_ukuran_data")
    a.add_argument("--ringkas-saja", action="store_true")
    a.add_argument("--cek-ulang", type=int, metavar="K",
                   help="jalankan ulang K sel acak dari hasil tersimpan dan bandingkan (bukti reproduksi)")
    return a.parse_args()


def lbl(n):
    return f"{n // 1000}K" if n % 1000 == 0 else f"{n / 1000:.1f}K"


def slbl(sp):
    return f"{round(sp * 100)}:{round((1 - sp) * 100)}"


# ---------------------------------------------------------------------------
# latih, evaluasi, diagnosis
# ---------------------------------------------------------------------------
def latih_uji(dev, test, feats):
    """Latih 4 model setelan bawaan; kembalikan metrik dan error per bar data uji."""
    h_now, h_true = test["harga_now"].values, test["harga_next"].values
    m_naive = E.metrics(h_true, h_now, np.zeros(len(test)), h_now)
    hasil = {"Naive": dict(MAE_Rp=m_naive["MAE_Rp"], RMSE_Rp=m_naive["RMSE_Rp"],
                           MAPE_pct=m_naive["MAPE_pct"], MAE_vs_naive_pct=0.0, RMSE_vs_naive_pct=0.0,
                           std_pred_return=0.0, detik=0.0)}
    err = {}
    for model in MODELS:
        t0 = time.time()
        mdl = M.make(model, M.DEFAULT[model], "l2", C.SEED)
        mdl.fit(dev[feats], dev["target"])
        r = mdl.predict(test[feats])
        p = h_now * np.exp(r)
        met = E.metrics(h_true, p, r, h_now)
        hasil[model] = dict(MAE_Rp=met["MAE_Rp"], RMSE_Rp=met["RMSE_Rp"], MAPE_pct=met["MAPE_pct"],
                            MAE_vs_naive_pct=(met["MAE_Rp"] / m_naive["MAE_Rp"] - 1) * 100,
                            RMSE_vs_naive_pct=(met["RMSE_Rp"] / m_naive["RMSE_Rp"] - 1) * 100,
                            std_pred_return=float(np.std(r)), detik=time.time() - t0)
        err[model] = np.abs(h_true - p)
    return hasil, err


def keyakinan(err, blok):
    """Circular block bootstrap: % sampel di mana pemenang tetap MAE terkecil."""
    A = np.vstack([err[m] for m in MODELS])
    n = A.shape[1]
    menang = int(np.argmin(A.mean(1)))
    rng = np.random.default_rng(C.SEED)
    k = int(np.ceil(n / blok))
    cs = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(np.hstack([A, A]), 1)], 1)
    hit = 0
    for _ in range(N_BOOT):
        mulai = rng.integers(0, n, k)
        # jumlah tiap blok dari cumulative sum (cepat); blok terakhir dipotong agar total n bar
        pj = np.full(k, blok)
        pj[-1] = n - blok * (k - 1)
        s = (cs[:, mulai + pj] - cs[:, mulai]).sum(1)
        hit += int(np.argmin(s) == menang)
    return hit / N_BOOT * 100


def kondisi(dev, test):
    r_uji = np.log(test["harga_next"] / test["harga_now"])
    r_lat = np.log(dev["harga_next"] / dev["harga_now"])
    return dict(
        tren_uji_pct=(test["harga_now"].iloc[-1] / test["harga_now"].iloc[0] - 1) * 100,
        vol_uji_pct=r_uji.std() * 100,
        vol_latih_pct=r_lat.std() * 100,
        rasio_vol_uji_latih=r_uji.std() / r_lat.std(),
        pct_harga_tetap_uji=(np.abs(test["harga_next"] - test["harga_now"]) < 1).mean() * 100,
        autokorelasi_lag1_uji=test["ret_lag1"].autocorr(1),
        naive_MAE_Rp=np.abs(test["harga_next"] - test["harga_now"]).mean())


# ---------------------------------------------------------------------------
# menjalankan
# ---------------------------------------------------------------------------
def file_hasil(out, ds, hz):
    return out / f"hasil_{ds}_h{hz}.csv", out / f"kondisi_{ds}_h{hz}.csv"


def baca_semua(out, awalan):
    """Gabungkan semua file hasil_*.csv (atau kondisi_*.csv) di folder keluaran."""
    fs = sorted(out.glob(f"{awalan}_candle_*.csv"))
    return pd.concat([pd.read_csv(x) for x in fs], ignore_index=True) if fs else pd.DataFrame()


def baca_waktu(a):
    w = pd.to_datetime(pd.read_csv(a.csv, usecols=["waktu_utc"])["waktu_utc"]).dt.floor("1min")
    w = w.drop_duplicates().sort_values().reset_index(drop=True)      # baris nomor 1 = w[0]
    return w, min(a.total, len(w))


def siapkan(a, w, total, ds, hz):
    """Bentuk dataset satu pasangan dari baris 1 s.d. baris `total`. Mengembalikan
    (feats, blok, potong) dengan potong(n, split) -> (data latih, data uji)."""
    info = C.DATA[ds]
    jenis, tf = info["jenis"], info["tf_menit"]
    start = str(w.iloc[0])
    raw, _ = D.load(a.csv, jenis, tf, C.HARGA[jenis], start, str(w.iloc[total - 1]),
                    sumber_tf=info.get("sumber_tf"))
    data, feats, hb = D.build(raw, jenis, tf, hz, C.N_LAG, C.WINDOWS_MNT, start)
    hzd = pd.Timedelta(minutes=hz)

    def potong(n, sp):
        """n baris pertama; target (t + h) harus masih di dalam n baris itu."""
        akhir = w.iloc[n - 1].floor(f"{tf}min")
        sub = data[data.index + hzd <= akhir]
        t_u = sub.index[int(np.floor(sp * len(sub)))]
        dev = sub[sub.index + hzd < t_u]
        test = sub[sub.index >= t_u]
        assert (dev.index + hzd < t_u).all(), "purging gagal"
        return dev, test

    return feats, max(hb, 60 // tf), potong


def ambil_sel(potong, skema, n, sp, total):
    dev, test = potong(n, sp)
    if skema == "uji_tetap":
        dev_tot, test_tot = potong(total, sp)
        dev, test = dev_tot.iloc[-len(dev):], test_tot
    return dev, test


def jalankan(a, out):
    done = set()
    h = baca_semua(out, "hasil")
    if len(h):
        done = set(map(tuple, h[KUNCI].drop_duplicates().values.tolist()))

    w, total = baca_waktu(a)
    if len(w) < a.total:
        log(f"PERINGATAN: file hanya {len(w):,} baris, bukan {a.total:,}. Dipakai {total:,}.")
    tulis_metadata(a, out, w, total)
    ukuran = sorted(n for n in (a.ukuran or range(a.step, total + 1, a.step)) if n <= total)
    if not a.ukuran and total not in ukuran:
        ukuran.append(total)
    pasangan = [(p.split(":")[0], int(p.split(":")[1])) for p in a.pasangan] if a.pasangan else PASANGAN
    pasangan = [(d, h_) for d, h_ in pasangan if h_ % C.DATA[d]["tf_menit"] == 0]
    skemas = ["utama"] + ([] if a.tanpa_kontrol else ["uji_tetap"])
    log(f"Data baris 1 = {w.iloc[0]} s.d. baris {total:,} = {w.iloc[total - 1]}")
    log(f"Ukuran: {', '.join(lbl(n) for n in ukuran)} | split: {', '.join(slbl(s) for s in a.splits)} | "
        f"{len(pasangan)} pasangan | skema: {', '.join(skemas)}")

    # rencana + bobot (perkiraan beban latih) untuk ETA
    rencana = [(ds, hz, sp, n, sk) for ds, hz in pasangan for sp in a.splits for n in ukuran for sk in skemas]
    bobot = {r: r[3] * r[2] / C.DATA[r[0]]["tf_menit"] for r in rencana}
    sisa = [r for r in rencana if (r[4], r[0], r[1], r[2], r[3]) not in done]
    tot_b, b_selesai = sum(bobot[r] for r in sisa), 0.0
    log(f"Rencana {len(rencana)} sel x 4 model; sudah selesai {len(rencana) - len(sisa)}, sisa {len(sisa)}.")
    t_all, ke = time.time(), len(rencana) - len(sisa)

    for ds, hz in pasangan:
        if not any(r[0] == ds and r[1] == hz for r in sisa):
            continue
        feats, blok, potong = siapkan(a, w, total, ds, hz)
        f, fk = file_hasil(out, ds, hz)
        log(f"\n##### {ds} h{hz} (harga {C.HARGA['candle']}, {len(feats)} fitur, blok bootstrap {blok} bar)")
        for sp in a.splits:
            for n in ukuran:
                for skema in skemas:
                    if (skema, ds, hz, sp, n) in done:
                        continue
                    ke += 1
                    dev, test = ambil_sel(potong, skema, n, sp, total)
                    if len(test) < 30 or len(dev) < 100:
                        log(f"  [{ke}/{len(rencana)}] lewati {lbl(n)} {slbl(sp)} {skema}: data terlalu sedikit")
                        continue
                    hasil, err = latih_uji(dev, test, feats)
                    yk = keyakinan(err, blok)
                    waktu = datetime.now().astimezone().isoformat(timespec="seconds")
                    rows = [dict(skema=skema, dataset=ds, horizon_menit=hz, split=sp, ukuran=n,
                                 harga=C.HARGA["candle"], model=m, n_latih=len(dev),
                                 latih_mulai=str(dev.index.min()), latih_akhir=str(dev.index.max()),
                                 n_uji=len(test), uji_mulai=str(test.index.min()), uji_akhir=str(test.index.max()),
                                 keyakinan_pemenang_pct=yk, waktu_selesai=waktu, **met) for m, met in hasil.items()]
                    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
                    if skema == "utama":
                        kd = dict(dataset=ds, horizon_menit=hz, split=sp, ukuran=n, n_latih=len(dev),
                                  n_uji=len(test), uji_mulai=str(test.index.min()),
                                  uji_akhir=str(test.index.max()), **kondisi(dev, test))
                        pd.DataFrame([kd]).to_csv(fk, mode="a", header=not fk.exists(), index=False)
                    b_selesai += bobot[(ds, hz, sp, n, skema)]
                    lalu = time.time() - t_all
                    eta = lalu / b_selesai * (tot_b - b_selesai) if b_selesai else 0
                    mv = {m: hasil[m]["MAE_vs_naive_pct"] for m in MODELS}
                    best = min(mv, key=mv.get)
                    log(f"  [{ke}/{len(rencana)}] {ds} h{hz} {slbl(sp)} {lbl(n):>5s} {skema:9s} "
                        f"latih {len(dev):>6,} uji {len(test):>6,} | "
                        + " ".join(f"{m[:4]} {v:+7.3f}" for m, v in mv.items())
                        + f" | {best} ({yk:.0f}%) | sisa ±{eta / 60:.0f} mnt")
    log(f"\nSelesai dalam {(time.time() - t_all) / 60:.1f} menit.")


def cek_ulang(a, out, k):
    """Bukti: jalankan ulang k sel acak dari hasil tersimpan dan bandingkan MAE-nya."""
    h = baca_semua(out, "hasil").drop_duplicates(KUNCI + ["model"], keep="last")
    sel = h[KUNCI].drop_duplicates().sample(min(k, len(h[KUNCI].drop_duplicates())), random_state=None)
    w, total = baca_waktu(a)
    log(f"Cek ulang {len(sel)} sel acak dari {out}/hasil_*.csv:")
    beda_maks = 0.0
    for _, r in sel.iterrows():
        feats, _, potong = siapkan(a, w, total, r.dataset, int(r.horizon_menit))
        dev, test = ambil_sel(potong, r.skema, int(r.ukuran), float(r.split), total)
        hasil, _ = latih_uji(dev, test, feats)
        lama = h[(h[KUNCI] == r[KUNCI].values).all(1)].set_index("model").MAE_Rp
        beda = {m: abs(hasil[m]["MAE_Rp"] - lama[m]) for m in MODELS + ["Naive"]}
        beda_maks = max(beda_maks, max(beda.values()))
        log(f"  {r.skema:9s} {r.dataset} h{int(r.horizon_menit)} {slbl(r.split)} {lbl(int(r.ukuran)):>5s} | "
            + " ".join(f"{m[:4]} {lama[m]:,.0f}->{hasil[m]['MAE_Rp']:,.0f}" for m in MODELS)
            + f" | selisih maks Rp{max(beda.values()):,.4f}")
    log(f"Selisih MAE terbesar: Rp{beda_maks:,.4f} "
        + ("-> hasil terulang sama (OK)" if beda_maks < 1 else
           "-> ada selisih; cek versi paket/CPU di metadata (CatBoost/LightGBM bisa sedikit beda antar-mesin)"))


# ---------------------------------------------------------------------------
# ringkasan dan analisis pola
# ---------------------------------------------------------------------------
def tabel_pemenang(h):
    m = h[h.model != "Naive"]
    pv = m.pivot_table(index=KUNCI, columns="model", values="MAE_vs_naive_pct")[MODELS].dropna()
    sd = m.pivot_table(index=KUNCI, columns="model", values="std_pred_return")[MODELS]
    yk = m.groupby(KUNCI).keyakinan_pemenang_pct.first()
    s = np.sort(pv.values, 1)
    rank = pv.rank(axis=1, method="min")
    t = pd.DataFrame({"pemenang": pv.idxmin(1), "MAE_vs_naive": pv.min(1),
                      "peringkat_2": pv.apply(lambda r: r.sort_values().index[1], axis=1),
                      "selisih_poin": s[:, 1] - s[:, 0], "keyakinan_pct": yk.reindex(pv.index),
                      "kalahkan_naive": pv.min(1) < 0,
                      "pemenang_paling_kalem": pv.idxmin(1) == sd.reindex(pv.index).idxmin(1)},
                     index=pv.index)
    return pv, rank, t


def kendall_w(pv):
    from scipy.stats import rankdata
    if len(pv) < 3:
        return np.nan
    R = np.array([rankdata(r) for r in pv.values])
    k, nm = R.shape
    return 12 * ((R.sum(0) - R.sum(0).mean()) ** 2).sum() / (k ** 2 * (nm ** 3 - nm))


def ringkas(out):
    from scipy.stats import spearmanr
    h = baca_semua(out, "hasil").drop_duplicates(KUNCI + ["model"], keep="last")
    if h.empty:
        log(f"Belum ada hasil di {out}.")
        return
    h.to_csv(out / "hasil_gabungan.csv", index=False)
    pv_all, rank_all, pem_all = tabel_pemenang(h)
    T = []

    # ---------- 1. tabel per konfigurasi ----------
    for skema in [x for x in ["utama", "uji_tetap"] if x in set(pem_all.index.get_level_values("skema"))]:
        pem = pem_all.xs(skema, level="skema")
        pem.round(4).to_csv(out / f"pemenang_{skema}.csv")
        T.append(f"\n{'=' * 90}\n" + {"utama": "SKEMA UTAMA: tiap ukuran diuji di bagian akhirnya sendiri",
                                       "uji_tetap": "KONTROL UJI TETAP: jumlah latih sama, blok uji sama untuk semua ukuran"}[skema]
                 + f"\n{'=' * 90}")
        T.append("Pemenang per ukuran (huruf: X=XGBoost, L=LightGBM, C=CatBoost, A=AdaBoost; "
                 "huruf kecil = tidak meyakinkan, bootstrap < 80%):")
        kode = {"XGBoost": "X", "LightGBM": "L", "CatBoost": "C", "AdaBoost": "A"}
        uk = sorted(pem.index.get_level_values("ukuran").unique())
        T.append(f"{'pasangan':16s}{'split':>7s}  " + " ".join(f"{lbl(n):>5s}" for n in uk)
                 + "   ganti   W")
        for (ds, hz, sp), g in pem.groupby(level=["dataset", "horizon_menit", "split"]):
            g = g.droplevel(["dataset", "horizon_menit", "split"]).reindex(uk)
            sel = [("" if pd.isna(r.pemenang) else
                    (kode[r.pemenang] if r.keyakinan_pct >= 80 else kode[r.pemenang].lower())) for _, r in g.iterrows()]
            ganti = int((g.pemenang.dropna() != g.pemenang.dropna().shift()).sum() - 1)
            W = kendall_w(pv_all.xs((skema, ds, hz, sp), level=["skema", "dataset", "horizon_menit", "split"]))
            T.append(f"{ds + ' h' + str(hz):16s}{slbl(sp):>7s}  " + " ".join(f"{s:>5s}" for s in sel)
                     + f"   {ganti:>5d}  {W:4.2f}")
        T.append("(ganti = berapa kali pemenang berganti dari ukuran kecil ke besar; "
                 "W = Kendall's W, 1 = urutan 4 model selalu sama, 0 = acak)")
        T.append("\nJumlah menang per model: " + ", ".join(
            f"{k} {v}" for k, v in pem.pemenang.value_counts().reindex(MODELS, fill_value=0).items())
                 + f" (dari {len(pem)} sel)")
        T.append("Rata-rata peringkat: " + ", ".join(
            f"{k} {v:.2f}" for k, v in rank_all.xs(skema, level="skema").mean().sort_values().items()))
        T.append(f"Pemenang mengalahkan Naive di {int(pem.kalahkan_naive.sum())} dari {len(pem)} sel.")

        # pemenang menurut faktor
        p = pem.reset_index()
        p["rentang_ukuran"] = pd.cut(p.ukuran, [0, 30000, 60000, 10 ** 9],
                                     labels=["5K-30K", "35K-60K", ">60K"], include_lowest=True)
        for faktor, judul in [("horizon_menit", "horizon (menit)"), ("dataset", "dataset"),
                              ("split", "split"), ("rentang_ukuran", "rentang ukuran data")]:
            ct = pd.crosstab(p[faktor], p.pemenang).reindex(columns=MODELS, fill_value=0)
            if faktor == "split":
                ct.index = [slbl(s) for s in ct.index]
            T.append(f"\nPemenang menurut {judul}:\n{ct.to_string()}")

    # ---------- 2. analisis penyebab ----------
    T.append(f"\n{'=' * 90}\nANALISIS PENYEBAB\n{'=' * 90}")
    if "utama" in pem_all.index.get_level_values("skema"):
        pu = pem_all.xs("utama", level="skema")
        grp = ["dataset", "horizon_menit", "split"]
        gu = pu.groupby(level=grp).pemenang.apply(lambda s: int((s != s.shift()).sum() - 1))
        Wu = pd.Series({k: kendall_w(pv_all.xs(("utama",) + k, level=["skema"] + grp)) for k in gu.index})
        T.append(f"Skema utama: rata-rata pemenang berganti {gu.mean():.1f} kali per konfigurasi; "
                 f"rata-rata Kendall's W {Wu.mean():.2f}.")
        if "uji_tetap" in pem_all.index.get_level_values("skema"):
            pk = pem_all.xs("uji_tetap", level="skema")
            gk = pk.groupby(level=grp).pemenang.apply(lambda s: int((s != s.shift()).sum() - 1))
            Wk = pd.Series({k: kendall_w(pv_all.xs(("uji_tetap",) + k, level=["skema"] + grp)) for k in gk.index})
            sama = (pu.pemenang == pk.pemenang.reindex(pu.index)).mean() * 100
            T.append(f"Kontrol uji tetap: rata-rata berganti {gk.mean():.1f} kali; rata-rata W {Wk.mean():.2f}. "
                     f"Pemenang kedua skema sama di {sama:.0f}% sel.")
            T.append("1. PERIODE UJI (kondisi pasar): " + (
                "pemenang jauh lebih stabil bila periode uji ditahan sama. Sebagian besar pergantian "
                "pemenang di skema utama disebabkan periode uji yang ikut bergeser."
                if gu.mean() - gk.mean() >= 0.5 else
                "pemenang hampir sama seringnya berganti di kontrol. Periode uji bukan penyebab utama."))
            T.append("2. JUMLAH DATA LATIH: " + (
                f"di kontrol (periode uji sama), pemenang masih berganti rata-rata {gk.mean():.1f} kali, "
                "jadi jumlah data latih ikut mengubah model terbaik."
                if gk.mean() >= 1 else "di kontrol pemenang hampir tidak berganti, jadi jumlah data latih "
                                       "tidak banyak mengubah model terbaik."))
        lemah = (pu.keyakinan_pct < 80).mean() * 100
        T.append(f"3. NOISE: {lemah:.0f}% sel punya pemenang tidak meyakinkan (bootstrap < 80%); selisih "
                 f"pemenang ke peringkat 2 median {pu.selisih_poin.median():.3f} poin persen. "
                 + ("Pergantian di sel-sel ini bisa hanya kebetulan." if lemah >= 20 else
                    "Sebagian besar kemenangan cukup meyakinkan."))
        m = h[(h.model != "Naive")]
        rho = spearmanr(m.std_pred_return, m.MAE_vs_naive_pct)[0]
        kalem = pu.pemenang_paling_kalem.mean() * 100
        T.append(f"4. SEBARAN PREDIKSI: di {kalem:.0f}% sel, pemenang adalah model dengan prediksi paling "
                 f"kalem (std return prediksi terkecil). Korelasi Spearman sebaran prediksi vs MAE vs Naive "
                 f"= {rho:+.2f}. " + ("Tanpa optimasi, model yang tebakannya paling berani cenderung overfit "
                                      "noise, sehingga model paling kalem sering menang." if rho > 0.3 else ""))
        kd0 = baca_semua(out, "kondisi")
        if len(kd0):
            kd = kd0.drop_duplicates(grp + ["ukuran"], keep="last").set_index(grp + ["ukuran"])
            var = ["tren_uji_pct", "vol_uji_pct", "rasio_vol_uji_latih", "pct_harga_tetap_uji",
                   "autokorelasi_lag1_uji"]
            gab = kd[var].join(pu[["pemenang"]], how="inner")
            T.append("5. KONDISI DATA UJI: rata-rata kondisi saat tiap model menang (skema utama):")
            T.append(gab.groupby("pemenang")[var].mean().reindex(MODELS).round(3).to_string())
            pvu = pv_all.xs("utama", level="skema")
            kor = pd.DataFrame({mm: {v: spearmanr(kd[v].reindex(pvu.index), pvu[mm], nan_policy="omit")[0]
                                     for v in var} for mm in MODELS})
            kor.loc["n_latih"] = [spearmanr(kd["n_latih"].reindex(pvu.index), pvu[mm], nan_policy="omit")[0]
                                  for mm in MODELS]
            T.append("\n   Korelasi Spearman kondisi vs MAE vs Naive tiap model, semua sel skema utama "
                     "(negatif = model makin unggul saat kondisi naik):")
            T.append(kor.round(2).to_string())
    s = "\n".join(T)
    (out / "pola.txt").write_text(s + "\n")
    log(s)
    grafik(out, pv_all, pem_all)


def grafik(out, pv_all, pem_all):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except Exception as e:
        log(f"(grafik tidak dibuat: {e})")
        return
    warna = {"XGBoost": "#2a6fdb", "LightGBM": "#2e9e5b", "CatBoost": "#e08a1e", "AdaBoost": "#c0392b"}
    ada = set(pem_all.index.get_level_values("skema"))
    skemas = [s_ for s_ in ["utama", "uji_tetap"] if s_ in ada]
    n_baris = len(pem_all.droplevel("ukuran").index.unique()) // max(len(skemas), 1)
    n_uk = len(pem_all.index.get_level_values("ukuran").unique())
    # peta pemenang
    fig, axs = plt.subplots(1, len(skemas), figsize=(max(5, 0.35 * n_uk + 2.5) * len(skemas),
                                                     0.3 * n_baris + 2.2), dpi=150, squeeze=False)
    for ax, sk in zip(axs[0], skemas):
        pem = pem_all.xs(sk, level="skema")
        uk = sorted(pem.index.get_level_values("ukuran").unique())
        baris = list(pem.droplevel("ukuran").index.unique())
        M_ = np.full((len(baris), len(uk)), np.nan)
        Y = np.full_like(M_, np.nan)
        for i, b in enumerate(baris):
            g = pem.loc[b].reindex(uk)
            M_[i] = [MODELS.index(x) if isinstance(x, str) else np.nan for x in g.pemenang]
            Y[i] = g.keyakinan_pct.values
        ax.imshow(M_, cmap=ListedColormap([warna[m] for m in MODELS]), vmin=-.5, vmax=3.5, aspect="auto")
        for i in range(len(baris)):
            for j in range(len(uk)):
                if not np.isnan(Y[i, j]) and Y[i, j] < 80:
                    ax.text(j, i, "?", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
        ax.set_xticks(range(len(uk)), [lbl(n) for n in uk], fontsize=7, rotation=90)
        ax.set_yticks(range(len(baris)), [f"{d} h{h_} {slbl(s)}" for d, h_, s in baris], fontsize=7)
        ax.set_title({"utama": "Skema utama", "uji_tetap": "Kontrol uji tetap"}[sk], fontsize=10)
        ax.set_xlabel("Ukuran data (baris candle 1 menit, dari baris 1)", fontsize=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=warna[m], label=m) for m in MODELS], loc="lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.suptitle("Model terbaik (MAE terkecil) per ukuran data — '?' = tidak meyakinkan (bootstrap < 80%)",
                 fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .97))
    fig.savefig(out / "peta_pemenang.png")
    plt.close(fig)
    # kurva per pasangan (skema utama)
    if "utama" in skemas:
        pu = pv_all.xs("utama", level="skema")
        for (ds, hz), g in pu.groupby(level=["dataset", "horizon_menit"]):
            sps = sorted(g.index.get_level_values("split").unique(), reverse=True)
            fig, axs = plt.subplots(1, len(sps), figsize=(5 * len(sps), 3.6), dpi=150, squeeze=False, sharey=True)
            for ax, sp in zip(axs[0], sps):
                x = g.xs(sp, level="split").droplevel(["dataset", "horizon_menit"])
                for mm in MODELS:
                    ax.plot(x.index / 1000, x[mm], marker="o", ms=3, lw=1.4, color=warna[mm], label=mm)
                ax.axhline(0, color="#555", lw=1, ls="--")
                ax.set_title(f"{ds} h{hz}, split {slbl(sp)}", fontsize=9)
                ax.set_xlabel("ribu baris", fontsize=8)
                ax.grid(alpha=.3)
            axs[0, 0].set_ylabel("MAE vs Naive (%)", fontsize=8)
            axs[0, 0].legend(fontsize=7, frameon=False)
            fig.tight_layout()
            fig.savefig(out / f"kurva_{ds}_h{hz}.png")
            plt.close(fig)
    log(f"\nGrafik: {out / 'peta_pemenang.png'} dan kurva_*.png")


def main():
    global _LOG
    a = parse()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = "cek_ulang" if a.cek_ulang else ("ringkas" if a.ringkas_saja else "jalan")
    _LOG = out / f"log_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log(f"=== eksperimen_ukuran_data.py | mode {mode} | {datetime.now().astimezone().isoformat(timespec='seconds')}")
    log(f"Perintah: {' '.join(sys.argv)}")
    if a.cek_ulang:
        cek_ulang(a, out, a.cek_ulang)
        return
    if not a.ringkas_saja:
        jalankan(a, out)
    ringkas(out)
    log(f"Log tersimpan: {_LOG}")


if __name__ == "__main__":
    main()
