"""
İP 5 - LightGBM ana modeli (Hafta 8)

Adımlar (her biri ayrı komut; yarım kalırsa kaldığı yerden devam eder):

  ablasyon   25 ve 28 öznitelikli sürümler (ve 17 öznitelikli taban) sabit hiperparametre ve sabit tohumla
             üç kronolojik katmanda karşılaştırılır (rapor 4.8.5, madde 1).
  ara        rastgele arama: öğrenme oranı, yaprak sayısı, yaprak başına en az örnek; ağaç sayısı erken
             durdurmayla bulunur. --kok ana  -> katmanlar 19.06.2015'te biter (test için)
                                    --kok ufuk -> katmanlar 08.05.2015'te biter (ufuk analizi için)
  secim      arama sonucundan en düşük ortalama doğrulama RMSPE'li ayarı seçer.
  nihai      seçilen ayarla 21 kayan kökenli pencerede (K1-K3, RO01-RO17, Test) model eğitir ve tahminleri
             tahmin sözleşmesine uygun yazar. Test penceresi bu adımda tek kez değerlendirilir.
  ufuk       H = 7, 28, 42, 84 için 08.05.2015 kökenli ufuk analizi.

Girdi : 05_promosyon_duzeltmesi.py çıktısı (data/oznitelikler_v2/oznitelikler_H*.parquet)
Çıktı : data/lgbm/*.json, data/lgbm/tahmin_*.parquet

Kullanım:
  python src/07_lightgbm_modeli.py ablasyon
  python src/07_lightgbm_modeli.py ara --kok ana
  python src/07_lightgbm_modeli.py secim --kok ana
  python src/07_lightgbm_modeli.py nihai
  python src/07_lightgbm_modeli.py ufuk      # ayar secim_ana.json'dan alınır (ufuk için ayrı arama yapılmadı)
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

_KOK = Path(__file__).resolve().parent
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))
import ortak

OZN_DIR = Path("data/oznitelikler_v2")
LGBM_DIR = Path("data/lgbm")
TAHMIN_DIR = Path("data/tahminler")

F17 = ["Store", "DayOfWeek", "Promo", "StateHoliday_kod", "SchoolHoliday", "StoreType_kod", "Assortment_kod",
       "CompetitionDistance", "CompetitionOpenMonths", "Promo2", "Promo2Active", "Year", "Month", "Day",
       "WeekOfYear", "IsMonthStart", "IsMonthEnd"]
F8 = ["PromoGunu", "TatileKalanGun", "TatildenGecenGun", "SatisGecikme", "SatisOrt7", "SatisOrt28",
      "SatisOrt91", "MagazaGunOrt"]
F3 = ["PromoGecikme", "PromoUyumsuz", "SatisGecikmePromoDuz"]
OZNITELIK_KUMELERI = {"17": F17, "25": F17 + F8, "28": F17 + F8 + F3}

TOHUM = 42
MAKS_TUR = 2000
ERKEN_DURDURMA = 50

TABAN = dict(objective="regression", metric="l2", bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
             num_threads=1, verbose=-1, seed=TOHUM, deterministic=True, force_row_wise=True)
VARSAYILAN = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=50)

_onbellek = {}


def tablo(H: int) -> pd.DataFrame:
    if H not in _onbellek:
        _onbellek.clear()
        _onbellek[H] = pd.read_parquet(OZN_DIR / f"oznitelikler_H{H}.parquet")
    return _onbellek[H]


def adaylar(n: int = 6) -> dict:
    """Rastgele arama adayları (tohum sabit) + varsayılan ayar."""
    rng = np.random.RandomState(TOHUM)
    sonuc = {"varsayilan": dict(VARSAYILAN)}
    gorulen = [tuple(VARSAYILAN.values())]
    i = 1
    while i <= n:
        ayar = dict(learning_rate=float(rng.choice([0.05, 0.1])),
                    num_leaves=int(rng.choice([31, 63, 127, 255])),
                    min_data_in_leaf=int(rng.choice([20, 50, 100, 200])))
        if tuple(ayar.values()) in gorulen:   # aynı ayarı iki kez eğitmemek için yeniden çek
            continue
        gorulen.append(tuple(ayar.values()))
        sonuc[f"a{i}"] = ayar
        i += 1
    return sonuc


def katman_listesi(kok: str, H: int) -> list:
    bas = ortak.TEST_BASLANGIC if kok == "ana" else ortak.UFUK_ANALIZI_BASLANGIC
    return ortak.katmanlar(H, bas)


def hazirla(d: pd.DataFrame, X: list, bas, bit):
    s = d[d["egitim_mi"] & (d["Date"] >= bas) & (d["Date"] <= bit)]
    return s[X], s["LogSales"].values, s


def egit_ve_ogren(d, X, ayar, egitim_bitis, dog=None, tur=None):
    """Eğitim: Date <= egitim_bitis. dog verilirse erken durdurma ile ağaç sayısı belirlenir."""
    Xtr, ytr, _ = hazirla(d, X, pd.Timestamp("2013-01-01"), egitim_bitis)
    p = {**TABAN, **ayar}
    ds = lgb.Dataset(Xtr, ytr)
    if dog is not None:
        Xv, yv, sv = hazirla(d, X, dog[0], dog[1])
        dv = lgb.Dataset(Xv, yv, reference=ds)
        m = lgb.train(p, ds, MAKS_TUR, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(ERKEN_DURDURMA, verbose=False)])
        tahmin = np.expm1(m.predict(Xv, num_iteration=m.best_iteration))
        met = ortak.metrikler(sv["Sales"].values, tahmin)
        return m, {"best_iter": int(m.best_iteration), "n_egitim": int(len(Xtr)), **met}
    m = lgb.train(p, ds, int(tur))
    return m, {"n_egitim": int(len(Xtr))}


def durum_oku(yol: Path) -> dict:
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {}


def durum_yaz(yol: Path, d: dict):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


class Sure:
    def __init__(self, saniye):
        self.t0 = time.time()
        self.s = saniye

    def doldu(self):
        return (time.time() - self.t0) > self.s


def cv_isleri(kok, H, kume, cfg_ad, ayar, sure: Sure, yol: Path):
    """Bir ayar için üç katmanda erken durdurmalı doğrulama; sonuçları yol dosyasına ekler."""
    durum = durum_oku(yol)
    d = tablo(H)
    X = OZNITELIK_KUMELERI[kume]
    bitti = True
    for k in katman_listesi(kok, H):
        anahtar = f"{kok}|H{H}|{kume}|{cfg_ad}|{k['ad']}"
        if anahtar in durum:
            continue
        if sure.doldu():
            bitti = False
            break
        t = time.time()
        _, sonuc = egit_ve_ogren(d, X, ayar, k["egitim_bitis"], (k["dogrulama_baslangic"], k["dogrulama_bitis"]))
        sonuc["sure_s"] = round(time.time() - t, 1)
        durum[anahtar] = sonuc
        durum_yaz(yol, durum)
        print(f"  {anahtar}: RMSPE={sonuc['RMSPE']:.4f} agac={sonuc['best_iter']} ({sonuc['sure_s']} sn)", flush=True)
    return bitti


def ort_rmspe(durum, kok, H, kume, cfg_ad):
    r = [durum.get(f"{kok}|H{H}|{kume}|{cfg_ad}|K{i}") for i in (1, 2, 3)]
    if any(x is None for x in r):
        return None
    return float(np.mean([x["RMSPE"] for x in r])), int(round(np.mean([x["best_iter"] for x in r])))


def cmd_ablasyon(args):
    yol = LGBM_DIR / "cv_sonuc.json"
    sure = Sure(args.sure)
    for kume in ("17", "25", "28"):
        if not cv_isleri("ana", 42, kume, "varsayilan", VARSAYILAN, sure, yol):
            print("süre doldu, tekrar çalıştırın")
            return
    durum = durum_oku(yol)
    print("\nAblasyon (H=42, ana katmanlar, sabit ayar, tohum 42):")
    for kume in ("17", "25", "28"):
        r = [durum[f"ana|H42|{kume}|varsayilan|K{i}"]["RMSPE"] for i in (1, 2, 3)]
        print(f"  {kume} öznitelik: K1={r[0]:.4f} K2={r[1]:.4f} K3={r[2]:.4f} ort={np.mean(r):.4f}")


def cmd_ara(args):
    yol = LGBM_DIR / "cv_sonuc.json"
    sure = Sure(args.sure)
    for ad, ayar in adaylar(args.n).items():
        if not cv_isleri(args.kok, 42, "28", ad, ayar, sure, yol):
            print("süre doldu, tekrar çalıştırın")
            return
    print("arama tamamlandı")


def cmd_secim(args):
    durum = durum_oku(LGBM_DIR / "cv_sonuc.json")
    tablo_ = []
    for ad, ayar in adaylar(args.n).items():
        r = ort_rmspe(durum, args.kok, 42, "28", ad)
        if r:
            tablo_.append((ad, ayar, r[0], r[1]))
    tablo_.sort(key=lambda x: x[2])
    print(f"Rastgele arama sonucu (kök={args.kok}, 28 öznitelik, H=42):")
    for ad, ayar, o, n in tablo_:
        print(f"  {ad:11s} {ayar}  ort RMSPE={o:.4f}  ort ağaç={n}")
    ad, ayar, o, n = tablo_[0]
    kat = {k: durum[f"{args.kok}|H42|28|{ad}|{k}"] for k in ("K1", "K2", "K3")}
    durum_yaz(LGBM_DIR / f"secim_{args.kok}.json",
              {"ad": ad, "ayar": ayar, "ort_rmspe": o, "n_agac": n, "katmanlar": kat,
               "tum_adaylar": [{"ad": a, "ayar": y, "ort_rmspe": r, "ort_agac": nn} for a, y, r, nn in tablo_]})
    print(f"\nSeçilen: {ad} {ayar} -> n_agac={n}")


def tahmin_cercevesi(d, model, X, bas, bit, model_ad, H, origin, split):
    s = d[(d["Date"] >= bas) & (d["Date"] <= bit)].copy()
    ham = np.expm1(model.predict(s[X]))
    tahmin = np.where(s["Open"].values == 1, np.maximum(ham, 0.0), 0.0)
    return pd.DataFrame({
        "Store": s["Store"].astype(int).values, "Date": pd.to_datetime(s["Date"]).values,
        "Sales": s["Sales"].astype(float).values, "Prediction": tahmin.astype(float),
        "Open": s["Open"].astype(int).values, "Model": model_ad, "H": int(H),
        "Origin": pd.to_datetime(origin), "Split": split, "egitim_mi": s["egitim_mi"].astype(bool).values,
    })


def cmd_nihai(args):
    secim = durum_oku(LGBM_DIR / "secim_ana.json")
    ayar, n_agac = secim["ayar"], secim["n_agac"]
    m06 = importlib.import_module("06_degerlendirme_altyapisi")
    pencereler = m06.tum_pencereler()
    d = tablo(42)
    X = OZNITELIK_KUMELERI["28"]
    sure = Sure(args.sure)
    for p in pencereler:
        yol = LGBM_DIR / f"tahmin_{p['ad']}.parquet"
        if yol.exists():
            continue
        if sure.doldu():
            print("süre doldu, tekrar çalıştırın")
            return
        t = time.time()
        model, bilgi = egit_ve_ogren(d, X, ayar, p["origin"], tur=n_agac)
        df = tahmin_cercevesi(d, model, X, p["bas"], p["bit"], "LightGBM", 42, p["origin"], p["ad"])
        df.to_parquet(yol)
        e = df[df["egitim_mi"] & (df["Sales"] > 0)]
        print(f"  {p['ad']}: RMSPE={ortak.rmspe(e['Sales'], e['Prediction']):.4f} "
              f"(egitim {bilgi['n_egitim']:,} satır, {time.time() - t:.0f} sn)", flush=True)
        if p["ad"] == "Test":
            gain = model.feature_importance(importance_type="gain")
            split = model.feature_importance(importance_type="split")
            toplam = gain.sum()
            durum_yaz(LGBM_DIR / "onem_test.json",
                      {"oznitelikler": X, "gain": gain.tolist(), "gain_yuzde": (100 * gain / toplam).tolist(),
                       "split": split.tolist()})
            model.save_model(str(LGBM_DIR / "model_test_H42.txt"))
    print("nihai adım tamamlandı")


def cmd_ufuk(args):
    secim = durum_oku(LGBM_DIR / "secim_ufuk.json") or durum_oku(LGBM_DIR / "secim_ana.json")
    if not secim:
        print("önce: python src/07_lightgbm_modeli.py secim --kok ana")
        return
    ayar = secim["ayar"]
    yol_cv = LGBM_DIR / "cv_sonuc.json"
    sure = Sure(args.sure)
    for H in ortak.UFUK_DEGERLERI:
        yol = LGBM_DIR / f"tahmin_ufuk_H{H}.parquet"
        if yol.exists():
            continue
        if True:  # ağaç sayısı her ufuk için 08.05.2015'te biten katmanlarda belirlenir
            if not cv_isleri("ufuk", H, "28", secim["ad"], ayar, sure, yol_cv):
                print("süre doldu, tekrar çalıştırın")
                return
        if sure.doldu():
            print("süre doldu, tekrar çalıştırın")
            return
        durum = durum_oku(yol_cv)
        n_agac = ort_rmspe(durum, "ufuk", H, "28", secim["ad"])[1]
        d = tablo(H)
        X = OZNITELIK_KUMELERI["28"]
        bas, bit = ortak.ufuk_penceresi(H)
        origin = bas - ortak.gun(1)
        t = time.time()
        model, bilgi = egit_ve_ogren(d, X, ayar, origin, tur=n_agac)
        df = tahmin_cercevesi(d, model, X, bas, bit, "LightGBM", H, origin, f"Ufuk{H}")
        df.to_parquet(yol)
        e = df[df["egitim_mi"] & (df["Sales"] > 0)]
        print(f"  H={H}: RMSPE={ortak.rmspe(e['Sales'], e['Prediction']):.4f} agac={n_agac} "
              f"({time.time() - t:.0f} sn)", flush=True)
    print("ufuk adımı tamamlandı")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["ablasyon", "ara", "secim", "nihai", "ufuk"])
    ap.add_argument("--kok", choices=["ana", "ufuk"], default="ana")
    ap.add_argument("--n", type=int, default=6, help="rastgele aday sayısı")
    ap.add_argument("--sure", type=int, default=10**9,
                    help="bu kadar saniye sonra yeni eğitim başlatma (varsayılan: sınırsız); yarım kalırsa tekrar çalıştırın")
    a = ap.parse_args()
    LGBM_DIR.mkdir(parents=True, exist_ok=True)
    {"ablasyon": cmd_ablasyon, "ara": cmd_ara, "secim": cmd_secim, "nihai": cmd_nihai, "ufuk": cmd_ufuk}[a.komut](a)
