"""Hafta 8: LightGBM değerlendirmesi (metrikler, DM testleri, ufuk, alt gruplar, öznitelik önemi)."""
import importlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak
m06 = importlib.import_module("06_degerlendirme_altyapisi")
L = Path("data/lgbm")
df = ortak.oku_islenmis(Path("data/islenmis"))
pen = m06.tum_pencereler()
naive = pd.read_parquet("data/tahminler/naive_tahminleri.parquet")
naive = naive.merge(df[["Store", "Date", "egitim_mi"]], on=["Store", "Date"], how="left")
lg = pd.concat([pd.read_parquet(L / f"tahmin_{p['ad']}.parquet") for p in pen], ignore_index=True)
hepsi = pd.concat([naive, lg], ignore_index=True)
sor = m06.tahmin_dogrula(hepsi, df)
print("DOĞRULAYICI:", "başarılı (3 model, anahtar kümeleri aynı)" if not sor else sor)

def kayip(p):
    e = p[p.egitim_mi & (p.Sales > 0)]
    return e, ((e.Sales - e.Prediction) / e.Sales) ** 2

S = {"dogrulayici_sorun": sor, "pencere": []}
D = {"naive": [], "naive_p": []}
for p in pen:
    ad = p["ad"]; r = {"ad": ad}
    kk = {}
    for mod in ("Naive", "Naive-P", "LightGBM"):
        x = hepsi[(hepsi.Split == ad) & (hepsi.Model == mod)].sort_values(["Store", "Date"]).reset_index(drop=True)
        m = m06.hesapla_metrikler(x); r[mod] = m
        e, l = kayip(x); kk[mod] = l.values
    D["naive"].append(float((kk["Naive"] - kk["LightGBM"]).mean()))
    D["naive_p"].append(float((kk["Naive-P"] - kk["LightGBM"]).mean()))
    S["pencere"].append(r)
rm = {m: np.array([r[m]["rmspe"] for r in S["pencere"]]) for m in ("Naive", "Naive-P", "LightGBM")}
S["ozet"] = {m: {"ort": float(v.mean()), "medyan": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
                 "esik_alti": int((v <= 0.15).sum())} for m, v in rm.items()}
S["lgbm_naive_daha_iyi"] = int((rm["LightGBM"] < rm["Naive"]).sum())
S["lgbm_naivep_daha_iyi"] = int((rm["LightGBM"] < rm["Naive-P"]).sum())
ad_liste = [p["ad"] for p in pen]
secim_disi = [i for i, a in enumerate(ad_liste) if a not in ("K1", "K2", "K3")]
S["dm_pencere"] = {}
for ad, d in (("naive", D["naive"]), ("naive_p", D["naive_p"])):
    d = np.array(d)
    S["dm_pencere"][ad] = {"tum_21": m06.dm_pencere(d), "secim_disi_18": m06.dm_pencere(d[secim_disi])}
# günlük DM (Test)
def gunluk(mod_a):
    a = hepsi[(hepsi.Split == "Test") & (hepsi.Model == mod_a)]
    b = hepsi[(hepsi.Split == "Test") & (hepsi.Model == "LightGBM")]
    ea, la = kayip(a); eb, lb = kayip(b)
    t = ea[["Store", "Date"]].copy(); t["d"] = la.values - lb.reindex(la.index).values if False else None
    A = ea.assign(L=la.values)[["Store", "Date", "L"]].merge(eb.assign(L=lb.values)[["Store", "Date", "L"]], on=["Store", "Date"])
    A["d"] = A.L_x - A.L_y
    return A.groupby("Date").d.mean().sort_index().values
S["dm_gunluk"] = {"naive": m06.dm_gunluk(gunluk("Naive")), "naive_p": m06.dm_gunluk(gunluk("Naive-P"))}
# test metrikleri + alt gruplar
tst = {m: hepsi[(hepsi.Split == "Test") & (hepsi.Model == m)] for m in ("Naive", "Naive-P", "LightGBM")}
S["test"] = {m: m06.hesapla_metrikler(x) for m, x in tst.items()}
info = df[["Store", "Date", "StoreType", "Promo"]]
alt = {}
for m, x in tst.items():
    e = x[x.egitim_mi & (x.Sales > 0)].merge(info, on=["Store", "Date"])
    alt[m] = {"tip": {t: {"n_magaza": int(g.Store.nunique()), "n": len(g), "rmspe": ortak.rmspe(g.Sales, g.Prediction)} for t, g in e.groupby("StoreType")},
              "promo": {int(t): ortak.rmspe(g.Sales, g.Prediction) for t, g in e.groupby("Promo")},
              "hafta": [ortak.rmspe(g.Sales, g.Prediction) for _, g in e.assign(h=((e.Date - ortak.TEST_BASLANGIC).dt.days // 7)).groupby("h")]}
    if m == "LightGBM":
        ms = e.groupby("Store").apply(lambda g: ortak.rmspe(g.Sales, g.Prediction), include_groups=False)
        alt[m]["magaza_medyan"] = float(ms.median()); alt[m]["magaza_p90"] = float(ms.quantile(.9))
        alt[m]["en_kotu10"] = {int(k): float(v) for k, v in ms.sort_values(ascending=False).head(10).items()}
S["alt_grup"] = alt
# ufuk analizi
S["ufuk"] = {}
for H in ortak.UFUK_DEGERLERI:
    bas, bit = ortak.ufuk_penceresi(H)
    lgh = pd.read_parquet(L / f"tahmin_ufuk_H{H}.parquet")
    r = {"LightGBM": m06.hesapla_metrikler(lgh)}
    for mod in ("Naive", "Naive-P"):
        t = m06.tahmin_uret(df, bas, bit, mod, f"Ufuk{H}")
        r[mod] = m06.hesapla_metrikler(t)
    if H == 84:
        e = lgh[lgh.egitim_mi & (lgh.Sales > 0)]
        r["hafta_rmspe"] = [ortak.rmspe(g.Sales, g.Prediction) for _, g in e.assign(h=((e.Date - bas).dt.days // 7)).groupby("h")]
    S["ufuk"][H] = r
imp = json.load(open(L / "onem_test.json"))
S["onem"] = sorted(zip(imp["oznitelikler"], imp["gain_yuzde"]), key=lambda x: -x[1])
json.dump(S, open("raporlar/hafta8_sonuclar.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: S[k] for k in ("ozet", "lgbm_naive_daha_iyi", "lgbm_naivep_daha_iyi", "dm_pencere", "dm_gunluk", "test")}, indent=1, default=float, ensure_ascii=False))
print("UFUK", {H: {m: round(v["rmspe"], 4) for m, v in r.items() if isinstance(v, dict)} for H, r in S["ufuk"].items()})
print("H84 hafta", [round(x, 3) for x in S["ufuk"][84]["hafta_rmspe"]])
print("ALT", json.dumps({m: {k: v for k, v in a.items() if k != "en_kotu10"} for m, a in alt.items()}, default=float, ensure_ascii=False))
print("EN KÖTÜ10", alt["LightGBM"]["en_kotu10"])
print("ONEM", [(a, round(b, 1)) for a, b in S["onem"][:12]])
