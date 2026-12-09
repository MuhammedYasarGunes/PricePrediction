"""Hafta 8: Prophet, 60 mağazalık tabakalı örnek, test penceresi (köken 19.06.2015, H=42)."""
import importlib, json, logging, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak
from prophet import Prophet
logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL); logging.getLogger("prophet").setLevel(logging.CRITICAL)
m06 = importlib.import_module("06_degerlendirme_altyapisi")
df = ortak.oku_islenmis(Path("data/islenmis"))
rng = np.random.RandomState(42)
tip = df.drop_duplicates("Store").set_index("Store").StoreType
secilen = []
for t, n in (("a", 30), ("b", 6), ("c", 8), ("d", 16)):
    secilen += sorted(rng.choice(tip[tip == t].index.values, n, replace=False).tolist())
bas, bit = ortak.test_penceresi(42); origin = bas - ortak.gun(1)
tat = df[df.StateHoliday.astype(str).isin(["a", "b", "c"])].Date.drop_duplicates()
holidays = pd.DataFrame({"holiday": "resmi_tatil", "ds": tat})
sonuc = []; t0 = time.time()
for s in secilen:
    x = df[df.Store == s]
    tr = x[x.egitim_mi & (x.Date <= origin)]
    te = x[(x.Date >= bas) & (x.Date <= bit)].copy()
    m = Prophet(holidays=holidays, daily_seasonality=False)
    m.add_regressor("Promo"); m.add_regressor("SchoolHoliday")
    m.fit(pd.DataFrame({"ds": tr.Date, "y": np.log1p(tr.Sales.astype(float)), "Promo": tr.Promo.astype(float),
                        "SchoolHoliday": tr.SchoolHoliday.astype(float)}))
    f = m.predict(pd.DataFrame({"ds": te.Date, "Promo": te.Promo.astype(float), "SchoolHoliday": te.SchoolHoliday.astype(float)}))
    te["Prediction"] = np.where(te.Open.values == 1, np.expm1(f.yhat.values), 0.0)
    sonuc.append(te[["Store", "Date", "Sales", "Prediction", "Open", "egitim_mi"]])
print("süre", round(time.time() - t0), "sn")
P = pd.concat(sonuc); P["Model"] = "Prophet"
P.to_parquet("data/lgbm/tahmin_prophet_test.parquet")
naive = pd.read_parquet("data/tahminler/naive_tahminleri.parquet").query("Split=='Test'")
lg = pd.read_parquet("data/lgbm/tahmin_Test.parquet")
out = {"n_magaza": len(secilen), "tip_dagilimi": tip[secilen].value_counts().to_dict()}
d = {}
for ad, x in (("Prophet", P), ("LightGBM", lg), ("Naive", naive), ("Naive-P", naive)):
    if ad in ("Naive", "Naive-P"): x = x[x.Model == ad].merge(df[["Store", "Date", "egitim_mi"]], on=["Store", "Date"])
    x = x[x.Store.isin(secilen)]
    x = x[x.egitim_mi & (x.Sales > 0)]
    d[ad] = x
    out[ad] = ortak.metrikler(x.Sales, x.Prediction)
def L(x): return x.assign(L=((x.Sales - x.Prediction) / x.Sales) ** 2)[["Store", "Date", "L"]]
A = L(d["Prophet"]).merge(L(d["LightGBM"]), on=["Store", "Date"])
dg = (A.L_x - A.L_y).groupby(A.Date).mean().sort_index().values
out["dm_prophet_lgbm"] = m06.dm_gunluk(dg)
json.dump(out, open("raporlar/hafta8_prophet.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, indent=1, default=float, ensure_ascii=False))
