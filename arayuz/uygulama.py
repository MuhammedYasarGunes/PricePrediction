"""
PricePrediction · Mağaza Satış Tahmini arayüzü (Streamlit) — tek ekran

Çalıştırma (proje kökünden):
    streamlit run arayuz/uygulama.py

Ekran: bir mağaza seçilir; geçmiş satış ve test döneminde (20.06 – 31.07.2015) gerçek satış ile
Naive / Naive-P / LightGBM tahminleri tek grafikte gösterilir. Genel hata değerleri raporlar/hafta8_sonuclar.json'dan okunur.
LightGBM eğrisi, 07_lightgbm_modeli.py ile aynı 28 öznitelik ve eğitim kesimiyle (<= 19.06.2015) eğitilen
bir gösterim modelinden gelir; ilk açılışta bir kez eğitilir ve data/lgbm_demo/ altında saklanır.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
import ortak  # noqa: E402

RAPOR = KOK / "raporlar"
VERI = KOK / "data"
DEMO_DIR = VERI / "lgbm_demo"

RENK = {"Gerçek": "#0b0b0b", "LightGBM": ortak.MAVI, "Naive-P": ortak.TURUNCU, "Naive": "#9a9892"}
MODELLER = ["Naive", "Naive-P", "LightGBM"]
ACIKLAMA = {
    "Naive": "Son gözlenen haftayı aynen tekrarlar (temel çizgi).",
    "Naive-P": "Naive + promosyon döngüsü düzeltmesi.",
    "LightGBM": "Ana model: 28 öznitelikli makine öğrenmesi.",
}

st.set_page_config(page_title="Mağaza Satış Tahmini", page_icon="📈", layout="centered")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1000px;}
    [data-testid="stMetric"] {background:#f6f5f1; border:1px solid #e3e2dd; border-radius:12px; padding:12px 16px;}
    h1 {font-size:1.9rem !important;}
    .not {color:#52514e; font-size:0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def f4(v):
    return ortak.sayi(v, 4)


# --- veri ----------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def sonuc():
    return json.loads((RAPOR / "hafta8_sonuclar.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def magaza_bilgi():
    return pd.read_csv(VERI / "store.csv").set_index("Store")


@st.cache_data(show_spinner=False)
def gecmis():
    d = pd.read_parquet(VERI / "islenmis" / "islenmis_tam.parquet", columns=["Store", "Date", "Sales", "Open"])
    d["Date"] = pd.to_datetime(d["Date"])
    return d[d["Date"] < ortak.TEST_BASLANGIC]


@st.cache_data(show_spinner=False)
def naive_tahminleri():
    t = pd.read_parquet(VERI / "tahminler" / "naive_tahminleri.parquet")
    t = t[t["Split"] == "Test"]
    return t[["Store", "Date", "Sales", "Open", "Model", "Prediction"]]


@st.cache_resource(show_spinner="LightGBM gösterim modeli eğitiliyor (ilk açılışta bir kez)…")
def lgbm_demo():
    yol = DEMO_DIR / "tahmin_test.parquet"
    if yol.exists():
        return pd.read_parquet(yol)
    import lightgbm as lgb
    X = ["Store", "DayOfWeek", "Promo", "StateHoliday_kod", "SchoolHoliday", "StoreType_kod", "Assortment_kod",
         "CompetitionDistance", "CompetitionOpenMonths", "Promo2", "Promo2Active", "Year", "Month", "Day",
         "WeekOfYear", "IsMonthStart", "IsMonthEnd", "PromoGunu", "TatileKalanGun", "TatildenGecenGun",
         "SatisGecikme", "SatisOrt7", "SatisOrt28", "SatisOrt91", "MagazaGunOrt", "PromoGecikme",
         "PromoUyumsuz", "SatisGecikmePromoDuz"]
    d = pd.read_parquet(VERI / "oznitelikler_v2" / "oznitelikler_H42.parquet")
    d["Date"] = pd.to_datetime(d["Date"])
    p = dict(objective="regression", metric="l2", bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
             verbose=-1, seed=42, learning_rate=0.1, num_leaves=63, min_data_in_leaf=50)
    kes = ortak.TEST_BASLANGIC - pd.Timedelta(days=1)
    dog_bas = ortak.TEST_BASLANGIC - pd.Timedelta(days=42)
    egit = d[d["egitim_mi"]]
    tr = egit[egit["Date"] < dog_bas]
    va = egit[(egit["Date"] >= dog_bas) & (egit["Date"] <= kes)]
    m0 = lgb.train(p, lgb.Dataset(tr[X], tr["LogSales"]), 2000, valid_sets=[lgb.Dataset(va[X], va["LogSales"])],
                   callbacks=[lgb.early_stopping(50, verbose=False)])
    tum = egit[egit["Date"] <= kes]
    m = lgb.train(p, lgb.Dataset(tum[X], tum["LogSales"]), max(int(m0.best_iteration), 50))
    t = d[(d["Date"] >= ortak.TEST_BASLANGIC) & (d["Date"] <= ortak.VERI_BITIS)].copy()
    ham = np.expm1(m.predict(t[X]))
    t["Prediction"] = np.where(t["Open"] == 1, np.maximum(ham, 0.0), 0.0)
    cikti = t[["Store", "Date", "Sales", "Open", "Prediction"]].assign(Model="LightGBM")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    cikti.to_parquet(yol, index=False)
    return cikti


@st.cache_data(show_spinner=False)
def test_tablosu():
    n = naive_tahminleri()
    t = pd.concat([n, lgbm_demo()[n.columns]], ignore_index=True)
    t["Date"] = pd.to_datetime(t["Date"])
    return t


# --- ekran ---------------------------------------------------------------------------------------
ADLAR = {
    "LightGBM": "Yapay zekâ modeli (LightGBM)",
    "Naive-P": "Geliştirilmiş basit yöntem (Naive-P)",
    "Naive": "Basit yöntem (Naive)",
}
YORUM = {
    "LightGBM": "Geçmiş satışlara, promosyonlara ve tatillere bakarak öğrenen ana modelimiz.",
    "Naive-P": "Geçen haftayı tekrarlar, promosyon gününü de hesaba katar.",
    "Naive": "Sadece geçen haftanın satışını aynen tekrarlar.",
}


def tl(v):
    return ortak.sayi(v)


st.title("Mağaza Satış Tahmini")
st.write("Bilgisayar, geçmiş satışlara bakarak bir mağazanın **önümüzdeki 6 haftada ne kadar satacağını** tahmin ediyor. "
         "Bu ekranda tahmini, gerçekte olanla karşılaştırıyoruz.")

try:
    t = test_tablosu()
except Exception as e:
    st.error(f"Tahminler yüklenemedi: {e}")
    st.stop()

magazalar = sorted(t["Store"].unique())
c1, c2 = st.columns(2)
kapsam = c1.radio("1) Neye bakalım?", ["Tüm mağazalar", "Tek bir mağaza"], horizontal=True)
mid = None
if kapsam == "Tek bir mağaza":
    mid = c1.number_input("Mağaza numarası (1 – 1115)", min_value=int(magazalar[0]), max_value=int(magazalar[-1]),
                          value=1, step=1)
else:
    c1.caption("1.115 mağazanın satışları toplanıp gösterilir.")
model = c2.selectbox("2) Hangi tahmin yöntemi?", list(ADLAR), format_func=lambda k: ADLAR[k])
c2.caption(YORUM[model])
if mid is not None and mid not in set(magazalar):
    st.warning("Bu mağaza için tahmin yok.")
    st.stop()

d = t if mid is None else t[t["Store"] == mid]
g = d[d["Model"] == model].groupby("Date")[["Sales", "Prediction"]].sum().sort_index()
baslik = "Tüm mağazalar" if mid is None else f"Mağaza {mid}"
g = g.assign(blok=(g.index - ortak.TEST_BASLANGIC).days // 7)
hafta = g.groupby("blok").agg(Gerçek=("Sales", "sum"), Tahmin=("Prediction", "sum"))
hafta["Etiket"] = [f"{i + 1}. hafta" for i in hafta.index]
hafta["Tarih"] = [f"{(ortak.TEST_BASLANGIC + pd.Timedelta(days=7 * i)).strftime('%d.%m')} – "
                  f"{(ortak.TEST_BASLANGIC + pd.Timedelta(days=7 * i + 6)).strftime('%d.%m')}" for i in hafta.index]

toplam_g, toplam_t = hafta["Gerçek"].sum(), hafta["Tahmin"].sum()
tutturma = max(0.0, 1 - abs(toplam_t - toplam_g) / toplam_g)

st.subheader(f"{baslik}: haftalık satış")
fig = go.Figure()
fig.add_bar(x=hafta["Etiket"], y=hafta["Gerçek"], name="Gerçekte satılan", marker_color="#2b2b2b",
            customdata=hafta["Tarih"], hovertemplate="%{x} (%{customdata})<br>Gerçek: %{y:,.0f}<extra></extra>")
fig.add_bar(x=hafta["Etiket"], y=hafta["Tahmin"], name="Bilgisayarın tahmini", marker_color=RENK[model],
            customdata=hafta["Tarih"], hovertemplate="%{x} (%{customdata})<br>Tahmin: %{y:,.0f}<extra></extra>")
fig.update_layout(barmode="group", height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                  font=dict(family="Segoe UI, sans-serif", size=15), hovermode="closest",
                  legend=dict(orientation="h", y=1.1, x=0), yaxis_title="Haftalık satış", bargap=0.25)
fig.update_yaxes(gridcolor=ortak.IZGARA, zeroline=False, tickformat=",.0f")
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

st.subheader("Sonuç")
m1, m2, m3 = st.columns(3)
m1.metric("Gerçekte satılan (6 hafta)", tl(toplam_g))
m2.metric("Bilgisayarın tahmini", tl(toplam_t))
m3.metric("Tahmin ne kadar tuttu?", f"%{ortak.sayi(100 * tutturma, 0)}")
genel = sonuc()["test"][model]["rmspe"]
st.info(f"Tüm 1.115 mağazaya bakınca bu yöntem günlük satışı ortalama **yaklaşık %{ortak.sayi(100 * genel, 0)}** "
        f"şaşıyor. (Ne kadar düşükse o kadar iyi. Basit yöntemde bu %35, yapay zekâ modelinde %12.)")

with st.expander("Gün gün görmek istersen"):
    tab = g.rename(columns={"Sales": "Gerçek satış", "Prediction": "Tahmin"}).round(0).astype(int)
    tab.index = tab.index.strftime("%d.%m.%Y")
    st.dataframe(tab, width="stretch")
    st.caption("Mağaza kapalıysa (ör. pazar günleri) satış ve tahmin 0'dır.")
