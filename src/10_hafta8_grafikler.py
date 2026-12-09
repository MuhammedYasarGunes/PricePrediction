"""
Hafta 8 grafikleri: raporlar/hafta8_sonuclar.json dosyasından üç şekli çizer.

  gorseller/model/19_lightgbm_kayan_kokenli.png  (rapor Şekil 15) pencere bazında RMSPE
  gorseller/model/20_lightgbm_oznitelik_onemi.png (rapor Şekil 16) ilk 10 özniteliğin kazanç payı
  gorseller/model/21_ufuk_hata_egrisi.png         (rapor Şekil 17) ufka göre RMSPE

Kullanım (08_hafta8_degerlendirme.py çalıştırıldıktan sonra):
  python src/10_hafta8_grafikler.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak
from ortak import sayi

MOR = "#7B3FC0"
RENK = {"Naive": ortak.MAVI, "Naive-P": ortak.TURUNCU, "LightGBM": MOR}
AD = {"Naive": "Standart naive", "Naive-P": "Naive-P", "LightGBM": "LightGBM"}
ESIK_RENK = ortak.TURKUAZ


def kayan_kokenli(plt, S, cikti):
    pen = S["pencere"]
    adlar = [p["ad"] for p in pen]
    x = np.arange(len(adlar))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, m in enumerate(("Naive", "Naive-P", "LightGBM")):
        v = [p[m]["rmspe"] for p in pen]
        b = ax.bar(x + (i - 1) * w, v, w, color=RENK[m], label=AD[m])
        if m == "LightGBM":
            ax.bar_label(b, labels=[sayi(t, 2) for t in v], padding=3, fontsize=6.5)
    ax.axhline(0.15, color=ESIK_RENK, linestyle="--", linewidth=1.2, label="Eşik (0,15)")
    ax.set_xticks(x)
    ax.set_xticklabels(adlar, fontsize=8)
    for t in ax.get_xticklabels():
        if t.get_text() in ("K1", "K2", "K3", "Test"):
            t.set_fontweight("bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: sayi(y, 2)))
    ax.set_ylabel("RMSPE")
    ax.set_title("Kayan kökenli doğrulama: Naive, Naive-P ve LightGBM pencere bazında RMSPE")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(cikti, dpi=150)
    plt.close(fig)
    print(f"[OK] {cikti}")


def oznitelik_onemi(plt, S, cikti):
    ilk = S["onem"][:10][::-1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    b = ax.barh([a for a, _ in ilk], [p for _, p in ilk], color=MOR)
    ax.bar_label(b, labels=[f"%{sayi(p, 1)}" for _, p in ilk], padding=6, fontsize=9)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Toplam kazanç içindeki pay (%)")
    ax.set_xlim(0, max(p for _, p in ilk) * 1.15)
    ax.set_title("LightGBM öznitelik önemi (gain), test modeli, H = 42")
    fig.tight_layout()
    fig.savefig(cikti, dpi=150)
    plt.close(fig)
    print(f"[OK] {cikti}")


def ufuk_egrisi(plt, S, cikti):
    H = sorted(S["ufuk"], key=int)
    x = np.arange(len(H))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m in ("Naive", "Naive-P", "LightGBM"):
        v = [S["ufuk"][h][m]["rmspe"] for h in H]
        ax.plot(x, v, marker="o", linewidth=2.2, color=RENK[m], label=AD[m])
        for xi, vi in zip(x, v):
            ax.annotate(sayi(vi, 3), (xi, vi), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8, color=RENK[m])
    ax.axhline(0.15, color=ESIK_RENK, linestyle="--", linewidth=1.2, label="H3 eşiği (0,15)")
    ax.axhline(0.18, color="#999999", linestyle=":", linewidth=1.5, label="H5 eşiği (0,18)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(h) // 7} hafta\n({h} gün)" for h in H])
    ax.set_ylim(0, 0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: sayi(y, 2)))
    ax.set_ylabel("RMSPE")
    ax.set_title(f"Ufuk–hata eğrisi (köken: {ortak.tarih(ortak.UFUK_ANALIZI_BASLANGIC - ortak.gun(1))})")
    ax.legend(loc="lower center", ncol=5, fontsize=9)
    fig.tight_layout()
    fig.savefig(cikti, dpi=150)
    plt.close(fig)
    print(f"[OK] {cikti}")


def main():
    S = json.loads(Path("raporlar/hafta8_sonuclar.json").read_text(encoding="utf-8"))
    plt = ortak.grafik_stili()
    out = Path("gorseller/model")
    out.mkdir(parents=True, exist_ok=True)
    kayan_kokenli(plt, S, out / "19_lightgbm_kayan_kokenli.png")
    oznitelik_onemi(plt, S, out / "20_lightgbm_oznitelik_onemi.png")
    ufuk_egrisi(plt, S, out / "21_ufuk_hata_egrisi.png")


if __name__ == "__main__":
    main()
