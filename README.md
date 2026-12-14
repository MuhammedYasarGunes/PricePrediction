# PricePrediction · Mağaza Satış Tahmini

Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım dersi kapsamında yürütülen takım projesi. Amaç, [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) verisiyle 1.115 mağazanın günlük satışlarını tahmin etmek.

Bu repo şu aşamaları içeriyor: **veri hazırlama**, **keşifsel veri analizi (EDA)**, **ufka duyarlı öznitelik mühendisliği**, **mevsimsel naive temel model**, **promosyon döngüsü düzeltmesi**, **değerlendirme altyapısı** ve **LightGBM ana modeli** (Prophet karşılaştırması ve ufuk analiziyle). Ana model LightGBM'in test RMSPE'si **0,1225**.

> **English:** Team project on the Rossmann Store Sales dataset (1,115 stores, ~1M daily records). This repo covers data preparation (leak-free features, log-transformed target, MAD-based outlier flags), exploratory analysis with 10 charts, a horizon-aware feature pipeline (forecast horizon H as a single parameter, verified by an automatic leakage test), a seasonal naive baseline (test RMSPE 0.349), a promo-cycle correction (Naive-P test RMSPE 0.146, 3 new features), a rolling-origin evaluation with Diebold–Mariano tests, and the main LightGBM model (test RMSPE 0.1225; 12-week horizon 0.119; Prophet on a 60-store sample 0.146).

<p align="center">
  <img src="gorseller/eda/03_promosyon_etkisi.png" width="720" alt="Promosyonun haftanın gününe göre satışa etkisi">
</p>

## Aşamalar

**1. Veri hazırlama** · [`01_veri_hazirlama.py`](src/01_veri_hazirlama.py)

- Kapalı (`Open=0`) ve satışı sıfır olan günler eğitimden çıkarılır; bu günler için tahmin 0 atanır.
- `CompetitionDistance` eksikleri "yakında rakip yok" anlamında büyük bir değerle doldurulur; eksik rakip açılış tarihleri ayrı bir kategori olur.
- Kategorik değişkenler sayısal kodlara çevrilir.
- Hedef değişkene `log(1 + Sales)` uygulanır.
- Aykırı değerler mağaza bazında MAD ile işaretlenir ama silinmez.
- `Customers` kullanılmaz: tahmin anında bilinmez, kullanılırsa veri sızıntısı olur.
- Çıktı olarak işlenmiş veri ve bir veri kalite raporu üretilir.

**2. Keşifsel analiz** · [`02_eda.py`](src/02_eda.py)

10 grafik üretir ve [`bulgu_ozeti.md`](raporlar/bulgu_ozeti.md) dosyasını verideki gerçek sayılardan otomatik yazar.

**3. Öznitelik mühendisliği** · [`03_oznitelik_muhendisligi.py`](src/03_oznitelik_muhendisligi.py)

- Tahmin ufku `H` tek bir parametredir (`--ufuk`, varsayılan 42 gün); dört ufuk (7, 28, 42, 84) tek komutla üretilir.
- 2. haftadaki 17 özniteliğe 8 yeni öznitelik eklenir (toplam 25): promosyon bloğunun kaçıncı günü, en yakın resmî tatile kalan / tatilden geçen gün ve geçmiş satıştan türetilen 5 öznitelik.
- Geçmiş satış öznitelikleri en az `H` gün gecikmelidir; `t` günü için yalnızca `t−H` ve öncesi kullanılır.
- **Sızıntı testi:** kesim tarihinden sonraki satışlar rastgele değiştirilir; kesim + `H` gününe kadar hiçbir öznitelik değişmemelidir. 4 ufuk × 3 kesim = 12 testin hepsi geçer.
- Sonuçlar: [`oznitelik_raporu.md`](raporlar/oznitelik_raporu.md). Bağımsız kontrol: [`kontrol_oznitelikler.py`](src/kontrol_oznitelikler.py).

**4. Mevsimsel naive temel model** · [`04_temel_model.py`](src/04_temel_model.py)

- Son gözlenen hafta, ufuk boyunca tekrarlanır; kapalı günlerin tahmini 0'dır.
- Üç çapraz doğrulama katmanı, test dönemi (20.06–31.07.2015) ve 08.05.2015 kökenli ufuk analizi için hata hesaplar.
- Sonuçlar: [`temel_model_ozeti.md`](raporlar/temel_model_ozeti.md).

**5. Promosyon döngüsü düzeltmesi** · [`05_promosyon_duzeltmesi.py`](src/05_promosyon_duzeltmesi.py)

- Promosyon döngüsü uyumsuzluğunu gidermek için Naive-P yöntemi ve 3 yeni öznitelik (`PromoGecikme`, `PromoUyumsuz`, `SatisGecikmePromoDuz`) geliştirildi (toplam 28 öznitelik).
- Naive-P, tahmin kökeni öncesindeki en yakın aynı hafta-günü ve aynı promo durumundaki açık günü kaynak alır; test RMSPE'si 0,349'dan 0,146'ya (%58,1 iyileşme) düşer.
- `SatisGecikmePromoDuz` özniteliği, mağaza bazında 91 günlük pencereden hesaplanan log promosyon etkisi (`delta_store`) ile düzeltilir; log satışla Pearson korelasyonu H=7 için 0,638'den 0,879'a, H=42 için 0,767'den 0,860'a yükselir.
- Sonuçlar: [`hafta5_ozet.md`](raporlar/hafta5_ozet.md) ve [`hafta5_sonuclar.json`](raporlar/hafta5_sonuclar.json).

**6. Değerlendirme altyapısı** · [`06_degerlendirme_altyapisi.py`](src/06_degerlendirme_altyapisi.py)

- Tahmin sözleşmesi doğrulayıcı (`tahmin_dogrula`): model karşılaştırmaları için tekil anahtarlar, pozitif satış satırlarında metrik hesabı, kapalı günlerde sıfır tahmin ve eksiksiz tahmin kontrolleri.
- Kayan kökenli çapraz doğrulama (Rolling-Origin): 21 pencere (RO01–RO17, K1–K3, Test; her biri 42 gün) boyunca Naive ve Naive-P yöntemlerinin genelleme performansı.
- Diebold-Mariano (DM) önem testleri: pencere düzeyi ve günlük test penceresi (Newey-West otokorelasyon düzeltmesi).
- Alt grup kırılımları (mağaza tipi, promosyon, resmî ve okul tatilleri, haftanın günü, 6 haftalık test ufku) ve en kötü 10 mağaza analizi.
- Sonuçlar: [`hafta7_ozet.md`](raporlar/hafta7_ozet.md), [`hafta7_sonuclar.json`](raporlar/hafta7_sonuclar.json), 17–18 numaralı grafikler.

**7. LightGBM ana modeli** · [`07_lightgbm_modeli.py`](src/07_lightgbm_modeli.py)

- Tek (küresel) LightGBM modeli, 28 öznitelik, hedef `log(1 + Sales)`; mağaza kapalıyken tahmin 0.
- `ablasyon`: 17, 25 ve 28 öznitelikli sürümler sabit ayar ve tohumla K1–K3'te karşılaştırılır.
- `ara` / `secim`: 7 ayarlık rastgele arama; seçim yalnızca K1–K3 ortalama RMSPE'sine göre, test kullanılmaz.
- `nihai`: seçilen ayarla 21 kayan kökenli pencerenin her birinde model yalnızca kökene kadarki veriyle yeniden eğitilir.
- `ufuk`: H = 7, 28, 42 ve 84 için 08.05.2015 kökenli ufuk analizi.
- Her adım yarım kalırsa tekrar çalıştırıldığında kaldığı yerden devam eder (`data/lgbm/`).

**8. Hafta 8 değerlendirmesi** · [`08_hafta8_degerlendirme.py`](src/08_hafta8_degerlendirme.py)

- LightGBM tahminleri tahmin doğrulayıcıdan geçirilir; Naive ve Naive-P ile aynı 21 pencerede karşılaştırılır.
- Diebold–Mariano testleri (pencere düzeyi 21 ve K1–K3 hariç 18 pencere, günlük test), mağaza tipi / promosyon / haftalık kırılımlar, ufuk analizi ve öznitelik önemi.
- Sonuçlar: [`hafta8_sonuclar.json`](raporlar/hafta8_sonuclar.json).

**9. Prophet karşılaştırması** · [`09_prophet_ornek.py`](src/09_prophet_ornek.py)

- 60 mağazalık tabakalı örnek (a: 30, b: 6, c: 8, d: 16), mağaza başına ayrı model; Promo ve SchoolHoliday dış değişken, resmî tatiller olay.
- Sonuçlar: [`hafta8_prophet.json`](raporlar/hafta8_prophet.json).

**10. Hafta 8 grafikleri** · [`10_hafta8_grafikler.py`](src/10_hafta8_grafikler.py) — 19–21 numaralı grafikler.

Ortak tarih bölmeleri ve hata ölçütleri [`ortak.py`](src/ortak.py) dosyasındadır.

## Öne çıkan bulgular

Aşağıdaki karşılaştırmalar betimleyicidir, nedensellik iddiası taşımaz.

- **Promosyon:** promosyonlu günlerde ortalama satış %38,8 daha yüksek (8.229'a karşı 5.930).
- **Mevsimsellik:** en güçlü ay Aralık, en zayıf ay Eylül. Pazar günü mağazaların yalnızca %2,5'i açık.
- **Rekabet:** rakip mesafesi ile mağaza satışı arasında neredeyse ilişki yok (Spearman −0,03).
- **Hedef dağılımı:** log dönüşümü çarpıklığı 1,59'dan −0,11'e indiriyor; modelde log hedef kullanılmasının gerekçesi bu.
- **Veri boşluğu:** 2014'ün ikinci yarısında yaklaşık altı ay boyunca 180 mağazanın kaydı yok. Bu dönemde gecikmeli öznitelikler eksik kalıyor.
- **Temel model:** mevsimsel naive yöntemin test RMSPE'si 0,349. Ana modelin %30 iyileşme hedefi için test RMSPE'si 0,2446 (0,3494 × 0,70 = 0,24460).
- **LightGBM:** test RMSPE'si 0,1225 (standart naive 0,3494, Naive-P 0,1465); standart naive'e göre %64,9 iyileşme, Diebold–Mariano p = 0,005. 21 kayan kökenli pencerenin 21'inde naive'den, 17'sinde Naive-P'den daha iyi.
- **Ufuk:** LightGBM hatası 1 haftada 0,106, 12 haftada 0,119 (köken 08.05.2015).
- **Prophet:** 60 mağazalık örnekte 0,146; aynı mağazalarda LightGBM 0,115.
- **Promosyon döngüsü:** promosyonlar zincir genelinde ve iki haftalık döngüyle uygulanıyor. Naive yöntem, promosyon durumu son haftayla aynı olan günlerde 0,148, farklı olan günlerde 0,513 RMSPE veriyor. Naive-P bu uyumsuzluğu tamamen gidererek test RMSPE'sini 0,146'ya düşürüyor.

| | |
|---|---|
| <img src="gorseller/eda/01_aylik_ortalama_satis.png" alt="Aylık ortalama satış"> | <img src="gorseller/eda/05_yillik_mevsimsellik.png" alt="Yıllık mevsimsellik"> |
| <img src="gorseller/eda/02_haftanin_gunu.png" alt="Haftanın gününe göre satış"> | <img src="gorseller/eda/09_satis_dagilimi.png" alt="Satış dağılımı"> |
| <img src="gorseller/model/11_bolme_semasi.png" alt="Kronolojik bölme şeması"> | <img src="gorseller/model/15_naive_p_karsilastirma.png" alt="Standart naive ve Naive-P karşılaştırması"> |
| <img src="gorseller/model/19_lightgbm_kayan_kokenli.png" alt="LightGBM kayan kökenli RMSPE"> | <img src="gorseller/model/21_ufuk_hata_egrisi.png" alt="Ufuk–hata eğrisi"> |

## Proje yapısı

```
PricePrediction/
├── src/                          # kodlar (sırayla çalıştırılır)
│   ├── 01_veri_hazirlama.py
│   ├── 02_eda.py
│   ├── 03_oznitelik_muhendisligi.py
│   ├── 04_temel_model.py
│   ├── 05_promosyon_duzeltmesi.py
│   ├── 06_degerlendirme_altyapisi.py
│   ├── 07_lightgbm_modeli.py
│   ├── 08_hafta8_degerlendirme.py
│   ├── 09_prophet_ornek.py
│   ├── 10_hafta8_grafikler.py
│   ├── ortak.py                  # tarih bölmeleri, hata ölçütleri, grafik stili
│   └── kontrol_oznitelikler.py   # bağımsız kontrol
├── gorseller/
│   ├── eda/                      # 01–10: keşifsel analiz grafikleri
│   └── model/                    # 11–21: bölme şeması, temel model, promosyon düzeltmesi, değerlendirme ve LightGBM grafikleri
├── raporlar/                     # kodların ürettiği bulgu ve sonuç özetleri
├── data/                         # Kaggle verisi (repoya girmez)
├── requirements.txt
└── README.md
```

## Arayüz

Sonuçları etkileşimli gezmek için Streamlit panosu: **Genel Bakış**, **Mağaza Tahmini** (mağaza seç, gerçek ile Naive / Naive-P / LightGBM tahminini karşılaştır, tek gün tahmini), **Model Analizi**, **Veri Keşfi**, **Yöntem**.

```bash
pip install -r requirements.txt
streamlit run arayuz/uygulama.py
```

`data/` klasöründe Kaggle verisi ve 01–06 çıktıları olmalıdır. Mağaza Tahmini sayfasındaki LightGBM eğrisi, 28 öznitelikle ilk açılışta bir kez eğitilen (~30 sn) ve `data/lgbm_demo/` altında saklanan gösterim modelinden gelir; sonuç sayfaları `raporlar/*.json` dosyalarını okur.

## Çalıştırma

[Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data) sayfasından `train.csv` ve `store.csv` dosyalarını indirip `data/` klasörüne koy:

```bash
pip install -r requirements.txt
python src/01_veri_hazirlama.py --veri-dir data --cikti-dir data/islenmis
python src/02_eda.py --girdi-dir data/islenmis --cikti-dir eda_ciktilari
python src/03_oznitelik_muhendisligi.py --girdi-dir data/islenmis --cikti-dir data/oznitelikler
python src/04_temel_model.py --girdi-dir data/islenmis --cikti-dir model_ciktilari
python src/05_promosyon_duzeltmesi.py --girdi-dir data/islenmis --cikti-dir data/oznitelikler_v2
python src/06_degerlendirme_altyapisi.py --girdi-dir data/islenmis --cikti-dir data/tahminler
python src/06_degerlendirme_altyapisi.py --girdi-dir data/islenmis --dogrula data/tahminler/naive_tahminleri.parquet
python src/07_lightgbm_modeli.py ablasyon             # 17/25/28 öznitelik karşılaştırması
python src/07_lightgbm_modeli.py ara --kok ana        # rastgele arama (K1–K3)
python src/07_lightgbm_modeli.py secim --kok ana
python src/07_lightgbm_modeli.py nihai                # 21 pencere + test
python src/07_lightgbm_modeli.py ufuk                 # H = 7, 28, 42, 84
python src/08_hafta8_degerlendirme.py
python src/09_prophet_ornek.py
python src/10_hafta8_grafikler.py
python src/kontrol_oznitelikler.py                     # 03 bağımsız kontrolü
python src/kontrol_oznitelikler.py --promo-kontrol     # 05 promo öznitelikleri kontrolü
```

`pyarrow` kuruluysa işlenmiş veri Parquet, değilse sıkıştırılmış CSV olarak kaydedilir.
