# Yapay Zekâ Algoritmalarında Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi

CSE303 / BYM303 / MEK351 Algoritma Analizi dersi dönem projesi kapsamında geliştirilen bu repoda, klasik makine öğrenmesi algoritmalarının aynı sınıflandırma problemi üzerindeki davranışları dört ana boyutta (çalışma süresi, bellek tüketimi, enerji harcaması ve tahmin başarısı) deneysel olarak incelenmiştir.

## Kullanılan Veri Seti
Deneylerde OpenML platformundan alınan **Students' Dropout and Academic Success** (ID: `46960`) veri seti kullanılmıştır. Veri seti 4.424 üniversite öğrencisine ait 36 öznitelikten oluşmakta olup öğrencilerin akademik durumunu 3 sınıfta (`Dropout`, `Enrolled`, `Graduate`) modellemektedir (eksik veri yoktur).

## Değerlendirilen Modeller ve Hiperparametreler
Tüm modeller `scikit-learn` (v1.6.1) ile tek iş parçacıklı (`n_jobs=1`) olarak yapılandırılmıştır:
- **Logistic Regression:** `max_iter=1000`, `solver="lbfgs"` (varsayılan)
- **K-Nearest Neighbors (KNN):** `n_neighbors=5`, `n_jobs=1`
- **Support Vector Machine (SVM):** `kernel="rbf"` (varsayılan `C=1.0`, `gamma="scale"`)
- **Decision Tree:** `criterion="gini"` (varsayılan, budamasız)
- **Random Forest:** `n_estimators=100`, `n_jobs=1`

## Deney Düzeni ve Ölçüm Yöntemi
- **Tekrar Sayısı:** Sonuçların tek koşuma bağlı kalmaması için her model ve veri boyutu kombinasyonu 5 farklı seed (`42, 100, 2024, 7, 99`) ile tekrarlanmış, ortalama ve standart sapma değerleri hesaplanmıştır.
- **Veri Ölçeklenmesi:** Modellerin veri büyüklüğüne bağlı maliyet değişimini görmek amacıyla eğitim setinin %20, %40, %60, %80 ve %100'lük dilimleri ayrı ayrı test edilmiştir (toplam 5 × 5 × 5 = 125 koşum).
- **Aşama Ayrımı:** Eğitim (`fit`) ve tahmin (`predict`) süreçleri birbirinden bağımsız olarak ölçülmüştür.
- **Kullanılan Araçlar:** Süre ölçümleri `time.perf_counter()`, anlık en yüksek bellek (Peak RAM) `tracemalloc`, enerji tüketimi (Joule/Wh) `CodeCarbon` ve sınıflandırma metrikleri (Accuracy, Precision, Recall, Weighted F1) `scikit-learn` ile alınmıştır.
- **Çalıştırma Ortamı:** Google Colab Linux x86_64 CPU ortamı (1 fiziksel / 2 mantıksal çekirdek, 12.67 GB RAM, GPU yok; detaylar `results/system_info.txt` dosyasındadır).

## Ölçüm Sınırlılıkları
- **Bellek:** `tracemalloc` yalnızca Python yığınındaki tahsisleri izler; yerel (C/Cython) kütüphanelerin ayırdığı bellek tam yansımayabilir. Tepe bellek ölçümü CodeCarbon izleyicisi başlatılmadan önce açıldığı için izleyicinin kendi tahsisleri ve ilk koşumdaki ısınma etkisi (ör. Lojistik Regresyon, seed 42, %20 veri: 5,76 MB; diğer seed'lerde ≈ 0,32 MB) tepe değere karışabilir.
- **Enerji:** Colab sanal makinesinde donanım sayaçlarına (RAPL) erişilemediğinden CodeCarbon güç değerini kestirimle üretir. Ölçülen enerji ile süre arasındaki korelasyon çok yüksektir (`r ≈ 0,98`); bu nedenle enerji, süreden bağımsız bir boyut olarak değil, `E = P_ort × T` ilişkisinin bir sonucu olarak yorumlanmalıdır. CodeCarbon 1 sn aralıkla örneklediğinden milisaniyelik aşamaların (ör. KNN eğitimi, Lojistik Regresyon tahmini) Joule değerleri yaklaşıktır.
- **Bulut ortamı:** Paylaşımlı sanal makinede süreler koşumlar arasında dalgalanabilir; bu, bazı modellerin standart sapmasını büyütür.
- **Hiperparametre ayarı yapılmamıştır;** modeller yukarıda belirtilen (çoğunlukla varsayılan) ayarlarla karşılaştırılmıştır.

## Kurulum ve Çalıştırma

Gerekli paketlerin kurulumu için:

```bash
pip install -r requirements.txt
```

Deneyleri baştan çalıştırmak için (CPU'ya bağlı olarak birkaç dakika sürer; `results/metrics.csv` ve `results/system_info.txt` dosyalarını üretir; veri seti OpenML'den indirildiği için internet bağlantısı gerekir):

```bash
python src/run_experiments.py
```

Özet tabloyu (`results/summary_100pct.csv`) ve grafikleri (`results/figures/*.png`) `metrics.csv` dosyasından yeniden oluşturmak için:

```bash
python src/plot_results.py
```

## Klasör Yapısı
- `src/run_experiments.py`: 125 deneylik ölçeklenme ve enerji/bellek/süre ölçüm betiği
- `src/plot_results.py`: `summary_100pct.csv` özet tablosunu ve 300 DPI ölçeklenme/ödünleşim grafiklerini üreten betik
- `results/`: Ham deney kayıtları (`metrics.csv`), %100 özet tablo (`summary_100pct.csv`), ortam bilgisi (`system_info.txt`) ve `figures/` altında 4 grafik
- `requirements.txt`: Python bağımlılık listesi