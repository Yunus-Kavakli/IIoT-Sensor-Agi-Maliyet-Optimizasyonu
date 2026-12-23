# IIoT Sensör Ağı Tasarım ve Bakım Optimizasyonu

**BMT317 Algoritmalar Dönem Projesi (2026-2027)** – Gazi Üniversitesi Teknoloji Fakültesi Bilgisayar Mühendisliği
Yunus Kavaklı · Kağan Güner — Danışman: Doç. Dr. Adem Tekerek

Bir akıllı fabrikadaki sensör ağı için üç gerçek mühendislik problemi aynı ağ üzerinde çözülür ve
farklı algoritma tasarım yaklaşımları doğruluk, süre, bellek, çözüm kalitesi ve ölçeklenebilirlik
açısından karşılaştırılır.

**Canlı demo:** [iiot-sensor-agi.streamlit.app](https://iiot-sensor-agi.streamlit.app/) (Streamlit Community Cloud)

| Modül | Problem | Algoritmalar | Tasarım yaklaşımları |
|---|---|---|---|
| 1. Kablolama maliyeti | Tüm sensörleri en az kabloyla bağlamak (MST) | Kruskal + DSU (kenar sıralaması **Merge Sort / Quick Sort / Heap Sort** ile), Prim (lazy min-heap, eager indexed PQ, yoğun O(V²)) | Açgözlü, Böl ve Yönet |
| 2. Veri gecikmesi | Gateway'den her sensöre en kısa yol; MST ile maliyet–gecikme ödünleşimi | **Dijkstra**, **Bellman–Ford** | Açgözlü, Dinamik Programlama |
| 3. Bakım turu | Teknisyenin tüm sensörleri gezip döndüğü en kısa tur (TSP) | **Brute Force**, **Held–Karp**, **Branch & Bound** (kesin); **En Yakın Komşu**, **MST tabanlı 2-yaklaşım**, **2-opt** (yaklaşık) | Kaba kuvvet, Dinamik Programlama, Dal ve Sınır, Açgözlü, Yerel arama |

Aynı alt problemin birden fazla yöntemle çözüldüğü yerler: MST (5 yöntem), en kısa yol (2 yöntem),
TSP (6 yöntem), kenar sıralama (3 yöntem + referans).

## Klasör yapısı

```
app.py                 Streamlit arayüzü (5 sekme)
benchmark.py           Performans deneyleri -> results/
iiot/                  Algoritma çekirdeği (tamamı ekip tarafından kodlandı)
  graph.py             Sensör ağı veri yapısı, seed'li ağ üreteçleri
  sorting.py           Insertion, Merge, Quick (3-yollu), Heap Sort
  heap.py              BinaryMinHeap, IndexMinPQ
  dsu.py               Union-Find (rank + yol sıkıştırma)
  mst.py               Kruskal, Prim (lazy / eager / yoğun)
  shortest_path.py     Dijkstra, Bellman–Ford, ağaç uzaklıkları
  tsp.py               Brute Force, Held–Karp, Branch & Bound, En Yakın Komşu, MST 2-yaklaşım, 2-opt
  measure.py           Süre (medyan) ve bellek (tracemalloc) ölçümü
tests/                 Doğruluk testleri (pytest)
results/               Deney çıktıları (CSV + PNG + ortam.json)
requirements.txt       Uygulama bağımlılıkları (Streamlit Cloud bunu kullanır)
requirements-dev.txt   Test bağımlılıkları (pytest, NetworkX)
```

Geçen yılın (2025-2026) sürümü bu deponun commit geçmişinde durmaktadır.

## Kurulum ve çalıştırma (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt   # uygulama + test paketleri

streamlit run app.py          # arayüz
python -m pytest -q           # doğruluk testleri
python benchmark.py           # tüm deneyler (~8-10 dk), sonuçlar results/ klasörüne
python benchmark.py --hizli   # kısa deneme (~1 dk)
```

## Yayına alma (Streamlit Community Cloud)

1. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabıyla oturum açın.
2. **Create app → Deploy a public app from GitHub** seçin.
3. Depo: `Yunus-Kavakli/IIoT-Sensor-Agi-Maliyet-Optimizasyonu`, dal: `main`, ana dosya: `app.py`.
4. **Advanced settings** bölümünde Python sürümünü **3.12** seçin, ardından **Deploy**.

Uygulama birkaç dakika içinde `https://<seçilen-ad>.streamlit.app` adresinde açılır. `main` dalına
gönderilen her değişiklik uygulamaya otomatik olarak yansır.

## Deney koşulları

* Sensörler 100 m × 100 m'lik sahaya düzgün dağılımla yerleştirilir; kablo uzunluğu Öklid mesafesidir.
* Seyrek ağ: önce rastgele bir yayılım ağacı (bağlılık garantisi), sonra toplam **E = 3N** olana kadar rastgele aday hat.
* Yoğun ağ: her sensör çifti bağlanabilir, E = N(N−1)/2.
* En kötü durum ağı (Bellman–Ford): konveyör hattı boyunca dizili sensörler, kenarlar ters sırada.
* Tüm ağlar sabit **seed = 2026** ile üretilir (tekrarlanabilir).
* Boyutlar: 100 / 1.000 / 5.000 / 10.000 / 50.000 kayıt. Hesaplama maliyetine göre uyarlananlar:
  yoğun MST ≤ 1.000 sensör (≈ 500.000 kenar), Brute Force ≤ 10, Branch & Bound ≤ 16, Held–Karp ≤ 18,
  O(n²) TSP sezgiselleri ≤ 10.000, 2-opt ≤ 1.000 nokta.
* Süre: `time.perf_counter`, 5 / 3 / 1 tekrarın **medyanı** (n ≤ 1.000 / ≤ 10.000 / 50.000), ölçüm sırasında gc kapalı.
* Bellek: `tracemalloc` ile algoritmanın ek tepe belleği (çıktı listesi dahil, girdi hariç), ayrı çalıştırmada.
* Donanım ve yazılım bilgisi her çalıştırmada `results/ortam.json` dosyasına yazılır.

## Hazır fonksiyon / kütüphane kullanımı ve gerekçeleri

| Kullanılan | Nerede | Gerekçe |
|---|---|---|
| `sorted()` (Timsort) | Yalnızca `benchmark.py`'de **referans** olarak ve testlerde doğrulamada | Kendi sıralamalarımızın yorumlanan Python ile C uygulaması arasındaki sabit çarpan farkını göstermek için. Algoritmaların içinde kullanılmaz. |
| `heapq` | Hiçbir yerde | Yerine `BinaryMinHeap` ve `IndexMinPQ` yazıldı. |
| `math.hypot`, `random.Random` | Mesafe hesabı, veri üretimi | Temel matematik ve seed'li rastgele sayı üretimi; algoritmanın mantığı değildir. |
| `list`, `dict`, `set` | Her yerde | Dilin temel veri yapıları. |
| NetworkX | Yalnızca `tests/` | MST ve en kısa yol sonuçlarını bağımsız ve yaygın kabul görmüş bir uygulamayla karşılaştırmak için (test oracle). Uygulamada kullanılmaz. |
| Streamlit, Matplotlib, Pandas | Arayüz, grafik, tablo | Görselleştirme ve sunum; algoritmalarla ilgisi yok. |
| `tracemalloc`, `time.perf_counter` | `iiot/measure.py` | Standart ölçüm araçları. |

## Geçen yıla göre düzeltilen hatalar

1. Aday hat sayısı E > N(N−1)/2 girildiğinde ağ üreteci sonsuz döngüye giriyordu (N ≤ 14'te varsayılan ayarla uygulama donuyordu). E artık üst sınıra kırpılıyor ve arayüzde sınırlı.
2. Kruskal tablosunda MST tamamlandıktan sonra hiç incelenmeyen kenarlar "Reddedildi" görünüyordu; artık "İncelenmedi" olarak ayrılıyor.
3. "E·log E ile E·log N adım sayısı" karşılaştırması kaldırıldı: Big-O adım sayısı vermez ve log E ≤ 2 log V olduğundan iki ifade aynı sınıftadır. Fark deneylerle ölçülüyor.
4. Kullanılmayan NetworkX importu kaldırıldı; DSU `find` fonksiyonu özyinelemesiz yapıldı.
5. Sıralama ve öncelik kuyruğu artık hazır fonksiyonlar yerine kendi kodumuzla yapılıyor.
6. Deneyler seed'li ve tekrarlanabilir; grafiklerde eksen başlıkları ve log ölçek var.
