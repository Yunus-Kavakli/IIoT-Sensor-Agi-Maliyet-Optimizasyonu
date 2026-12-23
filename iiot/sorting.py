"""Sıralama algoritmaları (Kruskal'ın kenar sıralama adımı için).

Tüm fonksiyonlar girdiyi DEĞİŞTİRMEZ; sıralanmış yeni bir liste döndürür.
Elemanlar "<" ile karşılaştırılabilir olmalıdır (ör. (w, u, v) kenar demetleri).

| Algoritma      | Yaklaşım        | En iyi     | Ortalama   | En kötü    | Ek bellek | Kararlı |
|----------------|-----------------|------------|------------|------------|-----------|---------|
| Insertion Sort | Artımlı         | O(n)       | O(n^2)     | O(n^2)     | O(1)      | Evet    |
| Merge Sort     | Böl ve Yönet    | O(n log n) | O(n log n) | O(n log n) | O(n)      | Evet    |
| Quick Sort     | Böl ve Yönet    | O(n log n) | O(n log n) | O(n^2)*    | O(log n)  | Hayır   |
| Heap Sort      | Öncelik kuyruğu | O(n log n) | O(n log n) | O(n log n) | O(1)      | Hayır   |

* Rastgele karıştırma sayesinde en kötü durumun olasılığı ihmal edilebilir.
Merge Sort ve Quick Sort'ta küçük alt dizilerde (<= CUTOFF) Insertion Sort'a
geçilir (Sedgewick'in önerdiği iyileştirme).
"""
from __future__ import annotations

import random

CUTOFF = 12


# ---------------------------------------------------------------- Insertion
def insertion_sort_range(a: list, lo: int, hi: int) -> None:
    """a[lo..hi] (hi dahil) aralığını yerinde sıralar."""
    for i in range(lo + 1, hi + 1):
        x = a[i]
        j = i - 1
        while j >= lo and x < a[j]:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x


def insertion_sort(items: list) -> list:
    a = list(items)
    insertion_sort_range(a, 0, len(a) - 1)
    return a


# ---------------------------------------------------------------- Merge Sort
def merge_sort(items: list) -> list:
    """Yukarıdan aşağı (top-down) Merge Sort – Böl ve Yönet.

    T(n) = 2T(n/2) + Θ(n)  =>  Θ(n log n)  (Master teoremi, durum 2)
    """
    a = list(items)
    if len(a) > 1:
        aux = a[:]
        _msort(a, aux, 0, len(a) - 1)
    return a


def _msort(a: list, aux: list, lo: int, hi: int) -> None:
    if hi - lo < CUTOFF:
        insertion_sort_range(a, lo, hi)
        return
    mid = (lo + hi) // 2
    _msort(a, aux, lo, mid)          # Böl: sol yarı
    _msort(a, aux, mid + 1, hi)      # Böl: sağ yarı
    if not (a[mid + 1] < a[mid]):    # Zaten sıralıysa birleştirmeyi atla
        return
    _merge(a, aux, lo, mid, hi)      # Birleştir (yönet)


def _merge(a: list, aux: list, lo: int, mid: int, hi: int) -> None:
    for k in range(lo, hi + 1):
        aux[k] = a[k]
    i, j = lo, mid + 1
    for k in range(lo, hi + 1):
        if i > mid:
            a[k] = aux[j]; j += 1
        elif j > hi:
            a[k] = aux[i]; i += 1
        elif aux[j] < aux[i]:
            a[k] = aux[j]; j += 1
        else:                         # eşitlikte soldakini al -> kararlı
            a[k] = aux[i]; i += 1


# ---------------------------------------------------------------- Quick Sort
def knuth_shuffle(a: list, rng: random.Random) -> None:
    """Fisher–Yates / Knuth karıştırması, O(n)."""
    for i in range(len(a) - 1, 0, -1):
        r = rng.randint(0, i)
        a[i], a[r] = a[r], a[i]


def quick_sort(items: list, seed: int = 0) -> list:
    """Rastgeleleştirilmiş, 3-yollu bölümlemeli Quick Sort – Böl ve Yönet.

    Eşit anahtarlar (aynı uzunluktaki kablolar) 3-yollu bölümleme
    (Dijkstra) ile tek geçişte ayrılır. Yığın derinliğini O(log n)'de
    tutmak için küçük parçaya özyineleme, büyük parçaya döngü uygulanır.
    """
    a = list(items)
    knuth_shuffle(a, random.Random(seed))
    _qsort(a, 0, len(a) - 1)
    return a


def _qsort(a: list, lo: int, hi: int) -> None:
    while hi - lo >= CUTOFF:
        lt, gt = _partition3(a, lo, hi)
        if lt - lo < hi - gt:
            _qsort(a, lo, lt - 1)
            lo = gt + 1
        else:
            _qsort(a, gt + 1, hi)
            hi = lt - 1
    insertion_sort_range(a, lo, hi)


def _partition3(a: list, lo: int, hi: int) -> tuple[int, int]:
    """a[lo..lt-1] < v = a[lt..gt] < a[gt+1..hi]"""
    v = a[lo]
    lt, i, gt = lo, lo + 1, hi
    while i <= gt:
        x = a[i]
        if x < v:
            a[lt], a[i] = x, a[lt]
            lt += 1
            i += 1
        elif v < x:
            a[i], a[gt] = a[gt], x
            gt -= 1
        else:
            i += 1
    return lt, gt


# ---------------------------------------------------------------- Heap Sort
def heap_sort(items: list) -> list:
    """Heap Sort: aşağıdan yukarı max-heap kurulumu O(n) + n kez sink O(n log n)."""
    a = list(items)
    n = len(a)
    for k in range(n // 2 - 1, -1, -1):
        _sink_max(a, k, n)
    while n > 1:
        n -= 1
        a[0], a[n] = a[n], a[0]
        _sink_max(a, 0, n)
    return a


def _sink_max(a: list, k: int, n: int) -> None:
    x = a[k]
    while True:
        j = 2 * k + 1
        if j >= n:
            break
        if j + 1 < n and a[j] < a[j + 1]:
            j += 1
        if not (x < a[j]):
            break
        a[k] = a[j]
        k = j
    a[k] = x


def python_sorted(items: list) -> list:
    """REFERANS: Python'un yerleşik Timsort'u (C ile yazılmış).

    Algoritmalarda kullanılmaz; yalnızca deneylerde kendi yazdığımız
    sıralamaların yorumlanan Python ile C uygulaması arasındaki sabit
    çarpan farkını göstermek için karşılaştırılır.
    """
    return sorted(items)


SORTERS = {
    "Merge Sort": merge_sort,
    "Quick Sort": quick_sort,
    "Heap Sort": heap_sort,
}

REFERENCE_SORTERS = {"Python sorted (Timsort, referans)": python_sorted}
