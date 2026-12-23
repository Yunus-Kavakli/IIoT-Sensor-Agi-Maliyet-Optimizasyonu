"""Öncelik kuyrukları: ikili min-heap ve indeksli min öncelik kuyruğu.

Python'un heapq modülü yerine kendi yazdığımız yapılar kullanılır.

| Yapı          | insert   | del_min  | decrease_key | Bellek |
|---------------|----------|----------|--------------|--------|
| BinaryMinHeap | O(log n) | O(log n) | –            | O(n)   |
| IndexMinPQ    | O(log V) | O(log V) | O(log V)     | O(V)   |
"""
from __future__ import annotations


class BinaryMinHeap:
    """Dizi tabanlı ikili min-heap. a[k]'nın çocukları a[2k+1] ve a[2k+2]."""

    __slots__ = ("_a",)

    def __init__(self) -> None:
        self._a: list = []

    def __len__(self) -> int:
        return len(self._a)

    def push(self, item) -> None:
        a = self._a
        a.append(item)
        k = len(a) - 1
        # swim: ebeveyninden küçük olduğu sürece yukarı taşı
        while k > 0:
            p = (k - 1) >> 1
            if item < a[p]:
                a[k] = a[p]
                k = p
            else:
                break
        a[k] = item

    def pop(self):
        a = self._a
        last = a.pop()
        if not a:
            return last
        top = a[0]
        # sink: son elemanı köke koyup aşağı indir
        n = len(a)
        k = 0
        while True:
            j = 2 * k + 1
            if j >= n:
                break
            if j + 1 < n and a[j + 1] < a[j]:
                j += 1
            if a[j] < last:
                a[k] = a[j]
                k = j
            else:
                break
        a[k] = last
        return top

    def peek(self):
        return self._a[0]


class IndexMinPQ:
    """İndeksli min öncelik kuyruğu (Sedgewick & Wayne).

    0..maxn-1 arası tam sayı indekslerine anahtar atar; bir indeksin
    anahtarı O(log V)'de azaltılabilir. Eager Prim ve Dijkstra'da kullanılır.
    """

    __slots__ = ("n", "pq", "qp", "keys")

    def __init__(self, maxn: int) -> None:
        self.n = 0
        self.pq = [0] * (maxn + 1)   # 1 tabanlı heap: pq[k] = indeks
        self.qp = [-1] * maxn        # ters: qp[i] = i'nin heap'teki konumu
        self.keys = [0.0] * maxn

    def __len__(self) -> int:
        return self.n

    def is_empty(self) -> bool:
        return self.n == 0

    def contains(self, i: int) -> bool:
        return self.qp[i] != -1

    def insert(self, i: int, key: float) -> None:
        self.n += 1
        self.qp[i] = self.n
        self.pq[self.n] = i
        self.keys[i] = key
        self._swim(self.n)

    def decrease_key(self, i: int, key: float) -> None:
        self.keys[i] = key
        self._swim(self.qp[i])

    def del_min(self) -> int:
        pq = self.pq
        mn = pq[1]
        self._exch(1, self.n)
        self.n -= 1
        self._sink(1)
        self.qp[mn] = -1
        return mn

    def min_key(self) -> float:
        return self.keys[self.pq[1]]

    # -- iç yardımcılar
    def _greater(self, i: int, j: int) -> bool:
        return self.keys[self.pq[i]] > self.keys[self.pq[j]]

    def _exch(self, i: int, j: int) -> None:
        pq, qp = self.pq, self.qp
        pq[i], pq[j] = pq[j], pq[i]
        qp[pq[i]] = i
        qp[pq[j]] = j

    def _swim(self, k: int) -> None:
        while k > 1 and self._greater(k >> 1, k):
            self._exch(k, k >> 1)
            k >>= 1

    def _sink(self, k: int) -> None:
        n = self.n
        while 2 * k <= n:
            j = 2 * k
            if j < n and self._greater(j, j + 1):
                j += 1
            if not self._greater(k, j):
                break
            self._exch(k, j)
            k = j
