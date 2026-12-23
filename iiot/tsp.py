"""Modül 3 – Bakım turu: Gezgin Satıcı Problemi (TSP).

Problem: Bakım teknisyeni bakım istasyonundan (düğüm 0) çıkıp her sensörü
tam bir kez ziyaret ederek istasyona döner. Toplam yürüme mesafesi en kısa
olan tur aranır. Mesafeler Öklid olduğu için üçgen eşitsizliği sağlanır
(metrik TSP). Problem NP-zordur: kesin algoritmalar üstel zaman alır, bu
yüzden büyük n için yaklaşık algoritmalar kullanılır.

Kesin (optimal) algoritmalar – yalnızca küçük n:
| Algoritma        | Yaklaşım            | Zaman              | Bellek       |
|------------------|---------------------|--------------------|--------------|
| Brute Force      | Kaba kuvvet         | O(n!)              | O(n)         |
| Held–Karp        | Dinamik Programlama | O(n^2 · 2^n)       | O(n · 2^n)   |
| Branch & Bound   | Dal ve Sınır        | En kötü O(n!)      | O(n^2)       |

Yaklaşık algoritmalar – büyük n:
| Algoritma              | Yaklaşım        | Zaman            | Garanti            |
|------------------------|-----------------|------------------|--------------------|
| En Yakın Komşu (NN)    | Açgözlü         | O(n^2)           | Yok (≈ %25 kötü)   |
| MST tabanlı 2-yaklaşım | MST + DFS       | O(n^2)           | ≤ 2 · OPT          |
| 2-opt iyileştirme      | Yerel arama     | O(n^2) / geçiş   | Yerel optimum      |

Alt sınır: Herhangi bir turdan bir kenar silinirse yayılım ağacı kalır, bu
yüzden MST ≤ OPT. Büyük n'de optimal bilinmediğinde "optimale uzaklık"
(tur / MST − 1) ile yukarıdan sınırlanır.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .mst import prim_dense
from .sorting import insertion_sort


@dataclass
class TSPResult:
    tour: list[int]
    length: float
    algorithm: str
    stats: dict = field(default_factory=dict)


# ------------------------------------------------------------------ yardımcılar
def tour_length_matrix(tour: list[int], D: list[list[float]]) -> float:
    n = len(tour)
    return sum(D[tour[i]][tour[(i + 1) % n]] for i in range(n))


def tour_length_xy(tour: list[int], xs: list[float], ys: list[float]) -> float:
    n = len(tour)
    hyp = math.hypot
    total = 0.0
    for i in range(n):
        a, b = tour[i], tour[(i + 1) % n]
        total += hyp(xs[a] - xs[b], ys[a] - ys[b])
    return total


def is_valid_tour(tour: list[int], n: int, start: int = 0) -> bool:
    return len(tour) == n and (n == 0 or tour[0] == start) and set(tour) == set(range(n))


# ------------------------------------------------------------------ Brute Force
def brute_force(D: list[list[float]]) -> TSPResult:
    """Düğüm 0 sabit, kalan (n-1)! permütasyonun TAMAMI denenir (budama yok)."""
    n = len(D)
    if n <= 1:
        return TSPResult(list(range(n)), 0.0, "Brute Force")
    best_len = math.inf
    best_tour: list[int] = []
    path = [0]
    used = [False] * n
    used[0] = True
    leaves = 0

    def rec(last: int, cost: float) -> None:
        nonlocal best_len, best_tour, leaves
        if len(path) == n:
            leaves += 1
            total = cost + D[last][0]
            if total < best_len:
                best_len = total
                best_tour = path[:]
            return
        row = D[last]
        for v in range(1, n):
            if not used[v]:
                used[v] = True
                path.append(v)
                rec(v, cost + row[v])
                path.pop()
                used[v] = False

    rec(0, 0.0)
    return TSPResult(best_tour, best_len, "Brute Force", {"tours_checked": leaves})


# ------------------------------------------------------------------ Held–Karp
def held_karp(D: list[list[float]]) -> TSPResult:
    """Held–Karp dinamik programlama.

    C(S, j) = 0'dan başlayıp S kümesindeki tüm düğümleri gezen ve j ∈ S'de
              biten en kısa yolun uzunluğu.
    C({j}, j) = d(0, j)
    C(S, j)   = min_{i ∈ S \\ {j}}  C(S \\ {j}, i) + d(i, j)
    OPT       = min_j  C({1..n-1}, j) + d(j, 0)
    Alt kümeler bit maskesiyle gösterilir (düğüm k -> bit k-1).
    """
    n = len(D)
    if n <= 2:
        tour = list(range(n))
        return TSPResult(tour, tour_length_matrix(tour, D) if n == 2 else 0.0, "Held–Karp (DP)")
    m = n - 1
    FULL = 1 << m
    INF = math.inf
    dp = [[INF] * m for _ in range(FULL)]
    par = [[-1] * m for _ in range(FULL)]
    for j in range(m):
        dp[1 << j][j] = D[0][j + 1]
    all_bits = FULL - 1
    transitions = 0
    for mask in range(1, FULL):
        row = dp[mask]
        rest = all_bits & ~mask
        if not rest:
            continue
        for j in range(m):
            c = row[j]
            if c == INF:
                continue
            dj = D[j + 1]
            r = rest
            while r:
                low = r & -r
                k = low.bit_length() - 1
                nc = c + dj[k + 1]
                nrow = dp[mask | low]
                if nc < nrow[k]:
                    nrow[k] = nc
                    par[mask | low][k] = j
                transitions += 1
                r ^= low
    best = INF
    last = -1
    for j in range(m):
        c = dp[all_bits][j] + D[j + 1][0]
        if c < best:
            best, last = c, j
    # turu geri izle
    rev = []
    mask = all_bits
    j = last
    while j != -1:
        rev.append(j + 1)
        pj = par[mask][j]
        mask ^= 1 << j
        j = pj
    tour = [0] + rev[::-1]
    return TSPResult(tour, best, "Held–Karp (DP)",
                     {"states": FULL * m, "transitions": transitions})


# ------------------------------------------------------------------ Branch & Bound
def _mst_weight_matrix(D: list[list[float]], nodes: list[int]) -> float:
    """Düğüm alt kümesinin MST ağırlığı (matris üzerinde O(k^2) Prim)."""
    k = len(nodes)
    if k <= 1:
        return 0.0
    INF = math.inf
    key = [INF] * k
    used = [False] * k
    key[0] = 0.0
    total = 0.0
    for _ in range(k):
        u, best = -1, INF
        for i in range(k):
            if not used[i] and key[i] < best:
                u, best = i, key[i]
        used[u] = True
        total += best
        row = D[nodes[u]]
        for i in range(k):
            if not used[i]:
                d = row[nodes[i]]
                if d < key[i]:
                    key[i] = d
    return total


def branch_and_bound(D: list[list[float]], initial: TSPResult | None = None,
                     time_limit: float | None = None) -> TSPResult:
    """Dal ve Sınır (derinlik öncelikli).

    Alt sınır (bound): kısmi yol 0 -> ... -> son düğüm için
        LB = kısmi_maliyet + MST({son} ∪ ziyaret_edilmemişler ∪ {0})
    Turun geri kalanı (son'dan başlayıp kalanları gezip 0'da biten yol) bu
    kümenin bir yayılım ağacıdır, dolayısıyla MST'den kısa olamaz.
    LB ≥ en iyi bilinen tur ise dal budanır. Başlangıç üst sınırı (incumbent)
    En Yakın Komşu + 2-opt ile bulunur.
    """
    n = len(D)
    if n <= 3:
        return brute_force(D)
    if initial is None:
        nn = _nearest_neighbor_matrix(D)
        initial = two_opt(nn.tour, D=D)
    best_len = initial.length
    best_tour = initial.tour[:]
    t0 = time.perf_counter()
    explored = 0
    pruned = 0
    timed_out = False
    path = [0]
    used = [False] * n
    used[0] = True

    def rec(last: int, cost: float) -> None:
        nonlocal best_len, best_tour, explored, pruned, timed_out
        if timed_out:
            return
        explored += 1
        if time_limit is not None and (explored & 1023) == 0 \
                and time.perf_counter() - t0 > time_limit:
            timed_out = True
            return
        if len(path) == n:
            total = cost + D[last][0]
            if total < best_len - 1e-12:
                best_len = total
                best_tour = path[:]
            return
        remaining = [v for v in range(1, n) if not used[v]]
        lb = cost + _mst_weight_matrix(D, [last] + remaining + [0])
        if lb >= best_len - 1e-12:
            pruned += 1
            return
        row = D[last]
        children = insertion_sort([(row[v], v) for v in remaining])  # yakın olan önce
        for d, v in children:
            if cost + d >= best_len:
                pruned += 1
                continue
            used[v] = True
            path.append(v)
            rec(v, cost + d)
            path.pop()
            used[v] = False

    rec(0, 0.0)
    return TSPResult(best_tour, best_len, "Branch & Bound",
                     {"nodes_explored": explored, "pruned": pruned,
                      "timed_out": timed_out, "initial_ub": initial.length})


# ------------------------------------------------------------------ Açgözlü: En Yakın Komşu
def nearest_neighbor(xs: list[float], ys: list[float], start: int = 0) -> TSPResult:
    """Her adımda en yakın ziyaret edilmemiş sensöre git. O(n^2), bellek O(n)."""
    n = len(xs)
    remaining = [i for i in range(n) if i != start]
    tour = [start]
    cur = start
    total = 0.0
    hyp = math.hypot
    while remaining:
        cx, cy = xs[cur], ys[cur]
        best_i, best_d = 0, math.inf
        for idx in range(len(remaining)):
            j = remaining[idx]
            d = hyp(cx - xs[j], cy - ys[j])
            if d < best_d:
                best_d, best_i = d, idx
        nxt = remaining[best_i]
        remaining[best_i] = remaining[-1]   # O(1) silme (swap-remove)
        remaining.pop()
        tour.append(nxt)
        total += best_d
        cur = nxt
    if n > 1:
        total += hyp(xs[cur] - xs[start], ys[cur] - ys[start])
    return TSPResult(tour, total, "En Yakın Komşu (Greedy)")


def _nearest_neighbor_matrix(D: list[list[float]], start: int = 0) -> TSPResult:
    n = len(D)
    used = [False] * n
    used[start] = True
    tour = [start]
    cur = start
    for _ in range(n - 1):
        row = D[cur]
        nxt, bd = -1, math.inf
        for j in range(n):
            if not used[j] and row[j] < bd:
                nxt, bd = j, row[j]
        used[nxt] = True
        tour.append(nxt)
        cur = nxt
    return TSPResult(tour, tour_length_matrix(tour, D), "En Yakın Komşu (Greedy)")


# ------------------------------------------------------------------ MST tabanlı 2-yaklaşım
def mst_2approx(xs: list[float], ys: list[float], start: int = 0) -> TSPResult:
    """1) MST'yi bul (Modül 1'deki O(V^2) Prim)  2) MST'yi start'tan DFS ile
    önce-sıra (preorder) gez  3) Tekrar eden düğümleri atla (kısayol).

    Tam MST gezintisi 2·MST uzunluğundadır; üçgen eşitsizliği nedeniyle
    kısayollar turu uzatmaz:  TUR ≤ 2·MST ≤ 2·OPT.
    """
    n = len(xs)
    mst = prim_dense(xs, ys, start)
    children: list[list[int]] = [[] for _ in range(n)]
    for _, u, v in mst.edges:
        children[u].append(v)
        children[v].append(u)
    seen = [False] * n
    tour: list[int] = []
    stack = [start]
    while stack:
        u = stack.pop()
        if seen[u]:
            continue
        seen[u] = True
        tour.append(u)
        for v in reversed(children[u]):
            if not seen[v]:
                stack.append(v)
    length = tour_length_xy(tour, xs, ys)
    return TSPResult(tour, length, "MST tabanlı 2-yaklaşım",
                     {"mst_lower_bound": mst.total})


# ------------------------------------------------------------------ Yerel arama: 2-opt
def two_opt(tour: list[int], D: list[list[float]] | None = None,
            xs: list[float] | None = None, ys: list[float] | None = None,
            time_limit: float | None = None, label: str = "2-opt") -> TSPResult:
    """2-opt: kesişen iki kenarı (a-b, c-d) kaldırıp (a-c, b-d) ile değiştir,
    aradaki parçayı ters çevir. İyileşme kalmayana (yerel optimum) ya da süre
    dolana kadar tekrarla. Her geçiş O(n^2). Turun başı (düğüm 0) sabit kalır.
    """
    t = list(tour)
    n = len(t)
    if D is not None:
        def d(i: int, j: int) -> float:
            return D[i][j]
    else:
        hyp = math.hypot

        def d(i: int, j: int) -> float:
            return hyp(xs[i] - xs[j], ys[i] - ys[j])
    if n < 4:
        L = tour_length_matrix(t, D) if D is not None else tour_length_xy(t, xs, ys)
        return TSPResult(t, L, label, {"passes": 0, "moves": 0})
    t0 = time.perf_counter()
    passes = moves = 0
    improved = True
    timed_out = False
    while improved and not timed_out:
        improved = False
        passes += 1
        for i in range(n - 2):
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                timed_out = True
                break
            a, b = t[i], t[i + 1]
            dab = d(a, b)
            j_end = n if i > 0 else n - 1   # i=0 iken son kenar (t[n-1], t[0]) komşu
            j = i + 2
            while j < j_end:
                c, e = t[j], t[(j + 1) % n]
                delta = d(a, c) + d(b, e) - dab - d(c, e)
                if delta < -1e-10:
                    lo, hi = i + 1, j        # t[i+1..j] parçasını ters çevir
                    while lo < hi:
                        t[lo], t[hi] = t[hi], t[lo]
                        lo += 1
                        hi -= 1
                    moves += 1
                    improved = True
                    b = t[i + 1]
                    dab = d(a, b)
                j += 1
    L = tour_length_matrix(t, D) if D is not None else tour_length_xy(t, xs, ys)
    return TSPResult(t, L, label, {"passes": passes, "moves": moves, "timed_out": timed_out})
