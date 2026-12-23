"""Modül 1 – Kablolama maliyeti: Minimum Yayılım Ağacı (MST).

Problem: n sensörün hepsini merkeze bağlayan, döngüsüz ve toplam kablo
uzunluğu en küçük olan kablo ağını bulmak.

Tüm algoritmalar Açgözlü (Greedy) yaklaşımdır ve "kesme özelliği" (cut
property) sayesinde OPTİMAL sonuç garanti eder: herhangi bir kesmeyi geçen en
hafif kenar bir MST'ye aittir.

| Algoritma                  | Zaman          | Ek bellek | Uygun olduğu durum      |
|----------------------------|----------------|-----------|-------------------------|
| Kruskal (+ Merge/Quick/Heap)| O(E log E)    | O(E)      | Seyrek ağ, kenar listesi|
| Prim – lazy (BinaryMinHeap)| O(E log E)     | O(E)      | Seyrek ağ               |
| Prim – eager (IndexMinPQ)  | O(E log V)     | O(V)      | Seyrek/orta ağ          |
| Prim – yoğun (dizi)        | O(V^2)         | O(V)      | Tam/yoğun ağ (E ≈ V^2)  |

Not: E ≤ V^2 olduğundan log E ≤ 2 log V, yani O(E log E) = O(E log V).
Fark asimptotik değil, sabit çarpan ve bellek düzeyindedir.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .dsu import DSU
from .graph import Edge
from .heap import BinaryMinHeap, IndexMinPQ
from .sorting import merge_sort


@dataclass
class MSTResult:
    edges: list[Edge]
    total: float
    algorithm: str
    stats: dict = field(default_factory=dict)


class DisconnectedGraphError(ValueError):
    pass


def kruskal(n: int, edges: list[Edge], sorter: Callable[[list], list] = merge_sort,
            sorter_name: str = "Merge Sort") -> MSTResult:
    """Kruskal: kenarları ağırlığa göre sırala, döngü oluşturmayanları seç.

    1. Sıralama           : sorter ile O(E log E)
    2. Kenar tarama       : E kez find/union, her biri amortize O(α(V))
    """
    if n <= 1:
        return MSTResult([], 0.0, f"Kruskal ({sorter_name})", {"examined": 0})
    ordered = sorter(edges)
    dsu = DSU(n)
    mst: list[Edge] = []
    total = 0.0
    examined = 0
    rejected = 0
    for e in ordered:
        examined += 1
        if dsu.union(e[1], e[2]):
            mst.append(e)
            total += e[0]
            if len(mst) == n - 1:
                break
        else:
            rejected += 1
    if len(mst) != n - 1:
        raise DisconnectedGraphError("Ağ bağlı değil; yayılım ağacı yok.")
    return MSTResult(mst, total, f"Kruskal ({sorter_name})",
                     {"examined": examined, "rejected_cycle": rejected,
                      "not_examined": len(edges) - examined})


def prim_lazy(n: int, adj: list[list[tuple[int, float]]], start: int = 0) -> MSTResult:
    """Lazy Prim: kesmeyi geçen tüm kenarlar heap'e atılır, eskiyenler atlanır.

    Heap'te aynı anda E kenara kadar bulunabilir -> zaman O(E log E), bellek O(E).
    """
    if n <= 1:
        return MSTResult([], 0.0, "Prim (lazy, min-heap)")
    in_tree = [False] * n
    heap = BinaryMinHeap()
    mst: list[Edge] = []
    total = 0.0
    max_heap = 0

    def visit(u: int) -> None:
        in_tree[u] = True
        for v, w in adj[u]:
            if not in_tree[v]:
                heap.push((w, u, v))

    visit(start)
    while len(heap) and len(mst) < n - 1:
        if len(heap) > max_heap:
            max_heap = len(heap)
        w, u, v = heap.pop()
        if in_tree[v]:
            continue                      # eskimiş (lazy) kenar
        mst.append((w, u, v))
        total += w
        visit(v)
    if len(mst) != n - 1:
        raise DisconnectedGraphError("Ağ bağlı değil; yayılım ağacı yok.")
    return MSTResult(mst, total, "Prim (lazy, min-heap)", {"max_pq_size": max_heap})


def prim_eager(n: int, adj: list[list[tuple[int, float]]], start: int = 0) -> MSTResult:
    """Eager Prim: her ağaç dışı düğüm için yalnızca en iyi kenar tutulur.

    IndexMinPQ.decrease_key ile zaman O(E log V), bellek O(V).
    """
    if n <= 1:
        return MSTResult([], 0.0, "Prim (eager, indexed PQ)")
    INF = math.inf
    dist_to = [INF] * n
    edge_to = [-1] * n
    in_tree = [False] * n
    pq = IndexMinPQ(n)
    dist_to[start] = 0.0
    pq.insert(start, 0.0)
    mst: list[Edge] = []
    total = 0.0
    while not pq.is_empty():
        u = pq.del_min()
        in_tree[u] = True
        if edge_to[u] != -1:
            w = dist_to[u]
            mst.append((w, edge_to[u], u))
            total += w
        for v, w in adj[u]:
            if in_tree[v] or w >= dist_to[v]:
                continue
            dist_to[v] = w
            edge_to[v] = u
            if pq.contains(v):
                pq.decrease_key(v, w)
            else:
                pq.insert(v, w)
    if len(mst) != n - 1:
        raise DisconnectedGraphError("Ağ bağlı değil; yayılım ağacı yok.")
    return MSTResult(mst, total, "Prim (eager, indexed PQ)")


def prim_dense(xs: list[float], ys: list[float], start: int = 0,
               nodes: list[int] | None = None) -> MSTResult:
    """Yoğun (tam) ağ için O(V^2) Prim – heap kullanmaz.

    Her sensör çifti arasında kablo çekilebildiği durumda kenar listesi
    tutulmaz; mesafeler koordinatlardan anlık hesaplanır. Bellek O(V).
    nodes verilirse yalnızca bu düğüm alt kümesinin MST'si bulunur
    (TSP Branch & Bound alt sınırında kullanılır).
    """
    ids = list(range(len(xs))) if nodes is None else list(nodes)
    k = len(ids)
    if k <= 1:
        return MSTResult([], 0.0, "Prim (yoğun, O(V^2))")
    INF = math.inf
    hyp = math.hypot
    key = [INF] * k
    parent = [-1] * k
    used = [False] * k
    s = ids.index(start) if nodes is not None and start in ids else 0
    key[s] = 0.0
    total = 0.0
    mst: list[Edge] = []
    for _ in range(k):
        # en küçük anahtarlı ağaç dışı düğümü doğrusal taramayla bul: O(V)
        u = -1
        best = INF
        for i in range(k):
            if not used[i] and key[i] < best:
                best = key[i]
                u = i
        used[u] = True
        if parent[u] != -1:
            total += best
            mst.append((best, ids[parent[u]], ids[u]))
        ux, uy = xs[ids[u]], ys[ids[u]]
        # komşu anahtarlarını güncelle: O(V)
        for i in range(k):
            if not used[i]:
                j = ids[i]
                d = hyp(ux - xs[j], uy - ys[j])
                if d < key[i]:
                    key[i] = d
                    parent[i] = u
    return MSTResult(mst, total, "Prim (yoğun, O(V^2))")
