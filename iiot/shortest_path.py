"""Modül 2 – Veri gecikmesi: tek kaynaklı en kısa yollar (gateway -> sensörler).

Problem: Sensör verisi kablolar üzerinden gateway'e (ağ geçidi) ulaşır.
Gecikme, yolun toplam kablo uzunluğuyla orantılıdır. MST toplam kabloyu
en aza indirir ama bir sensörün gateway'e uzaklığını uzatabilir. En Kısa Yol
Ağacı (Shortest Path Tree, SPT) ise her sensörün gateway'e uzaklığını en aza
indirir ama daha fazla kablo gerektirir. Bu modül iki ağacı karşılaştırır.

| Algoritma     | Yaklaşım            | Zaman             | Bellek   | Negatif ağırlık |
|---------------|---------------------|-------------------|----------|-----------------|
| Dijkstra      | Açgözlü (Greedy)    | O((V + E) log V)  | O(V)     | Hayır           |
| Bellman–Ford  | Dinamik Programlama | O(V · E) en kötü  | O(V)     | Evet            |

Bellman–Ford DP bağıntısı (en fazla k kenarlı yollar):
    d_k(v) = min( d_{k-1}(v),  min_{(u,v) ∈ E} d_{k-1}(u) + w(u, v) )
    d_0(s) = 0, d_0(v) = ∞.  V-1 turda kesinleşir; bir turda hiçbir değer
    değişmezse erken durulur.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .graph import Edge
from .heap import IndexMinPQ


@dataclass
class SPResult:
    dist: list[float]
    parent: list[int]
    parent_w: list[float]          # parent[v] -> v kablosunun uzunluğu
    algorithm: str
    stats: dict = field(default_factory=dict)

    def tree_edges(self) -> list[Edge]:
        """En kısa yol ağacının (SPT) kenarları."""
        return [(self.parent_w[v], p, v) for v, p in enumerate(self.parent) if p != -1]


def dijkstra(n: int, adj: list[list[tuple[int, float]]], source: int = 0) -> SPResult:
    INF = math.inf
    dist = [INF] * n
    parent = [-1] * n
    parent_w = [0.0] * n
    dist[source] = 0.0
    pq = IndexMinPQ(n)
    pq.insert(source, 0.0)
    relaxations = 0
    while not pq.is_empty():
        u = pq.del_min()                  # açgözlü seçim: en yakın kesinleşmemiş düğüm
        du = dist[u]
        for v, w in adj[u]:
            nd = du + w
            if nd < dist[v]:
                relaxations += 1
                dist[v] = nd
                parent[v] = u
                parent_w[v] = w
                if pq.contains(v):
                    pq.decrease_key(v, nd)
                else:
                    pq.insert(v, nd)
    return SPResult(dist, parent, parent_w, "Dijkstra", {"relaxations": relaxations})


def bellman_ford(n: int, edges: list[Edge], source: int = 0) -> SPResult:
    """Yönsüz kenarlar her iki yönde gevşetilir. Negatif döngü (yönsüz
    grafta negatif kenar) varsa ValueError fırlatır."""
    INF = math.inf
    dist = [INF] * n
    parent = [-1] * n
    parent_w = [0.0] * n
    dist[source] = 0.0
    rounds = 0
    relaxations = 0
    for _ in range(n - 1):
        rounds += 1
        changed = False
        for w, u, v in edges:
            du, dv = dist[u], dist[v]
            if du + w < dv:
                dist[v] = du + w
                parent[v] = u
                parent_w[v] = w
                changed = True
                relaxations += 1
            elif dv + w < du:
                dist[u] = dv + w
                parent[u] = v
                parent_w[u] = w
                changed = True
                relaxations += 1
        if not changed:
            break
    else:
        for w, u, v in edges:
            if dist[u] + w < dist[v] or dist[v] + w < dist[u]:
                raise ValueError("Negatif ağırlıklı döngü var.")
    return SPResult(dist, parent, parent_w, "Bellman–Ford (DP)",
                    {"rounds": rounds, "relaxations": relaxations})


def tree_distances(n: int, tree_edges: list[Edge], root: int = 0) -> tuple[list[float], list[int]]:
    """Bir ağaç (ör. MST) üzerinde kökten her düğüme yol uzunluğu ve atlama
    (hop) sayısı. Ağaçta iki düğüm arasında tek yol vardır -> O(V) DFS."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for w, u, v in tree_edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist = [math.inf] * n
    hops = [-1] * n
    dist[root] = 0.0
    hops[root] = 0
    stack = [root]
    while stack:
        u = stack.pop()
        for v, w in adj[u]:
            if hops[v] == -1:
                dist[v] = dist[u] + w
                hops[v] = hops[u] + 1
                stack.append(v)
    return dist, hops


def hop_counts(parent: list[int], root: int = 0) -> list[int]:
    n = len(parent)
    hops = [-1] * n
    hops[root] = 0
    for v in range(n):
        path = []
        x = v
        while hops[x] == -1:
            path.append(x)
            x = parent[x]
            if x == -1:
                break
        if x == -1:
            continue
        h = hops[x]
        for y in reversed(path):
            h += 1
            hops[y] = h
    return hops


def summarize(dist: list[float]) -> dict:
    finite = [d for d in dist if d != math.inf]
    return {
        "ortalama": sum(finite) / len(finite) if finite else 0.0,
        "en_kotu": max(finite) if finite else 0.0,
    }
