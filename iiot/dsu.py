"""Ayrık Kümeler (Disjoint Set Union / Union-Find).

Rank'e göre birleştirme + yol sıkıştırma (path halving) ile her işlem
amortize O(α(n)) – pratikte sabit. Bellek O(n).
Özyinelemesiz yazıldığı için büyük n'de yığın taşması riski yoktur.
"""
from __future__ import annotations


class DSU:
    __slots__ = ("parent", "rank", "components")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path halving
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """a ve b farklı kümelerdeyse birleştirir ve True döner (döngü yok)."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        self.components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)
