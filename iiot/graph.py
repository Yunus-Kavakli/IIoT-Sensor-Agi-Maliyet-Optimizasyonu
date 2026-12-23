"""Sensör ağı veri yapıları ve tekrarlanabilir (seed'li) rastgele ağ üreteçleri.

Kenar gösterimi: (w, u, v) demeti.
  w : u ve v sensörleri arasındaki kablo uzunluğu (Öklid mesafesi, metre)
  u, v : sensör numaraları (0 .. n-1)
Ağırlık ilk elemanda olduğu için kenarlar doğrudan "<" ile karşılaştırılabilir;
böylece sıralama algoritmaları kenarları ek bir anahtar fonksiyonu olmadan
ağırlığa göre sıralar.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

Edge = tuple[float, int, int]


@dataclass
class SensorNetwork:
    """Fabrika sahasındaki sensörler ve aralarındaki aday kablo hatları."""

    xs: list[float]
    ys: list[float]
    edges: list[Edge] = field(default_factory=list)
    size: float = 100.0  # saha kenar uzunluğu (metre)

    @property
    def n(self) -> int:
        return len(self.xs)

    @property
    def m(self) -> int:
        return len(self.edges)

    def dist(self, i: int, j: int) -> float:
        return math.hypot(self.xs[i] - self.xs[j], self.ys[i] - self.ys[j])

    def adjacency(self) -> list[list[tuple[int, float]]]:
        """Komşuluk listesi: adj[u] = [(v, w), ...]. Bellek O(V + E)."""
        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        for w, u, v in self.edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        return adj

    def distance_matrix(self) -> list[list[float]]:
        """Tam mesafe matrisi. Bellek O(V^2) – yalnızca küçük/orta n için."""
        n, xs, ys = self.n, self.xs, self.ys
        hyp = math.hypot
        return [[hyp(xs[i] - xs[j], ys[i] - ys[j]) for j in range(n)] for i in range(n)]


def center_node(net: SensorNetwork) -> int:
    """Sahanın merkezine en yakın sensör (varsayılan gateway / bakım istasyonu)."""
    c = net.size / 2
    best, best_d = 0, math.inf
    for i in range(net.n):
        d = math.hypot(net.xs[i] - c, net.ys[i] - c)
        if d < best_d:
            best, best_d = i, d
    return best


def max_edges(n: int) -> int:
    return n * (n - 1) // 2


def random_points(n: int, seed: int | None = None, size: float = 100.0) -> SensorNetwork:
    """Sahaya düzgün dağılımlı n sensör yerleştirir (kenarsız)."""
    rng = random.Random(seed)
    xs = [rng.random() * size for _ in range(n)]
    ys = [rng.random() * size for _ in range(n)]
    return SensorNetwork(xs, ys, [], size)


def random_sparse_network(n: int, m: int, seed: int | None = None,
                          size: float = 100.0) -> SensorNetwork:
    """Bağlı, rastgele bir aday kablo ağı üretir.

    1) Her i sensörü daha önceki rastgele bir sensöre bağlanır -> ağ bağlıdır.
    2) Toplam m kenara ulaşana kadar rastgele ek kenarlar eklenir.

    m, olası en fazla kenar sayısına (n(n-1)/2) kırpılır. Geçen yılki sürümde
    bu sınır olmadığı için m > n(n-1)/2 girildiğinde sonsuz döngü oluşuyordu.
    """
    if n < 1:
        raise ValueError("n >= 1 olmalı")
    m = max(n - 1, min(m, max_edges(n)))
    net = random_points(n, seed, size)
    rng = random.Random(None if seed is None else seed + 1)
    used: set[tuple[int, int]] = set()
    edges: list[Edge] = []

    def add(u: int, v: int) -> None:
        a, b = (u, v) if u < v else (v, u)
        if a == b or (a, b) in used:
            return
        used.add((a, b))
        edges.append((net.dist(a, b), a, b))

    for i in range(1, n):
        add(rng.randrange(i), i)

    remaining = m - len(edges)
    if remaining > 0:
        if m > max_edges(n) // 2:
            # Yoğun istek: kalan tüm çiftlerden örnekle (reddetme döngüsü yavaşlar)
            pool = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in used]
            rng.shuffle(pool)
            for a, b in pool[:remaining]:
                add(a, b)
        else:
            while len(edges) < m:
                add(rng.randrange(n), rng.randrange(n))
    net.edges = edges
    return net


def conveyor_line_network(n: int, seed: int | None = None, size: float = 100.0) -> SensorNetwork:
    """Konveyör hattı boyunca dizilmiş sensörler (yılan biçimli hat).

    Kablolar yalnızca hattaki ardışık sensörler arasındadır ve kenar listesi
    hattın SONUNDAN başına doğru sıralanır. Bu, Bellman–Ford için en kötü
    durumdur: her turda mesafe bilgisi yalnızca bir sensör ilerler ve
    V-1 tur gerekir -> O(V·E) = O(V^2).
    """
    rng = random.Random(seed)
    rows = max(1, int(math.sqrt(n)))
    per_row = math.ceil(n / rows)
    xs, ys = [], []
    for i in range(n):
        r, c = divmod(i, per_row)
        col = c if r % 2 == 0 else per_row - 1 - c   # yılan (serpantin) hat
        xs.append((col + 0.5) * size / per_row + rng.uniform(-0.2, 0.2))
        ys.append((r + 0.5) * size / rows + rng.uniform(-0.2, 0.2))
    net = SensorNetwork(xs, ys, [], size)
    net.edges = [(net.dist(i, i + 1), i, i + 1) for i in range(n - 2, -1, -1)]
    return net


def complete_network(n: int, seed: int | None = None, size: float = 100.0,
                     with_edges: bool = True) -> SensorNetwork:
    """Her sensör çifti arasında kablo çekilebilen (tam / yoğun) ağ.

    with_edges=False ise kenar listesi üretilmez; O(V^2) Prim ve TSP
    algoritmaları mesafeleri koordinatlardan anlık hesaplar (bellek O(V)).
    """
    net = random_points(n, seed, size)
    if with_edges:
        d = net.dist
        net.edges = [(d(a, b), a, b) for a in range(n) for b in range(a + 1, n)]
    return net
