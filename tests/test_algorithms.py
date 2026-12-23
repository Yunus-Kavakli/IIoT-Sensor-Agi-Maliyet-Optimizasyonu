"""Doğruluk testleri.  Çalıştırma:  python -m pytest -q

Referans (oracle) olarak NetworkX kütüphanesi kullanılır. NetworkX
uygulamada KULLANILMAZ; yalnızca bizim yazdığımız algoritmaların sonuçlarını
bağımsız, yaygın kabul görmüş bir uygulamayla karşılaştırmak için testlerde
yer alır. TSP'de ise küçük örneklerde Brute Force sonucu referanstır.
"""
import math
import random

import networkx as nx
import pytest

from iiot.dsu import DSU
from iiot.graph import complete_network, max_edges, random_sparse_network
from iiot.heap import BinaryMinHeap, IndexMinPQ
from iiot.mst import kruskal, prim_dense, prim_eager, prim_lazy
from iiot.shortest_path import bellman_ford, dijkstra, hop_counts, tree_distances
from iiot.sorting import heap_sort, insertion_sort, merge_sort, quick_sort
from iiot.tsp import (branch_and_bound, brute_force, held_karp, is_valid_tour,
                      mst_2approx, nearest_neighbor, tour_length_xy, two_opt)

SORTS = [merge_sort, quick_sort, heap_sort, insertion_sort]


def to_nx(net):
    G = nx.Graph()
    G.add_nodes_from(range(net.n))
    for w, u, v in net.edges:
        G.add_edge(u, v, weight=w)
    return G


# ------------------------------------------------------------------ sıralama
@pytest.mark.parametrize("sort", SORTS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("case", ["bos", "tek", "rastgele", "sirali", "ters", "tekrarli"])
def test_sorting(sort, case):
    rng = random.Random(42)
    data = {
        "bos": [],
        "tek": [5],
        "rastgele": [rng.random() for _ in range(500)],
        "sirali": list(range(300)),
        "ters": list(range(300, 0, -1)),
        "tekrarli": [rng.randint(0, 5) for _ in range(400)],
    }[case]
    original = list(data)
    assert sort(data) == sorted(data)
    assert data == original, "girdi değiştirilmemeli"


def test_merge_sort_stable():
    items = [(1, "a"), (0, "b"), (1, "c"), (0, "d")]

    class K:
        def __init__(self, t): self.t = t
        def __lt__(self, o): return self.t[0] < o.t[0]
    out = [k.t for k in merge_sort([K(t) for t in items])]
    assert out == [(0, "b"), (0, "d"), (1, "a"), (1, "c")]


def test_sort_edges():
    net = random_sparse_network(300, 900, seed=1)
    ref = sorted(net.edges)
    for s in (merge_sort, quick_sort, heap_sort):
        assert [e[0] for e in s(net.edges)] == [e[0] for e in ref]


# ------------------------------------------------------------------ veri yapıları
def test_binary_heap():
    rng = random.Random(3)
    h = BinaryMinHeap()
    data = [rng.random() for _ in range(1000)]
    for x in data:
        h.push(x)
    assert [h.pop() for _ in range(len(data))] == sorted(data)


def test_index_min_pq():
    rng = random.Random(4)
    pq = IndexMinPQ(100)
    keys = {}
    for i in range(100):
        keys[i] = rng.random() * 10
        pq.insert(i, keys[i])
    for i in range(0, 100, 3):
        keys[i] -= 5
        pq.decrease_key(i, keys[i])
    out = [pq.del_min() for _ in range(100)]
    assert [keys[i] for i in out] == sorted(keys.values())


def test_dsu():
    d = DSU(6)
    assert d.union(0, 1) and d.union(2, 3) and d.union(1, 3)
    assert not d.union(0, 2)
    assert d.connected(0, 3) and not d.connected(0, 4)
    assert d.components == 3


# ------------------------------------------------------------------ graf üreteci
def test_generator_caps_edges_no_hang():
    """Geçen yılki hata: m > n(n-1)/2 iken sonsuz döngü."""
    net = random_sparse_network(10, 100, seed=0)
    assert net.m == max_edges(10) == 45


def test_generator_connected_and_reproducible():
    a = random_sparse_network(200, 600, seed=7)
    b = random_sparse_network(200, 600, seed=7)
    assert a.edges == b.edges and a.xs == b.xs
    assert nx.is_connected(to_nx(a))
    assert a.m == 600


# ------------------------------------------------------------------ MST
@pytest.mark.parametrize("seed", range(25))
def test_mst_matches_networkx(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 120)
    m = rng.randint(n - 1, max_edges(n))
    net = random_sparse_network(n, m, seed=seed)
    ref = nx.minimum_spanning_tree(to_nx(net)).size(weight="weight")
    adj = net.adjacency()
    results = [kruskal(net.n, net.edges, s) for s in (merge_sort, quick_sort, heap_sort)]
    results += [prim_lazy(net.n, adj), prim_eager(net.n, adj)]
    for r in results:
        assert len(r.edges) == n - 1, r.algorithm
        assert math.isclose(r.total, ref, rel_tol=1e-9, abs_tol=1e-9), r.algorithm
        assert nx.is_tree(nx.Graph([(u, v) for _, u, v in r.edges])) or n == 1


@pytest.mark.parametrize("n", [1, 2, 3, 50, 200])
def test_prim_dense_matches_complete_graph(n):
    net = complete_network(n, seed=n)
    r = prim_dense(net.xs, net.ys)
    if n > 1:
        ref = nx.minimum_spanning_tree(to_nx(net)).size(weight="weight")
        assert math.isclose(r.total, ref, rel_tol=1e-9)
        assert math.isclose(kruskal(n, net.edges).total, ref, rel_tol=1e-9)
    assert len(r.edges) == max(0, n - 1)


# ------------------------------------------------------------------ en kısa yol
@pytest.mark.parametrize("seed", range(15))
def test_shortest_paths_match_networkx(seed):
    rng = random.Random(100 + seed)
    n = rng.randint(2, 150)
    m = rng.randint(n - 1, min(max_edges(n), 4 * n))
    net = random_sparse_network(n, m, seed=seed)
    src = rng.randrange(n)
    ref = nx.single_source_dijkstra_path_length(to_nx(net), src)
    d = dijkstra(net.n, net.adjacency(), src)
    b = bellman_ford(net.n, net.edges, src)
    for v in range(n):
        assert math.isclose(d.dist[v], ref[v], abs_tol=1e-9)
        assert math.isclose(b.dist[v], ref[v], abs_tol=1e-9)
    # SPT bir ağaçtır ve ağaç üzerindeki uzaklıklar en kısa yollara eşittir
    for res in (d, b):
        tree = res.tree_edges()
        assert len(tree) == n - 1
        td, _ = tree_distances(n, tree, src)
        assert all(math.isclose(td[v], ref[v], abs_tol=1e-6) for v in range(n))


def test_spt_vs_mst_tradeoff():
    """MST toplam kabloda, SPT gateway uzaklığında en iyidir."""
    net = random_sparse_network(400, 1600, seed=5)
    adj = net.adjacency()
    mst = kruskal(net.n, net.edges)
    spt = dijkstra(net.n, adj, 0)
    mst_dist, _ = tree_distances(net.n, mst.edges, 0)
    assert mst.total <= sum(w for w, _, _ in spt.tree_edges()) + 1e-9
    assert all(spt.dist[v] <= mst_dist[v] + 1e-9 for v in range(net.n))


def test_hop_counts():
    parent = [-1, 0, 1, 1, 3]
    assert hop_counts(parent, 0) == [0, 1, 2, 2, 3]


# ------------------------------------------------------------------ TSP
@pytest.mark.parametrize("seed", range(12))
def test_exact_tsp_agree(seed):
    n = 4 + seed % 6                   # 4..9 düğüm
    net = complete_network(n, seed=seed, with_edges=False)
    D = net.distance_matrix()
    bf = brute_force(D)
    hk = held_karp(D)
    bb = branch_and_bound(D)
    for r in (bf, hk, bb):
        assert is_valid_tour(r.tour, n), r.algorithm
        assert math.isclose(tour_length_xy(r.tour, net.xs, net.ys), r.length, rel_tol=1e-9)
    assert math.isclose(hk.length, bf.length, rel_tol=1e-9)
    assert math.isclose(bb.length, bf.length, rel_tol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tsp_tiny(n):
    net = complete_network(n, seed=1, with_edges=False)
    D = net.distance_matrix()
    for r in (brute_force(D), held_karp(D), branch_and_bound(D)):
        assert is_valid_tour(r.tour, n)


@pytest.mark.parametrize("seed", range(10))
def test_heuristics_valid_and_bounded(seed):
    n = 8 + seed
    net = complete_network(n, seed=50 + seed, with_edges=False)
    D = net.distance_matrix()
    opt = held_karp(D).length
    mst_lb = prim_dense(net.xs, net.ys).total
    assert mst_lb <= opt + 1e-9                       # MST alt sınırdır
    nn = nearest_neighbor(net.xs, net.ys)
    ma = mst_2approx(net.xs, net.ys)
    for r in (nn, ma, two_opt(nn.tour, D=D), two_opt(ma.tour, xs=net.xs, ys=net.ys)):
        assert is_valid_tour(r.tour, n)
        assert r.length >= opt - 1e-9
        assert math.isclose(tour_length_xy(r.tour, net.xs, net.ys), r.length, rel_tol=1e-9)
    assert ma.length <= 2 * opt + 1e-9                # 2-yaklaşım garantisi
    assert two_opt(nn.tour, D=D).length <= nn.length + 1e-9


def test_heuristics_large():
    net = complete_network(600, seed=9, with_edges=False)
    nn = nearest_neighbor(net.xs, net.ys)
    ma = mst_2approx(net.xs, net.ys)
    lb = ma.stats["mst_lower_bound"]
    for r in (nn, ma):
        assert is_valid_tour(r.tour, 600)
        assert lb <= r.length <= 2 * lb + 1e-6 or r is nn
