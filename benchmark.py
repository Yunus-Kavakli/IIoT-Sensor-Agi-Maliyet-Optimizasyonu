"""Performans deneyleri.

Kullanım:
    python benchmark.py            # tam deney seti (birkaç dakika sürer)
    python benchmark.py --hizli    # kısa deneme (küçük boyutlar)
    python benchmark.py --sadece mst_seyrek tsp_kalite   # seçili deneyler

Çıktılar results/ klasörüne yazılır:
    <deney>.csv      ham ölçümler
    <deney>.png      grafikler
    ortam.json       donanım / yazılım bilgisi ve deney parametreleri

Deney koşulları:
  * Tüm rastgele ağlar sabit seed ile üretilir (tekrarlanabilir).
  * Süre: her ölçüm `repeat` kez çalıştırılıp medyan alınır, gc kapalı.
  * Bellek: tracemalloc ile algoritmanın ek tepe belleği (ayrı çalıştırma).
  * Yönergedeki 100 / 1.000 / 5.000 / 10.000 / 50.000 kayıt boyutları
    kullanılır; üstel (Held–Karp, B&B, Brute Force) ve O(n^2) algoritmalar
    hesaplama maliyetine göre küçük boyutlarda denenir (yönerge md. 6).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from iiot.graph import (center_node, complete_network, conveyor_line_network,  # noqa: E402
                        random_sparse_network)
from iiot.measure import environment_info, measure  # noqa: E402
from iiot.mst import kruskal, prim_dense, prim_eager, prim_lazy  # noqa: E402
from iiot.shortest_path import bellman_ford, dijkstra, summarize, tree_distances  # noqa: E402
from iiot.sorting import (heap_sort, insertion_sort, merge_sort, python_sorted,  # noqa: E402
                          quick_sort)
from iiot.tsp import (branch_and_bound, brute_force, held_karp, mst_2approx,  # noqa: E402
                      nearest_neighbor, two_opt)

OUT = "results"
SIZES = [100, 1_000, 5_000, 10_000, 50_000]
QUICK_SIZES = [100, 1_000, 5_000]
EDGE_FACTOR = 3          # seyrek ağ: E = 3N aday kablo hattı
SEED = 2026

COLORS = {
    "Merge Sort": "#2a6fdb", "Quick Sort": "#e07b00", "Heap Sort": "#2e9e5b",
    "Insertion Sort": "#9b59b6", "Python sorted (referans)": "#888888",
    "Kruskal (Merge)": "#2a6fdb", "Kruskal (Quick)": "#e07b00", "Kruskal (Heap)": "#2e9e5b",
    "Prim lazy": "#c0392b", "Prim eager": "#8e44ad", "Prim yoğun O(V²)": "#16a085",
    "Dijkstra": "#2a6fdb", "Bellman–Ford": "#c0392b",
    "Brute Force": "#888888", "Held–Karp (DP)": "#2a6fdb", "Branch & Bound": "#c0392b",
    "En Yakın Komşu": "#e07b00", "MST 2-yaklaşım": "#2e9e5b",
    "EYK + 2-opt": "#c0392b", "MST + 2-opt": "#8e44ad",
}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def line_plot(name: str, rows: list[dict], x: str, y: str, series: str, title: str,
              xlabel: str, ylabel: str, logx: bool = True, logy: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    groups: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r.get(y) is None or (isinstance(r[y], float) and math.isnan(r[y])):
            continue
        groups.setdefault(r[series], []).append((r[x], r[y]))
    for label, pts in groups.items():
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4, lw=1.8,
                label=label, color=COLORS.get(label))
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)


def reps(n: int) -> int:
    return 5 if n <= 1_000 else 3 if n <= 10_000 else 1


# =================================================================== 1. Sıralama
def exp_sorting(sizes: list[int]) -> None:
    log("Deney 1: Kenar sıralama algoritmaları")
    rows = []
    algos = [("Merge Sort", merge_sort), ("Quick Sort", quick_sort), ("Heap Sort", heap_sort),
             ("Insertion Sort", insertion_sort), ("Python sorted (referans)", python_sorted)]
    for kind in ("rastgele", "sirali"):
        for n in sizes:
            rng = random.Random(SEED + n)
            data = [(rng.random() * 141.0, rng.randrange(n), rng.randrange(n)) for _ in range(n)]
            if kind == "sirali":
                data.sort()
            for name, fn in algos:
                if name == "Insertion Sort" and kind == "rastgele" and n > 5_000:
                    continue        # O(n^2): 10.000+ kayıtta dakikalar sürer
                out, ms, kb = measure(fn, data, repeat=reps(n))
                assert out == sorted(data)
                rows.append({"girdi": kind, "n": n, "algoritma": name,
                             "sure_ms": round(ms, 3), "bellek_kb": round(kb, 1)})
                log(f"  {kind:8s} n={n:>6} {name:28s} {ms:10.2f} ms {kb:10.1f} KB")
    write_csv("1_siralama", rows)
    line_plot("1_siralama_sure", [r for r in rows if r["girdi"] == "rastgele"], "n", "sure_ms",
              "algoritma", "Kenar sıralama – rastgele girdi", "Kayıt (kenar) sayısı", "Süre (ms)")
    line_plot("1_siralama_bellek", [r for r in rows if r["girdi"] == "rastgele"], "n", "bellek_kb",
              "algoritma", "Kenar sıralama – ek bellek", "Kayıt (kenar) sayısı", "Tepe bellek (KB)")


# =================================================================== 2. MST seyrek
def exp_mst_sparse(sizes: list[int]) -> None:
    log(f"Deney 2: MST – seyrek ağ (E = {EDGE_FACTOR}N)")
    rows = []
    for n in sizes:
        net = random_sparse_network(n, EDGE_FACTOR * n, seed=SEED + n)
        adj = net.adjacency()
        algos = [
            ("Kruskal (Merge)", lambda: kruskal(net.n, net.edges, merge_sort)),
            ("Kruskal (Quick)", lambda: kruskal(net.n, net.edges, quick_sort)),
            ("Kruskal (Heap)", lambda: kruskal(net.n, net.edges, heap_sort)),
            ("Prim lazy", lambda: prim_lazy(net.n, adj)),
            ("Prim eager", lambda: prim_eager(net.n, adj)),
        ]
        ref = None
        for name, fn in algos:
            res, ms, kb = measure(fn, repeat=reps(n))
            ref = res.total if ref is None else ref
            ok = math.isclose(res.total, ref, rel_tol=1e-9)
            rows.append({"n": n, "e": net.m, "algoritma": name, "sure_ms": round(ms, 3),
                         "bellek_kb": round(kb, 1), "mst_uzunluk_m": round(res.total, 4),
                         "ayni_sonuc": ok})
            log(f"  N={n:>6} E={net.m:>6} {name:18s} {ms:10.2f} ms {kb:9.1f} KB  MST={res.total:.2f} {'✓' if ok else '✗'}")
    write_csv("2_mst_seyrek", rows)
    line_plot("2_mst_seyrek_sure", rows, "n", "sure_ms", "algoritma",
              f"MST – seyrek ağ (E = {EDGE_FACTOR}N)", "Sensör sayısı (N)", "Süre (ms)")
    line_plot("2_mst_seyrek_bellek", rows, "n", "bellek_kb", "algoritma",
              f"MST – ek bellek (E = {EDGE_FACTOR}N)", "Sensör sayısı (N)", "Tepe bellek (KB)")


# =================================================================== 3. MST yoğun
def exp_mst_dense(sizes: list[int]) -> None:
    log("Deney 3: MST – tam (yoğun) ağ, E = N(N-1)/2")
    rows = []
    for n in sizes:
        net = complete_network(n, seed=SEED + n)
        adj = net.adjacency()
        algos = [
            ("Kruskal (Merge)", lambda: kruskal(net.n, net.edges, merge_sort)),
            ("Prim lazy", lambda: prim_lazy(net.n, adj)),
            ("Prim eager", lambda: prim_eager(net.n, adj)),
            ("Prim yoğun O(V²)", lambda: prim_dense(net.xs, net.ys)),
        ]
        ref = None
        for name, fn in algos:
            r = 3 if n <= 500 else 1
            res, ms, kb = measure(fn, repeat=r)
            ref = res.total if ref is None else ref
            rows.append({"n": n, "e": net.m, "algoritma": name, "sure_ms": round(ms, 3),
                         "bellek_kb": round(kb, 1), "ayni_sonuc": math.isclose(res.total, ref, rel_tol=1e-9)})
            log(f"  N={n:>5} E={net.m:>7} {name:18s} {ms:10.2f} ms {kb:10.1f} KB")
        del net, adj
    write_csv("3_mst_yogun", rows)
    line_plot("3_mst_yogun_sure", rows, "n", "sure_ms", "algoritma",
              "MST – tam ağ (her sensör çifti bağlanabilir)", "Sensör sayısı (N)", "Süre (ms)")
    line_plot("3_mst_yogun_bellek", rows, "n", "bellek_kb", "algoritma",
              "MST – tam ağ, ek bellek", "Sensör sayısı (N)", "Tepe bellek (KB)")


# =================================================================== 4. En kısa yol
def exp_shortest_path(sizes: list[int]) -> None:
    log("Deney 4: Gateway en kısa yolları – Dijkstra vs Bellman–Ford")
    rows = []
    for n in sizes:
        net = random_sparse_network(n, EDGE_FACTOR * n, seed=SEED + n)
        adj = net.adjacency()
        g = center_node(net)
        d, ms_d, kb_d = measure(dijkstra, net.n, adj, g, repeat=reps(n))
        b, ms_b, kb_b = measure(bellman_ford, net.n, net.edges, g, repeat=reps(n))
        ok = all(math.isclose(d.dist[v], b.dist[v], abs_tol=1e-7) for v in range(n))
        rows.append({"n": n, "e": net.m, "algoritma": "Dijkstra", "sure_ms": round(ms_d, 3),
                     "bellek_kb": round(kb_d, 1), "ayni_sonuc": ok})
        rows.append({"n": n, "e": net.m, "algoritma": "Bellman–Ford", "sure_ms": round(ms_b, 3),
                     "bellek_kb": round(kb_b, 1), "ayni_sonuc": ok, "tur_sayisi": b.stats["rounds"]})
        log(f"  N={n:>6} Dijkstra {ms_d:9.2f} ms | Bellman–Ford {ms_b:9.2f} ms ({b.stats['rounds']} tur) {'✓' if ok else '✗'}")
    for r in rows:
        r["topoloji"] = f"rastgele (E={EDGE_FACTOR}N)"
    # En kötü durum: konveyör hattı, kenarlar ters sırada -> Bellman–Ford V-1 tur
    line_rows = []
    for n in [s for s in (100, 500, 1_000, 2_000, 5_000) if s <= max(sizes)]:
        net = conveyor_line_network(n, seed=SEED + n)
        adj = net.adjacency()
        r = 3 if n <= 1_000 else 1
        d, ms_d, kb_d = measure(dijkstra, net.n, adj, 0, repeat=r)
        b, ms_b, kb_b = measure(bellman_ford, net.n, net.edges, 0, repeat=r)
        ok = all(math.isclose(d.dist[v], b.dist[v], abs_tol=1e-7) for v in range(n))
        line_rows.append({"n": n, "e": net.m, "algoritma": "Dijkstra", "sure_ms": round(ms_d, 3),
                          "bellek_kb": round(kb_d, 1), "ayni_sonuc": ok, "topoloji": "konveyör hattı"})
        line_rows.append({"n": n, "e": net.m, "algoritma": "Bellman–Ford", "sure_ms": round(ms_b, 3),
                          "bellek_kb": round(kb_b, 1), "ayni_sonuc": ok, "tur_sayisi": b.stats["rounds"],
                          "topoloji": "konveyör hattı"})
        log(f"  HAT N={n:>5} Dijkstra {ms_d:9.2f} ms | Bellman–Ford {ms_b:10.2f} ms ({b.stats['rounds']} tur) {'✓' if ok else '✗'}")
    write_csv("4_en_kisa_yol", rows + line_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for ax, data, title in ((axes[0], rows, f"Rastgele ağ (E = {EDGE_FACTOR}N)"),
                            (axes[1], line_rows, "Konveyör hattı – Bellman–Ford en kötü durum")):
        for alg in ("Dijkstra", "Bellman–Ford"):
            pts = sorted((r["n"], r["sure_ms"]) for r in data if r["algoritma"] == alg)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4, label=alg, color=COLORS[alg])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Sensör sayısı (N)"); ax.set_ylabel("Süre (ms)")
        ax.grid(True, which="both", alpha=0.25); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "4_en_kisa_yol_sure.png"))
    plt.close(fig)


# =================================================================== 5. MST vs SPT
def exp_tradeoff(n: int = 2_000) -> None:
    log(f"Deney 5: Maliyet–gecikme ödünleşimi (MST vs SPT), N={n}")
    rows = []
    for factor in (2, 3, 5, 8, 12):
        vals = {"kablo_oran": [], "ort_gecikme_oran": [], "max_gecikme_oran": []}
        for s in range(5):
            net = random_sparse_network(n, factor * n, seed=SEED + 31 * s + factor)
            g = center_node(net)
            mst = kruskal(net.n, net.edges, merge_sort)
            spt = dijkstra(net.n, net.adjacency(), g)
            spt_cable = sum(w for w, _, _ in spt.tree_edges())
            mst_d, _ = tree_distances(net.n, mst.edges, g)
            sm, ss = summarize(mst_d), summarize(spt.dist)
            vals["kablo_oran"].append(spt_cable / mst.total)
            vals["ort_gecikme_oran"].append(sm["ortalama"] / ss["ortalama"])
            vals["max_gecikme_oran"].append(sm["en_kotu"] / ss["en_kotu"])
        row = {"n": n, "e_carpani": factor, "e": factor * n}
        row.update({k: round(statistics.mean(v), 4) for k, v in vals.items()})
        rows.append(row)
        log(f"  E={factor}N  SPT kablo/MST kablo = {row['kablo_oran']:.3f}   "
            f"MST ort. gecikme/SPT = {row['ort_gecikme_oran']:.3f}   en kötü = {row['max_gecikme_oran']:.3f}")
    write_csv("5_mst_spt_odunlesim", rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    xs = [r["e_carpani"] for r in rows]
    ax.plot(xs, [r["kablo_oran"] for r in rows], marker="o", color="#2a6fdb",
            label="SPT kablo uzunluğu / MST kablo uzunluğu")
    ax.plot(xs, [r["ort_gecikme_oran"] for r in rows], marker="s", color="#c0392b",
            label="MST ort. gateway uzaklığı / SPT")
    ax.plot(xs, [r["max_gecikme_oran"] for r in rows], marker="^", color="#e07b00",
            label="MST en kötü gateway uzaklığı / SPT")
    ax.axhline(1, color="#555", lw=0.8, ls="--")
    ax.set_title(f"Maliyet–gecikme ödünleşimi (N = {n}, 5 ağ ortalaması)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Aday kablo yoğunluğu (E / N)")
    ax.set_ylabel("Oran (1 = eşit)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "5_mst_spt_odunlesim.png"))
    plt.close(fig)


# =================================================================== 6. TSP kesin
def exp_tsp_exact(max_n: int = 16, hk_max: int = 18, instances: int = 5) -> None:
    """Her n için `instances` farklı rastgele örnek; medyan ve en kötü süre raporlanır.
    (Branch & Bound'un süresi örneğe çok bağlı olduğu için tek örnek yanıltıcıdır.)"""
    log(f"Deney 6: TSP kesin algoritmalar (üstel – küçük n, n başına {instances} örnek)")
    rows = []
    for n in range(5, hk_max + 1):
        per_alg: dict[str, dict[str, list[float]]] = {}
        for s in range(instances):
            net = complete_network(n, seed=SEED + 1000 * s + n, with_edges=False)
            D = net.distance_matrix()
            algos = [("Held–Karp (DP)", lambda: held_karp(D))]
            if n <= max_n:
                algos.append(("Branch & Bound", lambda: branch_and_bound(D, time_limit=60)))
            if n <= 10:
                algos.insert(0, ("Brute Force", lambda: brute_force(D)))
            ref = None
            for name, fn in algos:
                res, ms, kb = measure(fn, repeat=3 if n <= 12 else 1, memory=(s == 0))
                ref = res.length if ref is None else ref
                assert math.isclose(res.length, ref, rel_tol=1e-9), (name, n, s)
                d = per_alg.setdefault(name, {"ms": [], "kb": [], "nodes": []})
                d["ms"].append(ms)
                if s == 0:
                    d["kb"].append(kb)
                if "nodes_explored" in res.stats:
                    d["nodes"].append(res.stats["nodes_explored"])
        for name, d in per_alg.items():
            row = {"n": n, "algoritma": name, "ornek_sayisi": instances,
                   "sure_ms": round(statistics.median(d["ms"]), 3),
                   "en_kotu_sure_ms": round(max(d["ms"]), 3),
                   "bellek_kb": round(d["kb"][0], 1) if d["kb"] else None}
            if d["nodes"]:
                row["bb_medyan_dugum"] = int(statistics.median(d["nodes"]))
            rows.append(row)
            log(f"  n={n:>2} {name:16s} medyan {row['sure_ms']:10.2f} ms  en kötü {row['en_kotu_sure_ms']:10.2f} ms"
                f"  {row['bellek_kb'] or 0:10.1f} KB")
    write_csv("6_tsp_kesin", rows)
    line_plot("6_tsp_kesin_sure", rows, "n", "sure_ms", "algoritma",
              f"TSP kesin algoritmalar – medyan süre ({instances} örnek)", "Tur noktası sayısı (n)",
              "Süre (ms, log)", logx=False)
    line_plot("6_tsp_kesin_bellek", rows, "n", "bellek_kb", "algoritma",
              "TSP kesin algoritmalar – ek bellek", "Tur noktası sayısı (n)", "Tepe bellek (KB, log)", logx=False)


# =================================================================== 7. TSP kalite (küçük n, optimale uzaklık)
def heuristic_suite(xs, ys, D=None, with_2opt=True):
    nn = nearest_neighbor(xs, ys)
    ma = mst_2approx(xs, ys)
    out = {"En Yakın Komşu": nn, "MST 2-yaklaşım": ma}
    if with_2opt:
        out["EYK + 2-opt"] = two_opt(nn.tour, D=D, xs=xs, ys=ys, time_limit=60)
        out["MST + 2-opt"] = two_opt(ma.tour, D=D, xs=xs, ys=ys, time_limit=60)
    return out, ma.stats["mst_lower_bound"]


def exp_tsp_quality(ns=(8, 10, 12, 14), instances: int = 30) -> None:
    log("Deney 7: Yaklaşık algoritmaların optimale uzaklığı (Held–Karp referans)")
    rows = []
    for n in ns:
        gaps: dict[str, list[float]] = {}
        for s in range(instances):
            net = complete_network(n, seed=SEED * 7 + 100 * n + s, with_edges=False)
            D = net.distance_matrix()
            opt = held_karp(D).length
            res, _ = heuristic_suite(net.xs, net.ys, D)
            for name, r in res.items():
                gaps.setdefault(name, []).append(100.0 * (r.length / opt - 1))
        for name, g in gaps.items():
            rows.append({"n": n, "algoritma": name, "ornek_sayisi": instances,
                         "ort_sapma_yuzde": round(statistics.mean(g), 3),
                         "max_sapma_yuzde": round(max(g), 3),
                         "optimal_bulma_orani": round(sum(1 for x in g if x < 1e-6) / len(g), 3)})
            log(f"  n={n:>2} {name:16s} ort. %{statistics.mean(g):6.2f}  max %{max(g):6.2f}")
    write_csv("7_tsp_kalite_kucuk", rows)
    # çubuk grafik
    algos = list(dict.fromkeys(r["algoritma"] for r in rows))
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    width = 0.8 / len(algos)
    for i, a in enumerate(algos):
        vals = [next(r["ort_sapma_yuzde"] for r in rows if r["n"] == n and r["algoritma"] == a) for n in ns]
        ax.bar([k + i * width for k in range(len(ns))], vals, width, label=a, color=COLORS.get(a))
    ax.set_xticks([k + 0.4 - width / 2 for k in range(len(ns))])
    ax.set_xticklabels([f"n = {n}" for n in ns])
    ax.set_ylabel("Optimale ortalama uzaklık (%)")
    ax.set_title(f"Yaklaşık turların optimal turdan sapması ({instances} örnek ort.)",
                 fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "7_tsp_kalite_kucuk.png"))
    plt.close(fig)


# =================================================================== 8. TSP büyük n
def exp_tsp_large(sizes=(100, 1_000, 5_000, 10_000), two_opt_max: int = 1_000) -> None:
    log("Deney 8: TSP yaklaşık algoritmalar – büyük n (MST alt sınırına göre)")
    rows = []
    for n in sizes:
        net = complete_network(n, seed=SEED + 9 * n, with_edges=False)
        xs, ys = net.xs, net.ys
        r = 3 if n <= 1_000 else 1
        nn, ms_nn, kb_nn = measure(nearest_neighbor, xs, ys, repeat=r, memory=n <= 5_000)
        ma, ms_ma, kb_ma = measure(mst_2approx, xs, ys, repeat=r, memory=n <= 5_000)
        lb = ma.stats["mst_lower_bound"]
        entries = [("En Yakın Komşu", nn, ms_nn, kb_nn), ("MST 2-yaklaşım", ma, ms_ma, kb_ma)]
        if n <= two_opt_max:
            D = net.distance_matrix()
            o1, ms1, _ = measure(two_opt, nn.tour, D=D, time_limit=120, repeat=1, memory=False)
            o2, ms2, _ = measure(two_opt, ma.tour, D=D, time_limit=120, repeat=1, memory=False)
            entries += [("EYK + 2-opt", o1, ms_nn + ms1, float("nan")),
                        ("MST + 2-opt", o2, ms_ma + ms2, float("nan"))]
            del D
        for name, res, ms, kb in entries:
            rows.append({"n": n, "algoritma": name, "sure_ms": round(ms, 3),
                         "bellek_kb": None if math.isnan(kb) else round(kb, 1),
                         "tur_uzunlugu": round(res.length, 3), "mst_alt_sinir": round(lb, 3),
                         "alt_sinira_gore_ust_sapma_yuzde": round(100 * (res.length / lb - 1), 2)})
            log(f"  n={n:>6} {name:16s} {ms:10.1f} ms  L={res.length:9.1f}  L/MST-1 = %{100 * (res.length / lb - 1):5.1f}")
    write_csv("8_tsp_buyuk", rows)
    line_plot("8_tsp_buyuk_sure", rows, "n", "sure_ms", "algoritma",
              "TSP yaklaşık algoritmalar – süre", "Sensör sayısı (n)", "Süre (ms)")
    line_plot("8_tsp_buyuk_kalite", rows, "n", "alt_sinira_gore_ust_sapma_yuzde", "algoritma",
              "Tur uzunluğu / MST alt sınırı − 1", "Sensör sayısı (n)", "Optimale uzaklık üst sınırı (%)",
              logy=False)


EXPERIMENTS = ["siralama", "mst_seyrek", "mst_yogun", "en_kisa_yol", "odunlesim",
               "tsp_kesin", "tsp_kalite", "tsp_buyuk"]


def main() -> None:
    ap = argparse.ArgumentParser(description="IIoT projesi performans deneyleri")
    ap.add_argument("--hizli", action="store_true", help="küçük boyutlarla hızlı deneme")
    ap.add_argument("--sadece", nargs="*", choices=EXPERIMENTS, help="yalnızca seçili deneyler")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sizes = QUICK_SIZES if args.hizli else SIZES
    chosen = args.sadece or EXPERIMENTS
    t0 = time.perf_counter()
    if "siralama" in chosen:
        exp_sorting(sizes)
    if "mst_seyrek" in chosen:
        exp_mst_sparse(sizes)
    if "mst_yogun" in chosen:
        exp_mst_dense([100, 250, 500] if args.hizli else [100, 250, 500, 750, 1_000])
    if "en_kisa_yol" in chosen:
        exp_shortest_path(sizes)
    if "odunlesim" in chosen:
        exp_tradeoff(500 if args.hizli else 2_000)
    if "tsp_kesin" in chosen:
        exp_tsp_exact(12 if args.hizli else 16, 12 if args.hizli else 18, 3 if args.hizli else 5)
    if "tsp_kalite" in chosen:
        exp_tsp_quality((8, 10) if args.hizli else (8, 10, 12, 14), 10 if args.hizli else 30)
    if "tsp_buyuk" in chosen:
        exp_tsp_large((100, 1_000) if args.hizli else (100, 1_000, 5_000, 10_000),
                      500 if args.hizli else 1_000)
    env = environment_info()
    env.update({"tarih": datetime.now().isoformat(timespec="seconds"), "seed": SEED,
                "seyrek_kenar_carpani": EDGE_FACTOR, "boyutlar": sizes,
                "mod": "hizli" if args.hizli else "tam", "deneyler": chosen,
                "toplam_sure_sn": round(time.perf_counter() - t0, 1)})
    with open(os.path.join(OUT, "ortam.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)
    log(f"Bitti. Toplam {env['toplam_sure_sn']} sn. Sonuçlar: {OUT}/")


if __name__ == "__main__":
    main()
