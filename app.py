"""IIoT Sensör Ağı Tasarım ve Bakım Optimizasyonu – Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.collections import LineCollection

from iiot.graph import center_node, max_edges, random_sparse_network
from iiot.measure import measure
from iiot.mst import kruskal, prim_eager, prim_lazy
from iiot.shortest_path import bellman_ford, dijkstra, hop_counts, summarize, tree_distances
from iiot.sorting import SORTERS, heap_sort, merge_sort, python_sorted, quick_sort
from iiot.tsp import (branch_and_bound, brute_force, held_karp, mst_2approx, nearest_neighbor,
                      tour_length_xy, two_opt)
from iiot.mst import prim_dense

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RED, BLUE, GREEN, ORANGE, PURPLE, GREY = "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#8e44ad", "#c7c7c7"

st.set_page_config(page_title="IIoT Sensör Ağı Optimizasyonu", layout="wide", page_icon="🏭")


# ======================================================================== çizim
def draw_network(net, highlight=None, title="", gateway=None, color=RED, tour=None,
                 show_candidates=True, labels=None, depot=None, visit_nodes=None):
    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    xs, ys = net.xs, net.ys
    n = net.n
    if show_candidates and net.m <= 20_000:
        segs = [((xs[u], ys[u]), (xs[v], ys[v])) for _, u, v in net.edges]
        ax.add_collection(LineCollection(segs, colors=GREY, linewidths=0.6, alpha=0.6, zorder=1))
    if highlight:
        segs = [((xs[u], ys[u]), (xs[v], ys[v])) for _, u, v in highlight]
        ax.add_collection(LineCollection(segs, colors=color, linewidths=2.0 if n <= 500 else 0.8,
                                         alpha=0.9, zorder=2))
    if tour:
        px = [xs[i] for i in tour] + [xs[tour[0]]]
        py = [ys[i] for i in tour] + [ys[tour[0]]]
        ax.plot(px, py, color=color, lw=2.0, zorder=2)
    size = 260 if n <= 60 else 40 if n <= 500 else 6
    ax.scatter(xs, ys, s=size, c="#9ecae1", edgecolors=BLUE, linewidths=0.8 if n <= 500 else 0, zorder=3)
    if visit_nodes is not None:
        ax.scatter([xs[i] for i in visit_nodes], [ys[i] for i in visit_nodes], s=max(size, 90),
                   c="#fdd0a2", edgecolors=ORANGE, linewidths=1.2, zorder=4)
    if n <= 60:
        for i in range(n):
            ax.text(xs[i], ys[i], str(i), fontsize=8, ha="center", va="center",
                    color="#08306b", fontweight="bold", zorder=5)
    if gateway is not None:
        ax.scatter([xs[gateway]], [ys[gateway]], s=420, marker="*", c="gold", edgecolors="black",
                   linewidths=1.0, zorder=6, label="Gateway / bakım istasyonu")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(-2, net.size + 2)
    ax.set_ylim(-2, net.size + 2)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    return fig


def perf_chart(df, x, y, series, title, xlabel, ylabel, logx=True, logy=True):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)
    for name, g in df.groupby(series, sort=False):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], marker="o", ms=4, lw=1.8, label=name)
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
    return fig


def edges_df(edge_list, cost_per_m, limit=None):
    rows = []
    for w, u, v in (edge_list if limit is None else edge_list[:limit]):
        rows.append({"Kaynak sensör": u, "Hedef sensör": v, "Mesafe (m)": round(w, 2),
                     "Maliyet (₺)": round(w * cost_per_m, 2)})
    return pd.DataFrame(rows)


# ======================================================================== kenar çubuğu
st.title("🏭 IIoT Sensör Ağı Tasarım ve Bakım Optimizasyonu")
st.caption("BMT317 Algoritmalar Dönem Projesi · Kablolama maliyeti (MST) · Veri gecikmesi (en kısa yol) · "
           "Bakım turu (TSP)")

with st.sidebar:
    st.header("⚙️ Fabrika ağı")
    n_val = int(st.number_input("Sensör sayısı (N)", min_value=2, max_value=50_000, value=40, step=10))
    max_e = max_edges(n_val)
    e_default = min(max_e, max(n_val - 1, 3 * n_val))
    e_val = int(st.number_input(f"Aday kablo hattı sayısı (E)  ·  en fazla {max_e:,}",
                                min_value=n_val - 1, max_value=max_e, value=e_default, step=10))
    seed = int(st.number_input("Rastgelelik tohumu (seed)", min_value=0, value=2026, step=1,
                               help="Aynı seed her zaman aynı ağı üretir (tekrarlanabilir deney)."))
    cost_per_m = st.number_input("Metre başı kablo maliyeti (₺)", min_value=0.0, value=45.0, step=5.0)
    build = st.button("Ağı oluştur ve hesapla", type="primary", width="stretch")
    st.caption("Ağ 100 m × 100 m'lik sahada rastgele üretilir; önce tüm sensörleri bağlayan bir yayılım "
               "ağacı, sonra rastgele ek kablo hatları eklenir (ağ her zaman bağlıdır).")


def compute_all(n, m, seed):
    net = random_sparse_network(n, m, seed=seed)
    adj = net.adjacency()
    gw = center_node(net)
    mst_runs = {}
    for name, sorter in SORTERS.items():
        res, ms = _timed(kruskal, net.n, net.edges, sorter, name)
        mst_runs[f"Kruskal + {name}"] = (res, ms)
    mst_runs["Prim (lazy, min-heap)"] = _timed(prim_lazy, net.n, adj, gw)
    mst_runs["Prim (eager, indexed PQ)"] = _timed(prim_eager, net.n, adj, gw)
    sp_runs = {"Dijkstra": _timed(dijkstra, net.n, adj, gw),
               "Bellman–Ford (DP)": _timed(bellman_ford, net.n, net.edges, gw)}
    return {"net": net, "gw": gw, "mst": mst_runs, "sp": sp_runs, "params": (n, m, seed)}


def _timed(fn, *args):
    t0 = time.perf_counter()
    res = fn(*args)
    return res, (time.perf_counter() - t0) * 1000.0


if build or "state" not in st.session_state:
    with st.spinner("Ağ oluşturuluyor ve algoritmalar çalıştırılıyor..."):
        st.session_state["state"] = compute_all(n_val, e_val, seed)
        st.session_state.pop("tsp", None)

S = st.session_state["state"]
net, gw = S["net"], S["gw"]
if S["params"] != (n_val, e_val, seed):
    st.sidebar.warning("Parametreler değişti – güncellemek için butona basın.")

tabs = st.tabs(["🔌 Kablolama (MST)", "📡 Gecikme (en kısa yol)", "🛠️ Bakım turu (TSP)",
                "📊 Performans analizi", "🧮 Karmaşıklık"])

# ======================================================================== 1. MST
with tabs[0]:
    st.subheader("Modül 1 · Kablolama maliyetinin en aza indirilmesi – Minimum Yayılım Ağacı")
    st.markdown("Tüm sensörleri döngüsüz bağlayan ve **toplam kablo uzunluğu en küçük** olan ağaç aranır. "
                "Kruskal ve Prim **açgözlü** algoritmalardır; *kesme özelliği* sayesinde optimal sonucu "
                "garanti ederler. Kruskal'ın kenar sıralama adımı **Böl ve Yönet** yaklaşımındaki kendi "
                "yazdığımız Merge Sort / Quick Sort ile (ya da Heap Sort ile) yapılır.")
    runs = S["mst"]
    ref_total = next(iter(runs.values()))[0].total
    rows = []
    for name, (res, ms) in runs.items():
        rows.append({"Algoritma": name, "Süre (ms)": round(ms, 3),
                     "Toplam kablo (m)": round(res.total, 2),
                     "Maliyet (₺)": round(res.total * cost_per_m, 2),
                     "Seçilen hat": len(res.edges),
                     "Optimal ile aynı": "✅" if math.isclose(res.total, ref_total, rel_tol=1e-9) else "❌"})
    c1, c2 = st.columns([3, 2])
    with c2:
        choice = st.radio("Haritada gösterilecek çözüm", ["Ham ağ"] + list(runs.keys()), index=1)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        all_cost = sum(w for w, _, _ in net.edges) * cost_per_m
        st.metric("MST kablolama maliyeti", f"{ref_total * cost_per_m:,.0f} ₺",
                  delta=f"-{100 * (1 - ref_total * cost_per_m / all_cost):.1f}% (tüm aday hatlara göre)"
                  if all_cost else None, delta_color="inverse")
        st.caption(f"N = {net.n:,} sensör · E = {net.m:,} aday hat · gateway = sensör {gw}. "
                   "Süreler tek çalıştırmadır; güvenilir karşılaştırma için 'Performans analizi' sekmesine bakın.")
    with c1:
        if choice == "Ham ağ":
            st.pyplot(draw_network(net, title="Aday kablo hatları", gateway=gw))
        else:
            res = runs[choice][0]
            st.pyplot(draw_network(net, res.edges, title=choice, gateway=gw))

    with st.expander("🎓 Kruskal adım adım: sıralanmış kenar listesi ve algoritmanın kararları"):
        res, _ = runs["Kruskal + Merge Sort"]
        ordered = merge_sort(net.edges)
        examined = res.stats["examined"]
        chosen = set(res.edges)
        limit = min(len(ordered), 500)
        decisions = []
        for i in range(limit):
            e = ordered[i]
            if i >= examined:
                decisions.append("⏸️ İncelenmedi (MST tamamlandı)")
            elif e in chosen:
                decisions.append("✅ Seçildi")
            else:
                decisions.append("❌ Reddedildi (döngü oluşturur)")
        df = edges_df(ordered, cost_per_m, limit)
        df.insert(0, "Sıra", range(1, limit + 1))
        df["Karar"] = decisions
        st.markdown(f"Toplam **{len(ordered):,}** kenarın ilk **{examined:,}** tanesi incelendi: "
                    f"**{len(res.edges):,}** seçildi, **{res.stats['rejected_cycle']:,}** döngü oluşturduğu "
                    f"için reddedildi, **{res.stats['not_examined']:,}** kenara hiç bakılmadı "
                    "(N−1 kenar seçilince algoritma durur).")
        st.dataframe(df, hide_index=True, width="stretch", height=320)
        if len(ordered) > limit:
            st.caption(f"İlk {limit} satır gösteriliyor.")

    with st.expander("📋 Seçilen kablo hatları (CSV indirilebilir)"):
        res = runs["Kruskal + Merge Sort"][0]
        df = edges_df(res.edges, cost_per_m)
        st.dataframe(df, hide_index=True, width="stretch", height=280)
        st.download_button("📥 CSV indir", df.to_csv(index=False).encode("utf-8"),
                           file_name="mst_kablo_plani.csv", mime="text/csv")

# ======================================================================== 2. En kısa yol
with tabs[1]:
    st.subheader("Modül 2 · Gateway'e veri gecikmesi – En kısa yol ağacı")
    st.markdown("Sensör verisi kablolar üzerinden **gateway**'e ulaşır; gecikme yol uzunluğuyla artar. "
                "MST toplam kabloyu en aza indirir ama bazı sensörlerin gateway'e yolu çok uzayabilir. "
                "**Dijkstra (açgözlü)** ve **Bellman–Ford (dinamik programlama)** aynı problemi çözerek "
                "her sensörün gateway'e en kısa yolunu (En Kısa Yol Ağacı, SPT) bulur.")
    d_res, d_ms = S["sp"]["Dijkstra"]
    b_res, b_ms = S["sp"]["Bellman–Ford (DP)"]
    same = all(math.isclose(d_res.dist[v], b_res.dist[v], abs_tol=1e-7) for v in range(net.n))
    mst_res = S["mst"]["Kruskal + Merge Sort"][0]
    mst_dist, mst_hops = tree_distances(net.n, mst_res.edges, gw)
    spt_edges = d_res.tree_edges()
    spt_cable = sum(w for w, _, _ in spt_edges)
    spt_hops = hop_counts(d_res.parent, gw)
    sm, ss = summarize(mst_dist), summarize(d_res.dist)

    a, b = st.columns(2)
    a.dataframe(pd.DataFrame([
        {"Algoritma": "Dijkstra", "Yaklaşım": "Açgözlü", "Süre (ms)": round(d_ms, 3),
         "Gevşetme": d_res.stats["relaxations"], "Tur": None},
        {"Algoritma": "Bellman–Ford", "Yaklaşım": "Dinamik programlama", "Süre (ms)": round(b_ms, 3),
         "Gevşetme": b_res.stats["relaxations"], "Tur": b_res.stats["rounds"]},
    ]), hide_index=True, width="stretch")
    a.success("İki algoritma aynı uzaklıkları buldu ✅" if same else "Sonuçlar farklı ❌")
    b.dataframe(pd.DataFrame([
        {"Ağaç": "MST (en ucuz)", "Kablo (m)": round(mst_res.total, 1),
         "Maliyet (₺)": round(mst_res.total * cost_per_m, 0),
         "Ort. gateway uzaklığı (m)": round(sm["ortalama"], 1), "En kötü (m)": round(sm["en_kotu"], 1),
         "En fazla atlama": max(mst_hops)},
        {"Ağaç": "SPT (en hızlı)", "Kablo (m)": round(spt_cable, 1),
         "Maliyet (₺)": round(spt_cable * cost_per_m, 0),
         "Ort. gateway uzaklığı (m)": round(ss["ortalama"], 1), "En kötü (m)": round(ss["en_kotu"], 1),
         "En fazla atlama": max(spt_hops)},
    ]), hide_index=True, width="stretch")
    if mst_res.total > 0 and ss["ortalama"] > 0:
        b.info(f"SPT, MST'ye göre **%{100 * (spt_cable / mst_res.total - 1):.1f} daha fazla kablo** "
               f"gerektirir; buna karşılık ortalama gateway uzaklığı **{sm['ortalama'] / ss['ortalama']:.2f} kat** "
               "daha kısadır. Maliyet–gecikme ödünleşimi budur.")
    m1, m2 = st.columns(2)
    m1.pyplot(draw_network(net, mst_res.edges, title="MST – en düşük kablo maliyeti", gateway=gw,
                           show_candidates=False))
    m2.pyplot(draw_network(net, spt_edges, title="SPT – en düşük gecikme", gateway=gw, color=GREEN,
                           show_candidates=False))

# ======================================================================== 3. TSP
with tabs[2]:
    st.subheader("Modül 3 · Bakım teknisyeni turu – Gezgin Satıcı Problemi")
    st.markdown("Teknisyen gateway'deki bakım istasyonundan çıkar, **bakım gerektiren sensörlerin** her "
                "birini bir kez ziyaret edip geri döner. Problem NP-zordur: **kesin** algoritmalar "
                "(Brute Force, Held–Karp DP, Branch & Bound) yalnızca küçük örneklerde çalışır; büyük "
                "örneklerde **yaklaşık** algoritmalar (En Yakın Komşu, MST tabanlı 2-yaklaşım, 2-opt) "
                "kullanılır ve optimale uzaklıkları ölçülür.")
    max_k = max(1, net.n - 1)
    t1, t2, t3 = st.columns(3)
    k = int(t1.number_input("Bakım gerektiren sensör sayısı", min_value=1, max_value=max_k,
                            value=min(12, max_k), step=1))
    tsp_seed = int(t2.number_input("Bakım listesi seed", min_value=0, value=7, step=1))
    bb_limit = float(t3.number_input("B&B süre sınırı (sn)", min_value=1.0, value=20.0, step=1.0))
    n_tour = k + 1
    exact_ok = n_tour <= 16
    st.caption(f"Tur {n_tour} noktadan oluşur (istasyon + {k} sensör). Brute Force ≤ 10, Held–Karp ve "
               "Branch & Bound ≤ 16 noktada çalıştırılır; 2-opt ≤ 2.000 noktada uygulanır.")
    if st.button("Bakım turunu hesapla", type="primary"):
        rng = random.Random(tsp_seed)
        others = [i for i in range(net.n) if i != gw]
        visit = rng.sample(others, k)
        ids = [gw] + visit                    # yerel 0 = istasyon
        xs = [net.xs[i] for i in ids]
        ys = [net.ys[i] for i in ids]
        results = {}
        D = None
        if n_tour <= 2_000:
            from iiot.graph import SensorNetwork
            D = SensorNetwork(xs, ys).distance_matrix()
        with st.spinner("Algoritmalar çalışıyor..."):
            if n_tour <= 10:
                results["Brute Force"] = _timed(brute_force, D)
            if exact_ok:
                results["Held–Karp (DP)"] = _timed(held_karp, D)
                results["Branch & Bound"] = _timed(branch_and_bound, D, None, bb_limit)
            nn = _timed(nearest_neighbor, xs, ys)
            ma = _timed(mst_2approx, xs, ys)
            results["En Yakın Komşu (Greedy)"] = nn
            results["MST tabanlı 2-yaklaşım"] = ma
            if D is not None:
                r1, t1_ = _timed(two_opt, nn[0].tour, D)
                r2, t2_ = _timed(two_opt, ma[0].tour, D)
                results["En Yakın Komşu + 2-opt"] = (r1, nn[1] + t1_)
                results["MST 2-yaklaşım + 2-opt"] = (r2, ma[1] + t2_)
        lb = ma[0].stats["mst_lower_bound"]
        st.session_state["tsp"] = {"ids": ids, "results": results, "lb": lb, "visit": visit}

    T = st.session_state.get("tsp")
    if T:
        results, ids, lb = T["results"], T["ids"], T["lb"]
        opt = None
        if "Held–Karp (DP)" in results:
            opt = results["Held–Karp (DP)"][0].length
        rows = []
        for name, (res, ms) in results.items():
            row = {"Algoritma": name, "Süre (ms)": round(ms, 2), "Tur uzunluğu (m)": round(res.length, 2)}
            if opt:
                row["Optimale uzaklık (%)"] = round(100 * (res.length / opt - 1), 2)
            row["MST alt sınırına göre (%)"] = round(100 * (res.length / lb - 1), 2) if lb > 0 else 0.0
            extra = res.stats
            if "nodes_explored" in extra:
                row["Not"] = f"{extra['nodes_explored']:,} düğüm, {extra['pruned']:,} budama" + \
                             (" · süre doldu" if extra.get("timed_out") else "")
            elif "transitions" in extra:
                row["Not"] = f"{extra['states']:,} durum"
            elif "tours_checked" in extra:
                row["Not"] = f"{extra['tours_checked']:,} tur denendi"
            elif "passes" in extra:
                row["Not"] = f"{extra['moves']:,} iyileştirme, {extra['passes']} geçiş"
            rows.append(row)
        c1, c2 = st.columns([2, 3])
        with c2:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if opt:
                st.success(f"Optimal tur (Held–Karp): **{opt:.2f} m**. MST alt sınırı: {lb:.2f} m.")
            else:
                st.info(f"Optimal tur bu boyutta hesaplanamaz (NP-zor). MST alt sınırı = **{lb:.2f} m**; "
                        "son sütun optimale uzaklığın bir **üst sınırıdır**.")
        with c1:
            pick = st.selectbox("Haritada gösterilecek tur", list(results.keys()),
                                index=list(results.keys()).index("Held–Karp (DP)")
                                if "Held–Karp (DP)" in results else 0)
            local = results[pick][0].tour
            tour = [ids[i] for i in local]
            st.pyplot(draw_network(net, title=f"{pick}: {results[pick][0].length:.1f} m", gateway=gw,
                                   tour=tour, color=PURPLE, show_candidates=False, visit_nodes=T["visit"]))
    else:
        st.info("Parametreleri seçip **Bakım turunu hesapla** butonuna basın.")

# ======================================================================== 4. Performans
with tabs[3]:
    st.subheader("Performans analizi")
    sub = st.radio("Kaynak", ["Kayıtlı deney sonuçları (benchmark.py)", "Canlı hızlı deney"], horizontal=True)
    if sub.startswith("Kayıtlı"):
        if not os.path.isdir(RESULTS_DIR) or not os.listdir(RESULTS_DIR):
            st.warning("Henüz sonuç yok. Terminalde `python benchmark.py` çalıştırın.")
        else:
            env_path = os.path.join(RESULTS_DIR, "ortam.json")
            if os.path.exists(env_path):
                with open(env_path, encoding="utf-8") as f:
                    env = json.load(f)
                st.caption("Deney ortamı: " + " · ".join(f"**{k}**: {v}" for k, v in env.items()))
            groups = [
                ("1. Kenar sıralama (Merge / Quick / Heap / Insertion)", "1_siralama",
                 ["1_siralama_sure.png", "1_siralama_bellek.png"]),
                ("2. MST – seyrek ağ", "2_mst_seyrek", ["2_mst_seyrek_sure.png", "2_mst_seyrek_bellek.png"]),
                ("3. MST – tam (yoğun) ağ", "3_mst_yogun", ["3_mst_yogun_sure.png", "3_mst_yogun_bellek.png"]),
                ("4. En kısa yol – Dijkstra vs Bellman–Ford", "4_en_kisa_yol", ["4_en_kisa_yol_sure.png"]),
                ("5. Maliyet–gecikme ödünleşimi (MST vs SPT)", "5_mst_spt_odunlesim", ["5_mst_spt_odunlesim.png"]),
                ("6. TSP kesin algoritmalar", "6_tsp_kesin", ["6_tsp_kesin_sure.png", "6_tsp_kesin_bellek.png"]),
                ("7. TSP – optimale uzaklık (küçük n)", "7_tsp_kalite_kucuk", ["7_tsp_kalite_kucuk.png"]),
                ("8. TSP – büyük n", "8_tsp_buyuk", ["8_tsp_buyuk_sure.png", "8_tsp_buyuk_kalite.png"]),
            ]
            for title, csv_name, imgs in groups:
                csv_path = os.path.join(RESULTS_DIR, f"{csv_name}.csv")
                if not os.path.exists(csv_path):
                    continue
                with st.expander(title, expanded=csv_name.startswith("2_")):
                    cols = st.columns(len(imgs))
                    for col, img in zip(cols, imgs):
                        p = os.path.join(RESULTS_DIR, img)
                        if os.path.exists(p):
                            col.image(p)
                    st.dataframe(pd.read_csv(csv_path), hide_index=True, width="stretch")
    else:
        st.markdown("Küçük boyutlarla hızlıca deney yapın (her ölçüm birkaç tekrarın **medyanı**, bellek "
                    "`tracemalloc` ile). Tam deney seti için `python benchmark.py`.")
        g1, g2, g3 = st.columns(3)
        group = g1.selectbox("Deney", ["Kenar sıralama", "MST (seyrek, E = 3N)",
                                       "En kısa yol (E = 3N)", "TSP yaklaşık"])
        sizes = g2.multiselect("Boyutlar", [100, 1_000, 5_000, 10_000, 50_000], default=[100, 1_000, 5_000])
        rep = int(g3.number_input("Tekrar", min_value=1, max_value=10, value=3))
        if st.button("Deneyi çalıştır") and sizes:
            out = []
            bar = st.progress(0.0)
            sizes = sorted(sizes)
            for idx, n in enumerate(sizes):
                bar.progress((idx + 0.5) / len(sizes), text=f"n = {n:,}")
                if group == "Kenar sıralama":
                    rng = random.Random(n)
                    data = [(rng.random() * 141, rng.randrange(n), rng.randrange(n)) for _ in range(n)]
                    algos = [("Merge Sort", merge_sort, (data,)), ("Quick Sort", quick_sort, (data,)),
                             ("Heap Sort", heap_sort, (data,)), ("Python sorted (referans)", python_sorted, (data,))]
                elif group.startswith("MST"):
                    g = random_sparse_network(n, 3 * n, seed=n)
                    adj = g.adjacency()
                    algos = [("Kruskal + Merge", kruskal, (g.n, g.edges, merge_sort)),
                             ("Kruskal + Quick", kruskal, (g.n, g.edges, quick_sort)),
                             ("Prim lazy", prim_lazy, (g.n, adj)), ("Prim eager", prim_eager, (g.n, adj))]
                elif group.startswith("En kısa"):
                    g = random_sparse_network(n, 3 * n, seed=n)
                    gw_ = center_node(g)
                    algos = [("Dijkstra", dijkstra, (g.n, g.adjacency(), gw_)),
                             ("Bellman–Ford", bellman_ford, (g.n, g.edges, gw_))]
                else:
                    if n > 10_000:
                        st.warning(f"TSP O(n²) yaklaşık algoritmaları n = {n:,} için atlandı (çok uzun sürer).")
                        continue
                    pts = random_sparse_network(n, n - 1, seed=n)
                    algos = [("En Yakın Komşu", nearest_neighbor, (pts.xs, pts.ys)),
                             ("MST 2-yaklaşım", mst_2approx, (pts.xs, pts.ys))]
                for name, fn, args in algos:
                    _, ms, kb = measure(fn, *args, repeat=rep if n <= 10_000 else 1)
                    out.append({"n": n, "Algoritma": name, "Süre (ms)": round(ms, 3), "Bellek (KB)": round(kb, 1)})
            bar.progress(1.0, text="Tamamlandı")
            if out:
                df = pd.DataFrame(out)
                p1, p2 = st.columns(2)
                p1.pyplot(perf_chart(df, "n", "Süre (ms)", "Algoritma", f"{group} – süre", "Kayıt sayısı (n)", "Süre (ms)"))
                p2.pyplot(perf_chart(df, "n", "Bellek (KB)", "Algoritma", f"{group} – ek bellek",
                                     "Kayıt sayısı (n)", "Tepe bellek (KB)"))
                st.dataframe(df, hide_index=True, width="stretch")

# ======================================================================== 5. Karmaşıklık
with tabs[4]:
    st.subheader("Teorik karmaşıklık (Big-O)")
    st.markdown("V = sensör sayısı, E = aday kablo hattı sayısı, n = kayıt / tur noktası sayısı.")
    st.dataframe(pd.DataFrame([
        ["Merge Sort", "Sıralama", "Böl ve Yönet", "Θ(n log n)", "Θ(n log n)", "O(n)"],
        ["Quick Sort (rastgele, 3-yollu)", "Sıralama", "Böl ve Yönet", "Θ(n log n)", "O(n²)*", "O(log n)"],
        ["Heap Sort", "Sıralama", "Öncelik kuyruğu", "Θ(n log n)", "Θ(n log n)", "O(1)"],
        ["Kruskal + DSU", "MST", "Açgözlü", "O(E log E)", "O(E log E)", "O(V + E)"],
        ["Prim – lazy (ikili heap)", "MST", "Açgözlü", "O(E log E)", "O(E log E)", "O(E)"],
        ["Prim – eager (indeksli PQ)", "MST", "Açgözlü", "O(E log V)", "O(E log V)", "O(V)"],
        ["Prim – yoğun (dizi)", "MST", "Açgözlü", "Θ(V²)", "Θ(V²)", "O(V)"],
        ["Dijkstra (indeksli PQ)", "En kısa yol", "Açgözlü", "O((V+E) log V)", "O((V+E) log V)", "O(V)"],
        ["Bellman–Ford (erken durma)", "En kısa yol", "Dinamik programlama", "O(k·E), k = tur", "O(V·E)", "O(V)"],
        ["Brute Force", "TSP (kesin)", "Kaba kuvvet", "Θ(n!)", "Θ(n!)", "O(n)"],
        ["Held–Karp", "TSP (kesin)", "Dinamik programlama", "Θ(n²·2ⁿ)", "Θ(n²·2ⁿ)", "Θ(n·2ⁿ)"],
        ["Branch & Bound (MST alt sınırı)", "TSP (kesin)", "Dal ve sınır", "budamaya bağlı", "O(n!·n²)", "O(n²)"],
        ["En Yakın Komşu", "TSP (yaklaşık)", "Açgözlü", "Θ(n²)", "Θ(n²)", "O(n)"],
        ["MST tabanlı 2-yaklaşım", "TSP (yaklaşık, ≤ 2·OPT)", "Açgözlü + DFS", "Θ(n²)", "Θ(n²)", "O(n)"],
        ["2-opt", "TSP (iyileştirme)", "Yerel arama", "O(n²) / geçiş", "üstel geçiş sayısı", "O(n²) matris"],
    ], columns=["Algoritma", "Problem", "Tasarım yaklaşımı", "Zaman (tipik)", "Zaman (en kötü)", "Ek bellek"]),
        hide_index=True, width="stretch")
    st.caption("* Rastgele karıştırma sonrası en kötü durumun olasılığı ihmal edilebilir.")
    st.markdown(r"""
**Neden O(E log E) = O(E log V)?** Basit grafta $E \le V^2$ olduğundan $\log E \le 2\log V$'dir.
Bu yüzden Kruskal ve lazy Prim ile eager Prim aynı asimptotik sınıftadır; aralarındaki fark **sabit
çarpanlarda ve bellekte** ortaya çıkar (lazy Prim'in heap'i E kenara kadar büyür, eager Prim'inki V'de kalır).
Big-O bir *adım sayısı* vermez; gerçek süreler deneylerle ölçülmelidir.

**Yoğun ağda neden O(V²) Prim?** Tam ağda $E = V(V-1)/2$ olduğundan heap tabanlı yöntemler
$O(V^2 \log V)$ olur ve kenar listesi $O(V^2)$ bellek ister. Dizi tabanlı Prim ise $\Theta(V^2)$ zaman ve
$O(V)$ bellekle çalışır.

**Held–Karp tekrarlama bağıntısı:**
$C(S, j) = \min_{i \in S \setminus \{j\}} \; C(S \setminus \{j\}, i) + d(i, j)$, $\; C(\{j\}, j) = d(0, j)$.
$2^{n-1}$ alt küme × $(n-1)$ bitiş düğümü durum, her biri $O(n)$ geçiş → $\Theta(n^2 2^n)$.

**MST, TSP için alt sınırdır:** Optimal turdan bir kenar silinirse bir yayılım ağacı kalır, dolayısıyla
$\text{MST} \le \text{OPT}$. Ayrıca MST'nin DFS ile gezilmesi ve tekrar edenlerin atlanmasıyla elde edilen tur
$\le 2\cdot\text{MST} \le 2\cdot\text{OPT}$ olur (üçgen eşitsizliği).
""")
