import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import math
import random


# --- VERİ YAPILARI ---
class Edge:
    def __init__(self, u, v, w):
        self.u = u
        self.v = v
        self.w = w

    def __repr__(self):
        return f"{self.u}-{self.v} ({self.w:.2f})"


class MSTResult:
    def __init__(self, edges, total_weight, time_ms):
        self.edges = edges
        self.total_weight = total_weight
        self.time_ms = time_ms


# --- ALGORİTMALAR ---

class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
        return True


def run_kruskal(n, edges):
    start_time = time.perf_counter()

    sorted_edges = sorted(edges, key=lambda x: x.w)

    dsu = DSU(n)
    mst_edges = []
    total_weight = 0.0

    for e in sorted_edges:
        if dsu.union(e.u, e.v):
            mst_edges.append(e)
            total_weight += e.w
            if len(mst_edges) == n - 1:
                break

    end_time = time.perf_counter()
    duration_ms = (end_time - start_time) * 1000
    return MSTResult(mst_edges, total_weight, duration_ms)


def run_prim(n, adj):
    start_time = time.perf_counter()
    import heapq

    visited = [False] * n
    min_heap = [(0.0, 0, -1)]
    mst_edges = []
    total_weight = 0.0
    nodes_included = 0

    while min_heap and nodes_included < n:
        w, u, parent = heapq.heappop(min_heap)

        if visited[u]:
            continue

        visited[u] = True
        nodes_included += 1
        total_weight += w

        if parent != -1:
            mst_edges.append(Edge(parent, u, w))

        for v, weight in adj[u]:
            if not visited[v]:
                heapq.heappush(min_heap, (weight, v, u))

    end_time = time.perf_counter()
    duration_ms = (end_time - start_time) * 1000
    return MSTResult(mst_edges, total_weight, duration_ms)


# --- GRAF ÜRETİCİ ---
def generate_connected_graph(n, e, plane_size=100.0):
    xs = np.random.rand(n) * plane_size
    ys = np.random.rand(n) * plane_size

    edges = []
    used_pairs = set()
    adj = {i: [] for i in range(n)}

    def add_edge(u, v):
        a, b = min(u, v), max(u, v)
        if (a, b) in used_pairs:
            return

        dist = math.sqrt((xs[u] - xs[v]) ** 2 + (ys[u] - ys[v]) ** 2)
        new_edge = Edge(u, v, dist)
        edges.append(new_edge)
        used_pairs.add((a, b))
        adj[u].append((v, dist))
        adj[v].append((u, dist))

    for i in range(1, n):
        parent = random.randint(0, i - 1)
        add_edge(parent, i)

    while len(edges) < e:
        u = random.randint(0, n - 1)
        v = random.randint(0, n - 1)
        if u != v:
            add_edge(u, v)

    return {"n": n, "edges": edges, "xs": xs, "ys": ys, "adj": adj}


# --- GÖRSELLEŞTİRME ---
def draw_graph(graph_data, highlight_edges=None, title=""):
    fig, ax = plt.subplots(figsize=(8, 8))

    for edge in graph_data["edges"]:
        x_vals = [graph_data["xs"][edge.u], graph_data["xs"][edge.v]]
        y_vals = [graph_data["ys"][edge.u], graph_data["ys"][edge.v]]
        ax.plot(x_vals, y_vals, c='lightgray', alpha=0.5, linewidth=1, zorder=1)

    if highlight_edges:
        for edge in highlight_edges:
            x_vals = [graph_data["xs"][edge.u], graph_data["xs"][edge.v]]
            y_vals = [graph_data["ys"][edge.u], graph_data["ys"][edge.v]]
            ax.plot(x_vals, y_vals, c='red', linewidth=2.5, alpha=0.8, zorder=2)

    ax.scatter(graph_data["xs"], graph_data["ys"],
               c='skyblue', s=350, edgecolors='#1f77b4', linewidth=1.5, zorder=3)

    for i in range(graph_data["n"]):
        ax.text(graph_data["xs"][i], graph_data["ys"][i], str(i),
                fontsize=9,
                ha='center',
                va='center',
                fontweight='bold',
                color='darkblue',
                zorder=4)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.axis('off')
    plt.tight_layout()
    return fig


def show_complexity_analysis(n, e):
    st.markdown("### 🧮 Teorik Karmaşıklık Analizi (Big O)")
    st.info(
        "Bu bölüm, algoritmaların işlemci hızından bağımsız olarak kaç 'işlem adımı' atacağını matematiksel olarak hesaplar.")

    c1, c2 = st.columns(2)

    # --- KRUSKAL ANALİZİ ---
    with c1:
        st.subheader("Kruskal Algoritması")
        st.latex(r"O(E \cdot \log E)")
        st.caption("Kenar sıralama maliyeti baskındır.")

        if e > 0:
            log_e = math.log2(e)
            steps = e * log_e
            st.write(f"**Formül:** $E \\times \log_2(E)$")
            st.write(f"**Değerler:** ${e} \\times \log_2({e})$")
            st.write(f"**Ara İşlem:** ${e} \\times {log_e:.2f}$")
            st.metric(label="Tahmini İşlem Adımı", value=f"{int(steps):,}")
        else:
            st.write("Hesaplanamıyor (E=0)")

    # --- PRIM ANALİZİ ---
    with c2:
        st.subheader("Prim Algoritması")
        st.latex(r"O(E \cdot \log N)")
        st.caption("Binary Heap (Min-Heap) kullanıldığı varsayılmıştır.")

        if n > 0:
            log_n = math.log2(n)
            steps = e * log_n
            st.write(f"**Formül:** $E \\times \log_2(N)$")
            st.write(f"**Değerler:** ${e} \\times \log_2({n})$")
            st.write(f"**Ara İşlem:** ${e} \\times {log_n:.2f}$")
            st.metric(label="Tahmini İşlem Adımı", value=f"{int(steps):,}")
        else:
            st.write("Hesaplanamıyor (N=0)")

    st.markdown("---")
    if e > 0 and n > 0:
        kruskal_steps = e * math.log2(e)
        prim_steps = e * math.log2(n)

        if kruskal_steps < prim_steps:
            st.success(
                f"💡 **Teorik Sonuç:** Bu veri setinde (E={e}, N={n}), **Kruskal** teorik olarak daha az işlem yapar.")
        else:
            st.success(
                f"💡 **Teorik Sonuç:** Bu veri setinde (E={e}, N={n}), **Prim** teorik olarak daha avantajlı duruyor.")


# --- YENİLENEN VERİ TABLOSU FONKSİYONU ---
def get_edges_dataframe(edge_list, cost_per_m=1.0):
    # Edge listesini Pandas DataFrame'e çevirir ve maliyet hesaplar
    data = []
    for e in edge_list:
        dist = round(e.w, 2)
        total_cost = round(dist * cost_per_m, 2)
        data.append({
            "Kaynak Sensör": int(e.u),
            "Hedef Sensör": int(e.v),
            "Mesafe (m)": dist,
            "Maliyet ($)": total_cost  # YENİ SÜTUN
        })
    return pd.DataFrame(data)


# --- STREAMLIT ARAYÜZÜ ---
st.set_page_config(page_title="IIoT Sensör Ağı Optimizasyonu", layout="wide")

st.title("🏭 IIoT Sensör Ağı Maliyet Optimizasyonu")
st.markdown(
    "Bu uygulama, fabrikalardaki sensör ağlarının kablolama maliyetini **Kruskal** ve **Prim** algoritmalarıyla minimize eder.")

st.sidebar.header("⚙️ Simülasyon Ayarları")
tab1, tab2 = st.tabs(["Tekil Analiz (Görsel)", "Toplu Analiz (Performans)"])

# --- TAB 1: TEKİL ANALİZ ---
with tab1:
    col_input, col_viz = st.columns([1, 3])

    with col_input:
        st.subheader("Parametreler")

        # Sensör ve Bağlantı Ayarları
        n_val = st.number_input("Sensör Sayısı (N)", min_value=2, value=30)
        min_edges = n_val - 1
        default_edges = max(100, min_edges)
        e_val = st.number_input("Bağlantı Sayısı (E)", min_value=min_edges, value=default_edges)
        cost_per_m = st.number_input("Metre Başı Maliyet ($)", value=15.0)

        if st.button("Ağı Oluştur & Hesapla", type="primary"):
            graph = generate_connected_graph(n_val, e_val)
            st.session_state['graph'] = graph
            k_res = run_kruskal(graph['n'], graph['edges'])
            p_res = run_prim(graph['n'], graph['adj'])
            st.session_state['kruskal'] = k_res
            st.session_state['prim'] = p_res
            st.success("Hesaplama Tamamlandı!")

    with col_viz:
        if 'graph' in st.session_state:
            graph = st.session_state['graph']
            k_res = st.session_state['kruskal']
            p_res = st.session_state['prim']

            view_option = st.radio("Görünüm Seç:", ["Ham Ağ", "Kruskal Çözümü", "Prim Çözümü"], horizontal=True)

            fig = None
            info_text = ""
            active_data = None
            total_edges_count = len(graph['edges'])

            # --- 1. HAM AĞ GÖRÜNÜMÜ ---
            if view_option == "Ham Ağ":
                fig = draw_graph(graph, title="Ham Sensör Ağı")
                info_text = f"Toplam Sensör: {graph['n']} | Toplam Kablo Hattı: {total_edges_count}"
                active_data = get_edges_dataframe(graph['edges'], cost_per_m)

                # Çizimi ve bilgiyi burada yapıyoruz
                st.pyplot(fig)
                st.info(info_text)

            # --- 2. KRUSKAL GÖRÜNÜMÜ ---
            elif view_option == "Kruskal Çözümü":
                fig = draw_graph(graph, k_res.edges, title="Kruskal Algoritması (MST)")
                cost = k_res.total_weight * cost_per_m
                selected_count = len(k_res.edges)
                info_text = f"Maliyet: ${cost:,.2f} | Süre: {k_res.time_ms:.5f} ms | Seçilen Bağlantı: {selected_count} / {total_edges_count}"
                active_data = get_edges_dataframe(k_res.edges, cost_per_m)

                # Çizimi ve bilgiyi burada yapıyoruz (Sıralama tablosunun üstünde kalsın diye)
                st.pyplot(fig)
                st.info(info_text)

                # Kruskal'a özel eğitim bölümü
                with st.expander("🎓 Algoritma Mantığı: Sıralanmış Kenar Listesi (Sorted Edges)"):
                    st.markdown("""
                    **Kruskal Algoritmasının Çalışma Mantığı:**
                    1. Tüm kenarlar ağırlıklarına (mesafelerine) göre **küçükten büyüğe** sıralanır.
                    2. En küçükten başlanarak döngü oluşturmayacak şekilde kenarlar seçilir.

                    Aşağıdaki tablo, algoritmanın **işlem yapmadan önce** hazırladığı sıralı listeyi gösterir:
                    """)

                    all_edges_sorted = sorted(graph['edges'], key=lambda x: x.w)
                    sorted_df = get_edges_dataframe(all_edges_sorted, cost_per_m)

                    mst_set = set((min(e.u, e.v), max(e.u, e.v), round(e.w, 4)) for e in k_res.edges)
                    status_list = []
                    for e in all_edges_sorted:
                        key = (min(e.u, e.v), max(e.u, e.v), round(e.w, 4))
                        if key in mst_set:
                            status_list.append("✅ SEÇİLDİ")
                        else:
                            status_list.append("❌ Reddedildi (Döngü/Pahalı)")

                    sorted_df["Algoritma Kararı"] = status_list
                    st.dataframe(sorted_df, use_container_width=True)

            # --- 3. PRIM GÖRÜNÜMÜ ---
            elif view_option == "Prim Çözümü":
                fig = draw_graph(graph, p_res.edges, title="Prim Algoritması (MST)")
                cost = p_res.total_weight * cost_per_m
                selected_count = len(p_res.edges)
                info_text = f"Maliyet: ${cost:,.2f} | Süre: {p_res.time_ms:.5f} ms | Seçilen Bağlantı: {selected_count} / {total_edges_count}"
                active_data = get_edges_dataframe(p_res.edges, cost_per_m)

                # Çizimi ve bilgiyi burada yapıyoruz
                st.pyplot(fig)
                st.info(info_text)

            # --- DİĞER ORTAK PANEL ÖGELERİ (Grafiklerden Bağımsız) ---

            # (Buradaki eski st.pyplot(fig) ve st.info() SİLİNDİ)

            # Teorik Hesaplama
            with st.expander("🧮 Teorik Hesaplamayı Göster (Big O)"):
                show_complexity_analysis(graph['n'], total_edges_count)

            # Veri Tablosu
            with st.expander("🔍 Veri Seti Detayları (Tabloyu Görüntüle)"):
                st.markdown(f"**{view_option}** için maliyet analiz tablosu:")
                st.dataframe(active_data, use_container_width=True)
                csv = active_data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 CSV İndir",
                    data=csv,
                    file_name=f"{view_option}_maliyet_verisi.csv",
                    mime="text/csv",
                )
        else:
            st.warning("👈 Lütfen sol panelden 'Ağı Oluştur' butonuna basınız.")
# --- TAB 2: TOPLU ANALİZ ---
with tab2:
    st.subheader("Kruskal vs Prim Performans Analizi")
    c1, c2, c3, c4 = st.columns(4)
    b_start = c1.number_input("Başlangıç N", value=50)
    b_end = c2.number_input("Bitiş N", value=500)
    b_step = c3.number_input("Artış Adımı", value=50)
    b_repeat = c4.number_input("Tekrar Sayısı", value=20)

    if st.button("Analizi Başlat"):
        results = []
        progress_bar = st.progress(0)
        n_values = range(b_start, b_end + 1, b_step)
        total_steps = len(n_values)

        for idx, n in enumerate(n_values):
            progress_bar.progress((idx + 1) / total_steps)
            e = max(n - 1, int(n * 2))
            avg_k_time = 0
            avg_p_time = 0

            for _ in range(b_repeat):
                g = generate_connected_graph(n, e)
                k = run_kruskal(g['n'], g['edges'])
                p = run_prim(g['n'], g['adj'])
                avg_k_time += k.time_ms
                avg_p_time += p.time_ms

            results.append({
                "N": n,
                "Kruskal (ms)": avg_k_time / b_repeat,
                "Prim (ms)": avg_p_time / b_repeat
            })

        df_res = pd.DataFrame(results)
        st.dataframe(df_res, use_container_width=True)
        st.line_chart(df_res.set_index("N"))
        st.success("Analiz Tamamlandı.")