
import networkx as nx
import numpy as np
import csv
import pandas as pd
import otherindex as otherindex
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
import os
import os
import gc
import time
import networkx as nx
import numpy as np
import pandas as pd
import csv
import otherindex as otherindex
def read_data_timesliced(path, time_col='TimeStamp', from_col='From', to_col='To', time_format=None):
    df = pd.read_csv(path, usecols=[from_col, to_col, time_col])
    if time_format is not None:
        df[time_col] = pd.to_datetime(df[time_col], format=time_format)
    else:
        df[time_col] = pd.to_datetime(df[time_col].astype(int), unit='s')
    print("时间范围：", df[time_col].min(), "→", df[time_col].max())
    return df

def build_graph_from_edges(df, from_col='From', to_col='To'):
    G = nx.Graph()
    edges = list(df[[from_col, to_col]].itertuples(index=False, name=None))
    G.add_edges_from(edges)
    return G

def calculate_network_timesliced(G_full, df, time_col='TimeStamp', slice_hours=12):
    df = df.sort_values(by=time_col)
    min_time = df[time_col].min()
    max_time = df[time_col].max()
    original_nodes = list(G_full.nodes())
    pairwise_graph = nx.Graph()
    pairwise_graph.add_nodes_from(original_nodes)
    next_simplex_id = max([hash(n) for n in original_nodes]) + 1
    simplex_node_ids = []
    seen_cliques = set()
    slice_delta = timedelta(hours=slice_hours)
    current_start = min_time
    while current_start < max_time:
        current_end = current_start + slice_delta
        df_slice = df[(df[time_col] >= current_start) & (df[time_col] < current_end)]
        G_slice = nx.Graph()
        edges_slice = list(df_slice[['From', 'To']].itertuples(index=False, name=None))
        G_slice.add_edges_from(edges_slice)
        for clique in nx.find_cliques(G_slice):
            if len(clique) < 2:
                continue
            clique_key = tuple(sorted(clique))
            if clique_key in seen_cliques:
                continue
            seen_cliques.add(clique_key)
            simplex_id = next_simplex_id
            next_simplex_id += 1
            simplex_node_ids.append(simplex_id)
            for v in clique:
                pairwise_graph.add_edge(simplex_id, v)
        current_start = current_end
    return pairwise_graph, simplex_node_ids, original_nodes

def random_matrix(G):
    z_matrix = nx.adjacency_matrix(G)
    node_num = z_matrix.shape[0]
    original_matrix = np.zeros((node_num, node_num))
    new_matrix = np.zeros((node_num, node_num))
    for i in range(node_num):
        for j in range(node_num):
            original_matrix[i][j] = z_matrix[i, j]
    for i in range(node_num):
        row_sum = np.sum(original_matrix[i])
        if row_sum > 0:
            new_matrix[i] = original_matrix[i] / row_sum
    return new_matrix.transpose(), original_matrix

def hyper_random_matrix_new(graph, pairwise_graph, simplex_node_ids, original_nodes):
    m = len(simplex_node_ids)
    n = len(original_nodes)
    node_list = list(original_nodes)
    a_matrix = np.zeros((m, n))
    for i, sid in enumerate(simplex_node_ids):
        for j, v in enumerate(node_list):
            if pairwise_graph.has_edge(sid, v):
                a_matrix[i][j] = 1
    row_sum = np.sum(a_matrix, axis=1)
    col_sum = np.sum(a_matrix, axis=0)
    row_sum = np.where(row_sum > 0, 1.0 / row_sum, 0)
    col_sum = np.where(col_sum > 0, 1.0 / col_sum, 0)
    u_matrix = a_matrix @ np.diag(col_sum)
    v_matrix = a_matrix.T @ np.diag(row_sum)
    w_matrix = np.dot(v_matrix, u_matrix)
    return w_matrix

def mix_matrix(c_matrix, w_matrix, s):
    return s * c_matrix + (1 - s) * w_matrix

def mix_walk(origin_vec, mix_matrix, t):
    rw = mix_matrix @ origin_vec
    while True:
        rw2 = mix_matrix @ rw
        error = np.linalg.norm(rw2 - rw, ord=2)
        if error < t:
            return rw2
        rw = rw2

import gc
import os
import time

if __name__ == '__main__':
    base_dir = Path(__file__).resolve().parent
    prefixes = ["Other"]
    # nums = [50, 100, 150, 200]
    nums = [50]

    time_windows = list(range(24, 169, 24))  # 24, 48, ..., 168

    for time_window in time_windows:
        print(f"\n===== Time Window = {time_window} hours =====")
        for prefix in prefixes:
            for num in nums:
                print(f"\n=== Processing {prefix} dataset with {num} targets ===")

                path = base_dir / f"{prefix}_with_{num}_targets_with_time.csv"
                total_start = time.time()
                t1 = time.time()

                df = read_data_timesliced(path)
                G_full = build_graph_from_edges(df)
                id_map = {node: idx for idx, node in enumerate(G_full.nodes())}
                reverse_id_map = {idx: node for node, idx in id_map.items()}
                c_matrix, origin_matrix = random_matrix(G_full)
                pairwise_graph, simplex_node_ids, original_nodes = calculate_network_timesliced(
                    G_full, df, slice_hours=time_window)
                w_matrix = hyper_random_matrix_new(G_full, pairwise_graph, simplex_node_ids, original_nodes)
                t2 = time.time()

                t3 = time.time()
                s_values = [round(i * 0.1, 1) for i in range(11)]
                score_dicts = {}
                s_times = {}
                test_array = np.ones(len(original_nodes)) / len(original_nodes)
                for s in s_values:
                    st = time.time()
                    mix_s = mix_matrix(c_matrix, w_matrix, s)
                    rw_s = mix_walk(test_array, mix_s, 0.01)
                    norm_rw = rw_s / np.sum(rw_s)
                    score_dicts[s] = {original_nodes[i]: round(norm_rw[i], 6) for i in range(len(original_nodes))}
                    s_times[s] = time.time() - st
                    print(f"  → S={s} done in {s_times[s]:.2f}s")
                t4 = time.time()

                t5 = time.time()
                betweeness_dic = otherindex.regular_betweeness_centrality(G_full)
                degree_dic = otherindex.regular_degree(G_full)
                graph_no_selfloops = G_full.copy()
                graph_no_selfloops.remove_edges_from(nx.selfloop_edges(graph_no_selfloops))
                coreness_dic = otherindex.regular_coreness(graph_no_selfloops)
                eigenector_dic = otherindex.regular_eigenector_centrality(G_full)
                page_rank_dic = otherindex.regular_page_rank(G_full)
                t6 = time.time()

                out_dir = base_dir / "Data" / f"{time_window}h"
                os.makedirs(out_dir, exist_ok=True)
                out_path = f"{out_dir}/{time_window}_{prefix}_{num}_timesliced.csv"
                with open(out_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    s_columns = [f'S{s}' for s in s_values]
                    header = ['key'] + s_columns + ['value_b', 'value_d', 'value_c', 'value_e', 'value_pr']
                    writer.writerow(header)
                    for node in original_nodes:
                        row = [node] + [score_dicts[s].get(node, 0) for s in s_values] + [
                            betweeness_dic.get(node, 0),
                            degree_dic.get(node, 0),
                            coreness_dic.get(node, 0),
                            eigenector_dic.get(node, 0),
                            page_rank_dic.get(node, 0)
                        ]
                        writer.writerow(row)

                total_end = time.time()

                # 写入时间报告
                report_path = f"{out_dir}/{time_window}_{prefix}_{num}_time_report.txt"
                with open(report_path, "w") as f:
                    f.write("Time Summary Report\n")
                    f.write("=====================\n")
                    f.write(f"Module 1 - Data & Matrix Preparation Time:  {t2 - t1:.2f} s\n")
                    f.write(f"Module 2 - Mixed Random Walks Time (Total): {t4 - t3:.2f} s\n")
                    for s in s_values:
                        f.write(f"    S = {s:.1f} → {s_times[s]:.4f} s\n")
                    f.write(f"Module 3 - Centrality Computation Time:     {t6 - t5:.2f} s\n")
                    f.write("=====================\n")
                    f.write(f"Total Time: {total_end - total_start:.2f} s\n")

                print(f"✅ Finished {prefix}_{num} | Time Window: {time_window} | Total Time: {total_end - total_start:.2f}s")

                # 强制释放内存
                del df, G_full, c_matrix, origin_matrix, pairwise_graph, simplex_node_ids
                del original_nodes, w_matrix, score_dicts, s_times, test_array
                del betweeness_dic, degree_dic, coreness_dic, eigenector_dic, page_rank_dic
                gc.collect()

