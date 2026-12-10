"""A5/A6: vertex partition vs PowerGraph-style vertex cut on HUB-GRAPH (deterministic simulation)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_ratings, logical_edges  # noqa: E402

HUB_ID = 200000
SYNTH_BASE = 300000

RESULT_COLUMNS = ["workers", "hub_degree", "vertex_partition_max_work", "vertex_partition_mean_work",
                  "vertex_partition_imbalance", "hub_owner", "hub_owner_work", "edge_partition_max_work",
                  "edge_partition_mean_work", "edge_partition_imbalance", "replication_factor",
                  "hub_replica_count", "gas_sync_messages"]
SCALING_COLUMNS = ["hub_degree", "vertex_partition_imbalance", "edge_partition_imbalance",
                   "replication_factor", "gas_sync_messages"]


def hub_graph(df, hub_degree):
    """Undirected HUB-GRAPH edges as (a, b) arrays: G_L plus (synthetic_user, hub) edges."""
    u, m = logical_edges(df)
    synth = SYNTH_BASE + np.arange(1, hub_degree + 1, dtype=np.int64)
    a = np.concatenate([u, synth])
    b = np.concatenate([m, np.full(hub_degree, HUB_ID, dtype=np.int64)])
    return a, b


def simulate(df, workers, hub_degree):
    a, b = hub_graph(df, hub_degree)
    n_edges = len(a)
    vids, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    n_vertices = len(vids)
    degree = np.bincount(inv, minlength=n_vertices)
    hub_idx = int(np.searchsorted(vids, HUB_ID))

    # Vertex partition: all adjacency entries of v are processed by owner(v) = v mod P.
    vwork = np.bincount(vids % workers, weights=degree, minlength=workers)
    v_imb = vwork.max() / vwork.mean()
    hub_owner = HUB_ID % workers

    # Vertex cut: sort (min, max) pairs lexicographically; edge_worker = edge_id mod P.
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo))
    edge_worker = np.empty(n_edges, dtype=np.int64)
    edge_worker[order] = np.arange(n_edges) % workers
    ework = np.bincount(edge_worker, minlength=workers)
    e_imb = ework.max() / ework.mean()

    # Replicas: (vertex, worker) pairs over both endpoints of every edge.
    ia, ib = inv[:n_edges], inv[n_edges:]
    keys = np.unique(np.concatenate([ia * workers + edge_worker, ib * workers + edge_worker]))
    replica_count = np.bincount(keys // workers, minlength=n_vertices)
    sync = 2 * int((replica_count - 1).sum())

    return {
        "workers": workers, "hub_degree": hub_degree,
        "vertex_partition_max_work": float(vwork.max()), "vertex_partition_mean_work": float(vwork.mean()),
        "vertex_partition_imbalance": float(v_imb), "hub_owner": hub_owner,
        "hub_owner_work": float(vwork[hub_owner]),
        "edge_partition_max_work": float(ework.max()), "edge_partition_mean_work": float(ework.mean()),
        "edge_partition_imbalance": float(e_imb),
        "replication_factor": float(replica_count.sum() / n_vertices),
        "hub_replica_count": int(replica_count[hub_idx]), "gas_sync_messages": sync,
    }


def plot_scaling(rows, path):
    x = [r["hub_degree"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, [r["vertex_partition_imbalance"] for r in rows], marker="o", label="Vertex partition (Pregel-style)")
    ax.plot(x, [r["edge_partition_imbalance"] for r in rows], marker="s", label="Edge partition (vertex cut)")
    ax.set_xlabel("Hub degree H")
    ax.set_ylabel("Load imbalance = max work / mean work")
    ax.set_title(f"Load imbalance vs hub degree (P={rows[0]['workers']})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hub-degree", type=int, default=50000)
    ap.add_argument("--scaling-hubs", type=int, nargs="+", default=[1000, 10000, 50000])
    ap.add_argument("--output-dir", default="partA/output")
    a = ap.parse_args()

    df = load_ratings(a.data_dir)
    os.makedirs(a.output_dir, exist_ok=True)

    result = simulate(df, a.workers, a.hub_degree)
    pd.DataFrame([result], columns=RESULT_COLUMNS).to_csv(
        os.path.join(a.output_dir, "powergraph_results.csv"), index=False)
    print(pd.DataFrame([result]).T.to_string(header=False))

    rows = [simulate(df, a.workers, h) for h in a.scaling_hubs]
    pd.DataFrame(rows, columns=SCALING_COLUMNS).to_csv(
        os.path.join(a.output_dir, "powergraph_scaling.csv"), index=False)
    plot_scaling(rows, os.path.join(a.output_dir, "powergraph_scaling.png"))
    print(pd.DataFrame(rows, columns=SCALING_COLUMNS).to_string(index=False))


if __name__ == "__main__":
    main()
