"""A3: PageRank as explicit message passing on the directed execution graph G_D."""
import argparse
import os

import numpy as np
import pandas as pd

from common import directed_edges, load_ratings, vertex_ids, vertex_info


def pagerank(src, dst, iterations, damping):
    """Return (vertex_ids, ranks, trace rows). No library PageRank, no convergence stop."""
    vids = vertex_ids(src, dst)
    n = len(vids)
    s = np.searchsorted(vids, src)
    d = np.searchsorted(vids, dst)
    out_deg = np.bincount(s, minlength=n).astype(np.float64)

    pr = np.full(n, 1.0 / n)
    trace = [(0, pr.sum(), 0.0)]
    for t in range(iterations):
        msg = pr[s] / out_deg[s]                      # one message per directed edge u -> v
        received = np.bincount(d, weights=msg, minlength=n)
        new = (1 - damping) / n + damping * received
        trace.append((t + 1, new.sum(), float(np.abs(new - pr).sum())))
        pr = new
    return vids, pr, trace


def ranks_frame(vids, pr):
    info = [vertex_info(v) for v in vids]
    df = pd.DataFrame({"vertex_id": vids, "vertex_type": [i[0] for i in info],
                       "original_id": [i[1] for i in info], "pagerank": pr})
    return df.sort_values(["pagerank", "vertex_id"], ascending=[False, True]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--output-dir", default="partA/output")
    a = ap.parse_args()

    src, dst = directed_edges(load_ratings(a.data_dir))
    vids, pr, trace = pagerank(src, dst, a.iterations, a.damping)
    os.makedirs(a.output_dir, exist_ok=True)
    pd.DataFrame(trace, columns=["iteration", "rank_sum", "l1_change"]).to_csv(
        os.path.join(a.output_dir, "pagerank_trace.csv"), index=False)
    out = ranks_frame(vids, pr)
    out.to_csv(os.path.join(a.output_dir, "pagerank_local.csv"), index=False)
    worst = max(abs(r[1] - 1.0) for r in trace)
    print(f"N={len(vids)} max|rank_sum-1|={worst:.2e}")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
