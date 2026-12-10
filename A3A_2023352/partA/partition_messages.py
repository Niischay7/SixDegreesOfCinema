"""A2: count local/remote PageRank messages per logical-worker count P."""
import argparse
import os

import pandas as pd

from common import directed_edges, load_ratings, owner

COLUMNS = ["workers", "local_directed_edges", "remote_directed_edges", "remote_fraction",
           "messages_per_iteration", "remote_bytes_per_iteration", "remote_bytes_for_10_iterations"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--message-bytes", type=int, default=16)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--output", default="partA/output/partition_messages.csv")
    a = ap.parse_args()

    src, dst = directed_edges(load_ratings(a.data_dir))
    total = len(src)
    rows = []
    for p in a.workers:
        remote = int((owner(src, p) != owner(dst, p)).sum())
        per_iter = remote * a.message_bytes
        rows.append([p, total - remote, remote, remote / total, total, per_iter,
                     per_iter * a.iterations])
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out = pd.DataFrame(rows, columns=COLUMNS)
    out.to_csv(a.output, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
