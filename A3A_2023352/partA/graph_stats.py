"""A1: build the logical and execution graphs and write graph_stats.csv."""
import argparse
import os

import numpy as np
import pandas as pd

from common import MOVIE_OFFSET, directed_edges, load_ratings, logical_edges, vertex_ids


def argmax_smallest_id(counts):
    """Index of the maximum count; ties go to the smallest ID (Series is sorted by ID)."""
    return int(counts.idxmax()), int(counts.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", default="partA/output/graph_stats.csv")
    a = ap.parse_args()

    df = load_ratings(a.data_dir)
    lu, lm = logical_edges(df)
    ds, dd = directed_edges(df)
    users, movies = np.unique(lu), np.unique(lm)
    n_vertices = len(vertex_ids(lu, lm))

    user_deg = df.groupby("user_id").size().sort_index()
    movie_deg = df.groupby("movie_id").size().sort_index()
    max_user_id, max_user_degree = argmax_smallest_id(user_deg)
    max_movie_id, max_movie_degree = argmax_smallest_id(movie_deg)

    rows = [
        ("logical_vertices", n_vertices),
        ("logical_user_vertices", len(users)),
        ("logical_movie_vertices", len(movies)),
        ("logical_edges", len(lu)),
        ("directed_edges", len(ds)),
        ("min_rating", int(df["rating"].min())),
        ("max_rating", int(df["rating"].max())),
        ("max_user_degree", max_user_degree),
        ("max_user_id", max_user_id),
        ("max_movie_degree", max_movie_degree),
        ("max_movie_id", max_movie_id),
    ]
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(a.output, index=False)
    print(pd.DataFrame(rows, columns=["metric", "value"]).to_string(index=False))


if __name__ == "__main__":
    main()
