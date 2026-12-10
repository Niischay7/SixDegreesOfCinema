"""Shared helpers for Assignment 3A: data loading, vertex IDs and ownership."""
import os

import numpy as np
import pandas as pd

MOVIE_OFFSET = 100000


def load_ratings(data_dir):
    path = os.path.join(data_dir, "u.data")
    return pd.read_csv(path, sep="\t", header=None,
                       names=["user_id", "movie_id", "rating", "timestamp"], dtype="int64")


def logical_edges(df):
    """Logical graph G_L: one (user_vid, movie_vid) edge per rating row."""
    return df["user_id"].to_numpy(), df["movie_id"].to_numpy() + MOVIE_OFFSET


def directed_edges(df):
    """Execution graph G_D: each logical edge becomes u->m and m->u."""
    u, m = logical_edges(df)
    return np.concatenate([u, m]), np.concatenate([m, u])


def owner(v, workers):
    return np.asarray(v) % workers


def vertex_ids(src, dst):
    return np.unique(np.concatenate([src, dst]))


def vertex_info(vid):
    """Return (vertex_type, original_id) for a vertex ID."""
    if vid >= MOVIE_OFFSET:
        return "movie", int(vid - MOVIE_OFFSET)
    return "user", int(vid)
