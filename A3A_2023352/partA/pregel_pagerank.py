"""A4: PageRank with the GraphFrames Pregel API, compared against the local implementation."""
import argparse
import os
import shutil
import sys
import types
import typing

try:  # graphframes-py 0.12.3 imports typing_extensions without declaring it; fall back to typing.
    import typing_extensions  # noqa: F401
except ImportError:
    sys.modules["typing_extensions"] = types.SimpleNamespace(Self=typing.Self)

import numpy as np
import pandas as pd
from graphframes import GraphFrame
from graphframes.lib import Pregel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from common import directed_edges, load_ratings
from pagerank_local import pagerank, ranks_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--output", default="partA/output/pregel_pagerank.csv")
    a = ap.parse_args()

    src, dst = directed_edges(load_ratings(a.data_dir))
    vids = np.unique(np.concatenate([src, dst]))
    n = len(vids)

    spark = (SparkSession.builder.master("local[*]").appName("pregel-pagerank")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.execution.arrow.pyspark.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    ckpt = os.path.join(os.path.dirname(os.path.abspath(a.output)), ".spark-ckpt")
    spark.sparkContext.setCheckpointDir(ckpt)

    edges = spark.createDataFrame(pd.DataFrame({"src": src, "dst": dst}))
    out_deg = edges.groupBy("src").agg(F.count("*").alias("outdeg")).withColumnRenamed("src", "id")
    verts = spark.createDataFrame(pd.DataFrame({"id": vids})).join(out_deg, "id")
    graph = GraphFrame(verts, edges)

    d = a.damping
    ranks = (graph.pregel
             .setMaxIter(a.iterations)
             .withVertexColumn("rank", F.lit(1.0 / n),
                               F.lit((1 - d) / n) + F.lit(d) * F.coalesce(Pregel.msg(), F.lit(0.0)))
             .sendMsgToDst(Pregel.src("rank") / Pregel.src("outdeg"))
             .aggMsgs(F.sum(Pregel.msg()))
             .run())
    res = ranks.select("id", "rank").toPandas().sort_values("id")
    spark.stop()
    shutil.rmtree(ckpt, ignore_errors=True)

    pregel_df = ranks_frame(res["id"].to_numpy(), res["rank"].to_numpy(dtype=np.float64))
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    pregel_df.to_csv(a.output, index=False)

    # Recompute the local result for the SAME iteration count so the comparison is always like-for-like.
    lvids, lpr, _ = pagerank(src, dst, a.iterations, d)
    local_df = ranks_frame(lvids, lpr)
    merged = local_df.merge(pregel_df, on="vertex_id", suffixes=("_local", "_pregel"))
    diff = (merged["pagerank_local"] - merged["pagerank_pregel"]).abs()
    cmp_row = pd.DataFrame([{
        "iterations": a.iterations, "max_abs_difference": diff.max(), "mean_abs_difference": diff.mean(),
        "local_rank_sum": local_df["pagerank"].sum(), "pregel_rank_sum": pregel_df["pagerank"].sum()}])
    cmp_path = os.path.join(os.path.dirname(os.path.abspath(a.output)), "pagerank_compare.csv")
    cmp_row.to_csv(cmp_path, index=False)
    print(cmp_row.to_string(index=False))


if __name__ == "__main__":
    main()
