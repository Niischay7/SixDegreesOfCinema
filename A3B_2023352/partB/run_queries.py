"""B3/B4: run Q1-Q4 with parameters and measure path growth."""
import argparse
import csv
import os
import statistics
import time

from neo4j import GraphDatabase

QUERY_FILES = ["q1_liked_movies", "q2_similar_users", "q3_candidates", "q4_genre_aware"]
PATH_QUERY = ("MATCH p = (:User {{id: $target_user}})-[:RATED*{length}]-(e) "
              "WHERE all(r IN relationships(p) WHERE r.rating >= $like_threshold) "
              "RETURN count(p) AS matched_paths, count(DISTINCT e) AS distinct_end_vertices")


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def timed(session, query, params):
    t0 = time.perf_counter_ns()
    rec = session.run(query, params).single()  # full result consumed inside the timed region
    return (time.perf_counter_ns() - t0) / 1e6, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j", help="Neo4j username")
    ap.add_argument("--password", default="bdaGraph2026")
    ap.add_argument("--target-user", "--target_user", dest="target_user", type=int, default=1)
    ap.add_argument("--like-threshold", type=int, default=4)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--output-dir", default="partB/output")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()

    qdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queries")
    params = {"target_user": a.target_user, "like_threshold": a.like_threshold, "topk": a.topk}
    os.makedirs(a.output_dir, exist_ok=True)

    with GraphDatabase.driver(a.uri, auth=(a.user, a.password)) as driver, driver.session() as s:
        for i, name in enumerate(QUERY_FILES, 1):
            with open(os.path.join(qdir, name + ".cypher"), encoding="utf-8") as f:
                result = s.run(f.read(), params)
                header = result.keys()
                rows = [list(r.values()) for r in result]
            write_csv(os.path.join(a.output_dir, f"q{i}.csv"), header, rows)
            print(f"q{i}: {len(rows)} rows")

        growth = []
        for length in (1, 2, 3, 4):
            q = PATH_QUERY.format(length=int(length))
            timed(s, q, params)  # warm-up
            ms, rec = [], None
            for _ in range(a.runs):
                t, rec = timed(s, q, params)
                ms.append(t)
            growth.append([length, rec["matched_paths"], rec["distinct_end_vertices"],
                           round(statistics.median(ms), 3)])
            print(growth[-1])
        write_csv(os.path.join(a.output_dir, "path_growth.csv"),
                  ["path_length", "matched_paths", "distinct_end_vertices", "median_ms"], growth)


if __name__ == "__main__":
    main()
