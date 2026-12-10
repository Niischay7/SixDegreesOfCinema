"""B6/B7: graph-neighborhood recommenders (Method A, Method B) and evaluation, from u1.base only."""
import argparse
import csv
import os
from collections import defaultdict
from fractions import Fraction

EVAL_K = 10


def read_ratings(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            u, m, r, _ = line.split()
            yield int(u), int(m), int(r)


def read_titles(path):
    with open(path, encoding="ISO-8859-1") as f:
        return {int(p[0]): p[1] for p in (line.split("|") for line in f if line.strip())}


class Model:
    """Training-only view: rated sets, liked sets and an inverted index of likers."""

    def __init__(self, base_path, like_threshold):
        self.rated = defaultdict(set)
        self.liked = defaultdict(set)
        self.likers = defaultdict(set)
        for u, m, r in read_ratings(base_path):
            self.rated[u].add(m)
            if r >= like_threshold:
                self.liked[u].add(m)
                self.likers[m].add(u)

    def overlaps(self, u):
        """{v: |Liked(u) & Liked(v)|} for every v != u with a non-empty intersection."""
        inter = defaultdict(int)
        for m in self.liked[u]:
            for v in self.likers[m]:
                if v != u:
                    inter[v] += 1
        return inter

    @staticmethod
    def _rank(scores, topk):
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:topk]

    def method_a(self, u, topk):
        scores = defaultdict(int)
        for v in self.overlaps(u):
            for m in self.liked[v]:
                if m not in self.rated[u]:
                    scores[m] += 1
        return self._rank(scores, topk)

    def method_b(self, u, topk, neighbors):
        inter = self.overlaps(u)
        n_u = len(self.liked[u])
        sims = {v: Fraction(i, n_u + len(self.liked[v]) - i) for v, i in inter.items()}  # exact Jaccard
        chosen = sorted(sims.items(), key=lambda kv: (-kv[1], kv[0]))[:neighbors]
        scores = defaultdict(Fraction)
        for v, j in chosen:
            for m in self.liked[v]:
                if m not in self.rated[u]:
                    scores[m] += j
        return self._rank(scores, topk)


def recommend(model, method, u, topk, neighbors):
    return model.method_a(u, topk) if method == "A" else model.method_b(u, topk, neighbors)


def evaluate(model, test_path, like_threshold, neighbors):
    """The only place u1.test is read: after recommendations are defined from u1.base."""
    relevant = defaultdict(set)
    for u, m, r in read_ratings(test_path):
        if r >= like_threshold:
            relevant[u].add(m)
    rows = []
    for method in ("A", "B"):
        prec, rec, hit_users = [], [], 0
        for u in sorted(relevant):
            top = {m for m, _ in recommend(model, method, u, EVAL_K, neighbors)}
            hits = len(top & relevant[u])
            prec.append(hits / EVAL_K)
            rec.append(hits / len(relevant[u]))
            hit_users += hits > 0
        n = len(relevant)
        rows.append([method, n, sum(prec) / n, sum(rec) / n, hit_users])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--users", type=int, nargs="+", default=[1, 50, 100])
    ap.add_argument("--like-threshold", type=int, default=4)
    ap.add_argument("--neighbors", type=int, default=20)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--output-dir", default="partB/output")
    a = ap.parse_args()

    model = Model(os.path.join(a.data_dir, "u1.base"), a.like_threshold)
    titles = read_titles(os.path.join(a.data_dir, "u.item"))
    os.makedirs(a.output_dir, exist_ok=True)

    with open(os.path.join(a.output_dir, "recommendations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "user_id", "rank", "movie_id", "title", "score"])
        for method in ("A", "B"):
            for u in a.users:
                for rank, (m, s) in enumerate(recommend(model, method, u, a.topk, a.neighbors), 1):
                    w.writerow([method, u, rank, m, titles[m], float(s) if method == "B" else int(s)])

    rows = evaluate(model, os.path.join(a.data_dir, "u1.test"), a.like_threshold, a.neighbors)
    with open(os.path.join(a.output_dir, "evaluation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "eligible_users", "mean_precision_at_10", "mean_recall_at_10",
                    "users_with_at_least_one_hit"])
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
