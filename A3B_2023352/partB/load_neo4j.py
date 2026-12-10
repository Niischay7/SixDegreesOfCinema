"""B1: load the MovieLens training graph (u1.base only) into Neo4j, idempotently."""
import argparse
import csv
import os

from neo4j import GraphDatabase

BATCH = 1000

CONSTRAINTS = [
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
    "CREATE CONSTRAINT movie_id IF NOT EXISTS FOR (m:Movie) REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT genre_id IF NOT EXISTS FOR (g:Genre) REQUIRE g.id IS UNIQUE",
]

USERS = "UNWIND $rows AS r MERGE (:User {id: r.id})"
MOVIES = "UNWIND $rows AS r MERGE (m:Movie {id: r.id}) SET m.title = r.title"
GENRES = "UNWIND $rows AS r MERGE (g:Genre {id: r.id}) SET g.name = r.name"
IN_GENRE = ("UNWIND $rows AS r MATCH (m:Movie {id: r.movie_id}) MATCH (g:Genre {id: r.genre_id}) "
            "MERGE (m)-[:IN_GENRE]->(g)")
RATED = ("UNWIND $rows AS r MATCH (u:User {id: r.user_id}) MATCH (m:Movie {id: r.movie_id}) "
         "MERGE (u)-[x:RATED]->(m) SET x.rating = r.rating, x.timestamp = r.timestamp")

COUNTS = [
    ("users", "MATCH (n:User) RETURN count(n) AS c"),
    ("movies", "MATCH (n:Movie) RETURN count(n) AS c"),
    ("genres", "MATCH (n:Genre) RETURN count(n) AS c"),
    ("rated_relationships", "MATCH (:User)-[r:RATED]->(:Movie) RETURN count(r) AS c"),
    ("in_genre_relationships", "MATCH (:Movie)-[r:IN_GENRE]->(:Genre) RETURN count(r) AS c"),
]


def read_pipe(path):
    with open(path, encoding="ISO-8859-1", newline="") as f:
        return [line.rstrip("\n").split("|") for line in f if line.strip()]


def read_base(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            u, m, r, t = line.split()
            yield {"user_id": int(u), "movie_id": int(m), "rating": int(r), "timestamp": int(t)}


def batched(rows, n=BATCH):
    rows = list(rows)
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


def run_batches(session, query, rows):
    for chunk in batched(rows):
        session.execute_write(lambda tx, c=chunk: tx.run(query, rows=c).consume())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password", default="bdaGraph2026")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--output-dir", default="partB/output")
    a = ap.parse_args()

    users = [{"id": int(r[0])} for r in read_pipe(os.path.join(a.data_dir, "u.user"))]
    genres = [{"id": int(r[1]), "name": r[0]} for r in read_pipe(os.path.join(a.data_dir, "u.genre"))]
    items = read_pipe(os.path.join(a.data_dir, "u.item"))
    movies = [{"id": int(r[0]), "title": r[1]} for r in items]
    in_genre = [{"movie_id": int(r[0]), "genre_id": gid}
                for r in items for gid, flag in enumerate(r[5:24]) if flag == "1"]
    ratings = list(read_base(os.path.join(a.data_dir, "u1.base")))  # training data only

    with GraphDatabase.driver(a.uri, auth=(a.user, a.password)) as driver:
        driver.verify_connectivity()
        with driver.session() as s:
            if a.reset:
                s.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS").consume()
            for c in CONSTRAINTS:
                s.run(c).consume()
            run_batches(s, USERS, users)
            run_batches(s, MOVIES, movies)
            run_batches(s, GENRES, genres)
            run_batches(s, IN_GENRE, in_genre)
            run_batches(s, RATED, ratings)
            counts = [(name, s.run(q).single()["c"]) for name, q in COUNTS]

    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "db_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(counts)
    for name, c in counts:
        print(f"{name},{c}")


if __name__ == "__main__":
    main()
