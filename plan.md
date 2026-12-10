# BDA Assignment 3A + 3B: Plan

Two separate ZIPs (`A3A_<rollno>.zip`, `A3B_<rollno>.zip`), 20 marks each, graded independently. 3B does not use any 3A output. All data comes from MovieLens 100K via `--data-dir`. The data is never bundled.

---

## 0. Setup decisions (read this first)

### 0.1 Where this machine stands (checked 2026-10-30)

| Need | Required | Found | Action |
|---|---|---|---|
| Python | 3.14.10 | 3.14.6 (Homebrew) | `brew upgrade python@3.14`, or install 3.14.10 from python.org. Record the exact `python --version` in the README. |
| Java | Temurin/OpenJDK 21 | **none installed** | `brew install --cask temurin@21`, then set `JAVA_HOME=$(/usr/libexec/java_home -v 21)`. |
| spark-submit | Spark 4.2.0 | not on PATH | The pip `pyspark==4.2.0` wheel ships `spark-submit` in `.venv/bin`. No separate Spark download is needed. |
| Docker | any | `/usr/local/bin/docker` found | Check the daemon is running, then `docker pull neo4j:2026.10.1`. |

### 0.2 Link audit

Links I fetched and checked:
- **GraphFrames install page.** It lists `io.graphframes:graphframes-spark4_2.13:0.12.3` for Spark 4.x and pip `graphframes-py==0.12.3`. It does not name Spark 4.2 specifically; it only says "Spark 4.x".
- **PyPI `graphframes-py`.** 0.12.3 exists, `requires_python >= 3.10`.
- **GraphFrames Pregel page.** The Python API is only partly documented. The page shows `withVertexColumn`, `sendMsgToDst`, `aggMsgs`, `run`, and `Pregel.src/edge`. It documents `setMaxIter` and `setEarlyStopping` only in Scala, and it shows the PageRank example only in Scala. We must verify the Python names against the installed package (`dir(graph.pregel)`) and against the generated Python API reference it links to.

Links I did not fetch: python.org, Neo4j docs, and Spark docs. I have not verified that the Python 3.14.10, Spark 4.2.0 and `neo4j:2026.10.1` tags exist. Run `docker pull neo4j:2026.10.1` and `pip install` early to find out.

### 0.3 Typos and traps in the PDF (the PDF text was wrapped or garbled)

| Where | PDF shows | Use this |
|---|---|---|
| §3.2 docker run | volume `bda-neo4jdata` / `bda-neo4j-` + `data` | **`bda-neo4j-data`**. The `docker volume create` line uses this name, and the line wrap split it. |
| §3.2 container | | `--name bda-neo4j` (needed by `docker inspect bda-neo4j` in environment.txt) |
| A4 `--packages` | `graphframesspark4_2.13` in the intro table | **`graphframes-spark4_2.13`** (hyphen), as in the command box |
| B3 run_queries cmd | `--targetuser` | **`--target-user`**. The page-10 command box wraps `--target-` / `user`. In that same command `--user neo4j` is the Neo4j username, so the target user needs its own flag. |
| B2 | target_user "must be accepted as `--user`" | This conflicts with the B3 command, where `--user` is the Neo4j username. In `run_queries.py`, make `--user` the Neo4j username and accept `--target-user` (and alias `--target_user`) for the target. `recommend.py` takes `--users` (a list). Write the conflict in the README under known limitations. |
| requirements.txt | "exactly the six pinned lines" | Six lines: `networkx==3.7`, `pyspark==4.2.0`, `graphframes-py==0.12.3`, `neo4j==6.4.1`, `pandas==3.1.0`, `matplotlib==3.11.2`. Nothing else, not even numpy. |

### 0.4 Environment commands

```bash
python3.14 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install networkx==3.7 pyspark==4.2.0 graphframes-py==0.12.3 neo4j==6.4.1 pandas==3.1.0 matplotlib==3.11.2
export JAVA_HOME=$(/usr/libexec/java_home -v 21)

# Dataset (in a directory OUTSIDE the submission folder)
mkdir -p ~/data && cd ~/data
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
md5 ml-100k.zip      # expect 0e33842e24a9c977be4e0107933c0723
unzip ml-100k.zip    # gives ~/data/ml-100k

# Neo4j (3B only)
docker volume create bda-neo4j-data
docker run -d --name bda-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/bdaGraph2026 -v bda-neo4j-data:/data neo4j:2026.10.1
```

Do not put `pip install --upgrade` of any pinned package in the run path. Never upgrade pandas, networkx or the other pinned packages.

---

## 1. Assignment 3A: Graph Processing (20 marks)

### 1.1 Deliverables checklist

```
A3A_<rollno>/
  README.md  requirements.txt  environment.txt  LLM_USAGE.md
  partA/
    graph_stats.py  partition_messages.py  pagerank_local.py
    pregel_pagerank.py  powergraph_sim.py
    output/
      graph_stats.csv  partition_messages.csv  pagerank_local.csv
      pagerank_trace.csv  pregel_pagerank.csv  pagerank_compare.csv
      powergraph_results.csv  powergraph_scaling.csv  powergraph_scaling.png
```

README sections (in this order): (1) name and roll number, (2) hardware (OS, CPU, logical CPUs, RAM), (3) `python --version`, `java -version`, `pip freeze`, (4) dataset path and MD5 and counts, (5) every command, (6) interpretation answers, (7) limitations and deviations.

README interpretation answers needed in 3A: A2 (≤120 words), A4 mapping (≤180 words), A5 (≤150 words). Drafts are in `ta.md`.

Not in the ZIP: the dataset, `.venv`, `__pycache__`, Spark caches, JARs, IDE folders.

### 1.2 Shared code

Put a small `common.py` in `partA/` with `load_ratings(data_dir)`, `user_vid(u)=u`, `movie_vid(m)=100000+m`, and `owner(v,P)=v % P`. The scripts import it, which keeps the vertex-ID mapping identical across tasks. Run `python partA/x.py` from the submission root. Python puts the script's directory on `sys.path`, so `from common import ...` works.

### 1.3 Tasks

**A1. Graph stats (2 marks).**
- Read `u.data` as 4 tab-separated integer columns (`pandas.read_csv(sep="\t", header=None)`).
- Write `metric,value` rows in exactly the order in the PDF (11 rows).
- Fixed values: 2625, 943, 1682, 100000, 200000, 1, 5.
- Computed values: `max_user_degree`, `max_user_id`, `max_movie_degree`, `max_movie_id`. The last is the original movie ID, not +100000. Expected from my memory of ML-100k (verify): user 405 with 737 ratings, movie 50 with 583 ratings.
- Tie rule: if degrees tie, use the smallest ID.
- Validate that there are no duplicate (user, movie) pairs, otherwise logical_edges ≠ 100000.

**A2. Partition message cost (4 marks).**
- Build G_D: both directions per rating, giving 200,000 directed edges.
- For each P in `--workers` (any list, e.g. 7): `remote = #{edges: owner(src) != owner(dst)}`, `local = 200000 - remote`.
- Vectorise with numpy/pandas: `(src % P) != (dst % P)`.
- Columns, exactly:
  `workers,local_directed_edges,remote_directed_edges,remote_fraction,messages_per_iteration,remote_bytes_per_iteration,remote_bytes_for_10_iterations`
- `remote_bytes_per_iteration = remote*message_bytes` and `remote_bytes_for_10_iterations = that * iterations`. Use `--message-bytes` and `--iterations` args; do not hard-code 16 and 10.
- `messages_per_iteration` = |E_D|, computed, not typed as 200000.
- Note: 100000 is divisible by 4, 8, 16, 32, so for those P the movie owner is `m mod P`. For P=7 it is not. Do not use that shortcut in code; always use `v % P` on the +100000 IDs.
- README: ≤120 words on why communication matters on a single laptop (draft in ta.md).

**A3. Local PageRank, explicit message passing (4 marks).**
- Do not call `networkx.pagerank`, scipy, or similar.
- Per iteration: `msg[e] = PR[src[e]] / outdeg[src[e]]`, then `incoming = np.bincount(dst, weights=msg, minlength=N)`, then `PR = (1-d)/N + d*incoming`. Write an explicit loop over edges, or numpy with the same logic. Both are fine; numpy is fast enough and keeps the "message" stage visible.
- Use float64.
- N = number of vertices, computed (2625 for u.data).
- Exactly `--iterations` iterations, no convergence check.
- `pagerank_trace.csv`: `iteration,rank_sum,l1_change`. Row 0 is the initial vector with `l1_change` blank or 0 (document which; I would use 0.0). Rows 1..T carry `sum|PR_t - PR_{t-1}|`.
- `pagerank_local.csv`: `vertex_id,vertex_type,original_id,pagerank`, sorted by pagerank DESC then vertex_id ASC. `vertex_type` is `user` or `movie`; `original_id` is user_id or movie_id (not +100000).
- Check: `abs(rank_sum - 1) <= 1e-9` each iteration. Every vertex has out-degree ≥ 1, so no dangling mass.
- Accept `--output-dir`. The file names are fixed.

**A4. Pregel PageRank with GraphFrames (4 marks).**
- Vertex DataFrame: `id` column = vertex IDs. Edge DataFrame: `src`, `dst`, both directions, so 200,000 rows.
- Join `outDegrees` onto the vertices, or compute out-degree with `groupBy`.
- Sketch (verify every method name against the installed version):

```python
from graphframes import GraphFrame
from graphframes.lib import Pregel
from pyspark.sql import functions as F
g = GraphFrame(v_with_outdeg, e)
ranks = (g.pregel
    .setMaxIter(T)                       # Python name unconfirmed from docs
    .withVertexColumn("rank", F.lit(1.0/N),
         (1-d)/N + d*F.coalesce(Pregel.msg(), F.lit(0.0)))
    .sendMsgToDst(Pregel.src("rank") / Pregel.src("outdeg"))
    .aggMsgs(F.sum(Pregel.msg()))
    .run())
```

- **Risk 1: iteration count.** `setMaxIter(T)` may produce T or T+1 updates depending on how superstep 0 is counted. Verify: run with T=1 and compare with the local T=1 result by hand (`PR_1 = (1-d)/N + d*Σ(1/N/outdeg)`). Adjust the max-iter or the init expression so that T Pregel rounds equal T local rounds exactly.
- **Risk 2: early stopping.** Turn it off if the Python API exposes it (`setEarlyStopping(False)`); the docs say to turn it off when messages can't be null. Do not allow convergence stopping.
- **Risk 3: `Pregel.msg()` or `Pregel.msg`.** In Python it may be a function call or an attribute. Check with `dir(Pregel)`.
- Required `--packages` and flags: `--iterations`, `--damping`, `--output`, `--data-dir`.
- Output: the same 4 columns and ordering as `pagerank_local.csv`.
- **Comparison.** `pagerank_compare.csv` has one row: `iterations,max_abs_difference,mean_abs_difference,local_rank_sum,pregel_rank_sum`. The TA runs 3-5 iterations on Pregel and compares with local. Therefore `pregel_pagerank.py` must **recompute the local PageRank in-process for the same `--iterations`** by importing a function from `pagerank_local.py`. It must not read the stale 10-iteration `pagerank_local.csv`. Write the compare CSV to the same directory as `--output`.
- Tolerance: `max_abs_difference <= 1e-8`.
- README mapping, ≤180 words. The five items are vertex state, message generation, message aggregation, vertex update, superstep (draft in ta.md). Cite actual line numbers from the final file.
- Spark settings: `spark.sql.shuffle.partitions` low (e.g. 8) for local mode, and set a checkpoint dir if required (`spark.sparkContext.setCheckpointDir`); GraphFrames Pregel may need it. Keep `local[*]`.

**A5. Hub and vertex-cut simulation (5 marks).**
- Build HUB-GRAPH: logical edges (user, 100000+movie) plus hub vertex 200000 plus H synthetic users 300001..300000+H, each with the edge (synthetic, 200000). `--hub-degree` is H. The hub has degree exactly H, synthetic users have degree 1.
- Vertex partition (Pregel-style): `work[w] = Σ degree(v) for owner(v)=w`. Total = 2|E|. `vertex_partition_imbalance = max/mean`.
- Edge partition (PowerGraph-style): for each undirected edge take `(min,max)`, sort lexicographically, `edge_id` = rank in the sort, `edge_worker = edge_id % P`.
- Replicas: vertex v has a replica on every worker that owns at least one incident edge. `replica_count(v)` = number of such workers. Master = smallest worker ID with a replica.
- `replication_factor = Σ replica_count / number_of_original_vertices`. This definition is ambiguous. I will use **all vertices of the HUB-GRAPH** (2625 + 1 + H) and state it in the README.
- `gas_sync_messages = 2 * Σ(replica_count(v) - 1)`.
- `powergraph_results.csv`, one row, columns exactly:
  `workers,hub_degree,vertex_partition_max_work,vertex_partition_mean_work,vertex_partition_imbalance,hub_owner,hub_owner_work,edge_partition_max_work,edge_partition_mean_work,edge_partition_imbalance,replication_factor,hub_replica_count,gas_sync_messages`
- `hub_owner = 200000 % P`, `hub_owner_work` = `work[hub_owner]`.
- Sanity checks that hold by construction:
  - Edge partition work differs by at most 1 across workers, so imbalance ≈ 1.0.
  - Hub edges `(200000, 3000xx)` sort after every original edge (min 200000 vs ≤ 943), so they are contiguous in ID order. The hub therefore has replicas on `min(P, H)` workers.
  - Synthetic users have replica_count 1.
  - The hub contributes `2*(min(P,H)-1)` to the sync messages.
- Use numpy for H=50000; `np.lexsort` for the sort.
- Handle P larger than the number of edges, and H small (H=5000).
- README ≤150 words on why the vertex cut helps (draft in ta.md).

**A6. Scaling (1 mark).**
- Run P=8 with H in {1000, 10000, 50000}.
- Write `powergraph_scaling.csv` with columns `hub_degree,vertex_partition_imbalance,edge_partition_imbalance,replication_factor,gas_sync_messages`.
- Plot with matplotlib: x = hub_degree, two lines (vertex-partition imbalance and edge-partition imbalance), linear axes, labelled axes, title and legend. Save the PNG.
- The plotted values must equal the CSV values, so read the plotted numbers from the same list that is written to the CSV.
- `powergraph_sim.py` should write `powergraph_results.csv` for the given `--hub-degree` and also produce the scaling CSV and PNG (a `--scaling-hubs 1000 10000 50000` default argument), writing in `--output-dir`.
- The scaling uses `--workers`; keep P=8 as the default.

### 1.4 Run commands for 3A (from PDF §A7)

```bash
D=~/data/ml-100k
python partA/graph_stats.py --data-dir $D --output partA/output/graph_stats.csv
python partA/partition_messages.py --data-dir $D --workers 4 8 16 32 --message-bytes 16 --iterations 10 --output partA/output/partition_messages.csv
python partA/pagerank_local.py --data-dir $D --iterations 10 --damping 0.85 --output-dir partA/output
spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 \
  partA/pregel_pagerank.py --data-dir $D --iterations 10 --damping 0.85 --output partA/output/pregel_pagerank.csv
python partA/powergraph_sim.py --data-dir $D --workers 8 --hub-degree 50000 --output-dir partA/output
```

### 1.5 3A pitfalls

- Using Python `hash()` instead of `v mod P`: this is explicitly forbidden.
- Movie ID is `100000 + movie_id` everywhere, but `max_movie_id` and `original_id` use the raw ID.
- Hard-coded numbers (200000, 2625, 16, 10, P=8, H=50000). The TA will test with P=7, H=5000, iterations=4.
- Pregel and local off by one iteration.
- Sort order in the CSVs.
- The `--packages` JAR is downloaded by Spark at first run, so it needs internet once. Do not commit the JAR.

---

## 2. Assignment 3B: Neo4j and Recommendation (20 marks)

### 2.1 Deliverables checklist

```
A3B_<rollno>/
  README.md  requirements.txt  environment.txt  LLM_USAGE.md
  partB/
    load_neo4j.py  run_queries.py  recommend.py
    queries/ q1_liked_movies.cypher  q2_similar_users.cypher  q3_candidates.cypher  q4_genre_aware.cypher
    output/ db_counts.csv q1.csv q2.csv q3.csv q4.csv path_growth.csv
            q3_profile.png recommendations.csv evaluation.csv
```

`environment.txt` for 3B also includes `docker inspect bda-neo4j --format "{{.Config.Image}}"`. A3A and A3B must be separate ZIPs. The same README rules as 3A apply (7 sections).

README interpretation answers needed in 3B: Q3 PROFILE result row count plus two operators, the B5 table (≤120 words total), and B8 (≤220 words total). Drafts are in `ta.md`.

### 2.2 Tasks

**B1. Loader (3 marks).**
- Reads `u.user`, `u.item` (`encoding="ISO-8859-1"`), `u.genre`, `u1.base`. `u1.test` is never touched here.
- Uniqueness constraints on `User.id`, `Movie.id`, `Genre.id`, created **before** relationships: `CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE`.
- Load with `UNWIND $rows AS row MERGE ...` in batches of 1000, using `session.execute_write`, one transaction per batch. Not one per rating.
- Relationships:
  - `(:User)-[:RATED {rating, timestamp}]->(:Movie)`. Merge on the (user, movie) pair and `SET` the properties, so reruns do not duplicate.
  - `(:Movie)-[:IN_GENRE]->(:Genre)`, one per genre flag = 1 in `u.item`'s last 19 columns. Genre IDs come from `u.genre`; column 5+i corresponds to genre i.
- Node properties exactly as in the schema: Movie `{id, title}`, Genre `{id, name}`, User `{id}`. No extra properties such as age or occupation (the PDF says "exactly this property graph"). `u.user` must still be read, to create the User nodes.
- `--reset`: delete the existing graph (`MATCH (n) DETACH DELETE n` in batches, e.g. `CALL { ... } IN TRANSACTIONS OF 10000 ROWS`) and drop old constraints if you want a clean slate. Without `--reset`, preserve data and stay duplicate-safe.
- `db_counts.csv` (`metric,value`): `users,943`, `movies,1682`, `genres,19`, `rated_relationships,80000`, `in_genre_relationships,<computed>`. Compute these by querying the DB, not by counting the files.
- Verify duplicate-safety by running the loader twice without `--reset`.
- Flags: `--data-dir --uri --user --password --reset`. The `--user` here is the Neo4j username.
- The movie with title "unknown" (id 267) and the genre "unknown" (id 0) are real rows; keep them.

**B2. Parameters.** `target_user=1`, `like_threshold=4`, `topk=10`, `neighbors=20`. The Cypher files use `$target_user`, `$like_threshold`, `$topk`. Everything is deterministic: every query has a full tie-break `ORDER BY`.

**B3. Cypher Q1-Q4 (5 marks).** Draft queries (check each against the data):

```cypher
// q1_liked_movies.cypher
MATCH (:User {id:$target_user})-[r:RATED]->(m:Movie)
WHERE r.rating >= $like_threshold
RETURN m.id AS movie_id, m.title AS title, r.rating AS rating
ORDER BY rating DESC, movie_id ASC
LIMIT $topk

// q2_similar_users.cypher
MATCH (t:User {id:$target_user})-[a:RATED]->(m:Movie)<-[b:RATED]-(o:User)
WHERE a.rating >= $like_threshold AND b.rating >= $like_threshold AND o.id <> $target_user
RETURN o.id AS other_user_id, count(DISTINCT m) AS common_likes
ORDER BY common_likes DESC, other_user_id ASC
LIMIT $topk

// q3_candidates.cypher
MATCH (t:User {id:$target_user})-[a:RATED]->(ma:Movie)<-[b:RATED]-(x:User)-[c:RATED]->(mb:Movie)
WHERE a.rating >= $like_threshold AND b.rating >= $like_threshold AND c.rating >= $like_threshold
  AND x <> t
  AND NOT EXISTS { MATCH (t)-[:RATED]->(mb) }
RETURN mb.id AS movie_id, mb.title AS title, count(DISTINCT x) AS support
ORDER BY support DESC, movie_id ASC
LIMIT $topk

// q4_genre_aware.cypher
MATCH (t:User {id:$target_user})-[a:RATED]->(ma:Movie)<-[b:RATED]-(x:User)-[c:RATED]->(mb:Movie),
      (ma)-[:IN_GENRE]->(g:Genre)<-[:IN_GENRE]-(mb)
WHERE a.rating >= $like_threshold AND b.rating >= $like_threshold AND c.rating >= $like_threshold
  AND x <> t
  AND NOT EXISTS { MATCH (t)-[:RATED]->(mb) }
RETURN mb.id AS movie_id, mb.title AS title,
       count(DISTINCT x) AS support, count(DISTINCT g) AS shared_genres
ORDER BY support DESC, shared_genres DESC, movie_id ASC
LIMIT $topk
```

Notes and ambiguities:
- Q3 and Method A are the same quantity by definition: `support` equals `score_A`. This is a useful cross-check, and the TA may ask about it.
- `shared_genres` in Q4 is a count of distinct genres, because it is used for DESC sorting. The PDF says "DISTINCT matching genres across valid paths"; I read that as `count(DISTINCT g)`. State this interpretation in the README.
- Q4 differs from Q3 by "Candidate Movie B shares at least one genre with Movie A on a supporting path". Q4's `support` counts only supporters X whose path has a genre match, which is why it can be lower than Q3's support for the same movie.
- `LIMIT $topk` works with a parameter in Cypher. No literal 1, 4 or 10 in the files.
- Cypher relationship uniqueness is per pattern, but node repetition is allowed. In Q3, `ma` and `mb` can be the same movie only if `a`, `c` are different relationships to the same movie, which is impossible for one user. The `NOT EXISTS` clause removes `mb` that `t` has rated, which covers `mb = ma`.
- `run_queries.py`: executes the four `.cypher` files with parameters, writes `q1.csv`..`q4.csv` with `utf-8`, header, no index. Flags: `--uri --user --password --target-user --like-threshold --topk --output-dir`.

**B4. Path growth and PROFILE (3 marks).**
- For L = 1..4 count paths starting at the target user over `RATED` as an undirected traversal, with every relationship rating ≥ threshold:

```cypher
MATCH p = (:User {id:$target_user})-[:RATED*4]-(e)
WHERE all(r IN relationships(p) WHERE r.rating >= $like_threshold)
RETURN count(p) AS matched_paths, count(DISTINCT e) AS distinct_end_vertices
```

  Use a literal `*1`..`*4` per query (variable-length bounds cannot be parameters). Build the query string with the integer inserted and validated as an int; do not format any user input.
- Note on semantics: Cypher does not reuse a relationship within a path, but vertices can repeat. So L=2 includes `u - m - u'` with u' ≠ u as distinct relationships only. State this in the README.
- Timing protocol: 1 warm-up run and 5 measured runs, same driver, no Neo4j restart. Time with `time.perf_counter_ns()` around `session.run(...)` plus the full result consumption (`.data()` or `.consume()`), then take the median in ms.
- Output: `path_growth.csv` with exactly `path_length,matched_paths,distinct_end_vertices,median_ms`.
- Expect matched_paths to grow roughly multiplicatively with L while distinct_end_vertices saturates at the number of reachable vertices. Be ready to explain this.
- L=4 on a hub can be slow; test on the default user first.
- **Manual step.** Run `PROFILE <Q3 query>` in Neo4j Browser (http://localhost:7474) with `:param target_user => 1`, `:param like_threshold => 4`, `:param topk => 10`. Take a **readable** screenshot, saved as `q3_profile.png`. In the README, record the final result row count (10) and name two operators with large Rows or DB Hits (likely `Expand(All)` / `VarLengthExpand` / `Filter` and `NodeUniqueIndexSeek`, `NodeByLabelScan`). Use what the plan shows, not this guess.

**B5. Interactive vs global (1 mark).** A table in the README, ≤120 words total. Draft in ta.md.

**B6. Recommenders (5 marks).**
- `recommend.py` uses only `u1.base` (read via `--data-dir`).
- Method A: `Liked(u)`, `Supporters(u)`, `score_A(u,m) = #distinct supporters v who like m`, candidates exclude every movie in u's training rows (any rating). Rank by score DESC, movie_id ASC.
- Method B: `Jaccard(u,v) = |L(u)∩L(v)|/|L(u)∪L(v)|`. Discard zeros, take the top `--neighbors` by Jaccard DESC then user_id ASC. `score_B = Σ Jaccard(u,v)` over selected neighbors who like m. Same exclusion and tie-break.
- Do exact arithmetic for ties between floats. Use `fractions.Fraction`, or compare `(|∩|, |∪|)` pairs, to avoid floating-point tie errors in the neighbor sorting. Output the score as a float.
- Output `recommendations.csv`: `method,user_id,rank,movie_id,title,score`. Method labels: use `A` and `B` consistently (document them). Rank starts at 1.
- Defaults: users 1 50 100, `--like-threshold 4 --neighbors 20 --topk 10`. The TA will vary `--users`, `--neighbors` and `--topk`.
- Titles come from `u.item` (latin-1).
- Cross-check: score_A for user 1 should match Q3's `support` column.
- The `recommend.py` core functions (`recommend_a`, `recommend_b`) must not read `u1.test`. Keep the test-reading code in a separate function called only from the evaluation path.

**B7. Evaluation (2 marks).**
- For every user with ≥1 test movie having rating ≥ threshold (an "eligible" user), produce top-10 with Method A and Method B.
- `precision = |hits|/K`, `recall = |hits|/|RelevantTest|`. K is always 10 (not the number of recommendations returned).
- Output `evaluation.csv`: exactly two rows, columns `method,eligible_users,mean_precision_at_10,mean_recall_at_10,users_with_at_least_one_hit`.
- Users with no training likes get an empty list. They still count as eligible, with precision 0.
- Where it runs: either as part of `recommend.py` (with an evaluation flag or by default) or a function in it. The PDF does not name an evaluation script, so `recommend.py` must produce `evaluation.csv`. The PDF's example command has no flag for it; default behaviour: `recommend.py` writes both CSVs.
- Test file is read **after** the recommendations are produced, and only for `RelevantTest`. Do not use it for thresholds, neighbours, candidates or ranking.
- Performance: 943 users × all other users with sets is fine in pure Python (~900k set intersections ×2 methods). Precompute `liked[u]` and an inverted index `movie -> users who like it` so only users who share a liked movie are visited.

**B8. CF bridge (1 mark).** Four answers, ≤220 words total. Draft in ta.md.

### 2.3 Run commands for 3B

```bash
D=~/data/ml-100k
python partB/load_neo4j.py --data-dir $D --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --reset
python partB/run_queries.py --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --target-user 1 --like-threshold 4 --topk 10 --output-dir partB/output
python partB/recommend.py --data-dir $D --users 1 50 100 --like-threshold 4 --neighbors 20 --topk 10 --output-dir partB/output
```

`run_queries.py` also produces `path_growth.csv`, as no separate command is given for it. Document this in the README. The same script can write `db_counts.csv` via the loader; the loader writes it.

### 2.4 3B pitfalls

- Doing one transaction per rating (explicit deduction).
- Leaving ties to Neo4j's default order.
- Hard-coded 1, 4 or 10 in `.cypher` files.
- Forgetting that rated movies (any rating) are never candidates; "disliked" ones still count as rated.
- Reading `u.item` as UTF-8 (it fails: use latin-1).
- Leakage of `u1.test` into recommender code, which costs all 2 marks of B7.
- Float comparison for Jaccard ties.
- `--user` conflict (Neo4j user vs target user); see §0.3.

---

## 3. Cross-cutting deliverables

1. `requirements.txt` with exactly six lines (the same text in both ZIPs).
2. `environment.txt`:
   ```bash
   { python --version; java -version 2>&1; pip show networkx pyspark graphframes-py neo4j pandas matplotlib; docker --version; } > environment.txt 2>&1
   docker inspect bda-neo4j --format "{{.Config.Image}}" >> environment.txt   # 3B only
   ```
3. `LLM_USAGE.md` (both ZIPs): LLM names; 3-5 prompts that mattered; one example where the LLM was wrong or incompatible with the pinned versions; how it was detected and fixed; one concept that became clearer. **Write this from what actually happened in your own sessions.** It cannot be generated in advance.
4. README: name and roll number, hardware, versions, MD5, commands, answers, limitations.
5. Before zipping, delete `.venv`, `__pycache__`, and any data. Check with `unzip -l`.
6. Re-run every command from a clean clone of the ZIP before submission, so the CSVs are reproducible.

## 4. Suggested order of work

1. Environment: Python 3.14.10, Java 21, venv, dataset and MD5, Docker pull. Do this first because the versions can fail.
2. 3A: A1 → A2 → A3 → A5/A6 (pure Python), then A4 (Pregel) last because it carries the most API risk.
3. 3B: load → q1-q4 → path growth → PROFILE screenshot → recommenders → evaluation.
4. READMEs, environment.txt, LLM_USAGE.md.
5. Demo rehearsal with `ta.md`: run each program with non-default arguments.
6. Final: unzip into a fresh folder and rerun.

## 5. Open questions to settle

- `replication_factor` denominator ("original vertices"). I assume all HUB-GRAPH vertices. Confirm with the TA or document.
- `--user` for the target user in `run_queries.py` (see §0.3).
- Where `path_growth.csv` and `evaluation.csv` are produced (no explicit command in the PDF). I assume `run_queries.py` and `recommend.py`.
- Label for `method` (`A`/`B` or longer names).
- `l1_change` at iteration 0.
