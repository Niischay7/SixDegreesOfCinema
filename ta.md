# TA demo prep: likely questions, answers, and live changes

Use `plan.md` for how to build things. This file is for the demo. Numbers marked **≈** are estimates from my own reasoning, not run results. Replace them with your real outputs before the demo. The PDF says the TA may "ask for a small parameter change and ask the student to predict the effect before rerunning", so each change below has a prediction.

Shell setup for all commands:
```bash
source .venv/bin/activate
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
D=~/data/ml-100k
```

---

# PART 1: Assignment 3A

## 1.1 Conceptual Q&A

**Q. What is the logical graph and what is the execution graph?**
G_L is the undirected bipartite User-Movie graph with one edge per rating row (100,000 edges, 2,625 vertices). G_D is the directed graph used for PageRank: each rating `{u,m}` becomes `u->m` and `m->u`, so 200,000 edges. PageRank needs direction because a message flows along each directed edge.

**Q. How do you map IDs?**
User vertex ID = `user_id` (1..943). Movie vertex ID = `100000 + movie_id`, so movie 50 is vertex 100050. The offset avoids a clash between user and movie IDs. In `graph_stats.csv` and in `original_id`, I report the raw movie ID, not +100000.

**Q. Why `v mod P` and not Python `hash()`?**
Python's `hash()` of an int is the int itself, but string hashing is salted per process (`PYTHONHASHSEED`), and `hash()` is not a stable contract across runs or languages. `v mod P` is deterministic, so everyone gets the same partition and the same counts.

**Q. What counts as a remote message?**
A directed edge `src->dst` with `owner(src,P) != owner(dst,P)`. Local + remote always equals 200,000.

**Q. Why does remote fraction rise with P?**
With a random-looking assignment, an edge is local with probability about 1/P, so the remote fraction is about `(P-1)/P`: ≈0.75 for P=4, ≈0.875 for P=8, ≈0.94 for P=16, ≈0.97 for P=32. The graph is bipartite with ID structure (movies are 100000+m), so the actual numbers differ slightly. Report your CSV values.

**Q. (README, ≤120 words) Why can communication matter even if the code runs on one laptop?**
> The program models a distributed run: each logical worker owns a vertex slice, and every edge crossing workers would be a serialised network message in a real cluster. PageRank sends one message per directed edge per iteration, so with P=8 most of the 200,000 messages are remote, and the bytes repeat for every iteration. Network bandwidth and latency are orders of magnitude worse than memory access, and each iteration ends with a synchronisation barrier. So on a cluster, communication volume, not arithmetic, usually dominates runtime. Counting remote messages on one laptop shows how partitioning will affect cost before you deploy.

(About 105 words.)

**Q. Explain your PageRank implementation.**
State: one rank per vertex, initial `1/N`. Each iteration, every directed edge `u->v` sends `PR_t(u)/outdeg(u)` to `v`. Each vertex sums what it received and sets `PR_{t+1}(v) = (1-d)/N + d*sum`. It runs exactly 10 iterations with no convergence stop. `rank_sum` stays 1 because G_D has no dangling vertices (every vertex has out-degree ≥ 1) so no mass leaks.

**Q. Why does the rank sum stay at 1?**
Each vertex sends out all of its rank (`outdeg` messages of `PR/outdeg`), so the sum of messages is the sum of ranks. Then `Σ PR_{t+1} = N*(1-d)/N + d*ΣPR_t = (1-d) + d = 1` when ΣPR_t = 1.

**Q. Why do the top PageRank vertices look like they do?**
The graph is undirected-equivalent (both directions), so PageRank roughly follows degree. Expect the highest ranks to go to the most-rated movies (e.g. movie 50, vertex 100050) and the heaviest users (user 405). Check your CSV.

**Q. What does `l1_change` mean?**
`Σ_v |PR_t(v) - PR_{t-1}(v)|`. It should shrink over iterations. At iteration 0 there is no previous vector; I wrote 0.0 there.

**Q. Why must you not use `networkx.pagerank`?**
The assignment is about the message-passing steps, so we implement them ourselves. (I may use networkx only as a private sanity check, never in the graded script.)

**Q. (README, ≤180 words) Map the Pregel program to Pregel concepts.**
Fill in real line numbers from your final `pregel_pagerank.py`:
> - **Vertex state:** the `rank` column added by `withVertexColumn("rank", ...)` (initial `1/N`, line L1); `outdeg` is a static helper column (line L2).
> - **Message generation:** `sendMsgToDst(Pregel.src("rank") / Pregel.src("outdeg"))` (line L3): each edge sends the source's rank divided by its out-degree to the destination.
> - **Message aggregation:** `aggMsgs(F.sum(Pregel.msg()))` (line L4) adds all messages arriving at a vertex.
> - **Vertex update:** the update expression `(1-d)/N + d*coalesce(Pregel.msg(), 0)` (line L5) gives the new rank.
> - **Superstep:** one round of send, aggregate, update; the loop runs `setMaxIter(T)` times (line L6). There is no early stopping, so exactly T supersteps occur.

(About 100 words before the line numbers; the limit is 180.)

**Q. Why can Pregel PageRank differ slightly from the local version?**
Floating-point summation order differs, because Spark sums partial aggregates in a different order. The difference should be around 1e-15 to 1e-12, far below the 1e-8 tolerance. A large difference means an off-by-one iteration count or a wrong update formula.

**Q. What is a superstep, and what does Pregel's barrier do?**
In a superstep every active vertex (a) receives messages sent in the previous superstep, (b) updates its state, (c) sends new messages. A global barrier separates supersteps, so no vertex starts the next round until all have finished. This is the synchronisation cost the 3A message counts relate to.

**Q. Why is `graph.pageRank()` not acceptable?**
The task requires the Pregel API, to show the message and update structure explicitly.

**Q. Why does a hub cause load imbalance in a vertex-partitioned system (Pregel)?**
A vertex and all its adjacency entries live on one worker. A hub with degree H puts H units of work on its owner, while the others have an average of `2|E|/P`. Every superstep waits for the slowest worker, so the hub's owner sets the pace.

**Q. How does a vertex cut (PowerGraph) fix it?**
It partitions edges, not vertices. The hub's edges are spread over all P workers, so each worker does about `H/P` of the hub's work. A vertex whose edges are on several workers is replicated on each of them. Each GAS iteration then needs one mirror-to-master message (gather partial results) and one master-to-mirror message (scatter the new value) per non-master replica.

**Q. (README, ≤150 words) Why can a vertex cut improve hub processing even with replicas and sync messages?**
> With vertex partitioning, the worker that owns the hub must process all H of its adjacency entries by itself, so it becomes the straggler and every superstep waits for it. A vertex cut splits the hub's H edges over all workers, so edge work is almost perfectly balanced (imbalance ≈ 1) and the hub's gather and apply work runs in parallel. The price is replicas of the hub on up to P workers, and 2 × (replicas − 1) synchronisation messages per iteration. That cost is bounded by P, while the work removed from the hub's owner grows with H. Low-degree vertices (such as the degree-1 synthetic users) are not replicated, so the extra communication stays small.

(About 125 words.)

**Q. What is the replication factor, and why is it a cost?**
`Σ replica_count(v) / number of vertices`. Value 1 means no vertex is split. Higher means more copies to keep in sync, more memory and more synchronisation traffic. State your denominator: I use all vertices in HUB-GRAPH (2625 + 1 + H).

**Q. Why is the hub replicated on exactly `min(P,H)` workers?**
The hub edges are `(200000, 300000+i)`. Their `(min,max)` pairs sort after all original edges, whose min endpoint is a user ID ≤ 943, so the hub's edges get consecutive edge IDs. With `edge_id mod P`, any P consecutive IDs hit all P workers, so the hub has replicas on all P workers if H ≥ P.

**Q. Why do you not compare raw work totals between the two partitions?**
Vertex partition work counts adjacency entries (2 per logical edge), edge partition work counts edges (1 per logical edge). Units differ, so compare the imbalance ratios, the hub concentration and the sync messages instead.

**Q. What do the numbers look like for H=50000, P=8?**
Total vertex work = 2 × 150,000 = 300,000, mean 37,500. The hub's owner (worker 0, since 200000 mod 8 = 0) holds the hub's 50,000 plus its share of the others: max work 79,837, imbalance **2.129**. Edge work is 150,000 / 8 = 18,750 on every worker, so the edge imbalance is 1.0. Hub replica count 8, replication factor 1.292, GAS sync messages 30,738.

**Q. What happens to the imbalance as H grows?**
Vertex imbalance grows towards P/2 (the hub contributes about half of total work, because total = 2(E+H)), and it flattens there: 1.10 → 1.27 → 2.13 for H = 1000, 10000, 50000. Edge imbalance stays at 1.0. The sync messages stay at 30,738 and the replication factor falls (5.24 → 2.22 → 1.29), because the synthetic users are single-replica vertices. So the vertex-cut benefit grows with skew while the hub's own sync cost stays fixed at `2(P-1)` = 14.

**Q. Why is the plot linear? Would a log scale be fine?**
Linear is the default expectation. A log scale is allowed if clearly labelled, but I used linear axes so the values are easy to compare.

## 1.2 Live changes the TA may ask for (3A)

| Request | Command | What to expect / check |
|---|---|---|
| Partition with P=7 | `python partA/partition_messages.py --data-dir $D --workers 7 --message-bytes 16 --iterations 10 --output /tmp/pm7.csv` | One row; `local+remote = 200000`; `remote_bytes_per_iteration = remote*16`; `remote_bytes_for_10_iterations = ×10`. Remote fraction ≈ 6/7 ≈ 0.86. |
| Different message size / iterations | `--message-bytes 32 --iterations 5` | Bytes double; the "10" column now means 5 iterations (column name stays). |
| Several P values | `--workers 2 3 5 64` | One row per P. P=1 gives remote=0. |
| Fewer PageRank iterations | `python partA/pagerank_local.py --data-dir $D --iterations 4 --damping 0.85 --output-dir /tmp/pr4` | `pagerank_trace.csv` has 5 rows (iter 0..4); every `rank_sum` within 1e-9 of 1. |
| Different damping | `--damping 0.5` | Ranks flatten (closer to uniform); `rank_sum` still 1. |
| Pregel with 3-5 iterations | `spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 partA/pregel_pagerank.py --data-dir $D --iterations 4 --damping 0.85 --output /tmp/pr4/pregel_pagerank.csv` | `pagerank_compare.csv`: `iterations=4`, `max_abs_difference ≤ 1e-8`. This works because the script recomputes the local result for the same T. |
| Different hub degree | `python partA/powergraph_sim.py --data-dir $D --workers 8 --hub-degree 5000 --output-dir /tmp/pg5k` | See the table below. |
| Different workers | `--workers 7 --hub-degree 50000` | Hub owner = `200000 % 7 = 3` (200000 = 7×28571 + 3). Hub replica count 7. |
| Tiny hub (edge case) | `--hub-degree 4 --workers 8` | `hub_replica_count = 4` (min(P,H)), not 8. |

Predictions for `powergraph_sim.py` changes (P=8):

| Change | vertex imbalance | edge imbalance | hub replicas | sync messages |
|---|---|---|---|---|
| H=1000 (P=8) | 1.10 | 1.0 | 8 | 30,738; replication factor 5.24 |
| H=10000 (P=8) | 1.27 | 1.0 | 8 | 30,738; replication factor 2.22 |
| H=50000 (P=8) | 2.13 | 1.0 | 8 | 30,738; replication factor 1.29 |
| H=5000, P=7 | 1.13 | 1.0 | 7 | 26,650; hub owner = 3 |
| P=16, H=50000 | higher than for P=8 (mean halves, hub unchanged; limit P/2) | ≈1.0 | 16 | hub part = 2×15 = 30 |

(Rows for P=8 and P=7 are measured from my runs.) `gas_sync_messages` does **not** change with H once H ≥ P. Only the hub's replica count (min(P,H)) is affected by H, and each added synthetic user is a degree-1 vertex with one replica, contributing nothing. The replication factor, however, **falls** as H grows, since it is averaged over more single-replica vertices.

The hub's part of the sync messages is always `2(min(P,H)-1)`. The rest comes from original users and movies that have edges on several workers, which is why `gas_sync_messages` is far larger than the hub's part. Say that if asked.

How to verify numbers independently (give the TA this one-liner if they want a check):
```bash
python - <<'EOF'
import pandas as pd
r = pd.read_csv("/tmp/pg5k/powergraph_results.csv").iloc[0]
assert abs(r.vertex_partition_imbalance - r.vertex_partition_max_work/r.vertex_partition_mean_work) < 1e-12
assert abs(r.edge_partition_imbalance - r.edge_partition_max_work/r.edge_partition_mean_work) < 1e-12
print(r.to_dict())
EOF
```

---

# PART 2: Assignment 3B

## 2.1 Conceptual Q&A

**Q. What is the graph model in Neo4j?**
`(:User {id})-[:RATED {rating, timestamp}]->(:Movie {id, title})-[:IN_GENRE]->(:Genre {id, name})`. Only `u1.base` (80,000 ratings) is loaded. 943 users, 1,682 movies, 19 genres.

**Q. How is the loader idempotent?**
Uniqueness constraints on the three node IDs, and `MERGE` for nodes and relationships. `RATED` is merged on the (user, movie) pair and its properties are set, so rerunning does not create duplicates. Proof: run it twice without `--reset` and compare the counts.

**Q. Why `UNWIND` with batches?**
One transaction per rating means 80,000 network round trips and 80,000 commits. `UNWIND $rows` sends 1,000 rows in one parameterised query and one transaction, which is far faster, and the query plan is cached because the text does not change.

**Q. Why constraints before loading relationships?**
A uniqueness constraint creates an index, so every `MERGE (u:User {id: ...})` is an index seek instead of a label scan. It also stops duplicate nodes.

**Q. Why latin-1 for u.item?**
The file contains non-UTF-8 bytes in titles (accented characters). UTF-8 decoding raises an error or corrupts the titles.

**Q. How do you create IN_GENRE edges?**
`u.item` has 5 leading columns (id, title, release date, video release date, URL), then 19 flags. Flag `i` corresponds to genre ID `i` in `u.genre`. I create one `IN_GENRE` relationship for every flag equal to 1, and the count is computed from the database.

**Q. Why is `u1.test` forbidden when building the graph?**
It would leak held-out ratings into the neighbours and scores, which inflates evaluation. Only `u1.base` is used until the evaluation step.

**Q. Explain Q1-Q4.**
- Q1: one hop. The user's liked movies, sorted by rating DESC, then movie_id ASC.
- Q2: two hops, `target -> liked movie <- other user`. `common_likes` counts the distinct movies liked by both.
- Q3: three hops, `target -> liked A <- X -> liked B`, where B is not rated by the target at all (any rating). `support` counts the distinct X.
- Q4: Q3 plus a genre condition: `A` and `B` must share a genre. `shared_genres` counts the distinct shared genres. Sorted by support, then shared_genres, then movie_id.

**Q. Why `count(DISTINCT x)` and not `count(*)`?**
Several paths can reach the same B through the same X (via different A's). `count(*)` would count paths and would over-weight users who share many movies with the target. The definition asks for distinct supporters.

**Q. Why does Q4's support differ from Q3's for the same movie?**
Q4 only keeps supporting paths where B shares a genre with A. Supporters whose paths have no genre match drop out, so `support_Q4 ≤ support_Q3`.

**Q. How are ties handled?**
Every query ends with a full `ORDER BY` including the unique ID as the last key, and `LIMIT $topk` comes after it. Neo4j's default order is never relied on.

**Q. Why are the parameters not hard-coded?**
The TA may change the user, threshold or topk. The queries use `$target_user`, `$like_threshold`, `$topk`.

**Q. Why is the Q3 candidate filter `NOT EXISTS` and not "rating < 4"?**
The task says a candidate must not appear in any `RATED` relationship from the target, regardless of rating. A movie the target rated 2 has already been seen, so it is excluded too.

**Q. What is the relationship between Q3 and Method A?**
They compute the same thing. `score_A(u,m)` is the number of distinct other users who like m and also like at least one movie that u likes. That is exactly Q3's `support`. So the top-10 of Method A for user 1 should match `q3.csv` (same IDs, same order, same score).

**Q. Explain the path-growth experiment and what you saw.**
Paths of exact length L from the target user, going in either direction over RATED edges, with all ratings ≥ threshold. `matched_paths` is the number of paths (`count(p)`), `distinct_end_vertices` the number of distinct endpoints. matched_paths grows roughly multiplicatively with each hop (high-degree movies and users fan out), while distinct endpoints saturate because the graph has only 2,625 vertices. The time grows with the number of paths enumerated, not the number of distinct endpoints. That shows why path enumeration is costly at depth 3-4 and why you use `DISTINCT` and limits. Measured for user 1, threshold 4: L=1: 84 paths / 84 ends / 22.9 ms; L=2: 8,625 / 856 / 70.6 ms; L=3: 734,937 / 1,401 / 588.6 ms; L=4: 70,572,032 / 942 / 57,750 ms. Each hop multiplies the path count by about 100, while distinct ends stay under 2,625. At L=4 the query takes about a minute.

**Q. Which paths does Cypher count, given vertices can repeat?**
Cypher guarantees a relationship is used at most once within a path, but vertices may repeat. So `u - m - u` through the same RATED edge is excluded, but `u - m1 - u2 - m1`-style revisits that use distinct edges are allowed. L=3 and L=4 therefore include walks that return to earlier vertices through different edges.

**Q. What is the timing protocol?**
One warm-up run, then 5 measured runs on the same instance with no restart, each timed with `time.perf_counter_ns()` including result consumption. The reported value is the median in ms. Warm-up fills Neo4j's page cache and query plan cache. The median is robust to a single slow outlier.

**Q. Explain the Q3 PROFILE.**
Measured plan for user 1 (total DB hits 71,724,523): `NodeUniqueIndexSeek` (1 row) → `Expand(All)` (135) → `Filter` (84) → `Expand(All)` (12,489) → `Filter` (8,625) → `Expand(All)` (1,300,696 rows, 1,316,391 DB hits) → `Filter` (734,937 rows, 2,027,008 DB hits) → `AntiSemiApply` (551,672 rows out) whose right branch `Expand(Into) (t)-[:RATED]->(mb)` runs 734,937 times and costs **67,243,659 DB hits (~94% of the total)** → `CacheProperties` (1,103,344 DB hits) → `EagerAggregation` (1,266 rows) → `Top` → `ProduceResults` (10 rows). The two operators to name are `Expand(Into)` (DB hits) and the third-hop `Expand(All)`/`Filter` (Rows). Typical shape: a `NodeUniqueIndexSeek` on `User {id}` (1 row), an `Expand(All)` to the target's rated movies, a `Filter` on `rating >= $like_threshold`, then a second `Expand(All)` to the other users (rows jump), a third `Expand(All)` to their rated movies (rows jump most), a `Filter`/anti-semi-apply for `NOT EXISTS`, then `EagerAggregation` (distinct count per movie), `Top` (sorted limit) and `ProduceResults` with 10 rows. Name the two operators with the largest Rows/DB Hits in your own plan, normally the second and third expansions, because they multiply the paths. The final row count is `topk` (10).

**Q. (B5) Interactive query vs global PageRank. README table, ≤120 words total.**

| Property | Q3 interactive recommendation query | Global PageRank |
|---|---|---|
| Starting scope | One target user | All vertices |
| Graph portion touched | Local 3-hop neighbourhood of that user | Entire graph, every edge, every iteration |
| Iterative global synchronization? | No; a single traversal | Yes; repeated rounds with a barrier until a fixed count or convergence |
| Natural system | Graph database (Neo4j, index-based traversal) | Batch graph-parallel engine (Pregel / GraphX / PowerGraph) |
| Typical use | Low-latency online recommendation for one user | Offline ranking or analytics over the whole graph |

(About 80 words.)

**Q. Method A vs Method B?**
A gives every supporter the same vote: score = number of supporters who like m. B weights each vote by Jaccard similarity and only uses the top `neighbors` users. B is a simple similarity-weighted neighbourhood method; A is unweighted and uses all supporters.

**Q. Why must candidates exclude all training-rated movies?**
Recommending a movie the user has already rated, even with a low rating, is useless. It also would give a false hit rate during evaluation.

**Q. How do you handle Jaccard ties?**
Sort by Jaccard DESC, then user_id ASC. To avoid floating-point surprises I compare `|∩|/|∪|` exactly (fractions or integer cross-multiplication) and convert to float only for output.

**Q. How is evaluation done and why is there no leakage?**
All recommendations are produced from `u1.base` only. Afterwards, `u1.test` is read to get `RelevantTest(u)` (test ratings ≥ threshold). `hits = TopK ∩ RelevantTest`, `Precision@10 = |hits|/10`, `Recall@10 = |hits|/|RelevantTest|`, averaged over users with at least one relevant test movie. The test file is not used for neighbours, thresholds, candidates, similarity or ranking.

**Q. Why is the denominator K=10 even if fewer than 10 are returned?**
The definition fixes `Precision@K = |hits|/K`. A user with only 6 candidates is penalised, which is correct.

**Q. Expected quality?**
Measured (456 eligible users): Method A precision@10 = 0.247, recall@10 = 0.135, 376 users with a hit; Method B precision@10 = 0.355, recall@10 = 0.209, 406 users with a hit. B wins because similarity weighting and the 20-neighbour cut-off drop weak neighbours that A counts equally, and popularity-driven candidates are down-weighted. Do not tune on the test set.

**Q. (B8, ≤220 words) CF bridge.**
> 1. A neighbour is another user whose liked-movie set overlaps with the target's; they are among the target's top-k most similar users by Jaccard, so their tastes stand in for the target's.
> 2. Similarity measures how much two users' tastes agree. A user at 0.8 shares most of the target's likes, so their other likes are more likely to be liked by the target than those of a user at 0.1, who overlaps only slightly. Weighting by similarity lets reliable neighbours count more and weak ones count less.
> 3. Thresholding discards the rating's size: a 4 and a 5 become identical, a 3 and a 1 become identical, and "disliked" is mixed with "unseen". It also loses a user's own rating scale (a harsh or generous rater) and any ordering among liked movies.
> 4. Use the neighbours' actual ratings: predict `r̂(u,i) = r̄_u + Σ_v sim(u,v)·(r_vi − r̄_v) / Σ_v |sim(u,v)|`, summing over neighbours v who rated item i. This centres each neighbour's rating on their own average, weights it by similarity and adds the target's own mean.

(About 190 words.)

**Q. Why does the assignment stop before full collaborative filtering?**
The Jaccard-weighted method is a binary user-user neighbourhood recommender. Full CF (next lecture) uses explicit rating values, mean-centring, and item-item or matrix-factorisation methods to predict numeric ratings.

## 2.2 Live changes the TA may ask for (3B)

| Request | Command | What to expect / check |
|---|---|---|
| Reset and reload | `python partB/load_neo4j.py --data-dir $D --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --reset` | `db_counts.csv`: 943, 1682, 19, 80000, in_genre = computed. |
| Duplicate safety | Run the same command **without** `--reset` twice | Counts unchanged. |
| Different target user | `python partB/run_queries.py --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --target-user 50 --like-threshold 4 --topk 10 --output-dir /tmp/q50` | New q1..q4 CSVs; target excluded in q2; no movie that user 50 rated appears in q3/q4. |
| Threshold 5 | `--like-threshold 5` | Fewer liked movies, so smaller supports. Q1 shows only 5-star movies; q3 excludes everything user rated, including the 1-4 star movies. |
| Smaller topk | `--topk 5` | Each CSV has at most 5 rows and equals the first 5 rows of the topk=10 file (since the ordering is deterministic). |
| Recommender for other users | `python partB/recommend.py --data-dir $D --users 7 200 --like-threshold 4 --neighbors 5 --topk 5 --output-dir /tmp/rec` | 2 users × 2 methods × 5 rows = 20 rows. |
| Neighbours change | `--neighbors 5` vs `--neighbors 50` | Method A is unchanged (it does not use `neighbors`); Method B changes. |
| Threshold 5 for recommend | `--like-threshold 5` | Liked sets shrink; some users have no neighbours, so they get an empty list. |

Verification queries (run in Neo4j Browser or `cypher-shell`; replace 1 with the user):

```cypher
// Counts and duplicates
MATCH (u:User) RETURN count(u);
MATCH (m:Movie) RETURN count(m);
MATCH (g:Genre) RETURN count(g);
MATCH ()-[r:RATED]->() RETURN count(r);
MATCH (u:User)-[r:RATED]->(m:Movie) WITH u,m,count(r) AS c WHERE c>1 RETURN count(*);   // must be 0
MATCH (m:Movie)-[r:IN_GENRE]->(g:Genre) WITH m,g,count(r) AS c WHERE c>1 RETURN count(*); // must be 0

// No candidate was rated by the target (should return 0 rows)
// Take the movie_ids in q3.csv and run:
MATCH (:User {id:1})-[:RATED]->(m:Movie) WHERE m.id IN [/* ids from q3.csv */] RETURN m.id;
```

Python check that all recommended movies are unseen:
```bash
python - <<'EOF'
import pandas as pd
base = pd.read_csv("/Users/niischay/data/ml-100k/u1.base", sep="\t", header=None, names=["u","m","r","t"])
rec = pd.read_csv("/tmp/rec/recommendations.csv")
seen = set(zip(base.u, base.m))
bad = [(u,m) for u,m in zip(rec.user_id, rec.movie_id) if (u,m) in seen]
print("rated-but-recommended:", bad)   # must be []
EOF
```

Check that Method A equals Q3 for user 1:
```bash
python - <<'EOF'
import pandas as pd
q3 = pd.read_csv("partB/output/q3.csv")
a = pd.read_csv("partB/output/recommendations.csv").query("method=='A' and user_id==1")
print((q3.movie_id.values == a.movie_id.values).all(), (q3.support.values == a.score.values).all())
EOF
```

Leakage check the TA may do: `grep -n "u1.test" partB/*.py`. It must appear only in the evaluation function, which runs after recommendations are produced.

## 2.3 Common "what if" questions

**Q. What if a user in the test set has no training likes?**
Method A and B return an empty list. The user is still eligible if they have relevant test movies, and their precision and recall are 0.

**Q. What if the threshold is 5?**
`Liked` sets are smaller. Fewer overlaps, so fewer supporters, lower supports, and some users have no neighbours. All "rated movies are excluded" rules still apply to every rating, not only 5-star.

**Q. What if `neighbors` is larger than the number of users with nonzero Jaccard?**
Take all of them; there is no padding.

**Q. Why is q2 `common_likes` ≥ 1 for every row?**
Only users sharing at least one liked movie appear in the pattern, so zero-overlap users never match.

**Q. Why can path counts be so much larger than distinct end vertices?**
Many different paths end at the same vertex, since popular movies and active users are reached by thousands of routes. `count(p)` counts routes, `count(DISTINCT end)` counts vertices.

**Q. Why use Neo4j for Q3 instead of Pregel/PageRank-style processing?**
Q3 starts from one vertex and only touches its small neighbourhood, so index-based traversal answers it in milliseconds. A global engine would process the whole graph and pay iteration barriers for nothing. The reverse holds for PageRank, which needs all vertices and many rounds.

---

# PART 3: Submission and process questions

**Q. Are the dataset files in the ZIP?** No. Code takes `--data-dir`. Check with `unzip -l A3A_<rollno>.zip | grep -i -E "u\.|ml-100k"`. It must print nothing.

**Q. Which versions did you use?** See `environment.txt` and README. Required: Python 3.14.10, NetworkX 3.7, PySpark 4.2.0, graphframes-py 0.12.3 (JVM `graphframes-spark4_2.13:0.12.3`), Java 21, Neo4j `neo4j:2026.10.1`, neo4j driver 6.4.1, pandas 3.1.0, matplotlib 3.11.2.

**Q. Show the LLM usage.** Open `LLM_USAGE.md`. Have your own answers ready for: which tools; which prompts changed the code; one wrong or incompatible LLM suggestion (for example a PySpark 4 or GraphFrames API name that did not exist, a Pregel iteration-count off-by-one, or a non-deterministic tie order), how you found it, and what you changed; and one concept that became clearer. **Use real examples from your own work.**

**Q. Change something small and predict the output.** See §1.2 and §2.2. Always state the prediction first, then run it.

**Q. How can you prove the outputs are reproducible?** Every file in `output/` is produced by a command listed in the README. Delete `output/`, rerun the commands, and compare with `diff`. The PageRank files and the hub files should be byte-identical except for float noise in Pregel.
