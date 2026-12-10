# Assignment 3B: Interactive Graph Queries and Recommendation

## 1. Student
Name: Niischay Khade   Roll number: 2023352

## 2. Hardware
macOS 26.5.1 (Darwin 25.5.0), Apple M5, 10 logical CPUs, 16 GB RAM.

## 3. Versions
```
Python 3.14.7
openjdk version "21.0.13.0.3" 2026-10-24
OpenJDK Runtime Environment Homebrew (build 21.0.13.0.3)
OpenJDK 64-Bit Server VM Homebrew (build 21.0.13.0.3, mixed mode, sharing)

graphframes-py==0.12.3
matplotlib==3.11.2
neo4j==6.4.1
networkx==3.7
pandas==3.1.0
pyspark==4.2.0
```
Docker 29.6.2; Neo4j image `neo4j:2026.10.1` (see environment.txt).

## 4. Dataset
Pass the extracted archive with `--data-dir` (nothing is bundled). Archive MD5 `0e33842e24a9c977be4e0107933c0723` (matches). Counts: u1.base 80,000; u1.test 20,000; u.item 1,682; u.user 943; u.genre 19 genres. Loaded graph: 943 User, 1682 Movie, 19 Genre, 80,000 RATED, 2,893 IN_GENRE.

## 5. Commands
```
docker volume create bda-neo4j-data
docker run -d --name bda-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/bdaGraph2026 -v bda-neo4j-data:/data neo4j:2026.10.1
D=<PATH_TO_ml-100k>
python partB/load_neo4j.py --data-dir $D --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --reset       # db_counts.csv
python partB/run_queries.py --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --target-user 1 --like-threshold 4 --topk 10 --output-dir partB/output   # q1-q4.csv, path_growth.csv
python partB/recommend.py --data-dir $D --users 1 50 100 --like-threshold 4 --neighbors 20 --topk 10 --output-dir partB/output   # recommendations.csv, evaluation.csv
```
`q3_profile.png` is a Neo4j Browser screenshot of `PROFILE` on `q3_candidates.cypher` (params: target_user=1, like_threshold=4, topk=10).

## 6. Results and interpretation

### Path growth (target user 1, ratings >= 4, median of 5 runs after 1 warm-up)
```
path_length,matched_paths,distinct_end_vertices,median_ms
1,84,84,22.878
2,8625,856,70.613
3,734937,1401,588.619
4,70572032,942,57750.019
```
matched_paths grows about 100x per extra hop (84 -> 8,625 -> 734,937 -> 70.6M) while distinct end vertices saturate (at most 2,625 vertices exist), and time follows the number of enumerated paths, not distinct endpoints. Cypher never reuses a relationship within a path, but vertices can repeat.

### Q3 PROFILE
Final result row count: 10 (topk). Total database accesses: 71,724,523. Two operators account for most of the work:
- `Expand(Into)` (id 5, inside `AntiSemiApply`): the `NOT EXISTS { (t)-[:RATED]->(mb) }` check runs once for each of the 734,937 candidate paths and costs 67,243,659 DB hits (about 94% of the total), although it returns 0 rows.
- `Expand(All)` (id 8, `(x)-[c:RATED]->(mb)`): the third hop produces 1,300,696 rows with 1,316,391 DB hits, and the `Filter` above it (rating >= threshold, not the same relationship) keeps 734,937 rows at 2,027,008 DB hits.

`CacheProperties` (551,672 rows, 1,103,344 DB hits) is also visible. `EagerAggregation` then reduces 551,672 rows to 1,266 candidate movies, and `Top` returns 10.

### B5: interactive vs global
| Property | Q3 interactive recommendation query | Global PageRank |
|---|---|---|
| Starting scope | One target user | All vertices |
| Graph portion touched | Neighbourhood reachable in 3 hops from that user | Whole graph, every edge, every iteration |
| Iterative global synchronization? | No; one traversal | Yes; barrier after every iteration |
| Natural system | Graph database (Neo4j, index seek + expand) | Graph-parallel batch engine (Pregel/GraphX/PowerGraph) |
| Typical use | Low-latency per-user recommendation | Offline global ranking/analytics |

### B7: evaluation (K=10, like_threshold=4, neighbors=20)
```
method,eligible_users,mean_precision_at_10,mean_recall_at_10,users_with_at_least_one_hit
A,456,0.24714912280701756,0.13467427979983213,376
B,456,0.35526315789473684,0.20883387833324574,406
```
Method B (Jaccard-weighted) beats Method A on all metrics. Method A for user 1 equals Q3's support column exactly (checked).

### B8: bridge to collaborative filtering
1. A neighbour in Method B is another user whose liked-movie set overlaps the target's; among the top 20 most similar users, their likes stand in for the target's taste.
2. A user at Jaccard 0.8 shares most of the target's likes, so their other likes are more likely to be liked by the target than those of a user at 0.1, who overlaps only slightly; weighting lets reliable neighbours count more.
3. Thresholding discards the rating's size: a 4 and a 5 become identical, a 1 and a 3 become identical, "disliked" is mixed with "unseen", and each user's rating scale (harsh or generous) is lost.
4. Use neighbours' actual ratings: r_hat(u,i) = mean_u + sum_v sim(u,v) * (r_vi - mean_v) / sum_v |sim(u,v)|, over neighbours v who rated item i.

## 7. Known limitations and deviations
- Python 3.14.6 was used instead of 3.14.10 (the version available on this machine). Java is not needed for 3B.
- B2 says the target user "must be accepted as --user", but the B3 command also uses `--user neo4j` for the Neo4j username. In `run_queries.py`, `--user` is the Neo4j username and the target user is `--target-user` (alias `--target_user`).
- The PDF names no script for `path_growth.csv` and `evaluation.csv`: `run_queries.py` writes the former and `recommend.py` the latter.
- `shared_genres` in Q4 is the number of distinct genres shared by a movie A and candidate B over valid paths.
- Method labels in the CSVs are `A` and `B`. Method B ties are broken with exact fractions, then ordered by user_id/movie_id.
- Path growth at L=4 enumerates ~70M paths and takes about a minute per execution, so the full `run_queries.py` takes several minutes.
- `q3_profile.png` must be a manual Browser screenshot.

## 8. Commands to run everything (from the submission root `A3B_2023352/`)

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate                      # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Dataset: download, verify MD5, extract (keep it OUTSIDE this folder)
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
md5 ml-100k.zip                                # Linux: md5sum; expect 0e33842e24a9c977be4e0107933c0723
unzip ml-100k.zip
D=<PATH_TO>/ml-100k

# 3. Neo4j 2026.10.1 in Docker (Browser http://localhost:7474, Bolt bolt://localhost:7687, neo4j / bdaGraph2026)
docker volume create bda-neo4j-data
docker run -d --name bda-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/bdaGraph2026 -v bda-neo4j-data:/data neo4j:2026.10.1
# Full reset if needed:  docker rm -f bda-neo4j && docker volume rm bda-neo4j-data   (then rerun the two lines above)

# 4. B1: load the training graph (db_counts.csv)
python partB/load_neo4j.py --data-dir $D --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --reset

# 5. B3/B4: Q1-Q4 and path growth (q1-q4.csv, path_growth.csv; the L=4 timing takes several minutes)
python partB/run_queries.py --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --target-user 1 --like-threshold 4 --topk 10 --output-dir partB/output

# 6. B6/B7: recommenders and evaluation (recommendations.csv, evaluation.csv)
python partB/recommend.py --data-dir $D --users 1 50 100 --like-threshold 4 --neighbors 20 --topk 10 --output-dir partB/output

# 7. Q3 PROFILE screenshot (manual): in Neo4j Browser run
#    :param target_user => 1
#    :param like_threshold => 4
#    :param topk => 10
#    then PROFILE followed by the contents of partB/queries/q3_candidates.cypher; save the plan as partB/output/q3_profile.png

# 8. Environment capture
{ python --version; java -version 2>&1; pip show networkx pyspark graphframes-py neo4j pandas matplotlib; docker --version; docker inspect bda-neo4j --format "{{.Config.Image}}"; } > environment.txt 2>&1
```

Examples with other parameters:
```bash
python partB/run_queries.py --target-user 50 --like-threshold 5 --topk 5 --output-dir /tmp/q50
python partB/recommend.py --data-dir $D --users 7 200 --like-threshold 4 --neighbors 5 --topk 5 --output-dir /tmp/rec
```

## 9. Every time you open a new terminal (on my laptop)

Run these one at a time, in order. Steps 1 to 4 set up the terminal; after that, run any command you need.

```bash
# 1. Go to the assignment folder
cd /Users/niischay/BDA_Assignment_3/A3B_2023352

# 2. Turn on the Python environment (the prompt should start with "(.venv)")
source /Users/niischay/BDA_Assignment_3/.venv/bin/activate

# 3. Tell the scripts where the data is
export D=/Users/niischay/data/ml-100k

# 4. Make sure Neo4j is running (Docker Desktop must be open first)
docker start bda-neo4j
```

Wait about 20 seconds after step 4 for Neo4j to start. Neo4j Browser is at http://localhost:7474 (user `neo4j`, password `bdaGraph2026`).

Then run the commands (change the numbers after the flags to change the parameters; change the output path too so old results are not overwritten):

```bash
python partB/load_neo4j.py --data-dir $D --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --reset
```
```bash
python partB/run_queries.py --uri bolt://localhost:7687 --user neo4j --password bdaGraph2026 --target-user 50 --like-threshold 5 --topk 5 --output-dir /tmp/q50
```
```bash
python partB/recommend.py --data-dir $D --users 7 200 --like-threshold 4 --neighbors 5 --topk 5 --output-dir /tmp/rec
```

Tips:
- Paste one command at a time, and do not copy the ``` lines. If the prompt shows `bquote>` or `quote>`, press Ctrl+C and paste again.
- The graph is already loaded, so you only need `load_neo4j.py` again if the database was reset.
- `run_queries.py` takes several minutes because of the 4-hop path count.
- To see a result: `ls /tmp/q50` then `cat /tmp/q50/q3.csv` (use the file names `ls` shows).
