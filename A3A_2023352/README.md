# Assignment 3A: Graph Processing, PageRank, Pregel and PowerGraph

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
Spark runs with `--packages io.graphframes:graphframes-spark4_2.13:0.12.3`.

## 4. Dataset
Pass the extracted archive with `--data-dir` (nothing is bundled). Archive MD5 `0e33842e24a9c977be4e0107933c0723` (matches). Row counts: u.data 100,000; u1.base 80,000; u1.test 20,000; u.item 1,682; u.user 943; u.genre 19 lines (the file ends with a blank line).

## 5. Commands
```
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
D=<PATH_TO_ml-100k>
python partA/graph_stats.py --data-dir $D --output partA/output/graph_stats.csv
python partA/partition_messages.py --data-dir $D --workers 4 8 16 32 --message-bytes 16 --iterations 10 --output partA/output/partition_messages.csv
python partA/pagerank_local.py --data-dir $D --iterations 10 --damping 0.85 --output-dir partA/output
spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 partA/pregel_pagerank.py --data-dir $D --iterations 10 --damping 0.85 --output partA/output/pregel_pagerank.csv
python partA/powergraph_sim.py --data-dir $D --workers 8 --hub-degree 50000 --output-dir partA/output
```
`pagerank_compare.csv` is written by the Pregel run (next to `--output`); it recomputes the local PageRank for the same `--iterations`. `powergraph_sim.py` also writes `powergraph_scaling.csv/.png` (P=8, H in 1000, 10000, 50000; change with `--scaling-hubs`).

## 6. Interpretation answers

### A2: why communication matters on one laptop (≤120 words)
The program models a distributed run: every edge whose endpoints belong to different logical workers would be a serialised network message on a cluster. PageRank sends one message per directed edge per iteration, so with P=8 about 88% of the 200,000 messages are remote, and that volume repeats every iteration. Network bandwidth and latency are far worse than memory access, and each iteration ends in a synchronisation barrier. On a cluster, communication rather than arithmetic usually dominates runtime. Counting remote messages here shows how the partitioning will cost before deployment.

### A4: Pregel mapping (≤180 words, `partA/pregel_pagerank.py`)
- **Vertex state:** the `rank` column from `withVertexColumn("rank", F.lit(1.0/n), ...)` (line 52); `outdeg` is a static column (line 45).
- **Message generation:** `sendMsgToDst(Pregel.src("rank") / Pregel.src("outdeg"))` (line 54): each directed edge sends rank/out-degree to its destination.
- **Message aggregation:** `aggMsgs(F.sum(Pregel.msg()))` (line 55) sums the messages arriving at a vertex.
- **Vertex update:** the update expression in `withVertexColumn` (line 53), `(1-d)/n + d*coalesce(Pregel.msg(), 0)`.
- **Superstep:** one send, aggregate, update round; `setMaxIter(a.iterations)` (line 51) fixes the count, and `.run()` (line 56) executes them. Early stopping is not used.

### A5: why a vertex cut helps a hub (≤150 words)
With vertex partitioning, the worker that owns the hub must process all H of its adjacency entries, so it becomes the straggler and every superstep waits for it (imbalance 2.13 at H=50,000). A vertex cut spreads the hub's edges over all workers, so edge work is balanced (imbalance 1.0) and the hub's gather work runs in parallel. The price is replicas of the hub on up to P workers and 2 x (replicas - 1) synchronisation messages per iteration, which is bounded by P (14 for the hub at P=8), while the work removed from the hub's owner grows with H. Degree-1 vertices are never replicated, so the extra traffic stays small.

## 7. Key results (default run)
- graph_stats: 2625 vertices, 100000 edges; max user 405 (degree 737); max movie 50 (degree 583).
- Remote fraction: P=4 0.751, P=8 0.876, P=16 0.938, P=32 0.969.
- PageRank: rank_sum within 2.2e-16 of 1; Pregel vs local max abs difference 4.3e-18 (10 iterations).
- Hub P=8, H=50000: vertex imbalance 2.129, edge imbalance 1.0, hub replicas 8, replication factor 1.292, GAS sync messages 30,738. Scaling: imbalance 1.098 / 1.267 / 2.129 for H = 1000 / 10000 / 50000; sync messages stay 30,738 because only the hub gets more than one replica per H >= P.

## 8. Known limitations and deviations
- Python 3.14.6 was used instead of the required 3.14.10 (the version available on this machine; the code uses nothing version-specific). Java is OpenJDK 21.0.13.
- `graphframes-py` 0.12.3 imports `typing_extensions` without declaring it. To keep `requirements.txt` at exactly six lines, `pregel_pagerank.py` falls back to `typing.Self` when it is missing.
- PySpark prints a "does not fully support pandas >= 3" warning; results are unaffected. Arrow is disabled in the Spark config (PyArrow is not in the pinned list).
- `replication_factor` divides by all vertices of the HUB-GRAPH (2625 + 1 + H).
- At iteration 0 of `pagerank_trace.csv`, `l1_change` is 0.0.
- Ties for max_user_id and max_movie_id go to the smallest ID.

## 9. Commands to run everything (from the submission root `A3A_2023352/`)

```bash
# 1. Environment (Python 3.14, Java 21)
python -m venv .venv
source .venv/bin/activate                      # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
export JAVA_HOME=$(/usr/libexec/java_home -v 21)    # macOS; on Linux point JAVA_HOME at a JDK 21

# 2. Dataset: download, verify MD5, extract (keep it OUTSIDE this folder)
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
md5 ml-100k.zip                                # Linux: md5sum; expect 0e33842e24a9c977be4e0107933c0723
unzip ml-100k.zip
D=<PATH_TO>/ml-100k

# 3. A1: graph statistics
python partA/graph_stats.py --data-dir $D --output partA/output/graph_stats.csv

# 4. A2: logical workers and message cost
python partA/partition_messages.py --data-dir $D --workers 4 8 16 32 --message-bytes 16 --iterations 10 --output partA/output/partition_messages.csv

# 5. A3: local PageRank (pagerank_local.csv, pagerank_trace.csv)
python partA/pagerank_local.py --data-dir $D --iterations 10 --damping 0.85 --output-dir partA/output

# 6. A4: GraphFrames Pregel PageRank (pregel_pagerank.csv, pagerank_compare.csv)
spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 \
  partA/pregel_pagerank.py --data-dir $D --iterations 10 --damping 0.85 --output partA/output/pregel_pagerank.csv

# 7. A5/A6: hub simulation and scaling (powergraph_results.csv, powergraph_scaling.csv, powergraph_scaling.png)
python partA/powergraph_sim.py --data-dir $D --workers 8 --hub-degree 50000 --output-dir partA/output

# 8. Environment capture
{ python --version; java -version 2>&1; pip show networkx pyspark graphframes-py neo4j pandas matplotlib; docker --version; } > environment.txt 2>&1
```

Examples with other parameters (the programs are not hard-coded):
```bash
python partA/partition_messages.py --data-dir $D --workers 7 --output /tmp/pm7.csv
python partA/pagerank_local.py --data-dir $D --iterations 4 --output-dir /tmp/pr4
spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 \
  partA/pregel_pagerank.py --data-dir $D --iterations 4 --damping 0.85 --output /tmp/pr4/pregel_pagerank.csv
python partA/powergraph_sim.py --data-dir $D --workers 7 --hub-degree 5000 --output-dir /tmp/pg7
```

## 10. Every time you open a new terminal (on my laptop)

Run these one at a time, in order. Steps 1 to 4 set up the terminal; after that, run any command you need.

```bash
# 1. Go to the assignment folder
cd /Users/niischay/BDA_Assignment_3/A3A_2023352

# 2. Turn on the Python environment (the prompt should start with "(.venv)")
source /Users/niischay/BDA_Assignment_3/.venv/bin/activate

# 3. Tell the scripts where the data is
export D=/Users/niischay/data/ml-100k

# 4. Tell Spark where Java 21 is (only needed for the Pregel command)
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
```

Then run the commands (change the numbers after the flags to change the parameters; change the output path too so old results are not overwritten):

```bash
python partA/graph_stats.py --data-dir $D --output /tmp/graph_stats.csv
```
```bash
python partA/partition_messages.py --data-dir $D --workers 7 --output /tmp/pm7.csv
```
```bash
python partA/pagerank_local.py --data-dir $D --iterations 4 --output-dir /tmp/pr4
```
```bash
spark-submit --master "local[*]" --packages io.graphframes:graphframes-spark4_2.13:0.12.3 partA/pregel_pagerank.py --data-dir $D --iterations 4 --damping 0.85 --output /tmp/pr4/pregel_pagerank.csv
```
```bash
python partA/powergraph_sim.py --data-dir $D --workers 7 --hub-degree 5000 --output-dir /tmp/pg7
```

Tips:
- Paste one command at a time, and do not copy the ``` lines. If the prompt shows `bquote>` or `quote>`, press Ctrl+C and paste again.
- Keep `--iterations` and `--damping` the same for `pagerank_local.py` and `pregel_pagerank.py` when comparing them.
- To see a result: `cat /tmp/pm7.csv`
