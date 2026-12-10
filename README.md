# Six Degrees of Cinema

### MovieLens Graph Analytics: PageRank, Pregel, PowerGraph & Neo4j Recommendations

This project uses the **MovieLens 100K** ratings as a user–movie graph (943 users, 1,682 movies, 100,000 ratings) and studies two styles of graph processing:

- **Part A: global, graph-parallel computation.** PageRank written locally and in **Pregel** (Spark GraphFrames), a simulation of communication cost across workers, and a **PowerGraph vertex-cut** simulation for high-degree hubs.
- **Part B: interactive graph queries.** The graph is loaded into **Neo4j**, multi-hop **Cypher** queries are profiled, and a collaborative-filtering **recommender** is built and evaluated.

> Course project: Big Data Analytics (BDA), Assignment 3 (parts A and B).

## Part A: PageRank, Pregel and PowerGraph ([`A3A_2023352/`](A3A_2023352))

| Experiment | Result |
|---|---|
| Bipartite graph | 2,625 vertices · 100,000 edges (200,000 directed) · max user degree 737 · max movie degree 583 |
| Pregel PageRank (GraphFrames) vs local NumPy | max abs difference **4.3 × 10⁻¹⁸** after 10 iterations, and ranks sum to 1 |
| Remote messages under hash partitioning | **75 % / 88 % / 94 % / 97 %** of messages cross workers for P = 4 / 8 / 16 / 32 |
| Hub with 50,000 edges, P = 8 | vertex-partition imbalance **2.13**, vertex-cut imbalance **1.0**, at the cost of hub replicas and sync messages |

With vertex partitioning, the worker that owns the hub becomes a straggler and every superstep waits for it. A **vertex cut** spreads the hub's edges across workers. The cost is a bounded number of replica-sync messages, while the work taken off the hub's owner keeps growing with its degree.

![PowerGraph scaling](A3A_2023352/partA/output/powergraph_scaling.png)

## Part B: Neo4j queries and recommendation ([`A3B_2023352/`](A3B_2023352))

Graph schema: `(:User)-[:RATED {rating}]->(:Movie)-[:IN_GENRE]->(:Genre)`, loaded from the u1.base training split.

| Query | Purpose |
|---|---|
| Q1 | Movies a user liked (rating ≥ 4) |
| Q2 | Similar users (shared liked movies) |
| Q3 | 3-hop candidate recommendations (user → liked movie → similar user → their liked movie) |
| Q4 | Genre-aware recommendations |

**Path explosion.** Matched paths grow about 100× per hop (84 → 8,625 → 734,937 → 70.6M), while the number of distinct endpoints levels off. Query time follows the number of paths. `PROFILE` on Q3 shows that 94 % of its 71.7M database hits come from the `NOT EXISTS` anti-join check.

**Recommender evaluation** (u1.test, K = 10, 456 eligible users):

| Method | Precision@10 | Recall@10 | Users with ≥ 1 hit |
|---|---|---|---|
| A: count of co-liking neighbours | 0.247 | 0.135 | 376 |
| B: Jaccard-weighted neighbours | **0.355** | **0.209** | **406** |

## Running it

```bash
pip install networkx pyspark graphframes-py neo4j pandas matplotlib   # Java 21 is needed for Spark
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip && unzip ml-100k.zip
# Part A
python A3A_2023352/partA/pagerank_local.py --data-dir ml-100k --iterations 10 --damping 0.85 --output-dir out
spark-submit --packages io.graphframes:graphframes-spark4_2.13:0.12.3 A3A_2023352/partA/pregel_pagerank.py --data-dir ml-100k ...
# Part B (Neo4j in Docker)
docker run -d --name bda-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:2026.10.1
python A3B_2023352/partB/load_neo4j.py --data-dir ml-100k --uri bolt://localhost:7687 --user neo4j --password <password> --reset
```

Each part's own README has the complete commands, interpretation answers and limitations.

**Tech:** PySpark · GraphFrames (Pregel) · NetworkX · Neo4j / Cypher · Docker · pandas · matplotlib
