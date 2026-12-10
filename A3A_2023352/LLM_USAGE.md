# LLM_USAGE.md

## 1. LLMs and Coding Assistants Used

- ChatGPT (GPT-6): Used for understanding assignment requirements, algorithm design, implementation guidance, and debugging.
- Claude: Used for code review, implementation refinement, and understanding Spark and GraphFrames concepts.

## 2. Prompts That Influenced the Implementation

1. **Graph Construction and Partitioning**

   "Help implement a bipartite User-Movie graph using MovieLens 100K. Follow the required vertex ID mapping and calculate local and remote directed edges using owner(v, P) = v mod P."

2. **Manual PageRank Implementation**

   "Explain and implement PageRank using explicit message passing without using built-in PageRank libraries. Follow the initialization, message generation, aggregation, and vertex update steps for exactly 10 iterations."

3. **GraphFrames Pregel**

   "Help translate the manual PageRank implementation into the GraphFrames Pregel API. Explain how vertex state, message generation, aggregation, vertex updates, and supersteps correspond to the implementation."

4. **PowerGraph Simulation**

   "Help implement a deterministic PowerGraph-style vertex-cut simulation for a synthetic high-degree hub. Calculate worker load, replication factor, hub replica count, and GAS synchronization messages."

5. **Scaling Analysis**

   "Help analyze how increasing the synthetic hub degree affects vertex partition imbalance, edge partition imbalance, replication factor, and synchronization overhead. Generate a plot comparing both partitioning strategies."

## 3. Example of an Incorrect or Incomplete LLM Suggestion

An LLM initially suggested using a built-in PageRank implementation as a shortcut.

However, the assignment explicitly required implementing PageRank through manual message passing and using the GraphFrames Pregel API for the distributed version.

We identified this issue by checking the assignment requirements and replaced the shortcut with explicit message generation, aggregation, and vertex updates.

## 4. Verification and Corrections

The implementation was checked against the assignment's correctness requirements, including:

- Graph vertex and edge counts.
- Local and remote edge count consistency.
- PageRank rank-sum invariant across iterations.
- Numerical agreement between local PageRank and Pregel implementations.
- PowerGraph replication and synchronization formulas.
- Scaling results matching the generated CSV files and plot.

## 5. Concepts Learned Through LLM Assistance

LLM assistance helped clarify how graph partitioning affects communication costs, why high-degree vertices create load imbalance, and how PowerGraph-style vertex cuts distribute hub processing across workers.

It also improved our understanding of PageRank as an iterative message-passing algorithm and how GraphFrames Pregel maps to the vertex-centric computation model.