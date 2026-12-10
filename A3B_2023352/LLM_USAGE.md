# LLM_USAGE.md

## 1. LLMs and Coding Assistants Used

- ChatGPT (GPT-6): Used for understanding graph-query requirements, algorithm design, Cypher query guidance, and debugging.
- Claude: Used for implementation assistance, code review, and understanding Neo4j and recommendation algorithms.

## 2. Prompts That Influenced the Implementation

1. **Neo4j Graph Construction**

   "Help design a Neo4j property graph for the MovieLens 100K dataset containing User, Movie, and Genre nodes, with RATED and IN_GENRE relationships. Implement an idempotent loader using parameterized Cypher and UNWIND batches."

2. **Cypher Queries**

   "Help write parameterized Cypher queries to find liked movies, users with common likes, three-hop recommendation candidates, and genre-aware recommendations. Ensure deterministic sorting and exclusion of all movies already rated by the target user."

3. **Path Growth Analysis**

   "Explain how to count exact-length paths of lengths 1 to 4 in Neo4j using the RATED graph as an undirected traversal. Include distinct endpoint counts and a reliable query timing methodology."

4. **Graph-Based Recommendation**

   "Implement two graph-neighborhood recommendation methods: common-neighbor support and Jaccard-weighted user similarity. Use only training data and apply deterministic tie-breaking."

5. **Recommendation Evaluation**

   "Help calculate Precision@10 and Recall@10 for both recommendation methods using the MovieLens test split. Ensure that test data is used only for final evaluation and never for training, neighbor selection, or recommendation generation."

## 3. Example of an Incorrect or Incomplete LLM Suggestion

An LLM suggested considering all movies that the target user had not liked as recommendation candidates.

However, the assignment specifies that a candidate must not occur in ANY training rating by the target user, irrespective of its rating.

We identified this issue by checking the candidate-exclusion definition in the assignment and corrected the implementation to exclude every movie already rated by the target user.

## 4. Verification and Corrections

The implementation was validated using the assignment requirements, including:

- Correct node and relationship counts in Neo4j.
- Duplicate-safe and idempotent graph loading.
- Parameterized Cypher queries with deterministic ordering.
- Correct three-hop and genre-aware recommendation patterns.
- Exclusion of all previously rated movies.
- Training/test separation to prevent data leakage.
- Correct Precision@10 and Recall@10 calculations.

## 5. Concepts Learned Through LLM Assistance

LLM assistance helped clarify how multi-hop graph traversal works in Neo4j and how Cypher can express complex recommendation patterns.

It also improved our understanding of common-neighbor support, Jaccard similarity, neighborhood-based recommendations, and the importance of separating training data from evaluation data.

The assignment provided a practical connection between graph-based recommendation techniques and collaborative filtering.